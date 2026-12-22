"""Document indexing pipeline orchestrator for DupDetect AI.

Coordinates the C++17 DupDetect scanner (with --hash-docs --json), manifest
validation, SHA-256 deduplication, PDF/TXT/DOCX extraction, text chunking,
Sentence Transformers embedding, SQLite metadata persistence, and atomic
FAISS vector-store updates with recovery.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import string
import subprocess
import tempfile
import threading
import time
from typing import Any, Sequence

from app.database import (
    IndexConfigMismatchError,
    MetadataDatabase,
    normalize_file_path,
)
from app.document_extractor import (
    SUPPORTED_EXTENSIONS,
    DocumentExtractionError,
    extract_text,
)
from app.embedding_service import EmbeddingService, ModelLoadError
from app.schemas import (
    IndexingError,
    IndexingSummary,
    IntegrityReport,
    ManifestFileEntry,
    PathUpdateResult,
    ScanManifest,
)
from app.text_chunker import chunk_text
from app.vector_store import (
    FaissVectorStore,
    VectorStoreError,
    VectorStoreMismatchError,
)

EXPECTED_MANIFEST_SCHEMA_VERSION = "1.0"
REQUIRED_HASH_MODE = "candidates_and_docs"
VALID_HASH_STATUSES = frozenset(
    {"hashed", "skipped_unique_size", "error", "not_hashed"}
)
_HEX_CHARS = frozenset(string.hexdigits)
_DEFAULT_MSYS2_BIN = Path(r"C:\msys64\ucrt64\bin")

logger = logging.getLogger(__name__)


class IndexingServiceError(Exception):
    """Base error raised by IndexingService."""


class ScanExecutionError(IndexingServiceError):
    """Raised when invoking the C++ DupDetect executable fails."""


class ManifestValidationError(IndexingServiceError):
    """Raised when a DupDetect JSON manifest is invalid or incompatible."""


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_sha256_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ManifestValidationError(f"{field_name} must be a string.")
    normalized = value.strip().lower()
    if len(normalized) != 64 or not all(ch in _HEX_CHARS for ch in normalized):
        raise ManifestValidationError(
            f"{field_name} must be a 64-character hexadecimal SHA-256 string."
        )
    return normalized


def _is_strictly_inside(candidate_path: str, root_directory: str) -> bool:
    """Return True iff candidate_path resides strictly inside root_directory.

    Uses pathlib boundary-safe containment checks (never string prefix matching),
    so sibling paths like 'D:\\DocsBackup\\file.pdf' are never treated as inside
    'D:\\Docs'.
    """
    candidate = Path(normalize_file_path(candidate_path))
    root = Path(normalize_file_path(root_directory))
    return candidate != root and candidate.is_relative_to(root)


def _normalize_allowed_roots(
    allowed_roots: Sequence[str | Path] | None,
) -> tuple[Path, ...]:
    if not allowed_roots:
        return ()
    return tuple(
        Path(os.path.normcase(os.path.abspath(str(Path(root).resolve()))))
        for root in allowed_roots
    )


def _check_entry_within_allowed_roots(
    entry_path: str,
    resolved_allowed_roots: tuple[Path, ...],
) -> tuple[bool, str | None]:
    """Resolve entry_path strictly and verify containment in resolved_allowed_roots.

    Returns (True, None) when no allowed roots are configured or when the
    resolved document path is contained within at least one allowed root.
    Returns (False, sanitized_message) on escape or resolution error.
    """
    if not resolved_allowed_roots:
        return True, None
    try:
        resolved = Path(entry_path).resolve(strict=True)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to resolve document path %s: %s", entry_path, exc)
        return False, "Failed to resolve document path."

    normalized = Path(os.path.normcase(os.path.abspath(str(resolved))))
    for root in resolved_allowed_roots:
        if normalized == root or normalized.is_relative_to(root):
            return True, None

    logger.warning(
        "Rejected document outside allowed roots: %s (resolved=%s)",
        entry_path,
        resolved,
    )
    return False, "Document resolved path is outside permitted scan roots."


def _default_dupdetect_exe() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    exe_name = "DupDetect.exe" if os.name == "nt" else "DupDetect"
    return repo_root / "build" / exe_name


def _build_subprocess_env(extra_path_dirs: Sequence[Path]) -> dict[str, str]:
    env = os.environ.copy()
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    existing_raw = env.get(path_key, "")
    existing_parts = [p for p in existing_raw.split(os.pathsep) if p]
    existing_norm = {os.path.normcase(os.path.normpath(p)) for p in existing_parts}

    prepended: list[str] = []
    for candidate in extra_path_dirs:
        if candidate.is_dir():
            norm = os.path.normcase(os.path.normpath(str(candidate)))
            if norm not in existing_norm:
                prepended.append(str(candidate))
                existing_norm.add(norm)

    if prepended:
        env[path_key] = os.pathsep.join([*prepended, *existing_parts])
    return env


def _parse_manifest_file_entry(raw: Any, index: int) -> ManifestFileEntry:
    if not isinstance(raw, dict):
        raise ManifestValidationError(f"files[{index}] must be a JSON object.")

    required = (
        "path",
        "size_bytes",
        "extension",
        "last_modified_utc",
        "sha256",
        "hash_status",
        "is_duplicate",
        "duplicate_group_id",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ManifestValidationError(
            f"files[{index}] missing required field(s): {', '.join(missing)}."
        )

    path_val = raw["path"]
    if not isinstance(path_val, str) or not path_val.strip():
        raise ManifestValidationError(f"files[{index}].path must be a non-empty string.")

    size_val = raw["size_bytes"]
    if not _is_non_bool_int(size_val) or size_val < 0:
        raise ManifestValidationError(
            f"files[{index}].size_bytes must be a non-negative integer."
        )

    ext_val = raw["extension"]
    if not isinstance(ext_val, str):
        raise ManifestValidationError(f"files[{index}].extension must be a string.")

    mtime_val = raw["last_modified_utc"]
    if mtime_val is not None and not isinstance(mtime_val, str):
        raise ManifestValidationError(
            f"files[{index}].last_modified_utc must be a string or null."
        )

    sha_val = raw["sha256"]
    sha_clean = (
        None
        if sha_val is None
        else _validate_sha256_str(sha_val, f"files[{index}].sha256")
    )

    hash_status = raw["hash_status"]
    if not isinstance(hash_status, str) or hash_status not in VALID_HASH_STATUSES:
        raise ManifestValidationError(
            f"files[{index}].hash_status has invalid value: {hash_status!r}."
        )

    is_dup = raw["is_duplicate"]
    if not isinstance(is_dup, bool):
        raise ManifestValidationError(f"files[{index}].is_duplicate must be a boolean.")

    group_id = raw["duplicate_group_id"]
    if group_id is not None and (not _is_non_bool_int(group_id) or group_id <= 0):
        raise ManifestValidationError(
            f"files[{index}].duplicate_group_id must be a positive integer or null."
        )

    return ManifestFileEntry(
        path=path_val,
        size_bytes=size_val,
        extension=ext_val.lower(),
        last_modified_utc=mtime_val,
        sha256=sha_clean,
        hash_status=hash_status,
        is_duplicate=is_dup,
        duplicate_group_id=group_id,
    )


def _is_path_specific_io_error(exc: BaseException) -> bool:
    """Return True when extraction failed due to a file-specific OS/path issue
    rather than corrupt document bytes (so trying a duplicate alias can succeed).
    """
    return isinstance(exc, (FileNotFoundError, OSError)) or isinstance(
        exc.__cause__, OSError
    )


class IndexingService:
    """Orchestrates end-to-end document scanning, deduplication, and vector indexing."""

    def __init__(
        self,
        db: MetadataDatabase,
        vector_store: FaissVectorStore,
        embedding_service: EmbeddingService,
        *,
        dupdetect_exe: str | Path | None = None,
        flush_every: int = 25,
        scan_timeout_seconds: float = 300.0,
        extra_path_dirs: Sequence[str | Path] = (),
    ) -> None:
        if not _is_non_bool_int(flush_every) or flush_every <= 0:
            raise ValueError(f"flush_every must be a positive int, got {flush_every!r}.")
        if (
            isinstance(scan_timeout_seconds, bool)
            or not isinstance(scan_timeout_seconds, (int, float))
            or not math.isfinite(scan_timeout_seconds)
            or scan_timeout_seconds <= 0
        ):
            raise ValueError(
                "scan_timeout_seconds must be a positive finite number, "
                f"got {scan_timeout_seconds!r}."
            )

        self.db = db
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.dupdetect_exe = (
            Path(dupdetect_exe) if dupdetect_exe is not None else _default_dupdetect_exe()
        )
        self.flush_every = flush_every
        self.scan_timeout_seconds = float(scan_timeout_seconds)

        path_dirs: list[Path] = [Path(p) for p in extra_path_dirs]
        if os.name == "nt" and not extra_path_dirs:
            path_dirs.append(_DEFAULT_MSYS2_BIN)
        self._extra_path_dirs = tuple(path_dirs)

        self._write_lock = threading.Lock()
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        db_meta = self.db.get_index_meta()
        if db_meta.embedding_model != self.vector_store.embedding_model:
            raise VectorStoreMismatchError(
                f"Model mismatch: DB uses '{db_meta.embedding_model}', "
                f"vector store uses '{self.vector_store.embedding_model}'."
            )
        if db_meta.embedding_dim != self.vector_store.embedding_dim:
            raise VectorStoreMismatchError(
                f"Dimension mismatch: DB uses {db_meta.embedding_dim}, "
                f"vector store uses {self.vector_store.embedding_dim}."
            )
        if db_meta.embedding_model != self.embedding_service.model_name:
            raise IndexConfigMismatchError(
                f"Model mismatch: DB uses '{db_meta.embedding_model}', "
                f"embedding service uses '{self.embedding_service.model_name}'."
            )
        if (
            self.embedding_service.is_loaded
            and self.embedding_service.embedding_dim != db_meta.embedding_dim
        ):
            raise IndexConfigMismatchError(
                f"Dimension mismatch: DB uses {db_meta.embedding_dim}, "
                f"embedding service uses {self.embedding_service.embedding_dim}."
            )

    def run_scan(self, target_dir: str | Path, *, output_dir: Path) -> Path:
        """Invoke DupDetect.exe with --hash-docs writing report and JSON to output_dir."""
        if not self.dupdetect_exe.is_file():
            raise ScanExecutionError(
                f"DupDetect executable not found: {self.dupdetect_exe}"
            )

        resolved_target = Path(target_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "report.txt"
        manifest_path = output_dir / "manifest.json"

        command = [
            str(self.dupdetect_exe),
            "--dir",
            str(resolved_target),
            "--report",
            str(report_path),
            "--json",
            str(manifest_path),
            "--hash-docs",
        ]
        env = _build_subprocess_env(self._extra_path_dirs)

        try:
            completed = subprocess.run(
                command,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.scan_timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ScanExecutionError(
                f"DupDetect scan timed out after {self.scan_timeout_seconds}s "
                f"for '{resolved_target}'."
            ) from exc
        except OSError as exc:
            raise ScanExecutionError(
                f"Failed to launch DupDetect executable '{self.dupdetect_exe}': {exc}"
            ) from exc

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise ScanExecutionError(
                f"DupDetect scan failed with exit code {completed.returncode}"
                + (f": {detail}" if detail else ".")
            )

        if not manifest_path.is_file():
            raise ScanExecutionError(
                f"DupDetect completed with exit code 0 but did not create: {manifest_path}"
            )

        return manifest_path

    def load_and_validate_manifest(self, manifest_path: str | Path) -> ScanManifest:
        """Load a UTF-8 DupDetect JSON manifest and validate contract fields."""
        path = Path(manifest_path)
        if not path.is_file():
            raise ManifestValidationError(f"Manifest file not found: {path}")

        try:
            raw_text = path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ManifestValidationError(
                f"Failed to parse JSON manifest '{path}': {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise ManifestValidationError("Manifest JSON root must be an object.")

        schema_version = parsed.get("schema_version")
        if schema_version != EXPECTED_MANIFEST_SCHEMA_VERSION:
            raise ManifestValidationError(
                f"Unsupported manifest schema_version {schema_version!r}; "
                f"expected {EXPECTED_MANIFEST_SCHEMA_VERSION!r}."
            )

        scan = parsed.get("scan")
        if not isinstance(scan, dict):
            raise ManifestValidationError("Manifest 'scan' field must be an object.")

        root_dir = scan.get("root_directory")
        if not isinstance(root_dir, str) or not root_dir.strip():
            raise ManifestValidationError(
                "Manifest 'scan.root_directory' must be a non-empty string."
            )

        elapsed = scan.get("elapsed_seconds")
        if (
            isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ManifestValidationError(
                "Manifest 'scan.elapsed_seconds' must be a non-negative finite number."
            )

        hash_mode = scan.get("hash_mode")
        if hash_mode != REQUIRED_HASH_MODE:
            raise ManifestValidationError(
                f"Unsupported manifest hash_mode {hash_mode!r}. "
                "Re-run DupDetect with --hash-docs so unique documents include SHA-256 hashes."
            )

        stats = parsed.get("stats")
        if not isinstance(stats, dict):
            raise ManifestValidationError("Manifest 'stats' field must be an object.")

        stat_fields = (
            "files_scanned",
            "candidate_files",
            "duplicate_groups",
            "duplicate_files",
            "recoverable_bytes",
            "skipped_entries",
            "hash_errors",
        )
        stat_values: dict[str, int] = {}
        for field in stat_fields:
            if field not in stats:
                raise ManifestValidationError(f"Manifest 'stats.{field}' is required.")
            val = stats[field]
            if not _is_non_bool_int(val) or val < 0:
                raise ManifestValidationError(
                    f"Manifest 'stats.{field}' must be a non-negative integer."
                )
            stat_values[field] = val

        raw_files = parsed.get("files")
        if not isinstance(raw_files, list):
            raise ManifestValidationError("Manifest 'files' field must be a list.")
        files = tuple(
            _parse_manifest_file_entry(entry, idx)
            for idx, entry in enumerate(raw_files)
        )

        seen_norm_paths: dict[str, int] = {}
        for idx, entry in enumerate(files):
            norm_path = normalize_file_path(entry.path)
            if norm_path in seen_norm_paths:
                raise ManifestValidationError(
                    f"Duplicate normalized path in manifest at files[{idx}] "
                    f"(conflicts with files[{seen_norm_paths[norm_path]}]): {entry.path}"
                )
            seen_norm_paths[norm_path] = idx

        if "duplicate_groups" in parsed and not isinstance(parsed["duplicate_groups"], list):
            raise ManifestValidationError(
                "Manifest 'duplicate_groups' field must be a list."
            )

        return ScanManifest(
            schema_version=schema_version,
            root_directory=root_dir,
            elapsed_seconds=float(elapsed),
            hash_mode=hash_mode,
            files_scanned=stat_values["files_scanned"],
            candidate_files=stat_values["candidate_files"],
            duplicate_groups=stat_values["duplicate_groups"],
            duplicate_files=stat_values["duplicate_files"],
            recoverable_bytes=stat_values["recoverable_bytes"],
            skipped_entries=stat_values["skipped_entries"],
            hash_errors=stat_values["hash_errors"],
            files=files,
        )

    def ensure_consistent(self) -> IntegrityReport:
        """Load the FAISS index, verify exact ID-set integrity, and reconcile drift."""
        with self._write_lock:
            self._validate_configuration()
            report, _ = self._ensure_consistent_locked()
            return report

    def _ensure_consistent_locked(self) -> tuple[IntegrityReport, bool]:
        self.vector_store.load()
        report = self.vector_store.check_integrity(self.db)
        if report.model_mismatch or report.dimension_mismatch:
            raise VectorStoreMismatchError(
                "Index integrity check detected model or dimension mismatch: "
                + "; ".join(report.issues)
            )
        if not report.is_consistent:
            repaired = self.vector_store.reconcile(
                self.db,
                self.embedding_service.embed_texts,
                batch_size=self.embedding_service.batch_size,
            )
            return repaired, True
        return report, False

    def rebuild_index(self, *, batch_size: int | None = None) -> int:
        """Explicitly rebuild FAISS from SQLite chunks.chunk_text."""
        bs = self.embedding_service.batch_size if batch_size is None else batch_size
        with self._write_lock:
            self._validate_configuration()
            return self.vector_store.rebuild_from_database(
                self.db,
                self.embedding_service.embed_texts,
                batch_size=bs,
            )

    def index_directory(
        self,
        target_dir: str | Path,
        *,
        prune_missing: bool = True,
        retry_errors: bool = False,
        allowed_roots: Sequence[str | Path] | None = None,
    ) -> IndexingSummary:
        """Scan target_dir via DupDetect.exe into a temp directory and index results.

        Holds self._write_lock across both run_scan() and manifest indexing so
        concurrent calls cannot apply stale manifests out of order. When
        allowed_roots is provided and non-empty, each eligible document's
        resolved filesystem path must lie within at least one allowed root.
        """
        with self._write_lock:
            with tempfile.TemporaryDirectory(prefix="dupdetect_scan_") as temp_dir:
                manifest_path = self.run_scan(target_dir, output_dir=Path(temp_dir))
                return self._index_manifest_locked(
                    manifest_path,
                    prune_missing=prune_missing,
                    retry_errors=retry_errors,
                    allowed_roots=allowed_roots,
                )

    def _flush_vectors(
        self,
        pending_remove_ids: list[int],
        pending_add_ids: list[int],
        pending_add_vectors: list[Any],
        pending_sync_hashes: list[str],
        *,
        force_save: bool = False,
    ) -> tuple[int, int]:
        """Apply buffered FAISS removals/additions, persist atomically, then mark synced.

        Never adds a vector ID that is also scheduled for removal, and never marks
        SQLite documents as 'synced' before FAISS persistence succeeds. If saving
        fails, attempts to reload the previous on-disk index so memory stays
        aligned with disk and leaves SQLite documents 'pending' for recovery.
        """
        if (
            not pending_remove_ids
            and not pending_add_ids
            and not pending_sync_hashes
            and not force_save
        ):
            return 0, 0

        unique_remove_ids = sorted(set(pending_remove_ids))
        remove_set = set(unique_remove_ids)
        if pending_add_ids and remove_set:
            import numpy as np

            filtered_ids: list[int] = []
            filtered_vectors: list[Any] = []
            vec_offset = 0
            for vec_block in pending_add_vectors:
                block_len = int(vec_block.shape[0])
                block_ids = pending_add_ids[vec_offset : vec_offset + block_len]
                vec_offset += block_len
                keep_indices = [
                    i for i, vid in enumerate(block_ids) if vid not in remove_set
                ]
                if not keep_indices:
                    continue
                if len(keep_indices) == block_len:
                    filtered_ids.extend(block_ids)
                    filtered_vectors.append(vec_block)
                else:
                    filtered_ids.extend(block_ids[i] for i in keep_indices)
                    filtered_vectors.append(
                        np.ascontiguousarray(vec_block[keep_indices], dtype=np.float32)
                    )
            pending_add_ids[:] = filtered_ids
            pending_add_vectors[:] = filtered_vectors

        added_count = len(pending_add_ids)
        removed_count = 0

        try:
            if unique_remove_ids:
                removed_count = self.vector_store.remove(unique_remove_ids)

            if pending_add_ids:
                import numpy as np

                stacked = (
                    pending_add_vectors[0]
                    if len(pending_add_vectors) == 1
                    else np.ascontiguousarray(
                        np.vstack(pending_add_vectors), dtype=np.float32
                    )
                )
                self.vector_store.add(pending_add_ids, stacked)

            generation = self.db.get_index_meta().generation
            self.vector_store.save(generation)
        except Exception:
            try:
                self.vector_store.load()
            except VectorStoreError:
                pass
            raise

        # Only mark SQLite documents synced AFTER atomic FAISS save succeeded.
        if pending_sync_hashes:
            self.db.mark_documents_synced(pending_sync_hashes)

        pending_remove_ids.clear()
        pending_add_ids.clear()
        pending_add_vectors.clear()
        pending_sync_hashes.clear()
        return added_count, removed_count

    def _record_path_update(
        self,
        path_result: PathUpdateResult | None,
        pending_remove_ids: list[int],
        counters: dict[str, int],
    ) -> None:
        if path_result is None:
            return
        if path_result.action == "unchanged":
            counters["reused_unchanged"] += 1
        elif path_result.action == "inserted":
            counters["duplicate_aliases_added"] += 1
        elif path_result.action == "updated":
            counters["updated_documents"] += 1

        if path_result.orphaned_content_hash is not None:
            counters["gc_documents"] += 1
            pending_remove_ids.extend(path_result.orphaned_faiss_ids)

    def index_manifest(
        self,
        manifest_path: str | Path,
        *,
        prune_missing: bool = True,
        retry_errors: bool = False,
        allowed_roots: Sequence[str | Path] | None = None,
    ) -> IndexingSummary:
        """Validate a --hash-docs manifest and synchronize SQLite + FAISS."""
        with self._write_lock:
            return self._index_manifest_locked(
                manifest_path,
                prune_missing=prune_missing,
                retry_errors=retry_errors,
                allowed_roots=allowed_roots,
            )

    def _index_manifest_locked(
        self,
        manifest_path: str | Path,
        *,
        prune_missing: bool = True,
        retry_errors: bool = False,
        allowed_roots: Sequence[str | Path] | None = None,
    ) -> IndexingSummary:
        start_time = time.monotonic()

        self._validate_configuration()
        resolved_allowed_roots = _normalize_allowed_roots(allowed_roots)
        manifest = self.load_and_validate_manifest(manifest_path)

        _, reconciled_on_start = self._ensure_consistent_locked()

        db_meta = self.db.get_index_meta()
        counters: dict[str, int] = {
            "eligible_documents": 0,
            "newly_indexed": 0,
            "reused_unchanged": 0,
            "duplicate_aliases_added": 0,
            "updated_documents": 0,
            "removed_paths": 0,
            "gc_documents": 0,
            "skipped_empty": 0,
            "skipped_error_cached": 0,
            "skipped_unsupported": 0,
            "skipped_hash_error": 0,
            "failed_documents": 0,
            "chunks_added": 0,
            "vectors_removed": 0,
        }
        errors: list[IndexingError] = []
        seen_manifest_paths: set[str] = set()
        grouped_entries: dict[str, list[ManifestFileEntry]] = {}

        for entry in manifest.files:
            if entry.extension not in SUPPORTED_EXTENSIONS:
                counters["skipped_unsupported"] += 1
                continue

            counters["eligible_documents"] += 1

            is_allowed, policy_error = _check_entry_within_allowed_roots(
                entry.path, resolved_allowed_roots
            )
            if not is_allowed:
                counters["failed_documents"] += 1
                errors.append(
                    IndexingError(
                        path=entry.path,
                        stage="policy",
                        message=policy_error or "Document path is not permitted.",
                        content_hash=None,
                    )
                )
                continue

            seen_manifest_paths.add(normalize_file_path(entry.path))

            if entry.hash_status == "error" or entry.sha256 is None:
                counters["skipped_hash_error"] += 1
                errors.append(
                    IndexingError(
                        path=entry.path,
                        stage="hash",
                        message=(
                            "Document lacks a valid SHA-256 hash in manifest "
                            f"(hash_status={entry.hash_status!r})."
                        ),
                    )
                )
                continue

            grouped_entries.setdefault(entry.sha256, []).append(entry)

        pending_remove_ids: list[int] = []
        pending_add_ids: list[int] = []
        pending_add_vectors: list[Any] = []
        pending_sync_hashes: list[str] = []
        docs_since_flush = 0
        generation_before_loop = self.db.get_index_meta().generation

        for content_hash, entries in grouped_entries.items():
            existing = self.db.get_document(content_hash)

            if existing is not None and existing.extraction_status == "indexed":
                for entry in entries:
                    path_res, _ = self.db.attach_path(
                        file_path=entry.path,
                        content_hash=content_hash,
                        size_bytes=entry.size_bytes,
                        last_modified_utc=entry.last_modified_utc,
                    )
                    self._record_path_update(path_res, pending_remove_ids, counters)
                continue

            if existing is not None and existing.extraction_status == "empty":
                counters["skipped_empty"] += 1
                for entry in entries:
                    path_res, _ = self.db.attach_path(
                        file_path=entry.path,
                        content_hash=content_hash,
                        size_bytes=entry.size_bytes,
                        last_modified_utc=entry.last_modified_utc,
                    )
                    if path_res.orphaned_content_hash is not None:
                        counters["gc_documents"] += 1
                        pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                continue

            if (
                existing is not None
                and existing.extraction_status == "error"
                and not retry_errors
            ):
                counters["skipped_error_cached"] += 1
                for entry in entries:
                    path_res, _ = self.db.attach_path(
                        file_path=entry.path,
                        content_hash=content_hash,
                        size_bytes=entry.size_bytes,
                        last_modified_utc=entry.last_modified_utc,
                    )
                    if path_res.orphaned_content_hash is not None:
                        counters["gc_documents"] += 1
                        pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                continue

            # Compute extraction, chunking, and embeddings BEFORE touching DB/FAISS.
            raw_text: str | None = None
            used_entry: ManifestFileEntry | None = None
            vanished_paths: set[str] = set()
            content_failure: IndexingError | None = None
            last_io_error: IndexingError | None = None

            for entry in entries:
                is_allowed, policy_error = _check_entry_within_allowed_roots(
                    entry.path, resolved_allowed_roots
                )
                if not is_allowed:
                    errors.append(
                        IndexingError(
                            path=entry.path,
                            stage="policy",
                            message=policy_error or "Document path is not permitted.",
                            content_hash=None,
                        )
                    )
                    vanished_paths.add(normalize_file_path(entry.path))
                    continue
                try:
                    raw_text = extract_text(entry.path)
                    used_entry = entry
                    break
                except (FileNotFoundError, DocumentExtractionError) as exc:
                    stage_err = IndexingError(
                        path=entry.path,
                        stage="extract",
                        message=str(exc),
                        content_hash=content_hash,
                    )
                    if _is_path_specific_io_error(exc):
                        errors.append(stage_err)
                        last_io_error = stage_err
                        if isinstance(exc, FileNotFoundError):
                            vanished_paths.add(normalize_file_path(entry.path))
                        continue
                    content_failure = stage_err
                    break

            if used_entry is None:
                counters["failed_documents"] += 1
                if content_failure is not None:
                    errors.append(content_failure)
                    self.db.record_non_indexed_document(
                        content_hash=content_hash,
                        size_bytes=entries[0].size_bytes,
                        extension=entries[0].extension,
                        extraction_status="error",
                        error_message=content_failure.message,
                        file_path=entries[0].path,
                        last_modified_utc=entries[0].last_modified_utc,
                    )
                    for extra_entry in entries[1:]:
                        path_res, _ = self.db.attach_path(
                            file_path=extra_entry.path,
                            content_hash=content_hash,
                            size_bytes=extra_entry.size_bytes,
                            last_modified_utc=extra_entry.last_modified_utc,
                        )
                        if path_res.orphaned_content_hash is not None:
                            counters["gc_documents"] += 1
                            pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                elif last_io_error is not None:
                    # All aliases had OS/path errors; keep live aliases attached
                    # only when the failure is not a missing file.
                    non_vanished = [
                        e for e in entries if normalize_file_path(e.path) not in vanished_paths
                    ]
                    if non_vanished:
                        _, path_res, _ = self.db.record_non_indexed_document(
                            content_hash=content_hash,
                            size_bytes=non_vanished[0].size_bytes,
                            extension=non_vanished[0].extension,
                            extraction_status="error",
                            error_message=last_io_error.message,
                            file_path=non_vanished[0].path,
                            last_modified_utc=non_vanished[0].last_modified_utc,
                        )
                        if path_res and path_res.orphaned_content_hash is not None:
                            counters["gc_documents"] += 1
                            pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                        for extra_entry in non_vanished[1:]:
                            p_res, _ = self.db.attach_path(
                                file_path=extra_entry.path,
                                content_hash=content_hash,
                                size_bytes=extra_entry.size_bytes,
                                last_modified_utc=extra_entry.last_modified_utc,
                            )
                            if p_res.orphaned_content_hash is not None:
                                counters["gc_documents"] += 1
                                pending_remove_ids.extend(p_res.orphaned_faiss_ids)
                continue

            assert raw_text is not None
            if not raw_text.strip():
                counters["skipped_empty"] += 1
                _, path_res, _ = self.db.record_non_indexed_document(
                    content_hash=content_hash,
                    size_bytes=used_entry.size_bytes,
                    extension=used_entry.extension,
                    extraction_status="empty",
                    error_message=None,
                    file_path=used_entry.path,
                    last_modified_utc=used_entry.last_modified_utc,
                )
                if path_res and path_res.orphaned_content_hash is not None:
                    counters["gc_documents"] += 1
                    pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                for entry in entries:
                    if entry is used_entry:
                        continue
                    if normalize_file_path(entry.path) in vanished_paths:
                        continue
                    p_res, _ = self.db.attach_path(
                        file_path=entry.path,
                        content_hash=content_hash,
                        size_bytes=entry.size_bytes,
                        last_modified_utc=entry.last_modified_utc,
                    )
                    if p_res.orphaned_content_hash is not None:
                        counters["gc_documents"] += 1
                        pending_remove_ids.extend(p_res.orphaned_faiss_ids)
                continue

            raw_chunks = chunk_text(
                raw_text,
                chunk_size=db_meta.chunk_size,
                overlap=db_meta.chunk_overlap,
            )
            # EmbeddingService strictly rejects whitespace-only chunks.
            chunks = [chunk for chunk in raw_chunks if chunk.strip()]
            if not chunks:
                counters["skipped_empty"] += 1
                _, path_res, _ = self.db.record_non_indexed_document(
                    content_hash=content_hash,
                    size_bytes=used_entry.size_bytes,
                    extension=used_entry.extension,
                    extraction_status="empty",
                    error_message=None,
                    file_path=used_entry.path,
                    last_modified_utc=used_entry.last_modified_utc,
                )
                if path_res and path_res.orphaned_content_hash is not None:
                    counters["gc_documents"] += 1
                    pending_remove_ids.extend(path_res.orphaned_faiss_ids)
                for entry in entries:
                    if entry is used_entry:
                        continue
                    if normalize_file_path(entry.path) in vanished_paths:
                        continue
                    p_res, _ = self.db.attach_path(
                        file_path=entry.path,
                        content_hash=content_hash,
                        size_bytes=entry.size_bytes,
                        last_modified_utc=entry.last_modified_utc,
                    )
                    if p_res.orphaned_content_hash is not None:
                        counters["gc_documents"] += 1
                        pending_remove_ids.extend(p_res.orphaned_faiss_ids)
                continue

            try:
                vectors = self.embedding_service.embed_texts(chunks)
            except ModelLoadError:
                # Never silently mark every document as 'error' if the model cannot load.
                raise
            except Exception as exc:
                counters["failed_documents"] += 1
                errors.append(
                    IndexingError(
                        path=used_entry.path,
                        stage="embed",
                        message=str(exc),
                        content_hash=content_hash,
                    )
                )
                continue

            _, chunk_records, primary_path_res, _ = (
                self.db.register_document_with_chunks(
                    content_hash=content_hash,
                    size_bytes=used_entry.size_bytes,
                    extension=used_entry.extension,
                    chunks=chunks,
                    file_path=used_entry.path,
                    last_modified_utc=used_entry.last_modified_utc,
                )
            )
            counters["newly_indexed"] += 1
            if primary_path_res and primary_path_res.action == "updated":
                counters["updated_documents"] += 1
            if primary_path_res and primary_path_res.orphaned_content_hash is not None:
                counters["gc_documents"] += 1
                pending_remove_ids.extend(primary_path_res.orphaned_faiss_ids)

            for entry in entries:
                if entry is used_entry:
                    continue
                if normalize_file_path(entry.path) in vanished_paths:
                    continue
                alias_res, _ = self.db.attach_path(
                    file_path=entry.path,
                    content_hash=content_hash,
                    size_bytes=entry.size_bytes,
                    last_modified_utc=entry.last_modified_utc,
                )
                self._record_path_update(alias_res, pending_remove_ids, counters)

            pending_add_ids.extend(record.faiss_id for record in chunk_records)
            pending_add_vectors.append(vectors)
            pending_sync_hashes.append(content_hash)
            docs_since_flush += 1

            if docs_since_flush >= self.flush_every:
                added, removed = self._flush_vectors(
                    pending_remove_ids,
                    pending_add_ids,
                    pending_add_vectors,
                    pending_sync_hashes,
                )
                counters["chunks_added"] += added
                counters["vectors_removed"] += removed
                docs_since_flush = 0

        pruning_suppressed = prune_missing and manifest.skipped_entries > 0
        if prune_missing and not pruning_suppressed:
            for path_record in self.db.get_all_paths():
                if not _is_strictly_inside(
                    path_record.file_path, manifest.root_directory
                ):
                    continue
                if path_record.normalized_path in seen_manifest_paths:
                    continue
                rem_res, _ = self.db.remove_path(path_record.file_path)
                if rem_res is not None:
                    counters["removed_paths"] += 1
                    if rem_res.orphaned_content_hash is not None:
                        counters["gc_documents"] += 1
                        pending_remove_ids.extend(rem_res.orphaned_faiss_ids)

        generation_changed = self.db.get_index_meta().generation != generation_before_loop
        added, removed = self._flush_vectors(
            pending_remove_ids,
            pending_add_ids,
            pending_add_vectors,
            pending_sync_hashes,
            force_save=generation_changed,
        )
        counters["chunks_added"] += added
        counters["vectors_removed"] += removed

        return IndexingSummary(
            root_directory=manifest.root_directory,
            total_manifest_files=len(manifest.files),
            eligible_documents=counters["eligible_documents"],
            newly_indexed=counters["newly_indexed"],
            reused_unchanged=counters["reused_unchanged"],
            duplicate_aliases_added=counters["duplicate_aliases_added"],
            updated_documents=counters["updated_documents"],
            removed_paths=counters["removed_paths"],
            gc_documents=counters["gc_documents"],
            skipped_empty=counters["skipped_empty"],
            skipped_error_cached=counters["skipped_error_cached"],
            skipped_unsupported=counters["skipped_unsupported"],
            skipped_hash_error=counters["skipped_hash_error"],
            failed_documents=counters["failed_documents"],
            chunks_added=counters["chunks_added"],
            vectors_removed=counters["vectors_removed"],
            reconciled_on_start=reconciled_on_start,
            pruning_suppressed=pruning_suppressed,
            elapsed_seconds=time.monotonic() - start_time,
            errors=tuple(errors),
        )
