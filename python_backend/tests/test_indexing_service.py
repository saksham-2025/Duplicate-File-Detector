"""Unit and integration tests for app.indexing_service."""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import MetadataDatabase  # noqa: E402
from app.document_extractor import DocumentExtractionError  # noqa: E402
from app.embedding_service import EmbeddingService, ModelLoadError  # noqa: E402
from app.indexing_service import (  # noqa: E402
    IndexingService,
    ManifestValidationError,
    ScanExecutionError,
    _build_subprocess_env,
    _is_strictly_inside,
)
from app.vector_store import FaissVectorStore  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_FAISS = importlib.util.find_spec("faiss") is not None
REPO_ROOT = BACKEND_ROOT.parent
DUPDETECT_EXE = REPO_ROOT / "build" / ("DupDetect.exe" if os.name == "nt" else "DupDetect")

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 4


class FakeEncoder:
    """Deterministic 4-d fake encoder that tracks encode() calls."""

    def __init__(self, dim: int = DIM) -> None:
        self._dim = dim
        self.encode_calls: list[list[str]] = []

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ):
        import numpy as np

        self.encode_calls.append(list(texts))
        rows = []
        for text in texts:
            seed = sum(ord(ch) for ch in text)
            rows.append(
                [
                    float((seed % 11) + 1),
                    float(((seed * 3) % 7) + 1),
                    float(((seed * 5) % 13) + 1),
                    float(((seed * 7) % 17) + 1),
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(
    manifest_path: Path,
    root_dir: Path,
    files: list[dict[str, object]],
    *,
    schema_version: str = "1.0",
    hash_mode: str = "candidates_and_docs",
    skipped_entries: int = 0,
    hash_errors: int = 0,
) -> Path:
    payload = {
        "schema_version": schema_version,
        "scan": {
            "root_directory": str(root_dir),
            "elapsed_seconds": 0.01,
            "hash_mode": hash_mode,
        },
        "stats": {
            "files_scanned": len(files),
            "candidate_files": 0,
            "duplicate_groups": 0,
            "duplicate_files": 0,
            "recoverable_bytes": 0,
            "skipped_entries": skipped_entries,
            "hash_errors": hash_errors,
        },
        "files": files,
        "duplicate_groups": [],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def _file_entry(
    path: Path,
    *,
    sha256: str | None = None,
    hash_status: str = "hashed",
    is_duplicate: bool = False,
    duplicate_group_id: int | None = None,
) -> dict[str, object]:
    if sha256 is None and hash_status == "hashed" and path.is_file():
        sha256 = _sha256_file(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size if path.is_file() else 0,
        "extension": path.suffix.lower(),
        "last_modified_utc": "2026-12-23T00:00:00Z",
        "sha256": sha256,
        "hash_status": hash_status,
        "is_duplicate": is_duplicate,
        "duplicate_group_id": duplicate_group_id,
    }


@unittest.skipUnless(HAS_FAISS and HAS_NUMPY, "faiss-cpu and numpy required")
class TestIndexingService(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)
        self.data_dir = self.temp_path / "data"
        self.db_path = self.data_dir / "metadata.db"
        self.index_path = self.data_dir / "index.faiss"
        self.sidecar_path = self.data_dir / "index.meta.json"
        self.encoder = FakeEncoder(dim=DIM)
        self.db = MetadataDatabase(
            self.db_path,
            embedding_model=MODEL,
            embedding_dim=DIM,
            chunk_size=500,
            chunk_overlap=50,
        )
        self.store = FaissVectorStore(
            self.index_path,
            self.sidecar_path,
            embedding_model=MODEL,
            embedding_dim=DIM,
        )
        self.embedder = EmbeddingService(
            model_name=MODEL,
            encoder_loader=lambda *_: self.encoder,
        )
        self.service = IndexingService(
            self.db,
            self.store,
            self.embedder,
            dupdetect_exe=DUPDETECT_EXE,
            flush_every=2,
        )

    def tearDown(self) -> None:
        self.db.close()
        self._temp_dir.cleanup()

    def test_boundary_safe_path_comparison(self) -> None:
        docs = self.temp_path / "Docs"
        docs_backup = self.temp_path / "DocsBackup"
        self.assertTrue(_is_strictly_inside(str(docs / "a.pdf"), str(docs)))
        self.assertTrue(_is_strictly_inside(str(docs / "sub" / "a.pdf"), str(docs)))
        self.assertFalse(_is_strictly_inside(str(docs), str(docs)))
        self.assertFalse(_is_strictly_inside(str(docs_backup / "a.pdf"), str(docs)))

    def test_manifest_validation_rejects_candidates_only_and_bad_schemas(self) -> None:
        root = self.temp_path / "scan"
        root.mkdir()
        bad_mode = _write_manifest(
            self.temp_path / "m_mode.json", root, [], hash_mode="candidates_only"
        )
        with self.assertRaises(ManifestValidationError):
            self.service.load_and_validate_manifest(bad_mode)

        bad_ver = _write_manifest(
            self.temp_path / "m_ver.json", root, [], schema_version="2.0"
        )
        with self.assertRaises(ManifestValidationError):
            self.service.load_and_validate_manifest(bad_ver)

        bad_json = self.temp_path / "m_corrupt.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(ManifestValidationError):
            self.service.load_and_validate_manifest(bad_json)

        bad_hash = _write_manifest(
            self.temp_path / "m_hash.json",
            root,
            [
                {
                    "path": str(root / "a.txt"),
                    "size_bytes": 5,
                    "extension": ".txt",
                    "last_modified_utc": None,
                    "sha256": "not-a-sha256",
                    "hash_status": "hashed",
                    "is_duplicate": False,
                    "duplicate_group_id": None,
                }
            ],
        )
        with self.assertRaises(ManifestValidationError):
            self.service.load_and_validate_manifest(bad_hash)

    def test_deduplication_and_idempotent_rescan(self) -> None:
        root = self.temp_path / "docs"
        (root / "backup").mkdir(parents=True)
        dup1 = root / "report.txt"
        dup2 = root / "backup" / "report_copy.txt"
        dup1.write_text("Quarterly invoice payment summary text.", encoding="utf-8")
        dup2.write_text("Quarterly invoice payment summary text.", encoding="utf-8")
        ignored = root / "blob.bin"
        ignored.write_bytes(b"\x01\x02\x03")

        manifest = _write_manifest(
            self.temp_path / "m1.json",
            root,
            [
                _file_entry(dup1, is_duplicate=True, duplicate_group_id=1),
                _file_entry(dup2, is_duplicate=True, duplicate_group_id=1),
                _file_entry(ignored, sha256=None, hash_status="skipped_unique_size"),
            ],
        )

        summary1 = self.service.index_manifest(manifest)
        self.assertEqual(summary1.eligible_documents, 2)
        self.assertEqual(summary1.newly_indexed, 1)
        self.assertEqual(summary1.duplicate_aliases_added, 1)
        self.assertEqual(summary1.skipped_unsupported, 1)
        self.assertEqual(len(self.encoder.encode_calls), 1)
        self.assertEqual(self.store.ntotal, 1)
        self.assertEqual(self.db.get_pending_documents(), [])
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

        doc_hash = _sha256_file(dup1)
        self.assertEqual(
            sorted(self.db.get_paths_for_hash(doc_hash)),
            sorted([str(dup1), str(dup2)]),
        )

        # Idempotent rescan: 0 new embeddings, generation unchanged.
        gen_before = self.db.get_index_meta().generation
        self.encoder.encode_calls.clear()
        summary2 = self.service.index_manifest(manifest)
        self.assertEqual(summary2.newly_indexed, 0)
        self.assertEqual(summary2.reused_unchanged, 2)
        self.assertEqual(self.encoder.encode_calls, [])
        self.assertEqual(self.db.get_index_meta().generation, gen_before)

        # Add 3rd exact duplicate later -> alias only, 0 embeddings.
        dup3 = root / "backup" / "report_copy2.txt"
        dup3.write_text("Quarterly invoice payment summary text.", encoding="utf-8")
        manifest3 = _write_manifest(
            self.temp_path / "m3.json",
            root,
            [
                _file_entry(dup1, is_duplicate=True, duplicate_group_id=1),
                _file_entry(dup2, is_duplicate=True, duplicate_group_id=1),
                _file_entry(dup3, is_duplicate=True, duplicate_group_id=1),
            ],
        )
        summary3 = self.service.index_manifest(manifest3)
        self.assertEqual(summary3.newly_indexed, 0)
        self.assertEqual(summary3.duplicate_aliases_added, 1)
        self.assertEqual(self.encoder.encode_calls, [])
        self.assertEqual(len(self.db.get_paths_for_hash(doc_hash)), 3)

        # Search returns matching chunk once with all 3 source_paths.
        q_vec = self.embedder.embed_query("invoice payment summary")
        hits = self.store.search(q_vec, top_k=5)
        results = self.db.get_search_results(hits)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].source_paths), 3)

    def test_whitespace_chunks_empty_and_error_isolation(self) -> None:
        root = self.temp_path / "mixed"
        root.mkdir()
        ws_doc = root / "spaced.txt"
        ws_doc.write_text("alpha" + (" " * 1200) + "omega", encoding="utf-8")
        empty_doc = root / "empty.txt"
        empty_doc.write_text("   \n\t  ", encoding="utf-8")
        bad_utf8 = root / "corrupt.txt"
        bad_utf8.write_bytes(b"\xff\xfe\x80\x81")
        good_doc = root / "good.txt"
        good_doc.write_text("Valid document text for indexing.", encoding="utf-8")

        manifest = _write_manifest(
            self.temp_path / "mixed.json",
            root,
            [
                _file_entry(ws_doc),
                _file_entry(empty_doc),
                _file_entry(bad_utf8),
                _file_entry(good_doc),
            ],
        )

        summary = self.service.index_manifest(manifest)
        self.assertEqual(summary.newly_indexed, 2)
        self.assertEqual(summary.skipped_empty, 1)
        self.assertEqual(summary.failed_documents, 1)
        self.assertEqual(len(summary.errors), 1)
        self.assertEqual(self.db.get_document(_sha256_file(empty_doc)).extraction_status, "empty")
        self.assertEqual(self.db.get_document(_sha256_file(bad_utf8)).extraction_status, "error")
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

        # Rescan skips cached error doc without retrying unless retry_errors=True.
        summary2 = self.service.index_manifest(manifest)
        self.assertEqual(summary2.skipped_error_cached, 1)
        self.assertEqual(summary2.skipped_empty, 1)
        self.assertEqual(summary2.failed_documents, 0)

        # Fix bad_utf8? Wait: same hash stays 'error' on retry_errors=True (still invalid bytes).
        summary3 = self.service.index_manifest(manifest, retry_errors=True)
        self.assertEqual(summary3.failed_documents, 1)

    def test_alias_fallback_when_first_duplicate_missing(self) -> None:
        root = self.temp_path / "alias_fb"
        root.mkdir()
        missing_first = root / "a_vanished.txt"
        live_second = root / "b_live.txt"
        live_second.write_text("Content survives via second copy.", encoding="utf-8")
        shared_hash = _sha256_file(live_second)

        manifest = _write_manifest(
            self.temp_path / "fb.json",
            root,
            [
                {
                    "path": str(missing_first),
                    "size_bytes": live_second.stat().st_size,
                    "extension": ".txt",
                    "last_modified_utc": "2026-12-23T00:00:00Z",
                    "sha256": shared_hash,
                    "hash_status": "hashed",
                    "is_duplicate": True,
                    "duplicate_group_id": 1,
                },
                _file_entry(live_second, is_duplicate=True, duplicate_group_id=1),
            ],
        )

        summary = self.service.index_manifest(manifest)
        self.assertEqual(summary.newly_indexed, 1)
        self.assertEqual(summary.failed_documents, 0)
        self.assertEqual(len(summary.errors), 1)
        self.assertEqual(self.db.get_paths_for_hash(shared_hash), [str(live_second)])

    def test_modified_file_and_scoped_pruning(self) -> None:
        docs_dir = self.temp_path / "Docs"
        sibling_dir = self.temp_path / "DocsBackup"
        docs_dir.mkdir()
        sibling_dir.mkdir()

        f_keep = docs_dir / "keep.txt"
        f_del = docs_dir / "delete_me.txt"
        f_sib = sibling_dir / "sibling.txt"
        f_hash_err = docs_dir / "temp_locked.txt"

        f_keep.write_text("Original keep content.", encoding="utf-8")
        f_del.write_text("Delete me content.", encoding="utf-8")
        f_sib.write_text("Sibling prefix-trap content.", encoding="utf-8")
        f_hash_err.write_text("Protected on hash error.", encoding="utf-8")

        m_docs1 = _write_manifest(
            self.temp_path / "docs1.json",
            docs_dir,
            [_file_entry(f_keep), _file_entry(f_del), _file_entry(f_hash_err)],
        )
        m_sib = _write_manifest(
            self.temp_path / "sib.json", sibling_dir, [_file_entry(f_sib)]
        )
        self.service.index_manifest(m_docs1)
        self.service.index_manifest(m_sib)
        self.assertEqual(self.store.ntotal, 4)

        old_keep_hash = _sha256_file(f_keep)
        f_keep.write_text("Updated keep content version 2.", encoding="utf-8")
        m_docs2_skip = _write_manifest(
            self.temp_path / "docs2_skip.json",
            docs_dir,
            [
                _file_entry(f_keep),
                _file_entry(f_hash_err, sha256=None, hash_status="error"),
            ],
            skipped_entries=1,
            hash_errors=1,
        )
        # skipped_entries > 0 suppresses pruning!
        sum_skip = self.service.index_manifest(m_docs2_skip)
        self.assertTrue(sum_skip.pruning_suppressed)
        self.assertEqual(sum_skip.removed_paths, 0)
        self.assertIsNone(self.db.get_document(old_keep_hash))
        self.assertIsNotNone(self.db.get_path_record(str(f_del)))
        self.assertIsNotNone(self.db.get_path_record(str(f_hash_err)))

        # With skipped_entries == 0: f_del pruned, f_hash_err protected, sibling untouched!
        m_docs3 = _write_manifest(
            self.temp_path / "docs3.json",
            docs_dir,
            [
                _file_entry(f_keep),
                _file_entry(f_hash_err, sha256=None, hash_status="error"),
            ],
            skipped_entries=0,
            hash_errors=1,
        )
        sum_prune = self.service.index_manifest(m_docs3)
        self.assertFalse(sum_prune.pruning_suppressed)
        self.assertEqual(sum_prune.removed_paths, 1)
        self.assertEqual(sum_prune.gc_documents, 1)
        self.assertIsNone(self.db.get_path_record(str(f_del)))
        self.assertIsNotNone(self.db.get_path_record(str(f_hash_err)))
        self.assertIsNotNone(self.db.get_path_record(str(f_sib)))
        self.assertEqual(self.store.ntotal, 3)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_failed_save_leaves_pending_and_reconciles_on_recovery(self) -> None:
        root = self.temp_path / "crash"
        root.mkdir()
        doc1 = root / "first.txt"
        doc2 = root / "second.txt"
        doc1.write_text("First document committed cleanly.", encoding="utf-8")
        doc2.write_text("Second document interrupted at save.", encoding="utf-8")

        m1 = _write_manifest(self.temp_path / "c1.json", root, [_file_entry(doc1)])
        self.service.index_manifest(m1)
        self.assertEqual(self.store.ntotal, 1)

        m2 = _write_manifest(
            self.temp_path / "c2.json", root, [_file_entry(doc1), _file_entry(doc2)]
        )
        with mock.patch.object(self.store, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.service.index_manifest(m2)

        # doc2 MUST remain 'pending' and previous on-disk index preserved (ntotal == 1).
        doc2_hash = _sha256_file(doc2)
        self.assertEqual(self.db.get_document(doc2_hash).vector_state, "pending")
        self.assertEqual(self.store.ntotal, 1)

        # Recovery reconciles missing doc2 vector from SQLite chunk_text.
        report = self.service.ensure_consistent()
        self.assertTrue(report.is_consistent)
        self.assertEqual(self.store.ntotal, 2)
        self.assertEqual(self.db.get_document(doc2_hash).vector_state, "synced")

    def test_failed_rebuild_preserves_existing_index(self) -> None:
        root = self.temp_path / "reb"
        root.mkdir()
        doc = root / "a.txt"
        doc.write_text("Keep this vector safe.", encoding="utf-8")
        m = _write_manifest(self.temp_path / "reb.json", root, [_file_entry(doc)])
        self.service.index_manifest(m)
        original_ids = self.store.get_all_ids()

        with mock.patch.object(
            self.embedder, "embed_texts", side_effect=RuntimeError("boom")
        ):
            with self.assertRaises(RuntimeError):
                self.service.rebuild_index()

        self.assertEqual(self.store.get_all_ids(), original_ids)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

        # Explicit rebuild succeeds after corrupting index.faiss.
        self.index_path.write_bytes(b"corrupt!")
        rebuilt = self.service.rebuild_index()
        self.assertEqual(rebuilt, 1)
        self.assertEqual(self.store.get_all_ids(), original_ids)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_model_load_error_propagates_without_marking_docs_error(self) -> None:
        root = self.temp_path / "nomodel"
        root.mkdir()
        doc = root / "a.txt"
        doc.write_text("Should not be marked error.", encoding="utf-8")
        m = _write_manifest(self.temp_path / "nm.json", root, [_file_entry(doc)])

        broken_embedder = EmbeddingService(
            model_name=MODEL,
            encoder_loader=lambda *_: (_ for _ in ()).throw(ImportError("missing")),
        )
        svc = IndexingService(
            self.db,
            self.store,
            broken_embedder,
            dupdetect_exe=DUPDETECT_EXE,
        )
        with self.assertRaises(ModelLoadError):
            svc.index_manifest(m)

        self.assertIsNone(self.db.get_document(_sha256_file(doc)))

    def test_run_scan_subprocess_arguments_and_errors(self) -> None:
        fake_exe = self.temp_path / "DupDetect.exe"
        fake_exe.write_bytes(b"")
        svc = IndexingService(
            self.db,
            self.store,
            self.embedder,
            dupdetect_exe=fake_exe,
            scan_timeout_seconds=10.0,
        )
        out_dir = self.temp_path / "scan_out"
        target_dir = self.temp_path / "target"

        def ok_run(cmd, **kwargs):
            self.assertFalse(kwargs["shell"])
            self.assertIn("--hash-docs", cmd)
            self.assertIn("--report", cmd)
            self.assertIn("--json", cmd)
            json_idx = cmd.index("--json")
            Path(cmd[json_idx + 1]).write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with mock.patch("app.indexing_service.subprocess.run", side_effect=ok_run):
            result_path = svc.run_scan(target_dir, output_dir=out_dir)
        self.assertEqual(result_path, out_dir / "manifest.json")

        with mock.patch(
            "app.indexing_service.subprocess.run",
            return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="bad dir"),
        ):
            with self.assertRaises(ScanExecutionError):
                svc.run_scan(target_dir, output_dir=out_dir)

        with mock.patch(
            "app.indexing_service.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="DupDetect", timeout=10.0),
        ):
            with self.assertRaises(ScanExecutionError):
                svc.run_scan(target_dir, output_dir=out_dir)

        missing_svc = IndexingService(
            self.db,
            self.store,
            self.embedder,
            dupdetect_exe=self.temp_path / "missing.exe",
        )
        with self.assertRaises(ScanExecutionError):
            missing_svc.run_scan(target_dir, output_dir=out_dir)

        # Verify env helper does not duplicate existing PATH entries.
        env = _build_subprocess_env([self.temp_path])
        self.assertIn(str(self.temp_path), env.get("PATH", env.get("Path", "")))

    @unittest.skipUnless(DUPDETECT_EXE.is_file(), "build/DupDetect.exe not present")
    def test_end_to_end_index_directory_with_real_dupdetect(self) -> None:
        root = self.temp_path / "e2e_docs"
        (root / "backup").mkdir(parents=True)
        (root / "a.txt").write_text("DupDetect end to end duplicate text.", encoding="utf-8")
        (root / "backup" / "a_copy.txt").write_text(
            "DupDetect end to end duplicate text.", encoding="utf-8"
        )
        (root / "unique.txt").write_text("Unique document text.", encoding="utf-8")
        (root / "skip.bin").write_bytes(b"\x00\x01\x02")

        repo_report = REPO_ROOT / "duplicate_report.txt"
        report_before = repo_report.read_bytes() if repo_report.is_file() else None

        summary = self.service.index_directory(root)
        self.assertEqual(summary.total_manifest_files, 4)
        self.assertEqual(summary.eligible_documents, 3)
        self.assertEqual(summary.newly_indexed, 2)
        self.assertEqual(summary.duplicate_aliases_added, 1)
        self.assertEqual(summary.skipped_unsupported, 1)
        self.assertEqual(self.store.ntotal, 2)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

        # Ensure repository duplicate_report.txt was not touched.
        report_after = repo_report.read_bytes() if repo_report.is_file() else None
        self.assertEqual(report_after, report_before)

    def test_manifest_rejects_duplicate_normalized_paths(self) -> None:
        root = self.temp_path / "dup_manifest"
        root.mkdir()
        same_path = root / "report.txt"
        same_path.write_text("content v1", encoding="utf-8")
        conflicting_hash = "d" * 64

        manifest = _write_manifest(
            self.temp_path / "dup_path.json",
            root,
            [
                _file_entry(same_path, sha256=_sha256_file(same_path)),
                {
                    "path": str(root / "REPORT.TXT") if sys.platform == "win32" else str(same_path),
                    "size_bytes": 10,
                    "extension": ".txt",
                    "last_modified_utc": "2026-12-23T00:00:00Z",
                    "sha256": conflicting_hash,
                    "hash_status": "hashed",
                    "is_duplicate": False,
                    "duplicate_group_id": None,
                },
            ],
        )
        with self.assertRaises(ManifestValidationError):
            self.service.load_and_validate_manifest(manifest)

    def test_flush_vectors_skips_ids_scheduled_for_removal(self) -> None:
        import numpy as np

        vec_block_1 = np.asarray(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
        )
        vec_block_2 = np.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)

        pending_remove = [10]
        pending_add_ids = [10, 11, 12]
        pending_add_vectors = [vec_block_1, vec_block_2]
        pending_sync_hashes: list[str] = []

        added, removed = self.service._flush_vectors(
            pending_remove,
            pending_add_ids,
            pending_add_vectors,
            pending_sync_hashes,
        )
        self.assertEqual(added, 2)
        self.assertEqual(removed, 0)
        self.assertEqual(self.store.get_all_ids(), {11, 12})

    def test_concurrent_index_directory_serializes_scan_and_index(self) -> None:
        root = self.temp_path / "concurrent"
        root.mkdir()
        doc1 = root / "doc1.txt"
        doc2 = root / "doc2.txt"
        doc1.write_text("First file content.", encoding="utf-8")
        doc2.write_text("Second file content.", encoding="utf-8")

        thread_a_in_scan = threading.Event()
        release_thread_a = threading.Event()
        events: list[str] = []
        events_lock = threading.Lock()

        def controlled_scan(target_dir: str | Path, *, output_dir: Path) -> Path:
            label = threading.current_thread().name
            with events_lock:
                events.append(f"{label}:scan_start")
            if label == "thread_a":
                thread_a_in_scan.set()
                release_thread_a.wait(timeout=5.0)
                manifest_files = [_file_entry(doc1)]
            else:
                manifest_files = [_file_entry(doc1), _file_entry(doc2)]
            manifest_path = _write_manifest(
                output_dir / "manifest.json", Path(target_dir), manifest_files
            )
            with events_lock:
                events.append(f"{label}:scan_end")
            return manifest_path

        def run_worker(name: str):
            threading.current_thread().name = name
            return self.service.index_directory(root)

        with mock.patch.object(self.service, "run_scan", side_effect=controlled_scan):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_a = pool.submit(run_worker, "thread_a")
                self.assertTrue(thread_a_in_scan.wait(timeout=2.0))
                fut_b = pool.submit(run_worker, "thread_b")
                # Give thread_b a moment; it must remain blocked on _write_lock.
                self.assertFalse(fut_b.done())
                with events_lock:
                    self.assertNotIn("thread_b:scan_start", events)
                release_thread_a.set()
                fut_a.result(timeout=5.0)
                fut_b.result(timeout=5.0)

        # Thread A completed scan before Thread B even began scanning (no stale manifest!).
        self.assertLess(
            events.index("thread_a:scan_end"), events.index("thread_b:scan_start")
        )
        self.assertIsNotNone(self.db.get_path_record(str(doc1)))
        self.assertIsNotNone(self.db.get_path_record(str(doc2)))
        self.assertEqual(self.store.ntotal, 2)

        # Lock must be released even when run_scan raises.
        with mock.patch.object(
            self.service, "run_scan", side_effect=ScanExecutionError("scan failed")
        ):
            with self.assertRaises(ScanExecutionError):
                self.service.index_directory(root)
        self.assertTrue(self.service._write_lock.acquire(blocking=False))
        self.service._write_lock.release()

    def test_modified_file_preserves_old_vector_when_duplicate_exists(self) -> None:
        root = self.temp_path / "mod_dup"
        root.mkdir()
        file_a = root / "a.txt"
        file_b = root / "b.txt"
        file_a.write_text("Shared original version.", encoding="utf-8")
        file_b.write_text("Shared original version.", encoding="utf-8")
        old_hash = _sha256_file(file_a)

        m1 = _write_manifest(
            self.temp_path / "md1.json",
            root,
            [
                _file_entry(file_a, is_duplicate=True, duplicate_group_id=1),
                _file_entry(file_b, is_duplicate=True, duplicate_group_id=1),
            ],
        )
        self.service.index_manifest(m1)
        old_ids = self.store.get_all_ids()
        self.assertEqual(len(old_ids), 1)

        # Modify file_a while file_b still holds the old content hash.
        file_a.write_text("Modified version only in a.txt.", encoding="utf-8")
        new_hash = _sha256_file(file_a)
        m2 = _write_manifest(
            self.temp_path / "md2.json",
            root,
            [_file_entry(file_a), _file_entry(file_b)],
        )
        summary = self.service.index_manifest(m2)
        self.assertEqual(summary.gc_documents, 0)
        self.assertEqual(summary.vectors_removed, 0)
        self.assertEqual(self.store.ntotal, 2)
        self.assertTrue(old_ids.issubset(self.store.get_all_ids()))
        self.assertEqual(self.db.get_paths_for_hash(old_hash), [str(file_b)])
        self.assertEqual(self.db.get_paths_for_hash(new_hash), [str(file_a)])
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_multi_batch_flush_failure_and_recovery(self) -> None:
        root = self.temp_path / "multibatch"
        root.mkdir()
        docs = []
        for idx in range(4):
            doc = root / f"doc_{idx}.txt"
            doc.write_text(f"Document payload number {idx}.", encoding="utf-8")
            docs.append(doc)

        manifest = _write_manifest(
            self.temp_path / "mb.json", root, [_file_entry(d) for d in docs]
        )

        # flush_every=2 -> save call #1 persists docs 0 & 1; save call #2 fails on docs 2 & 3.
        real_save = self.store.save
        save_calls = 0

        def fail_second_save(generation: int):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 2:
                raise OSError("disk full on batch 2")
            return real_save(generation)

        with mock.patch.object(self.store, "save", side_effect=fail_second_save):
            with self.assertRaises(OSError):
                self.service.index_manifest(manifest)

        # Batch 1 stayed synced; batch 2 stayed pending; memory rolled back to batch 1.
        self.assertEqual(self.db.get_document(_sha256_file(docs[0])).vector_state, "synced")
        self.assertEqual(self.db.get_document(_sha256_file(docs[1])).vector_state, "synced")
        self.assertEqual(self.db.get_document(_sha256_file(docs[2])).vector_state, "pending")
        self.assertEqual(self.db.get_document(_sha256_file(docs[3])).vector_state, "pending")
        self.assertEqual(self.store.ntotal, 2)

        # Recovery through index_manifest() reconciles missing batch 2 vectors.
        recovery_summary = self.service.index_manifest(manifest)
        self.assertTrue(recovery_summary.reconciled_on_start)
        self.assertEqual(recovery_summary.newly_indexed, 0)
        self.assertEqual(recovery_summary.reused_unchanged, 4)
        self.assertEqual(self.store.ntotal, 4)
        self.assertEqual(self.db.get_pending_documents(), [])
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_retry_errors_recovers_from_transient_extraction_failure(self) -> None:
        root = self.temp_path / "transient"
        root.mkdir()
        doc = root / "flaky.txt"
        doc.write_text("Recovered after transient failure.", encoding="utf-8")
        manifest = _write_manifest(
            self.temp_path / "flaky.json", root, [_file_entry(doc)]
        )

        # First run: simulated transient DocumentExtractionError (no OS cause).
        with mock.patch(
            "app.indexing_service.extract_text",
            side_effect=DocumentExtractionError("transient parser glitch"),
        ):
            s1 = self.service.index_manifest(manifest)
        self.assertEqual(s1.failed_documents, 1)
        self.assertEqual(self.db.get_document(_sha256_file(doc)).extraction_status, "error")

        # Default rescan skips cached error.
        s2 = self.service.index_manifest(manifest)
        self.assertEqual(s2.skipped_error_cached, 1)
        self.assertEqual(s2.newly_indexed, 0)

        # retry_errors=True recovers and indexes the document cleanly.
        s3 = self.service.index_manifest(manifest, retry_errors=True)
        self.assertEqual(s3.newly_indexed, 1)
        self.assertEqual(s3.failed_documents, 0)
        self.assertEqual(self.db.get_document(_sha256_file(doc)).extraction_status, "indexed")
        self.assertEqual(self.db.get_document(_sha256_file(doc)).vector_state, "synced")
        self.assertEqual(self.store.ntotal, 1)

    def test_real_pdf_and_docx_indexing(self) -> None:
        from docx import Document
        from test_document_extractor import _build_minimal_pdf

        root = self.temp_path / "rich_docs"
        root.mkdir()

        pdf_path = root / "invoice.pdf"
        pdf_path.write_bytes(_build_minimal_pdf("Annual software license invoice"))

        docx_path = root / "notes.docx"
        document = Document()
        document.add_paragraph("Project architecture meeting notes.")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Milestone"
        table.cell(0, 1).text = "Complete"
        document.save(str(docx_path))

        manifest = _write_manifest(
            self.temp_path / "rich.json",
            root,
            [_file_entry(pdf_path), _file_entry(docx_path)],
        )
        summary = self.service.index_manifest(manifest)
        self.assertEqual(summary.eligible_documents, 2)
        self.assertEqual(summary.newly_indexed, 2)
        self.assertEqual(summary.failed_documents, 0)
        self.assertEqual(self.store.ntotal, 2)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

        pdf_chunks = self.db.get_chunks_for_document(_sha256_file(pdf_path))
        docx_chunks = self.db.get_chunks_for_document(_sha256_file(docx_path))
        self.assertIn("Annual software license invoice", pdf_chunks[0].chunk_text)
        self.assertIn("Project architecture meeting notes.", docx_chunks[0].chunk_text)
        self.assertIn("Milestone | Complete", docx_chunks[0].chunk_text)

    def test_relative_target_dir_resolved_in_run_scan(self) -> None:
        fake_exe = self.temp_path / "DupDetect.exe"
        fake_exe.write_bytes(b"")
        rel_dir = self.temp_path / "rel_target"
        rel_dir.mkdir()
        out_dir = self.temp_path / "rel_out"

        svc = IndexingService(
            self.db,
            self.store,
            self.embedder,
            dupdetect_exe=fake_exe,
        )
        captured_dir: list[str] = []

        def capture_run(cmd, **kwargs):
            dir_idx = cmd.index("--dir")
            captured_dir.append(cmd[dir_idx + 1])
            json_idx = cmd.index("--json")
            Path(cmd[json_idx + 1]).write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        prev_cwd = Path.cwd()
        try:
            os.chdir(self.temp_path)
            with mock.patch("app.indexing_service.subprocess.run", side_effect=capture_run):
                svc.run_scan("rel_target", output_dir=out_dir)
        finally:
            os.chdir(prev_cwd)

        self.assertEqual(captured_dir, [str(rel_dir.resolve())])

    def test_allowed_roots_blocks_escape_symlink_and_allows_inside_files(self) -> None:
        allowed = self.temp_path / "allowed"
        allowed.mkdir()
        outside = self.temp_path / "outside"
        outside.mkdir()

        normal = allowed / "normal.txt"
        normal.write_text("Normal permitted document content.", encoding="utf-8")

        inside_target = allowed / "target.txt"
        inside_target.write_text("Target inside allowed root.", encoding="utf-8")

        # Simulated regular-file symlinks so this regression test runs reliably
        # even on Windows accounts without symlink creation privileges.
        inside_link = allowed / "inside_link.txt"
        inside_link.write_text("Target inside allowed root.", encoding="utf-8")

        outside_secret = outside / "secret.txt"
        outside_secret.write_text("TOP SECRET OUTSIDE DATA", encoding="utf-8")

        escape_link = allowed / "escape_link.txt"
        escape_link.write_text("placeholder", encoding="utf-8")

        # Also test duplicate-hash escape: same SHA-256 as normal.txt must not
        # attach an out-of-root alias to the existing document record.
        escape_dup = allowed / "escape_dup.txt"
        escape_dup.write_text("Normal permitted document content.", encoding="utf-8")

        manifest = _write_manifest(
            self.temp_path / "allowed_roots.json",
            allowed,
            [
                _file_entry(normal),
                _file_entry(inside_target),
                _file_entry(inside_link),
                _file_entry(escape_link),
                _file_entry(escape_dup),
            ],
        )

        real_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self == escape_link or path_self == escape_dup:
                return real_resolve(outside_secret, strict=strict)
            if path_self == inside_link:
                return real_resolve(inside_target, strict=strict)
            return real_resolve(path_self, strict=strict)

        extracted_paths: list[str] = []
        from app import indexing_service as idx_mod

        real_extract = idx_mod.extract_text

        def spy_extract(file_path: str) -> str:
            extracted_paths.append(file_path)
            return real_extract(file_path)

        with (
            mock.patch.object(Path, "resolve", autospec=True, side_effect=fake_resolve),
            mock.patch("app.indexing_service.extract_text", side_effect=spy_extract),
        ):
            summary = self.service.index_manifest(manifest, allowed_roots=[allowed])

        self.assertEqual(summary.eligible_documents, 5)
        self.assertEqual(summary.newly_indexed, 2)
        self.assertEqual(summary.duplicate_aliases_added, 1)
        self.assertEqual(summary.failed_documents, 2)
        self.assertEqual(len(summary.errors), 2)
        for err in summary.errors:
            self.assertEqual(err.stage, "policy")
            self.assertIsNone(err.content_hash)
            self.assertEqual(
                err.message,
                "Document resolved path is outside permitted scan roots.",
            )
            self.assertNotIn(str(outside).lower(), err.message.lower())
            self.assertNotIn("secret", err.message.lower())

        self.assertNotIn(str(escape_link), extracted_paths)
        self.assertNotIn(str(escape_dup), extracted_paths)
        self.assertNotIn(str(outside_secret), extracted_paths)
        self.assertIsNone(self.db.get_document(_sha256_file(outside_secret)))
        stored_paths = {rec.file_path for rec in self.db.get_all_paths()}
        self.assertIn(str(normal), stored_paths)
        self.assertIn(str(inside_target), stored_paths)
        self.assertIn(str(inside_link), stored_paths)
        self.assertNotIn(str(escape_link), stored_paths)
        self.assertNotIn(str(escape_dup), stored_paths)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_allowed_roots_handles_resolution_error_safely(self) -> None:
        allowed = self.temp_path / "allowed_err"
        allowed.mkdir()
        bad_doc = allowed / "broken.txt"
        bad_doc.write_text("content", encoding="utf-8")

        manifest = _write_manifest(
            self.temp_path / "resolve_err.json",
            allowed,
            [_file_entry(bad_doc)],
        )

        real_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self == bad_doc:
                raise PermissionError("C:\\secret\\denied target")
            return real_resolve(path_self, strict=strict)

        with (
            mock.patch.object(Path, "resolve", autospec=True, side_effect=fake_resolve),
            mock.patch("app.indexing_service.extract_text") as mock_extract,
        ):
            summary = self.service.index_manifest(manifest, allowed_roots=[allowed])

        mock_extract.assert_not_called()
        self.assertEqual(summary.newly_indexed, 0)
        self.assertEqual(summary.failed_documents, 1)
        self.assertEqual(len(summary.errors), 1)
        self.assertEqual(summary.errors[0].stage, "policy")
        self.assertIsNone(summary.errors[0].content_hash)
        self.assertNotIn("secret", summary.errors[0].message.lower())
        self.assertEqual(self.store.ntotal, 0)

    def test_allowed_roots_prunes_path_replaced_by_escape_symlink(self) -> None:
        allowed = self.temp_path / "allowed_prune"
        allowed.mkdir()
        outside = self.temp_path / "outside_prune"
        outside.mkdir()

        doc = allowed / "doc.txt"
        doc.write_text("Original permitted content.", encoding="utf-8")
        outside_secret = outside / "secret.txt"
        outside_secret.write_text("Outside secret content.", encoding="utf-8")

        manifest = _write_manifest(
            self.temp_path / "prune_escape.json",
            allowed,
            [_file_entry(doc)],
        )
        s1 = self.service.index_manifest(manifest, allowed_roots=[allowed])
        self.assertEqual(s1.newly_indexed, 1)
        self.assertEqual(self.store.ntotal, 1)

        real_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self == doc:
                return real_resolve(outside_secret, strict=strict)
            return real_resolve(path_self, strict=strict)

        with mock.patch.object(Path, "resolve", autospec=True, side_effect=fake_resolve):
            s2 = self.service.index_manifest(manifest, allowed_roots=[allowed])

        self.assertEqual(s2.removed_paths, 1)
        self.assertEqual(s2.gc_documents, 1)
        self.assertEqual(s2.vectors_removed, 1)
        self.assertEqual(s2.failed_documents, 1)
        self.assertEqual(self.store.ntotal, 0)
        self.assertTrue(self.store.check_integrity(self.db).is_consistent)

    def test_allowed_roots_real_symlinks_when_os_permits(self) -> None:
        allowed = self.temp_path / "real_allowed"
        allowed.mkdir()
        outside = self.temp_path / "real_outside"
        outside.mkdir()

        inside_target = allowed / "inside.txt"
        inside_target.write_text("Permitted symlink target.", encoding="utf-8")
        outside_target = outside / "secret.txt"
        outside_target.write_text("Secret outside target.", encoding="utf-8")

        inside_link = allowed / "inside_link.txt"
        outside_link = allowed / "outside_link.txt"
        try:
            os.symlink(inside_target, inside_link)
            os.symlink(outside_target, outside_link)
        except OSError as exc:
            self.skipTest(f"OS does not permit creating file symlinks: {exc}")

        manifest = _write_manifest(
            self.temp_path / "real_symlinks.json",
            allowed,
            [
                _file_entry(inside_target),
                _file_entry(inside_link),
                _file_entry(outside_link),
            ],
        )
        summary = self.service.index_manifest(manifest, allowed_roots=[allowed])
        self.assertEqual(summary.newly_indexed, 1)
        self.assertEqual(summary.duplicate_aliases_added, 1)
        self.assertEqual(summary.failed_documents, 1)
        self.assertEqual(summary.errors[0].stage, "policy")
        self.assertIsNone(self.db.get_document(_sha256_file(outside_target)))


if __name__ == "__main__":
    unittest.main()
