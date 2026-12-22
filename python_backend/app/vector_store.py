"""Persistent FAISS vector store (IndexIDMap2 over IndexFlatIP) for DupDetect AI.

Uses SQLite chunks.faiss_id as the permanent int64 vector ID source of truth,
atomic temp-file replacement with byte serialization (safe for non-ASCII Windows
paths), a separate generation sidecar JSON file, exact ID-set integrity checks,
and incremental reconciliation or full rebuild from SQLite chunk text.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Callable, Sequence

from app.database import MetadataDatabase
from app.schemas import IndexSidecarMeta, IntegrityReport, VectorSearchHit

if TYPE_CHECKING:
    import numpy as np

VECTOR_STORE_SCHEMA_VERSION = "1.0"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384

EmbedFn = Callable[[list[str]], Any]


class VectorStoreError(Exception):
    """Raised when FAISS operations, validation, or persistence fail."""


class VectorStoreMismatchError(VectorStoreError):
    """Raised when FAISS/sidecar model or dimension disagrees with config."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _import_faiss() -> Any:
    try:
        import faiss

        return faiss
    except ImportError as exc:
        raise VectorStoreError(
            "faiss-cpu is not installed. Run: pip install -r python_backend/requirements.txt"
        ) from exc


def _import_numpy() -> Any:
    try:
        import numpy as np

        return np
    except ImportError as exc:
        raise VectorStoreError(
            "numpy is not installed. Run: pip install -r python_backend/requirements.txt"
        ) from exc


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    """Write bytes atomically in the target directory using fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return value


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


class FaissVectorStore:
    """Thread-safe wrapper around faiss.IndexIDMap2(faiss.IndexFlatIP(dim))."""

    def __init__(
        self,
        index_path: str | Path,
        sidecar_path: str | Path,
        *,
        embedding_model: str = DEFAULT_MODEL_NAME,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string.")
        self.embedding_model = embedding_model
        self.embedding_dim = _validate_positive_int(embedding_dim, "embedding_dim")
        self.index_path = Path(index_path)
        self.sidecar_path = Path(sidecar_path)
        self._lock = threading.RLock()
        self._index: Any = None

    def _create_empty_index(self) -> Any:
        faiss = _import_faiss()
        base = faiss.IndexFlatIP(self.embedding_dim)
        return faiss.IndexIDMap2(base)

    def _ensure_index(self) -> Any:
        if self._index is None:
            self._index = self._create_empty_index()
        return self._index

    def _validate_vectors(self, vectors: Any, expected_rows: int) -> np.ndarray:
        np = _import_numpy()
        if not isinstance(vectors, np.ndarray):
            raise TypeError(
                f"vectors must be a numpy.ndarray, got {type(vectors).__name__}."
            )
        if vectors.dtype != np.float32:
            raise ValueError(f"vectors must have dtype float32, got {vectors.dtype}.")
        if not vectors.flags.c_contiguous:
            raise ValueError("vectors must be C-contiguous.")
        if vectors.ndim != 2 or vectors.shape != (expected_rows, self.embedding_dim):
            raise ValueError(
                f"Expected vectors shape ({expected_rows}, {self.embedding_dim}), "
                f"got {vectors.shape}."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain non-finite (NaN or Inf) values.")
        return vectors

    def _validate_ids(self, faiss_ids: Sequence[int] | Any) -> np.ndarray:
        np = _import_numpy()
        if isinstance(faiss_ids, (str, bytes)):
            raise TypeError("faiss_ids must be a 1D sequence/array of integers.")
        try:
            ids = np.asarray(faiss_ids)
        except Exception as exc:
            raise TypeError(f"faiss_ids could not be converted to array: {exc}") from exc

        if ids.ndim != 1:
            raise ValueError(f"faiss_ids must be 1D, got shape {ids.shape}.")
        if ids.size > 0:
            if ids.dtype == np.bool_ or not np.issubdtype(ids.dtype, np.integer):
                raise TypeError(
                    f"faiss_ids must contain integers, got dtype {ids.dtype}."
                )
            ids_i64 = np.ascontiguousarray(ids, dtype=np.int64)
            if (ids_i64 < 0).any():
                raise ValueError("faiss_ids must all be non-negative.")
            return ids_i64
        return np.empty((0,), dtype=np.int64)

    def _extract_ids_from_index(self, index: Any) -> set[int]:
        if int(index.ntotal) == 0:
            return set()
        faiss = _import_faiss()
        raw_ids = faiss.vector_to_array(index.id_map)
        return {int(val) for val in raw_ids}

    @property
    def ntotal(self) -> int:
        with self._lock:
            return int(self._ensure_index().ntotal)

    def get_all_ids(self) -> set[int]:
        """Return the exact set of int64 vector IDs currently stored in FAISS."""
        with self._lock:
            return self._extract_ids_from_index(self._ensure_index())

    def load_sidecar(self) -> IndexSidecarMeta | None:
        """Load and validate sidecar JSON metadata if present."""
        if not self.sidecar_path.exists():
            return None
        try:
            raw_text = self.sidecar_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Sidecar JSON root must be an object.")
            return IndexSidecarMeta.from_dict(parsed)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to read sidecar metadata '{self.sidecar_path}': {exc}"
            ) from exc

    def load(self) -> IndexSidecarMeta | None:
        """Load FAISS index and sidecar from disk using byte I/O (Unicode-safe)."""
        faiss = _import_faiss()
        np = _import_numpy()
        with self._lock:
            sidecar = self.load_sidecar()
            if sidecar is not None:
                if sidecar.embedding_model != self.embedding_model:
                    raise VectorStoreMismatchError(
                        f"Sidecar model mismatch: found '{sidecar.embedding_model}', "
                        f"configured '{self.embedding_model}'."
                    )
                if sidecar.embedding_dim != self.embedding_dim:
                    raise VectorStoreMismatchError(
                        f"Sidecar dimension mismatch: found {sidecar.embedding_dim}, "
                        f"configured {self.embedding_dim}."
                    )

            if not self.index_path.exists():
                self._index = self._create_empty_index()
                return sidecar

            try:
                raw_bytes = self.index_path.read_bytes()
                buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
                loaded = faiss.deserialize_index(buffer)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to load FAISS index '{self.index_path}': {exc}"
                ) from exc

            if int(loaded.d) != self.embedding_dim:
                raise VectorStoreMismatchError(
                    f"FAISS index dimension mismatch: found {loaded.d}, "
                    f"configured {self.embedding_dim}."
                )
            if not hasattr(loaded, "id_map") or not hasattr(loaded, "remove_ids"):
                raise VectorStoreError(
                    "Loaded FAISS index is not an IndexIDMap2-compatible index."
                )

            self._index = loaded
            return sidecar

    def save(self, generation: int) -> IndexSidecarMeta:
        """Atomically persist index.faiss first, then index.meta.json sidecar."""
        gen = _validate_non_negative_int(generation, "generation")
        faiss = _import_faiss()

        with self._lock:
            index = self._ensure_index()
            try:
                serialized = faiss.serialize_index(index)
                index_bytes = serialized.tobytes()
            except Exception as exc:
                raise VectorStoreError(f"Failed to serialize FAISS index: {exc}") from exc

            _atomic_write_bytes(self.index_path, index_bytes)

            meta = IndexSidecarMeta(
                schema_version=VECTOR_STORE_SCHEMA_VERSION,
                generation=gen,
                embedding_model=self.embedding_model,
                embedding_dim=self.embedding_dim,
                ntotal=int(index.ntotal),
                updated_at_utc=_utc_now_iso(),
            )
            sidecar_bytes = (json.dumps(meta.to_dict(), indent=2) + "\n").encode("utf-8")
            _atomic_write_bytes(self.sidecar_path, sidecar_bytes)
            return meta

    def add(self, faiss_ids: Sequence[int] | Any, vectors: Any) -> int:
        """Add vectors with explicit permanent int64 IDs (rejects duplicate IDs)."""
        ids = self._validate_ids(faiss_ids)
        vecs = self._validate_vectors(vectors, expected_rows=int(ids.size))
        if ids.size == 0:
            return 0

        np = _import_numpy()
        if np.unique(ids).size != ids.size:
            raise ValueError("faiss_ids batch contains duplicate IDs.")

        with self._lock:
            index = self._ensure_index()
            existing_ids = self._extract_ids_from_index(index)
            overlap = existing_ids.intersection(int(val) for val in ids)
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Cannot add duplicate FAISS ID(s) already in index: {sample}"
                )
            index.add_with_ids(vecs, ids)
            return int(ids.size)

    def remove(self, faiss_ids: Sequence[int] | Any) -> int:
        """Remove vectors matching the given int64 IDs without shifting other IDs."""
        ids = self._validate_ids(faiss_ids)
        if ids.size == 0:
            return 0

        with self._lock:
            index = self._ensure_index()
            return int(index.remove_ids(ids))

    def search(self, query_vector: Any, top_k: int) -> list[VectorSearchHit]:
        """Search FAISS by inner product (exact cosine similarity for L2-normalized vectors)."""
        k = _validate_positive_int(top_k, "top_k")
        np = _import_numpy()

        if not isinstance(query_vector, np.ndarray):
            raise TypeError(
                f"query_vector must be a numpy.ndarray, got {type(query_vector).__name__}."
            )
        if query_vector.dtype != np.float32:
            raise ValueError(
                f"query_vector must have dtype float32, got {query_vector.dtype}."
            )
        if not query_vector.flags.c_contiguous:
            raise ValueError("query_vector must be C-contiguous.")

        if query_vector.ndim == 1:
            if query_vector.shape != (self.embedding_dim,):
                raise ValueError(
                    f"Expected query shape ({self.embedding_dim},), "
                    f"got {query_vector.shape}."
                )
            query = np.ascontiguousarray(query_vector.reshape(1, self.embedding_dim))
        elif query_vector.ndim == 2:
            if query_vector.shape != (1, self.embedding_dim):
                raise ValueError(
                    f"Expected query shape (1, {self.embedding_dim}), "
                    f"got {query_vector.shape}."
                )
            query = query_vector
        else:
            raise ValueError(
                f"query_vector must be 1D or 2D, got shape {query_vector.shape}."
            )

        if not np.isfinite(query).all():
            raise ValueError("query_vector contains non-finite (NaN or Inf) values.")

        with self._lock:
            index = self._ensure_index()
            total = int(index.ntotal)
            if total == 0:
                return []

            search_k = min(k, total)
            scores, ids = index.search(query, search_k)

        hits: list[VectorSearchHit] = []
        for score, vec_id in zip(scores[0], ids[0]):
            if int(vec_id) == -1:
                continue
            hits.append(VectorSearchHit(faiss_id=int(vec_id), score=float(score)))
        return hits

    def check_integrity(self, db: MetadataDatabase) -> IntegrityReport:
        """Compare actual FAISS ID sets, sidecar metadata, and SQLite state."""
        issues: list[str] = []
        db_meta = db.get_index_meta()

        model_mismatch = db_meta.embedding_model != self.embedding_model
        dimension_mismatch = db_meta.embedding_dim != self.embedding_dim
        if model_mismatch:
            issues.append(
                f"SQLite embedding_model '{db_meta.embedding_model}' != "
                f"store '{self.embedding_model}'."
            )
        if dimension_mismatch:
            issues.append(
                f"SQLite embedding_dim {db_meta.embedding_dim} != "
                f"store {self.embedding_dim}."
            )

        sidecar_generation: int | None = None
        try:
            sidecar = self.load_sidecar()
        except VectorStoreError as exc:
            sidecar = None
            issues.append(str(exc))

        if sidecar is not None:
            sidecar_generation = sidecar.generation
            if sidecar.embedding_model != self.embedding_model:
                model_mismatch = True
                issues.append(
                    f"Sidecar embedding_model '{sidecar.embedding_model}' != "
                    f"store '{self.embedding_model}'."
                )
            if sidecar.embedding_dim != self.embedding_dim:
                dimension_mismatch = True
                issues.append(
                    f"Sidecar embedding_dim {sidecar.embedding_dim} != "
                    f"store {self.embedding_dim}."
                )
            if sidecar.generation != db_meta.generation:
                issues.append(
                    f"Generation mismatch: sidecar={sidecar.generation}, "
                    f"sqlite={db_meta.generation}."
                )
            if sidecar.ntotal != self.ntotal:
                issues.append(
                    f"Sidecar ntotal ({sidecar.ntotal}) != in-memory ntotal ({self.ntotal})."
                )
        elif self.ntotal > 0 or len(db.get_all_faiss_ids()) > 0:
            issues.append("Sidecar metadata file is missing.")

        sqlite_ids = db.get_all_faiss_ids()
        faiss_ids = self.get_all_ids()

        missing_in_faiss = tuple(sorted(sqlite_ids - faiss_ids))
        extra_in_faiss = tuple(sorted(faiss_ids - sqlite_ids))
        if missing_in_faiss:
            issues.append(
                f"{len(missing_in_faiss)} vector ID(s) exist in SQLite but are missing in FAISS."
            )
        if extra_in_faiss:
            issues.append(
                f"{len(extra_in_faiss)} orphan vector ID(s) exist in FAISS but not in SQLite."
            )

        if sqlite_ids and not self.index_path.exists():
            issues.append(f"FAISS index file is missing: {self.index_path}")

        pending_docs = tuple(doc.content_hash for doc in db.get_pending_documents())
        if pending_docs:
            issues.append(
                f"{len(pending_docs)} document(s) remain in vector_state='pending'."
            )

        return IntegrityReport(
            is_consistent=len(issues) == 0,
            sqlite_generation=db_meta.generation,
            sidecar_generation=sidecar_generation,
            missing_in_faiss=missing_in_faiss,
            extra_in_faiss=extra_in_faiss,
            pending_documents=pending_docs,
            model_mismatch=model_mismatch,
            dimension_mismatch=dimension_mismatch,
            issues=tuple(issues),
        )

    def reconcile(
        self,
        db: MetadataDatabase,
        embed_fn: EmbedFn,
        *,
        batch_size: int = 32,
    ) -> IntegrityReport:
        """Incrementally repair FAISS drift using SQLite as the source of truth."""
        bs = _validate_positive_int(batch_size, "batch_size")
        if not callable(embed_fn):
            raise TypeError("embed_fn must be callable.")

        with self._lock:
            report = self.check_integrity(db)
            if report.model_mismatch or report.dimension_mismatch:
                raise VectorStoreMismatchError(
                    "Cannot reconcile when embedding model or dimension disagrees; "
                    "rebuild with the matching model configuration."
                )

            # Compute and validate ALL missing embeddings before mutating self._index
            # so a failure leaves both in-memory and persisted FAISS state unchanged.
            prepared_batches: list[tuple[Any, Any]] = []
            if report.missing_in_faiss:
                missing_chunks = db.get_chunks_by_faiss_ids(report.missing_in_faiss)
                for offset in range(0, len(missing_chunks), bs):
                    batch = missing_chunks[offset : offset + bs]
                    texts = [chunk.chunk_text for chunk in batch]
                    ids = self._validate_ids([chunk.faiss_id for chunk in batch])
                    vectors = self._validate_vectors(
                        embed_fn(texts), expected_rows=int(ids.size)
                    )
                    prepared_batches.append((ids, vectors))

            try:
                if report.extra_in_faiss:
                    self.remove(report.extra_in_faiss)

                for ids, vectors in prepared_batches:
                    self.add(ids, vectors)

                self.save(db.get_index_meta().generation)
            except Exception:
                try:
                    self.load()
                except VectorStoreError:
                    pass
                raise

            db.mark_all_pending_synced()
            return self.check_integrity(db)

    def rebuild_from_database(
        self,
        db: MetadataDatabase,
        embed_fn: EmbedFn,
        *,
        batch_size: int = 32,
    ) -> int:
        """Rebuild a fresh FAISS index completely from SQLite chunks.chunk_text."""
        bs = _validate_positive_int(batch_size, "batch_size")
        if not callable(embed_fn):
            raise TypeError("embed_fn must be callable.")

        db_meta = db.get_index_meta()
        if db_meta.embedding_model != self.embedding_model:
            raise VectorStoreMismatchError(
                f"Cannot rebuild: DB model '{db_meta.embedding_model}' != "
                f"store '{self.embedding_model}'."
            )
        if db_meta.embedding_dim != self.embedding_dim:
            raise VectorStoreMismatchError(
                f"Cannot rebuild: DB dim {db_meta.embedding_dim} != "
                f"store {self.embedding_dim}."
            )

        np = _import_numpy()
        all_chunks = db.get_all_chunks()
        new_index = self._create_empty_index()

        for offset in range(0, len(all_chunks), bs):
            batch = all_chunks[offset : offset + bs]
            texts = [chunk.chunk_text for chunk in batch]
            ids = self._validate_ids([chunk.faiss_id for chunk in batch])
            vectors = self._validate_vectors(embed_fn(texts), expected_rows=int(ids.size))
            if np.unique(ids).size != ids.size:
                raise VectorStoreError("Duplicate faiss_id encountered during rebuild.")
            new_index.add_with_ids(vectors, ids)

        with self._lock:
            self._index = new_index
            self.save(db_meta.generation)
            db.mark_all_pending_synced()
            return int(new_index.ntotal)
