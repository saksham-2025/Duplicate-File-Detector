"""Unit tests for app.vector_store (FAISS IndexIDMap2 + atomic persistence + recovery)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import MetadataDatabase  # noqa: E402
from app.schemas import IndexSidecarMeta  # noqa: E402
from app.vector_store import (  # noqa: E402
    FaissVectorStore,
    VectorStoreError,
    VectorStoreMismatchError,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_FAISS = importlib.util.find_spec("faiss") is not None

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 4
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def _unit_vectors(rows: list[list[float]]):
    import numpy as np

    arr = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def _synthetic_embed(texts: list[str]):
    rows: list[list[float]] = []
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
    return _unit_vectors(rows)


class TestVectorStoreValidation(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_invalid_constructor_args(self) -> None:
        idx = self.temp_path / "index.faiss"
        sidecar = self.temp_path / "index.meta.json"
        with self.assertRaises(ValueError):
            FaissVectorStore(idx, sidecar, embedding_model="  ", embedding_dim=DIM)
        for bad_dim in (0, -4):
            with self.assertRaises(ValueError):
                FaissVectorStore(idx, sidecar, embedding_dim=bad_dim)
        for bad_type in (True, False, 4.0, "4"):
            with self.assertRaises(TypeError):
                FaissVectorStore(idx, sidecar, embedding_dim=bad_type)  # type: ignore[arg-type]

    def test_sidecar_schema_validation(self) -> None:
        with self.assertRaises(ValueError):
            IndexSidecarMeta.from_dict({"generation": 1})
        with self.assertRaises(ValueError):
            IndexSidecarMeta.from_dict(
                {
                    "schema_version": "1.0",
                    "generation": -1,
                    "embedding_model": MODEL,
                    "embedding_dim": DIM,
                    "ntotal": 0,
                    "updated_at_utc": "2026-12-23T00:00:00Z",
                }
            )


@unittest.skipUnless(
    HAS_FAISS and HAS_NUMPY,
    "faiss-cpu and numpy are not installed in the current environment",
)
class TestFaissVectorStore(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)
        self.index_path = self.temp_path / "index.faiss"
        self.sidecar_path = self.temp_path / "index.meta.json"
        self.db_path = self.temp_path / "metadata.db"

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def _make_store(
        self,
        *,
        index_path: Path | None = None,
        sidecar_path: Path | None = None,
        model: str = MODEL,
        dim: int = DIM,
    ) -> FaissVectorStore:
        return FaissVectorStore(
            index_path or self.index_path,
            sidecar_path or self.sidecar_path,
            embedding_model=model,
            embedding_dim=dim,
        )

    def _make_db(self) -> MetadataDatabase:
        return MetadataDatabase(
            self.db_path,
            embedding_model=MODEL,
            embedding_dim=DIM,
            chunk_size=1000,
            chunk_overlap=200,
        )

    def test_add_search_remove_and_sentinel_filtering(self) -> None:
        store = self._make_store()
        vecs = _unit_vectors(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.8, 0.6, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        added = store.add([10, 20, 30], vecs)
        self.assertEqual(added, 3)
        self.assertEqual(store.ntotal, 3)
        self.assertEqual(store.get_all_ids(), {10, 20, 30})

        query = _unit_vectors([[1.0, 0.0, 0.0, 0.0]])[0]
        hits = store.search(query, top_k=10)
        self.assertEqual([h.faiss_id for h in hits], [10, 20, 30])
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)
        self.assertAlmostEqual(hits[1].score, 0.8, places=5)

        removed = store.remove([20])
        self.assertEqual(removed, 1)
        self.assertEqual(store.get_all_ids(), {10, 30})
        hits_after = store.search(query, top_k=5)
        self.assertEqual([h.faiss_id for h in hits_after], [10, 30])

    def test_atomic_save_reload_non_ascii_windows_path(self) -> None:
        unicode_dir = self.temp_path / "café_résumé_데이터"
        idx = unicode_dir / "index.faiss"
        sidecar = unicode_dir / "index.meta.json"

        store = self._make_store(index_path=idx, sidecar_path=sidecar)
        vecs = _unit_vectors([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        store.add([101, 202], vecs)
        meta = store.save(generation=7)
        self.assertEqual(meta.generation, 7)
        self.assertEqual(meta.ntotal, 2)

        reloaded = self._make_store(index_path=idx, sidecar_path=sidecar)
        loaded_meta = reloaded.load()
        self.assertIsNotNone(loaded_meta)
        self.assertEqual(loaded_meta.generation, 7)
        self.assertEqual(reloaded.get_all_ids(), {101, 202})
        hits = reloaded.search(_unit_vectors([[0.0, 1.0, 0.0, 0.0]])[0], top_k=1)
        self.assertEqual(hits[0].faiss_id, 202)
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)

    def test_rejects_invalid_vectors_and_duplicate_ids(self) -> None:
        import numpy as np

        store = self._make_store()
        valid = _unit_vectors([[1.0, 0.0, 0.0, 0.0]])
        valid_pair = _unit_vectors(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
        # A (1, 4) array is both C- and Fortran-contiguous in NumPy; use (2, 4)
        # to construct a genuinely non-C-contiguous array.
        fortran_pair = np.asfortranarray(valid_pair)
        self.assertFalse(fortran_pair.flags.c_contiguous)

        with self.assertRaises(ValueError):
            store.add([1], valid.astype(np.float64))
        with self.assertRaises(ValueError):
            store.add([1, 2], fortran_pair)
        with self.assertRaises(ValueError):
            store.add([1], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            store.add([1], np.array([[1.0, np.nan, 0.0, 0.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            store.add([1], np.array([[1.0, np.inf, 0.0, 0.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            store.add([1, 1], valid_pair)
        with self.assertRaises(ValueError):
            store.add([-5], valid)

        store.add([1], valid)
        with self.assertRaises(ValueError):
            store.add([1], valid)

    def test_model_and_dimension_mismatch_on_load(self) -> None:
        store = self._make_store()
        store.add([1], _unit_vectors([[1.0, 0.0, 0.0, 0.0]]))
        store.save(generation=1)

        with self.assertRaises(VectorStoreMismatchError):
            self._make_store(model="different-model").load()

        with self.assertRaises(VectorStoreMismatchError):
            self._make_store(dim=8).load()

    def test_integrity_check_catches_equal_ntotal_id_mismatch(self) -> None:
        with self._make_db() as db:
            _, c1, _, gen = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=10,
                extension=".txt",
                chunks=["alpha", "beta"],
                file_path=str(self.temp_path / "a.txt"),
            )
            store = self._make_store()
            # Intentionally insert wrong second ID so ntotal == 2 matches SQLite,
            # while actual ID sets differ: SQLite {id0, id1} vs FAISS {id0, 999}.
            store.add(
                [c1[0].faiss_id, 999],
                _synthetic_embed(["alpha", "orphan"]),
            )
            store.save(generation=gen)

            report = store.check_integrity(db)
            self.assertFalse(report.is_consistent)
            self.assertEqual(report.missing_in_faiss, (c1[1].faiss_id,))
            self.assertEqual(report.extra_in_faiss, (999,))

            repaired = store.reconcile(db, _synthetic_embed)
            self.assertTrue(repaired.is_consistent)
            self.assertEqual(store.get_all_ids(), {c1[0].faiss_id, c1[1].faiss_id})
            self.assertEqual(db.get_pending_documents(), [])

    def test_interrupted_insert_and_delete_recovery(self) -> None:
        with self._make_db() as db:
            p1 = str(self.temp_path / "a.txt")
            p2 = str(self.temp_path / "b.txt")
            _, ca, _, gen1 = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=10,
                extension=".txt",
                chunks=["doc a text"],
                file_path=p1,
            )
            store = self._make_store()
            store.add([ca[0].faiss_id], _synthetic_embed(["doc a text"]))
            store.save(generation=gen1)
            db.mark_documents_synced([HASH_A])

            # Simulate crash after SQLite insert of HASH_B before FAISS save.
            _, cb, _, _ = db.register_document_with_chunks(
                content_hash=HASH_B,
                size_bytes=20,
                extension=".txt",
                chunks=["doc b text"],
                file_path=p2,
            )
            # Simulate crash after SQLite delete of HASH_A before FAISS remove.
            db.remove_path(p1)

            report = store.check_integrity(db)
            self.assertFalse(report.is_consistent)
            self.assertEqual(report.missing_in_faiss, (cb[0].faiss_id,))
            self.assertEqual(report.extra_in_faiss, (ca[0].faiss_id,))

            repaired = store.reconcile(db, _synthetic_embed)
            self.assertTrue(repaired.is_consistent)
            self.assertEqual(store.get_all_ids(), {cb[0].faiss_id})

    def test_rebuild_from_database_after_corrupt_index(self) -> None:
        with self._make_db() as db:
            _, ca, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=10,
                extension=".txt",
                chunks=["alpha chunk", "beta chunk"],
                file_path=str(self.temp_path / "a.txt"),
            )
            self.index_path.write_bytes(b"corrupt faiss bytes")

            store = self._make_store()
            with self.assertRaises(VectorStoreError):
                store.load()

            rebuilt = store.rebuild_from_database(db, _synthetic_embed, batch_size=1)
            self.assertEqual(rebuilt, 2)
            self.assertTrue(store.check_integrity(db).is_consistent)
            self.assertEqual(store.get_all_ids(), {c.faiss_id for c in ca})

    def test_reconcile_embedding_failure_preserves_memory_and_disk(self) -> None:
        with self._make_db() as db:
            _, chunks, _, gen = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=30,
                extension=".txt",
                chunks=["alpha", "beta", "gamma"],
                file_path=str(self.temp_path / "a.txt"),
            )
            store = self._make_store()
            # Disk + memory have chunks[0] plus orphan 999; missing chunks[1] and chunks[2].
            initial_ids = {chunks[0].faiss_id, 999}
            store.add(
                [chunks[0].faiss_id, 999],
                _synthetic_embed(["alpha", "orphan"]),
            )
            store.save(generation=gen)

            calls = 0

            def fail_on_second_batch(texts: list[str]):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("embedding boom")
                return _synthetic_embed(texts)

            with self.assertRaises(RuntimeError):
                store.reconcile(db, fail_on_second_batch, batch_size=1)

            # In-memory IDs unchanged (orphan 999 NOT removed before embed finished).
            self.assertEqual(store.get_all_ids(), initial_ids)

            # Persisted disk IDs unchanged and pending doc still 'pending'.
            reloaded = self._make_store()
            reloaded.load()
            self.assertEqual(reloaded.get_all_ids(), initial_ids)
            self.assertEqual(db.get_document(HASH_A).vector_state, "pending")


if __name__ == "__main__":
    unittest.main()
