"""Unit tests for app.database (SQLite metadata store and source of truth)."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import (  # noqa: E402
    DatabaseError,
    IndexConfigMismatchError,
    MetadataDatabase,
)
from app.schemas import VectorSearchHit  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


class TestMetadataDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)
        self.db_path = self.temp_path / "metadata.db"

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def _open_db(
        self,
        db_path: Path | None = None,
        *,
        model: str = MODEL,
        dim: int = DIM,
    ) -> MetadataDatabase:
        return MetadataDatabase(
            db_path or self.db_path,
            embedding_model=model,
            embedding_dim=dim,
            chunk_size=1000,
            chunk_overlap=200,
        )

    def test_schema_creates_four_tables_idempotently(self) -> None:
        with self._open_db() as db:
            meta = db.get_index_meta()
            self.assertEqual(meta.embedding_model, MODEL)
            self.assertEqual(meta.embedding_dim, DIM)
            self.assertEqual(meta.generation, 0)

        with self._open_db() as db2:
            self.assertEqual(db2.get_index_meta().generation, 0)

        conn = sqlite3.connect(str(self.db_path))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            }
        finally:
            conn.close()
        self.assertEqual(tables, {"index_meta", "documents", "document_paths", "chunks"})

    def test_model_and_dimension_mismatch_rejected(self) -> None:
        with self._open_db():
            pass

        with self.assertRaises(IndexConfigMismatchError):
            self._open_db(model="other-model")

        with self.assertRaises(IndexConfigMismatchError):
            self._open_db(dim=768)

    def test_exact_duplicate_shares_document_and_chunks(self) -> None:
        with self._open_db() as db:
            path1 = str(self.temp_path / "docs" / "report.pdf")
            path2 = str(self.temp_path / "backup" / "report_copy.pdf")

            doc, chunks, path_res, gen1 = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=2048,
                extension=".pdf",
                chunks=["chunk zero", "chunk one"],
                file_path=path1,
                last_modified_utc="2026-12-22T10:00:00Z",
            )
            self.assertEqual(doc.extraction_status, "indexed")
            self.assertEqual(doc.vector_state, "pending")
            self.assertEqual(doc.chunk_count, 2)
            self.assertEqual(len(chunks), 2)
            self.assertEqual([c.chunk_index for c in chunks], [0, 1])
            self.assertIsNotNone(path_res)
            self.assertEqual(path_res.action, "inserted")
            self.assertEqual(gen1, 1)

            attach_res, gen2 = db.attach_path(
                file_path=path2,
                content_hash=HASH_A,
                size_bytes=2048,
                last_modified_utc="2026-12-22T10:05:00Z",
            )
            self.assertEqual(attach_res.action, "inserted")
            self.assertEqual(attach_res.orphaned_faiss_ids, ())
            self.assertEqual(gen2, gen1)
            self.assertEqual(len(db.get_chunks_for_document(HASH_A)), 2)
            self.assertEqual(sorted(db.get_paths_for_hash(HASH_A)), sorted([path1, path2]))

            # Re-registering same content_hash is idempotent (no duplicate chunks).
            _, chunks_again, path_again, gen3 = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=2048,
                extension=".pdf",
                chunks=["chunk zero", "chunk one"],
                file_path=path1,
            )
            self.assertEqual([c.faiss_id for c in chunks_again], [c.faiss_id for c in chunks])
            self.assertEqual(path_again.action, "unchanged")
            self.assertEqual(gen3, gen1)

    def test_ref_counted_remove_path_and_cascade(self) -> None:
        with self._open_db() as db:
            path1 = str(self.temp_path / "a.txt")
            path2 = str(self.temp_path / "b.txt")
            _, chunks, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=100,
                extension=".txt",
                chunks=["only chunk", "second chunk"],
                file_path=path1,
            )
            db.attach_path(file_path=path2, content_hash=HASH_A, size_bytes=100)
            expected_ids = tuple(c.faiss_id for c in chunks)

            # Removing 1 of 2 aliases retains document and chunks.
            rem1, _ = db.remove_path(path1)
            self.assertIsNotNone(rem1)
            self.assertIsNone(rem1.orphaned_content_hash)
            self.assertEqual(rem1.orphaned_faiss_ids, ())
            self.assertIsNotNone(db.get_document(HASH_A))
            self.assertEqual(len(db.get_chunks_for_document(HASH_A)), 2)

            # Removing the last alias deletes document and cascades chunks.
            rem2, _ = db.remove_path(path2)
            self.assertIsNotNone(rem2)
            self.assertEqual(rem2.orphaned_content_hash, HASH_A)
            self.assertEqual(rem2.orphaned_faiss_ids, expected_ids)
            self.assertIsNone(db.get_document(HASH_A))
            self.assertEqual(db.get_chunks_for_document(HASH_A), [])
            self.assertEqual(db.get_all_faiss_ids(), set())

    def test_modified_file_repoints_and_gcs_old_hash_only_when_unreferenced(self) -> None:
        with self._open_db() as db:
            p_shared = str(self.temp_path / "doc.txt")
            p_copy = str(self.temp_path / "copy.txt")
            _, chunks_a, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=50,
                extension=".txt",
                chunks=["old content"],
                file_path=p_shared,
            )
            db.attach_path(file_path=p_copy, content_hash=HASH_A, size_bytes=50)

            # Update p_shared to HASH_B while p_copy still references HASH_A -> no GC.
            _, _, res1, _ = db.register_document_with_chunks(
                content_hash=HASH_B,
                size_bytes=60,
                extension=".txt",
                chunks=["new content"],
                file_path=p_shared,
            )
            self.assertEqual(res1.action, "updated")
            self.assertIsNone(res1.orphaned_content_hash)
            self.assertIsNotNone(db.get_document(HASH_A))

            # Update p_copy to HASH_B -> HASH_A now unreferenced and GC'd.
            res2, _ = db.attach_path(
                file_path=p_copy, content_hash=HASH_B, size_bytes=60
            )
            self.assertEqual(res2.orphaned_content_hash, HASH_A)
            self.assertEqual(res2.orphaned_faiss_ids, (chunks_a[0].faiss_id,))
            self.assertIsNone(db.get_document(HASH_A))

    def test_faiss_ids_never_reused_after_delete_and_reopen(self) -> None:
        with self._open_db() as db:
            p1 = str(self.temp_path / "first.txt")
            _, chunks1, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=10,
                extension=".txt",
                chunks=["one", "two"],
                file_path=p1,
            )
            old_max = max(c.faiss_id for c in chunks1)
            db.remove_path(p1)

        with self._open_db() as db_reopened:
            p2 = str(self.temp_path / "second.txt")
            _, chunks2, _, _ = db_reopened.register_document_with_chunks(
                content_hash=HASH_B,
                size_bytes=10,
                extension=".txt",
                chunks=["three"],
                file_path=p2,
            )
            self.assertGreater(chunks2[0].faiss_id, old_max)

    def test_non_ascii_windows_path_and_case_normalization(self) -> None:
        unicode_dir = self.temp_path / "café_résumé_데이터"
        unicode_db = unicode_dir / "metadata.db"
        file_upper = str(unicode_dir / "Report.PDF")
        file_lower = str(unicode_dir / "report.pdf")

        with self._open_db(db_path=unicode_db) as db:
            db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=123,
                extension=".pdf",
                chunks=["Unicode path chunk"],
                file_path=file_upper,
            )
            if sys.platform == "win32":
                attach_res, _ = db.attach_path(
                    file_path=file_lower,
                    content_hash=HASH_A,
                    size_bytes=123,
                )
                self.assertEqual(attach_res.action, "unchanged")
                self.assertEqual(len(db.get_all_paths()), 1)

            rec = db.get_path_record(file_upper)
            self.assertIsNotNone(rec)
            self.assertEqual(rec.content_hash, HASH_A)

    def test_foreign_key_and_unique_constraints(self) -> None:
        with self._open_db() as db:
            p = str(self.temp_path / "doc.txt")
            db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=10,
                extension=".txt",
                chunks=["alpha"],
                file_path=p,
            )

            with self.assertRaises(DatabaseError):
                db.attach_path(file_path=p, content_hash=HASH_C, size_bytes=10)

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            # ON DELETE RESTRICT prevents removing referenced document.
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM documents WHERE content_hash = ?;", (HASH_A,))
            # UNIQUE(content_hash, chunk_index) prevents duplicate chunk rows.
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO chunks (
                        content_hash, chunk_index, chunk_text, char_length,
                        embedding_model, embedding_dim, created_at_utc
                    ) VALUES (?, 0, 'dup', 3, ?, ?, '2026-12-22T00:00:00Z');
                    """,
                    (HASH_A, MODEL, DIM),
                )
        finally:
            conn.close()

    def test_non_indexed_document_and_retry_upgrade(self) -> None:
        with self._open_db() as db:
            p = str(self.temp_path / "scan.pdf")
            doc_err, _, _ = db.record_non_indexed_document(
                content_hash=HASH_A,
                size_bytes=4096,
                extension=".pdf",
                extraction_status="error",
                error_message="corrupt header",
                file_path=p,
            )
            self.assertEqual(doc_err.extraction_status, "error")
            self.assertEqual(doc_err.vector_state, "not_applicable")
            self.assertEqual(db.get_pending_documents(), [])

            doc_ok, chunks, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=4096,
                extension=".pdf",
                chunks=["recovered text"],
                file_path=p,
            )
            self.assertEqual(doc_ok.extraction_status, "indexed")
            self.assertEqual(doc_ok.vector_state, "pending")
            self.assertEqual(len(chunks), 1)

            db.mark_documents_synced([HASH_A])
            self.assertEqual(db.get_pending_documents(), [])

    def test_search_results_preserve_rank_and_aggregate_aliases(self) -> None:
        with self._open_db() as db:
            p1 = str(self.temp_path / "dup1.pdf")
            p2 = str(self.temp_path / "dup2.pdf")
            p3 = str(self.temp_path / "other.txt")
            _, ca, _, _ = db.register_document_with_chunks(
                content_hash=HASH_A,
                size_bytes=500,
                extension=".pdf",
                chunks=["invoice payment"],
                file_path=p1,
            )
            db.attach_path(file_path=p2, content_hash=HASH_A, size_bytes=500)
            _, cb, _, _ = db.register_document_with_chunks(
                content_hash=HASH_B,
                size_bytes=200,
                extension=".txt",
                chunks=["quantum physics"],
                file_path=p3,
            )

            results = db.get_search_results(
                [
                    VectorSearchHit(faiss_id=cb[0].faiss_id, score=0.92),
                    VectorSearchHit(faiss_id=ca[0].faiss_id, score=0.41),
                ]
            )
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0].content_hash, HASH_B)
            self.assertAlmostEqual(results[0].score, 0.92)
            self.assertEqual(results[0].source_paths, (p3,))
            self.assertEqual(results[1].content_hash, HASH_A)
            self.assertEqual(results[1].source_paths, tuple(sorted([p1, p2])))


if __name__ == "__main__":
    unittest.main()
