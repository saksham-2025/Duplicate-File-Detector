"""SQLite metadata store for DupDetect AI (durable source of truth for FAISS)."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import string
import threading
from typing import Sequence

from app.schemas import (
    ChunkRecord,
    DocumentPathRecord,
    DocumentRecord,
    IndexMeta,
    PathUpdateResult,
    SearchResult,
    VectorSearchHit,
)

DATABASE_SCHEMA_VERSION = "1.0"
VALID_EXTRACTION_STATUSES = frozenset({"indexed", "empty", "error"})
VALID_VECTOR_STATES = frozenset({"pending", "synced", "not_applicable"})
_HEX_CHARS = frozenset(string.hexdigits)


class DatabaseError(Exception):
    """Raised when SQLite validation or storage operations fail."""


class IndexConfigMismatchError(DatabaseError):
    """Raised when stored embedding model or dimension disagrees with config."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _validate_sha256(content_hash: str) -> str:
    if not isinstance(content_hash, str):
        raise TypeError(
            f"content_hash must be a str, got {type(content_hash).__name__}."
        )
    normalized = content_hash.strip().lower()
    if len(normalized) != 64 or not all(ch in _HEX_CHARS for ch in normalized):
        raise ValueError(
            "content_hash must be a 64-character hexadecimal SHA-256 string."
        )
    return normalized


def _validate_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def normalize_file_path(file_path: str) -> str:
    """Normalize a file path for consistent identity lookup across platforms."""
    raw = _validate_non_empty_str(file_path, "file_path")
    return os.path.normcase(os.path.abspath(raw))


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS index_meta (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    schema_version  TEXT    NOT NULL,
    embedding_model TEXT    NOT NULL,
    embedding_dim   INTEGER NOT NULL CHECK (embedding_dim > 0),
    chunk_size      INTEGER NOT NULL CHECK (chunk_size > 0),
    chunk_overlap   INTEGER NOT NULL CHECK (chunk_overlap >= 0 AND chunk_overlap < chunk_size),
    generation      INTEGER NOT NULL DEFAULT 0,
    updated_at_utc  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    content_hash      TEXT    PRIMARY KEY CHECK (length(content_hash) = 64),
    size_bytes        INTEGER NOT NULL CHECK (size_bytes >= 0),
    extension         TEXT    NOT NULL,
    extraction_status TEXT    NOT NULL CHECK (extraction_status IN ('indexed', 'empty', 'error')),
    vector_state      TEXT    NOT NULL CHECK (vector_state IN ('pending', 'synced', 'not_applicable')),
    error_message     TEXT,
    chunk_count       INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    embedding_model   TEXT    NOT NULL,
    embedding_dim     INTEGER NOT NULL CHECK (embedding_dim > 0),
    indexed_at_utc    TEXT    NOT NULL,
    updated_at_utc    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS document_paths (
    normalized_path   TEXT    PRIMARY KEY,
    file_path         TEXT    NOT NULL,
    content_hash      TEXT    NOT NULL REFERENCES documents(content_hash) ON DELETE RESTRICT,
    size_bytes        INTEGER NOT NULL CHECK (size_bytes >= 0),
    last_modified_utc TEXT,
    last_seen_at_utc  TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_document_paths_hash
    ON document_paths(content_hash);

CREATE TABLE IF NOT EXISTS chunks (
    faiss_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash    TEXT    NOT NULL REFERENCES documents(content_hash) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text      TEXT    NOT NULL,
    char_length     INTEGER NOT NULL CHECK (char_length > 0),
    embedding_model TEXT    NOT NULL,
    embedding_dim   INTEGER NOT NULL CHECK (embedding_dim > 0),
    created_at_utc  TEXT    NOT NULL,
    UNIQUE (content_hash, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_content_hash
    ON chunks(content_hash);
"""


def _row_to_index_meta(row: sqlite3.Row) -> IndexMeta:
    return IndexMeta(
        schema_version=row["schema_version"],
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        chunk_size=row["chunk_size"],
        chunk_overlap=row["chunk_overlap"],
        generation=row["generation"],
        updated_at_utc=row["updated_at_utc"],
    )


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        content_hash=row["content_hash"],
        size_bytes=row["size_bytes"],
        extension=row["extension"],
        extraction_status=row["extraction_status"],
        vector_state=row["vector_state"],
        error_message=row["error_message"],
        chunk_count=row["chunk_count"],
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        indexed_at_utc=row["indexed_at_utc"],
        updated_at_utc=row["updated_at_utc"],
    )


def _row_to_path_record(row: sqlite3.Row) -> DocumentPathRecord:
    return DocumentPathRecord(
        normalized_path=row["normalized_path"],
        file_path=row["file_path"],
        content_hash=row["content_hash"],
        size_bytes=row["size_bytes"],
        last_modified_utc=row["last_modified_utc"],
        last_seen_at_utc=row["last_seen_at_utc"],
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        faiss_id=row["faiss_id"],
        content_hash=row["content_hash"],
        chunk_index=row["chunk_index"],
        chunk_text=row["chunk_text"],
        char_length=row["char_length"],
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        created_at_utc=row["created_at_utc"],
    )


class MetadataDatabase:
    """Thread-safe SQLite store managing documents, path aliases, and chunks."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        embedding_model: str,
        embedding_dim: int,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.embedding_model = _validate_non_empty_str(
            embedding_model, "embedding_model"
        )
        self.embedding_dim = _validate_positive_int(embedding_dim, "embedding_dim")
        self.chunk_size = _validate_positive_int(chunk_size, "chunk_size")
        self.chunk_overlap = _validate_non_negative_int(chunk_overlap, "chunk_overlap")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < "
                f"chunk_size ({self.chunk_size})."
            )

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        try:
            self._configure_and_initialize()
        except Exception:
            self._conn.close()
            raise

    def __enter__(self) -> MetadataDatabase:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _configure_and_initialize(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            # executescript() issues an implicit COMMIT; keep schema setup outside
            # explicit BEGIN/COMMIT transactions.
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute("PRAGMA foreign_keys = ON;")

            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM index_meta WHERE id = 1;"
                ).fetchone()
                if row is None:
                    now = _utc_now_iso()
                    self._conn.execute(
                        """
                        INSERT INTO index_meta (
                            id, schema_version, embedding_model, embedding_dim,
                            chunk_size, chunk_overlap, generation, updated_at_utc
                        ) VALUES (1, ?, ?, ?, ?, ?, 0, ?);
                        """,
                        (
                            DATABASE_SCHEMA_VERSION,
                            self.embedding_model,
                            self.embedding_dim,
                            self.chunk_size,
                            self.chunk_overlap,
                            now,
                        ),
                    )
                else:
                    if row["embedding_model"] != self.embedding_model:
                        raise IndexConfigMismatchError(
                            f"Embedding model mismatch: DB uses '{row['embedding_model']}', "
                            f"configured '{self.embedding_model}'."
                        )
                    if row["embedding_dim"] != self.embedding_dim:
                        raise IndexConfigMismatchError(
                            f"Embedding dimension mismatch: DB uses {row['embedding_dim']}, "
                            f"configured {self.embedding_dim}."
                        )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def _bump_generation_locked(self, now: str) -> int:
        self._conn.execute(
            """
            UPDATE index_meta
            SET generation = generation + 1, updated_at_utc = ?
            WHERE id = 1;
            """,
            (now,),
        )
        row = self._conn.execute(
            "SELECT generation FROM index_meta WHERE id = 1;"
        ).fetchone()
        return int(row["generation"])

    def _gc_if_unreferenced_locked(
        self, content_hash: str
    ) -> tuple[str | None, tuple[int, ...]]:
        ref_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM document_paths WHERE content_hash = ?;",
            (content_hash,),
        ).fetchone()
        if int(ref_row["cnt"]) > 0:
            return None, ()

        id_rows = self._conn.execute(
            "SELECT faiss_id FROM chunks WHERE content_hash = ? ORDER BY faiss_id ASC;",
            (content_hash,),
        ).fetchall()
        orphan_ids = tuple(int(r["faiss_id"]) for r in id_rows)
        self._conn.execute(
            "DELETE FROM documents WHERE content_hash = ?;",
            (content_hash,),
        )
        return content_hash, orphan_ids

    def _upsert_path_locked(
        self,
        *,
        file_path: str,
        content_hash: str,
        size_bytes: int,
        last_modified_utc: str | None,
        now: str,
    ) -> PathUpdateResult:
        normalized = normalize_file_path(file_path)
        existing = self._conn.execute(
            "SELECT * FROM document_paths WHERE normalized_path = ?;",
            (normalized,),
        ).fetchone()

        if existing is None:
            self._conn.execute(
                """
                INSERT INTO document_paths (
                    normalized_path, file_path, content_hash,
                    size_bytes, last_modified_utc, last_seen_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (normalized, file_path, content_hash, size_bytes, last_modified_utc, now),
            )
            return PathUpdateResult(action="inserted", content_hash=content_hash)

        old_hash = str(existing["content_hash"])
        if old_hash == content_hash:
            self._conn.execute(
                """
                UPDATE document_paths
                SET file_path = ?, size_bytes = ?, last_modified_utc = ?, last_seen_at_utc = ?
                WHERE normalized_path = ?;
                """,
                (file_path, size_bytes, last_modified_utc, now, normalized),
            )
            return PathUpdateResult(action="unchanged", content_hash=content_hash)

        self._conn.execute(
            """
            UPDATE document_paths
            SET file_path = ?, content_hash = ?, size_bytes = ?,
                last_modified_utc = ?, last_seen_at_utc = ?
            WHERE normalized_path = ?;
            """,
            (file_path, content_hash, size_bytes, last_modified_utc, now, normalized),
        )
        orphan_hash, orphan_ids = self._gc_if_unreferenced_locked(old_hash)
        return PathUpdateResult(
            action="updated",
            content_hash=content_hash,
            orphaned_content_hash=orphan_hash,
            orphaned_faiss_ids=orphan_ids,
        )

    def get_index_meta(self) -> IndexMeta:
        with self._lock:
            row = self._conn.execute("SELECT * FROM index_meta WHERE id = 1;").fetchone()
            if row is None:
                raise DatabaseError("index_meta row is missing.")
            return _row_to_index_meta(row)

    def get_document(self, content_hash: str) -> DocumentRecord | None:
        doc_hash = _validate_sha256(content_hash)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?;",
                (doc_hash,),
            ).fetchone()
            return _row_to_document(row) if row is not None else None

    def get_path_record(self, file_path: str) -> DocumentPathRecord | None:
        normalized = normalize_file_path(file_path)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM document_paths WHERE normalized_path = ?;",
                (normalized,),
            ).fetchone()
            return _row_to_path_record(row) if row is not None else None

    def get_paths_for_hash(self, content_hash: str) -> list[str]:
        doc_hash = _validate_sha256(content_hash)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT file_path FROM document_paths
                WHERE content_hash = ?
                ORDER BY file_path ASC;
                """,
                (doc_hash,),
            ).fetchall()
            return [str(r["file_path"]) for r in rows]

    def get_all_paths(self) -> list[DocumentPathRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM document_paths ORDER BY file_path ASC;"
            ).fetchall()
            return [_row_to_path_record(r) for r in rows]

    def get_chunks_for_document(self, content_hash: str) -> list[ChunkRecord]:
        doc_hash = _validate_sha256(content_hash)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM chunks
                WHERE content_hash = ?
                ORDER BY chunk_index ASC;
                """,
                (doc_hash,),
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def get_all_chunks(self) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks ORDER BY faiss_id ASC;"
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def get_all_faiss_ids(self) -> set[int]:
        with self._lock:
            rows = self._conn.execute("SELECT faiss_id FROM chunks;").fetchall()
            return {int(r["faiss_id"]) for r in rows}

    def get_chunks_by_faiss_ids(self, faiss_ids: Sequence[int]) -> list[ChunkRecord]:
        if not faiss_ids:
            return []
        clean_ids = [_validate_non_negative_int(i, "faiss_id") for i in faiss_ids]
        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE faiss_id IN ({placeholders}) ORDER BY faiss_id ASC;",
                clean_ids,
            ).fetchall()
            return [_row_to_chunk(r) for r in rows]

    def get_pending_documents(self) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE vector_state = 'pending'
                ORDER BY content_hash ASC;
                """
            ).fetchall()
            return [_row_to_document(r) for r in rows]

    def register_document_with_chunks(
        self,
        *,
        content_hash: str,
        size_bytes: int,
        extension: str,
        chunks: Sequence[str],
        file_path: str | None = None,
        last_modified_utc: str | None = None,
    ) -> tuple[DocumentRecord, list[ChunkRecord], PathUpdateResult | None, int]:
        """Atomically persist a document, its chunks (allocating permanent faiss_ids),
        and optional path alias. Leaves vector_state='pending' until FAISS is flushed.
        """
        doc_hash = _validate_sha256(content_hash)
        size = _validate_non_negative_int(size_bytes, "size_bytes")
        ext = extension.lower() if isinstance(extension, str) else ""
        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
            raise TypeError("chunks must be a sequence of non-empty strings.")
        if len(chunks) == 0:
            raise ValueError(
                "chunks must be non-empty; use record_non_indexed_document for empty documents."
            )
        for idx, text in enumerate(chunks):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Chunk at index {idx} must be a non-empty, non-whitespace string."
                )

        now = _utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing_doc = self._conn.execute(
                    "SELECT * FROM documents WHERE content_hash = ?;",
                    (doc_hash,),
                ).fetchone()

                created_or_rebuilt = False
                if existing_doc is None:
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            content_hash, size_bytes, extension,
                            extraction_status, vector_state, error_message,
                            chunk_count, embedding_model, embedding_dim,
                            indexed_at_utc, updated_at_utc
                        ) VALUES (?, ?, ?, 'indexed', 'pending', NULL, ?, ?, ?, ?, ?);
                        """,
                        (
                            doc_hash,
                            size,
                            ext,
                            len(chunks),
                            self.embedding_model,
                            self.embedding_dim,
                            now,
                            now,
                        ),
                    )
                    created_or_rebuilt = True
                elif existing_doc["extraction_status"] != "indexed":
                    # Retry upgrade from 'error' or 'empty' to 'indexed'.
                    self._conn.execute(
                        """
                        UPDATE documents
                        SET size_bytes = ?, extension = ?, extraction_status = 'indexed',
                            vector_state = 'pending', error_message = NULL,
                            chunk_count = ?, embedding_model = ?, embedding_dim = ?,
                            updated_at_utc = ?
                        WHERE content_hash = ?;
                        """,
                        (
                            size,
                            ext,
                            len(chunks),
                            self.embedding_model,
                            self.embedding_dim,
                            now,
                            doc_hash,
                        ),
                    )
                    created_or_rebuilt = True

                if created_or_rebuilt:
                    for idx, chunk_text in enumerate(chunks):
                        self._conn.execute(
                            """
                            INSERT INTO chunks (
                                content_hash, chunk_index, chunk_text, char_length,
                                embedding_model, embedding_dim, created_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                doc_hash,
                                idx,
                                chunk_text,
                                len(chunk_text),
                                self.embedding_model,
                                self.embedding_dim,
                                now,
                            ),
                        )

                path_result: PathUpdateResult | None = None
                if file_path is not None:
                    path_result = self._upsert_path_locked(
                        file_path=file_path,
                        content_hash=doc_hash,
                        size_bytes=size,
                        last_modified_utc=last_modified_utc,
                        now=now,
                    )

                needs_bump = created_or_rebuilt or (
                    path_result is not None and path_result.orphaned_content_hash is not None
                )
                if needs_bump:
                    generation = self._bump_generation_locked(now)
                else:
                    generation = int(
                        self._conn.execute(
                            "SELECT generation FROM index_meta WHERE id = 1;"
                        ).fetchone()["generation"]
                    )

                doc_row = self._conn.execute(
                    "SELECT * FROM documents WHERE content_hash = ?;",
                    (doc_hash,),
                ).fetchone()
                chunk_rows = self._conn.execute(
                    """
                    SELECT * FROM chunks
                    WHERE content_hash = ?
                    ORDER BY chunk_index ASC;
                    """,
                    (doc_hash,),
                ).fetchall()

                self._conn.execute("COMMIT;")
                return (
                    _row_to_document(doc_row),
                    [_row_to_chunk(r) for r in chunk_rows],
                    path_result,
                    generation,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def record_non_indexed_document(
        self,
        *,
        content_hash: str,
        size_bytes: int,
        extension: str,
        extraction_status: str,
        error_message: str | None = None,
        file_path: str | None = None,
        last_modified_utc: str | None = None,
    ) -> tuple[DocumentRecord, PathUpdateResult | None, int]:
        """Record an 'empty' or 'error' document without creating chunk/vector entries."""
        doc_hash = _validate_sha256(content_hash)
        size = _validate_non_negative_int(size_bytes, "size_bytes")
        if extraction_status not in ("empty", "error"):
            raise ValueError(
                f"extraction_status must be 'empty' or 'error', got '{extraction_status}'."
            )
        ext = extension.lower() if isinstance(extension, str) else ""
        now = _utc_now_iso()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM documents WHERE content_hash = ?;",
                    (doc_hash,),
                ).fetchone()
                if existing is None:
                    self._conn.execute(
                        """
                        INSERT INTO documents (
                            content_hash, size_bytes, extension,
                            extraction_status, vector_state, error_message,
                            chunk_count, embedding_model, embedding_dim,
                            indexed_at_utc, updated_at_utc
                        ) VALUES (?, ?, ?, ?, 'not_applicable', ?, 0, ?, ?, ?, ?);
                        """,
                        (
                            doc_hash,
                            size,
                            ext,
                            extraction_status,
                            error_message,
                            self.embedding_model,
                            self.embedding_dim,
                            now,
                            now,
                        ),
                    )
                elif existing["extraction_status"] != "indexed":
                    self._conn.execute(
                        """
                        UPDATE documents
                        SET size_bytes = ?, extension = ?, extraction_status = ?,
                            vector_state = 'not_applicable', error_message = ?,
                            updated_at_utc = ?
                        WHERE content_hash = ?;
                        """,
                        (
                            size,
                            ext,
                            extraction_status,
                            error_message,
                            now,
                            doc_hash,
                        ),
                    )

                path_result: PathUpdateResult | None = None
                if file_path is not None:
                    path_result = self._upsert_path_locked(
                        file_path=file_path,
                        content_hash=doc_hash,
                        size_bytes=size,
                        last_modified_utc=last_modified_utc,
                        now=now,
                    )

                if path_result is not None and path_result.orphaned_content_hash is not None:
                    generation = self._bump_generation_locked(now)
                else:
                    generation = int(
                        self._conn.execute(
                            "SELECT generation FROM index_meta WHERE id = 1;"
                        ).fetchone()["generation"]
                    )

                doc_row = self._conn.execute(
                    "SELECT * FROM documents WHERE content_hash = ?;",
                    (doc_hash,),
                ).fetchone()
                self._conn.execute("COMMIT;")
                return _row_to_document(doc_row), path_result, generation
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def attach_path(
        self,
        *,
        file_path: str,
        content_hash: str,
        size_bytes: int,
        last_modified_utc: str | None = None,
    ) -> tuple[PathUpdateResult, int]:
        """Link a path alias to an existing document hash without re-embedding.

        If the path previously pointed to a different hash whose ref-count drops
        to zero, that orphaned document and its chunks are deleted and its
        faiss_ids are returned so the caller can remove them from FAISS.
        """
        doc_hash = _validate_sha256(content_hash)
        size = _validate_non_negative_int(size_bytes, "size_bytes")
        now = _utc_now_iso()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                doc_row = self._conn.execute(
                    "SELECT 1 FROM documents WHERE content_hash = ?;",
                    (doc_hash,),
                ).fetchone()
                if doc_row is None:
                    raise DatabaseError(
                        f"Cannot attach path to unknown content_hash: {doc_hash}"
                    )

                result = self._upsert_path_locked(
                    file_path=file_path,
                    content_hash=doc_hash,
                    size_bytes=size,
                    last_modified_utc=last_modified_utc,
                    now=now,
                )
                if result.orphaned_content_hash is not None:
                    generation = self._bump_generation_locked(now)
                else:
                    generation = int(
                        self._conn.execute(
                            "SELECT generation FROM index_meta WHERE id = 1;"
                        ).fetchone()["generation"]
                    )

                self._conn.execute("COMMIT;")
                return result, generation
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def remove_path(self, file_path: str) -> tuple[PathUpdateResult | None, int]:
        """Remove a path alias and garbage-collect its document if unreferenced."""
        normalized = normalize_file_path(file_path)
        now = _utc_now_iso()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT content_hash FROM document_paths WHERE normalized_path = ?;",
                    (normalized,),
                ).fetchone()
                if existing is None:
                    generation = int(
                        self._conn.execute(
                            "SELECT generation FROM index_meta WHERE id = 1;"
                        ).fetchone()["generation"]
                    )
                    self._conn.execute("COMMIT;")
                    return None, generation

                old_hash = str(existing["content_hash"])
                self._conn.execute(
                    "DELETE FROM document_paths WHERE normalized_path = ?;",
                    (normalized,),
                )
                orphan_hash, orphan_ids = self._gc_if_unreferenced_locked(old_hash)
                if orphan_hash is not None:
                    generation = self._bump_generation_locked(now)
                else:
                    generation = int(
                        self._conn.execute(
                            "SELECT generation FROM index_meta WHERE id = 1;"
                        ).fetchone()["generation"]
                    )

                self._conn.execute("COMMIT;")
                return (
                    PathUpdateResult(
                        action="removed",
                        content_hash=old_hash,
                        orphaned_content_hash=orphan_hash,
                        orphaned_faiss_ids=orphan_ids,
                    ),
                    generation,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def mark_documents_synced(self, content_hashes: Sequence[str]) -> None:
        if not content_hashes:
            return
        clean_hashes = [_validate_sha256(h) for h in content_hashes]
        placeholders = ",".join("?" for _ in clean_hashes)
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    f"""
                    UPDATE documents
                    SET vector_state = 'synced', updated_at_utc = ?
                    WHERE content_hash IN ({placeholders}) AND vector_state = 'pending';
                    """,
                    [now, *clean_hashes],
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def mark_all_pending_synced(self) -> int:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cursor = self._conn.execute(
                    """
                    UPDATE documents
                    SET vector_state = 'synced', updated_at_utc = ?
                    WHERE vector_state = 'pending';
                    """,
                    (now,),
                )
                self._conn.execute("COMMIT;")
                return cursor.rowcount
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def get_search_results(
        self, hits: Sequence[VectorSearchHit]
    ) -> list[SearchResult]:
        """Batch-fetch chunk text, doc metadata, and all path aliases for FAISS hits."""
        if not hits:
            return []

        hit_ids = [hit.faiss_id for hit in hits]
        placeholders = ",".join("?" for _ in hit_ids)

        with self._lock:
            chunk_rows = self._conn.execute(
                f"""
                SELECT
                    c.faiss_id,
                    c.content_hash,
                    c.chunk_index,
                    c.chunk_text,
                    d.extension,
                    d.size_bytes
                FROM chunks c
                JOIN documents d ON d.content_hash = c.content_hash
                WHERE c.faiss_id IN ({placeholders});
                """,
                hit_ids,
            ).fetchall()

            chunk_by_id = {int(r["faiss_id"]): r for r in chunk_rows}
            hashes = sorted({str(r["content_hash"]) for r in chunk_rows})
            paths_by_hash: dict[str, list[str]] = {h: [] for h in hashes}

            if hashes:
                hash_placeholders = ",".join("?" for _ in hashes)
                path_rows = self._conn.execute(
                    f"""
                    SELECT content_hash, file_path
                    FROM document_paths
                    WHERE content_hash IN ({hash_placeholders})
                    ORDER BY file_path ASC;
                    """,
                    hashes,
                ).fetchall()
                for row in path_rows:
                    paths_by_hash[str(row["content_hash"])].append(str(row["file_path"]))

        results: list[SearchResult] = []
        for hit in hits:
            row = chunk_by_id.get(hit.faiss_id)
            if row is None:
                continue
            doc_hash = str(row["content_hash"])
            results.append(
                SearchResult(
                    score=float(hit.score),
                    faiss_id=hit.faiss_id,
                    content_hash=doc_hash,
                    chunk_index=int(row["chunk_index"]),
                    chunk_text=str(row["chunk_text"]),
                    extension=str(row["extension"]),
                    size_bytes=int(row["size_bytes"]),
                    source_paths=tuple(paths_by_hash.get(doc_hash, ())),
                )
            )
        return results
