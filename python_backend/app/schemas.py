"""Shared immutable data contracts for DupDetect AI storage modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndexMeta:
    schema_version: str
    embedding_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    generation: int
    updated_at_utc: str


@dataclass(frozen=True)
class DocumentRecord:
    content_hash: str
    size_bytes: int
    extension: str
    extraction_status: str
    vector_state: str
    error_message: str | None
    chunk_count: int
    embedding_model: str
    embedding_dim: int
    indexed_at_utc: str
    updated_at_utc: str


@dataclass(frozen=True)
class DocumentPathRecord:
    normalized_path: str
    file_path: str
    content_hash: str
    size_bytes: int
    last_modified_utc: str | None
    last_seen_at_utc: str


@dataclass(frozen=True)
class ChunkRecord:
    faiss_id: int
    content_hash: str
    chunk_index: int
    chunk_text: str
    char_length: int
    embedding_model: str
    embedding_dim: int
    created_at_utc: str


@dataclass(frozen=True)
class VectorSearchHit:
    faiss_id: int
    score: float


@dataclass(frozen=True)
class SearchResult:
    score: float
    faiss_id: int
    content_hash: str
    chunk_index: int
    chunk_text: str
    extension: str
    size_bytes: int
    source_paths: tuple[str, ...]


@dataclass(frozen=True)
class IndexSidecarMeta:
    schema_version: str
    generation: int
    embedding_model: str
    embedding_dim: int
    ntotal: int
    updated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generation": self.generation,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "ntotal": self.ntotal,
            "updated_at_utc": self.updated_at_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexSidecarMeta:
        required_keys = (
            "schema_version",
            "generation",
            "embedding_model",
            "embedding_dim",
            "ntotal",
            "updated_at_utc",
        )
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise ValueError(f"Sidecar metadata missing keys: {', '.join(missing)}")

        for int_key in ("generation", "embedding_dim", "ntotal"):
            value = data[int_key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Sidecar field '{int_key}' must be an int.")
        if data["generation"] < 0 or data["ntotal"] < 0 or data["embedding_dim"] <= 0:
            raise ValueError("Sidecar numeric fields are out of valid range.")

        for str_key in ("schema_version", "embedding_model", "updated_at_utc"):
            value = data[str_key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Sidecar field '{str_key}' must be a non-empty string."
                )

        return cls(
            schema_version=data["schema_version"],
            generation=data["generation"],
            embedding_model=data["embedding_model"],
            embedding_dim=data["embedding_dim"],
            ntotal=data["ntotal"],
            updated_at_utc=data["updated_at_utc"],
        )


@dataclass(frozen=True)
class PathUpdateResult:
    action: str
    content_hash: str
    orphaned_content_hash: str | None = None
    orphaned_faiss_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class IntegrityReport:
    is_consistent: bool
    sqlite_generation: int
    sidecar_generation: int | None
    missing_in_faiss: tuple[int, ...]
    extra_in_faiss: tuple[int, ...]
    pending_documents: tuple[str, ...]
    model_mismatch: bool
    dimension_mismatch: bool
    issues: tuple[str, ...]
