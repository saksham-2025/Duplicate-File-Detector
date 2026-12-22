"""Pydantic request and response models for the DupDetect AI HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas import IndexingError, IndexingSummary


class IndexRequest(BaseModel):
    """Request payload for POST /api/v1/index."""

    model_config = ConfigDict(extra="forbid")

    directory: str = Field(
        ...,
        min_length=1,
        description="Directory path to scan and index.",
    )
    prune_missing: bool = Field(
        default=True,
        description="Remove previously indexed paths missing under the scanned root.",
    )
    retry_errors: bool = Field(
        default=False,
        description="Retry documents previously cached with extraction errors.",
    )

    @field_validator("directory")
    @classmethod
    def validate_directory_not_blank(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("directory must not contain null characters.")
        stripped = value.strip()
        if not stripped:
            raise ValueError("directory must not be empty or whitespace-only.")
        return stripped


class IndexingErrorResponse(BaseModel):
    """Serialized representation of a per-document indexing error."""

    path: str
    stage: str
    message: str
    content_hash: str | None = None

    @classmethod
    def from_error(cls, error: IndexingError) -> IndexingErrorResponse:
        return cls(
            path=error.path,
            stage=error.stage,
            message=error.message,
            content_hash=error.content_hash,
        )


class IndexResponse(BaseModel):
    """Complete IndexingSummary response returned by POST /api/v1/index."""

    root_directory: str
    total_manifest_files: int
    eligible_documents: int
    newly_indexed: int
    reused_unchanged: int
    duplicate_aliases_added: int
    updated_documents: int
    removed_paths: int
    gc_documents: int
    skipped_empty: int
    skipped_error_cached: int
    skipped_unsupported: int
    skipped_hash_error: int
    failed_documents: int
    chunks_added: int
    vectors_removed: int
    reconciled_on_start: bool
    pruning_suppressed: bool
    elapsed_seconds: float
    errors: list[IndexingErrorResponse]

    @classmethod
    def from_summary(cls, summary: IndexingSummary) -> IndexResponse:
        return cls(
            root_directory=summary.root_directory,
            total_manifest_files=summary.total_manifest_files,
            eligible_documents=summary.eligible_documents,
            newly_indexed=summary.newly_indexed,
            reused_unchanged=summary.reused_unchanged,
            duplicate_aliases_added=summary.duplicate_aliases_added,
            updated_documents=summary.updated_documents,
            removed_paths=summary.removed_paths,
            gc_documents=summary.gc_documents,
            skipped_empty=summary.skipped_empty,
            skipped_error_cached=summary.skipped_error_cached,
            skipped_unsupported=summary.skipped_unsupported,
            skipped_hash_error=summary.skipped_hash_error,
            failed_documents=summary.failed_documents,
            chunks_added=summary.chunks_added,
            vectors_removed=summary.vectors_removed,
            reconciled_on_start=summary.reconciled_on_start,
            pruning_suppressed=summary.pruning_suppressed,
            elapsed_seconds=summary.elapsed_seconds,
            errors=[IndexingErrorResponse.from_error(err) for err in summary.errors],
        )
