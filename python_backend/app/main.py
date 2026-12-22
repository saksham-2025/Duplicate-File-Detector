"""FastAPI application entry point for the DupDetect AI backend."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import subprocess

from fastapi import FastAPI, HTTPException, Request

from app.api_models import IndexRequest, IndexResponse
from app.database import DatabaseError, IndexConfigMismatchError, MetadataDatabase
from app.embedding_service import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    EmbeddingService,
    ModelLoadError,
)
from app.indexing_service import (
    IndexingService,
    ManifestValidationError,
    ScanExecutionError,
)
from app.vector_store import (
    FaissVectorStore,
    VectorStoreError,
    VectorStoreMismatchError,
)

APP_TITLE = "DupDetect AI API"
APP_VERSION = "0.1.0"
SERVICE_NAME = "DupDetect AI Backend"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200

logger = logging.getLogger(__name__)


def _parse_allowed_roots_env() -> tuple[Path, ...]:
    raw = os.getenv("DUPDETECT_ALLOWED_ROOTS", "")
    roots: list[Path] = []
    for part in raw.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            roots.append(Path(cleaned).resolve())
    return tuple(roots)


def _normalize_for_containment(path: Path) -> Path:
    return Path(os.path.normcase(os.path.abspath(str(path))))


def _is_path_allowed(target: Path, allowed_roots: tuple[Path, ...]) -> bool:
    if not allowed_roots:
        return True
    norm_target = _normalize_for_containment(target)
    for root in allowed_roots:
        norm_root = _normalize_for_containment(root)
        if norm_target == norm_root or norm_target.is_relative_to(norm_root):
            return True
    return False


def _parse_bool_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}


def create_app(
    *,
    data_dir: str | Path | None = None,
    dupdetect_exe: str | Path | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
    embedding_service: EmbeddingService | None = None,
    db: MetadataDatabase | None = None,
    vector_store: FaissVectorStore | None = None,
    indexing_service: IndexingService | None = None,
) -> FastAPI:
    """Create and configure the DupDetect AI FastAPI application.

    Dependencies may be injected for isolated tests. When omitted, services are
    created inside the lifespan handler using environment-driven defaults while
    keeping EmbeddingService lazy-loaded (model is not loaded on startup).

    Resource ownership:
    - If the app constructs its own MetadataDatabase (both ``db`` and
      ``indexing_service`` are omitted), the app owns it and closes it on
      shutdown (and if startup fails while constructing dependent services).
    - If the caller injects ``db`` or ``indexing_service``, the caller retains
      ownership and the app does not close it on shutdown or startup failure.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_roots = (
            tuple(Path(p).resolve() for p in allowed_roots)
            if allowed_roots is not None
            else _parse_allowed_roots_env()
        )
        active_data_dir = (
            Path(data_dir)
            if data_dir is not None
            else Path(os.getenv("DUPDETECT_DATA_DIR", str(DEFAULT_DATA_DIR)))
        )
        active_exe: str | Path | None = (
            dupdetect_exe if dupdetect_exe is not None else os.getenv("DUPDETECT_EXE")
        )

        owns_db = False
        active_db = db
        active_store = vector_store
        active_embedder = embedding_service
        active_indexer = indexing_service

        if active_indexer is not None:
            active_db = active_db if active_db is not None else active_indexer.db
            active_store = (
                active_store if active_store is not None else active_indexer.vector_store
            )
            active_embedder = (
                active_embedder
                if active_embedder is not None
                else active_indexer.embedding_service
            )
        else:
            if active_embedder is None:
                active_embedder = EmbeddingService(
                    model_name=DEFAULT_MODEL_NAME,
                    device=DEFAULT_DEVICE,
                    batch_size=DEFAULT_BATCH_SIZE,
                    normalize=True,
                    local_files_only=_parse_bool_env("DUPDETECT_LOCAL_FILES_ONLY"),
                )
            if active_db is None:
                active_db = MetadataDatabase(
                    active_data_dir / "metadata.db",
                    embedding_model=active_embedder.model_name,
                    embedding_dim=DEFAULT_EMBEDDING_DIM,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                )
                owns_db = True
            try:
                if active_store is None:
                    active_store = FaissVectorStore(
                        active_data_dir / "index.faiss",
                        active_data_dir / "index.meta.json",
                        embedding_model=active_embedder.model_name,
                        embedding_dim=active_db.embedding_dim,
                    )
                active_indexer = IndexingService(
                    db=active_db,
                    vector_store=active_store,
                    embedding_service=active_embedder,
                    dupdetect_exe=active_exe,
                )
            except Exception:
                if owns_db and active_db is not None:
                    active_db.close()
                raise

        application.state.allowed_roots = resolved_roots
        application.state.db = active_db
        application.state.vector_store = active_store
        application.state.embedding_service = active_embedder
        application.state.indexing_service = active_indexer

        try:
            yield
        finally:
            if owns_db and active_db is not None:
                active_db.close()

    application = FastAPI(title=APP_TITLE, version=APP_VERSION, lifespan=lifespan)

    @application.get("/health")
    def health_check() -> dict[str, str]:
        """Return service health metadata for readiness checks."""
        return {
            "status": "healthy",
            "service": SERVICE_NAME,
            "version": APP_VERSION,
        }

    @application.post("/api/v1/index", response_model=IndexResponse)
    def index_directory_endpoint(
        payload: IndexRequest,
        request: Request,
    ) -> IndexResponse:
        """Scan and index a directory using the C++ engine and Python AI pipeline."""
        active_indexer: IndexingService = request.app.state.indexing_service
        permitted_roots: tuple[Path, ...] = request.app.state.allowed_roots

        try:
            target = Path(payload.directory).resolve()
        except PermissionError as exc:
            logger.warning("Permission denied resolving directory: %s", exc)
            raise HTTPException(
                status_code=403,
                detail="Permission denied accessing the requested directory.",
            ) from exc
        except (OSError, ValueError) as exc:
            logger.warning("Invalid directory path: %s", exc)
            raise HTTPException(
                status_code=400,
                detail="Invalid directory path.",
            ) from exc

        # Enforce allow-list BEFORE probing target existence or type.
        if not _is_path_allowed(target, permitted_roots):
            logger.warning("Rejected scan outside allowed roots: %s", target)
            raise HTTPException(
                status_code=403,
                detail="Directory is outside permitted scan roots.",
            )

        try:
            if not target.exists():
                raise HTTPException(status_code=404, detail="Directory not found.")
            if not target.is_dir():
                raise HTTPException(
                    status_code=400,
                    detail="Requested path is not a directory.",
                )
        except PermissionError as exc:
            logger.warning("Permission denied inspecting directory: %s", exc)
            raise HTTPException(
                status_code=403,
                detail="Permission denied accessing the requested directory.",
            ) from exc
        except OSError as exc:
            logger.warning("Failed inspecting directory path: %s", exc)
            raise HTTPException(
                status_code=400,
                detail="Invalid directory path.",
            ) from exc

        try:
            if permitted_roots:
                summary = active_indexer.index_directory(
                    target,
                    prune_missing=payload.prune_missing,
                    retry_errors=payload.retry_errors,
                    allowed_roots=permitted_roots,
                )
            else:
                summary = active_indexer.index_directory(
                    target,
                    prune_missing=payload.prune_missing,
                    retry_errors=payload.retry_errors,
                )
            return IndexResponse.from_summary(summary)
        except PermissionError as exc:
            logger.warning("Permission denied during indexing: %s", exc)
            raise HTTPException(
                status_code=403,
                detail="Permission denied accessing the requested directory.",
            ) from exc
        except FileNotFoundError as exc:
            logger.warning("Directory not found during indexing: %s", exc)
            raise HTTPException(
                status_code=404,
                detail="Directory not found.",
            ) from exc
        except ValueError as exc:
            logger.warning("Invalid indexing input: %s", exc)
            raise HTTPException(
                status_code=400,
                detail="Invalid indexing request.",
            ) from exc
        except ScanExecutionError as exc:
            if isinstance(exc.__cause__, subprocess.TimeoutExpired):
                logger.error("DupDetect scan timed out: %s", exc)
                raise HTTPException(
                    status_code=504,
                    detail="Document scan timed out.",
                ) from exc
            logger.error("DupDetect scan execution failed: %s", exc)
            raise HTTPException(
                status_code=502,
                detail="Document scan failed.",
            ) from exc
        except (ModelLoadError, EmbeddingError) as exc:
            logger.error("Embedding service failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Embedding service is unavailable.",
            ) from exc
        except (IndexConfigMismatchError, VectorStoreMismatchError) as exc:
            logger.error("Index configuration mismatch: %s", exc)
            raise HTTPException(
                status_code=409,
                detail="Index configuration conflicts with existing storage.",
            ) from exc
        except (ManifestValidationError, DatabaseError, VectorStoreError) as exc:
            logger.exception("Indexing storage or manifest error: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Internal indexing error.",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during indexing: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Internal server error.",
            ) from exc

    return application


app = create_app()
