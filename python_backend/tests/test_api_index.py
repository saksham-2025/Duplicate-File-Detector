"""FastAPI endpoint tests for /health and POST /api/v1/index.

Uses a lightweight in-process ASGI test harness (no httpx dependency required)
that runs the full FastAPI lifespan, routing, Pydantic validation, threadpool
execution, and exception handlers.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import (  # noqa: E402
    DatabaseError,
    IndexConfigMismatchError,
    MetadataDatabase,
)
from app.embedding_service import (  # noqa: E402
    EmbeddingError,
    EmbeddingService,
    ModelLoadError,
)
from app.indexing_service import (  # noqa: E402
    IndexingService,
    ManifestValidationError,
    ScanExecutionError,
)
from app.main import DEFAULT_DATA_DIR, create_app  # noqa: E402
from app.schemas import IndexingError, IndexingSummary  # noqa: E402
from app.vector_store import (  # noqa: E402
    FaissVectorStore,
    VectorStoreError,
    VectorStoreMismatchError,
)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 4


class FakeEncoder:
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


def _write_manifest(manifest_path: Path, root_dir: Path, files: list[Path]) -> Path:
    entries = [
        {
            "path": str(f),
            "size_bytes": f.stat().st_size,
            "extension": f.suffix.lower(),
            "last_modified_utc": "2026-12-23T00:00:00Z",
            "sha256": _sha256_file(f),
            "hash_status": "hashed",
            "is_duplicate": False,
            "duplicate_group_id": None,
        }
        for f in files
    ]
    payload = {
        "schema_version": "1.0",
        "scan": {
            "root_directory": str(root_dir.resolve()),
            "elapsed_seconds": 0.01,
            "hash_mode": "candidates_and_docs",
        },
        "stats": {
            "files_scanned": len(entries),
            "candidate_files": 0,
            "duplicate_groups": 0,
            "duplicate_files": 0,
            "recoverable_bytes": 0,
            "skipped_entries": 0,
            "hash_errors": 0,
        },
        "files": entries,
        "duplicate_groups": [],
    }
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


def _sample_summary(root_directory: str) -> IndexingSummary:
    return IndexingSummary(
        root_directory=root_directory,
        total_manifest_files=3,
        eligible_documents=2,
        newly_indexed=1,
        reused_unchanged=0,
        duplicate_aliases_added=0,
        updated_documents=0,
        removed_paths=0,
        gc_documents=0,
        skipped_empty=0,
        skipped_error_cached=0,
        skipped_unsupported=1,
        skipped_hash_error=0,
        failed_documents=1,
        chunks_added=2,
        vectors_removed=0,
        reconciled_on_start=False,
        pruning_suppressed=False,
        elapsed_seconds=0.123,
        errors=(
            IndexingError(
                path=f"{root_directory}\\bad.pdf",
                stage="extract",
                message="corrupt PDF header",
                content_hash="a" * 64,
            ),
        ),
    )


def _run_with_lifespan(app, requests: list[tuple[str, str, dict | None]]) -> list[tuple[int, dict]]:
    """Run one or more HTTP requests against an ASGI app inside its lifespan."""

    async def _execute() -> list[tuple[int, dict]]:
        startup_done = asyncio.Event()
        shutdown_done = asyncio.Event()
        lifespan_messages = asyncio.Queue()
        await lifespan_messages.put({"type": "lifespan.startup"})
        lifespan_error: list[BaseException] = []

        async def lifespan_receive():
            return await lifespan_messages.get()

        async def lifespan_send(message):
            if message["type"] == "lifespan.startup.complete":
                startup_done.set()
            elif message["type"] == "lifespan.shutdown.complete":
                shutdown_done.set()
            elif message["type"] == "lifespan.startup.failed":
                lifespan_error.append(RuntimeError(message.get("message", "startup failed")))
                startup_done.set()

        lifespan_scope = {"type": "lifespan", "asgi": {"version": "3.0"}}
        lifespan_task = asyncio.create_task(app(lifespan_scope, lifespan_receive, lifespan_send))
        await startup_done.wait()
        if lifespan_error:
            await lifespan_task
            raise lifespan_error[0]

        responses: list[tuple[int, dict]] = []
        try:
            for method, path, body in requests:
                raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
                headers = [(b"host", b"127.0.0.1:8000")]
                if body is not None:
                    headers.append((b"content-type", b"application/json"))
                    headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

                sent_body = False

                async def http_receive():
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": raw_body, "more_body": False}
                    return {"type": "http.disconnect"}

                status_code = 0
                chunks: list[bytes] = []

                async def http_send(message):
                    nonlocal status_code
                    if message["type"] == "http.response.start":
                        status_code = int(message["status"])
                    elif message["type"] == "http.response.body":
                        chunks.append(message.get("body", b""))

                http_scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "query_string": b"",
                    "headers": headers,
                    "client": ("127.0.0.1", 12345),
                    "server": ("127.0.0.1", 8000),
                }
                await app(http_scope, http_receive, http_send)
                responses.append((status_code, json.loads(b"".join(chunks).decode("utf-8"))))
        finally:
            await lifespan_messages.put({"type": "lifespan.shutdown"})
            await shutdown_done.wait()
            await lifespan_task

        return responses

    return asyncio.run(_execute())


class TestFastApiIndexIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self._temp_dir.name)
        self.data_dir = self.temp_path / "data"
        self.scan_dir = self.temp_path / "docs"
        self.scan_dir.mkdir()
        self.encoder = FakeEncoder(dim=DIM)
        self.db = MetadataDatabase(
            self.data_dir / "metadata.db",
            embedding_model=MODEL,
            embedding_dim=DIM,
        )
        self.store = FaissVectorStore(
            self.data_dir / "index.faiss",
            self.data_dir / "index.meta.json",
            embedding_model=MODEL,
            embedding_dim=DIM,
        )
        self.embedder = EmbeddingService(
            model_name=MODEL,
            encoder_loader=lambda *_: self.encoder,
        )
        self.indexer = IndexingService(
            db=self.db,
            vector_store=self.store,
            embedding_service=self.embedder,
        )

    def tearDown(self) -> None:
        try:
            self.db.close()
        except Exception:
            pass
        self._temp_dir.cleanup()

    def _build_app(self, *, allowed_roots=()):
        return create_app(
            data_dir=self.data_dir,
            allowed_roots=allowed_roots,
            embedding_service=self.embedder,
            db=self.db,
            vector_store=self.store,
            indexing_service=self.indexer,
        )

    def test_route_is_sync_def_and_health_unchanged(self) -> None:
        app = self._build_app()
        index_route = next(
            r for r in app.routes if getattr(r, "path", None) == "/api/v1/index"
        )
        self.assertFalse(inspect.iscoroutinefunction(index_route.endpoint))

        [(status, data)] = _run_with_lifespan(app, [("GET", "/health", None)])
        self.assertEqual(status, 200)
        self.assertEqual(
            data,
            {
                "status": "healthy",
                "service": "DupDetect AI Backend",
                "version": "0.1.0",
            },
        )
        self.assertFalse(self.embedder.is_loaded)

    def test_factory_does_not_load_real_model_or_touch_default_data_dir(self) -> None:
        existed_before = DEFAULT_DATA_DIR.exists()
        isolated_data = self.temp_path / "isolated_data"
        fake_embedder = EmbeddingService(
            encoder_loader=lambda *_: FakeEncoder(dim=384)
        )
        app = create_app(
            data_dir=isolated_data,
            embedding_service=fake_embedder,
            allowed_roots=[],
        )
        [(status, data)] = _run_with_lifespan(app, [("GET", "/health", None)])
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "healthy")
        self.assertFalse(fake_embedder.is_loaded)
        self.assertTrue((isolated_data / "metadata.db").is_file())
        self.assertEqual(DEFAULT_DATA_DIR.exists(), existed_before)

    def test_post_index_success_and_parameter_forwarding(self) -> None:
        expected = _sample_summary(str(self.scan_dir.resolve()))
        app = self._build_app()

        with mock.patch.object(
            self.indexer, "index_directory", return_value=expected
        ) as mock_index:
            [(status, body)] = _run_with_lifespan(
                app,
                [
                    (
                        "POST",
                        "/api/v1/index",
                        {
                            "directory": str(self.scan_dir),
                            "prune_missing": False,
                            "retry_errors": True,
                        },
                    )
                ],
            )

        self.assertEqual(status, 200)
        mock_index.assert_called_once_with(
            self.scan_dir.resolve(),
            prune_missing=False,
            retry_errors=True,
        )
        self.assertEqual(body["newly_indexed"], 1)
        self.assertEqual(body["failed_documents"], 1)
        self.assertEqual(body["chunks_added"], 2)
        self.assertEqual(len(body["errors"]), 1)
        self.assertEqual(body["errors"][0]["stage"], "extract")
        self.assertEqual(body["errors"][0]["message"], "corrupt PDF header")

    def test_idempotent_repeated_indexing(self) -> None:
        doc = self.scan_dir / "note.txt"
        doc.write_text("Idempotent API indexing test document.", encoding="utf-8")

        def fake_scan(target_dir: str | Path, *, output_dir: Path) -> Path:
            return _write_manifest(output_dir / "manifest.json", Path(target_dir), [doc])

        app = self._build_app(allowed_roots=[self.scan_dir])
        with mock.patch.object(self.indexer, "run_scan", side_effect=fake_scan):
            [(s1, b1), (s2, b2)] = _run_with_lifespan(
                app,
                [
                    ("POST", "/api/v1/index", {"directory": str(self.scan_dir)}),
                    ("POST", "/api/v1/index", {"directory": str(self.scan_dir)}),
                ],
            )

        self.assertEqual(s1, 200)
        self.assertEqual(b1["newly_indexed"], 1)
        self.assertEqual(s2, 200)
        self.assertEqual(b2["newly_indexed"], 0)
        self.assertEqual(b2["reused_unchanged"], 1)
        self.assertEqual(len(self.encoder.encode_calls), 1)

    def test_request_validation_and_directory_errors(self) -> None:
        file_path = self.scan_dir / "not_a_dir.txt"
        file_path.write_text("file", encoding="utf-8")
        missing_dir = self.temp_path / "does_not_exist"
        app = self._build_app()

        results = _run_with_lifespan(
            app,
            [
                ("POST", "/api/v1/index", {"directory": "   "}),
                ("POST", "/api/v1/index", {"directory": str(self.scan_dir), "extra": 1}),
                ("POST", "/api/v1/index", {"directory": str(missing_dir)}),
                ("POST", "/api/v1/index", {"directory": str(file_path)}),
            ],
        )
        self.assertEqual([code for code, _ in results], [422, 422, 404, 400])

    def test_allowed_roots_enforcement_and_env_var(self) -> None:
        sibling = self.temp_path / "docs_backup"
        sibling.mkdir()
        sub = self.scan_dir / "sub"
        sub.mkdir()
        expected = _sample_summary(str(sub.resolve()))

        with mock.patch.dict(
            os.environ,
            {"DUPDETECT_ALLOWED_ROOTS": str(self.scan_dir)},
            clear=False,
        ):
            app = self._build_app(allowed_roots=None)
            with mock.patch.object(
                self.indexer, "index_directory", return_value=expected
            ) as mock_index:
                results = _run_with_lifespan(
                    app,
                    [
                        ("POST", "/api/v1/index", {"directory": str(sub)}),
                        ("POST", "/api/v1/index", {"directory": str(sibling)}),
                        (
                            "POST",
                            "/api/v1/index",
                            {"directory": str(self.scan_dir / ".." / "docs_backup")},
                        ),
                    ],
                )
        self.assertEqual([code for code, _ in results], [200, 403, 403])
        mock_index.assert_called_once_with(
            sub.resolve(),
            prune_missing=True,
            retry_errors=False,
            allowed_roots=(self.scan_dir.resolve(),),
        )

    def test_allowed_roots_blocks_escaping_entry_end_to_end(self) -> None:
        outside = self.temp_path / "outside_api"
        outside.mkdir()
        good = self.scan_dir / "good.txt"
        good.write_text("Permitted API document.", encoding="utf-8")
        escape = self.scan_dir / "escape.txt"
        escape.write_text("placeholder", encoding="utf-8")
        outside_secret = outside / "secret.txt"
        outside_secret.write_text("SECRET API CONTENT", encoding="utf-8")

        def fake_scan(target_dir: str | Path, *, output_dir: Path) -> Path:
            return _write_manifest(
                output_dir / "manifest.json", Path(target_dir), [good, escape]
            )

        real_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self == escape:
                return real_resolve(outside_secret, strict=strict)
            return real_resolve(path_self, strict=strict)

        app = self._build_app(allowed_roots=[self.scan_dir])
        with (
            mock.patch.object(self.indexer, "run_scan", side_effect=fake_scan),
            mock.patch.object(Path, "resolve", autospec=True, side_effect=fake_resolve),
        ):
            [(status, body)] = _run_with_lifespan(
                app,
                [("POST", "/api/v1/index", {"directory": str(self.scan_dir)})],
            )

        self.assertEqual(status, 200)
        self.assertEqual(body["newly_indexed"], 1)
        self.assertEqual(body["failed_documents"], 1)
        self.assertEqual(body["errors"][0]["stage"], "policy")
        self.assertIsNone(body["errors"][0]["content_hash"])
        self.assertNotIn("secret", json.dumps(body).lower())
        self.assertIsNone(self.db.get_document(_sha256_file(outside_secret)))

    def test_null_byte_and_resolve_value_error_handling(self) -> None:
        app = self._build_app()
        [(null_status, null_body)] = _run_with_lifespan(
            app,
            [("POST", "/api/v1/index", {"directory": f"{self.scan_dir}\\a\x00b"})],
        )
        self.assertEqual(null_status, 422)
        self.assertNotIn("traceback", json.dumps(null_body).lower())

        real_resolve = Path.resolve

        def failing_resolve(path_self: Path, strict: bool = False) -> Path:
            if str(path_self) == str(self.scan_dir):
                raise ValueError("stat: embedded null character in C:\\secret\\path")
            return real_resolve(path_self, strict=strict)

        with mock.patch.object(
            Path, "resolve", autospec=True, side_effect=failing_resolve
        ):
            [(err_status, err_body)] = _run_with_lifespan(
                app,
                [("POST", "/api/v1/index", {"directory": str(self.scan_dir)})],
            )
        self.assertEqual(err_status, 400)
        self.assertEqual(err_body, {"detail": "Invalid directory path."})
        self.assertNotIn("secret", json.dumps(err_body).lower())
        self.assertNotIn("traceback", json.dumps(err_body).lower())

    def test_exception_to_http_status_mappings_without_leaking_internals(self) -> None:
        timeout_err = ScanExecutionError("timeout secret path")
        timeout_err.__cause__ = subprocess.TimeoutExpired(cmd="DupDetect", timeout=10)

        cases = [
            (PermissionError("C:\\secret\\acl"), 403),
            (FileNotFoundError("C:\\secret\\missing"), 404),
            (ValueError("C:\\secret\\bad"), 400),
            (ScanExecutionError("C:\\secret\\exe failed"), 502),
            (timeout_err, 504),
            (ModelLoadError("C:\\secret\\model"), 503),
            (EmbeddingError("C:\\secret\\embed"), 503),
            (IndexConfigMismatchError("C:\\secret\\db mismatch"), 409),
            (VectorStoreMismatchError("C:\\secret\\faiss mismatch"), 409),
            (ManifestValidationError("C:\\secret\\manifest"), 500),
            (DatabaseError("C:\\secret\\sqlite"), 500),
            (VectorStoreError("C:\\secret\\faiss"), 500),
            (RuntimeError("Traceback C:\\secret\\internal"), 500),
        ]

        for exc, expected_status in cases:
            with self.subTest(exc=type(exc).__name__, status=expected_status):
                # Fresh DB per subTest; caller owns and closes injected DBs.
                sub_dir = self.temp_path / f"sub_{expected_status}_{type(exc).__name__}"
                sub_db = MetadataDatabase(
                    sub_dir / "metadata.db",
                    embedding_model=MODEL,
                    embedding_dim=DIM,
                )
                try:
                    sub_store = FaissVectorStore(
                        sub_dir / "index.faiss",
                        sub_dir / "index.meta.json",
                        embedding_model=MODEL,
                        embedding_dim=DIM,
                    )
                    sub_indexer = IndexingService(
                        db=sub_db,
                        vector_store=sub_store,
                        embedding_service=self.embedder,
                    )
                    app = create_app(
                        data_dir=sub_dir,
                        allowed_roots=[],
                        embedding_service=self.embedder,
                        db=sub_db,
                        vector_store=sub_store,
                        indexing_service=sub_indexer,
                    )
                    with mock.patch.object(sub_indexer, "index_directory", side_effect=exc):
                        [(status, body)] = _run_with_lifespan(
                            app,
                            [("POST", "/api/v1/index", {"directory": str(self.scan_dir)})],
                        )
                    self.assertEqual(status, expected_status)
                    self.assertNotIn("secret", body["detail"].lower())
                    self.assertNotIn("traceback", body["detail"].lower())
                finally:
                    sub_db.close()

    def test_injected_database_is_not_closed_on_shutdown(self) -> None:
        app1 = self._build_app()
        app2 = self._build_app()
        with mock.patch.object(self.db, "close", wraps=self.db.close) as mock_close:
            [(s1, _)] = _run_with_lifespan(app1, [("GET", "/health", None)])
            # Caller-owned DB remains usable across multiple app lifespans.
            meta = self.db.get_index_meta()
            [(s2, _)] = _run_with_lifespan(app2, [("GET", "/health", None)])
        self.assertEqual(s1, 200)
        self.assertEqual(s2, 200)
        self.assertEqual(meta.embedding_model, MODEL)
        mock_close.assert_not_called()

    def test_app_owned_database_closed_on_shutdown(self) -> None:
        owned_data = self.temp_path / "owned_data"
        fake_embedder = EmbeddingService(
            encoder_loader=lambda *_: FakeEncoder(dim=384)
        )
        app = create_app(
            data_dir=owned_data,
            embedding_service=fake_embedder,
            allowed_roots=[],
        )
        with mock.patch.object(
            MetadataDatabase, "close", autospec=True, wraps=MetadataDatabase.close
        ) as mock_close:
            [(status, _)] = _run_with_lifespan(app, [("GET", "/health", None)])

        self.assertEqual(status, 200)
        mock_close.assert_called_once()
        with self.assertRaises(Exception):
            app.state.db.get_index_meta()

    def test_app_owned_database_closed_on_startup_failure(self) -> None:
        failed_data = self.temp_path / "failed_startup_data"
        fake_embedder = EmbeddingService(
            encoder_loader=lambda *_: FakeEncoder(dim=384)
        )
        app = create_app(
            data_dir=failed_data,
            embedding_service=fake_embedder,
            allowed_roots=[],
        )
        with (
            mock.patch("app.main.FaissVectorStore", side_effect=RuntimeError("boom")),
            mock.patch.object(
                MetadataDatabase, "close", autospec=True, wraps=MetadataDatabase.close
            ) as mock_close,
        ):
            with self.assertRaises(RuntimeError):
                _run_with_lifespan(app, [("GET", "/health", None)])
        mock_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
