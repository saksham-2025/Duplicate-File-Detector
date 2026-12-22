"""Focused unit tests for app.embedding_service using an injectable fake encoder."""

from __future__ import annotations

import concurrent.futures
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.embedding_service import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    EmbeddingService,
    ModelLoadError,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_ST = importlib.util.find_spec("sentence_transformers") is not None
RUN_INTEGRATION = os.getenv("RUN_EMBEDDING_INTEGRATION_TESTS") == "1"


class FakeEncoder:
    """Deterministic fake SentenceTransformer encoder for unit tests."""

    def __init__(
        self,
        dim: int = DEFAULT_EMBEDDING_DIM,
        return_zero_for: str | None = None,
        fortran_float64: bool = False,
        override_output: object = None,
        omit_dim_method: bool = False,
    ) -> None:
        self._dim = dim
        self._return_zero_for = return_zero_for
        self._fortran_float64 = fortran_float64
        self._override_output = override_output
        self.calls: list[dict[str, object]] = []
        if omit_dim_method:
            self.get_embedding_dimension = None  # type: ignore[assignment]

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> object:
        import numpy as np

        self.calls.append(
            {
                "texts": list(texts),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        if self._override_output is not None:
            return self._override_output

        matrix = np.zeros((len(texts), self._dim), dtype=np.float64)
        for row_idx, text in enumerate(texts):
            if text == self._return_zero_for:
                continue
            for col_idx in range(self._dim):
                matrix[row_idx, col_idx] = float((len(text) + row_idx + 1) * (col_idx % 7 + 1))

        if self._fortran_float64:
            return np.asfortranarray(matrix, dtype=np.float64)
        return matrix


class TestEmbeddingServiceValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        service = EmbeddingService()
        self.assertEqual(service.model_name, DEFAULT_MODEL_NAME)
        self.assertEqual(service.device, DEFAULT_DEVICE)
        self.assertEqual(service.batch_size, DEFAULT_BATCH_SIZE)
        self.assertEqual(DEFAULT_MODEL_NAME, "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(DEFAULT_DEVICE, "cpu")
        self.assertEqual(DEFAULT_EMBEDDING_DIM, 384)
        self.assertEqual(DEFAULT_BATCH_SIZE, 32)
        self.assertTrue(service.normalize)
        self.assertFalse(service.is_loaded)

    def test_invalid_constructor_args(self) -> None:
        with self.assertRaises(ValueError):
            EmbeddingService(model_name="   ")
        with self.assertRaises(ValueError):
            EmbeddingService(device="")
        for bad_batch in (0, -1, -32):
            with self.assertRaises(ValueError):
                EmbeddingService(batch_size=bad_batch)
        for bad_batch_type in (True, False, 32.0, "32", None):
            with self.assertRaises(TypeError):
                EmbeddingService(batch_size=bad_batch_type)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EmbeddingService(normalize="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EmbeddingService(local_files_only=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EmbeddingService(encoder_loader="not_callable")  # type: ignore[arg-type]

    def test_rejects_non_list_and_bare_strings(self) -> None:
        service = EmbeddingService(encoder_loader=lambda *_: FakeEncoder())
        for bad_input in ("hello", b"bytes", ("a", "b"), None, 42):
            with self.assertRaises(TypeError):
                service.embed_texts(bad_input)  # type: ignore[arg-type]
        self.assertFalse(service.is_loaded)

    def test_rejects_non_string_and_empty_chunks(self) -> None:
        service = EmbeddingService(encoder_loader=lambda *_: FakeEncoder())
        with self.assertRaises(TypeError):
            service.embed_texts(["valid", 123])  # type: ignore[list-item]
        for bad_chunk in ("", "   ", "\t\n "):
            with self.assertRaises(ValueError):
                service.embed_texts(["valid", bad_chunk])
        self.assertFalse(service.is_loaded)

    def test_invalid_query_input(self) -> None:
        service = EmbeddingService(encoder_loader=lambda *_: FakeEncoder())
        with self.assertRaises(TypeError):
            service.embed_query(123)  # type: ignore[arg-type]
        for bad_query in ("", "   \n"):
            with self.assertRaises(ValueError):
                service.embed_query(bad_query)
        self.assertFalse(service.is_loaded)

    def test_model_load_errors(self) -> None:
        def raise_import_error(*_: object) -> object:
            raise ImportError("missing package")

        service_missing = EmbeddingService(encoder_loader=raise_import_error)
        with self.assertRaises(ModelLoadError):
            service_missing.load()

        def raise_runtime_error(*_: object) -> object:
            raise RuntimeError("offline download failed")

        service_fail = EmbeddingService(encoder_loader=raise_runtime_error)
        with self.assertRaises(ModelLoadError):
            service_fail.load()

        service_bad_encoder = EmbeddingService(encoder_loader=lambda *_: object())
        with self.assertRaises(ModelLoadError):
            service_bad_encoder.load()


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed in the current environment")
class TestEmbeddingServiceWithNumpy(unittest.TestCase):
    def test_empty_list_does_not_load_model(self) -> None:
        load_count = 0

        def loader(*_: object) -> FakeEncoder:
            nonlocal load_count
            load_count += 1
            return FakeEncoder()

        service = EmbeddingService(encoder_loader=loader)
        empty = service.embed_texts([])
        self.assertEqual(empty.shape, (0, 0))
        self.assertEqual(empty.dtype.name, "float32")
        self.assertTrue(empty.flags.c_contiguous)
        self.assertEqual(load_count, 0)
        self.assertFalse(service.is_loaded)

        # Once loaded, empty input reflects the known embedding dimension.
        service.load()
        empty_loaded = service.embed_texts([])
        self.assertEqual(empty_loaded.shape, (0, 384))
        self.assertEqual(load_count, 1)

    def test_output_shape_dtype_contiguity_and_normalization(self) -> None:
        import numpy as np

        encoder = FakeEncoder(dim=384, fortran_float64=True)
        load_args: list[tuple[str, str, bool]] = []

        def loader(name: str, device: str, local_only: bool) -> FakeEncoder:
            load_args.append((name, device, local_only))
            return encoder

        service = EmbeddingService(encoder_loader=loader)
        vectors = service.embed_texts(["first chunk", "second chunk text"])

        self.assertEqual(
            load_args,
            [(DEFAULT_MODEL_NAME, DEFAULT_DEVICE, False)],
        )
        self.assertEqual(service.embedding_dim, 384)
        self.assertEqual(vectors.shape, (2, 384))
        self.assertEqual(vectors.dtype, np.float32)
        self.assertTrue(vectors.flags.c_contiguous)
        self.assertEqual(encoder.calls[0]["batch_size"], 32)
        self.assertTrue(encoder.calls[0]["normalize_embeddings"])
        self.assertFalse(encoder.calls[0]["show_progress_bar"])

        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)

        query_vec = service.embed_query("search query")
        self.assertEqual(query_vec.shape, (384,))
        self.assertEqual(query_vec.dtype, np.float32)
        self.assertTrue(query_vec.flags.c_contiguous)
        np.testing.assert_allclose(np.linalg.norm(query_vec), 1.0, atol=1e-5)

    def test_normalize_false_preserves_raw_magnitude(self) -> None:
        import numpy as np

        encoder = FakeEncoder(dim=4)
        service = EmbeddingService(normalize=False, encoder_loader=lambda *_: encoder)
        vectors = service.embed_texts(["hello"])
        self.assertGreater(float(np.linalg.norm(vectors[0])), 1.5)
        self.assertFalse(encoder.calls[0]["normalize_embeddings"])

    def test_zero_vector_safety(self) -> None:
        import numpy as np

        encoder = FakeEncoder(dim=8, return_zero_for="ZERO")
        service = EmbeddingService(encoder_loader=lambda *_: encoder)
        vectors = service.embed_texts(["ZERO", "non-zero chunk"])

        self.assertTrue(np.isfinite(vectors).all())
        np.testing.assert_array_equal(vectors[0], np.zeros(8, dtype=np.float32))
        np.testing.assert_allclose(np.linalg.norm(vectors[1]), 1.0, atol=1e-5)

    def test_lazy_loading_and_reuse(self) -> None:
        load_count = 0

        def loader(*_: object) -> FakeEncoder:
            nonlocal load_count
            load_count += 1
            return FakeEncoder(dim=16)

        service = EmbeddingService(encoder_loader=loader)
        self.assertFalse(service.is_loaded)
        self.assertEqual(load_count, 0)

        service.embed_texts(["chunk one"])
        service.embed_texts(["chunk two", "chunk three"])
        service.embed_query("query")

        self.assertTrue(service.is_loaded)
        self.assertEqual(load_count, 1)

    def test_concurrent_model_loading_loads_once(self) -> None:
        load_count = 0
        count_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def slow_loader(*_: object) -> FakeEncoder:
            nonlocal load_count
            time.sleep(0.05)
            with count_lock:
                load_count += 1
            return FakeEncoder(dim=16)

        service = EmbeddingService(encoder_loader=slow_loader)

        def worker(idx: int) -> object:
            barrier.wait()
            return service.embed_texts([f"worker chunk {idx}"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(worker, range(6)))

        self.assertEqual(load_count, 1)
        for vecs in results:
            self.assertEqual(vecs.shape, (1, 16))
            self.assertEqual(vecs.dtype.name, "float32")

    def test_invalid_encoder_outputs_raise_embedding_error(self) -> None:
        import numpy as np

        bad_outputs = [
            np.ones((4,), dtype=np.float32),                 # 1D instead of 2D
            np.ones((1, 4), dtype=np.float32),               # wrong row count
            np.ones((2, 0), dtype=np.float32),               # zero dimension
            np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float32),  # NaN
            np.array([[1.0, np.inf], [0.0, 1.0]], dtype=np.float32),  # Inf
        ]
        for bad in bad_outputs:
            service = EmbeddingService(
                encoder_loader=lambda *_, out=bad: FakeEncoder(dim=2, override_output=out)
            )
            with self.assertRaises(EmbeddingError):
                service.embed_texts(["a", "b"])


@unittest.skipUnless(
    HAS_NUMPY and HAS_ST and RUN_INTEGRATION,
    "Set RUN_EMBEDDING_INTEGRATION_TESTS=1 with sentence-transformers installed to run.",
)
class TestEmbeddingServiceIntegration(unittest.TestCase):
    def test_real_all_minilm_l6_v2_semantic_similarity(self) -> None:
        import numpy as np

        service = EmbeddingService()
        vectors = service.embed_texts(
            [
                "Invoice payment receipt for automobile repair",
                "Billing statement due for car maintenance",
                "Quantum entanglement wave function equation",
            ]
        )
        self.assertEqual(service.embedding_dim, 384)
        self.assertEqual(vectors.shape, (3, 384))
        self.assertEqual(vectors.dtype, np.float32)
        self.assertTrue(vectors.flags.c_contiguous)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

        sim_related = float(vectors[0] @ vectors[1])
        sim_unrelated = float(vectors[0] @ vectors[2])
        self.assertGreater(sim_related, sim_unrelated)


if __name__ == "__main__":
    unittest.main()
