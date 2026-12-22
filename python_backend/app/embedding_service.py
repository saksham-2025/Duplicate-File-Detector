"""Standalone semantic embedding service for DupDetect AI.

Uses sentence-transformers/all-MiniLM-L6-v2 (384-d) on CPU by default and
returns L2-normalized, C-contiguous float32 NumPy arrays ready for future
FAISS inner-product indexing.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_BATCH_SIZE = 32

EncoderLoader = Callable[[str, str, bool], Any]


class EmbeddingError(Exception):
    """Raised when embedding validation, encoding, or output checks fail."""


class ModelLoadError(EmbeddingError):
    """Raised when the embedding model or runtime dependency cannot be loaded."""


def _import_numpy() -> Any:
    """Import numpy lazily so module import works before ML dependencies are installed."""
    try:
        import numpy as np

        return np
    except ImportError as exc:
        raise EmbeddingError(
            "numpy is not installed. Run: pip install -r python_backend/requirements.txt"
        ) from exc


class EmbeddingService:
    """Lazily loads and reuses a Sentence Transformers encoder for text chunks."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = DEFAULT_DEVICE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize: bool = True,
        local_files_only: bool = False,
        encoder_loader: EncoderLoader | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError(
                f"batch_size must be an int, got {type(batch_size).__name__}."
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if not isinstance(normalize, bool):
            raise TypeError(
                f"normalize must be a bool, got {type(normalize).__name__}."
            )
        if not isinstance(local_files_only, bool):
            raise TypeError(
                "local_files_only must be a bool, "
                f"got {type(local_files_only).__name__}."
            )
        if encoder_loader is not None and not callable(encoder_loader):
            raise TypeError("encoder_loader must be callable or None.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.local_files_only = local_files_only
        self._encoder_loader = encoder_loader

        self._model: Any = None
        self._embedding_dim: int | None = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True if the encoder model is currently loaded in memory."""
        return self._model is not None

    @property
    def embedding_dim(self) -> int:
        """Return the loaded encoder's vector dimension."""
        self._load_model()
        if self._embedding_dim is None:
            raise EmbeddingError(
                f"Embedding dimension is not yet known for model '{self.model_name}'."
            )
        return self._embedding_dim

    def load(self) -> None:
        """Eagerly load the encoder model in a thread-safe manner."""
        self._load_model()

    def _load_model(self) -> Any:
        """Load and cache the encoder once using double-checked locking."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model

            try:
                if self._encoder_loader is not None:
                    model = self._encoder_loader(
                        self.model_name,
                        self.device,
                        self.local_files_only,
                    )
                else:
                    from sentence_transformers import SentenceTransformer

                    init_kwargs: dict[str, Any] = {"device": self.device}
                    if self.local_files_only:
                        init_kwargs["local_files_only"] = True
                    model = SentenceTransformer(self.model_name, **init_kwargs)
            except ModelLoadError:
                raise
            except ImportError as exc:
                raise ModelLoadError(
                    "sentence-transformers is not installed. "
                    "Run: pip install -r python_backend/requirements.txt"
                ) from exc
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc

            if model is None or not callable(getattr(model, "encode", None)):
                raise ModelLoadError(
                    f"Loaded encoder for '{self.model_name}' does not provide "
                    "a callable encode() method."
                )

            if hasattr(model, "get_embedding_dimension"):
                dim = model.get_embedding_dimension()
                if not isinstance(dim, bool) and isinstance(dim, int) and dim > 0:
                    self._embedding_dim = dim

            self._model = model
            return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate float32 C-contiguous embeddings for a list of text chunks.

        Raises:
            TypeError: If texts is not a list or any element is not a str.
            ValueError: If any chunk is empty or whitespace-only.
            ModelLoadError: If loading the encoder fails.
            EmbeddingError: If numpy is unavailable or encoder output is invalid.
        """
        if not isinstance(texts, list):
            raise TypeError(
                f"texts must be a list of strings, got {type(texts).__name__}."
            )

        for index, item in enumerate(texts):
            if not isinstance(item, str):
                raise TypeError(
                    f"All chunks must be str; element at index {index} "
                    f"is {type(item).__name__}."
                )
            if not item.strip():
                raise ValueError(
                    f"Chunk at index {index} is empty or whitespace-only."
                )

        np = _import_numpy()

        if not texts:
            dim = self._embedding_dim if self._embedding_dim is not None else 0
            return np.empty((0, dim), dtype=np.float32)

        model = self._load_model()

        try:
            raw_vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to encode {len(texts)} text chunk(s): {exc}"
            ) from exc

        vectors = np.ascontiguousarray(raw_vectors, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
            raise EmbeddingError(
                f"Expected 2D embeddings of shape ({len(texts)}, D) with D > 0, "
                f"got {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise EmbeddingError("Encoder returned non-finite (NaN or Inf) values.")

        if self._embedding_dim is None:
            self._embedding_dim = int(vectors.shape[1])
        elif vectors.shape[1] != self._embedding_dim:
            raise EmbeddingError(
                f"Inconsistent embedding dimension: expected {self._embedding_dim}, "
                f"got {vectors.shape[1]}."
            )

        if self.normalize:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            nonzero = norms > 0.0
            np.divide(vectors, norms, out=vectors, where=nonzero)

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a 1D float32 C-contiguous embedding for a single search query."""
        if not isinstance(query, str):
            raise TypeError(f"query must be a str, got {type(query).__name__}.")
        if not query.strip():
            raise ValueError("query must not be empty or whitespace-only.")
        return self.embed_texts([query])[0]
