"""Multilingual MiniLM embedding helper with explicit L2 normalisation."""

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


def l2_normalize(vectors: NDArray[np.floating]) -> NDArray[np.float32]:
    """L2-normalise each row vector so inner products equal cosine similarities.

    Args:
        vectors: 2-D matrix ``(N, D)`` or 1-D vector ``(D,)``.

    Returns:
        L2-normalised ``float32`` array with identical shape.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


class PolicyEmbedder:
    """Wrapper around multilingual MiniLM producing L2-normalised 384-d embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        """Load SentenceTransformer model once on CPU (preferring local cache first)."""
        self.model_name = model_name
        try:
            self._model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode texts into L2-normalised ``(len(texts), 384)`` float32 vectors.

        Args:
            texts: List of clause or query strings.

        Returns:
            L2-normalised embedding matrix.
        """
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        raw = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return l2_normalize(raw)
