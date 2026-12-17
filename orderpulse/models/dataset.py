"""PyTorch Dataset, custom collate function, and cached MiniLM kitchen-note embeddings."""

import hashlib
import uuid
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from orderpulse.core.logging import get_logger
from orderpulse.features.pipeline import CATEGORICAL_FEATURE_COLS, FeaturePipeline

_logger = get_logger("orderpulse.models.dataset")

TEXT_EMBEDDING_DIM = 384


class OrderSample(TypedDict):
    """Typed single-order tensor sample returned by ``OrderDataset.__getitem__``."""

    categoricals: dict[str, torch.Tensor]
    dense: torch.Tensor
    text_emb: torch.Tensor
    delay_min: torch.Tensor
    sla_breach: torch.Tensor


class OrderBatch(TypedDict):
    """Typed mini-batch dictionary returned by ``order_collate_fn``."""

    categoricals: dict[str, torch.Tensor]
    dense: torch.Tensor
    text_emb: torch.Tensor
    delay_min: torch.Tensor
    sla_breach: torch.Tensor


def encode_texts_minilm(
    texts: list[str],
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> NDArray[np.float32]:
    """Encode unique texts into L2-normalised 384-d embeddings with SentenceTransformers.

    Deduplicates inputs internally so repeated kitchen notes are embedded only once.

    Args:
        texts: List of text strings to encode.
        model_name: HuggingFace SentenceTransformer identifier.

    Returns:
        Array of shape ``(len(texts), 384)`` with ``float32`` unit-norm rows.
    """
    if not texts:
        return np.zeros((0, TEXT_EMBEDDING_DIM), dtype=np.float32)

    unique_texts = list(dict.fromkeys(texts))
    from sentence_transformers import SentenceTransformer

    try:
        encoder = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        encoder = SentenceTransformer(model_name, device="cpu")
    unique_embs = encoder.encode(
        unique_texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    lookup = {txt: unique_embs[idx] for idx, txt in enumerate(unique_texts)}
    return cast(NDArray[np.float32], np.vstack([lookup[t] for t in texts]).astype(np.float32))


def _compute_notes_fingerprint(notes: list[str], model_name: str) -> str:
    """Compute SHA-256 fingerprint over encoder model name and ordered normalized notes."""
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    hasher.update(b"\x00")
    for note in notes:
        hasher.update(note.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def precompute_kitchen_note_embeddings(
    df: pd.DataFrame,
    cache_path: Path,
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> NDArray[np.float32]:
    """Precompute and cache ``kitchen_note`` embeddings once to Parquet.

    Invalidates and regenerates cached embeddings whenever row count, ``order_id``
    ordering, ``kitchen_note`` contents, or ``model_name`` changes.

    Args:
        df: Feature DataFrame containing ``order_id`` and ``kitchen_note``.
        cache_path: Parquet path for cached embeddings.
        model_name: SentenceTransformer model name.

    Returns:
        Float32 matrix of shape ``(len(df), 384)`` aligned to ``df``.
    """
    notes = df["kitchen_note"].fillna("").astype(str).tolist()
    fingerprint = _compute_notes_fingerprint(notes, model_name=model_name)

    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        has_fp = "notes_fingerprint" in cached.columns and len(cached) > 0
        cached_fp = str(cached["notes_fingerprint"].iloc[0]) if has_fp else ""
        if (
            has_fp
            and cached_fp == fingerprint
            and len(cached) == len(df)
            and list(cached["order_id"]) == list(df["order_id"].astype(str))
        ):
            emb_cols = [f"emb_{i}" for i in range(TEXT_EMBEDDING_DIM)]
            _logger.info("loaded_cached_kitchen_embeddings", path=str(cache_path), rows=len(df))
            return cast(NDArray[np.float32], cached[emb_cols].to_numpy(dtype=np.float32))

    embs = encode_texts_minilm(notes, model_name=model_name)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    emb_df = pd.DataFrame(embs, columns=[f"emb_{i}" for i in range(TEXT_EMBEDDING_DIM)])
    emb_df.insert(0, "order_id", df["order_id"].astype(str).to_numpy())
    emb_df["notes_fingerprint"] = fingerprint
    tmp_path = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        emb_df.to_parquet(tmp_path, index=False)
        tmp_path.replace(cache_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    _logger.info("cached_kitchen_embeddings", path=str(cache_path), rows=len(df))
    return embs


class OrderDataset(Dataset[OrderSample]):
    """Multi-input PyTorch Dataset yielding categorical, dense, text, and multi-task labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        pipeline: FeaturePipeline,
        text_embeddings: NDArray[np.float32],
    ) -> None:
        """Initialize tensor arrays for fast zero-copy indexing.

        Args:
            df: Split DataFrame containing categorical, dense, and label columns.
            pipeline: Fitted ``FeaturePipeline``.
            text_embeddings: Precomputed ``(len(df), 384)`` float32 matrix.
        """
        cat_dict = pipeline.encode_categoricals(df)
        self.categoricals: dict[str, torch.Tensor] = {
            col: torch.tensor(arr, dtype=torch.long) for col, arr in cat_dict.items()
        }
        self.dense = torch.tensor(pipeline.transform_dense(df), dtype=torch.float32)
        self.text_emb = torch.tensor(text_embeddings, dtype=torch.float32)
        self.delay_min = torch.tensor(
            df["delay_min"].to_numpy(dtype=np.float32), dtype=torch.float32
        )
        self.sla_breach = torch.tensor(
            df["sla_breach"].to_numpy(dtype=np.float32), dtype=torch.float32
        )
        self._length = len(df)

    def __len__(self) -> int:
        """Return total number of order samples."""
        return self._length

    def __getitem__(self, idx: int) -> OrderSample:
        """Fetch one order sample dictionary."""
        return {
            "categoricals": {col: tensor[idx] for col, tensor in self.categoricals.items()},
            "dense": self.dense[idx],
            "text_emb": self.text_emb[idx],
            "delay_min": self.delay_min[idx],
            "sla_breach": self.sla_breach[idx],
        }


def order_collate_fn(batch: list[OrderSample]) -> OrderBatch:
    """Collate list of ``OrderDataset`` sample dicts into batched tensors.

    Args:
        batch: Non-empty list of sample dictionaries.

    Returns:
        Batched dictionary matching ``OrderPulseNet.forward`` inputs and targets.
    """
    cat_batch: dict[str, torch.Tensor] = {
        col: torch.stack([sample["categoricals"][col] for sample in batch])
        for col in CATEGORICAL_FEATURE_COLS
    }
    return {
        "categoricals": cat_batch,
        "dense": torch.stack([sample["dense"] for sample in batch]),
        "text_emb": torch.stack([sample["text_emb"] for sample in batch]),
        "delay_min": torch.stack([sample["delay_min"] for sample in batch]),
        "sla_breach": torch.stack([sample["sla_breach"] for sample in batch]),
    }
