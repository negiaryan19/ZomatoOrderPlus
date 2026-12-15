"""Multi-input, multi-task PyTorch architecture ``OrderPulseNet``."""

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from orderpulse.features.pipeline import CATEGORICAL_FEATURE_COLS, DENSE_FEATURE_COLS


@dataclass(frozen=True)
class ModelArchConfig:
    """Architecture hyperparameters persisted alongside model weights.

    Attributes:
        vocab_sizes: Mapping from categorical column name to vocabulary size (incl. index 0).
        dense_dim: Number of standardised dense input features (default 32).
        text_dim: Input text embedding dimension (default 384).
        text_proj_dim: Projected kitchen-note embedding dimension (default 32).
        use_text: Whether to include the kitchen-note text branch.
        use_entity_embeddings: Whether to use learned embeddings vs one-hot linear projection.
    """

    vocab_sizes: dict[str, int]
    dense_dim: int = len(DENSE_FEATURE_COLS)
    text_dim: int = 384
    text_proj_dim: int = 32
    use_text: bool = True
    use_entity_embeddings: bool = True


def _embedding_dim(col: str, vocab_size: int) -> int:
    """Compute PRD-specified embedding width for each categorical input."""
    if col == "restaurant_id":
        return 24
    if col == "zone_id":
        return 12
    if col == "rider_id":
        return 16
    return min(50, (vocab_size + 1) // 2)


class OrderPulseNet(nn.Module):
    """Multi-input neural network predicting delivery delay (min) and SLA breach logits."""

    def __init__(self, arch: ModelArchConfig) -> None:
        """Construct entity embeddings, dense BatchNorm, text projection, trunk, and dual heads.

        Args:
            arch: Architecture configuration dictionary/dataclass.
        """
        super().__init__()
        self.arch = arch
        self.cat_cols = tuple(col for col in CATEGORICAL_FEATURE_COLS if col in arch.vocab_sizes)

        self.embeddings = nn.ModuleDict()
        self.onehot_projs = nn.ModuleDict()
        cat_total_dim = 0

        for col in self.cat_cols:
            raw_k = arch.vocab_sizes[col]
            if col == "restaurant_id":
                k = max(1201, raw_k)
            elif col == "zone_id":
                k = max(181, raw_k)
            else:
                k = max(2, raw_k)
            emb_w = _embedding_dim(col, k)
            if arch.use_entity_embeddings:
                self.embeddings[col] = nn.Embedding(num_embeddings=k, embedding_dim=emb_w)
            else:
                # Ablation mode: frozen random projection (zero trainable per-entity parameters)
                proj = nn.Linear(k, emb_w, bias=False)
                proj.weight.requires_grad_(False)
                self.onehot_projs[col] = proj
            cat_total_dim += emb_w

        self.dense_bn = nn.BatchNorm1d(arch.dense_dim)
        self.text_proj = nn.Linear(arch.text_dim, arch.text_proj_dim) if arch.use_text else None

        in_dim = cat_total_dim + arch.dense_dim + (arch.text_proj_dim if arch.use_text else 0)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_cls = nn.Linear(128, 1)

    def forward(
        self,
        categoricals: dict[str, torch.Tensor],
        dense: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass returning ``(delay_min_pred, breach_logit)``.

        Args:
            categoricals: Mapping of categorical feature names to ``[B]`` index tensors.
            dense: Dense feature tensor of shape ``[B, 32]``.
            text_emb: Kitchen note MiniLM embeddings of shape ``[B, 384]``.

        Returns:
            Tuple of ``(delay_min, breach_logit)``, each shaped ``[B]``.
        """
        parts: list[torch.Tensor] = []
        for col in self.cat_cols:
            idx_tensor = categoricals[col]
            if self.arch.use_entity_embeddings:
                emb_layer = cast(nn.Embedding, self.embeddings[col])
                max_idx = emb_layer.num_embeddings - 1
                safe_idx = torch.clamp(idx_tensor, min=0, max=max_idx)
                parts.append(emb_layer(safe_idx))
            else:
                proj_layer = cast(nn.Linear, self.onehot_projs[col])
                n_classes = int(proj_layer.in_features)
                safe_idx = torch.clamp(idx_tensor, min=0, max=n_classes - 1)
                onehot = nn.functional.one_hot(safe_idx, num_classes=n_classes).to(dense.dtype)
                parts.append(proj_layer(onehot))

        parts.append(self.dense_bn(dense))
        if self.text_proj is not None:
            parts.append(self.text_proj(text_emb))

        joined = torch.cat(parts, dim=1)
        hidden = self.trunk(joined)
        delay_pred = self.head_reg(hidden).squeeze(-1)
        breach_logit = self.head_cls(hidden).squeeze(-1)
        return delay_pred, breach_logit
