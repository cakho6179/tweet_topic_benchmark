"""Pooling and classification heads that sit on top of a token-level encoder.

Two ideas live here, each with a short statement of what it can and cannot do:

AttentionPooling
    Learns a score per token and takes the weighted average, instead of trusting a single ``<s>``/``[CLS]``
    vector. In a 28-word tweet the topical cue ("goal", "Billboard", "vaccine") can sit anywhere, so letting
    the model choose where to look is a reasonable inductive bias. It adds ~200k parameters; whether it beats
    plain CLS pooling on this dataset is an empirical question.

MultiSampleDropoutHead
    Applies several independent dropout masks to the *same* pooled vector and shares one linear layer.
    It is a **training-time** regulariser: with dropout off (eval mode) all branches are identical, so at
    inference it is exactly one linear layer. In training it returns the per-branch logits so that the loss
    can be averaged over branches (the formulation of Inoue, 2019) rather than over averaged logits.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from tweet_topic.data.taxonomy import TOPIC_CLASSES, TOPIC_DESCRIPTIONS
from tweet_topic.models._backbone import pool_tokens

LABEL_DESCRIPTIONS: List[str] = [TOPIC_DESCRIPTIONS[c] for c in TOPIC_CLASSES]


class AttentionPooling(nn.Module):
    """Additive attention pooling.

    u_i = tanh(W h_i + b),  alpha_i = softmax_i(v^T u_i),  h_pool = sum_i alpha_i h_i
    """

    def __init__(self, hidden_size: int, attn_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(hidden_size, attn_dim)
        self.context = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.context(torch.tanh(self.proj(hidden))).squeeze(-1)  # [B, L]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.to(scores.device) == 0, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores, dim=-1)
        pooled = torch.sum(alpha.unsqueeze(-1) * hidden, dim=1)
        return pooled, alpha


class ResidualHybridPooling(nn.Module):
    """Residual fusion of [CLS], Masked Mean Pooling, and Learned Attention Pooling with LayerNorm.

    h_hybrid = LayerNorm(h_cls + w_mean * h_mean + w_attn * h_attn)
    Preserves pretrained [CLS] knowledge while harvesting dispersed multi-topic signals across the tweet.
    """

    def __init__(self, hidden_size: int, attn_dim: int = 256):
        super().__init__()
        self.attn_pool = AttentionPooling(hidden_size, attn_dim)
        self.w_mean = nn.Parameter(torch.tensor(0.5))
        self.w_attn = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(hidden_size)

    def forward(
        self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_cls = hidden[:, 0, :]
        h_mean = pool_tokens(hidden, attention_mask, "mean")
        h_attn, alpha = self.attn_pool(hidden, attention_mask)
        fused = h_cls + self.w_mean * h_mean + self.w_attn * h_attn
        return self.norm(fused), alpha


class MultiSampleDropoutHead(nn.Module):
    """Shared linear layer evaluated under several independent dropout masks.

    Training mode returns logits of shape [S, B, C]; eval mode returns [B, C].
    """

    def __init__(self, in_dim: int, num_classes: int, num_samples: int = 5, dropout: Union[float, Sequence[float]] = 0.2):
        super().__init__()
        if isinstance(dropout, (int, float)):
            probs = [float(dropout)] * num_samples
        else:
            probs = [float(p) for p in dropout]
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in probs])
        self.fc = nn.Linear(in_dim, num_classes)

    @property
    def num_samples(self) -> int:
        return len(self.dropouts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            branches = torch.stack([self.fc(drop(x)) for drop in self.dropouts], dim=0)
            return branches if self.num_samples > 1 else branches[0]
        return self.fc(x)


def reduce_multisample_loss(
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Averages the loss over MSD branches ([S, B, C]); passes plain [B, C] logits straight through."""
    if logits.dim() == 3:
        return torch.stack([criterion(branch, labels) for branch in logits], dim=0).mean()
    return criterion(logits, labels)


class LayerWeightedFusion(nn.Module):
    """Learns softmax weights over the top-k Transformer hidden layers."""

    def __init__(self, num_layers: int = 4):
        super().__init__()
        self.num_layers = int(num_layers)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers))

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        layers = hidden_states[-self.num_layers :]
        weights = torch.softmax(self.layer_logits, dim=0)
        stacked = torch.stack(layers, dim=0)
        return torch.sum(weights.view(-1, 1, 1, 1) * stacked, dim=0)


class ResidualLabelInteractionHead(nn.Module):
    """Refines independent logits with a zero-initialized residual label-correlation MLP."""

    def __init__(self, num_classes: int = 19, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(num_classes)
        self.fc1 = nn.Linear(num_classes, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.gamma = nn.Parameter(torch.tensor(0.2))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(logits)))))
        return logits + self.gamma * delta


class LabelSpecificAttentionHead(nn.Module):
    """Per-class semantic cross-attention pooling + multi-sample dropout scoring."""

    def __init__(
        self,
        hidden_size: int,
        num_classes: int = 19,
        attn_dim: int = 256,
        num_samples: int = 5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.label_queries = nn.Parameter(torch.randn(self.num_classes, hidden_size) * 0.02)
        self.q_proj = nn.Linear(hidden_size, attn_dim)
        self.k_proj = nn.Linear(hidden_size, attn_dim)
        self.w_mean = nn.Parameter(torch.tensor(0.3))
        self.w_label = nn.Parameter(torch.tensor(0.3))
        self.norm = nn.LayerNorm(hidden_size)
        n_drops = max(1, int(num_samples))
        self.dropouts = nn.ModuleList([nn.Dropout(float(dropout)) for _ in range(n_drops)])
        self.class_weight = nn.Parameter(torch.empty(self.num_classes, hidden_size))
        nn.init.xavier_uniform_(self.class_weight)
        self.class_bias = nn.Parameter(torch.zeros(self.num_classes))

    @torch.no_grad()
    def set_semantic_queries(self, embeddings: torch.Tensor) -> None:
        normed = nn.functional.normalize(embeddings.detach().float(), dim=-1)
        self.label_queries.data.copy_(normed.to(dtype=self.label_queries.dtype, device=self.label_queries.device))

    @property
    def num_samples(self) -> int:
        return len(self.dropouts)

    def forward(self, hidden: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h_cls = hidden[:, 0, :]
        h_mean = pool_tokens(hidden, attention_mask, "mean")
        q = self.q_proj(self.label_queries)  # [C, d_a]
        k = self.k_proj(hidden)  # [B, L, d_a]
        scores = torch.einsum("cd,bld->bcl", q, k) / math.sqrt(float(q.size(-1)))
        if attention_mask is not None:
            mask = (attention_mask.to(scores.device) == 0).unsqueeze(1)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores, dim=-1)
        h_label = torch.einsum("bcl,bld->bcd", alpha, hidden)  # [B, C, D]
        fused = self.norm(h_cls.unsqueeze(1) + self.w_mean * h_mean.unsqueeze(1) + self.w_label * h_label)

        def _score(feat: torch.Tensor) -> torch.Tensor:
            return (feat * self.class_weight.unsqueeze(0)).sum(dim=-1) + self.class_bias

        if self.training:
            branches = torch.stack([_score(drop(fused)) for drop in self.dropouts], dim=0)
            return branches if self.num_samples > 1 else branches[0]
        return _score(fused)

