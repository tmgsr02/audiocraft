"""
Language Model Loss for Moshi Pre-training
==========================================
Implements the joint cross-entropy loss described in arXiv:2410.00037 §3.2.

Loss formulation (from the paper)
----------------------------------
At each frame s the total loss is:

    L_s = CE(text_s)
          + [1 / Σ α_k] × Σ_{k=1}^{K} α_k × CE(audio_{s,k})

where:
    k=1 → semantic VQ token (first codebook):  α_1 = 100
    k=2…K → acoustic RVQ tokens:               α_k = 1

This upweighting of the semantic codebook by 100× ensures it receives
comparable gradient signal to the entire acoustic stream combined, which is
critical for preserving speech intelligibility.

The normalization by Σ α_k = 100 + (K-1) ensures the combined audio loss
is on the same scale as the text loss.

Additionally, **padding tokens** in audio batches have their cross-entropy
weight reduced by 50% to prevent gradient domination by silent frames.

Stage mapping
-------------
Stage 1 (text only):   audio_loss_weight = 0.0
Stage 2 (single):      n_audio_streams = 1
Stage 3 (dual):        n_audio_streams = 2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LMLossConfig:
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0

    n_codebooks: int = 8
    n_audio_streams: int = 2

    # Per-codebook alpha weights (paper: α_1=100 for semantic, α_k=1 for acoustic)
    # Leave as None to use paper defaults.
    codebook_alphas: Optional[List[float]] = None

    pad_id: int = 0   # token id to ignore

    # Padding token weight reduction (paper: 50% for silent audio frames)
    padding_weight: float = 0.5


# ---------------------------------------------------------------------------
# Loss module
# ---------------------------------------------------------------------------

class MoshiLMLoss(nn.Module):
    """
    Joint cross-entropy loss for Moshi LM training.

    Implements the exact formulation from arXiv:2410.00037 §3.2 with:
    - Semantic codebook upweighted by alpha=100
    - Normalised so total audio loss ≈ text loss in magnitude
    - Optional padding token down-weighting (50%)
    """

    def __init__(self, cfg: Optional[LMLossConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = LMLossConfig()
        self.cfg = cfg

        # Build alpha weights per codebook
        if cfg.codebook_alphas is not None:
            assert len(cfg.codebook_alphas) == cfg.n_codebooks
            self.alphas = cfg.codebook_alphas
        else:
            # Paper default: first codebook (semantic VQ) gets α=100, rest α=1
            self.alphas = [100.0] + [1.0] * (cfg.n_codebooks - 1)

        self.alpha_sum = sum(self.alphas)

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def forward(
        self,
        text_logits: torch.Tensor,
        text_targets: torch.Tensor,
        audio_logits: List[torch.Tensor],
        audio_targets: List[torch.Tensor],
        text_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            text_logits:       (B, T, text_vocab)
            text_targets:      (B, T)  next-token targets
            audio_logits:      list of (B, T, n_q, audio_vocab), one per stream
            audio_targets:     list of (B, T, n_q), one per stream
            text_padding_mask: (B, T) bool, True = padding position to ignore
        Returns:
            total_loss: scalar Tensor
            metrics:    dict of scalar floats for logging
        """
        metrics: Dict[str, float] = {}

        # ---- Text loss ----
        text_loss = self._next_token_loss(
            text_logits, text_targets, text_padding_mask,
            ignore_index=self.cfg.pad_id,
        )
        metrics["text_loss"] = text_loss.item()
        metrics["text_ppl"] = torch.exp(text_loss.detach()).item()

        # ---- Audio loss (alpha-weighted per codebook) ----
        total_audio_loss = torch.tensor(0.0, device=text_loss.device)
        for stream_idx, (logits, targets) in enumerate(
            zip(audio_logits, audio_targets)
        ):
            stream_loss = self._audio_stream_loss(logits, targets, stream_idx, metrics)
            total_audio_loss = total_audio_loss + stream_loss
            metrics[f"stream_{stream_idx}_loss"] = stream_loss.item()

        # ---- Total ----
        total_loss = (self.cfg.text_loss_weight * text_loss
                      + self.cfg.audio_loss_weight * total_audio_loss)
        metrics["total_loss"] = total_loss.item()
        return total_loss, metrics

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _next_token_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor],
        ignore_index: int = 0,
    ) -> torch.Tensor:
        """Standard next-token cross-entropy with optional padding mask."""
        B, T, V = logits.shape
        logits_s  = logits[:, :-1].reshape(-1, V)
        targets_s = targets[:, 1:].reshape(-1)

        if mask is not None:
            valid_mask = ~mask[:, 1:].reshape(-1)
            targets_s = targets_s.masked_fill(~valid_mask, ignore_index)

        return F.cross_entropy(logits_s, targets_s, ignore_index=ignore_index)

    def _audio_stream_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        stream_idx: int,
        metrics: Dict[str, float],
    ) -> torch.Tensor:
        """
        Alpha-weighted cross-entropy over all n_q codebooks for one stream.

        Paper formula (normalised):
            audio_loss = [1 / Σ α_k] × Σ_k α_k × CE(logits_k, targets_k)

        Args:
            logits:  (B, T, n_q, vocab)
            targets: (B, T, n_q)
        """
        n_q = logits.shape[2]
        weighted_sum = torch.tensor(0.0, device=logits.device)

        for q in range(n_q):
            alpha = self.alphas[q] if q < len(self.alphas) else 1.0
            q_logits  = logits[:, :-1, q]    # (B, T-1, vocab)
            q_targets = targets[:, 1:, q]    # (B, T-1)

            # Identify padding frames and apply 50% weight reduction
            is_pad = (q_targets == self.cfg.pad_id)
            reduction_weights = torch.ones_like(q_targets, dtype=torch.float)
            reduction_weights[is_pad] = self.cfg.padding_weight

            # Per-token CE then manually apply sample weights
            per_token_loss = F.cross_entropy(
                q_logits.reshape(-1, q_logits.shape[-1]),
                q_targets.reshape(-1),
                ignore_index=-1,   # don't hard-ignore; we weight instead
                reduction="none",
            )
            weighted_loss = (per_token_loss * reduction_weights.reshape(-1)).mean()

            weighted_sum = weighted_sum + alpha * weighted_loss
            metrics[f"stream_{stream_idx}_cb{q}_loss"] = weighted_loss.item()

            # Per-codebook top-1 accuracy (non-padding tokens only)
            with torch.no_grad():
                pred = q_logits.argmax(-1)
                valid = ~is_pad
                if valid.any():
                    acc = (pred[valid] == q_targets[valid]).float().mean().item()
                else:
                    acc = 0.0
                metrics[f"stream_{stream_idx}_cb{q}_acc"] = acc

        # Normalise by Σ α_k so total audio loss ≈ CE scale
        return weighted_sum / self.alpha_sum
