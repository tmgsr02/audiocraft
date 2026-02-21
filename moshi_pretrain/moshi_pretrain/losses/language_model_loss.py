"""
Language Model Loss for Moshi Pre-training
==========================================
Wraps the per-token cross-entropy losses for:
    - Text inner-monologue tokens
    - Audio codebook tokens (all n_q codebooks, both streams)

Also computes per-token perplexity and per-codebook audio accuracy for
monitoring training progress.

Loss weighting
--------------
During Stage 1 (text-only), only the text loss is active.
During Stage 2 (single stream), text + single-stream audio losses are active.
During Stage 3 (dual stream), all losses are active.

The paper uses equal weighting across all token types, but optionally
text tokens can be down-weighted during audio-heavy training phases.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    # Per-codebook weights (length = n_codebooks, or empty = uniform)
    codebook_weights: List[float] = None

    n_codebooks: int = 8
    n_audio_streams: int = 2

    pad_id: int = 0   # token id to ignore in loss computation


# ---------------------------------------------------------------------------
# Loss module
# ---------------------------------------------------------------------------

class MoshiLMLoss(nn.Module):
    """
    Computes the joint cross-entropy loss for the Moshi LM.

    Inputs are *logits* from the Temporal and Depth Transformers; targets are
    the ground-truth next-token indices.
    """

    def __init__(self, cfg: Optional[LMLossConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = LMLossConfig()
        self.cfg = cfg

        if cfg.codebook_weights is None:
            self.cb_weights = [1.0] * cfg.n_codebooks
        else:
            assert len(cfg.codebook_weights) == cfg.n_codebooks
            self.cb_weights = cfg.codebook_weights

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
            text_logits:      (B, T, text_vocab)
            text_targets:     (B, T)  next-token targets
            audio_logits:     list of (B, T, n_q, audio_vocab), one per stream
            audio_targets:    list of (B, T, n_q), one per stream
            text_padding_mask:(B, T) bool, True = padding position to ignore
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
        metrics["text_ppl"] = torch.exp(text_loss).item()

        # ---- Audio loss ----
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
        """Standard next-token cross-entropy with optional mask."""
        B, T, V = logits.shape
        # Shift: predict token t+1 from hidden state at t
        logits_s  = logits[:, :-1].reshape(-1, V)
        targets_s = targets[:, 1:].reshape(-1)

        if mask is not None:
            # Replace masked (padding) targets with ignore_index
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
        Cross-entropy over all n_q codebooks for a single audio stream.

        Args:
            logits:  (B, T, n_q, vocab)
            targets: (B, T, n_q)
        """
        n_q = logits.shape[2]
        total = torch.tensor(0.0, device=logits.device)
        for q in range(n_q):
            q_logits  = logits[:, :-1, q]   # (B, T-1, vocab)
            q_targets = targets[:, 1:, q]   # (B, T-1)
            loss_q = F.cross_entropy(
                q_logits.reshape(-1, q_logits.shape[-1]),
                q_targets.reshape(-1),
                ignore_index=self.cfg.pad_id,
            )
            weight = self.cb_weights[q]
            total = total + loss_q * weight
            metrics[f"stream_{stream_idx}_cb{q}_loss"] = loss_q.item()
            # Per-codebook accuracy (argmax)
            with torch.no_grad():
                pred = q_logits.argmax(-1)
                valid = q_targets.reshape(-1) != self.cfg.pad_id
                acc = (pred.reshape(-1)[valid] == q_targets.reshape(-1)[valid]).float()
                metrics[f"stream_{stream_idx}_cb{q}_acc"] = acc.mean().item() if valid.any() else 0.0
        return total / n_q
