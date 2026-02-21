"""
Moshi Language Model (Full Combined Model)
==========================================
Combines the Temporal Transformer and Depth Transformer into the full Moshi
system described in arXiv:2410.00037.

Joint Token Stream
------------------
At each frame t Moshi maintains the following token streams:

    ┌────────────────────────────────────────────────────────────┐
    │  text       : w_t          (inner monologue, delay 0)      │
    │  stream_0   : c0_t … c7_t (Moshi's voice, delay 1+i)      │
    │  stream_1   : d0_t … d7_t (user's voice,  delay 1+i)      │
    └────────────────────────────────────────────────────────────┘

The Temporal Transformer sees one aggregated embedding per frame (sum of text
and first-codebook embeddings).  The Depth Transformer then predicts all 8
codebooks for a given frame autoregressively.

Delay Mechanism
---------------
Each codebook stream is shifted by a fixed number of frames so that the model
is never exposed to future information:
    - text:             delay 0
    - audio codebook i: delay = audio_delay + i   (default: 1 + i)

Training Loss
-------------
The total cross-entropy loss is summed over:
    1. Text tokens
    2. All n_q codebooks × n_audio_streams audio tokens

Each term has equal weight by default; optionally the text loss can be
down-weighted (text_loss_weight < 1) during audio-heavy pre-training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal_transformer import TemporalTransformer, TemporalTransformerConfig
from .depth_transformer import DepthTransformer, DepthTransformerConfig


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MoshiLMConfig:
    temporal: TemporalTransformerConfig = field(
        default_factory=TemporalTransformerConfig
    )
    depth: DepthTransformerConfig = field(
        default_factory=DepthTransformerConfig
    )

    # Frame delays (frames relative to text tokens)
    audio_delay: int = 1    # first audio codebook arrives 1 frame after text

    # Loss weights
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0

    @classmethod
    def small(cls) -> "MoshiLMConfig":
        t_cfg = TemporalTransformerConfig.small()
        d_cfg = DepthTransformerConfig.small()
        d_cfg.temporal_dim = t_cfg.dim
        return cls(temporal=t_cfg, depth=d_cfg)

    @classmethod
    def full_7b(cls) -> "MoshiLMConfig":
        t_cfg = TemporalTransformerConfig.helium_7b()
        d_cfg = DepthTransformerConfig()
        d_cfg.temporal_dim = t_cfg.dim
        return cls(temporal=t_cfg, depth=d_cfg)


# ---------------------------------------------------------------------------
# Helper: apply delay to token sequence
# ---------------------------------------------------------------------------

def apply_delay(
    tokens: torch.Tensor,
    delay: int,
    pad_id: int = 0,
) -> torch.Tensor:
    """
    Shift token sequence right by `delay` frames, padding with pad_id on the left.
    This ensures the model never sees future tokens during training.

    Args:
        tokens: (B, T) or (B, T, n_q)
        delay:  number of frames to shift
    """
    if delay == 0:
        return tokens
    if tokens.dim() == 2:
        pad = tokens.new_full((tokens.shape[0], delay), pad_id)
        return torch.cat([pad, tokens[:, :-delay]], dim=1)
    # 3-D case: (B, T, n_q)
    pad = tokens.new_full((tokens.shape[0], delay, tokens.shape[2]), pad_id)
    return torch.cat([pad, tokens[:, :-delay]], dim=1)


# ---------------------------------------------------------------------------
# Moshi LM
# ---------------------------------------------------------------------------

class MoshiLM(nn.Module):
    """
    Full Moshi language model comprising:
        - One TemporalTransformer (7 B) for frame-level joint prediction
        - One DepthTransformer (~87 M) per audio stream for codebook ordering
    """

    def __init__(self, cfg: Optional[MoshiLMConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = MoshiLMConfig()
        self.cfg = cfg

        self.temporal = TemporalTransformer(cfg.temporal)

        # One Depth Transformer per audio stream
        n_streams = 2 if cfg.temporal.mode == "dual_stream" else (
            1 if cfg.temporal.mode == "single_stream" else 0
        )
        self.n_streams = n_streams
        self.depth_transformers = nn.ModuleList(
            [DepthTransformer(cfg.depth) for _ in range(n_streams)]
        )

    # ------------------------------------------------------------------
    # Forward pass (training)
    # ------------------------------------------------------------------

    def forward(
        self,
        text_tokens: torch.Tensor,
        audio_tokens: Optional[List[torch.Tensor]] = None,
        text_padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            text_tokens:  (B, T) – text inner-monologue token ids
            audio_tokens: list of (B, T, n_q) – one tensor per audio stream.
                          Each contains all n_q RVQ codebook tokens per frame.
            text_padding_mask: (B, T) bool mask, True where token is padding
        Returns:
            dict with:
                text_logits:    (B, T, text_vocab_size)
                audio_logits:   list of (B, T, n_q, audio_vocab_size)
                total_loss:     scalar
                text_loss:      scalar
                audio_losses:   list of scalars (one per stream)
        """
        n_q = self.cfg.temporal.n_codebooks
        audio_delay = self.cfg.audio_delay

        # Apply delays: shift each stream's tokens so model sees past, not future.
        text_tokens_delayed = apply_delay(text_tokens, 0)
        audio_first_delayed = []
        if audio_tokens is not None:
            for stream_codes in audio_tokens:
                # stream_codes: (B, T, n_q)
                first_cb = apply_delay(stream_codes[:, :, 0], audio_delay)
                audio_first_delayed.append(first_cb)

        # Temporal Transformer: frame-level prediction
        temporal_out = self.temporal(
            text_tokens_delayed,
            audio_tokens=tuple(audio_first_delayed) if audio_first_delayed else None,
        )
        text_logits = temporal_out["text_logits"]  # (B, T, text_vocab)
        temporal_hidden = temporal_out["hidden"]    # (B, T, temporal_dim)

        # Depth Transformer: within-frame codebook prediction
        audio_logits_list = []
        if audio_tokens is not None:
            for stream_idx, (depth_tf, stream_codes) in enumerate(
                zip(self.depth_transformers, audio_tokens)
            ):
                # Apply per-codebook delays
                codes_delayed = torch.stack(
                    [
                        apply_delay(stream_codes[:, :, q],
                                    audio_delay + q)
                        for q in range(n_q)
                    ],
                    dim=-1,
                )  # (B, T, n_q) with increasing delays
                depth_logits = depth_tf(temporal_hidden, codes_delayed)
                audio_logits_list.append(depth_logits)  # (B, T, n_q, vocab)

        # ------------------------------------------------------------------
        # Compute losses
        # ------------------------------------------------------------------
        text_loss = self._text_loss(text_logits, text_tokens,
                                     text_padding_mask)
        audio_losses = []
        total_audio_loss = torch.tensor(0.0, device=text_loss.device)

        if audio_tokens is not None:
            for stream_idx, (depth_logits, stream_codes) in enumerate(
                zip(audio_logits_list, audio_tokens)
            ):
                # Targets: original (un-delayed) codes shifted by 1 for next-token
                al = self._audio_loss(depth_logits, stream_codes)
                audio_losses.append(al)
                total_audio_loss = total_audio_loss + al

        total_loss = (self.cfg.text_loss_weight * text_loss
                      + self.cfg.audio_loss_weight * total_audio_loss)

        return {
            "text_logits": text_logits,
            "audio_logits": audio_logits_list,
            "temporal_hidden": temporal_hidden,
            "total_loss": total_loss,
            "text_loss": text_loss,
            "audio_losses": audio_losses,
        }

    # ------------------------------------------------------------------
    # Loss helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _text_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-entropy loss on text tokens (next-token prediction)."""
        B, T, V = logits.shape
        # Predict t+1 given t
        logits = logits[:, :-1].reshape(-1, V)
        targets = targets[:, 1:].reshape(-1)
        loss = F.cross_entropy(logits, targets, ignore_index=0, reduction="none")
        if mask is not None:
            valid = ~mask[:, 1:].reshape(-1)
            loss = loss * valid.float()
            return loss.sum() / (valid.float().sum() + 1e-8)
        return loss.mean()

    @staticmethod
    def _audio_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-entropy loss over all codebook levels for one audio stream.

        Args:
            logits:  (B, T, n_q, vocab_size)  – Depth Transformer output
            targets: (B, T, n_q)              – ground-truth codes
        """
        B, T, n_q, V = logits.shape
        # Next-token in temporal direction; flatten codebook and batch dims
        logits_shifted  = logits[:, :-1].reshape(-1, V)          # (B*(T-1)*n_q, V)
        targets_shifted = targets[:, 1:].reshape(-1)              # (B*(T-1)*n_q,)
        return F.cross_entropy(logits_shifted, targets_shifted, ignore_index=0)

    # ------------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------------

    def num_parameters(self, only_trainable: bool = False) -> int:
        params = (p for p in self.parameters()
                  if not only_trainable or p.requires_grad)
        return sum(p.numel() for p in params)

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers for staged training
    # ------------------------------------------------------------------

    def freeze_temporal(self) -> None:
        for p in self.temporal.parameters():
            p.requires_grad_(False)

    def unfreeze_temporal(self) -> None:
        for p in self.temporal.parameters():
            p.requires_grad_(True)

    def freeze_depth(self) -> None:
        for dt in self.depth_transformers:
            for p in dt.parameters():
                p.requires_grad_(False)

    def unfreeze_depth(self) -> None:
        for dt in self.depth_transformers:
            for p in dt.parameters():
                p.requires_grad_(True)
