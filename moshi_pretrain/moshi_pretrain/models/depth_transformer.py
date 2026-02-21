"""
Depth Transformer (Per-Frame Codebook Dependency Model)
========================================================
Within each 80 ms audio frame, the Moshi LM must predict all n_q RVQ codebook
tokens for each audio stream.  The Depth Transformer is a small (~87 M param)
autoregressive transformer that, *given* the Temporal Transformer's hidden
state for frame t, predicts codebook tokens c_1 → c_2 → … → c_n_q in order.

This factorisation is key: it lets the heavy Temporal Transformer operate at
12.5 Hz (frame-level) while delegating the 8× finer-grained codebook ordering
to a lightweight model.

Architecture details (from arXiv:2410.00037, Section 3.2 & Appendix):
- ~87 M parameters
- Shallow transformer (6 layers, dim 1024, 16 heads)
- Conditioned on the Temporal Transformer's hidden state via cross-attention
- Causal within a frame (codebook i can attend to codebook i' < i)
- The hidden state of the Temporal Transformer also serves as codebook-0's
  "token" so the Depth Transformer autoregressively predicts codebooks 1…n_q.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DepthTransformerConfig:
    # Small but effective configuration (≈87 M params)
    dim: int = 1024
    n_layers: int = 6
    n_heads: int = 16
    # Temporal Transformer's hidden dim (for conditioning projection)
    temporal_dim: int = 4096

    # Audio codebooks
    n_codebooks: int = 8
    audio_vocab_size: int = 2048
    n_audio_streams: int = 2

    dropout: float = 0.0

    @classmethod
    def small(cls) -> "DepthTransformerConfig":
        return cls(dim=128, n_layers=2, n_heads=4, temporal_dim=256,
                   n_codebooks=8)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class CrossAttention(nn.Module):
    """Cross-attention: Q from depth stream, K/V from temporal hidden state."""

    def __init__(self, dim: int, temporal_dim: int, n_heads: int) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(temporal_dim, dim, bias=False)
        self.v_proj = nn.Linear(temporal_dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       (B, S, dim)       S = n_codebooks (depth sequence)
            context: (B, T, temporal_dim)  T = temporal frames
        """
        B, S, _ = x.shape
        q = self.q_proj(x).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(context).reshape(B, -1, self.n_heads,
                                          self.head_dim).transpose(1, 2)
        v = self.v_proj(context).reshape(B, -1, self.n_heads,
                                          self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, S, -1)
        return self.out_proj(out)


class DepthBlock(nn.Module):
    def __init__(self, cfg: DepthTransformerConfig) -> None:
        super().__init__()
        dim = cfg.dim
        n_heads = cfg.n_heads

        self.self_norm = RMSNorm(dim)
        # Causal self-attention within the depth (codebook) sequence
        self.self_attn = nn.MultiheadAttention(dim, n_heads, dropout=cfg.dropout,
                                                batch_first=True)

        # Cross-attention conditioning on the temporal hidden state
        self.cross_norm = RMSNorm(dim)
        self.cross_attn = CrossAttention(dim, cfg.temporal_dim, n_heads)

        self.ff_norm = RMSNorm(dim)
        hidden = int(dim * 8 / 3)
        hidden = (hidden + 63) // 64 * 64
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up   = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        self.ff_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        temporal_hidden: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Causal self-attention over codebook positions
        norm_x = self.self_norm(x)
        S = x.shape[1]
        if causal_mask is None:
            causal_mask = torch.ones(S, S, device=x.device, dtype=torch.bool).tril()
            causal_mask = causal_mask.logical_not().float() * float("-inf")
            causal_mask = causal_mask.masked_fill(causal_mask == 0, 0.0)
        sa_out, _ = self.self_attn(norm_x, norm_x, norm_x, attn_mask=causal_mask)
        x = x + sa_out

        # Cross-attention to temporal context
        x = x + self.cross_attn(self.cross_norm(x), temporal_hidden)

        # SwiGLU FFN
        norm_x = self.ff_norm(x)
        x = x + self.ff_drop(self.down(F.silu(self.gate(norm_x)) * self.up(norm_x)))
        return x


# ---------------------------------------------------------------------------
# Depth Transformer
# ---------------------------------------------------------------------------

class DepthTransformer(nn.Module):
    """
    Predicts RVQ codebook tokens c_1 … c_{n_q} for one audio stream at time t,
    conditioned on the Temporal Transformer's hidden state h_t.

    The "0-th step" of the depth sequence is the Temporal Transformer hidden
    vector itself (projected to `dim`), acting as the context token.  The model
    then autoregressively predicts codebooks 1 … n_q.

    At training time we provide all ground-truth codebook tokens as inputs
    (teacher forcing), shifted by one position.
    """

    def __init__(self, cfg: Optional[DepthTransformerConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = DepthTransformerConfig()
        self.cfg = cfg

        # Project temporal hidden state to depth dim (used as initial "token")
        self.temporal_proj = nn.Linear(cfg.temporal_dim, cfg.dim, bias=False)

        # Codebook embeddings (one per codebook level, shared across streams)
        self.codebook_embeds = nn.ModuleList(
            [nn.Embedding(cfg.audio_vocab_size, cfg.dim)
             for _ in range(cfg.n_codebooks)]
        )

        self.layers = nn.ModuleList([DepthBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim)

        # Output heads: one per codebook (predicts codebook i's token)
        self.output_heads = nn.ModuleList(
            [nn.Linear(cfg.dim, cfg.audio_vocab_size, bias=False)
             for _ in range(cfg.n_codebooks)]
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        temporal_hidden: torch.Tensor,
        codebook_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            temporal_hidden: (B, T, temporal_dim)  – Temporal Transformer output
            codebook_tokens: (B, T, n_q)            – ground-truth RVQ codes
                             (teacher-forced; the depth model predicts these)
        Returns:
            logits: (B, T, n_q, audio_vocab_size)
        """
        B, T, _ = temporal_hidden.shape
        n_q = self.cfg.n_codebooks

        # Build the depth input sequence for each frame:
        # [h_t_proj, embed(c_0), embed(c_1), …, embed(c_{n_q-2})]
        # so that position i in depth sequence predicts codebook i.
        h_proj = self.temporal_proj(temporal_hidden)  # (B, T, dim)

        # Gather codebook embeddings
        # codebook_tokens: (B, T, n_q)
        depth_embeds = []
        depth_embeds.append(h_proj.unsqueeze(2))          # (B, T, 1, dim)
        for i in range(n_q - 1):
            tok_i = codebook_tokens[:, :, i]              # (B, T)
            emb_i = self.codebook_embeds[i](tok_i)       # (B, T, dim)
            depth_embeds.append(emb_i.unsqueeze(2))

        # depth_seq: (B, T, n_q, dim)
        depth_seq = torch.cat(depth_embeds, dim=2)

        # Reshape for per-frame processing: (B*T, n_q, dim)
        BT = B * T
        depth_seq = depth_seq.reshape(BT, n_q, self.cfg.dim)
        ctx = temporal_hidden.reshape(BT, 1, -1)          # (B*T, 1, temporal_dim)

        # Build causal mask for the depth sequence
        causal_mask = torch.ones(n_q, n_q, device=depth_seq.device,
                                  dtype=torch.bool).tril()
        causal_mask = causal_mask.logical_not().float() * float("-inf")
        causal_mask = causal_mask.masked_fill(causal_mask == 0, 0.0)

        for layer in self.layers:
            depth_seq = layer(depth_seq, ctx, causal_mask)
        depth_seq = self.norm(depth_seq)                  # (B*T, n_q, dim)

        # Per-codebook output heads
        all_logits = []
        for i, head in enumerate(self.output_heads):
            logits_i = head(depth_seq[:, i])              # (B*T, vocab)
            all_logits.append(logits_i)

        # Stack and reshape: (B, T, n_q, vocab)
        logits = torch.stack(all_logits, dim=1)           # (B*T, n_q, vocab)
        logits = logits.reshape(B, T, n_q, -1)
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
