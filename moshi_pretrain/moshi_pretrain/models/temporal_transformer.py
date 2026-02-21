"""
Temporal Transformer (Main Language Model Backbone)
====================================================
The Temporal Transformer is Moshi's primary autoregressive model. It processes
a joint sequence of text inner-monologue tokens and audio tokens across time.

At each timestep t the model receives:
    - One text token (inner monologue)
    - n_q audio tokens from Moshi's own voice (stream 0)
    - n_q audio tokens from the user's voice (stream 1)

However, the Temporal Transformer only predicts **one** token per modality per
timestep; the Depth Transformer handles the n_q codebook dependencies within a
single timestep.  The Temporal Transformer therefore operates at the frame-rate
of the audio codec (12.5 Hz / 80 ms frames).

Architecture details (from arXiv:2410.00037, Section 3):
- 7 B parameters, 32 layers, hidden dim 4096, 32 attention heads
- RoPE positional embeddings
- SwiGLU feed-forward networks
- Pre-norm with RMSNorm
- Separate input embeddings for text and each audio stream's first codebook
- Causal masking (autoregressive generation)

The model supports three operating modes:
    text_only        – Stage 1: standard LM on text tokens (Helium)
    single_stream    – Stage 2: text + one audio stream (Moshi's voice)
    dual_stream      – Stage 3: text + two audio streams (full Moshi)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TemporalTransformerConfig:
    # Model dimensions (7 B config)
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8           # Grouped-query attention (GQA)
    ffn_hidden_scale: float = 8 / 3

    # Vocabulary
    text_vocab_size: int = 32_000  # SentencePiece / tiktoken vocab
    audio_vocab_size: int = 2048   # Mimi codebook cardinality
    n_codebooks: int = 8           # RVQ codebooks per audio stream
    n_audio_streams: int = 2       # 0 = text-only, 1 = single, 2 = dual

    # Delays between streams (in frames).
    # Text tokens are predicted first (delay 0); the first audio codebook
    # follows with a delay of 1 frame; subsequent codebooks have delay = codebook_idx.
    text_delay: int = 0
    audio_delay: int = 1           # first codebook delay (relative to text)

    # Positional encoding
    rope_base: int = 10_000
    rope_theta: float = 500_000.0   # Moshi uses a large theta for long contexts

    # Training
    dropout: float = 0.0
    max_seq_len: int = 4096

    # Mode
    mode: Literal["text_only", "single_stream", "dual_stream"] = "dual_stream"

    # Small config for debugging / unit tests
    @classmethod
    def small(cls) -> "TemporalTransformerConfig":
        return cls(dim=256, n_layers=4, n_heads=4, n_kv_heads=4,
                   max_seq_len=512)

    # Helium-like 7B config
    @classmethod
    def helium_7b(cls) -> "TemporalTransformerConfig":
        return cls()


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 500_000.0,
                 max_seq_len: int = 4096) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Pre-compute for speed
        self._update_cache(max_seq_len, inv_freq.device)

    def _update_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin_cache", emb.sin()[None, None], persistent=False)

    def forward(self, seq_len: int, device: torch.device
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cache.shape[2]:
            self._update_cache(seq_len, device)
        return (self.cos_cache[:, :, :seq_len].to(device),
                self.sin_cache[:, :, :seq_len].to(device))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


# ---------------------------------------------------------------------------
# Attention with Grouped-Query Attention (GQA)
# ---------------------------------------------------------------------------

class GQACausalAttention(nn.Module):
    """
    Multi-head causal attention with Grouped-Query Attention (GQA).
    n_kv_heads < n_heads saves KV-cache memory at no quality cost.
    """

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int,
                 rope: RotaryEmbedding, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.rope = rope
        self.n_rep = n_heads // n_kv_heads  # repetitions for GQA

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE
        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        cos, sin = self.rope(offset + T, x.device)
        cos = cos[:, :, offset:offset + T]
        sin = sin[:, :, offset:offset + T]
        q, k = apply_rope(q, k, cos, sin)

        # Append KV cache for incremental decoding
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv_cache = (k, v)

        # GQA: repeat K/V to match Q heads
        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep,
                                       k.shape[-2], self.head_dim)
            k = k.reshape(B, self.n_heads, k.shape[-2], self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep,
                                       v.shape[-2], self.head_dim)
            v = v.reshape(B, self.n_heads, v.shape[-2], self.head_dim)

        # Scaled dot-product attention with causal mask
        S = k.shape[-2]
        causal = torch.ones(T, S, device=x.device, dtype=torch.bool).tril(
            diagonal=S - T
        )
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(~causal, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out), new_kv_cache


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TemporalBlock(nn.Module):
    def __init__(self, cfg: TemporalTransformerConfig,
                 rope: RotaryEmbedding) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = GQACausalAttention(
            cfg.dim, cfg.n_heads, cfg.n_kv_heads, rope, cfg.dropout
        )
        self.norm2 = RMSNorm(cfg.dim)
        hidden = int(cfg.dim * cfg.ffn_hidden_scale)
        hidden = (hidden + 63) // 64 * 64
        self.gate_proj = nn.Linear(cfg.dim, hidden, bias=False)
        self.up_proj   = nn.Linear(cfg.dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, cfg.dim, bias=False)
        self.ff_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        residual = x
        x = self.norm1(x)
        x, new_cache = self.attn(x, kv_cache)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.ff_drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
        x = residual + x
        return x, new_cache


# ---------------------------------------------------------------------------
# Temporal Transformer
# ---------------------------------------------------------------------------

class TemporalTransformer(nn.Module):
    """
    Moshi's main autoregressive language model backbone.

    Input embeddings
    ----------------
    At each frame the model receives:
        - text token index  (B, T) → embed → (B, T, dim)
        - audio token index (B, T) → embed → (B, T, dim)  [for each stream]
    These are **summed** after embedding, so the model sees a single vector
    per frame (the Depth Transformer handles within-frame codebook ordering).

    Output heads
    ------------
    - text_head:  logits over text_vocab_size
    - audio_head: logits over audio_vocab_size  (per stream, first codebook only)
    """

    def __init__(self, cfg: Optional[TemporalTransformerConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = TemporalTransformerConfig()
        self.cfg = cfg

        # Shared RoPE module
        rope = RotaryEmbedding(cfg.dim // cfg.n_heads,
                               theta=cfg.rope_theta,
                               max_seq_len=cfg.max_seq_len)
        self.rope = rope

        # Input embeddings
        self.text_embed = nn.Embedding(cfg.text_vocab_size, cfg.dim)
        if cfg.mode in ("single_stream", "dual_stream"):
            # Each audio stream gets its own embedding for the first codebook.
            n_streams = 2 if cfg.mode == "dual_stream" else 1
            self.audio_embeds = nn.ModuleList(
                [nn.Embedding(cfg.audio_vocab_size, cfg.dim)
                 for _ in range(n_streams)]
            )
        else:
            self.audio_embeds = nn.ModuleList()

        # Transformer layers
        self.layers = nn.ModuleList(
            [TemporalBlock(cfg, rope) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.dim)

        # Output heads
        self.text_head = nn.Linear(cfg.dim, cfg.text_vocab_size, bias=False)
        if cfg.mode in ("single_stream", "dual_stream"):
            n_streams = 2 if cfg.mode == "dual_stream" else 1
            self.audio_heads = nn.ModuleList(
                [nn.Linear(cfg.dim, cfg.audio_vocab_size, bias=False)
                 for _ in range(n_streams)]
            )
        else:
            self.audio_heads = nn.ModuleList()

        # Tie text input embedding to output head (weight tying)
        self.text_head.weight = self.text_embed.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        text_tokens: torch.Tensor,
        audio_tokens: Optional[Tuple[torch.Tensor, ...]] = None,
        kv_caches: Optional[list] = None,
    ) -> dict:
        """
        Args:
            text_tokens:  (B, T) text token indices
            audio_tokens: tuple of (B, T) token indices, one per audio stream
                          (first codebook tokens only; depth transformer handles the rest)
            kv_caches:    list of (k, v) caches per layer for incremental decoding
        Returns:
            dict with:
                text_logits:       (B, T, text_vocab_size)
                audio_logits:      list of (B, T, audio_vocab_size), one per stream
                hidden:            (B, T, dim) final hidden states
                new_kv_caches:     updated kv caches
        """
        x = self.text_embed(text_tokens)

        if audio_tokens is not None:
            for i, (tok, emb) in enumerate(zip(audio_tokens, self.audio_embeds)):
                x = x + emb(tok)

        if kv_caches is None:
            kv_caches = [None] * self.cfg.n_layers

        new_caches = []
        for layer, cache in zip(self.layers, kv_caches):
            x, new_c = layer(x, cache)
            new_caches.append(new_c)

        hidden = self.norm(x)

        text_logits = self.text_head(hidden)
        audio_logits = [head(hidden) for head in self.audio_heads]

        return {
            "text_logits": text_logits,
            "audio_logits": audio_logits,
            "hidden": hidden,
            "new_kv_caches": new_caches,
        }

    def num_parameters(self, only_trainable: bool = False) -> int:
        params = (p for p in self.parameters()
                  if not only_trainable or p.requires_grad)
        return sum(p.numel() for p in params)
