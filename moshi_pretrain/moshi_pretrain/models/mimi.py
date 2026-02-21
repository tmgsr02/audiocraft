"""
Mimi Neural Audio Codec
=======================
A streaming neural audio codec that compresses 24 kHz audio to a 12.5 Hz
discrete token sequence using Residual Vector Quantization (RVQ).

Key design choices from the Moshi paper:
- SEANet-style convolutional encoder/decoder backbone
- Transformer layers inside both encoder and decoder for long-range coherence
- 8 RVQ codebooks, each with cardinality 2048
- First codebook trained with WavLM distillation (semantic tokens)
- Adversarial + feature-matching loss for perceptual audio quality
- Fully causal (streaming-compatible), 80 ms latency at 12.5 Hz

Reference: Section 3.1 and Appendix A of arXiv:2410.00037
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MimiConfig:
    # Audio
    sample_rate: int = 24_000
    channels: int = 1

    # Encoder / Decoder
    # Paper §3.1: striding factors (4, 5, 6, 8) then a final stride-2 conv.
    # Total stride = 4×5×6×8×2 = 1920 samples @ 24 kHz = 80 ms → 12.5 Hz.
    encoder_dim: int = 512
    encoder_ratios: Tuple[int, ...] = (4, 5, 6, 8)
    decoder_ratios: Tuple[int, ...] = (8, 6, 5, 4)
    residual_kernel_size: int = 3
    last_kernel_size: int = 7
    n_residual_layers: int = 1

    # Transformer inside encoder / decoder
    # Paper: 8 Transformer layers, 8 heads, finite context window of 250 tokens
    encoder_transformer_dim: int = 512
    encoder_transformer_layers: int = 8
    encoder_transformer_heads: int = 8
    encoder_transformer_context: int = 250   # tokens (~20 s at 12.5 Hz)
    decoder_transformer_dim: int = 512
    decoder_transformer_layers: int = 8
    decoder_transformer_heads: int = 8

    # Final stride-2 conv after encoder transformer: 25 Hz → 12.5 Hz
    temporal_stride: int = 2

    # Quantizer
    # Paper: "split RVQ" – codebook 0 is a single semantic VQ (WavLM-distilled),
    # codebooks 1-7 are standard acoustic RVQ levels.
    # Up to 32 levels trained with RVQ dropout; Moshi uses 8.
    n_codebooks: int = 8
    n_codebooks_total: int = 32   # max trained with RVQ dropout
    codebook_size: int = 2048
    codebook_dim: int = 256

    # WavLM distillation (paper §3.1):
    # Loss = cosine similarity between first VQ output and WavLM-Large layer-6 features.
    # WavLM runs at 16 kHz, 50 Hz; average-pooled (stride 4, kernel 8) to 12.5 Hz.
    wavlm_dim: int = 1024        # WavLM-Large hidden dim
    wavlm_layer: int = 6

    # Training
    dropout: float = 0.0


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Causal 1-D convolution (no future context)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.padding = (kernel_size - 1)
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    """Causal transposed 1-D convolution (decoder upsampling)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size,
                                        stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Remove the acausal part introduced by the transposed convolution.
        trim = self.conv.kernel_size[0] - self.stride
        if trim > 0:
            out = out[:, :, :-trim]
        return out


class SEANetResBlock(nn.Module):
    """Residual block used in SEANet encoder/decoder."""

    def __init__(self, channels: int, kernel_size: int = 3,
                 dilations: Tuple[int, ...] = (1, 3, 9)) -> None:
        super().__init__()
        layers = []
        for d in dilations:
            pad = (kernel_size - 1) * d
            layers += [
                nn.ELU(),
                nn.Conv1d(channels, channels, kernel_size, dilation=d,
                          padding=pad),
                nn.ELU(),
                nn.Conv1d(channels, channels, 1),
            ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding (RoPE)."""

    def __init__(self, dim: int, base: int = 10_000) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)          # each (B, T, H, D)
        q = q.transpose(1, 2)            # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope(T, x.device)
        q, k = apply_rope(q, k, cos, sin)

        # Causal mask
        causal_mask = torch.ones(T, T, device=x.device, dtype=torch.bool).tril()
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(~causal_mask, float("-inf"))
        if mask is not None:
            attn = attn + mask
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network used in Moshi's transformers."""

    def __init__(self, dim: int, hidden_scale: float = 8 / 3,
                 dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * hidden_scale)
        # Round to nearest multiple of 64 for efficiency.
        hidden = (hidden + 63) // 64 * 64
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = SwiGLUFeedForward(dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TransformerStack(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_heads: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(dim, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Residual Vector Quantizer
# ---------------------------------------------------------------------------

class VectorQuantizer(nn.Module):
    """Single codebook vector quantizer (straight-through estimator)."""

    def __init__(self, codebook_size: int, codebook_dim: int) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.embedding = nn.Embedding(codebook_size, codebook_dim)
        nn.init.uniform_(self.embedding.weight, -1 / codebook_size,
                         1 / codebook_size)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, T, D) continuous latent.
        Returns:
            z_q: quantized latent (B, T, D)
            indices: token indices (B, T)
            commit_loss: scalar commitment loss
        """
        # Flatten to (B*T, D)
        flat = z.reshape(-1, self.codebook_dim)
        # Squared distances to all codebook entries.
        dist = (flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ self.embedding.weight.t()
                + self.embedding.weight.pow(2).sum(1))
        indices = dist.argmin(1)                              # (B*T,)
        z_q = self.embedding(indices)                         # (B*T, D)
        z_q = z_q.reshape(z.shape)
        indices = indices.reshape(z.shape[:2])                # (B, T)

        # Straight-through gradient with commitment loss.
        commit_loss = F.mse_loss(z_q.detach(), z)
        z_q = z + (z_q - z).detach()
        return z_q, indices, commit_loss

    @torch.no_grad()
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices)


class ResidualVectorQuantizer(nn.Module):
    """
    Residual Vector Quantizer (RVQ) with n_codebooks levels.

    The first codebook is optionally projected to/from a WavLM-aligned space
    to facilitate semantic distillation (see MimiConfig.wavlm_dim).
    """

    def __init__(self, cfg: MimiConfig) -> None:
        super().__init__()
        self.n_codebooks = cfg.n_codebooks
        self.codebook_size = cfg.codebook_size
        self.codebook_dim = cfg.codebook_dim

        # Input projection: encoder_dim → codebook_dim
        self.in_proj = nn.Linear(cfg.encoder_transformer_dim, cfg.codebook_dim,
                                  bias=False)
        # Output projection: codebook_dim → decoder_dim
        self.out_proj = nn.Linear(cfg.codebook_dim, cfg.decoder_transformer_dim,
                                   bias=False)

        self.codebooks = nn.ModuleList(
            [VectorQuantizer(cfg.codebook_size, cfg.codebook_dim)
             for _ in range(cfg.n_codebooks)]
        )

        # Semantic projection head for WavLM distillation (first codebook only)
        self.semantic_proj = nn.Linear(cfg.codebook_dim, cfg.wavlm_dim, bias=False)

    def forward(
        self,
        z: torch.Tensor,
        n_quantizers: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: encoder output (B, T, encoder_dim)
            n_quantizers: use only first n_quantizers codebooks (default: all)
        Returns:
            z_q: quantized output projected to decoder_dim (B, T, decoder_dim)
            codes: token indices (B, n_q, T)
            commit_loss: total commitment loss scalar
            semantic_z: first-codebook vector in wavlm_dim space (B, T, wavlm_dim)
        """
        z = self.in_proj(z)                        # (B, T, codebook_dim)
        residual = z
        all_codes = []
        commit_losses = []
        z_q_total = torch.zeros_like(z)
        semantic_z = None

        n_q = n_quantizers or self.n_codebooks
        for i, codebook in enumerate(self.codebooks[:n_q]):
            z_q_i, idx_i, cl_i = codebook(residual)
            residual = residual - z_q_i.detach()
            z_q_total = z_q_total + z_q_i
            all_codes.append(idx_i)
            commit_losses.append(cl_i)
            if i == 0:
                semantic_z = self.semantic_proj(z_q_i)

        codes = torch.stack(all_codes, dim=1)      # (B, n_q, T)
        commit_loss = torch.stack(commit_losses).mean()
        z_q_out = self.out_proj(z_q_total)         # (B, T, decoder_dim)
        return z_q_out, codes, commit_loss, semantic_z

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            codes: (B, n_q, T)
        Returns:
            z_q: (B, T, decoder_dim)
        """
        z_q = torch.zeros(codes.shape[0], codes.shape[2], self.codebook_dim,
                          device=codes.device)
        for i, codebook in enumerate(self.codebooks[:codes.shape[1]]):
            z_q = z_q + codebook.decode(codes[:, i])
        return self.out_proj(z_q)


# ---------------------------------------------------------------------------
# Mimi Encoder
# ---------------------------------------------------------------------------

class MimiEncoder(nn.Module):
    """
    SEANet-style encoder with an integrated Transformer for long-range context,
    followed by a stride-6 temporal downsampling to reach 12.5 Hz.
    """

    def __init__(self, cfg: MimiConfig) -> None:
        super().__init__()
        channels = cfg.encoder_dim
        # Initial convolution
        self.init_conv = CausalConv1d(cfg.channels, channels, 7)

        # Downsampling blocks
        self.down_blocks = nn.ModuleList()
        for ratio in cfg.encoder_ratios:
            block = nn.Sequential(
                SEANetResBlock(channels),
                nn.ELU(),
                CausalConv1d(channels, channels * 2, kernel_size=ratio * 2,
                              stride=ratio),
            )
            self.down_blocks.append(block)
            channels *= 2

        self.mid_channels = channels

        # Transformer for long-range coherence at 75 Hz
        self.transformer = TransformerStack(
            dim=cfg.encoder_transformer_dim,
            n_layers=cfg.encoder_transformer_layers,
            n_heads=cfg.encoder_transformer_heads,
            dropout=cfg.dropout,
        )
        self.pre_transformer_proj = nn.Linear(channels,
                                               cfg.encoder_transformer_dim,
                                               bias=False)

        # Temporal stride: 75 Hz → 12.5 Hz (stride 6)
        self.temporal_down = CausalConv1d(
            cfg.encoder_transformer_dim,
            cfg.encoder_transformer_dim,
            kernel_size=2 * cfg.temporal_stride,
            stride=cfg.temporal_stride,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: waveform (B, C, L)
        Returns:
            z: latent (B, T, encoder_transformer_dim) at 12.5 Hz
        """
        x = self.init_conv(x)
        for block in self.down_blocks:
            x = block(x)
        # x: (B, channels, T_75hz)
        x = x.transpose(1, 2)                               # (B, T, channels)
        x = self.pre_transformer_proj(x)                    # (B, T, transformer_dim)
        x = self.transformer(x)
        x = x.transpose(1, 2)                               # (B, dim, T)
        x = self.temporal_down(x)                           # (B, dim, T_12.5hz)
        return x.transpose(1, 2)                            # (B, T_12.5hz, dim)


# ---------------------------------------------------------------------------
# Mimi Decoder
# ---------------------------------------------------------------------------

class MimiDecoder(nn.Module):
    """
    SEANet-style decoder that inverts the encoder, also with an integrated
    Transformer before the upsampling blocks.
    """

    def __init__(self, cfg: MimiConfig) -> None:
        super().__init__()
        # Temporal upsample: 12.5 Hz → 75 Hz
        self.temporal_up = CausalConvTranspose1d(
            cfg.decoder_transformer_dim,
            cfg.decoder_transformer_dim,
            kernel_size=2 * cfg.temporal_stride,
            stride=cfg.temporal_stride,
        )
        self.transformer = TransformerStack(
            dim=cfg.decoder_transformer_dim,
            n_layers=cfg.decoder_transformer_layers,
            n_heads=cfg.decoder_transformer_heads,
            dropout=cfg.dropout,
        )
        channels = cfg.decoder_transformer_dim
        self.post_transformer_proj = nn.Linear(channels,
                                                cfg.decoder_transformer_dim,
                                                bias=False)

        # Upsampling blocks (reverse of encoder ratios)
        self.up_blocks = nn.ModuleList()
        for ratio in cfg.decoder_ratios:
            block = nn.Sequential(
                nn.ELU(),
                CausalConvTranspose1d(channels, channels // 2,
                                       kernel_size=ratio * 2, stride=ratio),
                SEANetResBlock(channels // 2),
            )
            self.up_blocks.append(block)
            channels //= 2

        self.final_conv = nn.Sequential(
            nn.ELU(),
            CausalConv1d(channels, cfg.channels, 7),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: quantized latent (B, T, decoder_transformer_dim) at 12.5 Hz
        Returns:
            audio: waveform (B, C, L)
        """
        x = z.transpose(1, 2)                   # (B, dim, T)
        x = self.temporal_up(x)                  # (B, dim, T_75hz)
        x = x.transpose(1, 2)                    # (B, T, dim)
        x = self.transformer(x)
        x = x.transpose(1, 2)                    # (B, dim, T)
        for block in self.up_blocks:
            x = block(x)
        return self.final_conv(x)


# ---------------------------------------------------------------------------
# Full Mimi Codec
# ---------------------------------------------------------------------------

class MimiCodec(nn.Module):
    """
    Mimi: a streaming neural audio codec.

    Combines MimiEncoder → RVQ → MimiDecoder.  At training time exposes
    the WavLM-aligned semantic projection of the first codebook for use in
    the distillation loss.

    Frame rate: 12.5 Hz (80 ms per frame).
    Supported codebooks: up to 8 × 2048.
    """

    def __init__(self, cfg: Optional[MimiConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = MimiConfig()
        self.cfg = cfg
        self.encoder = MimiEncoder(cfg)
        self.quantizer = ResidualVectorQuantizer(cfg)
        self.decoder = MimiDecoder(cfg)

        self.sample_rate = cfg.sample_rate
        self.frame_rate = cfg.sample_rate / (
            math.prod(cfg.encoder_ratios) * cfg.temporal_stride
        )   # ≈ 12.5 Hz

    # ------------------------------------------------------------------
    # Forward (training)
    # ------------------------------------------------------------------

    def forward(
        self,
        audio: torch.Tensor,
        n_quantizers: Optional[int] = None,
    ) -> dict:
        """
        Args:
            audio: (B, C, L) waveform at sample_rate
            n_quantizers: use only first n codebooks during training curriculum
        Returns:
            dict with keys:
                audio_hat:    reconstructed waveform (B, C, L)
                codes:        discrete codes (B, n_q, T)
                commit_loss:  RVQ commitment loss scalar
                semantic_z:   first-codebook semantic vectors (B, T, wavlm_dim)
                z:            encoder output before quantization (B, T, enc_dim)
                z_q:          quantized latent (B, T, dec_dim)
        """
        z = self.encoder(audio)
        z_q, codes, commit_loss, semantic_z = self.quantizer(z, n_quantizers)
        audio_hat = self.decoder(z_q)
        return {
            "audio_hat": audio_hat,
            "codes": codes,
            "commit_loss": commit_loss,
            "semantic_z": semantic_z,
            "z": z,
            "z_q": z_q,
        }

    # ------------------------------------------------------------------
    # Encode / Decode (inference)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(
        self,
        audio: torch.Tensor,
        n_quantizers: Optional[int] = None,
    ) -> torch.Tensor:
        """Encode audio to discrete codes (B, n_q, T)."""
        z = self.encoder(audio)
        _, codes, _, _ = self.quantizer(z, n_quantizers)
        return codes

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode discrete codes to audio (B, C, L)."""
        z_q = self.quantizer.decode(codes)
        return self.decoder(z_q)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
