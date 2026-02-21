"""
Unit tests for Moshi pre-training models.
Tests run on CPU with small (toy) model configs.
"""

import pytest
import torch

# ----------------------------------------------------------------
# Mimi Codec
# ----------------------------------------------------------------

def test_mimi_encoder_decoder():
    from moshi_pretrain.models.mimi import MimiCodec, MimiConfig
    cfg = MimiConfig(
        encoder_dim=32,
        encoder_transformer_dim=32,
        encoder_transformer_layers=1,
        encoder_transformer_heads=2,
        decoder_transformer_dim=32,
        decoder_transformer_layers=1,
        decoder_transformer_heads=2,
        encoder_ratios=(4, 2),          # smaller strides for toy model
        decoder_ratios=(2, 4),
        temporal_stride=2,
        n_codebooks=2,
        codebook_size=64,
        codebook_dim=32,
        wavlm_dim=32,
    )
    model = MimiCodec(cfg)
    # Fake 1-second audio at 24 kHz
    audio = torch.randn(2, 1, 24_000)
    out = model(audio, n_quantizers=2)

    assert "audio_hat" in out
    assert "codes" in out
    assert out["codes"].shape[0] == 2   # batch
    assert out["codes"].shape[1] == 2   # n_codebooks
    assert out["audio_hat"].shape == audio.shape
    assert out["commit_loss"].ndim == 0
    assert out["semantic_z"].shape[-1] == cfg.wavlm_dim


def test_mimi_encode_decode():
    from moshi_pretrain.models.mimi import MimiCodec, MimiConfig
    cfg = MimiConfig(
        encoder_dim=32,
        encoder_transformer_dim=32,
        encoder_transformer_layers=1,
        encoder_transformer_heads=2,
        decoder_transformer_dim=32,
        decoder_transformer_layers=1,
        decoder_transformer_heads=2,
        encoder_ratios=(4, 2),
        decoder_ratios=(2, 4),
        temporal_stride=2,
        n_codebooks=2,
        codebook_size=64,
        codebook_dim=32,
        wavlm_dim=32,
    )
    model = MimiCodec(cfg)
    audio = torch.randn(1, 1, 24_000)
    codes = model.encode(audio, n_quantizers=2)
    assert codes.shape[0] == 1
    assert codes.shape[1] == 2
    reconstructed = model.decode(codes)
    assert reconstructed.shape[0] == 1


# ----------------------------------------------------------------
# Temporal Transformer
# ----------------------------------------------------------------

def test_temporal_transformer_text_only():
    from moshi_pretrain.models.temporal_transformer import (
        TemporalTransformer, TemporalTransformerConfig,
    )
    cfg = TemporalTransformerConfig.small()
    cfg.mode = "text_only"
    cfg.text_vocab_size = 256
    model = TemporalTransformer(cfg)

    text_tokens = torch.randint(0, 256, (2, 32))
    out = model(text_tokens)
    assert out["text_logits"].shape == (2, 32, 256)
    assert len(out["audio_logits"]) == 0


def test_temporal_transformer_dual_stream():
    from moshi_pretrain.models.temporal_transformer import (
        TemporalTransformer, TemporalTransformerConfig,
    )
    cfg = TemporalTransformerConfig.small()
    cfg.mode = "dual_stream"
    cfg.text_vocab_size = 256
    cfg.audio_vocab_size = 64
    cfg.n_audio_streams = 2
    model = TemporalTransformer(cfg)

    B, T = 2, 16
    text_tokens = torch.randint(0, 256, (B, T))
    audio_0 = torch.randint(0, 64, (B, T))
    audio_1 = torch.randint(0, 64, (B, T))

    out = model(text_tokens, audio_tokens=(audio_0, audio_1))
    assert out["text_logits"].shape == (B, T, 256)
    assert len(out["audio_logits"]) == 2
    assert out["audio_logits"][0].shape == (B, T, 64)


# ----------------------------------------------------------------
# Depth Transformer
# ----------------------------------------------------------------

def test_depth_transformer():
    from moshi_pretrain.models.depth_transformer import (
        DepthTransformer, DepthTransformerConfig,
    )
    cfg = DepthTransformerConfig.small()
    model = DepthTransformer(cfg)

    B, T, n_q = 2, 8, cfg.n_codebooks
    temporal_hidden = torch.randn(B, T, cfg.temporal_dim)
    codebook_tokens = torch.randint(0, cfg.audio_vocab_size, (B, T, n_q))

    logits = model(temporal_hidden, codebook_tokens)
    assert logits.shape == (B, T, n_q, cfg.audio_vocab_size)


# ----------------------------------------------------------------
# Full Moshi LM
# ----------------------------------------------------------------

def test_moshi_lm_text_only():
    from moshi_pretrain.models.moshi_lm import MoshiLM, MoshiLMConfig
    cfg = MoshiLMConfig.small()
    cfg.temporal.mode = "text_only"
    cfg.temporal.text_vocab_size = 128
    model = MoshiLM(cfg)

    B, T = 2, 16
    text_tokens = torch.randint(0, 128, (B, T))
    out = model(text_tokens)
    assert "text_logits" in out
    assert out["text_logits"].shape == (B, T, 128)
    assert out["total_loss"].ndim == 0


def test_moshi_lm_dual_stream():
    from moshi_pretrain.models.moshi_lm import MoshiLM, MoshiLMConfig
    cfg = MoshiLMConfig.small()
    cfg.temporal.mode = "dual_stream"
    cfg.temporal.n_audio_streams = 2
    cfg.temporal.text_vocab_size = 128
    cfg.temporal.audio_vocab_size = 64
    cfg.temporal.n_codebooks = 4
    cfg.depth.n_codebooks = 4
    cfg.depth.audio_vocab_size = 64
    cfg.depth.n_audio_streams = 2
    model = MoshiLM(cfg)

    B, T, n_q = 2, 12, 4
    text_tokens = torch.randint(0, 128, (B, T))
    codes_0 = torch.randint(0, 64, (B, T, n_q))
    codes_1 = torch.randint(0, 64, (B, T, n_q))

    out = model(text_tokens, audio_tokens=[codes_0, codes_1])
    assert out["total_loss"].ndim == 0
    assert len(out["audio_logits"]) == 2
    assert out["audio_logits"][0].shape == (B, T, n_q, 64)


# ----------------------------------------------------------------
# Loss functions
# ----------------------------------------------------------------

def test_language_model_loss():
    from moshi_pretrain.losses.language_model_loss import MoshiLMLoss, LMLossConfig
    cfg = LMLossConfig(n_codebooks=4, n_audio_streams=2)
    loss_fn = MoshiLMLoss(cfg)

    B, T, n_q, V_text, V_audio = 2, 16, 4, 128, 64
    text_logits = torch.randn(B, T, V_text)
    text_targets = torch.randint(0, V_text, (B, T))
    audio_logits = [torch.randn(B, T, n_q, V_audio) for _ in range(2)]
    audio_targets = [torch.randint(0, V_audio, (B, T, n_q)) for _ in range(2)]

    total_loss, metrics = loss_fn(
        text_logits, text_targets, audio_logits, audio_targets
    )
    assert total_loss.ndim == 0
    assert total_loss.item() > 0
    assert "text_loss" in metrics
    assert "total_loss" in metrics


def test_apply_delay():
    from moshi_pretrain.models.moshi_lm import apply_delay
    tokens = torch.arange(10).unsqueeze(0)   # (1, 10)
    delayed = apply_delay(tokens, delay=2, pad_id=0)
    assert delayed.shape == (1, 10)
    assert delayed[0, 0].item() == 0
    assert delayed[0, 1].item() == 0
    assert delayed[0, 2].item() == 0   # original token 0 at position 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
