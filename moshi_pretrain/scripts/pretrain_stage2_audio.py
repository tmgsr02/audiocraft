#!/usr/bin/env python3
"""
Stage 2 Pre-training: Single-Stream Audio-Text (Moshi's Voice)
===============================================================
Fine-tunes from Helium (Stage 1) weights by adding Moshi's own audio stream
alongside the text inner-monologue.

The model learns to jointly predict:
  1. The next text token (inner monologue)
  2. All 8 RVQ audio codebook tokens for Moshi's audio (via Depth Transformer)

Training data consists of audio/speech segments paired with (optionally
synthetic) text transcripts.  During this stage, there is no user audio.

Usage (single GPU):
    python scripts/pretrain_stage2_audio.py \
        --manifest /data/speech_manifests/train.jsonl \
        --codes_dir /data/mimi_codes/ \
        --helium_checkpoint checkpoints/stage1/step_01000000/model.pt \
        --checkpoint_dir checkpoints/stage2 \
        --total_steps 500000

Usage (multi-GPU):
    torchrun --nproc_per_node=8 scripts/pretrain_stage2_audio.py \
        --manifest /data/speech_manifests/train.jsonl \
        --codes_dir /data/mimi_codes/ \
        --helium_checkpoint checkpoints/stage1/step_01000000/model.pt \
        --checkpoint_dir checkpoints/stage2
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from moshi_pretrain.data.interleaved_dataset import (
    InterleavedDataset,
    InterleavedDatasetConfig,
    interleaved_collate_fn,
)
from moshi_pretrain.models.moshi_lm import MoshiLM, MoshiLMConfig
from moshi_pretrain.models.temporal_transformer import TemporalTransformerConfig
from moshi_pretrain.models.depth_transformer import DepthTransformerConfig
from moshi_pretrain.losses.language_model_loss import MoshiLMLoss, LMLossConfig
from moshi_pretrain.training.distributed import (
    setup_distributed, cleanup_distributed, is_main_process,
)
from moshi_pretrain.training.trainer import MoshiTrainer, TrainerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("stage2")


def parse_args():
    p = argparse.ArgumentParser(description="Moshi Stage 2 Audio-Text Pre-training")
    # Data
    p.add_argument("--manifest", type=str, required=True,
                   help="JSONL manifest for audio data")
    p.add_argument("--val_manifest", type=str, default=None)
    p.add_argument("--codes_dir", type=str, default=None,
                   help="Directory of pre-computed Mimi .npy codes")
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--segment_duration", type=float, default=10.0,
                   help="Audio segment duration in seconds")
    p.add_argument("--n_codebooks", type=int, default=8)

    # Model (must match Stage 1)
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--n_layers", type=int, default=32)
    p.add_argument("--n_heads", type=int, default=32)
    p.add_argument("--n_kv_heads", type=int, default=8)
    p.add_argument("--depth_dim", type=int, default=1024)
    p.add_argument("--depth_layers", type=int, default=6)
    p.add_argument("--text_vocab_size", type=int, default=32_000)
    p.add_argument("--audio_vocab_size", type=int, default=2048)

    # Training
    p.add_argument("--helium_checkpoint", type=str, default=None,
                   help="Path to Stage 1 model.pt for weight initialisation")
    p.add_argument("--total_steps", type=int, default=500_000)
    p.add_argument("--warmup_steps", type=int, default=1_000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--use_amp", action="store_true", default=True)
    p.add_argument("--amp_dtype", type=str, default="bfloat16")

    # Loss
    p.add_argument("--text_loss_weight", type=float, default=1.0)
    p.add_argument("--audio_loss_weight", type=float, default=1.0)

    # Checkpointing
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints/stage2")
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--save_every", type=int, default=5_000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_every", type=int, default=1_000)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    setup_distributed()

    # ----------------------------------------------------------------
    # Datasets
    # ----------------------------------------------------------------
    frame_len = int(args.segment_duration * 12.5)   # Mimi = 12.5 Hz

    data_cfg = InterleavedDatasetConfig(
        manifest_paths=[args.manifest],
        segment_duration=args.segment_duration,
        n_codebooks=args.n_codebooks,
        audio_vocab_size=args.audio_vocab_size,
        text_vocab_size=args.text_vocab_size,
        tokenizer_path=args.tokenizer_path,
        stage=2,                           # single stream
        codes_dir_0=args.codes_dir,
    )
    train_dataset = InterleavedDataset(data_cfg)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=interleaved_collate_fn,
    )

    val_loader = None
    if args.val_manifest:
        val_cfg = InterleavedDatasetConfig(
            manifest_paths=[args.val_manifest],
            segment_duration=args.segment_duration,
            n_codebooks=args.n_codebooks,
            stage=2,
            codes_dir_0=args.codes_dir,
        )
        val_dataset = InterleavedDataset(val_cfg)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 collate_fn=interleaved_collate_fn)

    # ----------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------
    temporal_cfg = TemporalTransformerConfig(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        text_vocab_size=args.text_vocab_size,
        audio_vocab_size=args.audio_vocab_size,
        n_codebooks=args.n_codebooks,
        n_audio_streams=1,
        max_seq_len=frame_len,
        mode="single_stream",
    )
    depth_cfg = DepthTransformerConfig(
        dim=args.depth_dim,
        n_layers=args.depth_layers,
        temporal_dim=args.dim,
        n_codebooks=args.n_codebooks,
        audio_vocab_size=args.audio_vocab_size,
        n_audio_streams=1,
    )
    model_cfg = MoshiLMConfig(temporal=temporal_cfg, depth=depth_cfg)
    model = MoshiLM(model_cfg)

    if is_main_process():
        logger.info(f"Model parameters: {model.num_parameters() / 1e9:.2f}B")

    # ----------------------------------------------------------------
    # Loss
    # ----------------------------------------------------------------
    loss_fn = MoshiLMLoss(LMLossConfig(
        text_loss_weight=args.text_loss_weight,
        audio_loss_weight=args.audio_loss_weight,
        n_codebooks=args.n_codebooks,
        n_audio_streams=1,
    ))

    # ----------------------------------------------------------------
    # Trainer
    # ----------------------------------------------------------------
    trainer_cfg = TrainerConfig(
        stage=2,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        checkpoint_dir=args.checkpoint_dir,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        keep_last_n=args.keep_last_n,
        use_amp=args.use_amp,
        amp_dtype=args.amp_dtype,
        resume_from=args.resume_from,
        helium_checkpoint=args.helium_checkpoint,
        num_workers=args.num_workers,
    )

    trainer = MoshiTrainer(trainer_cfg, model, loss_fn, train_loader, val_loader)
    trainer.train()
    cleanup_distributed()


if __name__ == "__main__":
    main()
