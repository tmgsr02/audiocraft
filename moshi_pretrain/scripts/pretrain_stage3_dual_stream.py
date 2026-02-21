#!/usr/bin/env python3
"""
Stage 3 Pre-training: Dual-Stream Audio-Text (Full Moshi)
==========================================================
Trains the complete Moshi model with two simultaneous audio streams:
  - Stream 0: Moshi's own speech
  - Stream 1: User's speech

Both streams are processed in parallel at 12.5 Hz frame rate.  The model
jointly predicts:
  1. Text inner-monologue tokens (stream 0's "thoughts")
  2. Audio codebooks for stream 0 (Moshi's voice)
  3. Audio codebooks for stream 1 (user's voice)

This stage is initialised from Stage 2 weights.  The user-stream Depth
Transformer is added with fresh (random) initialisation.

Training data: paired dialogue audio where both speaker sides are available
as separate audio files (e.g., telephone conversations or synthesised pairs).

Usage:
    torchrun --nproc_per_node=8 scripts/pretrain_stage3_dual_stream.py \
        --manifest /data/dialogue_manifests/train.jsonl \
        --codes_dir_0 /data/mimi_codes/speaker_a/ \
        --codes_dir_1 /data/mimi_codes/speaker_b/ \
        --stage2_checkpoint checkpoints/stage2/step_00500000/model.pt \
        --checkpoint_dir checkpoints/stage3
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
logger = logging.getLogger("stage3")


def parse_args():
    p = argparse.ArgumentParser(description="Moshi Stage 3 Dual-Stream Pre-training")
    # Data
    p.add_argument("--manifest", type=str, required=True,
                   help="JSONL manifest with audio_0 and audio_1 fields")
    p.add_argument("--val_manifest", type=str, default=None)
    p.add_argument("--codes_dir_0", type=str, default=None,
                   help="Pre-computed Mimi codes for stream 0 (Moshi's voice)")
    p.add_argument("--codes_dir_1", type=str, default=None,
                   help="Pre-computed Mimi codes for stream 1 (user's voice)")
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--segment_duration", type=float, default=10.0)
    p.add_argument("--n_codebooks", type=int, default=8)

    # Model
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--n_layers", type=int, default=32)
    p.add_argument("--n_heads", type=int, default=32)
    p.add_argument("--n_kv_heads", type=int, default=8)
    p.add_argument("--depth_dim", type=int, default=1024)
    p.add_argument("--depth_layers", type=int, default=6)
    p.add_argument("--text_vocab_size", type=int, default=32_000)
    p.add_argument("--audio_vocab_size", type=int, default=2048)

    # Checkpoint loading
    p.add_argument("--stage2_checkpoint", type=str, default=None,
                   help="Stage 2 model.pt for weight init")
    p.add_argument("--resume_from", type=str, default=None)

    # Training hyperparameters
    p.add_argument("--total_steps", type=int, default=500_000)
    p.add_argument("--warmup_steps", type=int, default=1_000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--min_lr", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--use_amp", action="store_true", default=True)
    p.add_argument("--amp_dtype", type=str, default="bfloat16")

    # Loss weights
    p.add_argument("--text_loss_weight", type=float, default=1.0)
    p.add_argument("--audio_loss_weight", type=float, default=1.0)

    # Checkpointing / logging
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints/stage3")
    p.add_argument("--save_every", type=int, default=5_000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_every", type=int, default=1_000)
    p.add_argument("--keep_last_n", type=int, default=3)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    setup_distributed()

    frame_len = int(args.segment_duration * 12.5)

    # ----------------------------------------------------------------
    # Dataset
    # ----------------------------------------------------------------
    data_cfg = InterleavedDatasetConfig(
        manifest_paths=[args.manifest],
        segment_duration=args.segment_duration,
        n_codebooks=args.n_codebooks,
        audio_vocab_size=args.audio_vocab_size,
        text_vocab_size=args.text_vocab_size,
        tokenizer_path=args.tokenizer_path,
        stage=3,                            # dual stream
        codes_dir_0=args.codes_dir_0,
        codes_dir_1=args.codes_dir_1,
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
            stage=3,
            codes_dir_0=args.codes_dir_0,
            codes_dir_1=args.codes_dir_1,
        )
        val_dataset = InterleavedDataset(val_cfg)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 collate_fn=interleaved_collate_fn)

    # ----------------------------------------------------------------
    # Model (dual stream)
    # ----------------------------------------------------------------
    temporal_cfg = TemporalTransformerConfig(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        text_vocab_size=args.text_vocab_size,
        audio_vocab_size=args.audio_vocab_size,
        n_codebooks=args.n_codebooks,
        n_audio_streams=2,
        max_seq_len=frame_len,
        mode="dual_stream",
    )
    depth_cfg = DepthTransformerConfig(
        dim=args.depth_dim,
        n_layers=args.depth_layers,
        temporal_dim=args.dim,
        n_codebooks=args.n_codebooks,
        audio_vocab_size=args.audio_vocab_size,
        n_audio_streams=2,
    )
    model_cfg = MoshiLMConfig(temporal=temporal_cfg, depth=depth_cfg)
    model = MoshiLM(model_cfg)

    # Load Stage 2 checkpoint (partial: Temporal + stream-0 Depth Transformer)
    if args.stage2_checkpoint:
        ckpt = torch.load(args.stage2_checkpoint, map_location="cpu")
        state_dict = ckpt.get("model", ckpt)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if is_main_process():
            logger.info(f"Loaded Stage 2 weights. Missing: {len(missing)}, "
                        f"Unexpected: {len(unexpected)}")

    if is_main_process():
        logger.info(f"Model parameters: {model.num_parameters() / 1e9:.2f}B")

    # ----------------------------------------------------------------
    # Loss
    # ----------------------------------------------------------------
    loss_fn = MoshiLMLoss(LMLossConfig(
        text_loss_weight=args.text_loss_weight,
        audio_loss_weight=args.audio_loss_weight,
        n_codebooks=args.n_codebooks,
        n_audio_streams=2,
    ))

    # ----------------------------------------------------------------
    # Trainer
    # ----------------------------------------------------------------
    trainer_cfg = TrainerConfig(
        stage=3,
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
        num_workers=args.num_workers,
    )

    trainer = MoshiTrainer(trainer_cfg, model, loss_fn, train_loader, val_loader)
    trainer.train()
    cleanup_distributed()


if __name__ == "__main__":
    main()
