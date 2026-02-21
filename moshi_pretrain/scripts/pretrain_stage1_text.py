#!/usr/bin/env python3
"""
Stage 1 Pre-training: Text-only Language Model (Helium)
========================================================
Trains the Temporal Transformer as a standard autoregressive LM on large
text corpora.  This reproduces the Helium pre-training stage described in
arXiv:2410.00037 §3 and §B.

The resulting checkpoint is used to initialise Moshi's Temporal Transformer
for Stage 2 audio-text pre-training.

Usage (single GPU):
    python scripts/pretrain_stage1_text.py \
        --data_path /data/tokens/ \
        --checkpoint_dir checkpoints/stage1 \
        --total_steps 500000

Usage (multi-GPU with torchrun):
    torchrun --nproc_per_node=8 scripts/pretrain_stage1_text.py \
        --data_path /data/tokens/ \
        --checkpoint_dir checkpoints/stage1 \
        --total_steps 2000000 \
        --batch_size 16
"""

import argparse
import logging
import os
import sys

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from moshi_pretrain.data.text_dataset import TextDataset, TextDatasetConfig
from moshi_pretrain.models.moshi_lm import MoshiLM, MoshiLMConfig
from moshi_pretrain.models.temporal_transformer import TemporalTransformerConfig
from moshi_pretrain.models.depth_transformer import DepthTransformerConfig
from moshi_pretrain.losses.language_model_loss import MoshiLMLoss, LMLossConfig
from moshi_pretrain.training.distributed import setup_distributed, cleanup_distributed, is_main_process
from moshi_pretrain.training.trainer import MoshiTrainer, TrainerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("stage1")


def parse_args():
    p = argparse.ArgumentParser(description="Moshi Stage 1 Text Pre-training")
    # Data
    p.add_argument("--data_path", type=str, required=True,
                   help="Directory of .bin token shards (or path to manifest)")
    p.add_argument("--val_data_path", type=str, default=None,
                   help="Optional validation data path")
    p.add_argument("--data_format", type=str, default="bin",
                   choices=["bin", "jsonl"],
                   help="Token shard format")
    p.add_argument("--tokenizer_path", type=str, default=None,
                   help="SentencePiece model (required for jsonl format)")
    p.add_argument("--seq_len", type=int, default=2048,
                   help="Training sequence length in tokens")

    # Model
    p.add_argument("--dim", type=int, default=4096,
                   help="Temporal Transformer hidden dim (default: 7B config)")
    p.add_argument("--n_layers", type=int, default=32)
    p.add_argument("--n_heads", type=int, default=32)
    p.add_argument("--n_kv_heads", type=int, default=8)
    p.add_argument("--text_vocab_size", type=int, default=32_000)

    # Training
    p.add_argument("--total_steps", type=int, default=1_000_000)
    p.add_argument("--warmup_steps", type=int, default=2_000)
    p.add_argument("--batch_size", type=int, default=8,
                   help="Per-GPU batch size")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--use_amp", action="store_true", default=True)
    p.add_argument("--amp_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16"])

    # Checkpointing
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints/stage1")
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--save_every", type=int, default=5_000)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--eval_every", type=int, default=1_000)
    p.add_argument("--keep_last_n", type=int, default=3)

    # DataLoader
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    setup_distributed()

    # ----------------------------------------------------------------
    # Datasets
    # ----------------------------------------------------------------
    train_data_cfg = TextDatasetConfig(
        data_paths=[args.data_path],
        seq_len=args.seq_len,
        format=args.data_format,
        tokenizer_path=args.tokenizer_path,
        vocab_size=args.text_vocab_size,
        streaming=(args.data_format == "bin"),
    )
    train_dataset = TextDataset(train_data_cfg)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = None
    if args.val_data_path:
        val_data_cfg = TextDatasetConfig(
            data_paths=[args.val_data_path],
            seq_len=args.seq_len,
            format=args.data_format,
            tokenizer_path=args.tokenizer_path,
            vocab_size=args.text_vocab_size,
            streaming=(args.data_format == "bin"),
        )
        val_dataset = TextDataset(val_data_cfg)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                 num_workers=args.num_workers, pin_memory=True)

    # ----------------------------------------------------------------
    # Model (text-only: no audio streams, no Depth Transformer)
    # ----------------------------------------------------------------
    temporal_cfg = TemporalTransformerConfig(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        text_vocab_size=args.text_vocab_size,
        max_seq_len=args.seq_len,
        mode="text_only",
    )
    depth_cfg = DepthTransformerConfig(
        temporal_dim=args.dim,
        n_audio_streams=0,
    )
    model_cfg = MoshiLMConfig(temporal=temporal_cfg, depth=depth_cfg)

    if is_main_process():
        model = MoshiLM(model_cfg)
        n_params = model.num_parameters()
        logger.info(f"Model: {n_params / 1e9:.2f}B parameters")

    model = MoshiLM(model_cfg)

    # ----------------------------------------------------------------
    # Loss
    # ----------------------------------------------------------------
    loss_fn = MoshiLMLoss(LMLossConfig(
        text_loss_weight=1.0,
        audio_loss_weight=0.0,   # Stage 1: text only
        n_audio_streams=0,
    ))

    # ----------------------------------------------------------------
    # Trainer
    # ----------------------------------------------------------------
    trainer_cfg = TrainerConfig(
        stage=1,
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
