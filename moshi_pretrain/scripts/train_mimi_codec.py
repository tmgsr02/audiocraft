#!/usr/bin/env python3
"""
Mimi Audio Codec Training
==========================
Trains the Mimi neural audio codec described in arXiv:2410.00037 §3.1.

The codec is trained end-to-end with:
  1. Multi-scale mel-spectrogram reconstruction loss
  2. Time-domain L1 loss
  3. Adversarial loss (MPD + MSD discriminators)
  4. Feature-matching loss
  5. RVQ commitment loss
  6. WavLM distillation loss (first codebook only)

The WavLM distillation loss ensures the first codebook token captures semantic
content (phonemes / words), making it directly usable by the Moshi LM.

Usage:
    python scripts/train_mimi_codec.py \
        --manifest /data/speech_manifests/train.jsonl \
        --checkpoint_dir checkpoints/mimi \
        --total_steps 1000000
"""

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from moshi_pretrain.data.audio_dataset import AudioDataset, AudioDatasetConfig, audio_collate_fn
from moshi_pretrain.models.mimi import MimiCodec, MimiConfig
from moshi_pretrain.losses.codec_loss import MimiCodecLoss, CodecLossConfig
from moshi_pretrain.training.distributed import (
    setup_distributed, cleanup_distributed, is_main_process, get_rank,
)
from moshi_pretrain.training.checkpointing import Checkpointer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mimi_train")


def parse_args():
    p = argparse.ArgumentParser(description="Train Mimi Audio Codec")
    # Data
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--val_manifest", type=str, default=None)
    p.add_argument("--sample_rate", type=int, default=24_000)
    p.add_argument("--segment_duration", type=float, default=1.0,
                   help="Audio segment length for training (seconds)")
    # Codec
    p.add_argument("--n_codebooks", type=int, default=8)
    p.add_argument("--codebook_size", type=int, default=2048)
    p.add_argument("--encoder_dim", type=int, default=512)
    # WavLM distillation
    p.add_argument("--use_wavlm", action="store_true", default=True,
                   help="Use WavLM distillation loss for first codebook")
    p.add_argument("--wavlm_model", type=str, default="microsoft/wavlm-large")
    p.add_argument("--wavlm_layer", type=int, default=6)
    # Training
    p.add_argument("--total_steps", type=int, default=1_000_000)
    p.add_argument("--warmup_steps", type=int, default=5_000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--disc_learning_rate", type=float, default=3e-4)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--use_amp", action="store_true", default=True)
    # Loss weights
    p.add_argument("--lambda_recon_time", type=float, default=1.0)
    p.add_argument("--lambda_recon_mel", type=float, default=1.0)
    p.add_argument("--lambda_adv", type=float, default=1.0)
    p.add_argument("--lambda_feat", type=float, default=10.0)
    p.add_argument("--lambda_commit", type=float, default=1.0)
    p.add_argument("--lambda_wavlm", type=float, default=1.0)
    # Checkpointing
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints/mimi")
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--save_every", type=int, default=10_000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    setup_distributed()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ----------------------------------------------------------------
    # Data
    # ----------------------------------------------------------------
    train_cfg = AudioDatasetConfig(
        manifest_paths=[args.manifest],
        sample_rate=args.sample_rate,
        segment_duration=args.segment_duration,
        n_codebooks=args.n_codebooks,
        return_waveform=True,
        random_crop=True,
    )
    train_dataset = AudioDataset(train_cfg)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=audio_collate_fn,
    )

    # ----------------------------------------------------------------
    # Model
    # ----------------------------------------------------------------
    codec_cfg = MimiConfig(
        sample_rate=args.sample_rate,
        n_codebooks=args.n_codebooks,
        codebook_size=args.codebook_size,
        encoder_dim=args.encoder_dim,
    )
    codec = MimiCodec(codec_cfg).to(device)

    loss_cfg = CodecLossConfig(
        lambda_recon_time=args.lambda_recon_time,
        lambda_recon_mel=args.lambda_recon_mel,
        lambda_adv_gen=args.lambda_adv,
        lambda_feat_match=args.lambda_feat,
        lambda_commit=args.lambda_commit,
        lambda_wavlm=args.lambda_wavlm if args.use_wavlm else 0.0,
        wavlm_model_name=args.wavlm_model,
        wavlm_layer=args.wavlm_layer,
        sample_rate=args.sample_rate,
    )
    loss_fn = MimiCodecLoss(loss_cfg).to(device)

    # ----------------------------------------------------------------
    # Optimisers (separate for generator and discriminators)
    # ----------------------------------------------------------------
    gen_params = list(codec.encoder.parameters()) + \
                 list(codec.quantizer.parameters()) + \
                 list(codec.decoder.parameters())
    disc_params = list(loss_fn.mpd.parameters()) + list(loss_fn.msd.parameters())

    gen_optimizer  = AdamW(gen_params,  lr=args.learning_rate,  betas=(0.8, 0.99))
    disc_optimizer = AdamW(disc_params, lr=args.disc_learning_rate, betas=(0.8, 0.99))

    checkpointer = Checkpointer(args.checkpoint_dir)
    global_step = 0
    if args.resume_from:
        global_step = checkpointer.load(args.resume_from, codec, gen_optimizer,
                                          None, device=device)

    amp_enabled = args.use_amp and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    loader_iter = iter(train_loader)
    t0 = time.time()

    while global_step < args.total_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)

        real_audio = batch["waveform"].to(device)   # (B, C, L)

        # ---- Forward pass ----
        with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
            out = codec(real_audio, n_quantizers=args.n_codebooks)
            fake_audio = out["audio_hat"]
            commit_loss = out["commit_loss"]
            semantic_z = out["semantic_z"]

        # ---- Discriminator step ----
        disc_optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
            disc_loss = loss_fn.discriminator_loss(real_audio, fake_audio.detach())
        scaler.scale(disc_loss).backward()
        nn.utils.clip_grad_norm_(disc_params, args.grad_clip)
        scaler.step(disc_optimizer)

        # ---- Generator step ----
        gen_optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp_enabled, dtype=torch.bfloat16):
            # Optionally extract WavLM targets
            wavlm_targets = None
            if args.use_wavlm and loss_cfg.lambda_wavlm > 0:
                try:
                    wavlm_targets = loss_fn.extract_wavlm_features(real_audio, device)
                    # Align temporal dimension: semantic_z at 12.5 Hz, WavLM at 50 Hz
                    # Downsample WavLM by 4×
                    T = semantic_z.shape[1]
                    wavlm_targets = wavlm_targets[:, :T * 4:4][:, :T]
                except Exception:
                    wavlm_targets = None

            gen_loss, loss_components = loss_fn.generator_loss(
                real_audio, fake_audio, commit_loss, semantic_z, wavlm_targets
            )
        scaler.scale(gen_loss).backward()
        nn.utils.clip_grad_norm_(gen_params, args.grad_clip)
        scaler.step(gen_optimizer)
        scaler.update()

        global_step += 1

        if global_step % args.log_every == 0 and is_main_process():
            dt = time.time() - t0
            log_str = (f"step={global_step:7d}  "
                       f"disc={disc_loss.item():.4f}  "
                       f"gen={gen_loss.item():.4f}  "
                       f"dt={dt:.1f}s")
            logger.info(log_str)
            t0 = time.time()

        if global_step % args.save_every == 0 and is_main_process():
            checkpointer.save(
                step=global_step,
                model=codec,
                optimizer=gen_optimizer,
                scheduler=None,
                extra={"disc_optimizer": disc_optimizer.state_dict()},
            )

    if is_main_process():
        checkpointer.save(global_step, codec, gen_optimizer, None)
    cleanup_distributed()


if __name__ == "__main__":
    main()
