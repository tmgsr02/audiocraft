"""
Moshi Pre-training Trainer
===========================
Implements the full training loop for all three pre-training stages described
in arXiv:2410.00037.

Stage 1 – Text-only (Helium)
------------------------------
  Standard next-token prediction on large text corpora.
  Trains only the Temporal Transformer.  No audio streams.

Stage 2 – Single-stream audio-text
-----------------------------------
  Initialises from Stage-1 weights (or a pre-trained Helium checkpoint).
  Adds a single audio stream (Moshi's own voice) with the inner-monologue text.
  Trains Temporal + Depth Transformer for stream 0.

Stage 3 – Dual-stream (full Moshi)
-------------------------------------
  Initialises from Stage-2 weights.
  Adds the user's audio stream (stream 1).
  Trains the full model.

Optimizer
---------
AdamW with cosine LR schedule and linear warmup, following standard LLM
pre-training practice (as used in the Helium / Moshi papers).

Gradient clipping is applied (max_norm = 1.0 by default).

Distributed training
--------------------
Wraps the model in DistributedDataParallel (DDP) when multiple GPUs are
available.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ..models.moshi_lm import MoshiLM, MoshiLMConfig
from ..losses.language_model_loss import MoshiLMLoss, LMLossConfig
from .checkpointing import Checkpointer
from .distributed import (
    all_reduce_mean,
    get_rank,
    get_world_size,
    is_main_process,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    # Stage: 1 = text-only, 2 = single stream, 3 = dual stream
    stage: int = 3

    # Optimiser
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5   # cosine decay floor
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Schedule
    warmup_steps: int = 2_000
    total_steps: int = 1_000_000

    # Batch
    batch_size: int = 32              # per-GPU batch size
    gradient_accumulation_steps: int = 1

    # Checkpointing / logging
    checkpoint_dir: str = "checkpoints"
    log_every: int = 10
    eval_every: int = 1_000
    save_every: int = 5_000
    keep_last_n: int = 3

    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    # Resume from checkpoint
    resume_from: Optional[str] = None

    # Pretrained Helium weights (for Stage 2+ initialisation)
    helium_checkpoint: Optional[str] = None

    # DataLoader
    num_workers: int = 4

    # Loss config
    loss: LMLossConfig = field(default_factory=LMLossConfig)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup → cosine decay LR schedule."""
    if step < warmup_steps:
        return max_lr * step / max(warmup_steps, 1)
    if step > total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


class CosineWithWarmup(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr_ratio: float = 0.1) -> None:
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return min_lr_ratio + (1 - min_lr_ratio) * cosine

        super().__init__(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class MoshiTrainer:
    """
    Orchestrates pre-training for a given stage.

    Usage::

        cfg = TrainerConfig(stage=1, total_steps=500_000)
        model_cfg = MoshiLMConfig.small()
        model = MoshiLM(model_cfg)
        loss_fn = MoshiLMLoss()
        trainer = MoshiTrainer(cfg, model, loss_fn, train_loader)
        trainer.train()
    """

    def __init__(
        self,
        cfg: TrainerConfig,
        model: MoshiLM,
        loss_fn: MoshiLMLoss,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        self.cfg = cfg
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.global_step = 0

        # Device
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available()
                                   else "cpu")

        # Model
        self.model = model.to(self.device)
        if get_world_size() > 1:
            self.model = DDP(
                self.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )

        # Optionally load Helium weights for Stage 2+ init
        if cfg.helium_checkpoint and cfg.stage > 1:
            self._load_helium(cfg.helium_checkpoint)

        # Optimiser
        self.optimizer = self._build_optimizer()

        # LR scheduler
        self.scheduler = CosineWithWarmup(
            self.optimizer,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.total_steps,
            min_lr_ratio=cfg.min_learning_rate / cfg.learning_rate,
        )

        # Mixed precision
        self.amp_enabled = cfg.use_amp and torch.cuda.is_available()
        self.amp_dtype = (torch.bfloat16 if cfg.amp_dtype == "bfloat16"
                          else torch.float16)
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16)
        )

        # Checkpointing
        self.checkpointer = Checkpointer(cfg.checkpoint_dir,
                                          keep_last_n=cfg.keep_last_n)
        if cfg.resume_from:
            self.global_step = self.checkpointer.load(
                cfg.resume_from, self.model, self.optimizer, self.scheduler,
                device=self.device,
            )
            logger.info(f"Resumed from step {self.global_step}")

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _build_optimizer(self) -> AdamW:
        """Separate weight-decay and no-decay parameter groups."""
        raw = self.model.module if hasattr(self.model, "module") else self.model
        decay, no_decay = [], []
        for name, p in raw.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "bias" in name or "norm" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [
            {"params": decay,    "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return AdamW(groups, lr=self.cfg.learning_rate,
                     betas=(self.cfg.beta1, self.cfg.beta2))

    def _load_helium(self, path: str) -> None:
        """Load Helium text-LM weights into the Temporal Transformer."""
        raw = self.model.module if hasattr(self.model, "module") else self.model
        ckpt = torch.load(path, map_location=self.device)
        # Helium checkpoint may contain a full state_dict or a nested dict
        state_dict = ckpt.get("model", ckpt)
        missing, unexpected = raw.temporal.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded Helium weights. Missing: {len(missing)}, "
                    f"Unexpected: {len(unexpected)}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        self.model.train()
        loader_iter = iter(self.train_loader)
        t0 = time.time()

        while self.global_step < self.cfg.total_steps:
            # Accumulate gradients
            total_loss_acc = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for micro_step in range(self.cfg.gradient_accumulation_steps):
                batch = self._next_batch(loader_iter)
                if batch is None:
                    loader_iter = iter(self.train_loader)
                    batch = self._next_batch(loader_iter)

                loss, metrics = self._forward(batch)
                loss = loss / self.cfg.gradient_accumulation_steps

                if self.amp_enabled and self.amp_dtype == torch.float16:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                total_loss_acc += loss.item()

            # Gradient clipping
            if self.cfg.grad_clip > 0:
                if self.amp_enabled and self.amp_dtype == torch.float16:
                    self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(),
                                          self.cfg.grad_clip)

            # Optimiser step
            if self.amp_enabled and self.amp_dtype == torch.float16:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            # Logging
            if self.global_step % self.cfg.log_every == 0 and is_main_process():
                dt = time.time() - t0
                lr = self.scheduler.get_last_lr()[0]
                logger.info(
                    f"step={self.global_step:7d}  loss={total_loss_acc:.4f}  "
                    f"lr={lr:.2e}  dt={dt:.1f}s"
                )
                t0 = time.time()

            # Evaluation
            if (self.val_loader is not None
                    and self.global_step % self.cfg.eval_every == 0):
                val_loss = self.evaluate()
                if is_main_process():
                    logger.info(f"[eval] step={self.global_step}  "
                                f"val_loss={val_loss:.4f}")
                self.model.train()

            # Checkpoint
            if (self.global_step % self.cfg.save_every == 0
                    and is_main_process()):
                self.checkpointer.save(
                    step=self.global_step,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    extra={"stage": self.cfg.stage},
                )

        # Final save
        if is_main_process():
            self.checkpointer.save(
                step=self.global_step,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                extra={"stage": self.cfg.stage},
            )
        logger.info("Training complete.")

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward(self, batch: dict):
        """Run one forward pass and compute loss."""
        text_tokens = batch["text_tokens"].to(self.device)
        text_mask   = batch.get("text_padding_mask")
        if text_mask is not None:
            text_mask = text_mask.to(self.device)

        audio_codes_0 = None
        audio_codes_1 = None
        if self.cfg.stage >= 2 and "codes_0" in batch:
            audio_codes_0 = batch["codes_0"].to(self.device)    # (B, n_q, T)
            # Transpose to (B, T, n_q) for MoshiLM
            audio_codes_0 = audio_codes_0.transpose(1, 2)
        if self.cfg.stage >= 3 and "codes_1" in batch:
            audio_codes_1 = batch["codes_1"].to(self.device)
            audio_codes_1 = audio_codes_1.transpose(1, 2)

        audio_tokens = []
        if audio_codes_0 is not None:
            audio_tokens.append(audio_codes_0)
        if audio_codes_1 is not None:
            audio_tokens.append(audio_codes_1)

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=self.amp_dtype)
            if self.amp_enabled else torch.no_grad().__class__()
        )
        with amp_ctx:
            out = self.model(
                text_tokens=text_tokens,
                audio_tokens=audio_tokens if audio_tokens else None,
                text_padding_mask=text_mask,
            )
        total_loss = out["total_loss"]
        metrics = {
            "text_loss": out["text_loss"].item(),
            "total_loss": total_loss.item(),
        }
        return total_loss, metrics

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss, n_batches = 0.0, 0
        for batch in self.val_loader:
            _, metrics = self._forward(batch)
            total_loss += metrics["total_loss"]
            n_batches += 1
        return total_loss / max(n_batches, 1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _next_batch(loader_iter: Iterator) -> Optional[dict]:
        try:
            return next(loader_iter)
        except StopIteration:
            return None
