"""
Checkpoint Management
======================
Saves and restores model, optimizer, scheduler, and training state.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Checkpointer:
    """
    Manages training checkpoints.

    Saves:
        {checkpoint_dir}/step_{N}/
            model.pt          – model state dict
            optimizer.pt      – optimizer state dict
            scheduler.pt      – LR scheduler state dict
            training_state.json – step, epoch, loss, config

    On resumption, loads the latest checkpoint automatically.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        keep_last_n: int = 3,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self._saved: list = []

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        extra: Optional[Dict] = None,
    ) -> None:
        ckpt_path = self.checkpoint_dir / f"step_{step:08d}"
        ckpt_path.mkdir(parents=True, exist_ok=True)

        # Model (unwrap DDP if needed)
        raw_model = model.module if hasattr(model, "module") else model
        torch.save(raw_model.state_dict(), ckpt_path / "model.pt")
        torch.save(optimizer.state_dict(), ckpt_path / "optimizer.pt")
        if scheduler is not None:
            torch.save(scheduler.state_dict(), ckpt_path / "scheduler.pt")

        state = {"step": step, **(extra or {})}
        with open(ckpt_path / "training_state.json", "w") as f:
            json.dump(state, f, indent=2)

        self._saved.append(ckpt_path)
        logger.info(f"Saved checkpoint: {ckpt_path}")

        # Prune old checkpoints
        while len(self._saved) > self.keep_last_n:
            old = self._saved.pop(0)
            import shutil
            shutil.rmtree(old, ignore_errors=True)
            logger.info(f"Removed old checkpoint: {old}")

    # ------------------------------------------------------------------
    # Load (latest or specific step)
    # ------------------------------------------------------------------

    def load_latest(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        device: torch.device = torch.device("cpu"),
    ) -> int:
        """Load the latest checkpoint.  Returns the step number (0 if none)."""
        checkpoints = sorted(self.checkpoint_dir.glob("step_*"))
        if not checkpoints:
            return 0
        return self.load(checkpoints[-1], model, optimizer, scheduler, device)

    def load(
        self,
        ckpt_path,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Any = None,
        device: torch.device = torch.device("cpu"),
    ) -> int:
        ckpt_path = Path(ckpt_path)
        logger.info(f"Loading checkpoint: {ckpt_path}")

        raw_model = model.module if hasattr(model, "module") else model
        state_dict = torch.load(ckpt_path / "model.pt", map_location=device)
        raw_model.load_state_dict(state_dict)

        if optimizer is not None and (ckpt_path / "optimizer.pt").exists():
            opt_state = torch.load(ckpt_path / "optimizer.pt", map_location=device)
            optimizer.load_state_dict(opt_state)

        if scheduler is not None and (ckpt_path / "scheduler.pt").exists():
            sched_state = torch.load(ckpt_path / "scheduler.pt",
                                      map_location=device)
            scheduler.load_state_dict(sched_state)

        with open(ckpt_path / "training_state.json") as f:
            state = json.load(f)
        return state.get("step", 0)
