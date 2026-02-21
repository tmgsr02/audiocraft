"""
Distributed Training Utilities
================================
Thin wrappers around torch.distributed for multi-GPU / multi-node training.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist


def setup_distributed(
    backend: str = "nccl",
    init_method: str = "env://",
) -> None:
    """
    Initialise the process group.  Reads RANK, LOCAL_RANK, and WORLD_SIZE from
    environment variables (set by torchrun / SLURM).
    """
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size == 1:
        return   # single-process – nothing to set up

    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_rank() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average a tensor across all processes."""
    if get_world_size() == 1:
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor / get_world_size()
