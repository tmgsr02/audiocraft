"""
Text Dataset for Stage-1 Pre-training (Helium LM)
==================================================
Provides token sequences from large text corpora for standard language model
pre-training (Stage 1 of the Moshi pipeline).

Supported input formats
-----------------------
1. Pre-tokenised binary shards (`.bin` files of uint16/int32 token ids),
   following the nanoGPT / llama.c convention.
2. Raw text files (`.txt` or `.jsonl`) tokenised on-the-fly using a
   SentencePiece model.

The dataset returns fixed-length chunks of token IDs suitable for next-token
prediction.  Chunks are drawn from a random position in each shard for each
epoch, approximating infinite i.i.d. sampling when shards >> batch size.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TextDatasetConfig:
    # List of directories / files containing tokenised shards or raw text.
    data_paths: List[str] = field(default_factory=list)

    # SentencePiece model path (only needed when tokenising raw text on-the-fly)
    tokenizer_path: Optional[str] = None

    # Sequence length returned per sample (in tokens).
    seq_len: int = 2048

    # Data type of stored token ids.
    token_dtype: str = "uint16"   # uint16 fits vocab up to 65535; use int32 for larger

    # Vocabulary size (for validation / clipping)
    vocab_size: int = 32_000

    # Padding / special token IDs
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    # Shard format: "bin" (pre-tokenised numpy binary) or "jsonl" / "txt"
    format: str = "bin"

    # Number of DataLoader workers
    num_workers: int = 4

    # Infinite streaming mode (IterableDataset) vs. indexed map-style
    streaming: bool = True


# ---------------------------------------------------------------------------
# Binary-shard dataset (fastest, recommended for large-scale training)
# ---------------------------------------------------------------------------

class BinaryShardDataset(IterableDataset):
    """
    Streams randomly-sampled chunks from pre-tokenised `.bin` shards.

    Each shard file is a contiguous array of `token_dtype` token IDs.
    Chunks of `seq_len` tokens are drawn at random positions.

    Pre-processing shards
    ---------------------
    Use `scripts/tokenise_text.py` to convert raw text into binary shards:

        python scripts/tokenise_text.py \
            --input /data/raw_text/ \
            --output /data/tokens/ \
            --tokenizer model.spm \
            --shard_size 100000000
    """

    def __init__(self, cfg: TextDatasetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.shard_files: List[Path] = []
        for p in cfg.data_paths:
            path = Path(p)
            if path.is_file() and path.suffix == ".bin":
                self.shard_files.append(path)
            elif path.is_dir():
                self.shard_files.extend(sorted(path.glob("*.bin")))
        if not self.shard_files:
            raise ValueError(f"No .bin shard files found in: {cfg.data_paths}")

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        shards = self.shard_files
        if worker_info is not None:
            # Split shards across workers
            per_worker = max(1, len(shards) // worker_info.num_workers)
            start = worker_info.id * per_worker
            end = start + per_worker if worker_info.id < worker_info.num_workers - 1 \
                else len(shards)
            shards = shards[start:end]

        rng = random.Random()
        while True:
            random.shuffle(shards)
            for shard_path in shards:
                try:
                    data = np.memmap(str(shard_path), dtype=self.cfg.token_dtype,
                                     mode="r")
                except Exception:
                    continue
                T = len(data)
                seq_len = self.cfg.seq_len + 1   # +1 for target shift
                if T < seq_len:
                    continue
                # Random starting position
                start = rng.randint(0, T - seq_len)
                chunk = torch.from_numpy(
                    data[start: start + seq_len].astype(np.int64)
                )
                yield {
                    "input_ids": chunk[:-1],   # (seq_len,)
                    "labels":    chunk[1:],    # (seq_len,) next-token targets
                }


# ---------------------------------------------------------------------------
# JSONL dataset (for smaller datasets or on-the-fly tokenisation)
# ---------------------------------------------------------------------------

class JsonlTextDataset(Dataset):
    """
    Reads text from `.jsonl` files (one JSON object per line with a "text"
    field) and tokenises on-the-fly using a SentencePiece model.
    """

    def __init__(self, cfg: TextDatasetConfig) -> None:
        self.cfg = cfg
        self.samples: List[str] = []
        for p in cfg.data_paths:
            path = Path(p)
            if path.suffix == ".jsonl":
                with open(path) as f:
                    for line in f:
                        obj = json.loads(line)
                        text = obj.get("text", "")
                        if text:
                            self.samples.append(text)
            elif path.suffix == ".txt":
                with open(path) as f:
                    self.samples.append(f.read())

        if cfg.tokenizer_path:
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(cfg.tokenizer_path)
        else:
            self.sp = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        text = self.samples[idx]
        if self.sp is not None:
            ids = self.sp.encode(text)
        else:
            # Fallback: character-level (for testing only)
            ids = [ord(c) % self.cfg.vocab_size for c in text]

        ids = [self.cfg.bos_id] + ids + [self.cfg.eos_id]
        ids = ids[: self.cfg.seq_len + 1]
        # Pad if needed
        if len(ids) < self.cfg.seq_len + 1:
            ids += [self.cfg.pad_id] * (self.cfg.seq_len + 1 - len(ids))

        chunk = torch.tensor(ids, dtype=torch.long)
        return {
            "input_ids": chunk[:-1],
            "labels":    chunk[1:],
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class TextDataset:
    """
    Factory that returns the appropriate Dataset subclass based on config.

    Usage::

        cfg = TextDatasetConfig(
            data_paths=["/data/tokens/"],
            seq_len=2048,
            format="bin",
        )
        dataset = TextDataset(cfg)
    """

    def __new__(cls, cfg: TextDatasetConfig):
        if cfg.format == "bin":
            return BinaryShardDataset(cfg)
        elif cfg.format in ("jsonl", "txt"):
            return JsonlTextDataset(cfg)
        else:
            raise ValueError(f"Unknown text dataset format: {cfg.format}")
