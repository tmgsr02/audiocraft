"""
Audio Dataset for Moshi Pre-training
=====================================
Loads raw audio files, resamples to 24 kHz, slices into fixed-length segments,
and optionally encodes them to Mimi RVQ codes on-the-fly (or loads pre-computed
codes from disk).

Dataset format
--------------
The dataset expects a manifest JSON file with one entry per audio file:

    {"path": "/data/speech/en_000.wav", "duration": 12.3}
    {"path": "/data/speech/en_001.flac", "duration": 8.7}
    ...

For Stage-2 / Stage-3 training, both the raw waveform (for Mimi) and the
pre-tokenized codes can be returned.

Stage mapping
-------------
- Stage 1 (text only): this dataset is NOT used.
- Stage 2 (single stream): returns single-speaker audio segments.
- Stage 3 (dual stream): returns paired (Moshi voice, user voice) segments,
  interleaved from the same or different speakers (see InterleavedDataset).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AudioDatasetConfig:
    # Paths to manifest file(s)
    manifest_paths: List[str] = field(default_factory=list)

    # Audio parameters
    sample_rate: int = 24_000
    channels: int = 1

    # Segment parameters
    segment_duration: float = 10.0      # seconds
    min_segment_duration: float = 1.0   # shorter segments are skipped

    # Codec parameters (for on-the-fly tokenisation)
    n_codebooks: int = 8
    frame_rate: float = 12.5            # Mimi frame rate (Hz)

    # If True, return raw waveform; if False, return pre-computed codes.
    return_waveform: bool = True

    # Path to a pre-computed codes directory (npz files mirroring manifest)
    codes_dir: Optional[str] = None

    # Data augmentation
    random_crop: bool = True
    pad_to_segment: bool = True         # pad short files rather than skipping

    # Number of workers for DataLoader
    num_workers: int = 4


# ---------------------------------------------------------------------------
# Manifest entry
# ---------------------------------------------------------------------------

@dataclass
class ManifestEntry:
    path: str
    duration: float


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AudioDataset(Dataset):
    """
    Audio dataset returning fixed-length waveform segments (or code segments).

    Each item is a dict:
        waveform:  (C, L)         raw waveform (if return_waveform=True)
        codes:     (n_q, T)       pre-computed Mimi codes (if codes available)
        path:      str            source file path
        offset:    float          start offset in seconds
    """

    def __init__(self, cfg: AudioDatasetConfig) -> None:
        self.cfg = cfg
        self.entries: List[ManifestEntry] = []
        self._load_manifests()
        self._seg_len = int(cfg.segment_duration * cfg.sample_rate)
        self._min_len = int(cfg.min_segment_duration * cfg.sample_rate)
        self._frame_len = int(cfg.segment_duration * cfg.frame_rate)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _load_manifests(self) -> None:
        for manifest_path in self.cfg.manifest_paths:
            with open(manifest_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    dur = entry.get("duration", 0.0)
                    if dur < self.cfg.min_segment_duration:
                        continue
                    self.entries.append(
                        ManifestEntry(path=entry["path"], duration=dur)
                    )

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        item: dict = {"path": entry.path, "offset": 0.0}

        if self.cfg.return_waveform:
            waveform = self._load_audio(entry)
            item["waveform"] = waveform

        if self.cfg.codes_dir is not None:
            codes = self._load_codes(entry)
            if codes is not None:
                item["codes"] = codes

        return item

    # ------------------------------------------------------------------
    # Audio loading
    # ------------------------------------------------------------------

    def _load_audio(self, entry: ManifestEntry) -> torch.Tensor:
        """Load, resample, and crop audio to segment_duration."""
        try:
            import torchaudio
            waveform, sr = torchaudio.load(entry.path)
        except Exception as e:
            # Return silence on load failure (avoids crashing a training run)
            return torch.zeros(self.cfg.channels, self._seg_len)

        # Resample
        if sr != self.cfg.sample_rate:
            import torchaudio.functional as TAF
            waveform = TAF.resample(waveform, sr, self.cfg.sample_rate)

        # Mix down to mono if needed
        if self.cfg.channels == 1 and waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        elif self.cfg.channels > 1 and waveform.shape[0] == 1:
            waveform = waveform.expand(self.cfg.channels, -1)

        # Random crop or pad
        L = waveform.shape[-1]
        if L >= self._seg_len:
            if self.cfg.random_crop:
                start = random.randint(0, L - self._seg_len)
            else:
                start = 0
            waveform = waveform[:, start: start + self._seg_len]
        elif self.cfg.pad_to_segment:
            waveform = F.pad(waveform, (0, self._seg_len - L))
        # else: return as-is (variable length; use a collate_fn that pads)

        return waveform

    # ------------------------------------------------------------------
    # Code loading (pre-tokenised)
    # ------------------------------------------------------------------

    def _load_codes(self, entry: ManifestEntry) -> Optional[torch.Tensor]:
        """Load pre-computed Mimi codes from disk."""
        import numpy as np
        codes_path = Path(self.cfg.codes_dir) / (
            Path(entry.path).stem + ".npy"
        )
        if not codes_path.exists():
            return None
        codes = torch.from_numpy(np.load(str(codes_path))).long()
        # codes expected shape: (n_q, T_total)
        T = codes.shape[1]
        if T >= self._frame_len:
            if self.cfg.random_crop:
                start = random.randint(0, T - self._frame_len)
            else:
                start = 0
            codes = codes[:, start: start + self._frame_len]
        else:
            pad = torch.zeros(codes.shape[0], self._frame_len - T,
                              dtype=codes.dtype)
            codes = torch.cat([codes, pad], dim=1)
        return codes


# ---------------------------------------------------------------------------
# Collation helper
# ---------------------------------------------------------------------------

def audio_collate_fn(batch: List[dict]) -> dict:
    """Default collate_fn for AudioDataset."""
    out: dict = {}
    if "waveform" in batch[0]:
        out["waveform"] = torch.stack([item["waveform"] for item in batch])
    if "codes" in batch[0]:
        out["codes"] = torch.stack([item["codes"] for item in batch])
    out["paths"] = [item["path"] for item in batch]
    return out
