"""Audio I/O and processing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch


def load_audio(
    path: str,
    sample_rate: int = 24_000,
    mono: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Load audio file and resample to target sample rate."""
    import torchaudio
    wav, sr = torchaudio.load(path)
    if sr != sample_rate:
        import torchaudio.functional as F
        wav = F.resample(wav, sr, sample_rate)
    if mono and wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    return wav, sample_rate


def save_audio(
    wav: torch.Tensor,
    path: str,
    sample_rate: int = 24_000,
) -> None:
    """Save audio tensor to file."""
    import torchaudio
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(path, wav.cpu(), sample_rate)


def compute_mel_spectrogram(
    wav: torch.Tensor,
    sample_rate: int = 24_000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> torch.Tensor:
    """Compute log mel-spectrogram."""
    try:
        from torchaudio.transforms import MelSpectrogram
        mel_fn = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        ).to(wav.device)
        mel = mel_fn(wav.squeeze(0) if wav.dim() == 2 else wav)
        return torch.log(mel.clamp(min=1e-5))
    except ImportError:
        raise RuntimeError("torchaudio is required for mel spectrogram computation.")
