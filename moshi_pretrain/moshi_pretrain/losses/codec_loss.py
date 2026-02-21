"""
Mimi Codec Training Losses
===========================
The Mimi codec is trained with four loss terms (Section 3.1, arXiv:2410.00037):

1. **Reconstruction Loss (L1 in waveform & mel-spectrogram domain)**
   Standard time-domain L1 and multi-scale mel-spectrogram loss.

2. **Adversarial Loss**
   Multi-scale waveform discriminator (MSD) + multi-period discriminator (MPD)
   using hinge loss.  The generator is trained to fool the discriminators while
   the discriminators are trained to distinguish real from reconstructed audio.

3. **Feature Matching Loss**
   L1 distance between intermediate discriminator features of real vs.
   reconstructed audio (improves perceptual quality without extra objectives).

4. **WavLM Distillation Loss**
   The first RVQ codebook's quantised vectors are projected to the WavLM
   hidden-state space and trained to match WavLM-Large layer-6 features.
   This ensures the first codebook captures semantic content.

5. **Commitment Loss**
   Standard RVQ commitment loss (straight-through estimator).

References
----------
- Moshi paper §3.1 and Appendix A
- EnCodec paper (Défossez et al., 2022)
- SoundStream paper (Zeghidour et al., 2021)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CodecLossConfig:
    # Reconstruction
    lambda_recon_time: float = 1.0
    lambda_recon_mel: float = 1.0

    # Adversarial
    lambda_adv_gen: float = 1.0   # generator adversarial weight
    lambda_feat_match: float = 10.0

    # WavLM distillation
    lambda_wavlm: float = 1.0
    wavlm_model_name: str = "microsoft/wavlm-large"
    wavlm_layer: int = 6

    # Commitment
    lambda_commit: float = 1.0

    # Multi-scale mel parameters
    mel_scales: List[int] = field(default_factory=lambda: [64, 128, 256, 512, 1024, 2048])
    mel_n_mels: int = 80
    sample_rate: int = 24_000


# ---------------------------------------------------------------------------
# Discriminators
# ---------------------------------------------------------------------------

class PeriodDiscriminator(nn.Module):
    """Single-period discriminator from MPD."""

    def __init__(self, period: int, kernel_size: int = 5,
                 stride: int = 3) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList()
        in_ch = 1
        for out_ch in [32, 128, 512, 1024, 1024]:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch,
                              (kernel_size, 1), (stride, 1),
                              padding=(kernel_size // 2, 0)),
                    nn.LeakyReLU(0.1),
                )
            )
            in_ch = out_ch
        self.post = nn.Conv2d(in_ch, 1, (3, 1), 1, padding=(1, 0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x: (B, 1, T)
        B, C, T = x.shape
        # Pad to multiple of period
        pad = (self.period - T % self.period) % self.period
        x = F.pad(x, (0, pad))
        x = x.reshape(B, C, -1, self.period).transpose(2, 3)  # (B, 1, period, T//period)
        feats = []
        for conv in self.convs:
            x = conv(x)
            feats.append(x)
        x = self.post(x)
        return x.flatten(1, -1), feats


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: Tuple[int, ...] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(p) for p in periods]
        )

    def forward(self, real: torch.Tensor, fake: torch.Tensor
                ) -> Tuple[List, List, List, List]:
        real_outs, fake_outs, real_feats, fake_feats = [], [], [], []
        for disc in self.discriminators:
            r_out, r_feat = disc(real)
            f_out, f_feat = disc(fake)
            real_outs.append(r_out)
            fake_outs.append(f_out)
            real_feats.append(r_feat)
            fake_feats.append(f_feat)
        return real_outs, fake_outs, real_feats, fake_feats


class ScaleDiscriminator(nn.Module):
    """Single-scale discriminator from MSD."""

    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, 128, 15, 1, padding=7), nn.LeakyReLU(0.1)),
            nn.Sequential(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20), nn.LeakyReLU(0.1)),
            nn.Sequential(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20), nn.LeakyReLU(0.1)),
            nn.Sequential(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20), nn.LeakyReLU(0.1)),
            nn.Sequential(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20), nn.LeakyReLU(0.1)),
            nn.Sequential(nn.Conv1d(1024, 1024, 5, 1, padding=2), nn.LeakyReLU(0.1)),
        ])
        self.post = nn.Conv1d(1024, 1, 3, 1, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        feats = []
        for conv in self.convs:
            x = conv(x)
            feats.append(x)
        return self.post(x), feats


class MultiScaleDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([ScaleDiscriminator() for _ in range(3)])
        self.pooling = nn.ModuleList([
            nn.Identity(),
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(8, 4, padding=4),
        ])

    def forward(self, real: torch.Tensor, fake: torch.Tensor
                ) -> Tuple[List, List, List, List]:
        real_outs, fake_outs, real_feats, fake_feats = [], [], [], []
        for pool, disc in zip(self.pooling, self.discriminators):
            r_out, r_feat = disc(pool(real))
            f_out, f_feat = disc(pool(fake))
            real_outs.append(r_out)
            fake_outs.append(f_out)
            real_feats.append(r_feat)
            fake_feats.append(f_feat)
        return real_outs, fake_outs, real_feats, fake_feats


# ---------------------------------------------------------------------------
# Mel-spectrogram reconstruction loss
# ---------------------------------------------------------------------------

class MelSpectrogramLoss(nn.Module):
    """
    Multi-scale mel-spectrogram L1 loss.
    For each FFT size, computes mel-spectrograms of real and reconstructed
    audio and returns the mean L1 distance (in log domain).
    """

    def __init__(self, cfg: CodecLossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        try:
            from torchaudio.transforms import MelSpectrogram
            self.transforms = nn.ModuleList([
                MelSpectrogram(
                    sample_rate=cfg.sample_rate,
                    n_fft=n_fft,
                    hop_length=n_fft // 4,
                    n_mels=cfg.mel_n_mels,
                )
                for n_fft in cfg.mel_scales
            ])
            self._has_torchaudio = True
        except ImportError:
            self._has_torchaudio = False

    def forward(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        if not self._has_torchaudio:
            return torch.tensor(0.0, device=real.device)
        loss = torch.tensor(0.0, device=real.device)
        for transform in self.transforms:
            transform = transform.to(real.device)
            real_mel = torch.log(transform(real.squeeze(1)).clamp(min=1e-5))
            fake_mel = torch.log(transform(fake.squeeze(1)).clamp(min=1e-5))
            loss = loss + F.l1_loss(fake_mel, real_mel)
        return loss / len(self.transforms)


# ---------------------------------------------------------------------------
# Full Codec Loss
# ---------------------------------------------------------------------------

class MimiCodecLoss(nn.Module):
    """
    Combined loss for training the Mimi codec.

    Provides separate generator and discriminator losses:
        generator_loss()     – for updating encoder + decoder + quantizer
        discriminator_loss() – for updating MSD + MPD discriminators
    """

    def __init__(self, cfg: Optional[CodecLossConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = CodecLossConfig()
        self.cfg = cfg

        # Discriminators (separate optimiser)
        self.mpd = MultiPeriodDiscriminator()
        self.msd = MultiScaleDiscriminator()

        # Mel loss
        self.mel_loss = MelSpectrogramLoss(cfg)

        # WavLM model for distillation (loaded lazily)
        self._wavlm = None

    # ------------------------------------------------------------------
    # Discriminator loss
    # ------------------------------------------------------------------

    def discriminator_loss(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
    ) -> torch.Tensor:
        """Hinge discriminator loss (real → +1, fake → -1)."""
        loss = torch.tensor(0.0, device=real.device)
        for disc_fn in (self.mpd, self.msd):
            r_outs, f_outs, _, _ = disc_fn(real.detach(), fake.detach())
            for r, f in zip(r_outs, f_outs):
                loss = loss + (F.relu(1.0 - r) + F.relu(1.0 + f)).mean()
        return loss

    # ------------------------------------------------------------------
    # Generator loss
    # ------------------------------------------------------------------

    def generator_loss(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        commit_loss: torch.Tensor,
        semantic_z: Optional[torch.Tensor] = None,
        wavlm_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            real:           (B, C, L) ground-truth waveform
            fake:           (B, C, L) reconstructed waveform
            commit_loss:    RVQ commitment loss
            semantic_z:     (B, T, wavlm_dim) first-codebook semantic projection
            wavlm_targets:  (B, T, wavlm_dim) WavLM features (pre-computed)
        Returns:
            total_loss:  scalar
            components:  dict of individual loss scalars (for logging)
        """
        components: dict = {}

        # Time-domain L1
        l_recon = F.l1_loss(fake, real) * self.cfg.lambda_recon_time
        components["recon_time"] = l_recon.item()

        # Multi-scale mel
        l_mel = self.mel_loss(real, fake) * self.cfg.lambda_recon_mel
        components["recon_mel"] = l_mel.item()

        # Adversarial generator loss (hinge: fool discriminators → logits → +1)
        l_adv = torch.tensor(0.0, device=real.device)
        l_feat = torch.tensor(0.0, device=real.device)
        for disc_fn in (self.mpd, self.msd):
            r_outs, f_outs, r_feats, f_feats = disc_fn(real, fake)
            for f_out in f_outs:
                l_adv = l_adv + (-f_out).mean()
            # Feature matching
            for r_f_list, f_f_list in zip(r_feats, f_feats):
                for r_f, f_f in zip(r_f_list, f_f_list):
                    l_feat = l_feat + F.l1_loss(f_f, r_f.detach())
        l_adv = l_adv * self.cfg.lambda_adv_gen
        l_feat = l_feat * self.cfg.lambda_feat_match
        components["adv_gen"] = l_adv.item()
        components["feat_match"] = l_feat.item()

        # Commitment loss
        l_commit = commit_loss * self.cfg.lambda_commit
        components["commit"] = l_commit.item()

        # WavLM distillation loss (paper §3.1: cosine similarity, NOT MSE)
        # Loss = 1 - cosine_similarity(semantic_z, wavlm_targets)
        l_wavlm = torch.tensor(0.0, device=real.device)
        if semantic_z is not None and wavlm_targets is not None:
            # Align temporal dimensions
            T = min(semantic_z.shape[1], wavlm_targets.shape[1])
            cos_sim = F.cosine_similarity(
                semantic_z[:, :T], wavlm_targets[:, :T], dim=-1
            )  # (B, T)
            l_wavlm = (1.0 - cos_sim).mean() * self.cfg.lambda_wavlm
            components["wavlm_distill"] = l_wavlm.item()

        # Note: Mimi does NOT use multi-scale mel loss (paper §3.1 uses only
        # adversarial + feature matching + WavLM distillation).
        # l_mel is retained for optional use but zeroed by setting lambda_recon_mel=0.
        total = l_recon + l_mel + l_adv + l_feat + l_commit + l_wavlm
        components["total"] = total.item()
        return total, components

    # ------------------------------------------------------------------
    # WavLM feature extraction (for distillation targets)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def extract_wavlm_features(
        self,
        audio: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Extract WavLM-Large hidden states for distillation.

        Args:
            audio:  (B, C, L) 24 kHz waveform (will be downsampled to 16 kHz)
        Returns:
            features: (B, T_wavlm, wavlm_dim)
        """
        if self._wavlm is None:
            try:
                from transformers import WavLMModel
                self._wavlm = WavLMModel.from_pretrained(
                    self.cfg.wavlm_model_name
                ).to(device).eval()
            except ImportError:
                raise RuntimeError(
                    "transformers library required for WavLM distillation. "
                    "Install with: pip install transformers"
                )

        # WavLM expects 16 kHz mono audio
        import torchaudio.functional as TAF
        audio_16k = TAF.resample(audio.squeeze(1), 24_000, 16_000)  # (B, L_16k)
        out = self._wavlm(audio_16k.to(device),
                          output_hidden_states=True)
        # Extract features from configured layer
        layer_feat = out.hidden_states[self.cfg.wavlm_layer]   # (B, T, 1024)
        return layer_feat
