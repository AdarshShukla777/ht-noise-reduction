"""
src/model.py
────────────
HTDemucs 2-stem model factory and all loss function classes for the
music noise-removal fine-tuning pipeline.

Classes
───────
    SpectralLoss          — multi-scale STFT magnitude loss
    PerceptualLoss        — log-mel spectrogram loss
    OptimizedDemucsLoss   — weighted composite of the above

Functions
─────────
    create_2stem_demucs_model(cfg)  — build HTDemucs from config dict
    build_loss(cfg)                 — build OptimizedDemucsLoss from config dict
"""

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Dict, List

from demucs.htdemucs import HTDemucs


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def create_2stem_demucs_model(cfg: dict = None, config_path: str = "config.yaml") -> HTDemucs:
    """
    Build an HTDemucs 2-stem model (music + noise) from a config dict or file.

    Parameters
    ----------
    cfg         : pre-loaded config dict (optional — overrides config_path).
    config_path : path to config.yaml used when cfg is None.

    Returns
    -------
    model : HTDemucs
    """
    if cfg is None:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    mcfg = cfg["model"]
    model = HTDemucs(
        sources=mcfg["sources"],
        channels=mcfg["channels"],
        growth=mcfg["growth"],
        nfft=mcfg["nfft"],
        wiener_iters=mcfg["wiener_iters"],
        end_iters=mcfg["end_iters"],
        depth=mcfg["depth"],
        segment=float(mcfg["segment"]),
        samplerate=mcfg["samplerate"],
    )
    return model


# ---------------------------------------------------------------------------
# Loss components
# ---------------------------------------------------------------------------

class SpectralLoss(nn.Module):
    """
    Multi-scale STFT magnitude loss (L1 on magnitude spectrograms).

    Parameters
    ----------
    n_ffts : list of FFT sizes to compute the STFT at.
             Using multiple resolutions captures both fine and coarse structure.
    """

    def __init__(self, n_ffts: List[int] = None):
        super().__init__()
        self.n_ffts = n_ffts if n_ffts is not None else [1024, 2048]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=pred.device)
        for n_fft in self.n_ffts:
            hop = n_fft // 4  # standard hop length avoids STFT edge artefacts
            # Flatten to (batch*channels, time) for torch.stft
            p = pred.reshape(-1, pred.size(-1))
            t = target.reshape(-1, target.size(-1))
            P = torch.stft(p, n_fft=n_fft, hop_length=hop, return_complex=True)
            T = torch.stft(t, n_fft=n_fft, hop_length=hop, return_complex=True)
            total = total + F.l1_loss(torch.abs(P), torch.abs(T))
        return total / len(self.n_ffts)


class PerceptualLoss(nn.Module):
    """
    Log-mel spectrogram loss (L1 on log-mel spectrograms).
    Designed to penalise audible perceptual differences rather than raw waveform errors.

    Parameters
    ----------
    sample_rate : sample rate of the audio (must match model/data config).
    n_mels      : number of mel filter banks.
    n_fft       : FFT size for the mel transform.
    """

    def __init__(self, sample_rate: int = 44100, n_mels: int = 80, n_fft: int = 2048):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Move mel transform to the same device as inputs
        mel = self.mel.to(pred.device)
        pred_mel   = torch.log(mel(pred)   + 1e-8)
        target_mel = torch.log(mel(target) + 1e-8)
        return F.l1_loss(pred_mel, target_mel)


class OptimizedDemucsLoss(nn.Module):
    """
    Composite loss for 2-stem (music + noise) denoising.

    Components
    ──────────
    1. music_l1    — L1 waveform loss on the music stem  (highest weight)
    2. noise_l1    — L1 waveform loss on the noise stem
    3. spectral    — multi-scale STFT magnitude loss on music
    4. perceptual  — log-mel loss on music (perceptual quality)
    5. noise_supp  — penalises noise bleeding into the music stem

    All weights are controlled via config.yaml → loss section.
    """

    def __init__(
        self,
        music_weight: float            = 2.0,
        noise_weight: float            = 1.0,
        spectral_weight: float         = 0.3,
        perceptual_weight: float       = 0.2,
        noise_suppression_weight: float = 0.3,
        spectral_n_ffts: List[int]     = None,
        perceptual_n_mels: int         = 80,
        perceptual_n_fft: int          = 2048,
        sample_rate: int               = 44100,
    ):
        super().__init__()
        self.music_weight            = music_weight
        self.noise_weight            = noise_weight
        self.spectral_weight         = spectral_weight
        self.perceptual_weight       = perceptual_weight
        self.noise_suppression_weight = noise_suppression_weight

        self.l1       = nn.L1Loss()
        self.spectral  = SpectralLoss(n_ffts=spectral_n_ffts or [1024, 2048])
        self.perceptual = PerceptualLoss(
            sample_rate=sample_rate,
            n_mels=perceptual_n_mels,
            n_fft=perceptual_n_fft,
        )

    def forward(
        self,
        estimates: torch.Tensor,  # [B, 2, C, T]
        targets: torch.Tensor,    # [B, 2, C, T]
    ) -> torch.Tensor:
        """
        Args
        ----
        estimates : model output — shape [batch, 2, channels, samples]
                    dim-1 index 0 = music stem, index 1 = noise stem
        targets   : ground truth — same shape
        """
        pred_music   = estimates[:, 0]   # [B, C, T]
        pred_noise   = estimates[:, 1]
        target_music = targets[:, 0]
        target_noise = targets[:, 1]

        music_l1   = self.l1(pred_music, target_music)
        noise_l1   = self.l1(pred_noise, target_noise)
        spectral   = self.spectral(pred_music, target_music)
        perceptual = self.perceptual(pred_music, target_music)

        # Noise suppression: punish noise bleeding into the music stem
        # (mean absolute noise that leaked through)
        noise_bleed = torch.mean(torch.abs(pred_noise - target_noise))
        noise_supp  = music_l1 + 0.1 * noise_bleed

        total = (
            self.music_weight            * music_l1   +
            self.noise_weight            * noise_l1   +
            self.spectral_weight         * spectral   +
            self.perceptual_weight       * perceptual +
            self.noise_suppression_weight * noise_supp
        )
        return total


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_loss(cfg: dict = None, config_path: str = "config.yaml") -> OptimizedDemucsLoss:
    """Construct OptimizedDemucsLoss from config.yaml."""
    if cfg is None:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

    lcfg = cfg["loss"]
    dcfg = cfg["data"]

    return OptimizedDemucsLoss(
        music_weight             = lcfg.get("music_weight", 2.0),
        noise_weight             = lcfg.get("noise_weight", 1.0),
        spectral_weight          = lcfg.get("spectral_weight", 0.3),
        perceptual_weight        = lcfg.get("perceptual_weight", 0.2),
        noise_suppression_weight = lcfg.get("noise_suppression_weight", 0.3),
        spectral_n_ffts          = lcfg.get("spectral_n_ffts", [1024, 2048]),
        perceptual_n_mels        = lcfg.get("perceptual_n_mels", 80),
        perceptual_n_fft         = lcfg.get("perceptual_n_fft", 2048),
        sample_rate              = dcfg.get("sample_rate", 44100),
    )
