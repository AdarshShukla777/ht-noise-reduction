"""
src/dataset.py
──────────────
PyTorch Dataset and DataLoader factory for the Demucs fine-tuning pipeline.

`MusicNoiseDataset`
    Reads a CSV manifest produced by `src/dataset_prep.py`.
    Returns (mixture, sources) pairs where:
        mixture : [2, segment_length]  — noisy stereo audio
        sources : [2, 2, segment_length] — [music_stem, noise_stem] in stereo

`create_dataloaders`
    Convenience factory that wires up train + val DataLoaders from config.yaml.
"""

import os
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
import torch.nn.functional as F  # FIX: must be imported here (was missing in original)
import torchaudio
import yaml
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MusicNoiseDataset(Dataset):
    """
    Two-stem dataset for music + noise separation.

    Each item in the CSV represents a pre-synthesised (mixture, clean) pair.
    The noise stem is derived on-the-fly as: noise = mixture − clean.

    Args:
        csv_path       : path to the manifest CSV (produced by dataset_prep.py)
        sample_rate    : expected sample rate; files are resampled if different
        segment_length : number of samples per training crop.
                         Files longer than this are randomly cropped;
                         shorter ones are zero-padded.
    """

    def __init__(
        self,
        csv_path: str,
        sample_rate: int = 44100,
        segment_length: int = 441000,  # 10 seconds at 44100 Hz
    ):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

        self.data = pd.read_csv(csv_path)
        self.sample_rate = sample_rate
        self.segment_length = segment_length

        duration_sec = segment_length / sample_rate
        print(f"  Loaded {len(self.data):,} samples from {csv_path}")
        print(f"  Training segment: {segment_length:,} samples ({duration_sec:.1f} s)")

    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_stereo(audio: torch.Tensor) -> torch.Tensor:
        """Guarantee output has exactly 2 channels."""
        if audio.shape[0] == 1:
            return audio.repeat(2, 1)   # mono → stereo (duplicate channel)
        if audio.shape[0] > 2:
            return audio[:2]            # keep first two channels
        return audio                    # already stereo

    def _segment(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Random crop to self.segment_length during training;
        zero-pad if audio is shorter.
        """
        L = audio.shape[-1]
        if L > self.segment_length:
            start = torch.randint(0, L - self.segment_length + 1, (1,)).item()
            return audio[:, start: start + self.segment_length]
        elif L < self.segment_length:
            pad = self.segment_length - L
            return F.pad(audio, (0, pad))   # FIX: F imported at module level
        return audio

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.data.iloc[idx]

        # Load files
        mixture, mix_sr = torchaudio.load(row["mixture_path"])
        clean, _       = torchaudio.load(row["clean_path"])

        # Resample if needed
        if mix_sr != self.sample_rate:
            rs = torchaudio.transforms.Resample(mix_sr, self.sample_rate)
            mixture = rs(mixture)
            clean   = rs(clean)

        # Align lengths, then convert to stereo
        min_len = min(mixture.shape[-1], clean.shape[-1])
        mixture = self._ensure_stereo(mixture[:, :min_len])
        clean   = self._ensure_stereo(clean[:, :min_len])

        # Consistent random crop applied to both stems
        L = mixture.shape[-1]
        if L > self.segment_length:
            start = torch.randint(0, L - self.segment_length + 1, (1,)).item()
            mixture = mixture[:, start: start + self.segment_length]
            clean   = clean[:, start: start + self.segment_length]
        elif L < self.segment_length:
            pad = self.segment_length - L
            mixture = F.pad(mixture, (0, pad))
            clean   = F.pad(clean,   (0, pad))

        # Derive noise stem
        noise = mixture - clean

        # Stack into [n_sources=2, channels=2, samples] tensor
        sources = torch.stack([clean, noise], dim=0)

        return mixture.float(), sources.float()


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    config_path: str = "config.yaml",
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders from config.yaml.

    Returns
    -------
    train_loader, val_loader
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg["data"]
    tcfg = cfg["training"]

    train_csv = os.path.join(dcfg["output_dir"], "train", "train.csv")
    val_csv   = os.path.join(dcfg["output_dir"], "val",   "val.csv")

    segment_length = tcfg["segment_length"]
    sample_rate    = dcfg["sample_rate"]
    batch_size     = tcfg["batch_size"]
    num_workers    = tcfg.get("num_workers", 0)
    pin_memory     = tcfg.get("pin_memory", True)

    train_ds = MusicNoiseDataset(train_csv, sample_rate=sample_rate, segment_length=segment_length)
    val_ds   = MusicNoiseDataset(val_csv,   sample_rate=sample_rate, segment_length=segment_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader
