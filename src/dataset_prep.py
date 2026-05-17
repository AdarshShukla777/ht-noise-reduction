#!/usr/bin/env python3
"""
src/dataset_prep.py
───────────────────
Synthesises the training/validation dataset by mixing clean music with
background noise at randomised SNRs.

Clean music source  → MUSAN music subset and/or a user-supplied directory
Noise source        → MUSAN noise subset

Audio files are processed in parallel, normalised, mixed at a random SNR,
and saved as stereo WAVs. A CSV manifest is written for each split so the
DataLoader can find the files without scanning the disk at training time.

Usage
─────
    # Default: use musan/music + musan/noise as defined in config.yaml
    python src/dataset_prep.py

    # Override clean-music directory
    python src/dataset_prep.py --music-dir "D:/MyMusic"

    # Dry-run: scan files only, write no audio
    python src/dataset_prep.py --dry-run
"""

import argparse
import csv
import logging
import multiprocessing as mp
import os
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio
import yaml

# Suppress noisy torchaudio warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=UserWarning, message=".*has been deprecated.*")
logging.getLogger("torchaudio").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML configuration from the project root."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# File discovery & validation
# ---------------------------------------------------------------------------

VALID_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def validate_audio_file(filepath: str) -> bool:
    """Return True if the audio file can be loaded without errors."""
    try:
        if os.path.getsize(filepath) < 1024:          # skip suspiciously small files
            return False
        info = torchaudio.info(filepath)
        if info.num_frames == 0 or info.sample_rate == 0:
            return False
        # Extra check for MP3: load a tiny portion
        if filepath.lower().endswith(".mp3"):
            audio, _ = torchaudio.load(filepath, frame_offset=0, num_frames=1024)
            if torch.isnan(audio).any() or torch.isinf(audio).any():
                return False
        return True
    except Exception:
        return False


def get_audio_files(
    directories: Union[str, List[str]],
    num_workers: int = 4,
) -> List[str]:
    """
    Recursively scan directories for audio files and validate each one.
    Uses parallel validation to speed up large collections.
    """
    if isinstance(directories, str):
        directories = [directories]

    audio_files: List[str] = []

    for directory in directories:
        if not os.path.exists(directory):
            print(f"  ⚠  Directory not found, skipping: {directory}", file=sys.stderr)
            continue

        print(f"  Scanning: {directory}")
        candidates = [
            os.path.join(root, file)
            for root, _, files in os.walk(directory)
            for file in files
            if Path(file).suffix.lower() in VALID_EXTENSIONS
        ]
        print(f"  Found {len(candidates):,} audio files — validating …")

        with ProcessPoolExecutor(max_workers=min(num_workers, mp.cpu_count())) as pool:
            results = list(pool.map(validate_audio_file, candidates))

        valid = [f for f, ok in zip(candidates, results) if ok]
        audio_files.extend(valid)
        print(f"  ✔  {len(valid):,}/{len(candidates):,} files are usable")

    return audio_files


# ---------------------------------------------------------------------------
# Audio processing
# ---------------------------------------------------------------------------

def load_and_prepare_audio(
    filepath: str,
    target_sr: int,
    target_duration: float,
    skip_offset: float = 0.0,
) -> Optional[torch.Tensor]:
    """
    Load an audio file, resample, convert to mono, and trim/pad to target_duration.

    For clean music: skip `skip_offset` seconds from the beginning (avoids
    intros/silence).  For noise: start from a random position.

    Returns a [1, target_samples] tensor, or None on failure.
    """
    try:
        audio, sr = torchaudio.load(filepath)
    except Exception:
        return None

    if torch.isnan(audio).any() or torch.isinf(audio).any():
        return None

    # Resample
    if sr != target_sr:
        audio = torchaudio.transforms.Resample(sr, target_sr)(audio)

    # Convert to mono
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)

    target_samples = int(target_duration * target_sr)

    if skip_offset > 0.0:
        # Clean music path: skip leading seconds, then take target window
        offset_samples = int(skip_offset * target_sr)
        required = offset_samples + target_samples

        if audio.shape[1] < required:
            # File too short after offset — try repeating if it has enough content
            if audio.shape[1] < target_samples // 4:
                return None
            repeats = (required // audio.shape[1]) + 1
            audio = audio.repeat(1, repeats)

        audio = audio[:, offset_samples: offset_samples + target_samples]
    else:
        # Noise path: random crop or pad
        if audio.shape[1] < target_samples:
            if audio.shape[1] < target_samples // 4:
                return None
            repeats = (target_samples // audio.shape[1]) + 1
            audio = audio.repeat(1, repeats)

        if audio.shape[1] > target_samples:
            max_start = audio.shape[1] - target_samples
            start = random.randint(0, max_start)
            audio = audio[:, start: start + target_samples]

        audio = audio[:, :target_samples]

    if torch.isnan(audio).any() or torch.isinf(audio).any():
        return None

    return audio


def normalize_audio(audio: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    """Normalise audio to a target RMS level."""
    rms = torch.sqrt(torch.mean(audio ** 2))
    if rms > 1e-8:
        return audio * (target_rms / rms)
    return audio


def create_mixture(clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Mix clean audio and noise at the given SNR (dB), with peak limiting."""
    clean_rms = torch.sqrt(torch.mean(clean ** 2))
    noise_rms = torch.sqrt(torch.mean(noise ** 2))

    if noise_rms < 1e-8:
        return clean

    snr_linear = 10 ** (snr_db / 20.0)
    noise_scale = clean_rms / (noise_rms * snr_linear)
    mixture = clean + noise * noise_scale

    # Peak limiter
    peak = torch.max(torch.abs(mixture))
    if peak > 0.95:
        mixture = mixture * (0.95 / peak)

    return mixture


# ---------------------------------------------------------------------------
# Worker (runs in a subprocess)
# ---------------------------------------------------------------------------

def _process_sample(args: tuple) -> Optional[list]:
    """
    Build one (mixture, clean) pair and write both WAVs to disk.
    Designed to run inside a ProcessPoolExecutor worker.
    """
    (
        sample_idx,
        clean_file,
        noise_file,
        sample_rate,
        target_duration,
        skip_offset,
        snr_range,
        output_dir,
    ) = args

    try:
        clean_audio = load_and_prepare_audio(
            clean_file, sample_rate, target_duration, skip_offset=skip_offset
        )
        noise_audio = load_and_prepare_audio(
            noise_file, sample_rate, target_duration, skip_offset=0.0
        )

        if clean_audio is None or noise_audio is None:
            return None

        clean_audio = normalize_audio(clean_audio, target_rms=0.1)
        snr_db = random.uniform(snr_range[0], snr_range[1])
        mixture = create_mixture(clean_audio, noise_audio, snr_db)

        mix_filename = f"mix_{sample_idx:06d}.wav"
        clean_filename = f"clean_{sample_idx:06d}.wav"

        mix_path = os.path.join(output_dir, "mixture", mix_filename)
        clean_path = os.path.join(output_dir, "clean", clean_filename)

        torchaudio.save(mix_path, mixture, sample_rate)
        torchaudio.save(clean_path, clean_audio, sample_rate)

        return [
            mix_path,
            clean_path,
            round(snr_db, 4),
            os.path.basename(clean_file),
            os.path.basename(noise_file),
        ]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Dataset creation
# ---------------------------------------------------------------------------

def create_dataset(
    clean_files: List[str],
    noise_files: List[str],
    output_dir: str,
    num_samples: int,
    target_duration: float,
    sample_rate: int,
    skip_offset: float,
    snr_range: Tuple[float, float],
    csv_filename: str,
    num_workers: int,
    dry_run: bool = False,
) -> int:
    """Create a single dataset split (train or val)."""
    print(f"  {num_samples} samples | {target_duration}s @ {sample_rate} Hz | "
          f"SNR {snr_range[0]}–{snr_range[1]} dB")
    print(f"  {len(clean_files):,} clean files | {len(noise_files):,} noise files")

    if dry_run:
        print("  [DRY RUN] No files will be written.")
        return 0

    os.makedirs(os.path.join(output_dir, "mixture"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "clean"), exist_ok=True)

    # Distribute noise files evenly when there are fewer than num_samples
    if len(noise_files) < num_samples:
        per_noise = num_samples // len(noise_files)
        remainder = num_samples % len(noise_files)
        noise_dist = []
        for i, nf in enumerate(noise_files):
            noise_dist.extend([nf] * (per_noise + (1 if i < remainder else 0)))
        random.shuffle(noise_dist)
    else:
        noise_dist = None

    process_args = []
    for i in range(num_samples):
        clean_file = random.choice(clean_files)
        noise_file = noise_dist[i] if noise_dist is not None else random.choice(noise_files)
        process_args.append((
            i, clean_file, noise_file,
            sample_rate, target_duration, skip_offset,
            snr_range, output_dir,
        ))

    csv_rows: List[list] = []
    completed = 0

    with ProcessPoolExecutor(max_workers=min(num_workers, mp.cpu_count())) as pool:
        future_map = {pool.submit(_process_sample, a): i for i, a in enumerate(process_args)}
        for future in as_completed(future_map):
            result = future.result()
            if result is not None:
                csv_rows.append(result)
            completed += 1
            if completed % 50 == 0 or completed == num_samples:
                print(f"  Progress: {completed}/{num_samples} "
                      f"({len(csv_rows)} successful)", end="\r")

    print()  # newline

    csv_path = os.path.join(output_dir, csv_filename)
    headers = ["mixture_path", "clean_path", "snr_db", "clean_source", "noise_source"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(csv_rows)

    if csv_rows:
        snr_vals = [r[2] for r in csv_rows]
        print(f"  ✔  {len(csv_rows)}/{num_samples} samples saved "
              f"| SNR avg {np.mean(snr_vals):.1f} dB "
              f"(range {min(snr_vals):.1f}–{max(snr_vals):.1f} dB)")
    else:
        print(f"  ✔  {len(csv_rows)}/{num_samples} samples saved")

    return len(csv_rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesise training/validation mixtures for Demucs fine-tuning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml.",
    )
    parser.add_argument(
        "--music-dir", default=None,
        help=(
            "Override clean music directory. "
            "Stacks with MUSAN music if --use-musan-music is still set in config."
        ),
    )
    parser.add_argument(
        "--no-musan-music", action="store_true", default=False,
        help="Disable MUSAN music source (use only --music-dir).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Scan and validate files only. Write nothing.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"Random seed set to {args.seed}")

    # ------------------------------------------------------------------ #
    # Determine clean music directories                                    #
    # ------------------------------------------------------------------ #
    clean_dirs: List[str] = []

    use_musan = dcfg.get("use_musan_music", True) and not args.no_musan_music
    if use_musan:
        musan_music = os.path.join(dcfg["musan_dir"], "music")
        clean_dirs.append(musan_music)

    custom = args.music_dir or dcfg.get("custom_music_dir")
    if custom:
        clean_dirs.append(custom)

    if not clean_dirs:
        print("✖  No clean music source configured. "
              "Set use_musan_music: true in config.yaml or pass --music-dir.",
              file=sys.stderr)
        sys.exit(1)

    noise_dirs = [dcfg["noise_dir"]]

    # ------------------------------------------------------------------ #
    # Shared parameters                                                   #
    # ------------------------------------------------------------------ #
    sample_rate: int = dcfg["sample_rate"]
    target_duration: float = dcfg["target_duration"]
    skip_offset: float = dcfg.get("music_skip_offset", 0.0)
    snr_range: Tuple[float, float] = tuple(dcfg["snr_range"])  # type: ignore[assignment]
    output_dir: str = dcfg["output_dir"]
    num_workers: int = dcfg.get("num_workers_prep", 4)

    # ------------------------------------------------------------------ #
    # Discover & validate files                                           #
    # ------------------------------------------------------------------ #
    print("\n🎵 Scanning clean music directories:")
    clean_files = get_audio_files(clean_dirs, num_workers)

    print("\n🔊 Scanning noise directories:")
    noise_files = get_audio_files(noise_dirs, num_workers)

    if not clean_files:
        print("✖  No clean music files found.", file=sys.stderr)
        sys.exit(1)
    if not noise_files:
        print("✖  No noise files found.", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Create train split                                                  #
    # ------------------------------------------------------------------ #
    print("\n=== Training Split ===")
    train_success = create_dataset(
        clean_files=clean_files,
        noise_files=noise_files,
        output_dir=os.path.join(output_dir, "train"),
        num_samples=dcfg["train_samples"],
        target_duration=target_duration,
        sample_rate=sample_rate,
        skip_offset=skip_offset,
        snr_range=snr_range,
        csv_filename="train.csv",
        num_workers=num_workers,
        dry_run=args.dry_run,
    )

    # ------------------------------------------------------------------ #
    # Create val split (fixed seed for reproducibility)                  #
    # ------------------------------------------------------------------ #
    print("\n=== Validation Split ===")
    random.seed(42)
    torch.manual_seed(42)

    val_success = create_dataset(
        clean_files=clean_files,
        noise_files=noise_files,
        output_dir=os.path.join(output_dir, "val"),
        num_samples=dcfg["val_samples"],
        target_duration=target_duration,
        sample_rate=sample_rate,
        skip_offset=skip_offset,
        snr_range=snr_range,
        csv_filename="val.csv",
        num_workers=num_workers,
        dry_run=args.dry_run,
    )

    print(f"\n{'='*50}")
    print(f"  Total synthesised:  train={train_success}  val={val_success}")
    print(f"  Manifests written to: {output_dir}")
    if not args.dry_run:
        print(f"\n✅ Dataset ready!  Next step: python src/train.py")


if __name__ == "__main__":
    main()
