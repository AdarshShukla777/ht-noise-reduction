#!/usr/bin/env python3
"""
src/inference.py
────────────────
Run a fine-tuned HTDemucs model on noisy audio to separate music from noise.

Processes audio in chunks to handle files of any length without running
out of GPU memory.

Usage examples
──────────────
    # Basic: clean music only
    python src/inference.py --input noisy.wav --output cleaned.wav

    # Save both music and noise stems
    python src/inference.py --input noisy.wav --output cleaned.wav --save-noise

    # Specify a specific checkpoint (default: checkpoints/best_model.pth)
    python src/inference.py --input noisy.wav --output cleaned.wav \\
        --model checkpoints/epoch_0199_val0.1234.pth

    # Batch mode: process all WAVs in a directory
    python src/inference.py --input-dir noisy_songs/ --output-dir outputs/

    # Batch with noise stems saved
    python src/inference.py --input-dir noisy_songs/ --output-dir outputs/ --save-noise
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.model import create_2stem_demucs_model


# ---------------------------------------------------------------------------
# Core inference function
# ---------------------------------------------------------------------------

def run_inference(
    model: torch.nn.Module,
    audio: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """
    Separate music and noise from a mixed audio tensor.

    Processes audio in non-overlapping chunks to handle files of any length.
    Bug fix: metrics are computed after moving audio to CPU, avoiding the
    device mismatch present in the original code.

    Parameters
    ----------
    model      : fine-tuned HTDemucs model (on `device`)
    audio      : input waveform — shape [channels, samples] or [1, channels, samples]
    device     : torch.device
    chunk_size : number of samples per chunk (controls peak GPU memory)

    Returns
    -------
    clean_music     : [C, T] — music stem
    extracted_noise : [C, T] — noise stem
    metrics         : dict with noise_reduction_ratio and music_preservation_ratio
    """
    model.eval()

    with torch.no_grad():
        # Ensure batch dimension: [1, C, T]
        if audio.dim() == 2:
            audio = audio.unsqueeze(0)

        _, _, total_length = audio.shape

        if total_length <= chunk_size:
            # ---- Short audio: process in one shot ----
            out = model(audio.to(device))   # [1, 2, C, T]
            clean_music      = out[:, 0].cpu()
            extracted_noise  = out[:, 1].cpu()
        else:
            # ---- Long audio: chunked processing ----
            music_chunks: list = []
            noise_chunks: list = []

            for start in range(0, total_length, chunk_size):
                end   = min(start + chunk_size, total_length)
                chunk = audio[:, :, start:end]              # [1, C, chunk]

                actual_len = chunk.shape[-1]
                if actual_len < chunk_size:
                    pad = chunk_size - actual_len
                    chunk = F.pad(chunk, (0, pad))

                out = model(chunk.to(device))               # [1, 2, C, chunk_size]

                # Trim padding from output before collecting
                music_chunks.append(out[:, 0, :, :actual_len].cpu())
                noise_chunks.append(out[:, 1, :, :actual_len].cpu())

            clean_music     = torch.cat(music_chunks,     dim=-1)   # [1, C, T]
            extracted_noise = torch.cat(noise_chunks,     dim=-1)   # [1, C, T]

        # ---- Quality metrics (all on CPU to avoid device mismatch) ----
        audio_cpu = audio.cpu()    # FIX: ensure comparison tensor is on CPU
        noise_ratio = (
            torch.mean(torch.abs(extracted_noise)) /
            (torch.mean(torch.abs(audio_cpu)) + 1e-8)
        )
        music_ratio = (
            torch.mean(torch.abs(clean_music)) /
            (torch.mean(torch.abs(audio_cpu)) + 1e-8)
        )

        metrics = {
            "noise_reduction_ratio":  noise_ratio.item(),
            "music_preservation_ratio": music_ratio.item(),
        }

    # Remove batch dimension for output: [C, T]
    return clean_music.squeeze(0), extracted_noise.squeeze(0), metrics


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, cfg: dict, device: torch.device) -> torch.nn.Module:
    """Load an HTDemucs model from a checkpoint file."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Run `python src/train.py` first, or pass --model <path>."
        )

    model = create_2stem_demucs_model(cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  ✔  Loaded checkpoint: {checkpoint_path}")
    return model


def prepare_audio(audio_path: str, target_sr: int) -> Tuple[torch.Tensor, int]:
    """
    Load a WAV/MP3/FLAC file, resample to target_sr, and convert to stereo.
    Returns (audio [2, T], sample_rate).
    """
    audio, sr = torchaudio.load(audio_path)

    if sr != target_sr:
        audio = torchaudio.transforms.Resample(sr, target_sr)(audio)
        sr = target_sr

    # Stereo conversion
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2]

    return audio, sr


def process_one_file(
    audio_path: str,
    output_music_path: str,
    output_noise_path: Optional[str],
    model: torch.nn.Module,
    device: torch.device,
    sample_rate: int,
    chunk_size: int,
) -> None:
    """Denoise a single file and save output(s)."""
    print(f"\n  Input : {audio_path}")

    audio, sr = prepare_audio(audio_path, sample_rate)
    clean_music, noise, metrics = run_inference(model, audio, device, chunk_size)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_music_path)), exist_ok=True)

    torchaudio.save(output_music_path, clean_music, sr)
    print(f"  Music → {output_music_path}")

    if output_noise_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_noise_path)), exist_ok=True)
        torchaudio.save(output_noise_path, noise, sr)
        print(f"  Noise → {output_noise_path}")

    print(
        f"  Metrics: noise_reduction={metrics['noise_reduction_ratio']:.3f}  "
        f"music_preservation={metrics['music_preservation_ratio']:.3f}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HTDemucs inference to remove noise from music.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input (single file or directory)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--input", metavar="FILE",
        help="Path to a single noisy audio file.",
    )
    src_group.add_argument(
        "--input-dir", metavar="DIR",
        help="Directory of noisy audio files (batch mode).",
    )

    # Output
    parser.add_argument(
        "--output", metavar="FILE", default=None,
        help="Output path for cleaned audio (single-file mode).",
    )
    parser.add_argument(
        "--output-dir", metavar="DIR", default=None,
        help="Output directory for batch mode (default: from config.yaml).",
    )

    # Noise stem
    parser.add_argument(
        "--save-noise", action="store_true", default=False,
        help="Also save the extracted noise stem alongside the cleaned audio.",
    )

    # Model selection
    parser.add_argument(
        "--model", metavar="CHECKPOINT", default=None,
        help=(
            "Path to a .pth checkpoint to use. "
            "Defaults to inference.default_checkpoint in config.yaml "
            "(checkpoints/best_model.pth)."
        ),
    )

    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml.",
    )

    return parser.parse_args()


AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def main() -> None:
    args = parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    icfg = cfg["inference"]
    dcfg = cfg["data"]

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample_rate = dcfg["sample_rate"]
    chunk_size  = icfg["chunk_size"]
    ckpt_path   = args.model or icfg["default_checkpoint"]
    output_dir  = args.output_dir or icfg["output_dir"]

    print(f"Device     : {device}")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Chunk size : {chunk_size} samples ({chunk_size/sample_rate:.1f} s)")

    model = load_model(ckpt_path, cfg, device)

    # ------------------------------------------------------------------ #
    # Single-file mode                                                    #
    # ------------------------------------------------------------------ #
    if args.input:
        input_path = args.input
        stem = Path(input_path).stem

        if args.output:
            out_music = args.output
        else:
            os.makedirs(output_dir, exist_ok=True)
            out_music = os.path.join(output_dir, f"{stem}_cleaned.wav")

        out_noise = None
        if args.save_noise:
            noise_dir = os.path.dirname(out_music)
            out_noise = os.path.join(noise_dir, f"{stem}_noise.wav")

        process_one_file(
            audio_path=input_path,
            output_music_path=out_music,
            output_noise_path=out_noise,
            model=model,
            device=device,
            sample_rate=sample_rate,
            chunk_size=chunk_size,
        )

    # ------------------------------------------------------------------ #
    # Batch mode                                                          #
    # ------------------------------------------------------------------ #
    else:
        input_dir = args.input_dir
        os.makedirs(output_dir, exist_ok=True)

        audio_files = [
            p for p in Path(input_dir).rglob("*")
            if p.suffix.lower() in AUDIO_EXTENSIONS
        ]

        if not audio_files:
            print(f"No audio files found in: {input_dir}", file=sys.stderr)
            sys.exit(1)

        print(f"\nBatch mode: {len(audio_files)} files in {input_dir}")

        for i, audio_file in enumerate(audio_files, 1):
            stem      = audio_file.stem
            out_music = os.path.join(output_dir, f"{stem}_cleaned.wav")
            out_noise = os.path.join(output_dir, f"{stem}_noise.wav") if args.save_noise else None

            print(f"\n[{i}/{len(audio_files)}]", end="")
            try:
                process_one_file(
                    audio_path=str(audio_file),
                    output_music_path=out_music,
                    output_noise_path=out_noise,
                    model=model,
                    device=device,
                    sample_rate=sample_rate,
                    chunk_size=chunk_size,
                )
            except Exception as e:
                print(f"  ✖  Failed: {e}")

    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
