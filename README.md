# Demucs Music Noise Removal — Fine-Tuning Pipeline

Fine-tune [HTDemucs](https://github.com/facebookresearch/demucs) to separate clean music from background noise using a synthetically created dataset derived from the [MUSAN corpus](https://arxiv.org/abs/1510.08484).

The pipeline takes noisy music recordings as input and outputs denoised music stems.

---

## Table of Contents

1. [Repository Structure](#repository-structure)
2. [Environment Setup](#environment-setup)
3. [Step 1 — Download MUSAN](#step-1--download-musan)
4. [Step 2 — Prepare the Dataset](#step-2--prepare-the-dataset)
5. [Step 3 — Train the Model](#step-3--train-the-model)
6. [Step 4 — Run Inference](#step-4--run-inference)
7. [Configuration Reference](#configuration-reference)
8. [Bugs Fixed](#bugs-fixed)
9. [Citation](#citation)

---

## Repository Structure

```
demucs-finetune/
├── config.yaml              ← All hyperparameters & paths — edit this first
├── requirements.txt
├── .gitignore
│
├── scripts/
│   └── download_musan.py    ← Auto-downloads & extracts MUSAN
│
├── src/
│   ├── dataset_prep.py      ← Synthesises mixtures from clean music + noise
│   ├── dataset.py           ← PyTorch Dataset + DataLoader factory
│   ├── model.py             ← HTDemucs model factory + loss functions
│   ├── train.py             ← Training entry point
│   └── inference.py         ← Inference CLI (single file + batch)
│
└── checkpoints/             ← Created automatically during training
    ├── epoch_0001_val0.xxxx.pth
    ├── ...
    └── best_model.pth       ← Best checkpoint (always kept up to date)
```

---

## Environment Setup

### Requirements

- Python 3.10+
- CUDA-capable GPU (strongly recommended for training)
- [conda](https://docs.conda.io/) or pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/demucs-finetune.git
cd demucs-finetune

# 2. Create and activate a virtual environment (conda recommended)
conda create -n demucs-ft python=3.10 -y
conda activate demucs-ft

# 3. Install PyTorch (choose your CUDA version from https://pytorch.org/)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Install audio backend (required by torchaudio on Windows)
conda install -c conda-forge ffmpeg -y
# OR: pip install soundfile

# 5. Install remaining dependencies
pip install -r requirements.txt
```

> **Note for Windows users**: `num_workers > 0` in DataLoaders may cause issues on Windows with
> multiprocessing. The default config sets `num_workers: 0` (main-process loading) which is safe.

---

## Step 1 — Download MUSAN

MUSAN (Snyder et al., 2015) provides the clean music and noise audio used to build the synthetic dataset.

```bash
# Download to the current directory (creates musan/ folder)
python scripts/download_musan.py

# Download to a custom location
python scripts/download_musan.py --output-dir /path/to/data

# Skip SHA-256 verification (not recommended)
python scripts/download_musan.py --skip-verify

# Keep the archive after extraction (saves re-downloading, costs ~11 GB)
python scripts/download_musan.py --keep-archive
```

The script downloads from [OpenSLR resource 17](https://openslr.org/17/) and extracts only
`musan/music/` and `musan/noise/` (speech is not used).

> **Disk space**: ~11 GB for the full archive, ~6 GB after extraction of music + noise only.

---

## Step 2 — Prepare the Dataset

This step synthesises (mixture, clean) audio pairs at random SNRs.

```bash
# Default: use MUSAN music as clean source + MUSAN noise
python src/dataset_prep.py

# Add your own music collection on top of MUSAN music
python src/dataset_prep.py --music-dir "D:/MyMusicCollection"

# Use ONLY your own music (disable MUSAN music)
python src/dataset_prep.py --music-dir "D:/MyMusicCollection" --no-musan-music

# Dry run: validate files without writing anything
python src/dataset_prep.py --dry-run

# Reproducible split (fix random seed)
python src/dataset_prep.py --seed 42
```

**Outputs** (paths set in `config.yaml → data.output_dir`):

```
demucs_dataset/
├── train/
│   ├── mixture/mix_000000.wav … mix_000999.wav
│   ├── clean/clean_000000.wav … clean_000999.wav
│   └── train.csv
└── val/
    ├── mixture/mix_000000.wav … mix_000199.wav
    ├── clean/clean_000000.wav … clean_000199.wav
    └── val.csv
```

**How mixtures are created**:
1. A clean music clip is loaded and trimmed (skipping the first `music_skip_offset` seconds to avoid intros/silence).
2. A noise clip is selected and normalised.
3. The two are mixed at a random SNR in the range `snr_range` (default −5 to +20 dB).
4. Both the mixture and the clean stem are saved.

---

## Step 3 — Train the Model

```bash
# Fresh training from scratch
python src/train.py

# Use a custom config file
python src/train.py --config my_config.yaml

# Resume from the best checkpoint
python src/train.py --resume checkpoints/best_model.pth

# Resume from a specific epoch checkpoint
python src/train.py --resume checkpoints/epoch_0050_val0.1234.pth

# Override epoch count
python src/train.py --epochs 100
```

**Checkpoint naming**: every improvement is saved as
`checkpoints/epoch_{N:04d}_val{loss:.4f}.pth`.
The best model is also always copied to `checkpoints/best_model.pth`.

**Training details**:
- Optimizer: AdamW (lr = 1e-5, weight_decay = 1e-5)
- Scheduler: Cosine Annealing (T_max = epochs, eta_min = 1e-6)
- Gradient clipping: max norm = 1.0
- Augmentation: random volume scaling (prob = 0.3, starts after epoch 5)
- Loss: composite (music L1 + noise L1 + spectral + perceptual + noise suppression)

See [Configuration Reference](#configuration-reference) for all tunable parameters.

---

## Step 4 — Run Inference

```bash
# Basic: clean music only (uses checkpoints/best_model.pth by default)
python src/inference.py --input noisy_song.wav --output cleaned_song.wav

# Save both music and noise stems
python src/inference.py --input noisy_song.wav --output cleaned_song.wav --save-noise

# Use a specific checkpoint
python src/inference.py --input noisy_song.wav --output cleaned_song.wav \
    --model checkpoints/epoch_0199_val0.1100.pth

# Batch mode: process all audio files in a folder
python src/inference.py --input-dir noisy_songs/ --output-dir outputs/

# Batch + save noise stems
python src/inference.py --input-dir noisy_songs/ --output-dir outputs/ --save-noise
```

Inference processes audio in chunks (default: 10 s) so files of any length can be handled
without running out of GPU memory.

**Output metrics** printed for each file:
- `noise_reduction_ratio` — how much of the signal is noise (lower = more noise removed)
- `music_preservation_ratio` — how much of the signal is preserved as music (higher = better)

---

## Configuration Reference

All values live in `config.yaml`. Edit this file to customise any aspect of the pipeline.

### `data`

| Key | Default | Description |
|-----|---------|-------------|
| `musan_dir` | `"musan/"` | Root directory of the extracted MUSAN dataset |
| `use_musan_music` | `true` | Use `musan/music/` as clean audio source |
| `custom_music_dir` | `null` | Optional additional music directory (your own collection) |
| `noise_dir` | `"musan/noise/"` | Noise audio source |
| `output_dir` | `"demucs_dataset/"` | Where to write the synthesised dataset |
| `train_samples` | `1000` | Number of training mixture files to create |
| `val_samples` | `200` | Number of validation mixture files to create |
| `target_duration` | `45.0` | Duration (seconds) of each synthesised file |
| `sample_rate` | `44100` | Audio sample rate (Hz) |
| `snr_range` | `[-5, 20]` | SNR range [min, max] in dB for mixing |
| `music_skip_offset` | `60.0` | Seconds to skip at the start of each clean music file |
| `num_workers_prep` | `4` | Parallel workers for dataset preparation |

### `model`

| Key | Default | Description |
|-----|---------|-------------|
| `sources` | `["music", "noise"]` | Stem names (must be exactly 2) |
| `channels` | `64` | Base channel count in HTDemucs |
| `growth` | `2` | Channel growth factor per layer |
| `nfft` | `4096` | FFT size for the spectral branch |
| `depth` | `4` | Number of encoder/decoder layers |
| `segment` | `10.0` | Processing window (seconds) for HTDemucs |
| `wiener_iters` | `0` | Wiener filter iterations (0 = disabled) |
| `end_iters` | `0` | End iterations (0 = disabled) |
| `samplerate` | `44100` | Must match `data.sample_rate` |

### `training`

| Key | Default | Description |
|-----|---------|-------------|
| `batch_size` | `4` | Training batch size |
| `epochs` | `250` | Total training epochs |
| `learning_rate` | `1e-5` | Initial learning rate (AdamW) |
| `weight_decay` | `1e-5` | AdamW weight decay |
| `lr_min` | `1e-6` | Minimum LR for cosine annealing |
| `grad_clip` | `1.0` | Gradient clipping max norm |
| `segment_length` | `441000` | Training crop length in samples (10 s at 44100 Hz) |
| `augment_prob` | `0.3` | Probability of volume augmentation per batch |
| `augment_after_epoch` | `5` | Only start augmentation after this epoch |
| `num_workers` | `0` | DataLoader workers (0 = safe on Windows) |
| `pin_memory` | `true` | Pin memory for faster GPU transfer |
| `checkpoint_dir` | `"checkpoints/"` | Where to save model checkpoints |

### `loss`

| Key | Default | Description |
|-----|---------|-------------|
| `music_weight` | `2.0` | Weight on L1 loss for the music stem |
| `noise_weight` | `1.0` | Weight on L1 loss for the noise stem |
| `spectral_weight` | `0.3` | Weight on multi-scale STFT loss |
| `perceptual_weight` | `0.2` | Weight on log-mel perceptual loss |
| `noise_suppression_weight` | `0.3` | Weight on noise-bleed penalty |
| `spectral_n_ffts` | `[1024, 2048]` | FFT sizes for multi-scale STFT loss |
| `perceptual_n_mels` | `80` | Mel filter banks for perceptual loss |
| `perceptual_n_fft` | `2048` | FFT size for mel spectrogram |

### `inference`

| Key | Default | Description |
|-----|---------|-------------|
| `default_checkpoint` | `"checkpoints/best_model.pth"` | Default model used by `inference.py` |
| `chunk_size` | `441000` | Chunk size in samples for long-audio processing (10 s) |
| `output_dir` | `"outputs/"` | Default output directory for batch mode |

---

## Bugs Fixed

The following bugs were present in the original notebook/scripts and are corrected in this repo:

| # | File | Bug | Fix |
|---|------|-----|-----|
| 1 | `MusicNoiseDataset.__getitem__` | `F.pad()` called but `torch.nn.functional` not imported in scope — **runtime crash** | Imported `F` at module level in `src/dataset.py` |
| 2 | Notebook Cell 10 | Comment said `"# 45 seconds"` for `SEGMENT_LENGTH = 44100 * 10` which is **10 seconds** | Removed misleading comment; segment duration is now explicit via `config.yaml` |
| 3 | `inference_with_metrics` | `audio_mixture.cpu()` called for metrics computation even after tensor was moved to GPU — **device mismatch** | Audio moved to CPU before all metric computations in `src/inference.py` |
| 4 | `creating_synthetic_data.py` | Stale comment `# Changed from 5 to 15 seconds` on a 60-second offset | Offset now controlled via `config.yaml → data.music_skip_offset`; comment removed |
| 5 | `SpectralLoss.forward` | `torch.stft()` called without `hop_length` — implicitly uses `n_fft // 2` which can cause reproducibility issues in newer PyTorch | Explicit `hop_length = n_fft // 4` added |

---

## Citation

If you use the MUSAN dataset, please cite:

```bibtex
@misc{1510.08484,
  author = {David Snyder and Guoguo Chen and Daniel Povey},
  title  = {{MUSAN}: {A} {M}usic, {S}peech, and {N}oise {C}orpus},
  year   = {2015},
  eprint = {1510.08484},
  note   = {arXiv:1510.08484v1}
}
```

HTDemucs model architecture:

```bibtex
@inproceedings{rouard2022hybrid,
  title     = {Hybrid Transformers for Music Source Separation},
  author    = {Rouard, Simon and Massa, Francisco and D{\'e}fossez, Alexandre},
  booktitle = {ICASSP 2023},
  year      = {2022}
}
```
