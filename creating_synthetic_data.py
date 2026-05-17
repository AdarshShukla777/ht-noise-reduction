import torchaudio
import torch
import random
import os
import csv
import numpy as np
from pathlib import Path
from typing import List, Union
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import logging
from functools import partial

# Suppress audio warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=UserWarning, message=".*has been deprecated.*")
logging.getLogger("torchaudio").setLevel(logging.ERROR)


def validate_audio_file(filepath: str) -> bool:
    """Validate if audio file can be loaded without errors"""
    try:
        # Quick validation - check file size and try to load metadata
        if os.path.getsize(filepath) < 1024:  # Skip very small files
            return False
        
        # Try to load just the metadata first
        info = torchaudio.info(filepath)
        if info.num_frames == 0 or info.sample_rate == 0:
            return False
            
        # For MP3 files, do additional validation
        if filepath.lower().endswith('.mp3'):
            # Try loading a small portion to check for corruption
            audio, _ = torchaudio.load(filepath, frame_offset=0, num_frames=1024)
            if torch.isnan(audio).any() or torch.isinf(audio).any():
                return False
        
        return True
    except Exception:
        return False


def get_audio_files(directories: Union[str, List[str]]) -> List[str]:
    """Get all valid audio files from directories with validation"""
    if isinstance(directories, str):
        directories = [directories]
    
    audio_files = []
    valid_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    
    for directory in directories:
        if not os.path.exists(directory):
            print(f"ERROR: Directory does not exist: {directory}")
            continue
        
        print(f"Scanning directory: {directory}")
        candidate_files = []
        
        for root, _, files in os.walk(directory):
            for file in files:
                if Path(file).suffix.lower() in valid_extensions:
                    filepath = os.path.join(root, file)
                    candidate_files.append(filepath)
        
        print(f"Found {len(candidate_files)} audio files, validating...")
        
        # Validate files in parallel
        with ProcessPoolExecutor(max_workers=min(4, mp.cpu_count())) as executor:
            validation_results = list(executor.map(validate_audio_file, candidate_files))
        
        valid_files = [f for f, valid in zip(candidate_files, validation_results) if valid]
        audio_files.extend(valid_files)
        
        print(f"Validated: {len(valid_files)}/{len(candidate_files)} files are usable")
    
    return audio_files


def load_and_prepare_audio(filepath: str, target_sr: int = 44100, target_duration: float = 45.0, is_clean_music: bool = False) -> torch.Tensor:
    """Load and prepare audio clip with robust error handling"""
    try:
        # Load audio with error handling for corrupted files
        try:
            audio, sr = torchaudio.load(filepath)
        except Exception:
            # Try alternative loading for problematic files
            return None
        
        # Check for invalid audio data
        if torch.isnan(audio).any() or torch.isinf(audio).any():
            return None
        
        # Resample if needed
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            audio = resampler(audio)
        
        # Convert to mono
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        
        target_samples = int(target_duration * target_sr)
        
        if is_clean_music:
            start_offset_samples = int(60.0 * target_sr)  # Changed from 5 to 15 seconds
            required_samples = start_offset_samples + target_samples
            
            if audio.shape[1] < required_samples:
                # Skip files that are too short even after repeating
                if audio.shape[1] < target_samples // 4:  # Must be at least 1/4 of target
                    return None
                repeats = (required_samples // audio.shape[1]) + 1
                audio = audio.repeat(1, repeats)
            
            audio = audio[:, start_offset_samples:start_offset_samples + target_samples]
        else:
            if audio.shape[1] < target_samples:
                # Skip very short files
                if audio.shape[1] < target_samples // 4:
                    return None
                repeats = (target_samples // audio.shape[1]) + 1
                audio = audio.repeat(1, repeats)
            elif audio.shape[1] > target_samples:
                max_start = audio.shape[1] - target_samples
                start_idx = random.randint(0, max_start)
                audio = audio[:, start_idx:start_idx + target_samples]
            
            audio = audio[:, :target_samples]
        
        # Final validation
        if torch.isnan(audio).any() or torch.isinf(audio).any():
            return None
            
        return audio
        
    except Exception:
        return None


def normalize_audio(audio: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    """Normalize audio to target RMS"""
    current_rms = torch.sqrt(torch.mean(audio ** 2))
    if current_rms > 1e-8:
        return audio * (target_rms / current_rms)
    return audio


def create_mixture(clean_audio: torch.Tensor, noise_audio: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Create mixture at specified SNR"""
    clean_rms = torch.sqrt(torch.mean(clean_audio ** 2))
    noise_rms = torch.sqrt(torch.mean(noise_audio ** 2))
    
    if noise_rms < 1e-8:
        return clean_audio
    
    snr_linear = 10 ** (snr_db / 20)
    noise_scale = clean_rms / (noise_rms * snr_linear)
    
    scaled_noise = noise_audio * noise_scale
    mixture = clean_audio + scaled_noise
    
    max_val = torch.max(torch.abs(mixture))
    if max_val > 0.95:
        mixture = mixture * (0.95 / max_val)
    
    return mixture


def process_single_sample(args):
    """Process a single audio sample - for parallel processing"""
    (sample_idx, clean_file, noise_file, sample_rate, target_duration, 
     snr_range, output_dir) = args
    
    try:
        # Load and prepare audio
        clean_audio = load_and_prepare_audio(clean_file, sample_rate, target_duration, is_clean_music=True)
        noise_audio = load_and_prepare_audio(noise_file, sample_rate, target_duration, is_clean_music=False)
        
        if clean_audio is None or noise_audio is None:
            return None
        
        # Normalize and create mixture
        clean_audio = normalize_audio(clean_audio, target_rms=0.1)
        snr_db = random.uniform(snr_range[0], snr_range[1])
        mixture = create_mixture(clean_audio, noise_audio, snr_db)
        
        # Generate filenames
        mix_filename = f"mix_{sample_idx:06d}.wav"
        clean_filename = f"clean_{sample_idx:06d}.wav"
        
        mix_path = os.path.join(output_dir, "mixture", mix_filename)
        clean_path = os.path.join(output_dir, "clean", clean_filename)
        
        # Save audio files
        torchaudio.save(mix_path, mixture, sample_rate)
        torchaudio.save(clean_path, clean_audio, sample_rate)
        
        # Return CSV row data
        return [
            mix_path, clean_path, round(snr_db, 2),
            os.path.basename(clean_file), os.path.basename(noise_file)
        ]
        
    except Exception:
        return None


def create_dataset(
    clean_dirs: Union[str, List[str]],
    noise_dirs: Union[str, List[str]],
    output_dir: str,
    num_samples: int = 10,
    target_duration: float = 45.0,
    sample_rate: int = 44100,
    snr_range: tuple = (-5, 20),
    csv_filename: str = "dataset.csv"
):
    """Create simplified dataset for Demucs training with smart noise distribution"""
    
    clean_files = get_audio_files(clean_dirs)
    noise_files = get_audio_files(noise_dirs)
    
    if not clean_files or not noise_files:
        raise ValueError("No audio files found in specified directories")
    
    print(f"\nDataset: {num_samples} samples | {target_duration}s @ {sample_rate}Hz | SNR: {snr_range[0]} to {snr_range[1]} dB")
    print(f"Sources: {len(clean_files)} music files, {len(noise_files)} noise files")
    
    if len(noise_files) < num_samples:
        noise_distribution = []
        samples_per_noise = num_samples // len(noise_files)
        remaining_samples = num_samples % len(noise_files)
        
        for i, noise_file in enumerate(noise_files):
            count = samples_per_noise + (1 if i < remaining_samples else 0)
            noise_distribution.extend([noise_file] * count)
        
        random.shuffle(noise_distribution)
    else:
        noise_distribution = None
    
    os.makedirs(os.path.join(output_dir, "mixture"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "clean"), exist_ok=True)
    
    # Prepare arguments for parallel processing
    process_args = []
    for i in range(num_samples):
        clean_file = random.choice(clean_files)
        noise_file = noise_distribution[i] if noise_distribution is not None else random.choice(noise_files)
        
        args = (i, clean_file, noise_file, sample_rate, target_duration, snr_range, output_dir)
        process_args.append(args)
    
    csv_data = []
    csv_headers = ["mixture_path", "clean_path", "snr_db", "clean_source", "noise_source"]
    
    print("Processing samples in parallel...")
    
    # Use parallel processing with progress tracking
    max_workers = min(4, mp.cpu_count())  # Limit workers to avoid memory issues
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_idx = {executor.submit(process_single_sample, args): i for i, args in enumerate(process_args)}
        
        completed = 0
        for future in as_completed(future_to_idx):
            result = future.result()
            if result is not None:
                csv_data.append(result)
            
            completed += 1
            if completed % 50 == 0 or completed == num_samples:
                print(f"Progress: {completed}/{num_samples} ({len(csv_data)} successful)")
    
    successful = len(csv_data)
    
    csv_path = os.path.join(output_dir, csv_filename)
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_headers)
        writer.writerows(csv_data)
    
    if csv_data:
        snr_values = [row[2] for row in csv_data]
        print(f"Complete: {successful}/{num_samples} samples | SNR: {min(snr_values):.1f} to {max(snr_values):.1f} dB (avg: {np.mean(snr_values):.1f})")
    else:
        print(f"Complete: {successful}/{num_samples} samples")
    
    return successful


def create_train_val_split(
    clean_dirs: Union[str, List[str]],
    noise_dirs: Union[str, List[str]],
    output_base_dir: str,
    train_samples: int = 500,
    val_samples: int = 200,
    **kwargs
):
    """Create training and validation datasets"""
    
    print("\n=== Training Dataset ===")
    train_success = create_dataset(
        clean_dirs, noise_dirs,
        os.path.join(output_base_dir, "train"),
        train_samples,
        csv_filename="train.csv",
        **kwargs
    )
    
    print("\n=== Validation Dataset ===")
    random.seed(42)
    torch.manual_seed(42)
    
    val_success = create_dataset(
        clean_dirs, noise_dirs,
        os.path.join(output_base_dir, "val"),
        val_samples,
        csv_filename="val.csv",
        **kwargs
    )
    
    print(f"\n=== Summary ===")
    print(f"Training: {train_success} | Validation: {val_success} | Total: {train_success + val_success}")
    
    return train_success, val_success


if __name__ == "__main__":
    # Verify backend
    backends = torchaudio.list_audio_backends()
    if not backends:
        raise RuntimeError("No audio backend found! Install: conda install -c conda-forge ffmpeg")
    print(f"Audio backend: {backends}")
    
    # Configuration
    clean_music_dirs = ["D:/S3 bucket songs/"]
    noise_dirs = ["C:/Users/AdarshShukla/Downloads/Noises/Noises/"]
    
    create_train_val_split(
        clean_dirs=clean_music_dirs,
        noise_dirs=noise_dirs,
        output_base_dir="demucs_dataset",
        train_samples=1000,
        val_samples=200,
        target_duration=45.0,
        sample_rate=44100,
        snr_range=(-5, 20)
    )
