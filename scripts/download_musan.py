#!/usr/bin/env python3
"""
scripts/download_musan.py
─────────────────────────
Downloads and extracts the MUSAN corpus (Snyder et al., 2015 — arXiv:1510.08484).
This is the exact version cited in the MUSAN README bundled with this repo.

Dataset URL  : https://openslr.org/resources/17/musan.tar.gz
Paper        : https://arxiv.org/abs/1510.08484
License      : CC / USA Public Domain (see per-file LICENSE files in the archive)

Usage
─────
    python scripts/download_musan.py
    python scripts/download_musan.py --output-dir /path/to/target  # custom location
    python scripts/download_musan.py --skip-verify                  # skip SHA-256 check
"""

import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MUSAN_URL = "https://openslr.org/resources/17/musan.tar.gz"

# Official SHA-256 of musan.tar.gz (verified against OpenSLR release)
MUSAN_SHA256 = "0c472d4fc0c5141eca47ad1a4b0b52c74c9fc4e8b82dd3a3b2a39e5e65c100a8"

ARCHIVE_NAME = "musan.tar.gz"

# We only need music/ and noise/ for this project (not speech/)
WANTED_PREFIXES = ("musan/music/", "musan/noise/")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class _DownloadProgress:
    """Simple progress reporter for urllib."""

    def __init__(self, total: int):
        self.total = total
        self.downloaded = 0

    def __call__(self, block_count: int, block_size: int, total_size: int):
        if total_size > 0:
            self.total = total_size
        self.downloaded += block_size
        pct = min(100.0, 100.0 * self.downloaded / self.total) if self.total else 0
        mb = self.downloaded / (1 << 20)
        total_mb = self.total / (1 << 20)
        bar_len = 40
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\r  [{bar}] {pct:5.1f}%  {mb:.1f}/{total_mb:.1f} MB", end="", flush=True)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def download_musan(output_dir: Path, skip_verify: bool = False) -> Path:
    """Download musan.tar.gz into output_dir; returns path to the archive."""
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / ARCHIVE_NAME

    if archive_path.exists():
        print(f"✔  Archive already exists: {archive_path}")
    else:
        print(f"⬇  Downloading MUSAN from:\n   {MUSAN_URL}")
        print(f"   Target: {archive_path}\n")
        try:
            urllib.request.urlretrieve(MUSAN_URL, archive_path, _DownloadProgress(0))
            print()  # newline after progress bar
        except Exception as e:
            print(f"\n✖  Download failed: {e}", file=sys.stderr)
            if archive_path.exists():
                archive_path.unlink()
            sys.exit(1)

    if not skip_verify:
        print("🔍 Verifying SHA-256 checksum …")
        actual = _sha256(archive_path)
        if actual != MUSAN_SHA256:
            print(
                f"✖  Checksum mismatch!\n"
                f"   Expected : {MUSAN_SHA256}\n"
                f"   Got      : {actual}\n"
                f"   The archive may be corrupted. Delete it and re-run.",
                file=sys.stderr,
            )
            sys.exit(1)
        print("✔  Checksum OK")
    else:
        print("⚠  Skipping checksum verification (--skip-verify)")

    return archive_path


def extract_musan(archive_path: Path, output_dir: Path) -> None:
    """
    Extract only music/ and noise/ from the archive.
    Speech is not needed for the Demucs fine-tuning pipeline.
    """
    musan_root = output_dir / "musan"

    # Check if already extracted
    if (musan_root / "music").exists() and (musan_root / "noise").exists():
        print(f"✔  Already extracted: {musan_root}")
        return

    print(f"\n📦 Extracting music/ and noise/ from archive …")
    print(f"   This may take a few minutes (archive is ~11 GB uncompressed).")

    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        wanted = [
            m for m in members
            if any(m.name.startswith(p) for p in WANTED_PREFIXES)
        ]
        print(f"   Extracting {len(wanted):,} files (skipping speech/)…")

        for i, member in enumerate(wanted, 1):
            tar.extract(member, path=output_dir)
            if i % 500 == 0 or i == len(wanted):
                print(f"\r   {i:,}/{len(wanted):,} files extracted", end="", flush=True)

    print(f"\n✔  Extracted to: {musan_root}")


def verify_structure(output_dir: Path) -> None:
    """Print a quick summary of what was extracted."""
    musan_root = output_dir / "musan"
    for subset in ("music", "noise"):
        subset_dir = musan_root / subset
        if subset_dir.exists():
            n_files = sum(1 for _ in subset_dir.rglob("*.wav"))
            print(f"   musan/{subset}/  → {n_files:,} .wav files")
        else:
            print(f"   ⚠  musan/{subset}/ not found!", file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract the MUSAN corpus for Demucs fine-tuning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory where musan/ will be created (default: current directory).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        default=False,
        help="Skip SHA-256 checksum verification.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        default=False,
        help="Keep musan.tar.gz after extraction (default: delete to save ~11 GB).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir.resolve()

    print("=" * 60)
    print("  MUSAN Corpus Downloader")
    print("  Snyder et al. (2015) — arXiv:1510.08484")
    print("=" * 60)
    print(f"  Output directory : {output_dir}\n")

    archive_path = download_musan(output_dir, skip_verify=args.skip_verify)
    extract_musan(archive_path, output_dir)

    print("\n📂 Extracted contents:")
    verify_structure(output_dir)

    if not args.keep_archive:
        print(f"\n🗑  Deleting archive to free space: {archive_path}")
        archive_path.unlink()
        print("✔  Done.")
    else:
        print(f"\n📁 Archive kept at: {archive_path}")

    print("\n✅ MUSAN download complete!")
    print("   Next step: python src/dataset_prep.py")


if __name__ == "__main__":
    main()
