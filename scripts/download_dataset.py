#!/usr/bin/env python3
"""
Download and prepare MUSDB18 dataset for training.
"""

import os
import argparse
import sys
import requests
from tqdm import tqdm
import zipfile


def download_file(url: str, filename: str):
    """Download file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for chunk in response.iter_content(chunk_size=1024):
            size = file.write(chunk)
            progress_bar.update(size)


def setup_musdb18(download_dir: str = "./musdb18"):
    """
    Setup MUSDB18 dataset.
    
    Note: You need to manually download MUSDB18 from:
    https://sigsep.github.io/datasets/musdb.html
    
    This script provides instructions and checks for the dataset.
    """
    print("=" * 60)
    print("MUSDB18 Dataset Setup")
    print("=" * 60)
    
    os.makedirs(download_dir, exist_ok=True)
    
    # Check if dataset already exists
    train_dir = os.path.join(download_dir, 'train')
    test_dir = os.path.join(download_dir, 'test')
    
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("✓ MUSDB18 dataset found!")
        
        # Count tracks
        train_tracks = len([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
        test_tracks = len([d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))])
        
        print(f"  - Training tracks: {train_tracks}")
        print(f"  - Test tracks: {test_tracks}")
        
        return True
    
    print("MUSDB18 dataset not found.")
    print()
    print("To download MUSDB18:")
    print("1. Go to: https://sigsep.github.io/datasets/musdb.html")
    print("2. Sign the license agreement")
    print("3. Download MUSDB18-HQ (recommended) or MUSDB18")
    print("4. Extract to:", os.path.abspath(download_dir))
    print()
    print("Alternative: Use musdb package to download automatically:")
    print("  pip install musdb")
    print("  python -c \"import musdb; mus = musdb.DB(download=True)\"")
    print()
    
    return False


def try_auto_download(download_dir: str = "./musdb18"):
    """
    Try to download MUSDB18 using the musdb package. Returns True on success, False otherwise.
    This function imports musdb lazily to avoid hard dependency at module import time.
    """
    print("Attempting automatic download using musdb package...")
    try:
        import musdb
    except Exception as e:
        print("✗ musdb package is not available or failed to import.")
        print("  Install it with: pip install musdb")
        print(f"  Import error: {e}")
        return False

    try:
        mus = musdb.DB(root=download_dir, download=True, subsets=["train", "test"])
        print(f"✓ Downloaded and prepared MUSDB18 in {download_dir}")
        return True
    except Exception as e:
        print("✗ musdb failed to download or prepare the dataset:")
        print(f"  Error: {e}")
        return False


def verify_dataset_structure(musdb_root: str):
    """Verify the dataset has correct structure."""
    print("Verifying dataset structure...")
    
    required_dirs = ['train', 'test']
    for dir_name in required_dirs:
        dir_path = os.path.join(musdb_root, dir_name)
        if not os.path.exists(dir_path):
            print(f"✗ Missing directory: {dir_path}")
            return False
        print(f"✓ Found: {dir_path}")
    
    # Check train directory structure
    train_dir = os.path.join(musdb_root, 'train')
    
    # Check for per-track directories (WAV format)
    train_tracks = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    # Check for stem files (.stem.mp4 format)
    stem_files = [f for f in os.listdir(train_dir) if f.endswith('.stem.mp4')]
    
    if len(train_tracks) == 0 and len(stem_files) == 0:
        # Heuristic checks to give helpful hints
        # 1) Check for typical musdb sample file(s)
        sample_indicators = ['MUSDB18-sample', 'musdb_sample', 'musdb-sample']
        sample_found = False
        for name in os.listdir(musdb_root):
            if any(ind in name.lower() for ind in sample_indicators):
                sample_found = True
                break

        # 2) Check for nested directory (musdb18/musdb18/train/...)
        nested_train = None
        for d in os.listdir(musdb_root):
            candidate = os.path.join(musdb_root, d, 'train')
            if os.path.isdir(candidate):
                nested_train = os.path.join(musdb_root, d)
                break

        print("✗ No training tracks found")

        if sample_found:
            print()
            print("It looks like you have the MUSDB sample (very short demo) rather than the full dataset.")
            print("The sample does not contain full per-track directories required for training.")
            print("To fix: download the full MUSDB18 or MUSDB18-HQ from https://sigsep.github.io/datasets/musdb.html")
            print("and extract it so that paths look like: musdb18/train/<trackname>/mixture.wav")
            return False

        if nested_train is not None:
            print()
            print(f"It appears the dataset was extracted into a nested folder: '{nested_train}'.")
            print("Move the contents so that 'train' and 'test' are directly under the specified musdb root.")
            print(f"For example, move the contents of '{nested_train}' into '{musdb_root}'.")
            return False

        # 3) Check for a small total size (another hint of a small sample)
        try:
            total_bytes = 0
            for root, _, files in os.walk(musdb_root):
                for f in files:
                    fp = os.path.join(root, f)
                    if os.path.exists(fp):
                        total_bytes += os.path.getsize(fp)
            # If dataset is extremely small (e.g., < 1MB), tell user
            if total_bytes < 1_000_000:
                print()
                print("The dataset directory looks very small (likely the sample).")
                print("Download the full MUSDB18-HQ after accepting the license: https://sigsep.github.io/datasets/musdb.html")
                return False
        except Exception:
            # If any error occurs during heuristics, fall back to generic hint
            pass

        print()
        print("Possible reasons: you downloaded only the sample, extracted to the wrong place, or the dataset is incomplete.")
        print("Please ensure you have the full MUSDB18-HQ dataset extracted to the specified download directory.")
        return False
    
    # Dataset found - determine format
    if len(stem_files) > 0:
        # Stem format (.stem.mp4 files)
        print(f"✓ Dataset structure verified ({len(stem_files)} training tracks in .stem.mp4 format)")
        print("  Note: The musdb library can read .stem.mp4 files directly.")
        
        # Check test directory for stem files
        test_dir = os.path.join(musdb_root, 'test')
        test_stem_files = [f for f in os.listdir(test_dir) if f.endswith('.stem.mp4')]
        if len(test_stem_files) > 0:
            print(f"  Test tracks: {len(test_stem_files)}")
        
        return True
    
    # WAV format (per-track directories)
    if len(train_tracks) > 0:
        # Check first track structure
        first_track = os.path.join(train_dir, train_tracks[0])
        required_files = ['mixture.wav', 'vocals.wav', 'drums.wav', 'bass.wav', 'other.wav']

        for filename in required_files:
            filepath = os.path.join(first_track, filename)
            if not os.path.exists(filepath):
                print(f"✗ Missing file in track {train_tracks[0]}: {filename}")
                return False

        print(f"✓ Dataset structure verified ({len(train_tracks)} training tracks in WAV format)")
        return True
    
    return False


def install_dependencies():
    """Install required dependencies for MUSDB18."""
    print("Installing dependencies...")
    
    try:
        import musdb
        print("✓ musdb package already installed")
    except ImportError:
        print("Installing musdb package...")
        os.system("pip install musdb")
    
    try:
        import stempeg
        print("✓ stempeg package already installed")
    except ImportError:
        print("Installing stempeg package...")
        os.system("pip install stempeg")


def main():
    parser = argparse.ArgumentParser(description='Download and setup MUSDB18 dataset')
    parser.add_argument('--download_dir', type=str, default='./musdb18',
                       help='Directory to download/extract dataset')
    parser.add_argument('--verify_only', action='store_true',
                       help='Only verify existing dataset')
    parser.add_argument('--install_deps', action='store_true',
                       help='Install required dependencies')
    parser.add_argument('--auto-download', action='store_true',
                       help='Try to download MUSDB18 automatically using musdb package')
    
    args = parser.parse_args()
    
    if args.install_deps:
        install_dependencies()
        return
    
    if args.verify_only:
        if os.path.exists(args.download_dir):
            verify_dataset_structure(args.download_dir)
        else:
            print(f"Dataset directory not found: {args.download_dir}")
        return
    
    # Setup dataset or try auto-download
    if args.auto_download:
        success = try_auto_download(args.download_dir)
        if not success:
            print()
            print("Falling back to manual instructions below.")
            print()
            # fall through to show manual instructions
            success = setup_musdb18(args.download_dir)
    else:
        success = setup_musdb18(args.download_dir)
    
    if success:
        ok = verify_dataset_structure(args.download_dir)
        if ok:
            print()
            print("Dataset ready for training!")
            print(f"Use this path in your config: {os.path.abspath(args.download_dir)}")
        else:
            print()
            print("Dataset verification failed. Please check the dataset structure and try again.")
            sys.exit(1)
    else:
        print("Please download the dataset manually and run again.")
        sys.exit(1)


if __name__ == '__main__':
    main()