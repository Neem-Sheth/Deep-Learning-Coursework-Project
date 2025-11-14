#!/usr/bin/env python3
"""
Quick test to verify dataset loading from .stem.mp4 files.
"""

import sys
import os
import yaml
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import MUSDBDataset

def test_dataset():
    """Test dataset loading."""
    print("=" * 60)
    print("Testing MUSDB Dataset Loading")
    print("=" * 60)
    
    # Load config
    config_path = 'config/config.yaml'
    print(f"\nLoading config from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    musdb_root = config['paths']['musdb_root']
    print(f"Dataset root: {musdb_root}")
    
    try:
        # Initialize dataset
        print("\nInitializing training dataset...")
        train_dataset = MUSDBDataset(
            musdb_root=musdb_root,
            subset='train',
            config=config,
            augment=False
        )
        
        print(f"✓ Successfully loaded dataset")
        print(f"  Total tracks: {len(train_dataset)}")
        
        # Test loading a single sample
        print("\nTesting data loading...")
        mixture, sources = train_dataset[0]
        
        print(f"✓ Successfully loaded sample")
        print(f"  Mixture shape: {mixture.shape}")
        print(f"  Sources shape: {sources.shape}")
        print(f"  Mixture dtype: {mixture.dtype}")
        print(f"  Sources dtype: {sources.dtype}")
        
        # Verify shapes
        expected_channels = 2
        expected_sources = 4
        
        assert mixture.shape[0] == expected_channels, f"Expected {expected_channels} channels, got {mixture.shape[0]}"
        assert sources.shape[0] == expected_sources, f"Expected {expected_sources} sources, got {sources.shape[0]}"
        assert sources.shape[1] == expected_channels, f"Expected {expected_channels} channels in sources, got {sources.shape[1]}"
        
        print("\n✓ All shapes verified correctly!")
        
        # Test a few more samples
        print("\nTesting multiple samples...")
        for i in range(min(3, len(train_dataset))):
            mixture, sources = train_dataset[i]
            print(f"  Sample {i}: mixture {mixture.shape}, sources {sources.shape}")
        
        print("\n" + "=" * 60)
        print("Dataset test PASSED!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ Dataset test FAILED!")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_dataset()
    sys.exit(0 if success else 1)
