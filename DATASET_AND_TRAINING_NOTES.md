# Dataset and Training Setup Notes

## Summary

✅ **Dataset is ready and working!** Your MUSDB18 dataset with `.stem.mp4` files is correctly set up and the data loading pipeline works perfectly.

## What Was Done

### 1. Dataset Verification Fixed
- Updated `scripts/download_dataset.py` to recognize both `.stem.mp4` and WAV format datasets
- Your dataset has **100 training tracks** and **50 test tracks** in `.stem.mp4` format
- The `musdb` library can read `.stem.mp4` files directly (no conversion needed!)

### 2. Dataset Loader Verified
- Tested `data/dataset.py` with your `.stem.mp4` files
- Successfully loaded samples with correct shapes:
  - Mixture: `[2, 264600]` (2 channels, time samples)
  - Sources: `[4, 2, 264600]` (4 sources × 2 channels × time)
- All data loading works correctly ✅

### 3. Code Fixes Applied
- Fixed YAML config to use numeric values instead of scientific notation (e.g., `0.0001` instead of `1e-4`)
- Fixed RoPE (Rotary Position Embedding) broadcasting issues in `models/encoder.py`
- Fixed global encoder pooling in `models/encoder.py` to handle variable time dimensions

## Current Status

### ✅ Working
- Dataset verification script
- Dataset loading from `.stem.mp4` files
- Model initialization
- Data preprocessing and STFT conversion

### ⚠️ Memory Constraint
- Your GPU (NVIDIA GeForce RTX 3050 Laptop - 4GB) runs out of memory during training
- Even with the smallest model configuration:
  - 4 frequency bands
  - 128 hidden dimensions
  - 3 transformer layers
  - Batch size of 1
  - 3-second audio segments
  - Model size: 10.06 MB (2.6M parameters)

The issue is that transformer self-attention is memory-intensive, especially for audio (long sequences).

## Options to Train the Model

### Option 1: Use CPU Training (Slow but Works)
```powershell
# Force CPU usage
python .\scripts\train.py --gpu -1 --fast_dev_run --num_workers 0
```
This will be very slow but will allow you to verify the full pipeline works.

### Option 2: Use Google Colab (Recommended)
- Free T4 GPU with 15GB memory
- Upload your code to Google Drive
- Run training in Colab notebook
- Download checkpoints when done

### Option 3: Further Reduce Model Size
Edit `config/config.yaml`:
```yaml
model:
  n_bands: 2  # Even fewer bands
  hidden_dim: 64  # Smaller hidden size
  n_layers: 2  # Fewer layers
  n_heads: 2  # Fewer attention heads

data:
  segment_length: 2.0  # Shorter segments
  n_fft: 1024  # Smaller FFT
  hop_length: 512
```

### Option 4: Use Gradient Checkpointing
Add gradient checkpointing to trade compute for memory. This would require modifying the transformer blocks to use `torch.utils.checkpoint.checkpoint`.

### Option 5: Cloud Training
- Use AWS, Azure, or GCP with larger GPUs (e.g., V100, A100)
- Or use dedicated ML platforms like Paperspace, Lambda Labs

## Quick Commands

### Verify Dataset
```powershell
python .\scripts\download_dataset.py --verify_only --download_dir .\musdb18
```

### Test Data Loading
```powershell
python test_dataset.py
```

### Start Training (when memory issue resolved)
```powershell
# Full training
python .\scripts\train.py

# With custom settings
python .\scripts\train.py --epochs 50 --batch_size 1 --lr 0.0001

# Debug mode (2 epochs, small batch)
python .\scripts\train.py --debug

# Resume from checkpoint
python .\scripts\train.py --resume checkpoints/best_model.pth
```

## Current Configuration (Optimized for 4GB GPU - Still Too Large)

```yaml
Model:
  - 4 frequency bands
  - 128 hidden dimensions
  - 4 attention heads
  - 3 transformer layers
  - 2.6M parameters (10 MB)

Data:
  - 3-second segments
  - 44.1 kHz sample rate
  - 2048 FFT size
  - 1024 hop length

Training:
  - Batch size: 1
  - Learning rate: 0.0001
  - Mixed precision: enabled
```

## Files Modified

1. `scripts/download_dataset.py` - Added `.stem.mp4` format support
2. `config/config.yaml` - Reduced model size and fixed numeric formats
3. `models/encoder.py` - Fixed RoPE broadcasting and global encoder pooling
4. `test_dataset.py` - Created dataset verification script

## Next Steps

1. **Immediate**: Choose one of the training options above
2. **Recommended**: Use Google Colab with free GPU for initial experiments
3. **Later**: If results are good, consider cloud training with larger GPU for full-scale training

## Memory Usage Analysis

The transformer self-attention creates attention matrices of size `[batch, heads, seq_len, seq_len]`. 
With your current settings:
- Sequence length ≈ 130 time frames (3 seconds of audio after STFT)
- 4 bands × 256 frequency bins each = large spatial dimensions
- Self-attention memory = O(seq_len²) per head

This quadratic memory scaling makes it very hard to fit on 4GB GPU even with minimal model size.

**Solution**: Use CPU training for verification, then move to cloud/Colab for real training.
