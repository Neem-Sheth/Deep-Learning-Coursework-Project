#!/bin/bash
#SBATCH --job-name=music_sep_h100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=shard:H100
#SBATCH --cpus-per-task=64
#SBATCH --mem=84G
#SBATCH --output=logs/music_sep_%j.log
#SBATCH --error=logs/music_sep_error_%j.log

# ============================================================================
# MUSIC SOURCE SEPARATION TRAINING - H100 GPU Infrastructure
# ============================================================================
# Hardware Specs:
#   - IP: 172.21.0.10
#   - Make: Tyrone
#   - GPUs: 2x NVIDIA H100 (94GB each)
#   - CPUs: 320 cores total
#   - RAM: 5120 GB total
#   - Storage: 32TB
#   - Scheduler: Slurm
# ============================================================================

trap 'echo "[$(date)] Job cancelled - Cleaning up..."; nvidia-smi; exit 143' TERM INT
set -e
set -o pipefail

# Job information
echo "============================================================================"
echo "MUSIC SOURCE SEPARATION TRAINING"
echo "============================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Job Name:      $SLURM_JOB_NAME"
echo "Node:          $SLURM_NODELIST (172.21.0.10)"
echo "Partition:     $SLURM_JOB_PARTITION"
echo "CPUs:          $SLURM_CPUS_PER_TASK cores"
echo "Memory:        256GB"
echo "GPU:           1x NVIDIA H100 (94GB)"
echo "Started:       $(date)"
echo "Working Dir:   $(pwd)"
echo "============================================================================"

# Load required modules
echo "[$(date)] Loading modules..."
module purge 2>/dev/null || true

# Try to load CUDA module if available (optional - system may have CUDA installed globally)
echo "Loading CUDA module (if available)..."
if module avail 2>&1 | grep -q "cuda/12"; then
    module load cuda/12.1 2>/dev/null || module load cuda/12.6 2>/dev/null || echo "Note: CUDA 12.x module not found, using system CUDA"
elif module avail 2>&1 | grep -q "cuda/11"; then
    module load cuda/11.8 2>/dev/null || echo "Note: CUDA 11.8 module not found, using system CUDA"
else
    echo "Note: No CUDA module available, using system CUDA installation"
fi

if module avail 2>&1 | grep -q "cudnn"; then
    module load cudnn/8.9 2>/dev/null || module load cudnn 2>/dev/null || echo "Note: cuDNN module not found, using system cuDNN"
else
    echo "Note: cuDNN module not available, using system installation"
fi

# Load Anaconda module
echo "Loading Anaconda module..."
module load anaconda3-2024.2 2>/dev/null || module load anaconda3 2>/dev/null || {
    echo "Warning: anaconda3-2024.2 module not found, trying default anaconda"
}

# Display loaded modules
echo "Loaded modules:"
module list 2>&1 || echo "Could not list modules"

# Create required directories
echo "[$(date)] Setting up directories..."
mkdir -p logs checkpoints results musdb18

# ============================================================================
# Python Environment Setup - Using Conda
# ============================================================================
echo ""
echo "============================================================================"
echo "Setting up Conda Environment"
echo "============================================================================"

# Initialize conda for bash
echo "Initializing conda..."
CONDA_BASE=$(conda info --base 2>/dev/null)

if [ -z "$CONDA_BASE" ]; then
    # Try to find conda base directory
    if [ -f "/apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh" ]; then
        echo "Found conda at: /apps/compilers/anaconda3-24.2"
        source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh
    elif [ -f "/apps/anaconda3/etc/profile.d/conda.sh" ]; then
        echo "Found conda at: /apps/anaconda3"
        source /apps/anaconda3/etc/profile.d/conda.sh
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        echo "Found conda at: $HOME/anaconda3"
        source $HOME/anaconda3/etc/profile.d/conda.sh
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        echo "Found conda at: $HOME/miniconda3"
        source $HOME/miniconda3/etc/profile.d/conda.sh
    else
        echo "ERROR: Could not find conda installation"
        echo "Please ensure anaconda3-2024.2 module is loaded"
        exit 1
    fi
else
    echo "Conda base directory: $CONDA_BASE"
    source $CONDA_BASE/etc/profile.d/conda.sh
fi

# Verify conda is available
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda command not found after initialization"
    exit 1
fi

echo "✓ Conda initialized successfully"
conda --version

# Environment name
ENV_NAME="music_sep_env"

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo ""
    echo "Environment '$ENV_NAME' already exists - removing and recreating for clean setup"
    conda env remove -n $ENV_NAME -y
fi

echo "Creating new conda environment: $ENV_NAME with Python 3.11..."
conda create -n $ENV_NAME python=3.11 -y

# Activate the environment
echo ""
echo "Activating environment: $ENV_NAME"
conda activate $ENV_NAME

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate conda environment"
    exit 1
fi

echo "✓ Environment activated successfully"
echo ""
echo "Environment Information:"
which python
python --version
which pip
pip --version
echo "Conda environment: $CONDA_PREFIX"

# ============================================================================
# Install ffmpeg and audio processing tools
# ============================================================================
echo ""
echo "============================================================================"
echo "Installing ffmpeg and audio processing tools"
echo "============================================================================"

echo "Installing ffmpeg via conda..."
conda install -y -c conda-forge ffmpeg

# Try to install gpac for MP4Box (needed for .stem.mp4 files)
echo ""
echo "Attempting to install gpac/MP4Box..."
if ! sudo apt-get install -y gpac 2>/dev/null; then
    echo "Note: Could not install gpac via apt, trying alternative methods..."
    pip install pymp4 || echo "Warning: pymp4 installation failed, but may not be critical"
fi

# Verify ffmpeg and ffprobe are working
echo ""
echo "Verifying ffmpeg installation..."
if command -v ffmpeg &> /dev/null && command -v ffprobe &> /dev/null; then
    echo "✓ ffmpeg installed successfully"
    which ffmpeg
    which ffprobe
    ffmpeg -version | head -n 1
    ffprobe -version | head -n 1
else
    echo "ERROR: ffmpeg/ffprobe not found"
    exit 1
fi

# Check for MP4Box
if command -v MP4Box &> /dev/null; then
    echo "✓ MP4Box available"
    which MP4Box
else
    echo "Note: MP4Box not available, stempeg will use ffmpeg fallback"
fi

# Ensure conda binaries are prioritized in PATH
export PATH="$CONDA_PREFIX/bin:$PATH"
echo ""
echo "Updated PATH to prioritize conda binaries:"
echo "  ffmpeg: $(which ffmpeg)"
echo "  ffprobe: $(which ffprobe)"

# ============================================================================
# Install PyTorch with CUDA Support via Conda
# ============================================================================
echo ""
echo "============================================================================"
echo "Installing PyTorch with CUDA Support"
echo "============================================================================"

# Detect CUDA version from loaded module
CUDA_VERSION="12.1"
if module list 2>&1 | grep -q "cuda/11.8"; then
    CUDA_VERSION="11.8"
    echo "Detected CUDA 11.8 from loaded module"
elif module list 2>&1 | grep -q "cuda/12.1"; then
    CUDA_VERSION="12.1"
    echo "Detected CUDA 12.1 from loaded module"
elif command -v nvcc &> /dev/null; then
    SYSTEM_CUDA=$(nvcc --version | grep "release" | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p')
    echo "Detected CUDA $SYSTEM_CUDA from nvcc"
    if [[ $SYSTEM_CUDA == 11.* ]]; then
        CUDA_VERSION="11.8"
    else
        CUDA_VERSION="12.1"
    fi
else
    echo "Could not detect CUDA version, defaulting to CUDA 12.1"
fi

echo ""
echo "Installing PyTorch with CUDA $CUDA_VERSION support..."
echo "This will install: pytorch, torchvision, torchaudio"
echo ""

# ============================================================================
# Setup clean Python package installation environment
# ============================================================================
echo ""
echo "Configuring Python package installation..."

# Install everything in conda environment (not user site-packages)
# This ensures all packages use the same Python and are in the same location
export PIP_USER=0
export PYTHONNOUSERSITE=0

# Clear pip cache to avoid any cached issues
pip cache purge 2>/dev/null || true

echo "✓ Package installation configured for conda environment"

# Install PyTorch using pip - PIP_USER ensures it goes to user site-packages
echo ""
echo "Installing PyTorch to user site-packages..."

if [[ $CUDA_VERSION == "11.8" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
else
    TORCH_INDEX="https://download.pytorch.org/whl/cu121"
fi

echo "Installing PyTorch $CUDA_VERSION to conda environment..."
echo "Command: pip install torch torchvision torchaudio --index-url $TORCH_INDEX"
pip install --no-cache-dir torch torchvision torchaudio --index-url $TORCH_INDEX

INSTALL_STATUS=$?

if [ $INSTALL_STATUS -ne 0 ]; then
    echo "Installation failed with CUDA $CUDA_VERSION, trying alternative..."
    if [[ $CUDA_VERSION == "12.1" ]]; then
        echo "Trying CUDA 11.8..."
        pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        echo "Trying CUDA 12.1..."
        pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    fi
    INSTALL_STATUS=$?
fi

if [ $INSTALL_STATUS -ne 0 ]; then
    echo "ERROR: PyTorch installation failed with both CUDA versions"
    exit 1
fi

echo ""
echo "✓ PyTorch installation completed"

# Verify installation
echo ""
echo "============================================================================"
echo "Verifying PyTorch Installation"
echo "============================================================================"

python -c "
import sys
import torch
import torchvision
import torchaudio

print('=' * 80)
print('PyTorch Installation Verification')
print('=' * 80)
print(f'Python version:       {sys.version.split()[0]}')
print(f'PyTorch version:      {torch.__version__}')
print(f'torchvision version:  {torchvision.__version__}')
print(f'torchaudio version:   {torchaudio.__version__}')
print(f'CUDA available:       {torch.cuda.is_available()}')

if torch.cuda.is_available():
    print(f'CUDA version:         {torch.version.cuda}')
    print(f'cuDNN version:        {torch.backends.cudnn.version()}')
    print(f'Number of GPUs:       {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'GPU {i}:                {torch.cuda.get_device_name(i)}')
        print(f'  Memory:             {props.total_memory / 1024**3:.1f} GB')
        print(f'  Compute Capability: {props.major}.{props.minor}')
    print('=' * 80)
    print('✓ PyTorch with CUDA installed successfully!')
    print('=' * 80)
else:
    print('=' * 80)
    print('✗ ERROR: CUDA not available!')
    print('=' * 80)
    sys.exit(1)
" || {
    echo ""
    echo "ERROR: PyTorch installation verification failed!"
    echo "Please check:"
    echo "  1. CUDA module is loaded correctly"
    echo "  2. GPU is available on this node"
    echo "  3. Conda environment is activated"
    exit 1
}

# ============================================================================
# Install Project Dependencies
# ============================================================================
echo ""
echo "============================================================================"
echo "Installing Project Dependencies"
echo "============================================================================"

# Install all dependencies to conda environment with compatible versions
echo "Installing project dependencies to conda environment..."
echo "Using version constraints for stability and compatibility..."

# Install in stages to handle dependencies properly
echo ""
echo "Stage 1: Installing core scientific packages..."
pip install --no-cache-dir \
    'setuptools>=65.0' \
    'protobuf>=3.20.0,<4.0' \
    'numpy>=1.21.0,<1.27' \
    'scipy>=1.7.0,<1.12'

if [ $? -ne 0 ]; then
    echo "ERROR: Core dependencies installation failed"
    exit 1
fi

echo ""
echo "Stage 2: Installing ML/audio processing packages..."
pip install --no-cache-dir \
    'tensorboard>=2.11.0,<2.12' \
    'librosa>=0.9.0,<0.11' \
    'soundfile>=0.10.0' \
    'matplotlib>=3.5.0,<3.9' \
    'musdb>=0.4.0' \
    'stempeg>=0.2.3' \
    'einops>=0.6.0' \
    'tqdm>=4.65.0,<4.67' \
    'requests>=2.28.0' \
    'pyyaml>=6.0' \
    'pymp4'

if [ $? -ne 0 ]; then
    echo "ERROR: ML/audio packages installation failed"
    exit 1
fi

echo ""
echo "Stage 3: Installing optional experiment tracking packages..."
pip install --no-cache-dir 'omegaconf>=2.1.0' 'wandb>=0.13.0' || {
    echo "Warning: Optional packages (omegaconf/wandb) failed, but continuing..."
}

echo ""
echo "✓ All dependencies installed successfully"

# ============================================================================
# Comprehensive Package Verification
# ============================================================================
echo ""
echo "============================================================================"
echo "Verifying Package Installation Paths"
echo "============================================================================"

python -c "
import sys
import os

print('Python Configuration:')
print(f'  Executable:     {sys.executable}')
print(f'  Version:        {sys.version.split()[0]}')
print(f'  Conda Prefix:   {os.environ.get(\"CONDA_PREFIX\", \"N/A\")}')
print()

# Verify all critical packages import successfully
packages = {
    'torch': 'torch',
    'torchvision': 'torchvision', 
    'torchaudio': 'torchaudio',
    'tensorboard': 'tensorboard',
    'numpy': 'numpy',
    'scipy': 'scipy',
    'librosa': 'librosa',
    'soundfile': 'soundfile',
    'matplotlib': 'matplotlib',
    'musdb': 'musdb',
    'stempeg': 'stempeg',
    'einops': 'einops',
    'tqdm': 'tqdm',
    'yaml': 'yaml',
}

failed_imports = []

print('Package Verification:')
print('=' * 80)

for display_name, import_name in packages.items():
    try:
        mod = __import__(import_name)
        version = getattr(mod, '__version__', 'N/A')
        print(f'✓ {display_name:15} {version:12}')
    except ImportError as e:
        print(f'✗ {display_name:15} IMPORT FAILED: {e}')
        failed_imports.append(display_name)

print('=' * 80)

# Critical: Test torch.utils.tensorboard import
print()
print('Testing PyTorch tensorboard integration:')
try:
    from torch.utils.tensorboard import SummaryWriter
    print('✓ torch.utils.tensorboard.SummaryWriter imported successfully')
except ImportError as e:
    print(f'✗ torch.utils.tensorboard import FAILED: {e}')
    failed_imports.append('torch.utils.tensorboard')

print()
if failed_imports:
    print(f'ERROR: {len(failed_imports)} package(s) failed: {failed_imports}')
    sys.exit(1)
else:
    print('✓ All packages verified and importable')
" || {
    echo ""
    echo "ERROR: Package verification failed"
    exit 1
}

# ============================================================================
# Final Environment Verification
# ============================================================================
echo ""
echo "============================================================================"
echo "Final Environment Verification"
echo "============================================================================"

python -c "
import sys
print(f'Python version:       {sys.version}')
print(f'Python executable:    {sys.executable}')
"

echo ""
python -c "
import torch
import torchvision
import torchaudio

print('PyTorch Environment:')
print(f'  PyTorch version:    {torch.__version__}')
print(f'  torchvision:        {torchvision.__version__}')
print(f'  torchaudio:         {torchaudio.__version__}')
print(f'  CUDA available:     {torch.cuda.is_available()}')
print(f'  CUDA version:       {torch.version.cuda}')
print(f'  cuDNN version:      {torch.backends.cudnn.version()}')
print(f'  GPU count:          {torch.cuda.device_count()}')

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}:              {torch.cuda.get_device_name(i)}')
        print(f'    Memory:           {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
"

echo ""
echo "Checking critical dependencies..."
python -c "
try:
    import musdb
    print('✓ musdb')
except ImportError as e:
    print(f'✗ musdb: {e}')

try:
    import stempeg
    print('✓ stempeg')
except ImportError as e:
    print(f'✗ stempeg: {e}')

try:
    import numpy
    print('✓ numpy')
except ImportError as e:
    print(f'✗ numpy: {e}')

try:
    import librosa
    print('✓ librosa')
except ImportError as e:
    print(f'✗ librosa: {e}')
" || {
    echo ""
    echo "⚠ WARNING: Some dependencies are missing"
    echo "You may need to install them manually"
}

echo ""
echo "============================================================================"
echo "✓ Environment setup complete!"
echo "============================================================================"

# Display GPU information
echo "============================================================================"
echo "GPU Configuration"
echo "============================================================================"
nvidia-smi

# Set environment variables for optimal H100 performance
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export CUDNN_BENCHMARK=1
export TF32_ENABLED=1  # Enable TF32 for H100
export TF_ENABLE_ONEDNN_OPTS=0  # Disable oneDNN warnings
export PYTHONWARNINGS="ignore::DeprecationWarning:pkg_resources,ignore::UserWarning:stempeg"

# Critical: Ensure conda binaries (ffmpeg, ffprobe) are first in PATH
export PATH="$CONDA_PREFIX/bin:$PATH"

# Ensure LD_LIBRARY_PATH includes conda libraries for ffmpeg
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

echo "[$(date)] Environment variables set:"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "  OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "  PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "  TF_ENABLE_ONEDNN_OPTS=$TF_ENABLE_ONEDNN_OPTS"
echo "  CONDA_PREFIX=$CONDA_PREFIX"
echo "  Using ffmpeg from: $(which ffmpeg)"
echo "  Using ffprobe from: $(which ffprobe)"
echo "  Python from: $(which python)"

# Test ffprobe on a dataset file
echo ""
echo "Testing ffprobe on dataset..."
if [ -d "musdb18/train" ]; then
    FIRST_TRACK=$(ls musdb18/train/*.stem.mp4 2>/dev/null | head -1)
    if [ -n "$FIRST_TRACK" ]; then
        echo "Testing: $FIRST_TRACK"
        if ffprobe "$FIRST_TRACK" 2>&1 | grep -q "Duration"; then
            echo "✓ ffprobe successfully reads .stem.mp4 files"
        else
            echo "⚠ Warning: ffprobe may have issues with .stem.mp4 files"
        fi
    fi
fi

# Start GPU monitoring in background
echo "[$(date)] Starting GPU monitoring..."
nvidia-smi dmon -s muct -d 30 > logs/gpu_monitor_${SLURM_JOB_ID}.log 2>&1 &
GPU_MON_PID=$!

# Start training progress monitor
echo "[$(date)] Starting progress monitor..."
(
    sleep 15
    while true; do
        clear
        echo "============================================================================"
        echo "TRAINING PROGRESS - Job ID: $SLURM_JOB_ID"
        echo "============================================================================"
        echo "Time: $(date)"
        echo "============================================================================"
        tail -n 50 logs/music_sep_${SLURM_JOB_ID}.log 2>/dev/null | grep -E "Epoch|Loss|lr=|it/s|Training|Validation|✓|saved" || echo "Waiting for training output..."
        echo "============================================================================"
        echo "GPU STATUS:"
        nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader 2>/dev/null
        echo "============================================================================"
        sleep 30
    done
) > logs/progress_${SLURM_JOB_ID}.log 2>&1 &
PROGRESS_MON_PID=$!

echo ""
echo "MONITORING COMMANDS:"
echo "  Main log:      tail -f logs/music_sep_${SLURM_JOB_ID}.log"
echo "  Progress:      tail -f logs/progress_${SLURM_JOB_ID}.log"
echo "  GPU stats:     tail -f logs/gpu_monitor_${SLURM_JOB_ID}.log"
echo "  Job status:    squeue -j $SLURM_JOB_ID"
echo "  Cancel job:    scancel $SLURM_JOB_ID"
echo "============================================================================"
echo ""

# Verify dataset exists
echo "[$(date)] Checking dataset..."
if [ ! -d "musdb18/train" ] || [ ! -d "musdb18/test" ]; then
    echo "ERROR: MUSDB18 dataset not found in musdb18/ directory"
    echo "Please ensure dataset is available before training"
    echo "Expected structure:"
    echo "  musdb18/train/"
    echo "  musdb18/test/"
    echo ""
    echo "Current directory: $(pwd)"
    ls -la musdb18/ 2>/dev/null || echo "musdb18/ directory does not exist"
    exit 1
fi

echo "✓ Dataset directories found:"
echo "  Train tracks: $(ls -1 musdb18/train/ 2>/dev/null | wc -l)"
echo "  Test tracks:  $(ls -1 musdb18/test/ 2>/dev/null | wc -l)"

echo "============================================================================"
echo "[$(date)] Starting Training with H100-Optimized Configuration"
echo "============================================================================"
echo ""

# Run training with H100-optimized settings
# With 94GB GPU memory, we can use much larger batch sizes and model configurations
echo ""
echo "Starting training script..."
python scripts/train.py \
    --config config/config_h100.yaml \
    --epochs 100 \
    --batch_size 16 \
    --num_workers 32 \
    --log_dir logs \
    --experiment_name music_sep_h100_$(date +%Y%m%d_%H%M%S) \
    2>&1 | tee -a logs/music_sep_${SLURM_JOB_ID}.log

TRAIN_EXIT_CODE=$?

# Cleanup monitoring processes
echo "[$(date)] Stopping monitors..."
[ -n "$GPU_MON_PID" ] && kill $GPU_MON_PID 2>/dev/null || true
[ -n "$PROGRESS_MON_PID" ] && kill $PROGRESS_MON_PID 2>/dev/null || true

echo "============================================================================"
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "✅ Training completed successfully!"
else
    echo "❌ Training failed with exit code: $TRAIN_EXIT_CODE"
fi
echo "End Time:      $(date)"
echo "Job Duration:  $(squeue -j $SLURM_JOB_ID -h -o "%M" 2>/dev/null || echo 'N/A')"
echo "============================================================================"

# Display final GPU state
echo ""
echo "FINAL GPU STATE:"
nvidia-smi

# Show latest checkpoints
echo ""
echo "SAVED CHECKPOINTS:"
ls -lht checkpoints/ | head -n 10 2>/dev/null || echo "No checkpoints found"

echo ""
echo "LOG FILES:"
ls -lh logs/*${SLURM_JOB_ID}* 2>/dev/null

# Optional: Copy results to backup location on 32TB storage
# BACKUP_DIR="/mnt/storage32tb/music_separation/results_$(date +%Y%m%d)"
# echo ""
# echo "[$(date)] Backing up results to $BACKUP_DIR..."
# mkdir -p $BACKUP_DIR
# rsync -avz --progress checkpoints/ $BACKUP_DIR/checkpoints/
# rsync -avz --progress logs/ $BACKUP_DIR/logs/

echo "============================================================================"
echo "Job completed at $(date)"
echo "============================================================================"

exit $TRAIN_EXIT_CODE
