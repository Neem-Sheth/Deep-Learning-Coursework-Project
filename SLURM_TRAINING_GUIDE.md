# Training on H100 Infrastructure (172.21.0.10)

## Infrastructure Specs
- **IP Address**: 172.21.0.10
- **Make**: Tyrone
- **GPUs**: 2x NVIDIA H100 (94GB each)
- **CPUs**: 320 cores
- **RAM**: 5120 GB
- **Storage**: 32TB
- **Job Scheduler**: Slurm

## Quick Start

### 1. Connect to the Server
```bash
ssh user@172.21.0.10
```

### 2. Upload Your Project
```bash
# From your local machine
scp -r Project/ user@172.21.0.10:~/music_separation/
```

Or use rsync:
```bash
rsync -avz --progress Project/ user@172.21.0.10:~/music_separation/
```

### 3. Upload Dataset (if not already there)
```bash
# Upload your musdb18 folder
scp -r musdb18/ user@172.21.0.10:~/music_separation/Project/
```

### 4. Submit Training Job
```bash
cd ~/music_separation/Project
chmod +x sbatch_train_music_sep.sh
sbatch sbatch_train_music_sep.sh
```

## Monitoring Your Job

### Check Job Status
```bash
# List your jobs
squeue -u $USER

# Detailed job info
scontrol show job JOBID

# Cancel a job
scancel JOBID
```

### Monitor Training Progress
```bash
# Watch main log
tail -f logs/music_sep_JOBID.log

# Watch live progress
tail -f logs/progress_JOBID.log

# Watch GPU usage
tail -f logs/gpu_monitor_JOBID.log

# Real-time GPU monitoring
watch -n 1 nvidia-smi
```

## Configuration Options

### Default (H100 Optimized)
Uses `config/config_h100.yaml`:
- Batch size: 16
- Hidden dim: 768
- 12 transformer layers
- 16 frequency bands
- 6-second audio segments

### Custom Configuration
Edit `sbatch_train_music_sep.sh` and change:
```bash
python scripts/train.py \
    --config config/config_h100.yaml \  # Your config
    --epochs 100 \
    --batch_size 32 \  # Adjust batch size
    --num_workers 40 \  # More workers
    ...
```

### Using Multiple GPUs (Data Parallel)
To use both H100 GPUs, edit the sbatch script:
```bash
#SBATCH --gres=gpu:h100:2  # Use 2 GPUs

export CUDA_VISIBLE_DEVICES=0,1
```

Then modify the training command to use DDP (if implemented in trainer.py).

## File Locations After Training

```
Project/
├── checkpoints/
│   ├── best_model.pth
│   ├── checkpoint_epoch_10.pth
│   └── last_model.pth
├── logs/
│   ├── music_sep_JOBID.log
│   ├── progress_JOBID.log
│   ├── gpu_monitor_JOBID.log
│   └── trainer_TIMESTAMP.log
└── results/
    └── (evaluation results if run)
```

## Performance Estimates

With H100 (94GB) GPU:
- **Training speed**: ~50-100x faster than your laptop CPU
- **Full 100 epochs**: ~6-12 hours (vs days on CPU)
- **Batch size 16**: ~40-60 seconds per epoch
- **Memory usage**: ~30-50GB (plenty of headroom)

## Common Commands

### Start Training
```bash
sbatch sbatch_train_music_sep.sh
```

### Resume from Checkpoint
Edit the sbatch script:
```bash
python scripts/train.py \
    --resume checkpoints/checkpoint_epoch_50.pth \
    --epochs 100
```

### Check Resource Usage
```bash
# CPU and memory
sstat -j JOBID --format=JobID,MaxRSS,AveCPU

# After job completes
sacct -j JOBID --format=JobID,JobName,Elapsed,MaxRSS,State
```

### Download Results
```bash
# From your local machine
scp -r user@172.21.0.10:~/music_separation/Project/checkpoints ./
scp -r user@172.21.0.10:~/music_separation/Project/logs ./
```

## Troubleshooting

### Job Not Starting
```bash
# Check queue
squeue

# Check job details
scontrol show job JOBID

# Check available resources
sinfo
```

### Out of Memory
- Reduce `batch_size` in config
- Reduce `segment_length`
- Reduce `hidden_dim` or `n_layers`

### Dataset Not Found
```bash
# Verify dataset
cd ~/music_separation/Project
python scripts/download_dataset.py --verify_only --download_dir ./musdb18
```

### Module Not Found
Edit `sbatch_train_music_sep.sh` and adjust module names:
```bash
module load cuda/12.1  # or cuda/11.8
module load python/3.11  # or python/3.10
```

## Backup to 32TB Storage

Uncomment the backup section in `sbatch_train_music_sep.sh`:
```bash
BACKUP_DIR="/mnt/storage32tb/music_separation/results_$(date +%Y%m%d)"
mkdir -p $BACKUP_DIR
rsync -avz checkpoints/ $BACKUP_DIR/checkpoints/
rsync -avz logs/ $BACKUP_DIR/logs/
```

## Advanced: Interactive Session

For debugging, request an interactive GPU session:
```bash
srun --partition=gpu --gres=gpu:h100:1 --cpus-per-task=40 --mem=256G --time=4:00:00 --pty bash

# Then run training directly
python scripts/train.py --config config/config_h100.yaml --fast_dev_run
```

## Expected Output

```
============================================================================
MUSIC SOURCE SEPARATION TRAINING
============================================================================
Job ID:        12345
Node:          node01 (172.21.0.10)
GPU:           1x NVIDIA H100 (94GB)
Started:       2025-11-02 19:00:00
============================================================================

[2025-11-02 19:00:15] Loading modules...
[2025-11-02 19:00:20] Setting up Python environment...
PyTorch version: 2.1.0
CUDA available: True
GPU count: 1

============================================================================
Starting Training with H100-Optimized Configuration
============================================================================

Loaded 100 tracks from MUSDB18 train set
Loaded 50 tracks from MUSDB18 test set
Model parameters: 79,328,272
Model size: 302.77 MB

Epoch 1/100:   [=========>] 100/100 [03:45<00:00,  2.25s/it]
Train Loss: 12.345, Val Loss: 15.678

✅ New best model saved!
...
```

## Contact

For infrastructure issues, contact your system administrator at 172.21.0.10.
