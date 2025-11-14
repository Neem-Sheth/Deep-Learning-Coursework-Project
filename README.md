# Music Source Separation

A state-of-the-art music source separation system using Hybrid BandSplit Transformers with rotary position embeddings. This project implements a novel two-stage approach: vocal separation followed by instrument decomposition.

## Features

- 🎵 **Advanced Architecture**: Hybrid BandSplit Transformer with RoPE
- 🎤 **Two-Stage Separation**: Vocals first, then instruments (drums, bass, other)
- 🚀 **GPU Optimized**: Mixed precision training and efficient inference
- 📊 **Comprehensive Monitoring**: TensorBoard integration and detailed metrics
- 🔧 **Production Ready**: Modular design with proper logging and checkpointing

## Installation

```bash
git clone https://github.com/yourusername/music-source-separation.git
cd music-source-separation
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install -e .
```

## Quick Start

### 1. Download Dataset
```bash
python scripts/download_dataset.py
```

### 2. Train Model
```bash
python scripts/train.py --config config/config.yaml
```

### 3. Run Inference
```bash
python scripts/inference.py --input song.wav --output_dir results --model_path checkpoints/best_model.pt
```

## Architecture

The system uses a novel **Hybrid BandSplit Transformer** architecture:

- **BandSplit Encoder**: Frequency-aware processing with dedicated bands
- **Transformer Blocks**: Multi-head attention with rotary position embeddings
- **Two-Stage Design**: Vocal isolation → instrument separation
- **Multi-Resolution Loss**: SI-SDR + spectral convergence losses

## Performance

Expected results on MUSDB18:
- **Vocals**: 7-9 dB SDR
- **Drums**: 6-8 dB SDR  
- **Bass**: 6-8 dB SDR
- **Other**: 6-8 dB SDR

## Configuration

Edit `config/config.yaml` to customize:
- Model architecture parameters
- Training hyperparameters
- Data preprocessing settings
- Paths and directories

## Project Structure

```
music_source_separation/
├── config/          # Configuration files
├── data/           # Dataset handling and preprocessing
├── models/         # Model architectures and components
├── training/       # Training loop and validation
├── utils/          # Utilities and helper functions
├── scripts/        # Command-line scripts
├── checkpoints/    # Model checkpoints
└── logs/          # Training logs and metrics
```

## Usage Examples

### Training with Custom Config
```bash
python scripts/train.py --config my_config.yaml --gpu 0
```

### Batch Inference
```bash
python scripts/inference.py --input_dir ./songs --output_dir ./separated --model_path best_model.pt
```

### Evaluation
```bash
python scripts/evaluate.py --model_path best_model.pt --test_dir ./test_data
```

## Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (recommended)
- 16GB+ RAM
- MUSDB18 dataset

## License

MIT License - see LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{music_source_separation_2025,
  title={Advanced Music Source Separation using Hybrid BandSplit Transformers},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/music-source-separation}
}
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Acknowledgments

- MUSDB18 dataset creators
- PyTorch team
- Research contributions from Demucs, RoFormer, and BandSplit architectures