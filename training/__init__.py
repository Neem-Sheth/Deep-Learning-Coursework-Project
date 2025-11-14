# Training module for music source separation
__version__ = "1.0.0"

from .trainer import Trainer
from .validator import Validator
from .metrics import AudioMetrics, compute_metrics

__all__ = ["Trainer", "Validator", "AudioMetrics", "compute_metrics"]