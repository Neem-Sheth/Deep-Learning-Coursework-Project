import logging
import os
import sys
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str, 
    log_dir: str, 
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """
    Setup logger with file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        level: Logging level
        console: Whether to log to console
        
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # File handler
    log_file = os.path.join(log_dir, f'{name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    logger.info(f'Logger initialized: {name}')
    logger.info(f'Log file: {log_file}')
    
    return logger


class TrainingLogger:
    """Advanced logger for training with metrics tracking."""
    
    def __init__(self, log_dir: str, experiment_name: str = 'experiment'):
        """
        Initialize training logger.
        
        Args:
            log_dir: Directory for logs
            experiment_name: Name of the experiment
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        
        # Create experiment directory
        self.exp_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.exp_dir, exist_ok=True)
        
        # Setup main logger
        self.logger = setup_logger(
            f'{experiment_name}_training', 
            self.exp_dir
        )
        
        # Metrics tracking
        self.metrics_history = {
            'train_loss': [],
            'val_loss': [],
            'epoch': [],
            'lr': []
        }
        
        # Best metrics tracking
        self.best_metrics = {}
        
    def log_epoch(
        self, 
        epoch: int, 
        train_metrics: dict, 
        val_metrics: dict,
        lr: float = None
    ):
        """
        Log metrics for an epoch.
        
        Args:
            epoch: Epoch number
            train_metrics: Training metrics
            val_metrics: Validation metrics
            lr: Learning rate
        """
        # Log to console and file
        self.logger.info(f'=== Epoch {epoch} ===')
        
        # Training metrics
        self.logger.info('Training Metrics:')
        for key, value in train_metrics.items():
            self.logger.info(f'  {key}: {value:.6f}')
        
        # Validation metrics
        self.logger.info('Validation Metrics:')
        for key, value in val_metrics.items():
            self.logger.info(f'  {key}: {value:.6f}')
            
        if lr is not None:
            self.logger.info(f'Learning Rate: {lr:.2e}')
        
        # Update history
        self.metrics_history['epoch'].append(epoch)
        self.metrics_history['train_loss'].append(train_metrics.get('loss', 0.0))
        self.metrics_history['val_loss'].append(val_metrics.get('loss', 0.0))
        if lr is not None:
            self.metrics_history['lr'].append(lr)
        
        # Update best metrics
        for key, value in val_metrics.items():
            if key not in self.best_metrics or value < self.best_metrics[key]['value']:
                self.best_metrics[key] = {'value': value, 'epoch': epoch}
        
        # Save metrics to file
        self._save_metrics()
    
    def log_model_info(self, model, config: dict):
        """Log model information."""
        self.logger.info('=== Model Information ===')
        self.logger.info(f'Model Class: {model.__class__.__name__}')
        
        if hasattr(model, 'get_num_parameters'):
            self.logger.info(f'Parameters: {model.get_num_parameters():,}')
        
        if hasattr(model, 'get_model_size_mb'):
            self.logger.info(f'Model Size: {model.get_model_size_mb():.2f} MB')
        
        # Log configuration
        self.logger.info('=== Configuration ===')
        self._log_dict(config, indent=0)
    
    def _log_dict(self, d: dict, indent: int = 0):
        """Recursively log dictionary contents."""
        for key, value in d.items():
            if isinstance(value, dict):
                self.logger.info('  ' * indent + f'{key}:')
                self._log_dict(value, indent + 1)
            else:
                self.logger.info('  ' * indent + f'{key}: {value}')
    
    def _save_metrics(self):
        """Save metrics history to CSV file."""
        import csv
        
        metrics_file = os.path.join(self.exp_dir, 'metrics.csv')
        
        # Prepare data
        fieldnames = list(self.metrics_history.keys())
        max_len = max(len(v) for v in self.metrics_history.values())
        
        # Write CSV
        with open(metrics_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for i in range(max_len):
                row = {}
                for key, values in self.metrics_history.items():
                    row[key] = values[i] if i < len(values) else None
                writer.writerow(row)
    
    def log_best_metrics(self):
        """Log best achieved metrics."""
        self.logger.info('=== Best Metrics ===')
        for key, info in self.best_metrics.items():
            self.logger.info(f'{key}: {info["value"]:.6f} (epoch {info["epoch"]})')
    
    def log_training_start(self, total_epochs: int, dataset_size: int):
        """Log training start information."""
        self.logger.info('=== Training Started ===')
        self.logger.info(f'Total Epochs: {total_epochs}')
        self.logger.info(f'Dataset Size: {dataset_size}')
        self.logger.info(f'Experiment: {self.experiment_name}')
        
    def log_training_end(self, total_time: float):
        """Log training completion information."""
        self.logger.info('=== Training Completed ===')
        self.logger.info(f'Total Time: {total_time/3600:.2f} hours')
        self.log_best_metrics()
    
    def log_checkpoint_save(self, epoch: int, is_best: bool = False):
        """Log checkpoint saving."""
        checkpoint_type = "best" if is_best else "regular"
        self.logger.info(f'Saved {checkpoint_type} checkpoint at epoch {epoch}')
    
    def log_early_stopping(self, epoch: int, patience: int):
        """Log early stopping trigger."""
        self.logger.warning(f'Early stopping triggered at epoch {epoch} (patience: {patience})')


class MetricsLogger:
    """Logger specifically for metrics tracking and visualization."""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.metrics = {}
        
    def add_scalar(self, name: str, value: float, step: int):
        """Add scalar metric."""
        if name not in self.metrics:
            self.metrics[name] = {'values': [], 'steps': []}
        
        self.metrics[name]['values'].append(value)
        self.metrics[name]['steps'].append(step)
    
    def add_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Add multiple scalars."""
        for tag, value in tag_scalar_dict.items():
            self.add_scalar(f'{main_tag}/{tag}', value, step)
    
    def save_metrics(self, filename: str = 'metrics.json'):
        """Save metrics to JSON file."""
        import json
        
        filepath = os.path.join(self.log_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def plot_metrics(self, save_path: Optional[str] = None):
        """Plot metrics using matplotlib."""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            metric_keys = list(self.metrics.keys())[:4]  # Plot first 4 metrics
            
            for i, key in enumerate(metric_keys):
                if i >= 4:
                    break
                    
                steps = self.metrics[key]['steps']
                values = self.metrics[key]['values']
                
                axes[i].plot(steps, values)
                axes[i].set_title(key)
                axes[i].set_xlabel('Step')
                axes[i].set_ylabel('Value')
                axes[i].grid(True)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            else:
                plt.savefig(os.path.join(self.log_dir, 'metrics_plot.png'), 
                           dpi=300, bbox_inches='tight')
            
            plt.close()
            
        except ImportError:
            print("Matplotlib not available for plotting")


def get_logger(name: str) -> logging.Logger:
    """Get existing logger by name."""
    return logging.getLogger(name)