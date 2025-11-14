import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
import os
import time
from tqdm import tqdm
import yaml
from typing import Dict, Any, Optional

from models.hybrid_separator import VocalInstrumentSeparator, HybridBandSplitTransformer
from models.loss_functions import CombinedLoss
from data.dataset import SpectrogramDataset, ValidationDataset
from training.metrics import AudioMetrics, compute_metrics
from training.validator import Validator
from utils.checkpoint import CheckpointManager
from utils.logger import setup_logger
from utils.audio_utils import spectrogram_to_audio


class Trainer:
    """Main trainer class for music source separation."""
    
    def __init__(self, config_path: str):
        """
        Initialize trainer.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Setup logging
        os.makedirs(self.config['paths']['log_dir'], exist_ok=True)
        self.logger = setup_logger('trainer', self.config['paths']['log_dir'])
        
        # Initialize model
        self._setup_model()
        
        # Initialize loss function
        loss_config = self.config.get('loss', {})
        self.criterion = CombinedLoss(
            si_sdr_weight=loss_config.get('si_sdr_weight', 1.0),
            spectral_weight=loss_config.get('spectral_weight', 0.1),
            phase_weight=loss_config.get('phase_weight', 0.05),
            mrstft_weight=loss_config.get('mrstft_weight', 0.1)
        ).to(self.device)
        
        # Initialize optimizer and scheduler
        self._setup_optimizer()
        
        # Initialize data loaders
        self._setup_data_loaders()
        
        # Initialize checkpoint manager
        os.makedirs(self.config['paths']['checkpoint_dir'], exist_ok=True)
        self.checkpoint_manager = CheckpointManager(
            self.config['paths']['checkpoint_dir']
        )
        
        # Initialize tensorboard
        self.writer = SummaryWriter(self.config['paths']['log_dir'])
        
        # Initialize validator
        self.validator = Validator(self.config, self.device)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # Mixed precision training
        self.use_mixed_precision = self.config['training'].get('use_mixed_precision', True)
        if self.use_mixed_precision:
            self.scaler = GradScaler()
            
        # Metrics
        self.metrics = AudioMetrics()
        
        self.logger.info(f"Trainer initialized. Model: {self.model.__class__.__name__}")
        self.logger.info(f"Model parameters: {self.model.get_num_parameters():,}")
        self.logger.info(f"Model size: {self.model.get_model_size_mb():.2f} MB")
        
    def _setup_model(self):
        """Initialize the model."""
        model_name = self.config['model'].get('name', 'VocalInstrumentSeparator')
        
        if model_name == 'VocalInstrumentSeparator':
            self.model = VocalInstrumentSeparator(self.config)
        elif model_name == 'HybridBandSplitTransformer':
            self.model = HybridBandSplitTransformer(self.config)
        else:
            raise ValueError(f"Unknown model: {model_name}")
            
        self.model = self.model.to(self.device)
        
        # Multi-GPU support
        if torch.cuda.device_count() > 1:
            self.logger.info(f"Using {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)
    
    def _setup_optimizer(self):
        """Initialize optimizer and scheduler."""
        training_config = self.config['training']
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config.get('weight_decay', 1e-5)
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=training_config.get('warmup_steps', 1000),
            T_mult=2,
            eta_min=training_config['learning_rate'] * 0.01
        )
        
    def _setup_data_loaders(self):
        """Initialize data loaders."""
        # Training dataset
        train_dataset = SpectrogramDataset(
            musdb_root=self.config['paths']['musdb_root'],
            subset='train',
            config=self.config
        )
        
        # Validation dataset
        val_dataset = ValidationDataset(
            musdb_root=self.config['paths']['musdb_root'],
            config=self.config
        )
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        self.logger.info(f"Training samples: {len(train_dataset)}")
        self.logger.info(f"Validation samples: {len(val_dataset)}")
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_losses = {}
        total_loss = 0.0
        num_batches = 0
        
        # Progress bar
        pbar = tqdm(
            self.train_loader, 
            desc=f'Epoch {self.current_epoch}',
            leave=False
        )
        
        for batch_idx, (mixture_specs, source_specs) in enumerate(pbar):
            # Move to device
            mixture_specs = mixture_specs.to(self.device, non_blocking=True)
            source_specs = source_specs.to(self.device, non_blocking=True)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_mixed_precision:
                with autocast():
                    predictions = self.model(mixture_specs)
                    loss, loss_dict = self.criterion(predictions, source_specs)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                predictions = self.model(mixture_specs)
                loss, loss_dict = self.criterion(predictions, source_specs)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip']
                )
                
                # Optimizer step
                self.optimizer.step()
            
            # Update scheduler
            self.scheduler.step()
            
            # Accumulate losses
            total_loss += loss.item()
            num_batches += 1
            
            # Accumulate loss components
            for key, value in loss_dict.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += value
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
            
            # Log to tensorboard
            if batch_idx % self.config['logging']['log_every'] == 0:
                self.writer.add_scalar('Training/Loss', loss.item(), self.global_step)
                self.writer.add_scalar('Training/LR', self.scheduler.get_last_lr()[0], self.global_step)
                
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f'Training/{key}', value, self.global_step)
            
            self.global_step += 1
        
        # Average losses
        avg_loss = total_loss / num_batches
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        self.logger.info(f'Epoch {self.current_epoch} - Training Loss: {avg_loss:.4f}')
        
        return {'loss': avg_loss, **epoch_losses}
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        return self.validator.validate(self.model, self.val_loader, self.criterion)
    
    def save_checkpoint(self, is_best: bool = False, **kwargs):
        """Save model checkpoint."""
        checkpoint_data = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'best_loss': self.best_loss,
            **kwargs
        }
        
        if self.use_mixed_precision:
            checkpoint_data['scaler_state_dict'] = self.scaler.state_dict()
        
        self.checkpoint_manager.save_checkpoint(checkpoint_data, is_best)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.use_mixed_precision and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.logger.info(f'Loaded checkpoint from epoch {self.current_epoch}')
    
    def train(self):
        """Main training loop."""
        self.logger.info('Starting training...')
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.config['training']['num_epochs']):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate()
            
            # Logging
            self.logger.info(f'Epoch {epoch} completed:')
            self.logger.info(f'  Train Loss: {train_metrics["loss"]:.4f}')
            self.logger.info(f'  Val Loss: {val_metrics["loss"]:.4f}')
            
            # Log to tensorboard
            self.writer.add_scalar('Validation/Loss', val_metrics['loss'], epoch)
            for key, value in val_metrics.items():
                if key != 'loss':
                    self.writer.add_scalar(f'Validation/{key}', value, epoch)
            
            # Check if best model
            is_best = val_metrics['loss'] < self.best_loss
            if is_best:
                self.best_loss = val_metrics['loss']
                self.patience_counter = 0
                self.logger.info(f'New best model! Validation loss: {self.best_loss:.4f}')
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            if epoch % self.config['logging']['save_every'] == 0 or is_best:
                self.save_checkpoint(is_best=is_best, val_metrics=val_metrics)
            
            # Early stopping
            early_stopping_patience = self.config['training']['early_stopping_patience']
            if self.patience_counter >= early_stopping_patience:
                self.logger.info(f'Early stopping triggered after {epoch} epochs')
                break
        
        # Training completed
        total_time = time.time() - start_time
        self.logger.info(f'Training completed in {total_time/3600:.2f} hours')
        
        # Save final checkpoint
        self.save_checkpoint(is_best=False)
        
        # Close tensorboard writer
        self.writer.close()
        
        self.logger.info('Training finished!')
    
    def resume_training(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        self.load_checkpoint(checkpoint_path)
        self.train()