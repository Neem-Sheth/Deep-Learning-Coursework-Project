import torch
import os
import shutil
from typing import Dict, Any, Optional
from datetime import datetime


class CheckpointManager:
    """Manages model checkpoints with automatic saving and loading."""
    
    def __init__(
        self, 
        checkpoint_dir: str, 
        max_checkpoints: int = 5,
        save_best: bool = True
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            save_best: Whether to save best checkpoint separately
        """
        self.checkpoint_dir = checkpoint_dir
        self.max_checkpoints = max_checkpoints
        self.save_best = save_best
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Track saved checkpoints
        self.saved_checkpoints = []
        self.best_checkpoint_path = None
        
    def save_checkpoint(
        self, 
        checkpoint_data: Dict[str, Any], 
        is_best: bool = False,
        filename: Optional[str] = None
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            checkpoint_data: Dictionary containing model states and metadata
            is_best: Whether this is the best checkpoint
            filename: Custom filename (auto-generated if None)
            
        Returns:
            Path to saved checkpoint
        """
        if filename is None:
            epoch = checkpoint_data.get('epoch', 0)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'checkpoint_epoch_{epoch}_{timestamp}.pt'
        
        checkpoint_path = os.path.join(self.checkpoint_dir, filename)
        
        # Save checkpoint
        torch.save(checkpoint_data, checkpoint_path)
        
        # Track saved checkpoint
        self.saved_checkpoints.append({
            'path': checkpoint_path,
            'epoch': checkpoint_data.get('epoch', 0),
            'loss': checkpoint_data.get('best_loss', float('inf')),
            'timestamp': datetime.now()
        })
        
        # Save best checkpoint separately
        if is_best and self.save_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            shutil.copy2(checkpoint_path, best_path)
            self.best_checkpoint_path = best_path
        
        # Clean up old checkpoints
        self._cleanup_old_checkpoints()
        
        return checkpoint_path
    
    def load_checkpoint(
        self, 
        checkpoint_path: str, 
        device: str = 'cpu'
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            device: Device to load checkpoint on
            
        Returns:
            Loaded checkpoint data
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        return checkpoint
    
    def load_best_checkpoint(self, device: str = 'cpu') -> Optional[Dict[str, Any]]:
        """
        Load the best checkpoint.
        
        Args:
            device: Device to load checkpoint on
            
        Returns:
            Best checkpoint data or None if not available
        """
        if self.best_checkpoint_path and os.path.exists(self.best_checkpoint_path):
            return self.load_checkpoint(self.best_checkpoint_path, device)
        
        # Fallback: find best checkpoint from saved list
        if self.saved_checkpoints:
            best_checkpoint = min(self.saved_checkpoints, key=lambda x: x['loss'])
            return self.load_checkpoint(best_checkpoint['path'], device)
        
        return None
    
    def load_latest_checkpoint(self, device: str = 'cpu') -> Optional[Dict[str, Any]]:
        """
        Load the latest checkpoint.
        
        Args:
            device: Device to load checkpoint on
            
        Returns:
            Latest checkpoint data or None if not available
        """
        if self.saved_checkpoints:
            latest_checkpoint = max(self.saved_checkpoints, key=lambda x: x['epoch'])
            return self.load_checkpoint(latest_checkpoint['path'], device)
        
        return None
    
    def list_checkpoints(self) -> list:
        """
        List all saved checkpoints.
        
        Returns:
            List of checkpoint information
        """
        return self.saved_checkpoints.copy()
    
    def get_checkpoint_info(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Get information about a checkpoint without loading it fully.
        
        Args:
            checkpoint_path: Path to checkpoint
            
        Returns:
            Checkpoint metadata
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        info = {
            'epoch': checkpoint.get('epoch', 'unknown'),
            'loss': checkpoint.get('best_loss', 'unknown'),
            'config': checkpoint.get('config', {}),
            'file_size': os.path.getsize(checkpoint_path) / (1024 * 1024)  # MB
        }
        
        return info
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints to maintain max_checkpoints limit."""
        if len(self.saved_checkpoints) <= self.max_checkpoints:
            return
        
        # Sort by epoch (keep latest)
        self.saved_checkpoints.sort(key=lambda x: x['epoch'])
        
        # Remove oldest checkpoints
        while len(self.saved_checkpoints) > self.max_checkpoints:
            old_checkpoint = self.saved_checkpoints.pop(0)
            if os.path.exists(old_checkpoint['path']):
                os.remove(old_checkpoint['path'])
    
    def delete_checkpoint(self, checkpoint_path: str):
        """
        Delete a specific checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint to delete
        """
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
        
        # Remove from tracking list
        self.saved_checkpoints = [
            cp for cp in self.saved_checkpoints 
            if cp['path'] != checkpoint_path
        ]
    
    def create_checkpoint_data(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        epoch: int,
        loss: float,
        metrics: Dict[str, float],
        config: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """
        Create checkpoint data dictionary.
        
        Args:
            model: PyTorch model
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            epoch: Current epoch
            loss: Current loss
            metrics: Current metrics
            config: Model configuration
            **kwargs: Additional data to save
            
        Returns:
            Checkpoint data dictionary
        """
        checkpoint_data = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_loss': loss,
            'metrics': metrics,
            'config': config,
            'timestamp': datetime.now().isoformat(),
            **kwargs
        }
        
        if scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()
        
        return checkpoint_data
    
    def restore_training_state(
        self,
        checkpoint_data: Dict[str, Any],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    ) -> int:
        """
        Restore training state from checkpoint.
        
        Args:
            checkpoint_data: Loaded checkpoint data
            model: Model to restore
            optimizer: Optimizer to restore
            scheduler: Scheduler to restore
            
        Returns:
            Epoch to resume from
        """
        # Restore model state
        model.load_state_dict(checkpoint_data['model_state_dict'])
        
        # Restore optimizer state
        optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        
        # Restore scheduler state
        if scheduler is not None and 'scheduler_state_dict' in checkpoint_data:
            scheduler.load_state_dict(checkpoint_data['scheduler_state_dict'])
        
        return checkpoint_data.get('epoch', 0)


class ModelCheckpoint:
    """Callback-style checkpoint saver for training loops."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = False,
        save_freq: int = 1,
        verbose: bool = True
    ):
        """
        Initialize model checkpoint callback.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            monitor: Metric to monitor for best model
            mode: 'min' or 'max' for monitored metric
            save_best_only: Only save when metric improves
            save_freq: Frequency of saving (in epochs)
            verbose: Whether to print save messages
        """
        self.checkpoint_dir = checkpoint_dir
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.verbose = verbose
        
        # Initialize best metric
        if mode == 'min':
            self.best_metric = float('inf')
            self.monitor_op = lambda x, y: x < y
        else:
            self.best_metric = -float('inf')
            self.monitor_op = lambda x, y: x > y
        
        # Create checkpoint manager
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    def __call__(
        self,
        epoch: int,
        metrics: Dict[str, float],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        **kwargs
    ):
        """
        Check if checkpoint should be saved and save if needed.
        
        Args:
            epoch: Current epoch
            metrics: Current metrics
            model: Model to save
            optimizer: Optimizer to save
            scheduler: Scheduler to save
            **kwargs: Additional data
        """
        current_metric = metrics.get(self.monitor, None)
        
        if current_metric is None:
            if self.verbose:
                print(f"Warning: {self.monitor} not found in metrics")
            return
        
        # Check if we should save
        should_save = False
        is_best = False
        
        if not self.save_best_only:
            should_save = (epoch % self.save_freq == 0)
        
        # Check if this is the best model
        if self.monitor_op(current_metric, self.best_metric):
            self.best_metric = current_metric
            is_best = True
            should_save = True
        
        if should_save:
            # Create checkpoint data
            checkpoint_data = self.checkpoint_manager.create_checkpoint_data(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                loss=current_metric,
                metrics=metrics,
                config=kwargs.get('config', {}),
                **kwargs
            )
            
            # Save checkpoint
            saved_path = self.checkpoint_manager.save_checkpoint(
                checkpoint_data, is_best=is_best
            )
            
            if self.verbose:
                status = "best" if is_best else "regular"
                print(f"Saved {status} checkpoint: {saved_path}")
                if is_best:
                    print(f"New best {self.monitor}: {current_metric:.6f}")