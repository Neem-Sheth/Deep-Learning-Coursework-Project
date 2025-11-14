import torch
import torch.nn as nn
import abc
from typing import Dict, Any, Tuple


class BaseModel(nn.Module, abc.ABC):
    """Abstract base class for music source separation models."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize base model.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__()
        self.config = config
        self.model_config = config.get('model', {})
        
    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        pass
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size_mb(self) -> float:
        """Get model size in megabytes."""
        param_size = 0
        buffer_size = 0
        
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
            
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
            
        size_mb = (param_size + buffer_size) / 1024**2
        return size_mb
    
    def summary(self) -> None:
        """Print model summary."""
        print(f"Model: {self.__class__.__name__}")
        print(f"Parameters: {self.get_num_parameters():,}")
        print(f"Model size: {self.get_model_size_mb():.2f} MB")
        
    def save_checkpoint(self, path: str, **kwargs) -> None:
        """
        Save model checkpoint.
        
        Args:
            path: Save path
            **kwargs: Additional data to save
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'model_class': self.__class__.__name__,
            **kwargs
        }
        torch.save(checkpoint, path)
        
    @classmethod
    def load_checkpoint(cls, path: str, device: str = 'cpu'):
        """
        Load model from checkpoint.
        
        Args:
            path: Checkpoint path
            device: Device to load model on
            
        Returns:
            Loaded model instance
        """
        checkpoint = torch.load(path, map_location=device)
        config = checkpoint['config']
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model, checkpoint


class BaseEncoder(BaseModel):
    """Base class for encoders."""
    
    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to feature representation."""
        pass


class BaseDecoder(BaseModel):
    """Base class for decoders."""
    
    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode features to output."""
        pass


class BaseSeparator(BaseModel):
    """Base class for source separation models."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.n_sources = self.model_config.get('n_sources', 4)
        self.source_names = ['vocals', 'drums', 'bass', 'other'][:self.n_sources]
        
    @abc.abstractmethod
    def separate(self, mixture: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Separate mixture into sources.
        
        Args:
            mixture: Input mixture tensor
            
        Returns:
            Dictionary mapping source names to separated tensors
        """
        pass
    
    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning stacked sources.
        
        Args:
            mixture: Input mixture
            
        Returns:
            Separated sources tensor [batch, n_sources, ...]
        """
        separated = self.separate(mixture)
        return torch.stack([separated[name] for name in self.source_names], dim=1)