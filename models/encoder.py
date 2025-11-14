import torch
import torch.nn as nn
import math
from typing import List
from .base_model import BaseEncoder


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for transformers."""
    
    def __init__(self, dim: int, max_seq_len: int = 10000):
        """
        Initialize RoPE.
        
        Args:
            dim: Embedding dimension
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.dim = dim
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary position embedding.
        
        Args:
            x: Input tensor [..., seq_len, dim]
            
        Returns:
            Tensor with rotary position embedding applied
        """
        seq_len = x.shape[-2]
        
        # Create position indices
        pos = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        
        # Compute sinusoids
        sinusoid_inp = torch.outer(pos, self.inv_freq)
        sin, cos = sinusoid_inp.sin(), sinusoid_inp.cos()
        
        # Apply rotary embedding
        x1, x2 = x[..., 0::2], x[..., 1::2]
        
        # Expand sin/cos to match x dimensions
        # x1/x2 shape: [..., seq_len, dim//2]
        # sin/cos shape: [seq_len, dim//2]
        # Need to broadcast properly
        sin = sin.reshape(1, seq_len, -1)  # [1, seq_len, dim//2]
        cos = cos.reshape(1, seq_len, -1)  # [1, seq_len, dim//2]
        
        # Rotate
        rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)
        
        return rotated.flatten(-2)


class BandSplitEncoder(BaseEncoder):
    """Encoder that splits spectrogram into frequency bands."""
    
    def __init__(self, config: dict):
        """
        Initialize band-split encoder.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        model_config = config['model']
        data_config = config['data']
        
        self.n_bands = model_config['n_bands']
        self.hidden_dim = model_config['hidden_dim']
        self.n_fft = data_config['n_fft']
        self.freq_bins = self.n_fft // 2 + 1
        self.band_width = self.freq_bins // self.n_bands
        
        # Band-specific encoders
        self.band_encoders = nn.ModuleList([
            self._create_band_encoder() for _ in range(self.n_bands)
        ])
        
        # Global encoder for full spectrum
        self.global_encoder = self._create_global_encoder()
        
    def _create_band_encoder(self) -> nn.Module:
        """Create encoder for a single frequency band."""
        return nn.Sequential(
            nn.Conv2d(4, self.hidden_dim//4, 3, padding=1),  # 4 = 2 channels * 2 (real/imag)
            nn.BatchNorm2d(self.hidden_dim//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim//4, self.hidden_dim//2, 3, padding=1),
            nn.BatchNorm2d(self.hidden_dim//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim//2, self.hidden_dim, 3, padding=1),
            nn.BatchNorm2d(self.hidden_dim),
            nn.ReLU(inplace=True)
        )
    
    def _create_global_encoder(self) -> nn.Module:
        """Create global encoder for full spectrum context."""
        return nn.Sequential(
            nn.Conv2d(4, 64, 5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((self.n_bands, 1)),  # Pool to match band dimensions, keep single time step
            nn.Conv2d(128, self.hidden_dim, 1),
            nn.BatchNorm2d(self.hidden_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Encode input spectrogram into band features.
        
        Args:
            x: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            List of band features, each [B, hidden_dim, F_band, T]
        """
        batch_size, channels, freq, time, complex_dim = x.shape
        
        # Reshape to [B, C*2, F, T] (real and imag as channels)
        x_real_imag = x.view(batch_size, channels * complex_dim, freq, time)
        
        # Global context
        global_context = self.global_encoder(x_real_imag)  # [B, hidden_dim, n_bands, T]
        
        # Process each frequency band
        band_features = []
        for i, encoder in enumerate(self.band_encoders):
            # Extract frequency band
            start_freq = i * self.band_width
            end_freq = min((i + 1) * self.band_width, freq)
            band_input = x_real_imag[:, :, start_freq:end_freq, :]
            
            # Encode band
            band_feat = encoder(band_input)  # [B, hidden_dim, F_band, T]
            
            # Add global context
            global_feat = global_context[:, :, i:i+1, :].expand_as(band_feat)
            band_feat = band_feat + global_feat * 0.1  # Residual connection with scaling
            
            band_features.append(band_feat)
            
        return band_features


class ConvolutionalEncoder(BaseEncoder):
    """Simple convolutional encoder for comparison."""
    
    def __init__(self, config: dict):
        super().__init__(config)
        
        model_config = config['model']
        self.hidden_dim = model_config['hidden_dim']
        
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.hidden_dim, 3, padding=1),
            nn.BatchNorm2d(self.hidden_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input spectrogram.
        
        Args:
            x: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Encoded features [B, hidden_dim, F, T]
        """
        batch_size, channels, freq, time, complex_dim = x.shape
        x_real_imag = x.view(batch_size, channels * complex_dim, freq, time)
        return self.encoder(x_real_imag)