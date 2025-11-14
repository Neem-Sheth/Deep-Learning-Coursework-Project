import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from .base_model import BaseDecoder


class BandSplitDecoder(BaseDecoder):
    """Decoder that reconstructs spectrograms from band features."""
    
    def __init__(self, config: dict):
        """
        Initialize band-split decoder.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        model_config = config['model']
        data_config = config['data']
        
        self.n_bands = model_config['n_bands']
        self.n_sources = model_config['n_sources']
        self.hidden_dim = model_config['hidden_dim']
        self.n_fft = data_config['n_fft']
        self.freq_bins = self.n_fft // 2 + 1
        self.band_width = self.freq_bins // self.n_bands
        
        # Band-specific decoders for each source
        self.band_decoders = nn.ModuleList([
            nn.ModuleList([
                self._create_band_decoder() for _ in range(self.n_sources)
            ]) for _ in range(self.n_bands)
        ])
        
        # Final output projection
        self.output_projection = nn.ModuleList([
            nn.Conv2d(4, 4, 1) for _ in range(self.n_sources)
        ])
        
    def _create_band_decoder(self) -> nn.Module:
        """Create decoder for a single frequency band and source."""
        return nn.Sequential(
            nn.Conv2d(self.hidden_dim, self.hidden_dim//2, 3, padding=1),
            nn.BatchNorm2d(self.hidden_dim//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim//2, self.hidden_dim//4, 3, padding=1),
            nn.BatchNorm2d(self.hidden_dim//4),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim//4, 4, 3, padding=1),  # 4 = 2 channels * 2 (real/imag)
            nn.Tanh()  # Bounded output for masks
        )
    
    def forward(
        self, 
        band_features: List[torch.Tensor], 
        original_mixture: torch.Tensor
    ) -> torch.Tensor:
        """
        Decode band features to separated spectrograms.
        
        Args:
            band_features: List of band features [B, hidden_dim, F_band, T]
            original_mixture: Original mixture spectrogram [B, C, F, T, 2]
            
        Returns:
            Separated spectrograms [B, n_sources, C, F, T, 2]
        """
        batch_size, channels, freq_bins, time_frames, _ = original_mixture.shape
        
        # Convert original mixture to real/imag format
        original_flat = original_mixture.view(batch_size, channels * 2, freq_bins, time_frames)
        
        # Initialize output tensor
        separated_specs = torch.zeros(
            batch_size, self.n_sources, channels, freq_bins, time_frames, 2,
            device=original_mixture.device, dtype=original_mixture.dtype
        )
        
        # Process each band
        for band_idx, band_feat in enumerate(band_features):
            start_freq = band_idx * self.band_width
            end_freq = min((band_idx + 1) * self.band_width, freq_bins)
            actual_band_width = end_freq - start_freq
            
            # Extract corresponding frequency band from mixture
            mixture_band = original_flat[:, :, start_freq:end_freq, :]
            
            # Generate masks for each source in this band
            for source_idx in range(self.n_sources):
                # Generate mask
                mask = self.band_decoders[band_idx][source_idx](band_feat)
                
                # Resize mask if needed
                if mask.shape[2] != actual_band_width:
                    mask = F.interpolate(
                        mask, size=(actual_band_width, time_frames),
                        mode='bilinear', align_corners=False
                    )
                
                # Apply mask to mixture
                masked_spec = mask * mixture_band
                
                # Convert back to complex format and store
                masked_complex = masked_spec.view(
                    batch_size, channels, actual_band_width, time_frames, 2
                )
                separated_specs[:, source_idx, :, start_freq:end_freq, :, :] = masked_complex
        
        # Apply final output projection per source
        for source_idx in range(self.n_sources):
            source_flat = separated_specs[:, source_idx].view(
                batch_size, channels * 2, freq_bins, time_frames
            )
            source_proj = self.output_projection[source_idx](source_flat)
            separated_specs[:, source_idx] = source_proj.view(
                batch_size, channels, freq_bins, time_frames, 2
            )
        
        return separated_specs


class MaskDecoder(BaseDecoder):
    """Simple mask-based decoder."""
    
    def __init__(self, config: dict):
        super().__init__(config)
        
        model_config = config['model']
        self.n_sources = model_config['n_sources']
        self.hidden_dim = model_config['hidden_dim']
        
        # Mask prediction networks
        self.mask_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.hidden_dim, self.hidden_dim//2, 3, padding=1),
                nn.BatchNorm2d(self.hidden_dim//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.hidden_dim//2, self.hidden_dim//4, 3, padding=1),
                nn.BatchNorm2d(self.hidden_dim//4),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.hidden_dim//4, 4, 3, padding=1),
                nn.Sigmoid()  # Mask values between 0 and 1
            ) for _ in range(self.n_sources)
        ])
    
    def forward(
        self, 
        features: torch.Tensor, 
        original_mixture: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply masks to separate sources.
        
        Args:
            features: Encoded features [B, hidden_dim, F, T]
            original_mixture: Original mixture [B, C, F, T, 2]
            
        Returns:
            Separated spectrograms [B, n_sources, C, F, T, 2]
        """
        batch_size, channels, freq, time, _ = original_mixture.shape
        mixture_flat = original_mixture.view(batch_size, channels * 2, freq, time)
        
        separated_specs = []
        
        for source_idx in range(self.n_sources):
            # Generate mask
            mask = self.mask_networks[source_idx](features)
            
            # Apply mask
            masked = mask * mixture_flat
            
            # Convert back to complex format
            masked_complex = masked.view(batch_size, channels, freq, time, 2)
            separated_specs.append(masked_complex)
        
        return torch.stack(separated_specs, dim=1)


class PhaseAwareDecoder(BaseDecoder):
    """Phase-aware decoder that handles magnitude and phase separately."""
    
    def __init__(self, config: dict):
        super().__init__(config)
        
        model_config = config['model']
        self.n_sources = model_config['n_sources']
        self.hidden_dim = model_config['hidden_dim']
        
        # Magnitude mask networks
        self.magnitude_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.hidden_dim, self.hidden_dim//2, 3, padding=1),
                nn.BatchNorm2d(self.hidden_dim//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.hidden_dim//2, 2, 3, padding=1),  # 2 channels (stereo)
                nn.Sigmoid()
            ) for _ in range(self.n_sources)
        ])
        
        # Phase residual networks
        self.phase_networks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.hidden_dim, self.hidden_dim//2, 3, padding=1),
                nn.BatchNorm2d(self.hidden_dim//2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.hidden_dim//2, 2, 3, padding=1),  # 2 channels (stereo)
                nn.Tanh()  # Phase residual between -1 and 1
            ) for _ in range(self.n_sources)
        ])
    
    def forward(
        self, 
        features: torch.Tensor, 
        original_mixture: torch.Tensor
    ) -> torch.Tensor:
        """
        Separate using magnitude masks and phase residuals.
        
        Args:
            features: Encoded features [B, hidden_dim, F, T]
            original_mixture: Original mixture [B, C, F, T, 2]
            
        Returns:
            Separated spectrograms [B, n_sources, C, F, T, 2]
        """
        batch_size, channels, freq, time, _ = original_mixture.shape
        
        # Convert to magnitude and phase
        mixture_complex = torch.complex(
            original_mixture[..., 0], original_mixture[..., 1]
        )
        mixture_mag = torch.abs(mixture_complex)
        mixture_phase = torch.angle(mixture_complex)
        
        separated_specs = []
        
        for source_idx in range(self.n_sources):
            # Predict magnitude mask
            mag_mask = self.magnitude_networks[source_idx](features)
            
            # Predict phase residual
            phase_residual = self.phase_networks[source_idx](features) * 0.1  # Small residual
            
            # Apply magnitude mask
            separated_mag = mag_mask * mixture_mag
            
            # Apply phase residual
            separated_phase = mixture_phase + phase_residual
            
            # Convert back to complex
            separated_complex = separated_mag * torch.exp(1j * separated_phase)
            separated_real_imag = torch.stack([
                separated_complex.real, separated_complex.imag
            ], dim=-1)
            
            separated_specs.append(separated_real_imag)
        
        return torch.stack(separated_specs, dim=1)