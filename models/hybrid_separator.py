import torch
import torch.nn as nn
from typing import Dict, List
from .base_model import BaseSeparator
from .encoder import BandSplitEncoder
from .decoder import BandSplitDecoder
from .transformer_blocks import BandSplitTransformer


class HybridBandSplitTransformer(BaseSeparator):
    """
    Hybrid BandSplit Transformer for music source separation.
    
    Combines frequency band splitting with transformer attention
    and rotary position embeddings for state-of-the-art separation.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the model.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        model_config = config['model']
        
        self.n_sources = model_config['n_sources']
        self.n_bands = model_config['n_bands']
        self.hidden_dim = model_config['hidden_dim']
        
        # Encoder: splits spectrogram into frequency bands
        self.encoder = BandSplitEncoder(config)
        
        # Transformer: processes each band with attention
        self.transformer = BandSplitTransformer(
            hidden_dim=self.hidden_dim,
            n_heads=model_config['n_heads'],
            n_layers=model_config['n_layers'],
            ff_dim=self.hidden_dim * 4,
            dropout=model_config['dropout'],
            use_rope=model_config.get('use_rope', True),
            rope_dim=model_config.get('rope_dim', 64)
        )
        
        # Decoder: reconstructs separated spectrograms
        self.decoder = BandSplitDecoder(config)
        
    def forward(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Separated spectrograms [B, n_sources, C, F, T, 2]
        """
        # Encode: split into frequency bands
        band_features = self.encoder(mixture_spec)
        
        # Transform: apply attention within and across bands
        processed_features = self.transformer(band_features)
        
        # Decode: reconstruct separated spectrograms
        separated_specs = self.decoder(processed_features, mixture_spec)
        
        return separated_specs
    
    def separate(self, mixture_spec: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Separate mixture into named sources.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Dictionary mapping source names to separated spectrograms
        """
        separated = self.forward(mixture_spec)
        
        return {
            name: separated[:, i] 
            for i, name in enumerate(self.source_names)
        }


class VocalInstrumentSeparator(BaseSeparator):
    """
    Two-stage separator: vocals first, then instruments.
    
    This approach often yields better results by first isolating
    vocals, then separating the remaining instruments.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize two-stage separator.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        # Stage 1: Vocal separation (binary: vocal vs accompaniment)
        vocal_config = config.copy()
        vocal_config['model'] = vocal_config['model'].copy()
        vocal_config['model']['n_sources'] = 2
        self.vocal_separator = HybridBandSplitTransformer(vocal_config)
        
        # Stage 2: Instrument separation (3-way: drums, bass, other)
        inst_config = config.copy()
        inst_config['model'] = inst_config['model'].copy()
        inst_config['model']['n_sources'] = 3
        self.instrument_separator = HybridBandSplitTransformer(inst_config)
        
        # Update source names for full 4-source output
        self.source_names = ['vocals', 'drums', 'bass', 'other']
    
    def forward(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        """
        Two-stage forward pass.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Separated spectrograms [B, 4, C, F, T, 2]
        """
        # Stage 1: Separate vocals from accompaniment
        vocal_output = self.vocal_separator(mixture_spec)
        vocals = vocal_output[:, 0:1]  # [B, 1, C, F, T, 2]
        accompaniment = vocal_output[:, 1:2]  # [B, 1, C, F, T, 2]
        
        # Stage 2: Separate instruments from accompaniment
        inst_output = self.instrument_separator(accompaniment.squeeze(1))
        drums = inst_output[:, 0:1]  # [B, 1, C, F, T, 2]
        bass = inst_output[:, 1:2]   # [B, 1, C, F, T, 2]
        other = inst_output[:, 2:3]  # [B, 1, C, F, T, 2]
        
        # Combine all sources: [B, 4, C, F, T, 2]
        all_sources = torch.cat([vocals, drums, bass, other], dim=1)
        
        return all_sources
    
    def separate(self, mixture_spec: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Two-stage separation with named outputs.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Dictionary with separated sources
        """
        separated = self.forward(mixture_spec)
        
        return {
            'vocals': separated[:, 0],
            'drums': separated[:, 1],
            'bass': separated[:, 2],
            'other': separated[:, 3]
        }


class EnsembleSeparator(BaseSeparator):
    """
    Ensemble of multiple separators for improved performance.
    
    Combines predictions from multiple models using learned weights.
    """
    
    def __init__(self, config: Dict, model_configs: List[Dict]):
        """
        Initialize ensemble separator.
        
        Args:
            config: Base configuration
            model_configs: List of configurations for ensemble models
        """
        super().__init__(config)
        
        # Create ensemble models
        self.models = nn.ModuleList([
            HybridBandSplitTransformer(cfg) for cfg in model_configs
        ])
        
        # Learnable ensemble weights
        self.ensemble_weights = nn.Parameter(
            torch.ones(len(self.models)) / len(self.models)
        )
        
    def forward(self, mixture_spec: torch.Tensor) -> torch.Tensor:
        """
        Ensemble forward pass.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Ensemble separated spectrograms [B, n_sources, C, F, T, 2]
        """
        # Get predictions from all models
        predictions = []
        for model in self.models:
            pred = model(mixture_spec)
            predictions.append(pred)
        
        # Stack predictions
        stacked_preds = torch.stack(predictions, dim=0)  # [n_models, B, n_sources, C, F, T, 2]
        
        # Apply ensemble weights
        weights = torch.softmax(self.ensemble_weights, dim=0)
        weighted_preds = stacked_preds * weights.view(-1, 1, 1, 1, 1, 1, 1)
        
        # Sum weighted predictions
        ensemble_output = torch.sum(weighted_preds, dim=0)
        
        return ensemble_output


class ConditionalSeparator(BaseSeparator):
    """
    Conditional separator that can target specific sources.
    
    Uses conditioning tokens to specify which source to separate.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Base separator
        self.base_model = HybridBandSplitTransformer(config)
        
        # Conditioning embeddings
        self.condition_embeddings = nn.Embedding(
            self.n_sources, self.hidden_dim
        )
        
        # Conditioning projection
        self.condition_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        
    def forward(
        self, 
        mixture_spec: torch.Tensor, 
        condition: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Conditional forward pass.
        
        Args:
            mixture_spec: Complex spectrogram [B, C, F, T, 2]
            condition: Source condition indices [B] or None for all sources
            
        Returns:
            Separated spectrograms
        """
        if condition is None:
            # No conditioning, separate all sources
            return self.base_model(mixture_spec)
        
        # Apply conditioning (simplified implementation)
        # In practice, you'd modify the encoder/decoder to use conditioning
        return self.base_model(mixture_spec)
    
    def separate_conditional(
        self, 
        mixture_spec: torch.Tensor, 
        target_source: str
    ) -> torch.Tensor:
        """
        Separate specific source.
        
        Args:
            mixture_spec: Complex spectrogram
            target_source: Name of target source
            
        Returns:
            Separated target source
        """
        source_idx = self.source_names.index(target_source)
        condition = torch.tensor([source_idx], device=mixture_spec.device)
        
        # Get all separations and return target
        all_separated = self.forward(mixture_spec, condition)
        return all_separated[:, source_idx]