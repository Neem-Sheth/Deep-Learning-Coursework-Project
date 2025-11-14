import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional
from .encoder import RotaryPositionalEmbedding


class MultiHeadAttention(nn.Module):
    """Multi-head attention with optional RoPE."""
    
    def __init__(
        self, 
        hidden_dim: int, 
        n_heads: int, 
        dropout: float = 0.1,
        use_rope: bool = False,
        rope_dim: int = 64
    ):
        """
        Initialize multi-head attention.
        
        Args:
            hidden_dim: Hidden dimension
            n_heads: Number of attention heads
            dropout: Dropout probability
            use_rope: Whether to use rotary position embedding
            rope_dim: Dimension for RoPE
        """
        super().__init__()
        assert hidden_dim % n_heads == 0
        
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Rotary position embedding
        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryPositionalEmbedding(rope_dim)
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, T, C]
            mask: Attention mask [B, T, T] or None
            
        Returns:
            Output tensor [B, T, C]
        """
        B, T, C = x.shape
        
        # Generate Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE if enabled
        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, v)
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Feed-forward network."""
    
    def __init__(self, hidden_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerBlock(nn.Module):
    """Transformer block with pre-normalization."""
    
    def __init__(
        self, 
        hidden_dim: int, 
        n_heads: int, 
        ff_dim: int, 
        dropout: float = 0.1,
        use_rope: bool = False,
        rope_dim: int = 64
    ):
        """
        Initialize transformer block.
        
        Args:
            hidden_dim: Hidden dimension
            n_heads: Number of attention heads
            ff_dim: Feed-forward dimension
            dropout: Dropout probability
            use_rope: Whether to use RoPE
            rope_dim: RoPE dimension
        """
        super().__init__()
        
        self.attention = MultiHeadAttention(
            hidden_dim, n_heads, dropout, use_rope, rope_dim
        )
        self.feed_forward = FeedForward(hidden_dim, ff_dim, dropout)
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with pre-normalization and residual connections.
        
        Args:
            x: Input tensor [B, T, C]
            mask: Attention mask
            
        Returns:
            Output tensor [B, T, C]
        """
        # Self-attention with pre-norm and residual connection
        attn_out = self.attention(self.norm1(x), mask)
        x = x + self.dropout(attn_out)
        
        # Feed-forward with pre-norm and residual connection
        ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        
        return x


class BandSplitTransformer(nn.Module):
    """Transformer that processes frequency bands separately."""
    
    def __init__(
        self, 
        hidden_dim: int, 
        n_heads: int, 
        n_layers: int, 
        ff_dim: int, 
        dropout: float = 0.1,
        use_rope: bool = True,
        rope_dim: int = 64
    ):
        """
        Initialize band-split transformer.
        
        Args:
            hidden_dim: Hidden dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            ff_dim: Feed-forward dimension
            dropout: Dropout probability
            use_rope: Whether to use RoPE
            rope_dim: RoPE dimension
        """
        super().__init__()
        
        self.layers = nn.ModuleList([
            TransformerBlock(
                hidden_dim, n_heads, ff_dim, dropout, use_rope, rope_dim
            ) for _ in range(n_layers)
        ])
        
        # Cross-band attention for information exchange
        self.cross_band_attention = MultiHeadAttention(
            hidden_dim, n_heads, dropout, use_rope, rope_dim
        )
        self.cross_band_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, band_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Process band features through transformer layers.
        
        Args:
            band_features: List of [B, C, F, T] tensors
            
        Returns:
            List of processed band features
        """
        processed_bands = []
        
        # Process each band independently
        for band_feat in band_features:
            B, C, F, T = band_feat.shape
            
            # Reshape for transformer: [B*F, T, C]
            x = band_feat.permute(0, 2, 3, 1).contiguous().view(B*F, T, C)
            
            # Apply transformer layers
            for layer in self.layers:
                x = layer(x)
            
            # Reshape back: [B, C, F, T]
            x = x.view(B, F, T, C).permute(0, 3, 1, 2).contiguous()
            processed_bands.append(x)
        
        # Cross-band information exchange
        if len(processed_bands) > 1:
            processed_bands = self._cross_band_exchange(processed_bands)
        
        return processed_bands
    
    def _cross_band_exchange(
        self, 
        band_features: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """
        Exchange information between frequency bands.
        
        Args:
            band_features: List of band features
            
        Returns:
            List of updated band features
        """
        B, C, _, T = band_features[0].shape
        n_bands = len(band_features)
        
        # Concatenate all bands: [B, n_bands, C, T]
        concat_bands = torch.stack([
            F.adaptive_avg_pool2d(feat, (1, T)).squeeze(2) 
            for feat in band_features
        ], dim=1)
        
        # Reshape for attention: [B*T, n_bands, C]
        concat_reshaped = concat_bands.permute(0, 3, 1, 2).contiguous().view(B*T, n_bands, C)
        
        # Apply cross-band attention
        attended = self.cross_band_attention(self.cross_band_norm(concat_reshaped))
        
        # Reshape back and distribute to bands
        attended = attended.view(B, T, n_bands, C).permute(0, 2, 3, 1)  # [B, n_bands, C, T]
        
        # Add residual connection to original bands
        updated_bands = []
        for i, band_feat in enumerate(band_features):
            band_avg = F.adaptive_avg_pool2d(band_feat, (1, T)).squeeze(2)  # [B, C, T]
            updated_avg = band_avg + attended[:, i] * 0.1  # Small residual
            
            # Broadcast back to original frequency dimension
            F_orig = band_feat.shape[2]
            updated_feat = band_feat + updated_avg.unsqueeze(2).expand(-1, -1, F_orig, -1) * 0.1
            updated_bands.append(updated_feat)
        
        return updated_bands


class DualPathTransformer(nn.Module):
    """Transformer with separate time and frequency processing."""
    
    def __init__(
        self, 
        hidden_dim: int, 
        n_heads: int, 
        n_layers: int, 
        ff_dim: int, 
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Time-axis transformers
        self.time_transformers = nn.ModuleList([
            TransformerBlock(hidden_dim, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        
        # Frequency-axis transformers
        self.freq_transformers = nn.ModuleList([
            TransformerBlock(hidden_dim, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process input with dual-path attention.
        
        Args:
            x: Input tensor [B, C, F, T]
            
        Returns:
            Output tensor [B, C, F, T]
        """
        B, C, F, T = x.shape
        
        for time_layer, freq_layer in zip(self.time_transformers, self.freq_transformers):
            # Time-axis processing
            x_time = x.permute(0, 2, 3, 1).contiguous().view(B*F, T, C)
            x_time = time_layer(x_time)
            x = x_time.view(B, F, T, C).permute(0, 3, 1, 2)
            
            # Frequency-axis processing  
            x_freq = x.permute(0, 3, 2, 1).contiguous().view(B*T, F, C)
            x_freq = freq_layer(x_freq)
            x = x_freq.view(B, T, F, C).permute(0, 3, 2, 1)
        
        return x