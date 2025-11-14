import torch
import torchaudio
import numpy as np
import random
import os
from torch.utils.data import Dataset
import musdb
import librosa
from typing import Optional, Tuple, Dict, Any


class MUSDBDataset(Dataset):
    """MUSDB18 Dataset for music source separation."""
    
    def __init__(
        self, 
        musdb_root: str, 
        subset: str = 'train', 
        config: Optional[Dict[str, Any]] = None,
        segment_length: Optional[float] = None,
        sample_rate: int = 44100,
        augment: bool = False
    ):
        """
        Initialize MUSDB dataset.
        
        Args:
            musdb_root: Path to MUSDB18 dataset
            subset: 'train' or 'test'
            config: Configuration dictionary
            segment_length: Length of audio segments in seconds
            sample_rate: Audio sample rate
            augment: Whether to apply data augmentation
        """
        self.musdb_root = musdb_root
        self.subset = subset
        self.config = config or {}
        self.sample_rate = sample_rate
        self.augment = augment
        
        # Load dataset
        try:
            self.mus = musdb.DB(root=musdb_root, subsets=subset)
        except Exception as e:
            print(f"Error loading MUSDB18 dataset: {e}")
            print("Please ensure MUSDB18 is properly downloaded and path is correct.")
            raise
            
        # Segment configuration
        if segment_length is None:
            segment_length = config.get('data', {}).get('segment_length', 6.0)
        self.segment_length = int(segment_length * sample_rate)
        
        # Source names mapping
        self.source_names = ['vocals', 'drums', 'bass', 'other']
        
        print(f"Loaded {len(self.mus.tracks)} tracks from MUSDB18 {subset} set")
        
    def __len__(self) -> int:
        return len(self.mus.tracks)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single item from the dataset.
        
        Args:
            idx: Index of the track
            
        Returns:
            Tuple of (mixture, sources) tensors
            mixture: [2, T] stereo mixture
            sources: [4, 2, T] separated sources (vocals, drums, bass, other)
        """
        track = self.mus.tracks[idx]
        
        # Load mixture and sources
        mixture = torch.tensor(track.audio.T, dtype=torch.float32)  # [2, T]
        
        sources = []
        for source_name in self.source_names:
            source_audio = torch.tensor(
                track.targets[source_name].audio.T, 
                dtype=torch.float32
            )  # [2, T]
            sources.append(source_audio)
            
        sources = torch.stack(sources)  # [4, 2, T]
        
        # Apply random cropping if needed
        if mixture.shape[-1] > self.segment_length:
            start = random.randint(0, mixture.shape[-1] - self.segment_length)
            end = start + self.segment_length
            mixture = mixture[..., start:end]
            sources = sources[..., start:end]
        else:
            # Pad if too short
            pad_length = self.segment_length - mixture.shape[-1]
            if pad_length > 0:
                mixture = torch.nn.functional.pad(mixture, (0, pad_length))
                sources = torch.nn.functional.pad(sources, (0, pad_length))
        
        # Data augmentation
        if self.augment and self.subset == 'train':
            mixture, sources = self._apply_augmentation(mixture, sources)
            
        return mixture, sources
    
    def _apply_augmentation(
        self, 
        mixture: torch.Tensor, 
        sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply data augmentation."""
        # Random gain (volume)
        if random.random() < 0.5:
            gain = random.uniform(0.7, 1.3)
            mixture = mixture * gain
            sources = sources * gain
            
        # Random channel swap
        if random.random() < 0.3:
            mixture = mixture.flip(0)
            sources = sources.flip(1)
            
        return mixture, sources


class SpectrogramDataset(Dataset):
    """Dataset that converts audio to spectrograms on-the-fly."""
    
    def __init__(
        self, 
        musdb_root: str, 
        subset: str = 'train', 
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize spectrogram dataset.
        
        Args:
            musdb_root: Path to MUSDB18 dataset
            subset: 'train' or 'test'
            config: Configuration dictionary
        """
        self.base_dataset = MUSDBDataset(
            musdb_root, 
            subset, 
            config,
            augment=(subset == 'train')
        )
        self.config = config or {}
        
        # STFT parameters
        data_config = self.config.get('data', {})
        self.n_fft = data_config.get('n_fft', 4096)
        self.hop_length = data_config.get('hop_length', 1024)
        self.win_length = data_config.get('win_length', 4096)
        
    def __len__(self) -> int:
        return len(self.base_dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get spectrogram representation.
        
        Returns:
            Tuple of (mixture_spec, source_specs)
            mixture_spec: [2, F, T, 2] complex spectrogram
            source_specs: [4, 2, F, T, 2] complex spectrograms for each source
        """
        mixture, sources = self.base_dataset[idx]
        
        # Convert to spectrograms
        mix_spec = self._to_spectrogram(mixture)
        source_specs = torch.stack([
            self._to_spectrogram(src) for src in sources
        ])
        
        return mix_spec, source_specs
    
    def _to_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Convert audio to complex spectrogram.
        
        Args:
            audio: [channels, time] audio tensor
            
        Returns:
            Complex spectrogram [channels, freq, time, 2]
        """
        spec = torch.stft(
            audio, 
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length),
            return_complex=True
        )
        return torch.view_as_real(spec)  # [channels, freq, time, 2]


class ValidationDataset(Dataset):
    """Fixed validation dataset without augmentation."""
    
    def __init__(self, musdb_root: str, config: Dict[str, Any]):
        self.dataset = SpectrogramDataset(
            musdb_root=musdb_root,
            subset='test',
            config=config
        )
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        return self.dataset[idx]