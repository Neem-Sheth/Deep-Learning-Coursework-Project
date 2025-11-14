import torch
import torchaudio
import numpy as np
import random
from typing import Tuple, Optional


class AudioAugmentation:
    """Audio data augmentation for music source separation."""
    
    def __init__(
        self, 
        pitch_shift_prob: float = 0.3,
        time_stretch_prob: float = 0.3, 
        gain_prob: float = 0.5,
        noise_prob: float = 0.2,
        channel_swap_prob: float = 0.3
    ):
        """
        Initialize audio augmentation.
        
        Args:
            pitch_shift_prob: Probability of applying pitch shift
            time_stretch_prob: Probability of applying time stretch
            gain_prob: Probability of applying gain change
            noise_prob: Probability of adding noise
            channel_swap_prob: Probability of swapping channels
        """
        self.pitch_shift_prob = pitch_shift_prob
        self.time_stretch_prob = time_stretch_prob
        self.gain_prob = gain_prob
        self.noise_prob = noise_prob
        self.channel_swap_prob = channel_swap_prob
        
    def __call__(
        self, 
        mixture: torch.Tensor, 
        sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply augmentation to mixture and sources.
        
        Args:
            mixture: [2, T] stereo mixture
            sources: [4, 2, T] separated sources
            
        Returns:
            Augmented (mixture, sources)
        """
        # Apply same augmentation to mixture and all sources
        if random.random() < self.gain_prob:
            mixture, sources = self._apply_gain(mixture, sources)
            
        if random.random() < self.channel_swap_prob:
            mixture, sources = self._apply_channel_swap(mixture, sources)
            
        if random.random() < self.noise_prob:
            mixture, sources = self._apply_noise(mixture, sources)
            
        # Pitch shift and time stretch are more complex for spectrograms
        # Implement if working with raw audio
        
        return mixture, sources
    
    def _apply_gain(
        self, 
        mixture: torch.Tensor, 
        sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random gain change."""
        gain = random.uniform(0.7, 1.3)
        return mixture * gain, sources * gain
    
    def _apply_channel_swap(
        self, 
        mixture: torch.Tensor, 
        sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly swap left/right channels."""
        if random.random() < 0.5:
            mixture = mixture.flip(0)  # Swap channels
            sources = sources.flip(1)  # Swap channels for all sources
        return mixture, sources
    
    def _apply_noise(
        self, 
        mixture: torch.Tensor, 
        sources: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add small amount of noise."""
        noise_level = random.uniform(0.001, 0.01)
        noise_mix = torch.randn_like(mixture) * noise_level
        noise_src = torch.randn_like(sources) * noise_level
        
        return mixture + noise_mix, sources + noise_src
    
    def pitch_shift(
        self, 
        audio: torch.Tensor, 
        sample_rate: int = 44100,
        max_shift: int = 2
    ) -> torch.Tensor:
        """
        Apply pitch shift (requires librosa).
        
        Args:
            audio: Audio tensor [channels, time]
            sample_rate: Sample rate
            max_shift: Maximum pitch shift in semitones
            
        Returns:
            Pitch-shifted audio
        """
        try:
            import librosa
            
            shift = random.uniform(-max_shift, max_shift)
            audio_np = audio.numpy()
            
            # Apply pitch shift to each channel
            shifted = []
            for ch in range(audio_np.shape[0]):
                shifted_ch = librosa.effects.pitch_shift(
                    audio_np[ch], 
                    sr=sample_rate, 
                    n_steps=shift
                )
                shifted.append(shifted_ch)
                
            return torch.tensor(np.stack(shifted), dtype=audio.dtype)
            
        except ImportError:
            print("Librosa not available for pitch shifting")
            return audio
    
    def time_stretch(
        self, 
        audio: torch.Tensor, 
        max_stretch: float = 0.1
    ) -> torch.Tensor:
        """
        Apply time stretching (requires librosa).
        
        Args:
            audio: Audio tensor [channels, time]
            max_stretch: Maximum stretch factor
            
        Returns:
            Time-stretched audio
        """
        try:
            import librosa
            
            stretch_factor = random.uniform(1-max_stretch, 1+max_stretch)
            audio_np = audio.numpy()
            
            # Apply time stretch to each channel
            stretched = []
            for ch in range(audio_np.shape[0]):
                stretched_ch = librosa.effects.time_stretch(
                    audio_np[ch], 
                    rate=stretch_factor
                )
                # Ensure same length by cropping or padding
                if len(stretched_ch) > audio_np.shape[1]:
                    stretched_ch = stretched_ch[:audio_np.shape[1]]
                elif len(stretched_ch) < audio_np.shape[1]:
                    pad_len = audio_np.shape[1] - len(stretched_ch)
                    stretched_ch = np.pad(stretched_ch, (0, pad_len))
                    
                stretched.append(stretched_ch)
                
            return torch.tensor(np.stack(stretched), dtype=audio.dtype)
            
        except ImportError:
            print("Librosa not available for time stretching")
            return audio


class SpectrogramAugmentation:
    """Spectrogram-specific augmentation techniques."""
    
    def __init__(
        self,
        freq_mask_prob: float = 0.3,
        time_mask_prob: float = 0.3,
        max_freq_mask: int = 20,
        max_time_mask: int = 50
    ):
        """
        Initialize spectrogram augmentation.
        
        Args:
            freq_mask_prob: Probability of frequency masking
            time_mask_prob: Probability of time masking
            max_freq_mask: Maximum frequency bins to mask
            max_time_mask: Maximum time frames to mask
        """
        self.freq_mask_prob = freq_mask_prob
        self.time_mask_prob = time_mask_prob
        self.max_freq_mask = max_freq_mask
        self.max_time_mask = max_time_mask
        
    def __call__(
        self, 
        spec: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply spectrogram augmentation.
        
        Args:
            spec: Spectrogram tensor [..., freq, time, 2]
            
        Returns:
            Augmented spectrogram
        """
        if random.random() < self.freq_mask_prob:
            spec = self._freq_mask(spec)
            
        if random.random() < self.time_mask_prob:
            spec = self._time_mask(spec)
            
        return spec
    
    def _freq_mask(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply frequency masking."""
        freq_bins = spec.shape[-3]
        mask_size = random.randint(1, min(self.max_freq_mask, freq_bins // 10))
        mask_start = random.randint(0, freq_bins - mask_size)
        
        spec = spec.clone()
        spec[..., mask_start:mask_start+mask_size, :, :] = 0
        return spec
    
    def _time_mask(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply time masking."""
        time_frames = spec.shape[-2]
        mask_size = random.randint(1, min(self.max_time_mask, time_frames // 10))
        mask_start = random.randint(0, time_frames - mask_size)
        
        spec = spec.clone()
        spec[..., :, mask_start:mask_start+mask_size, :] = 0
        return spec