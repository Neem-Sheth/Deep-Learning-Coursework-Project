import torch
import torchaudio
import numpy as np
from typing import Dict, Tuple, Optional, Union
import librosa


def load_audio(
    path: str, 
    sample_rate: int = 44100, 
    mono: bool = False
) -> Tuple[torch.Tensor, int]:
    """
    Load audio file.
    
    Args:
        path: Path to audio file
        sample_rate: Target sample rate
        mono: Whether to convert to mono
        
    Returns:
        Tuple of (audio_tensor, sample_rate)
    """
    audio, sr = torchaudio.load(path)
    
    # Resample if needed
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        audio = resampler(audio)
        sr = sample_rate
    
    # Convert to mono if requested
    if mono and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    
    return audio, sr


def save_audio(
    audio: torch.Tensor, 
    path: str, 
    sample_rate: int = 44100,
    normalize: bool = True
):
    """
    Save audio tensor to file.
    
    Args:
        audio: Audio tensor [C, T]
        path: Output path
        sample_rate: Sample rate
        normalize: Whether to normalize audio
    """
    if normalize:
        audio = normalize_audio(audio)
    
    # Ensure audio is on CPU
    audio = audio.cpu()
    
    # Clamp to prevent clipping
    audio = torch.clamp(audio, -1.0, 1.0)
    
    torchaudio.save(path, audio, sample_rate)


def normalize_audio(
    audio: torch.Tensor, 
    target_level: float = -23.0,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Normalize audio to target RMS level in dB.
    
    Args:
        audio: Audio tensor [..., T]
        target_level: Target RMS level in dB
        eps: Small constant for numerical stability
        
    Returns:
        Normalized audio tensor
    """
    # Compute RMS
    rms = torch.sqrt(torch.mean(audio**2, dim=-1, keepdim=True) + eps)
    
    # Compute current level in dB
    current_level = 20 * torch.log10(rms + eps)
    
    # Compute gain
    gain_db = target_level - current_level
    gain_linear = 10 ** (gain_db / 20)
    
    # Apply gain
    normalized_audio = audio * gain_linear
    
    return normalized_audio


def audio_to_spectrogram(
    audio: torch.Tensor, 
    config: Dict,
    return_phase: bool = True
) -> torch.Tensor:
    """
    Convert audio waveform to complex spectrogram.
    
    Args:
        audio: Audio tensor [B, C, T] or [C, T]
        config: Configuration dictionary with STFT parameters
        return_phase: Whether to return phase information
        
    Returns:
        Complex spectrogram [B, C, F, T, 2] or [C, F, T, 2]
    """
    data_config = config.get('data', {})
    
    n_fft = data_config.get('n_fft', 4096)
    hop_length = data_config.get('hop_length', 1024)
    win_length = data_config.get('win_length', 4096)
    
    # Ensure batch dimension
    if audio.dim() == 2:
        audio = audio.unsqueeze(0)
        squeeze_batch = True
    else:
        squeeze_batch = False
    
    batch_size, channels, time_samples = audio.shape
    spectrograms = []
    
    # Process each channel
    for c in range(channels):
        channel_audio = audio[:, c, :]  # [B, T]
        
        # Compute STFT for each item in batch
        batch_specs = []
        for b in range(batch_size):
            spec = torch.stft(
                channel_audio[b],
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=torch.hann_window(win_length, device=audio.device),
                return_complex=True
            )
            batch_specs.append(spec)
        
        # Stack batch spectrograms
        channel_spec = torch.stack(batch_specs, dim=0)  # [B, F, T]
        spectrograms.append(channel_spec)
    
    # Stack channels
    spectrogram = torch.stack(spectrograms, dim=1)  # [B, C, F, T]
    
    # Convert to real representation if requested
    if return_phase:
        spectrogram = torch.view_as_real(spectrogram)  # [B, C, F, T, 2]
    
    # Remove batch dimension if it was added
    if squeeze_batch:
        spectrogram = spectrogram.squeeze(0)
    
    return spectrogram


def spectrogram_to_audio(
    spectrogram: torch.Tensor, 
    config: Dict,
    is_complex: bool = False
) -> torch.Tensor:
    """
    Convert complex spectrogram back to audio waveform.
    
    Args:
        spectrogram: Complex spectrogram [B, C, F, T, 2] or [C, F, T, 2]
        config: Configuration dictionary
        is_complex: Whether input is already complex
        
    Returns:
        Audio waveform [B, C, T] or [C, T]
    """
    data_config = config.get('data', {})
    
    n_fft = data_config.get('n_fft', 4096)
    hop_length = data_config.get('hop_length', 1024) 
    win_length = data_config.get('win_length', 4096)
    
    # Ensure batch dimension
    if spectrogram.dim() == 4:  # [C, F, T, 2]
        spectrogram = spectrogram.unsqueeze(0)
        squeeze_batch = True
    else:
        squeeze_batch = False
    
    # Convert to complex if needed
    if not is_complex:
        if spectrogram.shape[-1] != 2:
            raise ValueError("Last dimension must be 2 for real/imaginary parts")
        complex_spec = torch.complex(spectrogram[..., 0], spectrogram[..., 1])
    else:
        complex_spec = spectrogram
    
    batch_size, channels, freq_bins, time_frames = complex_spec.shape
    audio_channels = []
    
    # Process each channel
    for c in range(channels):
        channel_spec = complex_spec[:, c, :, :]  # [B, F, T]
        
        # Convert each item in batch
        batch_audio = []
        for b in range(batch_size):
            audio = torch.istft(
                channel_spec[b],
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=torch.hann_window(win_length, device=spectrogram.device),
                return_complex=False
            )
            batch_audio.append(audio)
        
        # Stack batch audio
        channel_audio = torch.stack(batch_audio, dim=0)  # [B, T]
        audio_channels.append(channel_audio)
    
    # Stack channels
    audio = torch.stack(audio_channels, dim=1)  # [B, C, T]
    
    # Remove batch dimension if it was added
    if squeeze_batch:
        audio = audio.squeeze(0)
    
    return audio


def compute_spectral_features(
    audio: torch.Tensor,
    sample_rate: int = 44100,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512
) -> Dict[str, torch.Tensor]:
    """
    Compute various spectral features from audio.
    
    Args:
        audio: Audio tensor [C, T]
        sample_rate: Sample rate
        n_mels: Number of mel bands
        n_fft: FFT size
        hop_length: Hop length
        
    Returns:
        Dictionary of spectral features
    """
    features = {}
    
    # Convert to mono for feature extraction
    if audio.shape[0] > 1:
        mono_audio = audio.mean(dim=0)
    else:
        mono_audio = audio.squeeze(0)
    
    # Mel spectrogram
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    mel_spec = mel_transform(mono_audio)
    features['mel_spectrogram'] = mel_spec
    
    # Log mel spectrogram
    features['log_mel_spectrogram'] = torch.log(mel_spec + 1e-8)
    
    # MFCC
    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=sample_rate,
        n_mfcc=13,
        melkwargs={
            'n_fft': n_fft,
            'hop_length': hop_length,
            'n_mels': n_mels
        }
    )
    mfccs = mfcc_transform(mono_audio)
    features['mfcc'] = mfccs
    
    # Spectral centroid
    spec = torch.stft(
        mono_audio, 
        n_fft=n_fft, 
        hop_length=hop_length,
        return_complex=True
    )
    magnitude = torch.abs(spec)
    
    # Compute spectral centroid
    frequencies = torch.linspace(0, sample_rate/2, magnitude.shape[0], device=audio.device)
    spectral_centroid = torch.sum(magnitude * frequencies.unsqueeze(1), dim=0) / (torch.sum(magnitude, dim=0) + 1e-8)
    features['spectral_centroid'] = spectral_centroid
    
    return features


def estimate_pitch(
    audio: torch.Tensor,
    sample_rate: int = 44100,
    frame_length: int = 2048,
    hop_length: int = 512
) -> torch.Tensor:
    """
    Estimate fundamental frequency (pitch) from audio.
    
    Args:
        audio: Audio tensor [T] (mono)
        sample_rate: Sample rate
        frame_length: Frame length for analysis
        hop_length: Hop length
        
    Returns:
        Pitch estimates [n_frames]
    """
    try:
        # Convert to numpy for librosa
        audio_np = audio.cpu().numpy()
        
        # Estimate pitch using librosa
        f0 = librosa.yin(
            audio_np, 
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sample_rate,
            frame_length=frame_length,
            hop_length=hop_length
        )
        
        return torch.tensor(f0, device=audio.device)
        
    except ImportError:
        print("Librosa not available for pitch estimation")
        # Fallback: return zeros
        n_frames = 1 + (len(audio) - frame_length) // hop_length
        return torch.zeros(n_frames, device=audio.device)


def apply_effects(
    audio: torch.Tensor,
    effects: Dict[str, float],
    sample_rate: int = 44100
) -> torch.Tensor:
    """
    Apply audio effects to the signal.
    
    Args:
        audio: Audio tensor [C, T]
        effects: Dictionary of effects and their parameters
        sample_rate: Sample rate
        
    Returns:
        Processed audio
    """
    processed_audio = audio.clone()
    
    # Reverb
    if 'reverb' in effects and effects['reverb'] > 0:
        reverb_amount = effects['reverb']
        # Simple reverb using delay and feedback
        delay_samples = int(0.1 * sample_rate)  # 100ms delay
        if processed_audio.shape[-1] > delay_samples:
            delayed = torch.zeros_like(processed_audio)
            delayed[..., delay_samples:] = processed_audio[..., :-delay_samples]
            processed_audio = processed_audio + reverb_amount * delayed
    
    # Low-pass filter
    if 'lowpass_freq' in effects:
        cutoff = effects['lowpass_freq']
        # Simple low-pass filter (this is a basic implementation)
        # In practice, you'd use a proper filter design
        alpha = min(1.0, cutoff / (sample_rate / 2))
        processed_audio = alpha * processed_audio
    
    # High-pass filter
    if 'highpass_freq' in effects:
        cutoff = effects['highpass_freq']
        alpha = max(0.0, 1.0 - cutoff / (sample_rate / 2))
        processed_audio = alpha * processed_audio
    
    return processed_audio


def check_audio_quality(audio: torch.Tensor, sample_rate: int = 44100) -> Dict[str, float]:
    """
    Check basic audio quality metrics.
    
    Args:
        audio: Audio tensor [C, T]
        sample_rate: Sample rate
        
    Returns:
        Dictionary of quality metrics
    """
    metrics = {}
    
    # RMS level
    rms = torch.sqrt(torch.mean(audio**2))
    metrics['rms_level'] = 20 * torch.log10(rms + 1e-8).item()
    
    # Peak level
    peak = torch.max(torch.abs(audio))
    metrics['peak_level'] = 20 * torch.log10(peak + 1e-8).item()
    
    # Crest factor
    metrics['crest_factor'] = (peak / (rms + 1e-8)).item()
    
    # Dynamic range
    sorted_audio = torch.sort(torch.abs(audio.flatten()), descending=True)[0]
    top_10_percent = int(0.1 * len(sorted_audio))
    bottom_10_percent = int(0.9 * len(sorted_audio))
    
    dynamic_range = sorted_audio[top_10_percent] / (sorted_audio[bottom_10_percent] + 1e-8)
    metrics['dynamic_range_db'] = 20 * torch.log10(dynamic_range).item()
    
    # Clipping detection
    clipped_samples = torch.sum(torch.abs(audio) > 0.99)
    metrics['clipping_percentage'] = (clipped_samples.float() / audio.numel() * 100).item()
    
    return metrics