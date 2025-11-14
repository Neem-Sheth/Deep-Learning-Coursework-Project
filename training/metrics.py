import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import librosa


class AudioMetrics:
    """Audio quality metrics for source separation evaluation."""
    
    def __init__(self, sample_rate: int = 44100):
        """
        Initialize audio metrics.
        
        Args:
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
    
    def si_sdr(
        self, 
        estimate: torch.Tensor, 
        reference: torch.Tensor, 
        eps: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute Scale-Invariant Signal-to-Distortion Ratio.
        
        Args:
            estimate: Estimated signal [B, C, T] or [B, T]
            reference: Reference signal [B, C, T] or [B, T]
            eps: Small constant for numerical stability
            
        Returns:
            SI-SDR values [B] or scalar
        """
        # Ensure same shape
        if estimate.dim() != reference.dim():
            raise ValueError("Estimate and reference must have same dimensions")
        
        # Flatten all dimensions except batch
        estimate_flat = estimate.view(estimate.shape[0], -1)
        reference_flat = reference.view(reference.shape[0], -1)
        
        # Zero-mean normalization
        estimate_zm = estimate_flat - estimate_flat.mean(dim=-1, keepdim=True)
        reference_zm = reference_flat - reference_flat.mean(dim=-1, keepdim=True)
        
        # Compute optimal scaling factor
        reference_energy = torch.sum(reference_zm**2, dim=-1, keepdim=True) + eps
        optimal_scaling = torch.sum(estimate_zm * reference_zm, dim=-1, keepdim=True) / reference_energy
        
        # Scale reference and compute projection
        scaled_reference = optimal_scaling * reference_zm
        
        # Compute signal and noise components
        noise = estimate_zm - scaled_reference
        
        # Compute SI-SDR
        signal_power = torch.sum(scaled_reference**2, dim=-1) + eps
        noise_power = torch.sum(noise**2, dim=-1) + eps
        
        si_sdr = 10 * torch.log10(signal_power / noise_power)
        
        return si_sdr.mean() if si_sdr.numel() > 1 else si_sdr
    
    def sdr(
        self, 
        estimate: torch.Tensor, 
        reference: torch.Tensor, 
        eps: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute Signal-to-Distortion Ratio.
        
        Args:
            estimate: Estimated signal
            reference: Reference signal
            eps: Small constant for numerical stability
            
        Returns:
            SDR values
        """
        # Flatten
        estimate_flat = estimate.view(estimate.shape[0], -1)
        reference_flat = reference.view(reference.shape[0], -1)
        
        # Compute SDR
        signal_power = torch.sum(reference_flat**2, dim=-1) + eps
        noise_power = torch.sum((estimate_flat - reference_flat)**2, dim=-1) + eps
        
        sdr = 10 * torch.log10(signal_power / noise_power)
        
        return sdr.mean() if sdr.numel() > 1 else sdr
    
    def sir(
        self, 
        estimate: torch.Tensor, 
        reference: torch.Tensor, 
        interference: torch.Tensor,
        eps: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute Signal-to-Interference Ratio.
        
        Args:
            estimate: Estimated signal
            reference: Reference signal (target)
            interference: Interference signals
            eps: Small constant for numerical stability
            
        Returns:
            SIR values
        """
        # Project estimate onto reference and interference subspaces
        estimate_flat = estimate.view(estimate.shape[0], -1)
        reference_flat = reference.view(reference.shape[0], -1)
        interference_flat = interference.view(interference.shape[0], -1)
        
        # Target projection
        ref_energy = torch.sum(reference_flat**2, dim=-1, keepdim=True) + eps
        target_proj = (torch.sum(estimate_flat * reference_flat, dim=-1, keepdim=True) / ref_energy) * reference_flat
        
        # Interference projection
        int_energy = torch.sum(interference_flat**2, dim=-1, keepdim=True) + eps
        interference_proj = (torch.sum(estimate_flat * interference_flat, dim=-1, keepdim=True) / int_energy) * interference_flat
        
        # Compute SIR
        target_power = torch.sum(target_proj**2, dim=-1) + eps
        interference_power = torch.sum(interference_proj**2, dim=-1) + eps
        
        sir = 10 * torch.log10(target_power / interference_power)
        
        return sir.mean() if sir.numel() > 1 else sir
    
    def sar(
        self, 
        estimate: torch.Tensor, 
        reference: torch.Tensor, 
        eps: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute Signal-to-Artifacts Ratio.
        
        Args:
            estimate: Estimated signal
            reference: Reference signal
            eps: Small constant for numerical stability
            
        Returns:
            SAR values
        """
        estimate_flat = estimate.view(estimate.shape[0], -1)
        reference_flat = reference.view(reference.shape[0], -1)
        
        # Artifacts are the difference
        artifacts = estimate_flat - reference_flat
        
        # Compute SAR
        signal_power = torch.sum(reference_flat**2, dim=-1) + eps
        artifact_power = torch.sum(artifacts**2, dim=-1) + eps
        
        sar = 10 * torch.log10(signal_power / artifact_power)
        
        return sar.mean() if sar.numel() > 1 else sar
    
    def stoi(
        self, 
        estimate: np.ndarray, 
        reference: np.ndarray
    ) -> float:
        """
        Compute Short-Time Objective Intelligibility (requires pystoi).
        
        Args:
            estimate: Estimated signal (numpy array)
            reference: Reference signal (numpy array)
            
        Returns:
            STOI score
        """
        try:
            from pystoi import stoi
            return stoi(reference, estimate, self.sample_rate)
        except ImportError:
            print("pystoi not available for STOI computation")
            return 0.0
    
    def pesq(
        self, 
        estimate: np.ndarray, 
        reference: np.ndarray,
        mode: str = 'wb'
    ) -> float:
        """
        Compute PESQ score (requires pesq package).
        
        Args:
            estimate: Estimated signal
            reference: Reference signal
            mode: 'wb' for wideband or 'nb' for narrowband
            
        Returns:
            PESQ score
        """
        try:
            from pesq import pesq
            return pesq(self.sample_rate, reference, estimate, mode)
        except ImportError:
            print("pesq package not available for PESQ computation")
            return 0.0


def compute_metrics(
    predictions: torch.Tensor, 
    targets: torch.Tensor,
    source_names: List[str] = None,
    compute_advanced: bool = False
) -> Dict[str, float]:
    """
    Compute comprehensive metrics for source separation.
    
    Args:
        predictions: Predicted spectrograms [B, n_sources, C, F, T, 2]
        targets: Target spectrograms [B, n_sources, C, F, T, 2]
        source_names: Names of sources
        compute_advanced: Whether to compute advanced metrics (STOI, PESQ)
        
    Returns:
        Dictionary of computed metrics
    """
    if source_names is None:
        source_names = ['vocals', 'drums', 'bass', 'other']
    
    metrics_computer = AudioMetrics()
    all_metrics = {}
    
    # Convert spectrograms to audio for SI-SDR computation
    try:
        for i, source_name in enumerate(source_names[:predictions.shape[1]]):
            pred_spec = predictions[:, i]  # [B, C, F, T, 2]
            target_spec = targets[:, i]    # [B, C, F, T, 2]
            
            # Convert to audio (simplified ISTFT)
            pred_audio = spec_to_audio(pred_spec)
            target_audio = spec_to_audio(target_spec)
            
            # Compute SI-SDR
            si_sdr = metrics_computer.si_sdr(pred_audio, target_audio)
            all_metrics[f'si_sdr_{source_name}'] = si_sdr.item()
            
            # Compute SDR
            sdr = metrics_computer.sdr(pred_audio, target_audio)
            all_metrics[f'sdr_{source_name}'] = sdr.item()
            
            # Compute SAR
            sar = metrics_computer.sar(pred_audio, target_audio)
            all_metrics[f'sar_{source_name}'] = sar.item()
            
            # Compute advanced metrics if requested
            if compute_advanced and i == 0:  # Only for vocals
                pred_np = pred_audio[0, 0].cpu().numpy()
                target_np = target_audio[0, 0].cpu().numpy()
                
                stoi_score = metrics_computer.stoi(pred_np, target_np)
                pesq_score = metrics_computer.pesq(pred_np, target_np)
                
                all_metrics[f'stoi_{source_name}'] = stoi_score
                all_metrics[f'pesq_{source_name}'] = pesq_score
    
    except Exception as e:
        print(f"Warning: Could not compute audio metrics: {e}")
        # Fallback to spectrogram-based metrics
        for i, source_name in enumerate(source_names[:predictions.shape[1]]):
            pred_spec = predictions[:, i]
            target_spec = targets[:, i]
            
            mse = F.mse_loss(pred_spec, target_spec)
            all_metrics[f'mse_{source_name}'] = mse.item()
    
    # Compute overall metrics
    source_si_sdrs = [v for k, v in all_metrics.items() if 'si_sdr_' in k]
    if source_si_sdrs:
        all_metrics['si_sdr_overall'] = np.mean(source_si_sdrs)
    
    source_sdrs = [v for k, v in all_metrics.items() if 'sdr_' in k]
    if source_sdrs:
        all_metrics['sdr_overall'] = np.mean(source_sdrs)
    
    return all_metrics


def spec_to_audio(spec: torch.Tensor) -> torch.Tensor:
    """
    Convert complex spectrogram to audio waveform.
    
    Args:
        spec: Complex spectrogram [B, C, F, T, 2]
        
    Returns:
        Audio waveform [B, C, T_audio]
    """
    # Convert to complex format
    complex_spec = torch.complex(spec[..., 0], spec[..., 1])
    
    # Average channels if stereo
    if complex_spec.shape[1] == 2:
        complex_spec_mono = complex_spec.mean(dim=1)  # [B, F, T]
    else:
        complex_spec_mono = complex_spec.squeeze(1)   # [B, F, T]
    
    # ISTFT to convert to audio
    try:
        audio = torch.istft(
            complex_spec_mono,
            n_fft=4096,
            hop_length=1024,
            win_length=4096,
            window=torch.hann_window(4096, device=spec.device),
            return_complex=False
        )
        
        # Add channel dimension back
        if spec.shape[1] == 2:
            # Duplicate mono to stereo
            audio = audio.unsqueeze(1).expand(-1, 2, -1)
        else:
            audio = audio.unsqueeze(1)
            
    except Exception as e:
        print(f"Warning: ISTFT failed: {e}")
        # Fallback: return zeros
        audio = torch.zeros(spec.shape[0], spec.shape[1], 262144, device=spec.device)
    
    return audio


def compute_bss_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mixture: torch.Tensor,
    source_names: List[str] = None
) -> Dict[str, float]:
    """
    Compute BSS (Blind Source Separation) evaluation metrics.
    
    Args:
        predictions: Separated sources [B, n_sources, ...]
        targets: Ground truth sources [B, n_sources, ...]
        mixture: Original mixture [B, ...]
        source_names: Names of sources
        
    Returns:
        BSS evaluation metrics
    """
    if source_names is None:
        source_names = ['vocals', 'drums', 'bass', 'other']
    
    metrics = {}
    metrics_computer = AudioMetrics()
    
    # Convert to audio if needed
    if predictions.dim() > 3:  # Spectrogram format
        pred_audio = []
        target_audio = []
        
        for i in range(predictions.shape[1]):
            pred_audio.append(spec_to_audio(predictions[:, i]))
            target_audio.append(spec_to_audio(targets[:, i]))
        
        pred_audio = torch.stack(pred_audio, dim=1)  # [B, n_sources, C, T]
        target_audio = torch.stack(target_audio, dim=1)
    else:
        pred_audio = predictions
        target_audio = targets
    
    # Compute metrics for each source
    for i, source_name in enumerate(source_names[:pred_audio.shape[1]]):
        pred_src = pred_audio[:, i]    # [B, C, T]
        target_src = target_audio[:, i]  # [B, C, T]
        
        # Create interference (sum of other sources)
        other_indices = [j for j in range(target_audio.shape[1]) if j != i]
        if other_indices:
            interference = target_audio[:, other_indices].sum(dim=1)  # [B, C, T]
        else:
            interference = torch.zeros_like(target_src)
        
        # Compute BSS metrics
        si_sdr = metrics_computer.si_sdr(pred_src, target_src)
        sdr = metrics_computer.sdr(pred_src, target_src)
        sir = metrics_computer.sir(pred_src, target_src, interference)
        sar = metrics_computer.sar(pred_src, target_src)
        
        metrics[f'si_sdr_{source_name}'] = si_sdr.item()
        metrics[f'sdr_{source_name}'] = sdr.item()
        metrics[f'sir_{source_name}'] = sir.item()
        metrics[f'sar_{source_name}'] = sar.item()
    
    # Compute overall metrics
    for metric_type in ['si_sdr', 'sdr', 'sir', 'sar']:
        values = [v for k, v in metrics.items() if k.startswith(metric_type)]
        if values:
            metrics[f'{metric_type}_overall'] = np.mean(values)
    
    return metrics