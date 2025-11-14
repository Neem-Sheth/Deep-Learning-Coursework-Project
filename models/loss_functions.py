import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


def si_sdr_loss(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-Invariant Signal-to-Distortion Ratio loss.
    
    Args:
        estimate: Estimated signal [B, ...]
        reference: Reference signal [B, ...]
        eps: Small constant for numerical stability
        
    Returns:
        Negative SI-SDR (for minimization)
    """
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
    signal_power = torch.sum(scaled_reference**2, dim=-1)
    noise_power = torch.sum(noise**2, dim=-1) + eps
    
    si_sdr = 10 * torch.log10(signal_power / noise_power + eps)
    
    return -si_sdr.mean()  # Negative for minimization


def spectral_convergence_loss(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """
    Spectral convergence loss in frequency domain.
    
    Args:
        estimate: Estimated spectrogram
        reference: Reference spectrogram
        
    Returns:
        Spectral convergence loss
    """
    return torch.norm(estimate - reference, p='fro') / (torch.norm(reference, p='fro') + 1e-8)


def multi_resolution_stft_loss(
    estimate: torch.Tensor, 
    reference: torch.Tensor, 
    n_ffts: List[int] = [1024, 2048, 4096],
    hop_lengths: List[int] = None,
    win_lengths: List[int] = None
) -> torch.Tensor:
    """
    Multi-resolution STFT loss.
    
    Args:
        estimate: Estimated waveform [B, C, T]
        reference: Reference waveform [B, C, T]
        n_ffts: List of FFT sizes
        hop_lengths: List of hop lengths (auto if None)
        win_lengths: List of window lengths (auto if None)
        
    Returns:
        Multi-resolution STFT loss
    """
    if hop_lengths is None:
        hop_lengths = [n // 4 for n in n_ffts]
    if win_lengths is None:
        win_lengths = n_ffts.copy()
    
    total_loss = 0.0
    
    for n_fft, hop_length, win_length in zip(n_ffts, hop_lengths, win_lengths):
        # Compute STFT for both signals
        est_spec = torch.stft(
            estimate.view(-1, estimate.shape[-1]), 
            n_fft=n_fft, 
            hop_length=hop_length,
            win_length=win_length,
            window=torch.hann_window(win_length, device=estimate.device),
            return_complex=True
        )
        ref_spec = torch.stft(
            reference.view(-1, reference.shape[-1]), 
            n_fft=n_fft, 
            hop_length=hop_length,
            win_length=win_length,
            window=torch.hann_window(win_length, device=reference.device),
            return_complex=True
        )
        
        # Magnitude loss
        est_mag = torch.abs(est_spec)
        ref_mag = torch.abs(ref_spec)
        mag_loss = F.l1_loss(est_mag, ref_mag)
        
        # Spectral convergence
        sc_loss = spectral_convergence_loss(est_mag, ref_mag)
        
        total_loss += mag_loss + sc_loss
    
    return total_loss / len(n_ffts)


def phase_loss(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """
    Phase loss for complex spectrograms.
    
    Args:
        estimate: Estimated complex spectrogram [B, ..., 2]
        reference: Reference complex spectrogram [B, ..., 2]
        
    Returns:
        Phase loss
    """
    # Convert to complex
    est_complex = torch.complex(estimate[..., 0], estimate[..., 1])
    ref_complex = torch.complex(reference[..., 0], reference[..., 1])
    
    # Compute phase difference
    est_phase = torch.angle(est_complex)
    ref_phase = torch.angle(ref_complex)
    
    # Phase difference with wrapping
    phase_diff = torch.angle(torch.exp(1j * (est_phase - ref_phase)))
    
    return torch.mean(torch.abs(phase_diff))


class CombinedLoss(nn.Module):
    """Combined loss function for music source separation."""
    
    def __init__(
        self,
        si_sdr_weight: float = 1.0,
        spectral_weight: float = 0.1,
        phase_weight: float = 0.05,
        mrstft_weight: float = 0.1,
        use_mrstft: bool = True
    ):
        """
        Initialize combined loss.
        
        Args:
            si_sdr_weight: Weight for SI-SDR loss
            spectral_weight: Weight for spectral convergence loss
            phase_weight: Weight for phase loss
            mrstft_weight: Weight for multi-resolution STFT loss
            use_mrstft: Whether to use multi-resolution STFT loss
        """
        super().__init__()
        self.si_sdr_weight = si_sdr_weight
        self.spectral_weight = spectral_weight
        self.phase_weight = phase_weight
        self.mrstft_weight = mrstft_weight
        self.use_mrstft = use_mrstft
        
    def forward(
        self, 
        estimate_specs: torch.Tensor, 
        reference_specs: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute combined loss.
        
        Args:
            estimate_specs: Estimated spectrograms [B, n_sources, C, F, T, 2]
            reference_specs: Reference spectrograms [B, n_sources, C, F, T, 2]
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        losses = {}
        total_loss = 0.0
        
        # Process each source separately
        source_losses = []
        
        for i in range(estimate_specs.shape[1]):
            est_spec = estimate_specs[:, i]  # [B, C, F, T, 2]
            ref_spec = reference_specs[:, i]  # [B, C, F, T, 2]
            
            # Convert to waveforms for SI-SDR (approximate using ISTFT)
            try:
                # Convert complex spectrograms to waveforms
                est_complex = torch.complex(est_spec[..., 0], est_spec[..., 1])
                ref_complex = torch.complex(ref_spec[..., 0], ref_spec[..., 1])
                
                est_wav = torch.istft(
                    est_complex.mean(dim=1),  # Average channels for mono
                    n_fft=4096, hop_length=1024, win_length=4096,
                    window=torch.hann_window(4096, device=est_spec.device)
                )
                ref_wav = torch.istft(
                    ref_complex.mean(dim=1),  # Average channels for mono
                    n_fft=4096, hop_length=1024, win_length=4096,
                    window=torch.hann_window(4096, device=ref_spec.device)
                )
                
                # SI-SDR loss
                if self.si_sdr_weight > 0:
                    si_sdr = si_sdr_loss(est_wav, ref_wav)
                    losses[f'si_sdr_source_{i}'] = si_sdr.item()
                    total_loss += self.si_sdr_weight * si_sdr
                
                # Multi-resolution STFT loss
                if self.use_mrstft and self.mrstft_weight > 0:
                    mrstft = multi_resolution_stft_loss(
                        est_wav.unsqueeze(1), ref_wav.unsqueeze(1)
                    )
                    losses[f'mrstft_source_{i}'] = mrstft.item()
                    total_loss += self.mrstft_weight * mrstft
                    
            except Exception as e:
                print(f"Warning: Could not compute time-domain losses: {e}")
            
            # Spectral convergence loss
            if self.spectral_weight > 0:
                spec_loss = spectral_convergence_loss(est_spec, ref_spec)
                losses[f'spectral_source_{i}'] = spec_loss.item()
                total_loss += self.spectral_weight * spec_loss
            
            # Phase loss
            if self.phase_weight > 0:
                ph_loss = phase_loss(est_spec, ref_spec)
                losses[f'phase_source_{i}'] = ph_loss.item()
                total_loss += self.phase_weight * ph_loss
        
        losses['total'] = total_loss.item()
        return total_loss, losses


class PerceptualLoss(nn.Module):
    """Perceptual loss using pre-trained features."""
    
    def __init__(self, feature_extractor: str = 'mel'):
        super().__init__()
        self.feature_extractor = feature_extractor
        
        if feature_extractor == 'mel':
            self.mel_transform = nn.Sequential(
                nn.Conv1d(1, 64, 1024, 512),
                nn.ReLU(),
                nn.Conv1d(64, 128, 3, 2, 1),
                nn.ReLU(),
                nn.Conv1d(128, 256, 3, 2, 1),
                nn.ReLU()
            )
    
    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss."""
        if self.feature_extractor == 'mel':
            # Convert to mono and extract features
            est_mono = estimate.mean(dim=1, keepdim=True)
            ref_mono = reference.mean(dim=1, keepdim=True)
            
            est_feat = self.mel_transform(est_mono)
            ref_feat = self.mel_transform(ref_mono)
            
            return F.mse_loss(est_feat, ref_feat)
        
        return torch.tensor(0.0, device=estimate.device)


class AdversarialLoss(nn.Module):
    """Adversarial loss for improved perceptual quality."""
    
    def __init__(self, discriminator: nn.Module):
        super().__init__()
        self.discriminator = discriminator
        
    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Compute adversarial loss."""
        # Discriminator predictions
        est_pred = self.discriminator(estimate)
        ref_pred = self.discriminator(reference)
        
        # Generator loss (fool discriminator)
        gen_loss = F.binary_cross_entropy_with_logits(
            est_pred, torch.ones_like(est_pred)
        )
        
        # Discriminator loss
        disc_loss_real = F.binary_cross_entropy_with_logits(
            ref_pred, torch.ones_like(ref_pred)
        )
        disc_loss_fake = F.binary_cross_entropy_with_logits(
            est_pred.detach(), torch.zeros_like(est_pred)
        )
        disc_loss = (disc_loss_real + disc_loss_fake) / 2
        
        return gen_loss, disc_loss