import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Any
import time

from training.metrics import AudioMetrics, compute_metrics
from utils.logger import setup_logger


class Validator:
    """Validator class for model evaluation."""
    
    def __init__(self, config: Dict[str, Any], device: torch.device):
        """
        Initialize validator.
        
        Args:
            config: Configuration dictionary
            device: Device to run validation on
        """
        self.config = config
        self.device = device
        self.metrics = AudioMetrics()
        self.logger = setup_logger('validator', config['paths']['log_dir'])
        
    def validate(
        self, 
        model: nn.Module, 
        val_loader: DataLoader, 
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Validate the model on validation set.
        
        Args:
            model: Model to validate
            val_loader: Validation data loader
            criterion: Loss function
            
        Returns:
            Dictionary of validation metrics
        """
        model.eval()
        
        total_loss = 0.0
        all_metrics = []
        num_batches = 0
        
        start_time = time.time()
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validating', leave=False)
            
            for batch_idx, (mixture_specs, source_specs) in enumerate(pbar):
                # Move to device
                mixture_specs = mixture_specs.to(self.device, non_blocking=True)
                source_specs = source_specs.to(self.device, non_blocking=True)
                
                # Forward pass
                predictions = model(mixture_specs)
                loss, loss_dict = criterion(predictions, source_specs)
                
                total_loss += loss.item()
                num_batches += 1
                
                # Compute detailed metrics for a subset of batches
                if batch_idx % 10 == 0:  # Compute detailed metrics every 10 batches
                    batch_metrics = self._compute_batch_metrics(
                        predictions, source_specs
                    )
                    all_metrics.append(batch_metrics)
                
                # Update progress bar
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
        
        # Average losses and metrics
        avg_loss = total_loss / num_batches
        avg_metrics = self._average_metrics(all_metrics)
        avg_metrics['loss'] = avg_loss
        
        val_time = time.time() - start_time
        self.logger.info(f'Validation completed in {val_time:.2f}s')
        self.logger.info(f'Validation Loss: {avg_loss:.4f}')
        
        # Log detailed metrics
        for key, value in avg_metrics.items():
            if key != 'loss':
                self.logger.info(f'Validation {key}: {value:.4f}')
        
        return avg_metrics
    
    def _compute_batch_metrics(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute detailed metrics for a batch.
        
        Args:
            predictions: Predicted spectrograms [B, n_sources, C, F, T, 2]
            targets: Target spectrograms [B, n_sources, C, F, T, 2]
            
        Returns:
            Dictionary of metrics
        """
        batch_metrics = {}
        source_names = ['vocals', 'drums', 'bass', 'other']
        
        # Convert spectrograms to audio for SI-SDR computation
        try:
            for i, source_name in enumerate(source_names[:predictions.shape[1]]):
                # Extract source spectrograms
                pred_spec = predictions[:, i]  # [B, C, F, T, 2]
                target_spec = targets[:, i]    # [B, C, F, T, 2]
                
                # Convert to audio (simplified - using ISTFT)
                pred_audio = self._spec_to_audio(pred_spec)
                target_audio = self._spec_to_audio(target_spec)
                
                # Compute SI-SDR
                si_sdr = self.metrics.si_sdr(pred_audio, target_audio)
                batch_metrics[f'si_sdr_{source_name}'] = si_sdr.item()
                
                # Compute additional metrics
                batch_metrics[f'mse_{source_name}'] = nn.functional.mse_loss(
                    pred_spec, target_spec
                ).item()
                
        except Exception as e:
            self.logger.warning(f"Could not compute detailed metrics: {e}")
            # Fallback to simple MSE
            batch_metrics['mse_overall'] = nn.functional.mse_loss(
                predictions, targets
            ).item()
        
        return batch_metrics
    
    def _spec_to_audio(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Convert complex spectrogram to audio (simplified).
        
        Args:
            spec: Complex spectrogram [B, C, F, T, 2]
            
        Returns:
            Audio waveform [B, C, T_audio]
        """
        # Convert to complex format
        complex_spec = torch.complex(spec[..., 0], spec[..., 1])
        
        # ISTFT to convert to audio
        audio = torch.istft(
            complex_spec.mean(dim=1),  # Average channels
            n_fft=4096,
            hop_length=1024,
            win_length=4096,
            window=torch.hann_window(4096, device=spec.device)
        )
        
        return audio.unsqueeze(1)  # Add channel dimension back
    
    def _average_metrics(self, all_metrics: list) -> Dict[str, float]:
        """Average metrics across all batches."""
        if not all_metrics:
            return {}
        
        avg_metrics = {}
        for key in all_metrics[0].keys():
            values = [metrics[key] for metrics in all_metrics if key in metrics]
            if values:
                avg_metrics[key] = sum(values) / len(values)
        
        return avg_metrics
    
    def evaluate_model(
        self, 
        model: nn.Module, 
        test_loader: DataLoader,
        save_results: bool = False,
        results_dir: str = None
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of the model.
        
        Args:
            model: Model to evaluate
            test_loader: Test data loader
            save_results: Whether to save audio results
            results_dir: Directory to save results
            
        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()
        
        all_metrics = []
        saved_examples = 0
        max_examples = 5 if save_results else 0
        
        self.logger.info('Running comprehensive evaluation...')
        
        with torch.no_grad():
            for batch_idx, (mixture_specs, source_specs) in enumerate(tqdm(test_loader)):
                mixture_specs = mixture_specs.to(self.device)
                source_specs = source_specs.to(self.device)
                
                # Forward pass
                predictions = model(mixture_specs)
                
                # Compute metrics
                batch_metrics = self._compute_batch_metrics(predictions, source_specs)
                all_metrics.append(batch_metrics)
                
                # Save examples if requested
                if save_results and saved_examples < max_examples and results_dir:
                    self._save_audio_examples(
                        mixture_specs[0:1], predictions[0:1], source_specs[0:1],
                        results_dir, f'example_{saved_examples}'
                    )
                    saved_examples += 1
        
        # Average all metrics
        final_metrics = self._average_metrics(all_metrics)
        
        # Log final results
        self.logger.info('=== Evaluation Results ===')
        for key, value in final_metrics.items():
            self.logger.info(f'{key}: {value:.4f}')
        
        return final_metrics
    
    def _save_audio_examples(
        self, 
        mixture_specs: torch.Tensor,
        predictions: torch.Tensor, 
        targets: torch.Tensor,
        save_dir: str, 
        prefix: str
    ):
        """Save audio examples for qualitative evaluation."""
        import os
        import torchaudio
        
        os.makedirs(save_dir, exist_ok=True)
        
        try:
            # Convert spectrograms to audio
            mixture_audio = self._spec_to_audio(mixture_specs.squeeze(0))
            
            # Save mixture
            torchaudio.save(
                os.path.join(save_dir, f'{prefix}_mixture.wav'),
                mixture_audio.squeeze(0).cpu(),
                44100
            )
            
            # Save separated sources
            source_names = ['vocals', 'drums', 'bass', 'other']
            for i, name in enumerate(source_names[:predictions.shape[1]]):
                pred_audio = self._spec_to_audio(predictions[i:i+1].squeeze(0))
                target_audio = self._spec_to_audio(targets[i:i+1].squeeze(0))
                
                torchaudio.save(
                    os.path.join(save_dir, f'{prefix}_{name}_pred.wav'),
                    pred_audio.squeeze(0).cpu(),
                    44100
                )
                torchaudio.save(
                    os.path.join(save_dir, f'{prefix}_{name}_target.wav'),
                    target_audio.squeeze(0).cpu(),
                    44100
                )
                
        except Exception as e:
            self.logger.warning(f"Could not save audio examples: {e}")