#!/usr/bin/env python3
"""
Evaluation script for music source separation model.
"""

import argparse
import sys
import os
import torch
import yaml
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.hybrid_separator import VocalInstrumentSeparator, HybridBandSplitTransformer
from data.dataset import ValidationDataset
from training.validator import Validator
from training.metrics import compute_bss_metrics
from utils.audio_utils import save_audio, spectrogram_to_audio


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate music source separation model')
    
    # Model and data
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, default=None,
                       help='Test dataset directory (overrides config)')
    
    # Evaluation options
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Evaluation batch size')
    parser.add_argument('--save_results', action='store_true',
                       help='Save separated audio files')
    parser.add_argument('--results_dir', type=str, default='./evaluation_results',
                       help='Directory to save results')
    parser.add_argument('--num_examples', type=int, default=10,
                       help='Number of examples to evaluate (-1 for all)')
    
    # Hardware options
    parser.add_argument('--gpu', type=int, default=None,
                       help='GPU device ID to use')
    
    # Output options
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    parser.add_argument('--save_metrics', action='store_true',
                       help='Save metrics to JSON file')
    
    args = parser.parse_args()
    
    # Set GPU device
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override test directory if provided
    if args.test_dir:
        config['paths']['musdb_root'] = args.test_dir
    
    print("=" * 60)
    print("Music Source Separation - Model Evaluation")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print()
    
    try:
        # Load model
        print("Loading model...")
        model_name = config['model'].get('name', 'VocalInstrumentSeparator')
        
        if model_name == 'VocalInstrumentSeparator':
            model = VocalInstrumentSeparator(config)
        elif model_name == 'HybridBandSplitTransformer':
            model = HybridBandSplitTransformer(config)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Load checkpoint
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        print(f"✓ Model loaded: {model.__class__.__name__}")
        print(f"  Parameters: {model.get_num_parameters():,}")
        print(f"  Size: {model.get_model_size_mb():.2f} MB")
        print(f"  Trained for {checkpoint.get('epoch', 'unknown')} epochs")
        print()
        
        # Setup test dataset
        print("Loading test dataset...")
        test_dataset = ValidationDataset(
            musdb_root=config['paths']['musdb_root'],
            config=config
        )
        
        # Limit number of examples if specified
        if args.num_examples > 0:
            indices = list(range(min(args.num_examples, len(test_dataset))))
            test_dataset = torch.utils.data.Subset(test_dataset, indices)
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        print(f"✓ Test dataset loaded: {len(test_dataset)} samples")
        print()
        
        # Initialize validator
        validator = Validator(config, device)
        
        # Create results directory
        if args.save_results:
            os.makedirs(args.results_dir, exist_ok=True)
            print(f"Results will be saved to: {args.results_dir}")
        
        # Run evaluation
        print("Starting evaluation...")
        print("-" * 40)
        
        all_metrics = []
        saved_examples = 0
        max_save = 5 if args.save_results else 0
        
        with torch.no_grad():
            for batch_idx, (mixture_specs, source_specs) in enumerate(test_loader):
                mixture_specs = mixture_specs.to(device)
                source_specs = source_specs.to(device)
                
                # Forward pass
                predictions = model(mixture_specs)
                
                # Compute metrics
                batch_metrics = compute_bss_metrics(
                    predictions, source_specs, mixture_specs,
                    source_names=['vocals', 'drums', 'bass', 'other']
                )
                all_metrics.append(batch_metrics)
                
                if args.verbose:
                    print(f"Batch {batch_idx + 1}/{len(test_loader)}:")
                    for key, value in batch_metrics.items():
                        if 'overall' in key:
                            print(f"  {key}: {value:.4f}")
                
                # Save audio examples
                if args.save_results and saved_examples < max_save:
                    save_separated_audio(
                        mixture_specs[0:1], predictions[0:1], source_specs[0:1],
                        args.results_dir, f'example_{saved_examples}', config
                    )
                    saved_examples += 1
        
        # Compute final metrics
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        
        final_metrics = average_metrics(all_metrics)
        
        # Print results
        source_names = ['vocals', 'drums', 'bass', 'other']
        metric_names = ['si_sdr', 'sdr', 'sir', 'sar']
        
        print("\nPer-source results:")
        print("-" * 40)
        for source in source_names:
            print(f"\n{source.upper()}:")
            for metric in metric_names:
                key = f'{metric}_{source}'
                if key in final_metrics:
                    print(f"  {metric.upper()}: {final_metrics[key]:.4f} dB")
        
        print("\nOverall results:")
        print("-" * 40)
        for metric in metric_names:
            key = f'{metric}_overall'
            if key in final_metrics:
                print(f"{metric.upper()}: {final_metrics[key]:.4f} dB")
        
        # Save metrics to file
        if args.save_metrics:
            import json
            metrics_file = os.path.join(args.results_dir, 'evaluation_metrics.json')
            with open(metrics_file, 'w') as f:
                json.dump(final_metrics, f, indent=2)
            print(f"\n✓ Metrics saved to: {metrics_file}")
        
        print("\n" + "=" * 60)
        print("Evaluation completed successfully!")
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def save_separated_audio(
    mixture_specs, predictions, targets, 
    save_dir, prefix, config
):
    """Save separated audio examples."""
    source_names = ['vocals', 'drums', 'bass', 'other']
    
    try:
        # Convert spectrograms to audio
        mixture_audio = spectrogram_to_audio(mixture_specs.squeeze(0).cpu(), config)
        
        # Save mixture
        save_audio(
            mixture_audio, 
            os.path.join(save_dir, f'{prefix}_mixture.wav'),
            config['data']['sample_rate']
        )
        
        # Save separated sources
        for i, name in enumerate(source_names[:predictions.shape[1]]):
            # Predicted
            pred_spec = predictions[0, i].cpu()  # Remove batch dimension
            pred_audio = spectrogram_to_audio(pred_spec, config)
            save_audio(
                pred_audio,
                os.path.join(save_dir, f'{prefix}_{name}_separated.wav'),
                config['data']['sample_rate']
            )
            
            # Ground truth
            target_spec = targets[0, i].cpu()
            target_audio = spectrogram_to_audio(target_spec, config)
            save_audio(
                target_audio,
                os.path.join(save_dir, f'{prefix}_{name}_target.wav'),
                config['data']['sample_rate']
            )
            
    except Exception as e:
        print(f"Warning: Could not save audio for {prefix}: {e}")


def average_metrics(all_metrics):
    """Average metrics across all batches."""
    if not all_metrics:
        return {}
    
    averaged = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics if key in m]
        if values:
            averaged[key] = sum(values) / len(values)
    
    return averaged


if __name__ == '__main__':
    main()