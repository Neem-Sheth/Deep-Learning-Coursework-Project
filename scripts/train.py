#!/usr/bin/env python3
"""
Training script for music source separation model.
"""

import argparse
import sys
import os
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.trainer import Trainer


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train music source separation model')
    
    # Configuration
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Training options
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    
    # Hardware options
    parser.add_argument('--gpu', type=int, default=None,
                       help='GPU device ID to use')
    parser.add_argument('--cpu', action='store_true',
                       help='Force CPU training (slow but works with limited GPU memory)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Logging options
    parser.add_argument('--log_dir', type=str, default=None,
                       help='Logging directory (overrides config)')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Experiment name for logging')
    
    # Debugging options
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (smaller dataset)')
    parser.add_argument('--fast_dev_run', action='store_true',
                       help='Run single batch for debugging')
    
    args = parser.parse_args()
    
    # Set GPU device BEFORE any CUDA operations
    if args.cpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # Now check and report device
    if args.cpu:
        print("Forcing CPU training (GPU disabled)")
    elif torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        print("Using CPU (CUDA not available)")
    
    try:
        # Initialize trainer
        print(f"Loading configuration from: {args.config}")
        trainer = Trainer(args.config)
        
        # Override config with command line arguments
        if args.epochs is not None:
            trainer.config['training']['num_epochs'] = args.epochs
            
        if args.batch_size is not None:
            trainer.config['training']['batch_size'] = args.batch_size
            
        if args.lr is not None:
            trainer.config['training']['learning_rate'] = args.lr
            
        if args.log_dir is not None:
            trainer.config['paths']['log_dir'] = args.log_dir
        
        # Debug mode
        if args.debug or args.fast_dev_run:
            print("Running in debug mode")
            trainer.config['training']['num_epochs'] = 2
            trainer.config['training']['batch_size'] = min(2, trainer.config['training']['batch_size'])
        
        # Print configuration
        print("Training Configuration:")
        print(f"  Model: {trainer.config['model']['name']}")
        print(f"  Epochs: {trainer.config['training']['num_epochs']}")
        print(f"  Batch Size: {trainer.config['training']['batch_size']}")
        print(f"  Learning Rate: {trainer.config['training']['learning_rate']}")
        print(f"  Dataset: {trainer.config['paths']['musdb_root']}")
        
        # Resume from checkpoint if specified
        if args.resume:
            print(f"Resuming from checkpoint: {args.resume}")
            trainer.resume_training(args.resume)
        else:
            # Start training from scratch
            trainer.train()
            
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()