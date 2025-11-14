#!/usr/bin/env python3
"""
Inference script for music source separation.
"""

import argparse
import sys
import os
import torch
import torchaudio
import yaml
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.hybrid_separator import VocalInstrumentSeparator, HybridBandSplitTransformer
from utils.audio_utils import audio_to_spectrogram, spectrogram_to_audio, load_audio, save_audio


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Separate music sources from audio file')
    
    # Input/Output
    parser.add_argument('--input', type=str, required=True,
                       help='Input audio file or directory')
    parser.add_argument('--output', type=str, default='./separated',
                       help='Output directory for separated sources')
    
    # Model
    parser.add_argument('--config', type=str, required=True,
                       help='Path to model configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint')
    
    # Processing options
    parser.add_argument('--segment_length', type=float, default=10.0,
                       help='Length of audio segments to process (seconds)')
    parser.add_argument('--overlap', type=float, default=0.25,
                       help='Overlap between segments (0.0-1.0)')
    
    # Output options
    parser.add_argument('--format', type=str, default='wav', choices=['wav', 'flac', 'mp3'],
                       help='Output audio format')
    parser.add_argument('--sample_rate', type=int, default=None,
                       help='Output sample rate (uses input rate if not specified)')
    parser.add_argument('--normalize', action='store_true',
                       help='Normalize output audio')
    
    # Hardware
    parser.add_argument('--gpu', type=int, default=None,
                       help='GPU device ID to use')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for processing')
    
    # Debug
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Set GPU device
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.verbose:
        print(f"Using device: {device}")
    
    try:
        # Load configuration and model
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        if args.verbose:
            print("Loading model...")
        
        # Initialize model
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
        
        if args.verbose:
            print(f"✓ Model loaded: {model.__class__.__name__}")
        
        # Process input
        input_path = Path(args.input)
        
        if input_path.is_file():
            # Single file
            audio_files = [input_path]
        elif input_path.is_dir():
            # Directory of files
            audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.aac'}
            audio_files = [
                f for f in input_path.glob('**/*') 
                if f.suffix.lower() in audio_extensions
            ]
        else:
            raise FileNotFoundError(f"Input not found: {args.input}")
        
        if not audio_files:
            print("No audio files found!")
            return
        
        print(f"Processing {len(audio_files)} audio file(s)...")
        
        # Create output directory
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process each file
        for i, audio_file in enumerate(audio_files):
            if args.verbose:
                print(f"\nProcessing ({i+1}/{len(audio_files)}): {audio_file.name}")
            
            try:
                separated_sources = separate_audio_file(
                    audio_file, model, config, device, args
                )
                
                # Save separated sources
                save_separated_sources(
                    separated_sources, audio_file, output_dir, config, args
                )
                
                if args.verbose:
                    print(f"✓ Completed: {audio_file.name}")
                    
            except Exception as e:
                print(f"✗ Error processing {audio_file.name}: {e}")
                continue
        
        print(f"\nSeparation completed! Results saved to: {output_dir}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def separate_audio_file(audio_file, model, config, device, args):
    """Separate sources from a single audio file."""
    # Load audio
    audio, sample_rate = load_audio(
        str(audio_file), 
        sample_rate=config['data']['sample_rate']
    )
    
    # Use original sample rate if not specified
    if args.sample_rate is None:
        output_sample_rate = sample_rate
    else:
        output_sample_rate = args.sample_rate
    
    # Calculate segment parameters
    segment_samples = int(args.segment_length * sample_rate)
    hop_samples = int(segment_samples * (1 - args.overlap))
    
    # Process audio in segments if it's long
    if audio.shape[-1] > segment_samples:
        separated_sources = separate_long_audio(
            audio, model, config, device, segment_samples, hop_samples
        )
    else:
        separated_sources = separate_single_segment(
            audio, model, config, device
        )
    
    return separated_sources


def separate_single_segment(audio, model, config, device):
    """Separate sources from a single audio segment."""
    # Convert to spectrogram
    spectrogram = audio_to_spectrogram(audio.unsqueeze(0), config)
    spectrogram = spectrogram.to(device)
    
    # Separate sources
    with torch.no_grad():
        separated_specs = model(spectrogram)
    
    # Convert back to audio
    separated_sources = {}
    source_names = ['vocals', 'drums', 'bass', 'other']
    
    for i, name in enumerate(source_names[:separated_specs.shape[1]]):
        source_spec = separated_specs[0, i].cpu()  # Remove batch dimension
        source_audio = spectrogram_to_audio(source_spec, config)
        separated_sources[name] = source_audio
    
    return separated_sources


def separate_long_audio(audio, model, config, device, segment_samples, hop_samples):
    """Separate sources from long audio using overlapping segments."""
    channels, total_samples = audio.shape
    source_names = ['vocals', 'drums', 'bass', 'other']
    
    # Initialize output buffers
    separated_audio = {name: torch.zeros_like(audio) for name in source_names}
    weight_buffer = torch.zeros(total_samples)
    
    # Process segments
    start = 0
    while start < total_samples:
        end = min(start + segment_samples, total_samples)
        
        # Extract segment
        segment = audio[:, start:end]
        
        # Pad if necessary
        if segment.shape[-1] < segment_samples:
            pad_length = segment_samples - segment.shape[-1]
            segment = torch.nn.functional.pad(segment, (0, pad_length))
        
        # Separate segment
        segment_sources = separate_single_segment(
            segment, model, config, device
        )
        
        # Create overlap-add weights (Hann window)
        segment_len = end - start
        window = torch.hann_window(segment_len)
        
        # Add to output with weighting
        for name in source_names:
            if name in segment_sources:
                source_segment = segment_sources[name][:, :segment_len]
                separated_audio[name][:, start:end] += source_segment * window
        
        # Update weight buffer
        weight_buffer[start:end] += window
        
        start += hop_samples
    
    # Normalize by weights
    for name in source_names:
        # Avoid division by zero
        weight_buffer = torch.clamp(weight_buffer, min=1e-8)
        separated_audio[name] /= weight_buffer.unsqueeze(0)
    
    return separated_audio


def save_separated_sources(separated_sources, input_file, output_dir, config, args):
    """Save separated sources to files."""
    input_stem = input_file.stem
    
    for source_name, source_audio in separated_sources.items():
        # Create output filename
        output_filename = f"{input_stem}_{source_name}.{args.format}"
        output_path = output_dir / output_filename
        
        # Normalize if requested
        if args.normalize:
            source_audio = source_audio / (torch.max(torch.abs(source_audio)) + 1e-8)
            source_audio = source_audio * 0.95  # Leave some headroom
        
        # Save audio
        sample_rate = args.sample_rate or config['data']['sample_rate']
        
        if args.format == 'wav':
            torchaudio.save(str(output_path), source_audio, sample_rate)
        elif args.format == 'flac':
            torchaudio.save(str(output_path), source_audio, sample_rate, encoding='FLAC')
        elif args.format == 'mp3':
            # Save as WAV first, then convert (requires ffmpeg)
            wav_path = output_path.with_suffix('.wav')
            torchaudio.save(str(wav_path), source_audio, sample_rate)
            
            try:
                import subprocess
                subprocess.run([
                    'ffmpeg', '-i', str(wav_path), '-codec:a', 'mp3', 
                    '-b:a', '192k', str(output_path), '-y'
                ], check=True, capture_output=True)
                wav_path.unlink()  # Remove temporary WAV file
            except (subprocess.CalledProcessError, FileNotFoundError):
                print(f"Warning: Could not convert to MP3. Saved as WAV instead.")
                wav_path.rename(output_path.with_suffix('.wav'))


if __name__ == '__main__':
    main()