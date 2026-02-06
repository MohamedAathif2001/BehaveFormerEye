"""
GazeFormer - Main Command-Line Interface
Run preprocessing, training, and testing from a single script
"""

import argparse
import subprocess
import sys
import os

def main():
    parser = argparse.ArgumentParser(
        description='GazeFormer: Eye Tracking Biometric Authentication',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preprocess data
  python run.py --mode preprocess --input /path/to/data.pickle
  
  # Train model
  python run.py --mode train --epochs 200
  
  # Continue training
  python run.py --mode continue --epochs 300 --initepoch 200 --model checkpoints/best_models/checkpoint_epoch_200.pt
  
  # Test model
  python run.py --mode test --model checkpoints/best_models/best_model.pt
  
  # Generate embeddings and evaluate (creates CSVs and calculates metrics)
  python run.py --mode evaluate --model checkpoints/best_models/best_model.pt
  python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set test
  python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set val
  
  # Re-evaluate from existing embeddings (no model needed)
  python run.py --mode evaluate
  python run.py --mode evaluate --set test
        """
    )
    
    parser.add_argument('--mode', type=str, required=True,
                       choices=['preprocess', 'train', 'continue', 'test', 'evaluate'],
                       help='Mode: preprocess, train, continue, test, or evaluate')
    parser.add_argument('--input', type=str, default=None,
                       help='Input pickle file for preprocessing')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs for training')
    parser.add_argument('--initepoch', type=int, default=0,
                       help='Starting epoch for continuing training')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--set', type=str, default='all',
                       choices=['all', 'val', 'test'],
                       help='Dataset to evaluate: all (generates train/val/test embeddings, evaluates val+test), val (validation only), or test (test only)')
    
    args = parser.parse_args()
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Preprocessing mode
    if args.mode == 'preprocess':
        if args.input is None:
            print("Error: --input required for preprocessing mode")
            print("Usage: python run.py --mode preprocess --input /path/to/data.pickle")
            sys.exit(1)
        
        if not os.path.exists(args.input):
            print(f"Error: Input file not found: {args.input}")
            sys.exit(1)
        
        print(f"Running preprocessing on: {args.input}")
        script_path = os.path.join(base_dir, 'data', 'preprocess.py')
        subprocess.run([sys.executable, script_path, args.input])
    
    # Training mode
    elif args.mode == 'train':
        print("Starting training...")
        script_path = os.path.join(base_dir, 'training', 'train.py')
        
        cmd = [sys.executable, script_path]
        if args.epochs is not None:
            cmd.extend(['--epochs', str(args.epochs)])
        
        subprocess.run(cmd)
    
    # Continue training mode
    elif args.mode == 'continue':
        if args.model is None:
            print("Error: --model required for continue mode")
            print("Usage: python run.py --mode continue --epochs 300 --initepoch 200 --model path/to/checkpoint.pt")
            sys.exit(1)
        
        if not os.path.exists(args.model):
            print(f"Error: Model file not found: {args.model}")
            sys.exit(1)
        
        print(f"Continuing training from: {args.model}")
        script_path = os.path.join(base_dir, 'training', 'train.py')
        
        cmd = [sys.executable, script_path]
        if args.epochs is not None:
            cmd.extend(['--epochs', str(args.epochs)])
        cmd.extend(['--initepoch', str(args.initepoch)])
        cmd.append('--continue')
        cmd.extend(['--model', args.model])
        
        subprocess.run(cmd)
    
    # Testing mode
    elif args.mode == 'test':
        if args.model is None:
            print("Error: --model required for test mode")
            print("Usage: python run.py --mode test --model path/to/model.pt")
            sys.exit(1)
        
        if not os.path.exists(args.model):
            print(f"Error: Model file not found: {args.model}")
            sys.exit(1)
        
        print(f"Testing model: {args.model}")
        script_path = os.path.join(base_dir, 'evaluation', 'test.py')
        
        cmd = [sys.executable, script_path, '--model', args.model]
        subprocess.run(cmd)
    
    # Evaluate mode (save embeddings to CSV and calculate metrics)
    elif args.mode == 'evaluate':
        script_path = os.path.join(base_dir, 'evaluation', 'save_embeddings.py')
        
        if args.model is None:
            # Try to use existing embeddings
            print("No model specified. Attempting to use existing embeddings...")
            cmd = [sys.executable, script_path, '--set', args.set]
            subprocess.run(cmd)
        else:
            # Generate new embeddings from model
            if not os.path.exists(args.model):
                print(f"Error: Model file not found: {args.model}")
                sys.exit(1)
            
            print(f"Generating embeddings and evaluating from model: {args.model}")
            cmd = [sys.executable, script_path, '--model', args.model, '--set', args.set]
            subprocess.run(cmd)

if __name__ == '__main__':
    main()
