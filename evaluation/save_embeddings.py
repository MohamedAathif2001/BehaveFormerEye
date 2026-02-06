"""
GazeFormer - Save Embeddings to CSV and Evaluate
Generates embeddings, saves to CSV, and calculates metrics
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import pickle
import numpy as np
import pandas as pd
import random
import json
from tqdm import tqdm
from models.model import GazeFormer
from evaluation.metrics import (
    calculate_eer, calculate_auc, calculate_d_prime, 
    calculate_rank_accuracy, calculate_tar_at_far,
    calculate_frwi, calculate_fawi
)

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def load_config():
    """Load configuration from config.json"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.json')
    with open(config_path, 'r') as f:
        return json.load(f)

def generate_embeddings_for_csv(model, data_dict, seq_len, device, enrollment_sessions=1):
    """
    Generate embeddings and return in format ready for CSV
    Both enrollment and verification embeddings in one DataFrame
    
    Returns:
        combined_df: DataFrame with all embeddings labeled by type
    """
    model.eval()
    
    all_rows = []
    
    with torch.no_grad():
        for user_id in tqdm(data_dict, desc="Generating embeddings"):
            sessions = sorted(list(data_dict[user_id].keys()))
            
            if len(sessions) < 2:
                continue
            
            # Split into enrollment and verification sessions
            enroll_sessions = sessions[:enrollment_sessions]
            verify_sessions = sessions[enrollment_sessions:]
            
            # Process enrollment sessions
            for session_id in enroll_sessions:
                session_data = data_dict[user_id][session_id]
                
                num_sequences = max(1, len(session_data) // seq_len)
                
                for i in range(num_sequences):
                    start_idx = i * seq_len
                    if start_idx + seq_len <= len(session_data):
                        seq = session_data[start_idx:start_idx + seq_len]
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        emb = model(seq_tensor).squeeze().cpu().numpy()
                        
                        # Create row with type label
                        row = {
                            'user_id': user_id,
                            'session_id': session_id,
                            'sequence_idx': i,
                            'type': 'enrollment'
                        }
                        # Add embedding dimensions
                        for dim_idx, val in enumerate(emb):
                            row[f'embed_dim{dim_idx}'] = val
                        
                        all_rows.append(row)
            
            # Process verification sessions
            for session_id in verify_sessions:
                session_data = data_dict[user_id][session_id]
                
                num_sequences = max(1, len(session_data) // seq_len)
                
                for i in range(num_sequences):
                    start_idx = i * seq_len
                    if start_idx + seq_len <= len(session_data):
                        seq = session_data[start_idx:start_idx + seq_len]
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        emb = model(seq_tensor).squeeze().cpu().numpy()
                        
                        # Create row with type label
                        row = {
                            'user_id': user_id,
                            'session_id': session_id,
                            'sequence_idx': i,
                            'type': 'verification'
                        }
                        # Add embedding dimensions
                        for dim_idx, val in enumerate(emb):
                            row[f'embed_dim{dim_idx}'] = val
                        
                        all_rows.append(row)
    
    combined_df = pd.DataFrame(all_rows)
    
    return combined_df

def calculate_metrics_from_csv(df, set_name="Test", seq_len=None, sampling_rate=None):
    """
    Calculate all metrics from CSV embeddings
    
    Args:
        df: DataFrame with columns [user_id, type, embed_dim0, ...]
        set_name: Name for display (Validation or Test)
        seq_len: Sequence length (number of samples per sequence)
        sampling_rate: Sampling rate in Hz (samples per second)
    """
    print(f"\n{'='*60}")
    print(f"Calculating Metrics for {set_name} Set")
    print(f"{'='*60}")
    
    # Get embedding columns
    embed_cols = [col for col in df.columns if col.startswith('embed_dim')]
    
    # Separate enrollment and verification
    enroll_df = df[df['type'] == 'enrollment'].copy()
    verify_df = df[df['type'] == 'verification'].copy()
    
    print(f"Enrollment embeddings: {len(enroll_df)}")
    print(f"Verification embeddings: {len(verify_df)}")
    
    # Create user templates (average of enrollment embeddings)
    user_templates = {}
    for user_id in enroll_df['user_id'].unique():
        user_enroll = enroll_df[enroll_df['user_id'] == user_id]
        template = user_enroll[embed_cols].values.mean(axis=0)
        user_templates[user_id] = template
    
    print(f"Users with templates: {len(user_templates)}")
    
    # Calculate scores
    genuine_scores = []
    impostor_scores = []
    test_emb_flat = {}
    
    # Calculate sequence duration based on sampling rate
    if seq_len is not None and sampling_rate is not None:
        sequence_duration = seq_len / sampling_rate  # seconds
    else:
        raise ValueError("seq_len and sampling_rate must be provided for FRWI/FAWI calculation")
    
    # For FRWI/FAWI: calculate per user, then average
    per_user_data = {}  # Store per-user scores for FRWI/FAWI
    
    for user_id in tqdm(verify_df['user_id'].unique(), desc="Computing scores"):
        if user_id not in user_templates:
            continue
        
        user_template = user_templates[user_id]
        user_verify = verify_df[verify_df['user_id'] == user_id]
        test_emb_flat[user_id] = []
        
        # Per-user arrays for FRWI/FAWI (genuine first, then impostors)
        user_scores = []
        user_labels = []
        user_periods = []
        
        # Genuine scores (same user) - these come FIRST for continuous session
        for _, row in user_verify.iterrows():
            test_emb = row[embed_cols].values
            distance = np.linalg.norm(test_emb - user_template)
            genuine_scores.append(distance)
            test_emb_flat[user_id].append(test_emb)
            
            # For FRWI/FAWI: genuine scores first
            user_scores.append(distance)
            user_labels.append(1)  # genuine
            user_periods.append(sequence_duration)
        
        # Impostor scores (different users) - use ALL verification sequences
        for impostor_id in user_templates:
            if impostor_id != user_id:
                impostor_template = user_templates[impostor_id]
                
                # Use all verification embeddings for comprehensive evaluation
                for _, row in user_verify.iterrows():
                    test_emb = row[embed_cols].values
                    distance = np.linalg.norm(test_emb - impostor_template)
                    impostor_scores.append(distance)
                    
                    # For FRWI/FAWI: impostor scores after genuine
                    user_scores.append(distance)
                    user_labels.append(0)  # impostor
                    user_periods.append(sequence_duration)
        
        # Store per-user data for FRWI/FAWI calculation
        per_user_data[user_id] = {
            'scores': np.array(user_scores),
            'labels': np.array(user_labels),
            'periods': np.array(user_periods)
        }
    
    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)
    
    print(f"\nGenuine scores: {len(genuine_scores)}")
    print(f"Impostor scores: {len(impostor_scores)}")
    print(f"Users for FRWI/FAWI calculation: {len(per_user_data)}")
    
    # Calculate EER
    print("\nCalculating EER...")
    eer, eer_threshold, far_values, frr_values, thresholds = calculate_eer(
        genuine_scores, impostor_scores
    )
    
    # Calculate metrics at EER threshold
    tar_at_eer = 1 - frr_values[np.argmin(np.abs(far_values - frr_values))]
    
    # Calculate FRWI and FAWI at EER threshold (per user, then average)
    print("Calculating FRWI and FAWI per user...")
    frwi_values = []
    fawi_values = []
    
    for user_id, data in per_user_data.items():
        user_frwi = calculate_frwi(data['scores'], eer_threshold, data['periods'], data['labels'])
        user_fawi = calculate_fawi(data['scores'], eer_threshold, data['periods'], data['labels'])
        frwi_values.append(user_frwi)
        fawi_values.append(user_fawi)
    
    # Average across all users
    frwi = np.mean(frwi_values) if len(frwi_values) > 0 else 0
    fawi = np.mean(fawi_values) if len(fawi_values) > 0 else 0
    
    # Calculate Rank-1 accuracy
    print("Calculating Rank-1 accuracy...")
    rank_1_acc = calculate_rank_accuracy(test_emb_flat, user_templates)
    
    # Calculate AUC
    auc = calculate_auc(far_values, frr_values)
    
    # Calculate D-prime
    d_prime = calculate_d_prime(genuine_scores, impostor_scores)
    
    # Calculate TAR at specific FAR levels
    far_levels = [0.1, 1.0, 10.0]
    tar_at_far = {}
    
    for target_far in far_levels:
        tar, _ = calculate_tar_at_far(far_values, frr_values, thresholds, target_far / 100.0)
        tar_at_far[f'TAR@FAR={target_far}%'] = tar
    
    # Print results
    print(f"\n{'='*60}")
    print(f"{set_name} Set - EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"\nCore Metrics:")
    print(f"  EER (Equal Error Rate):     {eer*100:.2f}%")
    print(f"  EER Threshold:              {eer_threshold:.6f}")
    print(f"  TAR @ EER:                  {tar_at_eer*100:.2f}%")
    print(f"\nIdentification:")
    print(f"  Rank-1 Accuracy:            {rank_1_acc*100:.2f}%")
    print(f"\nDiscriminability:")
    print(f"  AUC (Area Under Curve):     {auc:.4f}")
    print(f"  D-prime:                    {d_prime:.4f}")
    print(f"\nContinuous Authentication (per user, averaged):")
    print(f"  FRWI (avg max time genuine rejected): {frwi:.2f} min")
    print(f"  FAWI (avg max time impostor accepted): {fawi:.2f} min")
    print(f"  Users evaluated: {len(frwi_values)}")
    print(f"\nTAR @ FAR:")
    for far_level, tar_val in tar_at_far.items():
        print(f"  {far_level}:          {tar_val*100:.2f}%")
    print(f"\nScore Statistics:")
    print(f"  Genuine - Mean: {genuine_scores.mean():.4f}, Std: {genuine_scores.std():.4f}")
    print(f"  Impostor - Mean: {impostor_scores.mean():.4f}, Std: {impostor_scores.std():.4f}")
    print(f"{'='*60}\n")
    
    return {
        'EER': eer,
        'TAR_at_EER': tar_at_eer,
        'Rank_1': rank_1_acc,
        'AUC': auc,
        'D_prime': d_prime,
        'FRWI_minutes': frwi,
        'FAWI_minutes': fawi,
        **tar_at_far
    }

def save_embeddings(model_path, eval_set='all'):
    """
    Save embeddings for validation and test sets to CSV files,
    then calculate metrics from the saved embeddings
    
    Args:
        model_path: Path to trained model
        eval_set: Which set to evaluate ('all', 'val', 'test')
    """
    # Load configuration
    config = load_config()
    model_config = config['model']
    data_config = config['data']
    
    # Set random seed
    set_seed(data_config['random_seed'])
    
    seq_len = model_config['seq_len']
    enrollment_sessions = data_config['enrollment_sessions']
    
    print("="*60)
    print("GazeFormer - Generate Embeddings & Evaluate")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Evaluating: {eval_set.upper()}")
    print(f"Sequence Length: {seq_len}")
    print(f"Embedding Dim: {model_config['embedding_dim']}")
    print(f"Enrollment Sessions: {enrollment_sessions}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    # Load only requested datasets
    train_data = None
    val_data = None
    test_data = None
    
    if eval_set == 'all':
        with open(os.path.join(base_dir, data_config['train_path']), 'rb') as f:
            train_data = pickle.load(f)
        print(f"Training users: {len(train_data)}")
    
    if eval_set in ['all', 'val']:
        with open(os.path.join(base_dir, data_config['val_path']), 'rb') as f:
            val_data = pickle.load(f)
        print(f"Validation users: {len(val_data)}")
    
    if eval_set in ['all', 'test']:
        with open(os.path.join(base_dir, data_config['test_path']), 'rb') as f:
            test_data = pickle.load(f)
        print(f"Test users: {len(test_data)}")
    
    # Initialize model
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = GazeFormer(model_config).to(device)
    
    # Load trained weights
    print(f"\nLoading model weights from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Output directory
    output_dir = os.path.join(base_dir, 'embeddings')
    os.makedirs(output_dir, exist_ok=True)
    
    train_df = None
    val_metrics = None
    test_metrics = None
    val_df = None
    test_df = None
    
    # Process training set (generate embeddings only, no metrics)
    if train_data is not None:
        print("\n" + "="*60)
        print("Processing Training Set (Embeddings Only)")
        print("="*60)
        train_df = generate_embeddings_for_csv(
            model, train_data, seq_len, device, enrollment_sessions
        )
        
        train_path = os.path.join(output_dir, 'training_embeddings.csv')
        train_df.to_csv(train_path, index=False)
        
        print(f"\n✓ Saved training embeddings: {train_path}")
        print(f"  Shape: {train_df.shape}")
        print(f"  Enrollment: {len(train_df[train_df['type']=='enrollment'])}")
        print(f"  Verification: {len(train_df[train_df['type']=='verification'])}")
        print("\n  Note: Metrics not calculated for training set (only embeddings saved)")
    
    # Process validation set
    if val_data is not None:
        print("\n" + "="*60)
        print("Processing Validation Set")
        print("="*60)
        val_df = generate_embeddings_for_csv(
            model, val_data, seq_len, device, enrollment_sessions
        )
        
        val_path = os.path.join(output_dir, 'validation_embeddings.csv')
        val_df.to_csv(val_path, index=False)
        
        print(f"\n✓ Saved validation embeddings: {val_path}")
        print(f"  Shape: {val_df.shape}")
        print(f"  Enrollment: {len(val_df[val_df['type']=='enrollment'])}")
        print(f"  Verification: {len(val_df[val_df['type']=='verification'])}")
        
        val_metrics = calculate_metrics_from_csv(
            val_df, "Validation", 
            seq_len=model_config['seq_len'],
            sampling_rate=data_config['sampling_rate']
        )
    
    # Process test set
    if test_data is not None:
        print("\n" + "="*60)
        print("Processing Test Set")
        print("="*60)
        test_df = generate_embeddings_for_csv(
            model, test_data, seq_len, device, enrollment_sessions
        )
        
        test_path = os.path.join(output_dir, 'test_embeddings.csv')
        test_df.to_csv(test_path, index=False)
        
        print(f"\n✓ Saved test embeddings: {test_path}")
        print(f"  Shape: {test_df.shape}")
        print(f"  Enrollment: {len(test_df[test_df['type']=='enrollment'])}")
        print(f"  Verification: {len(test_df[test_df['type']=='verification'])}")
        
        test_metrics = calculate_metrics_from_csv(
            test_df, "Test",
            seq_len=model_config['seq_len'],
            sampling_rate=data_config['sampling_rate']
        )
    
    # Save metrics summary
    metrics_summary = {}
    if val_metrics is not None:
        metrics_summary['validation'] = val_metrics
    if test_metrics is not None:
        metrics_summary['test'] = test_metrics
    
    # Calculate combined metrics if both sets were processed
    if val_df is not None and test_df is not None:
        print("\n" + "="*60)
        print("Calculating Combined Metrics (Validation + Test)")
        print("="*60)
        combined_df = pd.concat([val_df, test_df], ignore_index=True)
        combined_metrics = calculate_metrics_from_csv(
            combined_df, "Combined",
            seq_len=model_config['seq_len'],
            sampling_rate=data_config['sampling_rate']
        )
        metrics_summary['combined'] = combined_metrics
    
    if metrics_summary:
        metrics_path = os.path.join(output_dir, 'metrics_summary.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_summary, f, indent=4)
        
        print(f"\n✓ Saved metrics summary: {metrics_path}")
    
    print(f"\n{'='*60}")
    print("Files Generated:")
    print(f"{'='*60}")
    if train_df is not None:
        print(f"  - training_embeddings.csv (no metrics)")
    if val_df is not None:
        print(f"  - validation_embeddings.csv (with metrics)")
    if test_df is not None:
        print(f"  - test_embeddings.csv (with metrics)")
    if metrics_summary:
        print(f"  - metrics_summary.json")
    print(f"\nLocation: {output_dir}/")
    print(f"{'='*60}")

def evaluate_from_existing_embeddings(eval_set='all'):
    """
    Load existing CSV embeddings and calculate metrics without regenerating
    
    Args:
        eval_set: Which set to evaluate ('all', 'val', 'test')
    """
    # Load configuration
    config = load_config()
    model_config = config['model']
    data_config = config['data']
    
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    output_dir = os.path.join(base_dir, 'embeddings')
    
    val_path = os.path.join(output_dir, 'validation_embeddings.csv')
    test_path = os.path.join(output_dir, 'test_embeddings.csv')
    
    print("="*60)
    print("GazeFormer - Evaluate from Existing Embeddings")
    print("="*60)
    print(f"Evaluating: {eval_set.upper()}")
    
    val_metrics = None
    test_metrics = None
    val_df = None
    test_df = None
    
    # Check validation set
    if eval_set in ['all', 'val']:
        if not os.path.exists(val_path):
            print(f"\nWarning: Validation embeddings not found at {val_path}")
            if eval_set == 'val':
                print("Please run with --model argument to generate embeddings first.")
                return False
        else:
            print(f"\nLoading validation embeddings from CSV...")
            val_df = pd.read_csv(val_path)
            print(f"✓ Loaded validation embeddings: {val_df.shape}")
            val_metrics = calculate_metrics_from_csv(
                val_df, "Validation",
                seq_len=model_config['seq_len'],
                sampling_rate=data_config['sampling_rate']
            )
    
    # Check test set
    if eval_set in ['all', 'test']:
        if not os.path.exists(test_path):
            print(f"\nWarning: Test embeddings not found at {test_path}")
            if eval_set == 'test':
                print("Please run with --model argument to generate embeddings first.")
                return False
        else:
            print(f"\nLoading test embeddings from CSV...")
            test_df = pd.read_csv(test_path)
            print(f"✓ Loaded test embeddings: {test_df.shape}")
            test_metrics = calculate_metrics_from_csv(
                test_df, "Test",
                seq_len=model_config['seq_len'],
                sampling_rate=data_config['sampling_rate']
            )
    
    # Save metrics summary
    metrics_summary = {}
    if val_metrics is not None:
        metrics_summary['validation'] = val_metrics
    if test_metrics is not None:
        metrics_summary['test'] = test_metrics
    
    # Calculate combined metrics if both sets were loaded
    if val_df is not None and test_df is not None:
        print("\n" + "="*60)
        print("Calculating Combined Metrics (Validation + Test)")
        print("="*60)
        combined_df = pd.concat([val_df, test_df], ignore_index=True)
        combined_metrics = calculate_metrics_from_csv(
            combined_df, "Combined",
            seq_len=model_config['seq_len'],
            sampling_rate=data_config['sampling_rate']
        )
        metrics_summary['combined'] = combined_metrics
    
    if metrics_summary:
        metrics_path = os.path.join(output_dir, 'metrics_summary.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics_summary, f, indent=4)
        
        print(f"\n✓ Saved metrics summary: {metrics_path}")
    else:
        print("\nError: No embeddings found to evaluate.")
        return False
    
    return True

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate embeddings and evaluate, or evaluate from existing embeddings'
    )
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model checkpoint (optional if embeddings already exist)')
    parser.add_argument('--set', type=str, default='all',
                       choices=['all', 'val', 'test'],
                       help='Dataset to evaluate: all (generates train/val/test embeddings, evaluates val+test), val (validation only), or test (test only)')
    
    args = parser.parse_args()
    
    # Check if embeddings already exist
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    output_dir = os.path.join(base_dir, 'embeddings')
    val_path = os.path.join(output_dir, 'validation_embeddings.csv')
    test_path = os.path.join(output_dir, 'test_embeddings.csv')
    
    embeddings_exist = os.path.exists(val_path) and os.path.exists(test_path)
    
    if args.model is None:
        # No model provided - try to use existing embeddings
        if embeddings_exist or os.path.exists(val_path) or os.path.exists(test_path):
            print(f"No model specified. Using existing embeddings from: {output_dir}")
            success = evaluate_from_existing_embeddings(args.set)
            if not success:
                print("\nPlease generate embeddings first using:")
                print(f"  python run.py --mode evaluate --model path/to/model.pt --set {args.set}")
                sys.exit(1)
        else:
            print("Error: No model specified and no existing embeddings found.")
            print("\nTo generate embeddings, run:")
            print("  python run.py --mode evaluate --model path/to/model.pt")
            print("\nExample:")
            print("  python run.py --mode evaluate --model checkpoints/best_models/best_model.pt")
            sys.exit(1)
    else:
        # Model provided - always generate new embeddings
        if not os.path.exists(args.model):
            print(f"Error: Model file not found: {args.model}")
            sys.exit(1)
        
        print(f"Generating new embeddings from model: {args.model}")
        if args.set != 'all':
            print(f"Target dataset: {args.set.upper()}")
        
        save_embeddings(args.model, args.set)
