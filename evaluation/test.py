"""
GazeFormer Testing and Evaluation Script
Comprehensive evaluation with all biometric metrics
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import pickle
import numpy as np
import random
import json
from tqdm import tqdm
from models.model import GazeFormer
from evaluation.metrics import *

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

def generate_embeddings(model, data_dict, seq_len, device):
    """
    Generate embeddings for all users and sessions
    
    Returns:
        Dictionary {user_id: {session_id: [embeddings]}}
    """
    model.eval()
    embeddings_dict = {}
    
    with torch.no_grad():
        for user_id in tqdm(data_dict, desc="Generating embeddings"):
            embeddings_dict[user_id] = {}
            
            for session_id in data_dict[user_id]:
                session_data = data_dict[user_id][session_id]
                session_embeddings = []
                
                # Extract multiple non-overlapping sequences
                num_sequences = max(1, len(session_data) // seq_len)
                
                for i in range(num_sequences):
                    start_idx = i * seq_len
                    if start_idx + seq_len <= len(session_data):
                        seq = session_data[start_idx:start_idx + seq_len]
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        emb = model(seq_tensor).squeeze().cpu().numpy()
                        session_embeddings.append(emb)
                
                if len(session_embeddings) > 0:
                    embeddings_dict[user_id][session_id] = session_embeddings
    
    return embeddings_dict

def create_user_templates(enroll_embeddings):
    """
    Create user templates from enrollment embeddings
    
    Returns:
        Dictionary {user_id: template_embedding}
    """
    templates = {}
    
    for user_id in enroll_embeddings:
        all_embeddings = []
        for session_id in enroll_embeddings[user_id]:
            all_embeddings.extend(enroll_embeddings[user_id][session_id])
        
        if len(all_embeddings) > 0:
            templates[user_id] = np.mean(all_embeddings, axis=0)
    
    return templates

def calculate_all_metrics(test_embeddings, user_templates):
    """
    Calculate comprehensive evaluation metrics
    
    Returns:
        Dictionary with all metrics
    """
    print("\nCalculating metrics...")
    
    # Collect all genuine and impostor scores
    genuine_scores = []
    impostor_scores = []
    
    test_emb_flat = {}  # For rank accuracy
    
    for user_id in tqdm(test_embeddings, desc="Computing scores"):
        if user_id not in user_templates:
            continue
        
        user_template = user_templates[user_id]
        test_emb_flat[user_id] = []
        
        # Genuine scores (same user - lower distance is better)
        for session_id in test_embeddings[user_id]:
            for test_emb in test_embeddings[user_id][session_id]:
                distance = np.linalg.norm(test_emb - user_template)
                genuine_scores.append(distance)  # Lower distance = same user
                test_emb_flat[user_id].append(test_emb)
        
        # Impostor scores (different users)
        for impostor_id in user_templates:
            if impostor_id != user_id:
                impostor_template = user_templates[impostor_id]
                
                for session_id in test_embeddings[user_id]:
                    # Sample a few embeddings to avoid explosion
                    sample_size = min(3, len(test_embeddings[user_id][session_id]))
                    sampled_embs = random.sample(test_embeddings[user_id][session_id], sample_size)
                    
                    for test_emb in sampled_embs:
                        distance = np.linalg.norm(test_emb - impostor_template)
                        impostor_scores.append(distance)  # Higher distance = different user
    
    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)
    
    print(f"Genuine scores: {len(genuine_scores)}")
    print(f"Impostor scores: {len(impostor_scores)}")
    
    # Calculate EER
    print("\nCalculating EER...")
    eer, eer_threshold, far_values, frr_values, thresholds = calculate_eer(
        genuine_scores, impostor_scores
    )
    
    # Calculate metrics at EER threshold
    tar_at_eer = 1 - frr_values[np.argmin(np.abs(far_values - frr_values))]
    
    # Calculate other metrics
    print("Calculating additional metrics...")
    
    # AUC
    auc = calculate_auc(far_values, frr_values)
    
    # D-prime
    d_prime = calculate_d_prime(genuine_scores, impostor_scores)
    
    # Usability
    usability = calculate_usability(genuine_scores, eer_threshold)
    
    # Rank-1 identification accuracy
    rank1_accuracy = calculate_rank_accuracy(test_emb_flat, user_templates)
    
    # Calculate metrics at different FAR thresholds
    far_thresholds = [0.1, 0.01, 0.001, 0.0001]
    tar_at_far = {}
    
    for target_far in far_thresholds:
        tar, _ = calculate_tar_at_far(far_values, frr_values, thresholds, target_far)
        tar_at_far[f'TAR@FAR={target_far}'] = tar
    
    # Compile all metrics
    metrics = {
        'EER': eer,
        'EER_Threshold': eer_threshold,
        'TAR@EER': tar_at_eer,
        'AUC': auc,
        'D_Prime': d_prime,
        'Usability': usability,
        'Rank-1_Accuracy': rank1_accuracy,
        'Genuine_Mean': np.mean(genuine_scores),
        'Genuine_Std': np.std(genuine_scores),
        'Impostor_Mean': np.mean(impostor_scores),
        'Impostor_Std': np.std(impostor_scores),
        'Num_Genuine_Scores': len(genuine_scores),
        'Num_Impostor_Scores': len(impostor_scores),
    }
    
    # Add TAR@FAR metrics
    metrics.update(tar_at_far)
    
    return metrics, (far_values, frr_values, thresholds)

def test(model_path):
    """
    Test the GazeFormer model with comprehensive evaluation
    
    Args:
        model_path: Path to trained model
    """
    # Load configuration
    config = load_config()
    model_config = config['model']
    data_config = config['data']
    
    # Set random seed
    set_seed(data_config['random_seed'])
    
    seq_len = model_config['seq_len']
    
    print("="*60)
    print("GazeFormer Testing & Evaluation")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Sequence Length: {seq_len}")
    print(f"Features: {model_config['num_features']}")
    print(f"Embedding Dim: {model_config['embedding_dim']}")
    print("="*60)
    
    # Load data
    print("\\nLoading data...")
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    with open(os.path.join(base_dir, data_config['test_path']), 'rb') as f:
        test_data = pickle.load(f)
    
    print(f"Test users: {len(test_data)}")
    
    # Split each user's sessions into enrollment and verification
    enrollment_sessions = data_config.get('enrollment_sessions', 1)
    print(f"\\nSplitting sessions: First {enrollment_sessions} session(s) for enrollment, rest for verification")
    
    enroll_data = {}
    verify_data = {}
    
    for user_id in test_data:
        sessions = sorted(list(test_data[user_id].keys()))
        
        if len(sessions) < 2:
            print(f"  Warning: User {user_id} has only {len(sessions)} session(s), skipping...")
            continue
        
        # Split sessions
        enroll_sessions = sessions[:enrollment_sessions]
        verify_sessions = sessions[enrollment_sessions:]
        
        enroll_data[user_id] = {s: test_data[user_id][s] for s in enroll_sessions}
        verify_data[user_id] = {s: test_data[user_id][s] for s in verify_sessions}
        
        print(f"  User {user_id}: {len(enroll_sessions)} enroll, {len(verify_sessions)} verify sessions")
    
    print(f"\\nUsers ready for evaluation: {len(enroll_data)}")
    
    # Initialize model
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = GazeFormer(model_config).to(device)
    
    # Load trained weights
    print(f"\nLoading model weights from: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Generate embeddings
    print("\n" + "="*60)
    print("Generating Embeddings")
    print("="*60)
    
    print("\n1. Enrollment embeddings (creating templates)...")
    enroll_embeddings = generate_embeddings(model, enroll_data, seq_len, device)
    
    print("\n2. Verification embeddings (testing)...")
    test_embeddings = generate_embeddings(model, verify_data, seq_len, device)
    
    # Create user templates
    print("\n3. Creating user templates...")
    user_templates = create_user_templates(enroll_embeddings)
    print(f"   Created templates for {len(user_templates)} users")
    
    # Calculate metrics
    print("\n" + "="*60)
    print("Calculating Metrics")
    print("="*60)
    
    metrics, (far_values, frr_values, thresholds) = calculate_all_metrics(
        test_embeddings, user_templates
    )
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print("\n--- Core Metrics ---")
    print(f"Equal Error Rate (EER): {metrics['EER']*100:.2f}%")
    print(f"EER Threshold: {metrics['EER_Threshold']:.4f}")
    print(f"True Accept Rate @ EER: {metrics['TAR@EER']*100:.2f}%")
    
    print("\n--- Accuracy Metrics ---")
    print(f"Rank-1 Identification Accuracy: {metrics['Rank-1_Accuracy']*100:.2f}%")
    print(f"Usability (Genuine Accept Rate): {metrics['Usability']*100:.2f}%")
    print(f"AUC (Area Under Curve): {metrics['AUC']:.4f}")
    print(f"D-Prime (Discriminability): {metrics['D_Prime']:.4f}")
    
    print("\n--- TAR at Different FAR Thresholds ---")
    for key in sorted([k for k in metrics.keys() if 'TAR@FAR' in k]):
        print(f"{key}: {metrics[key]*100:.2f}%")
    
    print("\n--- Score Distributions ---")
    print(f"Genuine Scores: Mean={metrics['Genuine_Mean']:.4f}, Std={metrics['Genuine_Std']:.4f}")
    print(f"Impostor Scores: Mean={metrics['Impostor_Mean']:.4f}, Std={metrics['Impostor_Std']:.4f}")
    print(f"Number of Genuine Comparisons: {metrics['Num_Genuine_Scores']}")
    print(f"Number of Impostor Comparisons: {metrics['Num_Impostor_Scores']}")
    
    print("\n" + "="*60)
    print("Testing Complete!")
    print("="*60)
    
    return metrics

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test GazeFormer')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    test(args.model)
