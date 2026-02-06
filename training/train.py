"""
GazeFormer Training Script
Trains the eye tracking biometric authentication model using triplet loss
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import numpy as np
import random
import json
from tqdm import tqdm
from models.model import GazeFormer

# Set random seeds for reproducibility
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config():
    """Load configuration from config.json"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.json')
    with open(config_path, 'r') as f:
        return json.load(f)

class TripletLoss(nn.Module):
    """Triplet loss for metric learning"""
    
    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss
        
        Args:
            anchor: Anchor embeddings (batch_size, embedding_dim)
            positive: Positive embeddings (batch_size, embedding_dim)
            negative: Negative embeddings (batch_size, embedding_dim)
        
        Returns:
            Triplet loss value
        """
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        losses = F.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

def get_triplet(data_dict, user_list, seq_len):
    """
    Generate one triplet (anchor, positive, negative)
    
    Args:
        data_dict: Dictionary {user_id: {session_id: numpy_array}}
        user_list: List of user IDs
        seq_len: Sequence length to extract
    
    Returns:
        anchor, positive, negative: numpy arrays of shape (seq_len, num_features)
    """
    # Select anchor user
    anchor_user = random.choice(user_list)
    
    # Get sessions for anchor user
    sessions = list(data_dict[anchor_user].keys())
    
    # Need at least 2 sessions for anchor and positive
    if len(sessions) < 2:
        anchor_session = positive_session = sessions[0]
    else:
        anchor_session, positive_session = random.sample(sessions, 2)
    
    # Get anchor data
    anchor_full_data = data_dict[anchor_user][anchor_session]
    if len(anchor_full_data) < seq_len:
        pad_len = seq_len - len(anchor_full_data)
        anchor_full_data = np.vstack([anchor_full_data, np.zeros((pad_len, anchor_full_data.shape[1]))])
    max_start = len(anchor_full_data) - seq_len
    anchor_start = random.randint(0, max(0, max_start))
    anchor = anchor_full_data[anchor_start:anchor_start + seq_len]
    
    # Get positive data (same user, different session)
    positive_full_data = data_dict[anchor_user][positive_session]
    if len(positive_full_data) < seq_len:
        pad_len = seq_len - len(positive_full_data)
        positive_full_data = np.vstack([positive_full_data, np.zeros((pad_len, positive_full_data.shape[1]))])
    max_start = len(positive_full_data) - seq_len
    positive_start = random.randint(0, max(0, max_start))
    positive = positive_full_data[positive_start:positive_start + seq_len]
    
    # Select negative user (different from anchor user)
    negative_user_list = [u for u in user_list if u != anchor_user]
    negative_user = random.choice(negative_user_list)
    
    # Get negative data
    negative_session = random.choice(list(data_dict[negative_user].keys()))
    negative_full_data = data_dict[negative_user][negative_session]
    if len(negative_full_data) < seq_len:
        pad_len = seq_len - len(negative_full_data)
        negative_full_data = np.vstack([negative_full_data, np.zeros((pad_len, negative_full_data.shape[1]))])
    max_start = len(negative_full_data) - seq_len
    negative_start = random.randint(0, max(0, max_start))
    negative = negative_full_data[negative_start:negative_start + seq_len]
    
    return anchor, positive, negative

def get_batch(data_dict, user_list, seq_len, batch_size):
    """
    Generate a batch of triplets
    
    Returns:
        anchors, positives, negatives: torch tensors of shape (batch_size, seq_len, num_features)
    """
    batch_anchors = []
    batch_positives = []
    batch_negatives = []
    
    for _ in range(batch_size):
        anchor, positive, negative = get_triplet(data_dict, user_list, seq_len)
        batch_anchors.append(anchor)
        batch_positives.append(positive)
        batch_negatives.append(negative)
    
    anchors = torch.FloatTensor(np.array(batch_anchors))
    positives = torch.FloatTensor(np.array(batch_positives))
    negatives = torch.FloatTensor(np.array(batch_negatives))
    
    return anchors, positives, negatives

def calculate_eer_simple(model, val_data, seq_len, device, enrollment_sessions=1):
    """
    Calculate Equal Error Rate (EER) for validation
    Splits val_data sessions into enrollment and verification
    """
    model.eval()
    
    with torch.no_grad():
        # Split each user's sessions into enrollment and verification
        user_templates = {}
        verify_data = {}
        
        for user_id in val_data:
            sessions = sorted(list(val_data[user_id].keys()))
            
            if len(sessions) < 2:
                continue
            
            # First session(s) for enrollment
            enroll_sessions = sessions[:enrollment_sessions]
            verify_sessions = sessions[enrollment_sessions:]
            
            # Generate enrollment template
            embeddings = []
            for session_id in enroll_sessions:
                session_data = val_data[user_id][session_id]
                
                num_sequences = max(1, (len(session_data) - seq_len) // seq_len)
                
                for i in range(num_sequences):
                    start_idx = i * seq_len
                    if start_idx + seq_len <= len(session_data):
                        seq = session_data[start_idx:start_idx + seq_len]
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        emb = model(seq_tensor)
                        embeddings.append(emb.cpu())
            
            if len(embeddings) > 0:
                user_templates[user_id] = torch.cat(embeddings).mean(dim=0)
                verify_data[user_id] = {s: val_data[user_id][s] for s in verify_sessions}
        
        # Calculate similarity scores
        genuine_scores = []
        impostor_scores = []
        
        for user_id in verify_data:
            if user_id not in user_templates:
                continue
            
            user_template = user_templates[user_id].to(device)
            
            for session_id in verify_data[user_id]:
                session_data = verify_data[user_id][session_id]
                
                num_sequences = max(1, (len(session_data) - seq_len) // seq_len)
                
                for i in range(num_sequences):
                    start_idx = i * seq_len
                    if start_idx + seq_len <= len(session_data):
                        seq = session_data[start_idx:start_idx + seq_len]
                        seq_tensor = torch.FloatTensor(seq).unsqueeze(0).to(device)
                        test_emb = model(seq_tensor).squeeze()
                        
                        # Distance to own template (genuine)
                        distance = torch.dist(test_emb, user_template).item()
                        genuine_scores.append(distance)  # Lower distance = same user
                        
                        # Distance to other templates (impostor)
                        for other_user in random.sample(list(user_templates.keys()), min(5, len(user_templates))):
                            if other_user != user_id:
                                other_template = user_templates[other_user].to(device)
                                distance = torch.dist(test_emb, other_template).item()
                                impostor_scores.append(distance)  # Higher distance = different user
        
        if len(genuine_scores) == 0 or len(impostor_scores) == 0:
            return 0.5
        
        genuine_scores = np.array(genuine_scores)
        impostor_scores = np.array(impostor_scores)
        
        thresholds = np.linspace(min(genuine_scores.min(), impostor_scores.min()),
                                max(genuine_scores.max(), impostor_scores.max()), 1000)
        
        min_diff = float('inf')
        eer = 0.5
        
        for threshold in thresholds:
            far = np.sum(impostor_scores < threshold) / len(impostor_scores)  # False accepts (impostors with distance < threshold)
            frr = np.sum(genuine_scores >= threshold) / len(genuine_scores)   # False rejects (genuine with distance >= threshold)
            
            if abs(far - frr) < min_diff:
                min_diff = abs(far - frr)
                eer = (far + frr) / 2
        
        return eer

def train(epochs=None, init_epoch=0, continue_training=False, model_path=None):
    """
    Train the GazeFormer model
    
    Args:
        epochs: Total number of epochs (if None, use config)
        init_epoch: Starting epoch (for continuing training)
        continue_training: Whether to continue from a checkpoint
        model_path: Path to model checkpoint (if continuing)
    """
    # Load configuration
    config = load_config()
    model_config = config['model']
    train_config = config['training']
    data_config = config['data']
    
    # Set random seed
    set_seed(data_config['random_seed'])
    
    # Training parameters
    seq_len = model_config['seq_len']
    batch_size = train_config['batch_size']
    lr = train_config['learning_rate']
    if epochs is None:
        epochs = train_config['epochs']
    batches_per_epoch = train_config['batches_per_epoch']
    val_interval = train_config['validation_interval']
    checkpoint_interval = train_config['checkpoint_interval']
    margin = train_config['triplet_margin']
    
    print("="*60)
    print("GazeFormer Training")
    print("="*60)
    print(f"Sequence Length: {seq_len}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {lr}")
    print(f"Features: {model_config['num_features']}")
    print(f"Embedding Dim: {model_config['embedding_dim']}")
    print(f"Epochs: {init_epoch} -> {epochs}")
    print(f"Random Seed: {data_config['random_seed']}")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    with open(os.path.join(base_dir, data_config['train_path']), 'rb') as f:
        train_data = pickle.load(f)
    with open(os.path.join(base_dir, data_config['val_path']), 'rb') as f:
        val_data = pickle.load(f)
    
    train_users = list(train_data.keys())
    
    print(f"Training users: {len(train_users)}")
    print(f"Validation users: {len(val_data)}")
    
    # Initialize model
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    model = GazeFormer(model_config).to(device)
    
    print(f"Model Parameters: {model.get_num_params():,}")
    print(f"Trainable Parameters: {model.get_trainable_params():,}")
    
    if continue_training and model_path:
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path))
    
    # Loss and optimizer
    triplet_loss = TripletLoss(margin=margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    best_eer = float('inf')
    checkpoint_dir = os.path.join(base_dir, 'checkpoints', 'best_models')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print("\nStarting training...")
    
    for epoch in range(init_epoch, epochs):
        model.train()
        epoch_losses = []
        
        pbar = tqdm(range(batches_per_epoch), desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_idx in pbar:
            anchors, positives, negatives = get_batch(train_data, train_users, seq_len, batch_size)
            
            anchors = anchors.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)
            
            optimizer.zero_grad()
            
            anchor_emb = model(anchors)
            positive_emb = model(positives)
            negative_emb = model(negatives)
            
            loss = triplet_loss(anchor_emb, positive_emb, negative_emb)
            
            loss.backward()
            optimizer.step()
            
            epoch_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = np.mean(epoch_losses)
        print(f"\nEpoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Save latest checkpoint (overwritten each epoch)
        latest_checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pt')
        torch.save(model.state_dict(), latest_checkpoint_path)
        
        # Validation
        if (epoch + 1) % val_interval == 0:
            print("Running validation...")
            eer = calculate_eer_simple(model, val_data, seq_len, device)
            print(f"Validation EER: {eer:.4f}")
            
            if eer < best_eer:
                best_eer = eer
                # Remove previous best model
                for f in os.listdir(checkpoint_dir):
                    if f.startswith('best_model_epoch_'):
                        os.remove(os.path.join(checkpoint_dir, f))
                # Save new best model
                model_save_path = os.path.join(checkpoint_dir, f'best_model_epoch_{epoch+1}_eer_{eer:.4f}.pt')
                torch.save(model.state_dict(), model_save_path)
                print(f"✓ Saved best model: {model_save_path}")
        
        # Save checkpoint at specified intervals only
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"✓ Saved checkpoint: {checkpoint_path}")
    
    print("\n" + "="*60)
    print(f"Training Complete! Best EER: {best_eer:.4f}")
    print("="*60)

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train GazeFormer')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--initepoch', type=int, default=0, help='Starting epoch')
    parser.add_argument('--continue', dest='continue_training', action='store_true', 
                       help='Continue training from checkpoint')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    train(epochs=args.epochs, init_epoch=args.initepoch, 
          continue_training=args.continue_training, model_path=args.model)
