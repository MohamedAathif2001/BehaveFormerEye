"""
GazeFormer - Eye Tracking Data Preprocessing
Converts pandas DataFrame-based pickle to training-ready format
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os
import random
import json

def load_config():
    """Load configuration from config.json"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config.json')
    with open(config_path, 'r') as f:
        return json.load(f)

def load_eye_tracking_pickle(pickle_path):
    """
    Load the eye tracking pickle file with pandas DataFrames
    
    Expected structure:
    {
        'user_id': {
            'S1': pd.DataFrame (num_samples, 39),
            'S2': pd.DataFrame (num_samples, 39),
            'S4': pd.DataFrame (num_samples, 39),
            'metadata': dict
        }
    }
    """
    print(f"Loading pickle from: {pickle_path}")
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    return data

def extract_features_from_dataframe(df):
    """
    Extract numpy array from pandas DataFrame
    
    Args:
        df: pandas DataFrame with 39 eye tracking features
    
    Returns:
        numpy array of shape (num_samples, 39)
    """
    # Convert DataFrame to numpy array
    features = df.values
    
    # Handle any NaN or infinite values
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return features

def preprocess_eye_tracking_data(input_pickle_path):
    """
    Preprocess eye tracking data for GazeFormer training
    
    Args:
        input_pickle_path: Path to input pickle file
    """
    # Load configuration
    config = load_config()
    data_config = config['data']
    model_config = config['model']
    
    train_users = data_config['train_users']
    val_users = data_config['val_users']
    test_users = data_config['test_users']
    enrollment_sessions = data_config['enrollment_sessions']
    seq_len = model_config['seq_len']
    random_seed = data_config['random_seed']
    
    print("="*60)
    print("GazeFormer - Eye Tracking Data Preprocessing")
    print("="*60)
    
    # Load raw data
    print(f"\n1. Loading data...")
    raw_data = load_eye_tracking_pickle(input_pickle_path)
    
    print(f"   Total users in dataset: {len(raw_data)}")
    
    # Extract features and organize by user/session
    print("\n2. Extracting features from DataFrames...")
    data_dict = {}
    user_ids = []
    
    for user_id in raw_data.keys():
        user_data = raw_data[user_id]
        
        # Skip metadata, only process session data
        sessions = {}
        for key in user_data.keys():
            if key.startswith('S'):  # Session keys: S1, S2, S4
                df = user_data[key]
                if isinstance(df, pd.DataFrame):
                    # Convert DataFrame to numpy array
                    features = extract_features_from_dataframe(df)
                    
                    # Only keep sessions with sufficient length
                    if len(features) >= seq_len:
                        sessions[key] = features
                        print(f"   User {user_id}, Session {key}: {features.shape}")
        
        # Only keep users with at least 2 sessions (required for triplet loss)
        if len(sessions) >= 2:
            data_dict[user_id] = sessions
            user_ids.append(user_id)
    
    print(f"\n   Users with >= 2 sessions: {len(user_ids)}")
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Split users
    print(f"\n3. Splitting dataset (seed={random_seed})...")
    random.shuffle(user_ids)
    
    train_user_list = user_ids[:train_users]
    val_user_list = user_ids[train_users:train_users+val_users]
    test_user_list = user_ids[train_users+val_users:train_users+val_users+test_users]
    
    print(f"   Training users: {len(train_user_list)}")
    print(f"   Validation users: {len(val_user_list)}")
    print(f"   Test users: {len(test_user_list)}")
    
    # Create data splits
    train_data = {u: data_dict[u] for u in train_user_list}
    val_data = {u: data_dict[u] for u in val_user_list}
    test_data = {u: data_dict[u] for u in test_user_list}
    
    # Normalize features using StandardScaler
    print("\n4. Normalizing features with StandardScaler...")
    scaler = StandardScaler()
    
    # Collect all training data for fitting scaler
    all_train_data = []
    for user_id in train_data:
        for session_id in train_data[user_id]:
            all_train_data.append(train_data[user_id][session_id])
    
    all_train_concat = np.vstack(all_train_data)
    print(f"   Fitting scaler on {all_train_concat.shape[0]} training samples")
    scaler.fit(all_train_concat)
    
    # Apply normalization to all splits
    for user_id in train_data:
        for session_id in train_data[user_id]:
            train_data[user_id][session_id] = scaler.transform(
                train_data[user_id][session_id]
            )
    
    for user_id in val_data:
        for session_id in val_data[user_id]:
            val_data[user_id][session_id] = scaler.transform(
                val_data[user_id][session_id]
            )
    
    for user_id in test_data:
        for session_id in test_data[user_id]:
            test_data[user_id][session_id] = scaler.transform(
                test_data[user_id][session_id]
            )
    
    # Save preprocessed data
    print("\n5. Saving preprocessed pickle files...")
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    train_path = os.path.join(output_dir, 'training_data.pickle')
    val_path = os.path.join(output_dir, 'validation_data.pickle')
    test_path = os.path.join(output_dir, 'testing_data.pickle')
    
    with open(train_path, 'wb') as f:
        pickle.dump(train_data, f)
    print(f"   Saved: {train_path}")
    
    with open(val_path, 'wb') as f:
        pickle.dump(val_data, f)
    print(f"   Saved: {val_path}")
    
    with open(test_path, 'wb') as f:
        pickle.dump(test_data, f)
    print(f"   Saved: {test_path}")
    
    print("\n   Note: Enrollment/verification split happens during testing.")
    print(f"   First {enrollment_sessions} session(s) per test user = enrollment")
    print(f"   Remaining sessions per test user = verification")
    
    # Print statistics
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    print(f"\nDataset Statistics:")
    print(f"  Training users: {len(train_user_list)}")
    print(f"  Validation users: {len(val_user_list)}")
    print(f"  Test users: {len(test_user_list)}")
    print(f"  Features per sample: 39")
    print(f"  Sequence length: {seq_len}")
    print(f"\nSample session lengths (first 3 training users):")
    for i, user_id in enumerate(list(train_data.keys())[:3]):
        print(f"  User {user_id}:")
        for session_id in train_data[user_id]:
            print(f"    Session {session_id}: {len(train_data[user_id][session_id])} samples")
    
    print(f"\nTesting protocol:")
    print(f"  - First {enrollment_sessions} session(s) per user: Enrollment (create template)")
    print(f"  - Remaining sessions: Verification (test against template)")
    print("="*60)
    
    return train_data, val_data, test_data

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <path_to_input_pickle>")
        print("Example: python preprocess.py /path/to/eye_tracking_data.pickle")
        sys.exit(1)
    
    input_pickle = sys.argv[1]
    
    if not os.path.exists(input_pickle):
        print(f"Error: File not found: {input_pickle}")
        sys.exit(1)
    
    preprocess_eye_tracking_data(input_pickle)
