# GazeFormer: Eye Tracking Biometric Authentication

A Transformer-based biometric authentication system using eye tracking data. GazeFormer uses the same architecture as BehaveFormer, adapted for 39-feature eye tracking sequences.

## Features

- **Transformer Architecture**: 5-layer transformer encoder with multi-head attention
- **Triplet Loss Training**: Metric learning for user-specific embeddings
- **Comprehensive Metrics**: EER, TAR@FAR, Rank-1 accuracy, AUC, D-prime, and more
- **Reproducible**: Fixed random seeds for consistent results
- **Easy to Use**: Single command-line interface for all operations

## Quick Start

### 1. Installation

```bash
cd GazeFormer
pip install -r requirements.txt
```

### 2. Preprocessing

Convert your eye tracking data to training format:

```bash
python run.py --mode preprocess --input /path/to/your/eye_tracking.pickle
```

**Input Format Required:**
```python
{
    'user_id': {
        'S1': pandas.DataFrame (num_samples, 39),  # Session 1
        'S2': pandas.DataFrame (num_samples, 39),  # Session 2
        'S4': pandas.DataFrame (num_samples, 39),  # Session 4
        'metadata': dict  # Optional, ignored
    },
    ...
}
```

**Output:** Four pickle files in `data/`:
- `training_data.pickle` (66 users)
- `validation_data.pickle` (10 users)
- `testing_data.pickle` (20 users)
- `enrollment_data.pickle` (20 users, 2 sessions each)

### 3. Training

Train the model:

```bash
# Train for 200 epochs (default)
python run.py --mode train

# Train for custom number of epochs
python run.py --mode train --epochs 300

# Continue from latest checkpoint
python run.py --mode continue --epochs 400 --initepoch 200 \
    --model checkpoints/best_models/checkpoint_latest.pt

# Or continue from specific interval checkpoint
python run.py --mode continue --epochs 400 --initepoch 200 \
    --model checkpoints/best_models/checkpoint_epoch_200.pt
```

**Training Output:**
- `checkpoint_latest.pt` - Latest model (saved every epoch, overwritten)
- `best_model_epoch_X_eer_Y.pt` - Best model based on validation EER (previous best deleted when improved)
- `checkpoint_epoch_X.pt` - Interval checkpoints (saved every 50 epochs)
- Validation performed every 10 epochs

### 4. Testing

Evaluate the trained model:

```bash
# Standard testing (prints metrics to console)
python run.py --mode test --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt
```

### 5. Evaluation with CSV Embeddings

Generate embeddings as CSV files and calculate metrics:

```bash
# Evaluate both validation and test sets (generates CSVs + metrics)
python run.py --mode evaluate --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt --set all

# Evaluate only validation set
python run.py --mode evaluate --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt --set val

# Evaluate only test set
python run.py --mode evaluate --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt --set test

# Re-calculate metrics from existing CSV files (no model needed)
python run.py --mode evaluate --set all
```

**Output Files:**
- `embeddings/validation_embeddings.csv` - Validation set embeddings
- `embeddings/test_embeddings.csv` - Test set embeddings
- `embeddings/metrics_summary.json` - Calculated metrics

**CSV Format:**
- Columns: user_id, session_id, sequence_idx, type, emb_0...emb_63
- type: "enrollment" (first N sessions) or "verification" (remaining sessions)

**Evaluation Metrics:**
- **Core**: EER, TAR@EER
- **Accuracy**: Rank-1, Usability, AUC, D-prime
- **Security**: TAR at different FAR levels (0.1, 0.01, 0.001, 0.0001)
- **Distributions**: Genuine and impostor score statistics

## Directory Structure

```
GazeFormer/
├── config.json                 # Configuration file
├── run.py                      # Main CLI interface
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── QUICKSTART.md              # Quick reference guide
├── data/
│   ├── preprocess.py          # Data preprocessing
│   ├── training_data.pickle   # Generated files
│   ├── validation_data.pickle
│   ├── testing_data.pickle
│   └── enrollment_data.pickle
├── models/
│   └── model.py               # GazeFormer architecture
├── training/
│   └── train.py               # Training script
├── evaluation/
│   ├── metrics.py             # Evaluation metrics
│   ├── test.py                # Testing script
│   └── save_embeddings.py     # CSV generation & evaluation
├── embeddings/                # Generated CSV files
│   ├── validation_embeddings.csv
│   ├── test_embeddings.csv
│   └── metrics_summary.json
└── checkpoints/
    └── best_models/           # Saved models
        ├── checkpoint_latest.pt           # Latest (every epoch)
        ├── best_model_epoch_X_eer_Y.pt   # Best model (one only)
        └── checkpoint_epoch_X.pt         # Interval (every 50)
```

## Configuration

Edit `config.json` to customize:

```json
{
    "model": {
        "seq_len": 100,           // Samples per training window
        "num_features": 39,       // Eye tracking features
        "embedding_dim": 64,      // Output embedding size
        "d_model": 20,            // Transformer dimension
        "nhead": 5,               // Attention heads
        "num_layers": 5           // Transformer layers
    },
    "training": {
        "batch_size": 512,        // Triplets per batch
        "learning_rate": 0.0001,  // Adam learning rate
        "epochs": 200,            // Default epochs
        "triplet_margin": 1.0     // Triplet loss margin
    },
    "data": {
        "train_users": 66,        // Training split
        "val_users": 10,          // Validation split
        "test_users": 20,         // Test split
        "enrollment_sessions": 2, // Sessions for enrollment
        "random_seed": 42         // For reproducibility
    }
}
```

## Eye Tracking Features (39 total)

Your data must include these 39 features:

1. **Eye Validity (2)**: `eye_valid_L`, `eye_valid_R`
2. **Openness (2)**: `openness_L`, `openness_R`
3. **Pupil Diameter (2)**: `pupil_diameter_L`, `pupil_diameter_R`
4. **Sensor Position (4)**: `pos_sensor_L_x/y`, `pos_sensor_R_x/y`
5. **Gaze Origin (9)**: `gaze_origin_L/R/C_x/y/z`
6. **Gaze Direction (9)**: `gaze_direct_L/R/C_x/y/z`
7. **Facial Expressions (4)**: `squeeze_L/R`, `wide_L/R`
8. **Pixel Coordinates (6)**: `pixel_C/L/R_x/y`

## Dataset Requirements

- **Minimum users**: 96 (for 66/10/20 split)
- **Minimum sessions per user**: 2 (for triplet loss)
- **Minimum samples per session**: 100 (for seq_len=100)
- **Session naming**: Must start with 'S' (e.g., S1, S2, S4)

## Model Architecture

```
Input: (batch, 100, 39)
    ↓
Input Projection: Linear(39 → 20)
    ↓
Positional Encoding
    ↓
Transformer Encoder (5 layers, 5 heads)
    ↓
Global Average Pooling
    ↓
FC1: Linear(20 → 500) + ReLU + Dropout
    ↓
FC2: Linear(500 → 250) + ReLU + Dropout
    ↓
FC3: Linear(250 → 64)
    ↓
Output: (batch, 64) embeddings
```

## Training Process

1. **Triplet Generation**:
   - Anchor: User A, Session 1, random 100-sample window
   - Positive: User A, Session 2, random 100-sample window
   - Negative: User B, any session, random 100-sample window

2. **Triplet Loss**:
   ```
   Loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)
   ```
   - Pulls same-user embeddings closer
   - Pushes different-user embeddings apart

3. **Windowing**:
   - Sessions stored in full (not pre-windowed)
   - Random 100-sample windows extracted during training
   - Provides natural data augmentation

## Expected Performance

Typical metrics for eye tracking biometric authentication:

- **EER**: 5-15% (lower is better)
- **Rank-1 Accuracy**: 80-95%
- **AUC**: 0.90-0.98
- **D-Prime**: 2.0-4.0

Performance depends on:
- Eye tracker hardware quality
- Session variability (time, environment)
- Number of enrollment sessions
- Data quality and preprocessing

## Advanced Usage

### Direct Script Execution

```bash
# Preprocessing
cd data
python preprocess.py /path/to/input.pickle

# Training
cd training
python train.py --epochs 200

# Continue training
python train.py --epochs 300 --initepoch 200 --continue --model ../checkpoints/best_models/checkpoint_epoch_200.pt

# Testing
cd evaluation
python test.py --model ../checkpoints/best_models/best_model.pt

# Evaluation with CSV export
python save_embeddings.py --model ../checkpoints/best_models/best_model.pt --set all
```

### Modifying Architecture

Edit `config.json` to experiment:

```json
{
    "model": {
        "seq_len": 50,       // Shorter sequences → faster authentication
        "d_model": 32,       // Larger model → more capacity
        "num_layers": 6,     // More layers → better patterns
        "nhead": 8           // More heads → richer attention
    }
}
```

## Troubleshooting

### "User has only 1 session"
- Triplet loss requires ≥2 sessions per user
- Filter out or collect more sessions

### "Session too short"
- Ensure sessions have ≥100 samples
- Or reduce `seq_len` in config.json

### "CUDA out of memory"
- Reduce `batch_size` in config.json
- Try 256 or 128 instead of 512

### "EER not improving"
- Train longer (more epochs)
- Check data quality and normalization
- Verify sufficient user variability

## Citation

If you use GazeFormer, please cite:

```bibtex
@misc{gazeformer2026,
    title={GazeFormer: Eye Tracking Biometric Authentication using Transformers},
    author={Your Name},
    year={2026}
}
```

## License

[Your License Here]

## Acknowledgments

Architecture inspired by BehaveFormer (keystroke dynamics authentication).
