# GazeFormer - Complete Setup Summary

## Overview

**GazeFormer** is a standalone eye tracking biometric authentication system built using the BehaveFormer architecture. It's completely self-contained in its own directory structure.

## Directory Structure

```
GazeFormer/
├── config.json                 # All configuration in one file
├── run.py                      # Main CLI interface
├── requirements.txt            # Dependencies
├── README.md                   # Complete documentation
├── QUICKSTART.md              # Quick reference
├── quickstart.sh              # Automated pipeline script
│
├── data/
│   ├── preprocess.py          # Converts pandas DataFrames → training format
│   ├── training_data.pickle   # Generated: 66 users
│   ├── validation_data.pickle # Generated: 10 users
│   ├── testing_data.pickle    # Generated: 20 users
│   └── enrollment_data.pickle # Generated: 20 users, 2 sessions each
│
├── models/
│   └── model.py               # GazeFormer Transformer architecture
│
├── training/
│   └── train.py               # Training with triplet loss
│
├── evaluation/
│   ├── metrics.py             # EER, AUC, D-prime, Rank-1, etc.
│   ├── test.py                # Comprehensive testing
│   └── save_embeddings.py     # CSV generation & evaluation
│
├── embeddings/                # Generated files
│   ├── validation_embeddings.csv
│   ├── test_embeddings.csv
│   └── metrics_summary.json
│
└── checkpoints/
    └── best_models/           # Saved models
        ├── checkpoint_latest.pt           # Latest (every epoch)
        ├── best_model_epoch_X_eer_Y.pt   # Best model (one only)
        └── checkpoint_epoch_X.pt         # Interval (every 50)
```

## Key Features

### 1. **Standalone & Self-Contained**
- No dependencies on BehaveFormer directory structure
- All code in one place
- Single config file
- Independent execution

### 2. **Simple Command-Line Interface**
```bash
# All operations through run.py
python run.py --mode preprocess --input data.pickle
python run.py --mode train --epochs 200
python run.py --mode test --model checkpoints/best_models/best_model.pt
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set all
```

### 3. **Reproducible Results**
- Fixed random seed (42) for all operations
- Deterministic data splitting
- Consistent triplet sampling
- Reproducible training

### 4. **Comprehensive Evaluation**
- Equal Error Rate (EER)
- True Accept Rate @ EER
- Rank-1 Identification Accuracy
- Area Under Curve (AUC)
- D-Prime (Discriminability)
- TAR @ multiple FAR levels
- Score distribution statistics

### 5. **BehaveFormer Architecture**
- Same proven architecture as keystroke dynamics
- Adapted for 39-feature eye tracking data
- Transformer encoder (5 layers, 5 heads)
- Triplet loss for metric learning

## Configuration (config.json)

All settings in one file:

```json
{
    "model": {
        "seq_len": 100,          // Eye tracking window size
        "num_features": 39,      // Eye tracking features
        "embedding_dim": 64,     // Output dimension
        "d_model": 20,           // Transformer dimension
        "nhead": 5,              // Attention heads
        "num_layers": 5          // Transformer layers
    },
    "training": {
        "batch_size": 512,       // Triplets per batch
        "learning_rate": 0.0001,
        "epochs": 200,
        "batches_per_epoch": 100,
        "validation_interval": 10,
        "checkpoint_interval": 50,
        "triplet_margin": 1.0
    },
    "data": {
        "train_users": 66,       // Reproducible split
        "val_users": 10,
        "test_users": 20,
        "enrollment_sessions": 2,
        "random_seed": 42
    }
}
```

## Input Data Requirements

### Format
```python
{
    'user_id': {
        'S1': pandas.DataFrame (num_samples, 39),  # Session 1
        'S2': pandas.DataFrame (num_samples, 39),  # Session 2
        'S4': pandas.DataFrame (num_samples, 39),  # Session 4
        'metadata': dict  # Optional, ignored
    }
}
```

### 39 Eye Tracking Features

Must include all 39 columns:

1. **Eye Validity (2)**: `eye_valid_L`, `eye_valid_R`
2. **Eyelid Openness (2)**: `openness_L`, `openness_R`
3. **Pupil Diameter (2)**: `pupil_diameter_L`, `pupil_diameter_R`
4. **Sensor Position (4)**: `pos_sensor_L_x/y`, `pos_sensor_R_x/y`
5. **Gaze Origin (9)**: 
   - Left: `gaze_origin_L_x/y/z`
   - Right: `gaze_origin_R_x/y/z`
   - Combined: `gaze_origin_C_x/y/z`
6. **Gaze Direction (9)**:
   - Left: `gaze_direct_L_x/y/z`
   - Right: `gaze_direct_R_x/y/z`
   - Combined: `gaze_direct_C_x/y/z`
7. **Facial Expressions (4)**: `squeeze_L/R`, `wide_L/R`
8. **Pixel Coordinates (6)**: `pixel_C/L/R_x/y`

### Requirements
- **Minimum users**: 96 (for 66/10/20 split)
- **Minimum sessions per user**: 2 (for triplet loss)
- **Minimum samples per session**: 100 (for seq_len=100)
- **Session naming**: Must start with 'S' (e.g., S1, S2, S4)

## Complete Workflow

### Method 1: Single Command (Recommended)
```bash
./quickstart.sh /path/to/eye_data.pickle 200
```

This runs the entire pipeline:
1. Preprocessing
2. Training (200 epochs)
3. Automatic testing with best model

### Method 2: Step-by-Step

```bash
# 1. Preprocess
python run.py --mode preprocess --input /path/to/eye_data.pickle

# 2. Train
python run.py --mode train --epochs 200

# 3. Test
python run.py --mode test --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt
```

### Method 3: Direct Script Execution

```bash
# Preprocess
python data/preprocess.py /path/to/input.pickle

# Train
python training/train.py --epochs 200

# Continue from latest
python training/train.py --epochs 300 --initepoch 200 --continue \
    --model checkpoints/best_models/checkpoint_latest.pt

# Continue from interval checkpoint
python training/train.py --epochs 300 --initepoch 200 --continue \
    --model checkpoints/best_models/checkpoint_epoch_200.pt

# Test
python evaluation/test.py --model checkpoints/best_models/best_model.pt

# Evaluate with CSV export
python evaluation/save_embeddings.py --model checkpoints/best_models/best_model.pt --set all
```

## How It Works

### 1. Preprocessing
- Loads pandas DataFrames from input pickle
- Converts to numpy arrays (num_samples, 39)
- Filters sessions with < 100 samples
- Filters users with < 2 sessions
- Splits users: 66 train / 10 val / 20 test (reproducible)
- Normalizes using StandardScaler
- Creates enrollment data (first 2 sessions)
- Saves 4 pickle files

### 2. Training
**Triplet Loss Learning:**

For each training iteration:
1. **Select anchor user** (e.g., User A)
2. **Get anchor**: Random 100-sample window from User A, Session 1
3. **Get positive**: Random 100-sample window from User A, Session 2 (same user, different session)
4. **Get negative**: Random 100-sample window from User B, any session (different user)

**Loss Function:**
```
Loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```

- Pulls same-user embeddings closer
- Pushes different-user embeddings apart
- Learns user-specific patterns

**Validation:**
- Every 10 epochs
- Calculates EER on validation set
- Saves best model when EER improves

### 3. Testing
**Enrollment Phase:**
- Creates user templates from enrollment sessions
- Averages embeddings across sessions

**Testing Phase:**
- Generates embeddings for test sessions
- Compares with all user templates
- Calculates genuine scores (same user) and impostor scores (different users)

**Metrics Calculation:**
- EER: Where FAR = FRR
- TAR@EER: Acceptance rate at EER
- Rank-1: Correct identification rate
- AUC: ROC curve area
- D-Prime: Distribution separation
- TAR@FAR: Security/usability trade-offs

## Expected Performance

Typical results for eye tracking biometric authentication:

| Metric | Expected Range | Good Performance |
|--------|----------------|------------------|
| EER | 5-15% | < 10% |
| Rank-1 Accuracy | 80-95% | > 90% |
| AUC | 0.90-0.98 | > 0.95 |
| D-Prime | 2.0-4.0 | > 3.0 |
| Usability | 85-95% | > 90% |

Performance depends on:
- Eye tracker hardware quality
- Session variability
- User behavior consistency
- Number of enrollment sessions
- Sequence length

## Reproducibility

All random operations use seed 42:
- User splitting (66/10/20)
- Triplet sampling
- Window extraction
- PyTorch initialization
- NumPy operations

**Same input + same config = same results**

## Customization

### Change Sequence Length
```json
// config.json
"model": {
    "seq_len": 50  // Shorter → faster authentication
}
```

### Change Data Split
```json
// config.json
"data": {
    "train_users": 70,
    "val_users": 15,
    "test_users": 15
}
```

### Change Architecture
```json
// config.json
"model": {
    "d_model": 32,      // Larger model
    "num_layers": 6,    // Deeper network
    "nhead": 8          // More attention heads
}
```

### Change Training
```json
// config.json
"training": {
    "batch_size": 256,       // Smaller if OOM
    "learning_rate": 0.00001, // Lower for fine-tuning
    "epochs": 300            // Train longer
}
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Session too short | Reduce `seq_len` in config or collect more data |
| User has < 2 sessions | Collect more sessions or remove user |
| CUDA out of memory | Reduce `batch_size` to 256 or 128 |
| EER not improving | Train longer, check data quality |
| Import errors | Install: `pip install -r requirements.txt` |
| Model not found | Check path in checkpoints/best_models/ |

## File Descriptions

### Core Files
- **config.json**: All configuration
- **run.py**: Main interface
- **requirements.txt**: Python dependencies

### Documentation
- **README.md**: Complete guide
- **QUICKSTART.md**: Quick reference
- **quickstart.sh**: Automated pipeline

### Data Processing
- **data/preprocess.py**: Converts input → training format

### Model
- **models/model.py**: GazeFormer Transformer architecture

### Training
- **training/train.py**: Triplet loss training with validation

### Evaluation
- **evaluation/metrics.py**: All evaluation metrics
- **evaluation/test.py**: Comprehensive testing
- **evaluation/save_embeddings.py**: CSV generation and evaluation with flexible --set options

## Advantages Over Integrated Approach

1. **Independence**: No BehaveFormer dependencies
2. **Simplicity**: Single directory, easy to move
3. **Clarity**: Clear structure, easy to understand
4. **Maintainability**: Self-contained, easy to modify
5. **Portability**: Copy folder anywhere, works immediately

## Next Steps

1. **Prepare your data** in the required format
2. **Run preprocessing**: `python run.py --mode preprocess --input your_data.pickle`
3. **Train model**: `python run.py --mode train --epochs 200`
4. **Evaluate**: `python run.py --mode test --model checkpoints/best_models/best_model.pt`
5. **Analyze results** and iterate

## Support Files Included

- Complete documentation (README.md, QUICKSTART.md)
- Working example scripts
- Configuration template
- Automated pipeline (quickstart.sh)
- All necessary Python modules

## Summary

**GazeFormer** provides a complete, standalone implementation of eye tracking biometric authentication using the BehaveFormer architecture. It's production-ready, well-documented, and easy to use.

**Ready to go!** Just add your eye tracking data and run.
