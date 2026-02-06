# GazeFormer Quick Start Guide

One-page reference for common operations.

## Installation
```bash
cd GazeFormer
pip install -r requirements.txt
```

## Commands

### Preprocessing
```bash
python run.py --mode preprocess --input /path/to/data.pickle
```

### Training
```bash
# Basic training
python run.py --mode train

# Custom epochs
python run.py --mode train --epochs 300

# Continue from latest checkpoint
python run.py --mode continue --epochs 400 --initepoch 200 \
    --model checkpoints/best_models/checkpoint_latest.pt

# Continue from interval checkpoint
python run.py --mode continue --epochs 400 --initepoch 200 \
    --model checkpoints/best_models/checkpoint_epoch_200.pt
```

### Testing
```bash
# Standard testing
python run.py --mode test --model checkpoints/best_models/best_model.pt
```

### Evaluation with CSV Export
```bash
# Generate embeddings and metrics for both val and test
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set all

# Evaluate only validation set
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set val

# Evaluate only test set
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set test

# Re-calculate metrics from existing CSVs (no model needed)
python run.py --mode evaluate --set all
```

## Input Data Format

```python
{
    'user_id': {
        'S1': pd.DataFrame (samples, 39 features),
        'S2': pd.DataFrame (samples, 39 features),
        'S4': pd.DataFrame (samples, 39 features),
        'metadata': dict  # optional
    }
}
```

## 39 Required Features

```
eye_valid_L, eye_valid_R
openness_L, openness_R
pupil_diameter_L, pupil_diameter_R
pos_sensor_L_x, pos_sensor_L_y, pos_sensor_R_x, pos_sensor_R_y
gaze_origin_L_x/y/z, gaze_origin_R_x/y/z, gaze_origin_C_x/y/z
gaze_direct_L_x/y/z, gaze_direct_R_x/y/z, gaze_direct_C_x/y/z
squeeze_L, squeeze_R, wide_L, wide_R
pixel_C_x/y, pixel_L_x/y, pixel_R_x/y
```

## Configuration

Edit `config.json`:
```json
{
    "model": {
        "seq_len": 100,        // Window size
        "embedding_dim": 64    // Output dimension
    },
    "training": {
        "batch_size": 512,     // Triplets per batch
        "learning_rate": 0.0001,
        "epochs": 200
    },
    "data": {
        "train_users": 66,
        "val_users": 10,
        "test_users": 20,
        "enrollment_sessions": 2,
        "random_seed": 42      // Reproducibility
    }
}
```

## File Structure

```
GazeFormer/
├── config.json
├── run.py
├── data/
│   ├── preprocess.py
│   └── *.pickle (generated)
├── models/model.py
├── training/train.py
├── evaluation/
│   ├── metrics.py
│   ├── test.py
│   └── save_embeddings.py
├── embeddings/
│   ├── validation_embeddings.csv
│   ├── test_embeddings.csv
│   └── metrics_summary.json
└── checkpoints/best_models/
    ├── checkpoint_latest.pt           # Latest model
    ├── best_model_epoch_X_eer_Y.pt   # Best model
    └── checkpoint_epoch_X.pt         # Interval checkpoints
```

## Requirements

- **Users**: ≥96 (for 66/10/20 split)
- **Sessions per user**: ≥2
- **Samples per session**: ≥100
- **Session naming**: S1, S2, S4, etc.

## Evaluation Metrics

- **EER**: Equal Error Rate
- **TAR@EER**: True Accept Rate at EER
- **Rank-1**: Identification accuracy
- **AUC**: Area Under Curve
- **D-Prime**: Discriminability
- **Usability**: User acceptance rate
- **TAR@FAR**: Security vs usability trade-offs

**CSV Output:**
- `embeddings/validation_embeddings.csv` - All validation embeddings
- `embeddings/test_embeddings.csv` - All test embeddings
- `embeddings/metrics_summary.json` - Calculated metrics
- Each row: user_id, session_id, sequence_idx, type (enrollment/verification), 64 embedding dimensions

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Session too short | Reduce `seq_len` in config |
| Only 1 session | Need ≥2 sessions per user |
| CUDA OOM | Reduce `batch_size` to 256/128 |
| EER not improving | Train longer, check data quality |

## Expected Performance

- EER: 5-15%
- Rank-1: 80-95%
- AUC: 0.90-0.98
- D-Prime: 2.0-4.0

## Direct Script Usage

```bash
# Preprocessing
python data/preprocess.py /path/to/input.pickle

# Training
python training/train.py --epochs 200

# Testing
python evaluation/test.py --model checkpoints/best_models/best_model.pt

# Evaluation with CSV export
python evaluation/save_embeddings.py --model checkpoints/best_models/best_model.pt --set all
```

## Quick Example Workflow

```bash
# 1. Preprocess
python run.py --mode preprocess --input ~/data/eye_data.pickle

# 2. Train
python run.py --mode train --epochs 200

# 3. Test
python run.py --mode test --model checkpoints/best_models/best_model_epoch_200_eer_0.0845.pt
```

## Model Architecture Summary

```
Input (100, 39)
→ Projection (100, 20)
→ Transformer (5 layers, 5 heads)
→ Pool (20)
→ FC Layers (20→500→250→64)
→ Output (64)
```

## Reproducibility

All random operations seeded with `random_seed: 42`:
- Data splitting
- Triplet sampling
- Model initialization
- Training order

Same data + same config = same results
