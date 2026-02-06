# GazeFormer Evaluation Protocol

## Dataset Split (66/15/15)

```
Total Users (96+)
├── Training Users (66) → Used for training the model
├── Validation Users (15) → Used during training to monitor performance  
└── Test Users (15) → Used for final evaluation (NEVER seen during training)
```

**Important**: These are **completely distinct** user sets. No user appears in multiple splits.

## How Testing Works

Unlike training, testing requires **enrollment** (creating a reference) and **verification** (testing against that reference).

### Session Split Within Test Set

For each test user, their sessions are split:

```
Test User's Sessions: [S1, S2, S4]
                       │    │    │
                       └────┴────┴─────► Split into:
                       
├── Enrollment (First 1 session): [S1]
│   → Used to create user's "template" (reference embedding)
│
└── Verification (Remaining sessions): [S2, S4]  
    → Used to test if system can identify the user
```

### Evaluation Process

```python
# For each test user:

# 1. Create Template
template = average(embeddings_from_enrollment_sessions)

# 2. Generate Scores
for each_verification_sequence:
    distance = ||verification_embedding - template||
    
    if same_user:
        genuine_scores.append(distance)  # Should be LOW
    else:
        impostor_scores.append(distance)  # Should be HIGH
        
# 3. Calculate Metrics
EER = find_threshold_where_FAR_equals_FRR(genuine_scores, impostor_scores)
```

## Visual Example

```
User 42's sessions:
┌─────────────────────────────────────────────┐
│ S1: 500 samples  →  ENROLLMENT              │
│                      (Create template)       │
├─────────────────────────────────────────────┤
│ S2: 450 samples  →  VERIFICATION            │
│ S4: 480 samples      (Test against template)│
└─────────────────────────────────────────────┘

Template = mean([emb(S1_seq1), emb(S1_seq2), ..., emb(S1_seqN)])

Genuine attempts:
  - S2 sequences vs User 42's template → Should be LOW distance
  - S4 sequences vs User 42's template → Should be LOW distance

Impostor attempts:
  - S2 sequences vs OTHER users' templates → Should be HIGH distance
  - S4 sequences vs OTHER users' templates → Should be HIGH distance
```

## Key Metrics

- **EER (Equal Error Rate)**: When FAR = FRR. Lower is better. Typical: 5-15%
- **TAR@FAR**: True Accept Rate at specific False Accept Rates (0.1%, 1%, 10%)
- **Rank-1**: Percentage of times correct user is ranked first
- **AUC**: Area Under ROC Curve (higher is better, 0.90-0.98 typical)

## Why This Matters

1. **Realistic**: In real-world biometrics, you first "enroll" (e.g., setup fingerprint) then "verify" (unlock phone)
2. **Fair**: Each user gets a chance to create a template before being tested
3. **Standard**: This is the protocol used in biometric research papers

## Config Settings

```json
{
    "data": {
        "train_users": 66,      // Training set
        "val_users": 15,        // Validation set  
        "test_users": 15,       // Test set
        "enrollment_sessions": 1 // First N sessions for enrollment
    }
}
```

If you have 3 sessions per user and `enrollment_sessions=1`:
- 1 session for enrollment (creates template)
- 2 sessions for verification (testing)

If you have 3 sessions per user and `enrollment_sessions=2`:
- 2 sessions for enrollment (better template, more data)
- 1 session for verification (less test data)

**Recommendation**: Use `enrollment_sessions=1` to maximize verification data.
## Evaluation Commands

GazeFormer provides two evaluation modes:

### 1. Standard Testing (Console Output)

```bash
python run.py --mode test --model checkpoints/best_models/best_model.pt
```

- Prints metrics to console
- No CSV files generated
- Quick evaluation for monitoring training progress

### 2. Evaluation with CSV Export

```bash
# Evaluate both validation and test sets
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set all

# Evaluate only validation set
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set val

# Evaluate only test set
python run.py --mode evaluate --model checkpoints/best_models/best_model.pt --set test

# Re-calculate metrics from existing CSV files (no model needed)
python run.py --mode evaluate --set all
```

**Output Files:**
- `embeddings/validation_embeddings.csv` - All validation embeddings (if --set includes val)
- `embeddings/test_embeddings.csv` - All test embeddings (if --set includes test)
- `embeddings/metrics_summary.json` - Calculated metrics

**CSV Format:**
Each row contains:
- `user_id` - User identifier
- `session_id` - Session identifier (S1, S2, S4, etc.)
- `sequence_idx` - Sequence number within session
- `type` - Either "enrollment" or "verification"
- `emb_0` to `emb_63` - 64-dimensional embedding vector

**Evaluation Modes:**
- **With --model**: Generates new embeddings from model, saves to CSV, calculates metrics
- **Without --model**: Uses existing CSV files, only calculates metrics (fails if CSVs don't exist)
- **--set all**: Processes both validation and test sets, calculates combined metrics
- **--set val**: Only processes validation set
- **--set test**: Only processes test set

**Use Cases:**
- Generate CSVs for further analysis in pandas/R
- Save embeddings for visualization (t-SNE, UMAP)
- Re-calculate metrics with different thresholds without regenerating embeddings
- Compare multiple models using same evaluation protocol