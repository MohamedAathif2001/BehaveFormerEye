# FRWI and FAWI Implementation Fix

## The Problem

Our initial implementation **mixed all users' data together**, which broke the temporal continuity requirement for continuous authentication metrics.

### What FRWI and FAWI Measure

- **FRWI (False Rejection Within Interval)**: Maximum time a **genuine user's continuous session** is rejected before being accepted
- **FAWI (False Acceptance Within Interval)**: Maximum time an **impostor's continuous attack** is accepted before being rejected

### Why Per-User Calculation is Critical

**Example Scenario:**
- User A logs in → verification sequence 1, 2, 3, 4, 5 (continuous session)
- We need to track: How long does User A stay rejected before the system accepts them?

**Wrong Approach (our initial implementation):**
```
scores = [User1_genuine, User1_impostors, User2_genuine, User2_impostors, ...]
labels = [1, 0, 0, ..., 1, 0, 0, ...]
```
This mixes different users' sessions → no temporal continuity!

**Correct Approach (BehaveFormer & fixed implementation):**
```python
# For EACH user separately:
User1: scores = [genuine1, genuine2, ..., impostor1, impostor2, ...]
       labels = [1, 1, 1, 1, 1, 0, 0, 0, ...]
       
User2: scores = [genuine1, genuine2, ..., impostor1, impostor2, ...]
       labels = [1, 1, 1, 1, 1, 0, 0, 0, ...]

# Calculate FRWI/FAWI for each user, then average
frwi_per_user = [calculate_frwi(User1), calculate_frwi(User2), ...]
frwi_final = mean(frwi_per_user)
```

## The Fix

### Before (WRONG):
```python
all_scores = []
all_labels = []
all_periods = []

for user_id in users:
    # Genuine scores
    for sequence in user_sequences:
        all_scores.append(distance)
        all_labels.append(1)
        all_periods.append(duration)
    
    # Impostor scores
    for impostor in other_users:
        for sequence in user_sequences:
            all_scores.append(distance)
            all_labels.append(0)
            all_periods.append(duration)

# Calculate FRWI/FAWI on mixed data
frwi = calculate_frwi(all_scores, threshold, all_periods, all_labels)
```

### After (CORRECT):
```python
per_user_data = {}

for user_id in users:
    user_scores = []
    user_labels = []
    user_periods = []
    
    # Genuine scores FIRST (continuous session)
    for sequence in user_sequences:
        user_scores.append(distance)
        user_labels.append(1)
        user_periods.append(duration)
    
    # Impostor scores AFTER (impostor attacks)
    for impostor in other_users:
        for sequence in user_sequences:
            user_scores.append(distance)
            user_labels.append(0)
            user_periods.append(duration)
    
    # Store per-user data
    per_user_data[user_id] = {
        'scores': user_scores,
        'labels': user_labels,
        'periods': user_periods
    }

# Calculate FRWI/FAWI per user, then average
frwi_values = []
for user_id, data in per_user_data.items():
    frwi_values.append(calculate_frwi(data['scores'], threshold, 
                                     data['periods'], data['labels']))

frwi = mean(frwi_values)
```

## Key Differences

| Aspect | Wrong Approach | Correct Approach |
|--------|---------------|------------------|
| Data Organization | All users mixed together | Per-user calculations |
| Temporal Continuity | Broken (jumps between users) | Preserved (continuous per user) |
| FRWI Interpretation | Meaningless (mixed sessions) | Max time User X is rejected |
| FAWI Interpretation | Meaningless (mixed sessions) | Max time impostors attacking User X are accepted |
| Final Value | Single calculation on mixed data | Average of per-user calculations |

## How BehaveFormer Does It

From `BehaveFormer/experiments/keystroke/HMOGDB/test.py`:

```python
def get_evaluate_results(feature_embeddings, num_enroll_sessions):
    _frwi = []
    _fawi = []
    
    # Loop over each user
    for i in range(feature_embeddings.shape[0]):
        # Concatenate: [this user's genuine sessions] + [all impostor sessions]
        all_ver_embeddings = torch.cat([
            feature_embeddings[i, num_enroll_sessions:],  # Genuine (5 sessions)
            torch.flatten(feature_embeddings[:i, num_enroll_sessions:], ...),  # Impostors
            torch.flatten(feature_embeddings[i+1:, num_enroll_sessions:], ...)
        ], dim=0)
        
        scores = cal_session_distance(all_ver_embeddings, 
                                      feature_embeddings[i, :num_enroll_sessions])
        
        # Labels: [1,1,1,1,1, 0,0,0,...]
        labels = torch.tensor([1] * 5 + [0] * (num_users - 1) * 5)
        
        # Periods for each sequence
        periods = get_periods(i)
        
        # Calculate for THIS user
        frwi = Metric.calculate_FRWI(scores, threshold, periods, labels)
        fawi = Metric.calculate_FAWI(scores, threshold, periods, labels)
        
        _frwi.append(frwi)
        _fawi.append(fawi)
    
    # Return averages
    return np.mean(_frwi), np.mean(_fawi)
```

## Impact on Results

The corrected implementation will likely show:
- **Different FRWI values**: Now correctly measures continuous session rejection time
- **Different FAWI values**: Now correctly measures continuous impostor acceptance time
- **More meaningful metrics**: Values now represent actual continuous authentication scenarios

## Files Modified

- `/GazeFormer/evaluation/save_embeddings.py`:
  - Lines 147-165: Changed to per-user data collection
  - Lines 212-226: Calculate FRWI/FAWI per user and average
  - Line 251: Updated print statement to reflect per-user averaging
