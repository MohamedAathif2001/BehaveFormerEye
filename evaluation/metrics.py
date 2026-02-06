"""
Evaluation Metrics for Biometric Authentication
"""

import numpy as np
from scipy import interpolate

def calculate_eer(genuine_scores, impostor_scores):
    """
    Calculate Equal Error Rate (EER)
    
    Args:
        genuine_scores: Array of genuine comparison scores
        impostor_scores: Array of impostor comparison scores
    
    Returns:
        eer: Equal Error Rate
        eer_threshold: Threshold at EER
    """
    # Create range of thresholds
    thresholds = np.linspace(
        min(genuine_scores.min(), impostor_scores.min()),
        max(genuine_scores.max(), impostor_scores.max()),
        1000
    )
    
    far_values = []
    frr_values = []
    
    for threshold in thresholds:
        # False Accept Rate: impostor scores < threshold (accepted when they shouldn't be)
        far = np.sum(impostor_scores < threshold) / len(impostor_scores)
        # False Reject Rate: genuine scores >= threshold (rejected when they shouldn't be)
        frr = np.sum(genuine_scores >= threshold) / len(genuine_scores)
        far_values.append(far)
        frr_values.append(frr)
    
    far_values = np.array(far_values)
    frr_values = np.array(frr_values)
    
    # Find EER (where FAR = FRR)
    min_diff_idx = np.argmin(np.abs(far_values - frr_values))
    eer = (far_values[min_diff_idx] + frr_values[min_diff_idx]) / 2
    eer_threshold = thresholds[min_diff_idx]
    
    return eer, eer_threshold, far_values, frr_values, thresholds

def calculate_auc(far_values, frr_values):
    """
    Calculate Area Under Curve (AUC) for ROC
    
    Args:
        far_values: False Accept Rates
        frr_values: False Reject Rates
    
    Returns:
        auc: Area under the ROC curve
    """
    # TAR = 1 - FRR
    tar_values = 1 - frr_values
    
    # Calculate AUC using trapezoidal rule
    auc = np.trapz(tar_values, far_values)
    
    return auc

def calculate_d_prime(genuine_scores, impostor_scores):
    """
    Calculate d-prime (discriminability index)
    
    Args:
        genuine_scores: Array of genuine comparison scores
        impostor_scores: Array of impostor comparison scores
    
    Returns:
        d_prime: Discriminability index
    """
    mean_genuine = np.mean(genuine_scores)
    mean_impostor = np.mean(impostor_scores)
    var_genuine = np.var(genuine_scores)
    var_impostor = np.var(impostor_scores)
    
    pooled_std = np.sqrt(0.5 * (var_genuine + var_impostor))
    
    d_prime = (mean_genuine - mean_impostor) / pooled_std
    
    return d_prime

def calculate_tar_at_far(far_values, frr_values, thresholds, target_far):
    """
    Calculate True Accept Rate at a specific False Accept Rate
    
    Args:
        far_values: Array of FAR values
        frr_values: Array of FRR values
        thresholds: Array of threshold values
        target_far: Target FAR level
    
    Returns:
        tar: True Accept Rate at target FAR
        threshold: Threshold at target FAR
    """
    # Find threshold that gives closest FAR to target
    idx = np.argmin(np.abs(far_values - target_far))
    
    tar = 1 - frr_values[idx]
    threshold = thresholds[idx]
    
    return tar, threshold

def calculate_rank_accuracy(test_embeddings, user_templates):
    """
    Calculate Rank-1 identification accuracy
    
    Args:
        test_embeddings: Dictionary {user_id: [embeddings]}
        user_templates: Dictionary {user_id: template_embedding}
    
    Returns:
        rank1_accuracy: Percentage of correct rank-1 identifications
    """
    correct = 0
    total = 0
    
    for user_id in test_embeddings:
        if user_id not in user_templates:
            continue
        
        for test_emb in test_embeddings[user_id]:
            # Calculate similarity with all templates
            similarities = []
            template_ids = []
            
            for template_id, template in user_templates.items():
                # Use negative distance as similarity
                sim = -np.linalg.norm(test_emb - template)
                similarities.append(sim)
                template_ids.append(template_id)
            
            # Check if correct user has highest similarity
            max_idx = np.argmax(similarities)
            if template_ids[max_idx] == user_id:
                correct += 1
            total += 1
    
    rank1_accuracy = correct / total if total > 0 else 0
    
    return rank1_accuracy

def calculate_usability(genuine_scores, threshold):
    """
    Calculate usability (genuine accept rate at threshold)
    
    Args:
        genuine_scores: Array of genuine comparison scores
        threshold: Decision threshold
    
    Returns:
        usability: Proportion of genuine users accepted
    """
    accepted = np.sum(genuine_scores >= threshold)
    usability = accepted / len(genuine_scores)
    
    return usability

def calculate_frwi(scores, threshold, periods, labels):
    """
    Calculate False Reject Within Interval (FRWI)
    Time until genuine user is accepted (max time for false rejection)
    
    Args:
        scores: Array of distance scores
        threshold: Decision threshold
        periods: Array of time periods for each sequence
        labels: Array of labels (1 for genuine, 0 for impostor)
    
    Returns:
        frwi: Maximum time (in minutes) a genuine user is rejected
    """
    # Convert scores to predictions (1 if accepted, 0 if rejected)
    # Lower distance = accepted, so score <= threshold means accept
    preds = [1 if score <= threshold else 0 for score in scores]
    
    values = []
    time = 0
    active = True
    
    for i, pred in enumerate(preds):
        # Only consider genuine users (label == 1)
        if labels[i] == 0:
            continue
        
        # If accepted and we were tracking rejection time
        if pred == 1 and active:
            values.append(time)
            time = 0
            active = False
        # If rejected
        elif pred == 0:
            time = time + periods[i]
            if not active:
                active = True
    
    # Return max time in minutes (0 if no rejections)
    return max(values) / 60.0 if len(values) != 0 else 0

def calculate_fawi(scores, threshold, periods, labels):
    """
    Calculate False Accept Within Interval (FAWI)
    Time until impostor is rejected (max time for false acceptance)
    
    Args:
        scores: Array of distance scores
        threshold: Decision threshold
        periods: Array of time periods for each sequence
        labels: Array of labels (1 for genuine, 0 for impostor)
    
    Returns:
        fawi: Maximum time (in minutes) an impostor is accepted
    """
    # Convert scores to predictions (1 if accepted, 0 if rejected)
    # Lower distance = accepted, so score <= threshold means accept
    preds = [1 if score <= threshold else 0 for score in scores]
    
    values = []
    time = 0
    active = True
    
    for i, pred in enumerate(preds):
        # Only consider impostors (label == 0)
        if labels[i] == 1:
            continue
        
        # If rejected and we were tracking acceptance time
        if pred == 0 and active:
            values.append(time)
            time = 0
            active = False
        # If accepted
        elif pred == 1:
            time = time + periods[i]
            if not active:
                active = True
    
    # Return max time in minutes (0 if no acceptances)
    return max(values) / 60.0 if len(values) != 0 else 0
