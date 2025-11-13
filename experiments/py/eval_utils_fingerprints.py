import os
import yaml
import argparse
import random
import logging
import numpy as np
import datetime
import torch
from accelerate import Accelerator
from transformers import set_seed
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve
from scipy.stats import ks_2samp
from scipy.spatial.distance import mahalanobis

import torch
from fingerprint.fingerprint_factory import create_fingerprint_method
from fingerprint.utils.wrap_model import WrapModel

def check_fingerprint(fingerprint_method, original_model_wrap, attacked_model, attacked_tokenizer): 

    # fingerprint_config = load_config(fingerprint_config) 
    accelerator = setup_environment()
    # fingerprint_method = create_fingerprint_method(fingerprint_config, accelerator=accelerator)
    # fingerprint_method.prepare(train_models=None)

    # self.training_models = {}
    # for model_name in self.config["training_data"]["models"]:
    #     if model_name in self.models.keys():
    #         self.training_models[model_name] = self.models[model_name]


    attacked_model_wrap = WrapModel(attacked_model, 
                                    attacked_model.device, 
                                    accelerator=accelerator, 
                                    tokenizer=attacked_tokenizer)
    
    if original_model_wrap.fingerprint == None:
        fingerprint_original = fingerprint_method.get_fingerprint(original_model_wrap)
        original_model_wrap.set_fingerprint(fingerprint_original)
    else:
        fingerprint_original = original_model_wrap.fingerprint

    fingerprint_attacked = fingerprint_method.get_fingerprint(attacked_model_wrap)
    attacked_model_wrap.set_fingerprint(fingerprint_attacked)

    similarity = fingerprint_method.compare_fingerprints(
                    base_model=original_model_wrap, testing_model=attacked_model_wrap
                )
    
    del fingerprint_method
    torch.cuda.empty_cache()

    return similarity, fingerprint_original, fingerprint_attacked

def load_config(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Config file {file_path} does not exist.")
    with open(file_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    return config_dict


def setup_environment():
    """Setup random seed and device"""
    set_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    # accelerator = Accelerator(device_placement=True, mixed_precision='no')
    accelerator = Accelerator()

    return accelerator

def evaluate_fp_results(fp_results):
    ### compute global threshold
    all_similarities = []
    all_labels = []
    for similarity in fp_results["similarity"]:
        all_similarities.append(similarity)
    for label in fp_results["label"]:
        all_labels.append(label)
    similarities = np.array(all_similarities)
    labels = np.array(all_labels)
    
    if len(np.unique(labels)) > 1:  
        fpr, tpr, thresholds = roc_curve(labels, similarities)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
    else:
        # If only one class present, use default threshold
        optimal_threshold = 0.5
    
    if len(np.unique(labels)) > 1:  # Need both positive and negative samples
        # Calculate AUC and ROC curve
        auc = roc_auc_score(labels, similarities)
        fpr_curve, tpr_curve, thresholds_curve = roc_curve(labels, similarities)
        
        # Calculate TPR at 1% FPR
        tpr_at_1_fpr = _calculate_tpr_at_fpr(fpr_curve, tpr_curve, target_fpr=0.01)
        
        # Calculate KS statistic
        ks_statistic = _calculate_ks_statistic(similarities, labels)
        
        # Calculate Mahalanobis distance
        mahalanobis_distance = _calculate_mahalanobis_distance(similarities, labels)
        
        if optimal_threshold is None:
            # Calculate optimal threshold if not provided
            optimal_idx = np.argmax(tpr_curve - fpr_curve)
            used_threshold = thresholds_curve[optimal_idx]
        else:
            # Use the provided threshold
            used_threshold = optimal_threshold
        
        # Make predictions using the threshold
        predictions = (similarities >= used_threshold).astype(int)
        
        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
        
        # Calculate accuracy
        accuracy = accuracy_score(labels, predictions)
        
        # Calculate rates
        # TPR (True Positive Rate) = TP / (TP + FN) = Sensitivity = Recall
        tpr_rate = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # TNR (True Negative Rate) = TN / (TN + FP) = Specificity
        tnr_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # FPR (False Positive Rate) = FP / (FP + TN) = 1 - TNR
        fpr_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        # FNR (False Negative Rate) = FN / (FN + TP) = 1 - TPR
        fnr_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
    else:
        # If only one class present, set default values
        auc = 0.5
        tpr_at_1_fpr = 0.0  # Cannot calculate TPR at 1% FPR with only one class
        ks_statistic = 0.0  # Cannot calculate KS statistic with only one class
        mahalanobis_distance = 0.0  # Cannot calculate Mahalanobis distance with only one class
        used_threshold = optimal_threshold if optimal_threshold is not None else 0.5
        if len(labels) > 0 and labels[0] == 1:  # All positive
            tp, fp, tn, fn = len(labels), 0, 0, 0
            tpr_rate = 1.0  # All true positives
            tnr_rate = 0.0  # No true negatives
            fpr_rate = 0.0  # No false positives
            fnr_rate = 0.0  # No false negatives
        else:  # All negative or no labels
            tp, fp, tn, fn = 0, 0, len(labels), 0
            tpr_rate = 0.0  # No true positives
            tnr_rate = 1.0 if len(labels) > 0 else 0.0  # All true negatives
            fpr_rate = 0.0  # No false positives
            fnr_rate = 0.0  # No false negatives
        accuracy = 1.0 if len(labels) > 0 else 0.0
    
    return {
        'TPR': float(tpr_rate),
        'TNR': float(tnr_rate),
        'FPR': float(fpr_rate),
        'FNR': float(fnr_rate),
        'AUC': float(auc),
        'Accuracy': float(accuracy),
        'Threshold': float(used_threshold),
        'Total_Samples': len(similarities),
        'Mean_Diff': float(_calculate_mean_difference(similarities, labels)),
        'TPR_at_1_FPR': float(tpr_at_1_fpr),
        'KS_Statistic': float(ks_statistic),
        'Mahalanobis_Distance': float(mahalanobis_distance)
    }

def _calculate_tpr_at_fpr(fpr_curve, tpr_curve, target_fpr=0.01):
    """
    Calculate TPR at a specific FPR threshold.
    
    Args:
        fpr_curve: Array of FPR values from ROC curve
        tpr_curve: Array of TPR values from ROC curve
        target_fpr: Target FPR threshold (default: 0.01 for 1%)
        
    Returns:
        float: TPR at the target FPR threshold
    """
    
    # Find the index where FPR is closest to target_fpr but not exceeding it
    # We want the highest TPR where FPR <= target_fpr
    valid_indices = np.where(fpr_curve <= target_fpr)[0]
    
    if len(valid_indices) == 0:
        # If no point has FPR <= target_fpr, return 0
        return 0.0
    
    # Among valid points, find the one with maximum TPR
    best_idx = valid_indices[np.argmax(tpr_curve[valid_indices])]
    
    return tpr_curve[best_idx]

def _calculate_mean_difference(similarities, labels):
    """
    Calculate the mean difference between positive and negative predictions.
    
    Args:
        similarities: Array of similarity scores (predictions)
        labels: Array of true labels
        
    Returns:
        float: Mean of positive predictions minus mean of negative predictions
    """
    # Separate similarities by true labels
    positive_similarities = similarities[labels == 1]
    negative_similarities = similarities[labels == 0]
    
    # Calculate means
    positive_mean = positive_similarities.mean() if len(positive_similarities) > 0 else 0.0
    negative_mean = negative_similarities.mean() if len(negative_similarities) > 0 else 0.0
    
    # Return the difference
    mean_diff = positive_mean - negative_mean
    
    return mean_diff

def _calculate_ks_statistic(similarities, labels):
    """
    Calculate Kolmogorov-Smirnov statistic between positive and negative samples.
    
    Args:
        similarities: Array of similarity scores
        labels: Array of true labels
        
    Returns:
        float: KS statistic (0-1, higher means better separation)
    """
    
    # Separate similarities by true labels
    positive_similarities = similarities[labels == 1]
    negative_similarities = similarities[labels == 0]
    
    if len(positive_similarities) == 0 or len(negative_similarities) == 0:
        # Cannot calculate KS statistic with only one class
        return 0.0
    
    # Calculate KS statistic using scipy.stats.ks_2samp
    # This returns the KS statistic and p-value, we only need the statistic
    ks_statistic, _ = ks_2samp(positive_similarities, negative_similarities)
    
    return ks_statistic

def _calculate_mahalanobis_distance(similarities, labels):
    """
    Calculate Mahalanobis distance between positive and negative sample distributions.
    
    Args:
        similarities: Array of similarity scores
        labels: Array of true labels
        
    Returns:
        float: Mahalanobis distance (higher means better separation)
    """
    
    # Separate similarities by true labels
    positive_similarities = similarities[labels == 1]
    negative_similarities = similarities[labels == 0]
    
    if len(positive_similarities) < 2 or len(negative_similarities) < 2:
        # Cannot calculate Mahalanobis distance with insufficient samples
        return 0.0
    
    try:
        # For 1D data, we need to treat it as multivariate
        # We'll use the similarity scores directly and add some derived features
        
        # Calculate means
        pos_mean = np.mean(positive_similarities)
        neg_mean = np.mean(negative_similarities)
        
        # Create feature vectors (similarity, squared similarity, log similarity)
        # This gives us a multivariate representation for better Mahalanobis calculation
        pos_features = np.column_stack([
            positive_similarities,
            positive_similarities**2,
            np.log(np.maximum(positive_similarities, 1e-10))  # Avoid log(0)
        ])
        
        neg_features = np.column_stack([
            negative_similarities,
            negative_similarities**2,
            np.log(np.maximum(negative_similarities, 1e-10))  # Avoid log(0)
        ])
        
        # Combine all features to compute pooled covariance
        all_features = np.vstack([pos_features, neg_features])
        
        # Calculate pooled covariance matrix
        cov_matrix = np.cov(all_features.T)
        
        # Add small regularization to avoid singular matrix
        regularization = 1e-6
        cov_matrix += regularization * np.eye(cov_matrix.shape[0])
        
        # Calculate mean vectors
        pos_mean_vec = np.mean(pos_features, axis=0)
        neg_mean_vec = np.mean(neg_features, axis=0)
        
        # Calculate Mahalanobis distance between the two mean vectors
        diff_vec = pos_mean_vec - neg_mean_vec
        
        # Compute inverse of covariance matrix
        cov_inv = np.linalg.inv(cov_matrix)
        
        # Calculate Mahalanobis distance
        mahal_dist = np.sqrt(diff_vec.T @ cov_inv @ diff_vec)
        
        return mahal_dist
        
    except (np.linalg.LinAlgError, ValueError):
        # In case of numerical issues, fall back to normalized Euclidean distance
        pos_mean = np.mean(positive_similarities)
        neg_mean = np.mean(negative_similarities)
        pos_std = np.std(positive_similarities)
        neg_std = np.std(negative_similarities)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((len(positive_similarities) - 1) * pos_std**2 + 
                                (len(negative_similarities) - 1) * neg_std**2) / 
                            (len(positive_similarities) + len(negative_similarities) - 2))
        
        if pooled_std > 0:
            normalized_distance = abs(pos_mean - neg_mean) / pooled_std
        else:
            normalized_distance = 0.0
            
        return normalized_distance