"""Utility functions"""

import os
import json
import yaml
import numpy as np
from pathlib import Path


def load_config(config_path):
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config.yaml
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_directories(config):
    """
    Create necessary directories from config
    
    Args:
        config: Configuration dictionary
    """
    paths = config['paths']
    
    for key, path in paths.items():
        Path(path).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {path}")


def save_config(config, output_path):
    """
    Save configuration to JSON file
    
    Args:
        config: Configuration dictionary
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=4)


def calculate_metrics(y_true, y_pred, threshold=0.5):
    """
    Calculate segmentation metrics
    
    Args:
        y_true: Ground truth masks
        y_pred: Predicted masks
        threshold: Prediction threshold
    
    Returns:
        Dictionary of metrics
    """
    y_pred_binary = (y_pred > threshold).astype(np.uint8)
    y_true_binary = y_true.astype(np.uint8)
    
    # Flatten
    y_true_flat = y_true_binary.flatten()
    y_pred_flat = y_pred_binary.flatten()
    
    # Dice coefficient
    intersection = np.sum(y_true_flat * y_pred_flat)
    union = np.sum(y_true_flat) + np.sum(y_pred_flat)
    dice = 2.0 * intersection / (union + 1e-5)
    
    # Jaccard (IoU)
    jaccard = intersection / (union - intersection + 1e-5)
    
    # Precision
    tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
    fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
    precision = tp / (tp + fp + 1e-5)
    
    # Recall
    fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
    recall = tp / (tp + fn + 1e-5)
    
    # F1 Score
    f1 = 2 * (precision * recall) / (precision + recall + 1e-5)
    
    return {
        'dice': dice,
        'jaccard': jaccard,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def save_results(results, output_path):
    """
    Save results to JSON file
    
    Args:
        results: Results dictionary
        output_path: Output file path
    """
    # Convert numpy values to Python native types
    def convert_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        return obj
    
    results_converted = convert_types(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_converted, f, indent=4)


def log_message(message, log_file=None):
    """
    Log message to console and optionally to file
    
    Args:
        message: Message to log
        log_file: Optional log file path
    """
    print(message)
    
    if log_file:
        with open(log_file, 'a') as f:
            f.write(message + '\n')
