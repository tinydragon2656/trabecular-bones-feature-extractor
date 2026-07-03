"""Evaluation script for trained model"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime

import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import DataLoader
from src.utils import load_config, calculate_metrics, save_results, log_message
from src.visualization import Visualizer


def evaluate_model(model_path, config_path):
    """
    Evaluate trained model on test set
    
    Args:
        model_path: Path to trained model
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    log_file = os.path.join(config['paths']['results_dir'], 
                            f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    log_message("=" * 80, log_file)
    log_message(f"Evaluation started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
    log_message("=" * 80, log_file)
    
    try:
        # Load model
        log_message(f"Loading model from {model_path}", log_file)
        model = tf.keras.models.load_model(model_path)
        
        # Load data
        log_message("Loading test data...", log_file)
        data_loader = DataLoader(
            image_dir=config['paths']['images_dir'],
            mask_dir=config['paths']['masks_dir'],
            img_size=config['data']['image_size'],
            augment=False
        )
        
        datasets = data_loader.prepare_datasets()
        X_test, y_test = datasets['test']
        
        # Make predictions
        log_message("Making predictions...", log_file)
        y_pred = model.predict(X_test)
        
        # Calculate metrics for each sample
        all_metrics = []
        for i in range(len(X_test)):
            metrics = calculate_metrics(y_test[i], y_pred[i], threshold=config['post_processing']['threshold'])
            all_metrics.append(metrics)
        
        # Average metrics
        avg_metrics = {key: np.mean([m[key] for m in all_metrics]) for key in all_metrics[0].keys()}
        std_metrics = {key: np.std([m[key] for m in all_metrics]) for key in all_metrics[0].keys()}
        
        log_message("\nAverage Metrics:", log_file)
        for key, value in avg_metrics.items():
            log_message(f"{key}: {value:.4f} ± {std_metrics[key]:.4f}", log_file)
        
        # Save results
        results = {
            'average_metrics': avg_metrics,
            'std_metrics': std_metrics,
            'individual_metrics': all_metrics
        }
        
        results_path = os.path.join(config['paths']['results_dir'], 'evaluation_results.json')
        save_results(results, results_path)
        log_message(f"\nResults saved to {results_path}", log_file)
        
        # Create visualizations
        log_message("Creating visualizations...", log_file)
        visualizer = Visualizer(config['paths']['visualizations_dir'])
        
        # Plot segmentation results
        vis_path = os.path.join(config['paths']['visualizations_dir'], 'segmentation_results.png')
        visualizer.plot_segmentation_results(X_test, y_test, y_pred, num_samples=5, save_path=vis_path)
        
        # Plot metrics
        metrics_path = os.path.join(config['paths']['visualizations_dir'], 'metrics_comparison.png')
        visualizer.plot_metrics_comparison(avg_metrics, save_path=metrics_path)
        
        log_message("Visualizations saved", log_file)
        
        log_message("=" * 80, log_file)
        log_message(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
        log_message("=" * 80, log_file)
        
    except Exception as e:
        log_message(f"Error during evaluation: {str(e)}", log_file)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument('--model', default='models/best_model.h5', help='Path to trained model')
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    
    args = parser.parse_args()
    
    evaluate_model(args.model, args.config)
