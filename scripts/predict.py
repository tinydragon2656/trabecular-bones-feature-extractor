"""Prediction and feature extraction script"""

import os
import sys
import argparse
import numpy as np
import cv2
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

import tensorflow as tf
import pandas as pd
from scipy import ndimage
from skimage import morphology

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.feature_extractor import FeatureExtractor
from src.utils import load_config, save_results, log_message
from src.visualization import Visualizer


def predict_and_extract_features(model_path, input_dir, output_dir, config_path):
    """
    Predict masks and extract features from new images
    
    Args:
        model_path: Path to trained model
        input_dir: Directory containing input images
        output_dir: Directory to save predictions and features
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    log_file = os.path.join(config['paths']['results_dir'], 
                            f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    log_message("=" * 80, log_file)
    log_message(f"Prediction started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
    log_message("=" * 80, log_file)
    
    try:
        # Load model
        log_message(f"Loading model from {model_path}", log_file)
        model = tf.keras.models.load_model(model_path)
        
        # Initialize feature extractor
        feature_extractor = FeatureExtractor()
        visualizer = Visualizer(config['paths']['visualizations_dir'])
        
        # Create output directories
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(config['paths']['predictions_dir']).mkdir(parents=True, exist_ok=True)
        
        # Load images
        image_files = sorted([f for f in os.listdir(input_dir) 
                            if f.endswith(('.png', '.jpg', '.tif', '.tiff'))])
        
        log_message(f"Found {len(image_files)} images to process", log_file)
        
        all_features = []
        
        # Process each image
        for img_file in tqdm(image_files, desc="Processing images"):
            img_path = os.path.join(input_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                log_message(f"Warning: Could not load {img_file}", log_file)
                continue
            
            # Resize
            img = cv2.resize(img, (config['data']['image_size'], config['data']['image_size']))
            img_normalized = img.astype('float32') / 255.0
            img_input = img_normalized[np.newaxis, ..., np.newaxis]
            
            # Predict
            pred = model.predict(img_input, verbose=0)
            
            # Post-process
            binary_mask = (pred[0] > config['post_processing']['threshold']).astype(np.uint8)
            
            if config['post_processing']['remove_small_objects']:
                binary_mask = morphology.remove_small_objects(
                    binary_mask, 
                    min_size=config['post_processing']['min_object_size']
                )
            
            if config['post_processing']['fill_holes']:
                binary_mask = ndimage.binary_fill_holes(binary_mask).astype(np.uint8)
            
            if config['post_processing']['morphological_closing']:
                kernel_size = config['post_processing']['closing_kernel_size']
                binary_mask = morphology.binary_closing(
                    binary_mask, 
                    morphology.square(kernel_size)
                )
            
            # Extract features
            features = feature_extractor.extract_features(binary_mask)
            features['filename'] = img_file
            all_features.append(features)
            
            # Save prediction
            if config['output']['save_predictions']:
                pred_path = os.path.join(config['paths']['predictions_dir'], 
                                        img_file.replace(img_file.split('.')[-1], 'png'))
                cv2.imwrite(pred_path, (binary_mask * 255).astype(np.uint8))
        
        # Save features to CSV
        features_df = pd.DataFrame(all_features)
        features_csv_path = os.path.join(config['paths']['results_dir'], 'extracted_features.csv')
        features_df.to_csv(features_csv_path, index=False)
        
        log_message(f"Features saved to {features_csv_path}", log_file)
        log_message(f"Total samples processed: {len(all_features)}", log_file)
        
        # Create feature distribution plots
        numeric_features = features_df.select_dtypes(include=[np.number]).columns
        feature_dist_path = os.path.join(config['paths']['visualizations_dir'], 'feature_distributions.png')
        visualizer.plot_features_distribution(features_df[numeric_features], save_path=feature_dist_path)
        
        # Create correlation matrix
        corr_path = os.path.join(config['paths']['visualizations_dir'], 'feature_correlation.png')
        visualizer.plot_correlation_matrix(features_df[numeric_features], save_path=corr_path)
        
        log_message("=" * 80, log_file)
        log_message(f"Prediction completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
        log_message("=" * 80, log_file)
        
    except Exception as e:
        log_message(f"Error during prediction: {str(e)}", log_file)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict masks and extract features")
    parser.add_argument('--model', default='models/best_model.h5', help='Path to trained model')
    parser.add_argument('--input', default='data/raw/images/', help='Input images directory')
    parser.add_argument('--output', default='results/predictions/', help='Output directory')
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    
    args = parser.parse_args()
    
    predict_and_extract_features(args.model, args.input, args.output, args.config)
