"""Training script for U-Net model"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import DataLoader
from src.model import create_unet
from src.loss_functions import combined_loss, dice_coefficient
from src.utils import load_config, create_directories, save_config, log_message


def train_model(config_path):
    """
    Train U-Net model for trabecular bone segmentation
    
    Args:
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Create directories
    create_directories(config)
    
    # Setup logging
    log_file = os.path.join(config['paths']['results_dir'], 
                            f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    log_message("=" * 80, log_file)
    log_message(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
    log_message("=" * 80, log_file)
    
    try:
        # Load data
        log_message("Loading data...", log_file)
        data_loader = DataLoader(
            image_dir=config['paths']['images_dir'],
            mask_dir=config['paths']['masks_dir'],
            img_size=config['data']['image_size'],
            augment=config['data']['data_augmentation']
        )
        
        datasets = data_loader.prepare_datasets()
        X_train, y_train = datasets['train']
        X_val, y_val = datasets['val']
        X_test, y_test = datasets['test']
        
        log_message(f"Training set: {X_train.shape}", log_file)
        log_message(f"Validation set: {X_val.shape}", log_file)
        log_message(f"Test set: {X_test.shape}", log_file)
        
        # Create model
        log_message("Creating U-Net model...", log_file)
        model = create_unet(input_shape=tuple(config['model']['input_shape']))
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=config['training']['learning_rate']),
            loss=combined_loss,
            metrics=['accuracy', dice_coefficient]
        )
        
        log_message("Model created and compiled", log_file)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=config['training']['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=config['training']['reduce_lr_factor'],
                patience=config['training']['reduce_lr_patience'],
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=os.path.join(config['paths']['models_dir'], 'best_model.h5'),
                monitor='val_dice_coefficient',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            TensorBoard(
                log_dir=os.path.join(config['paths']['results_dir'], 'logs'),
                histogram_freq=1
            )
        ]
        
        # Train model
        log_message("Starting training...", log_file)
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=config['training']['epochs'],
            batch_size=config['training']['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        model.save(os.path.join(config['paths']['models_dir'], 'final_model.h5'))
        log_message("Model training completed and saved", log_file)
        
        # Evaluate on test set
        log_message("Evaluating on test set...", log_file)
        test_loss, test_acc, test_dice = model.evaluate(X_test, y_test, verbose=0)
        
        log_message(f"Test Loss: {test_loss:.4f}", log_file)
        log_message(f"Test Accuracy: {test_acc:.4f}", log_file)
        log_message(f"Test Dice: {test_dice:.4f}", log_file)
        
        log_message("=" * 80, log_file)
        log_message(f"Training completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_file)
        log_message("=" * 80, log_file)
        
    except Exception as e:
        log_message(f"Error during training: {str(e)}", log_file)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net model for bone segmentation")
    parser.add_argument('--config', default='config.yaml', help='Path to configuration file')
    
    args = parser.parse_args()
    
    train_model(args.config)
