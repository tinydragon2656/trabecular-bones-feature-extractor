"""Visualization module for results and analysis"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path
import cv2


class Visualizer:
    """Create visualizations for model results and analysis"""
    
    def __init__(self, output_dir, dpi=300):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save visualizations
            dpi: Resolution for saved figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        sns.set_style("whitegrid")
    
    def plot_segmentation_results(self, images, masks, predictions, num_samples=5, save_path=None):
        """
        Plot original images with ground truth and predicted masks
        
        Args:
            images: Array of original images
            masks: Array of ground truth masks
            predictions: Array of predicted masks
            num_samples: Number of samples to display
            save_path: Path to save figure
        """
        num_samples = min(num_samples, len(images))
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
        
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            # Original image
            axes[i, 0].imshow(images[i, ..., 0], cmap='gray')
            axes[i, 0].set_title(f'Original Image {i+1}')
            axes[i, 0].axis('off')
            
            # Ground truth mask
            axes[i, 1].imshow(masks[i, ..., 0], cmap='gray')
            axes[i, 1].set_title(f'Ground Truth Mask {i+1}')
            axes[i, 1].axis('off')
            
            # Predicted mask
            axes[i, 2].imshow(predictions[i, ..., 0], cmap='gray')
            axes[i, 2].set_title(f'Predicted Mask {i+1}')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_history(self, history, save_path=None):
        """
        Plot training history
        
        Args:
            history: Training history from model.fit()
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Model Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Metrics
        if 'accuracy' in history.history:
            axes[1].plot(history.history['accuracy'], label='Training Accuracy')
            axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Accuracy')
            axes[1].set_title('Model Accuracy')
            axes[1].legend()
            axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_features_distribution(self, features_df, save_path=None):
        """
        Plot distribution of extracted features
        
        Args:
            features_df: DataFrame with extracted features
            save_path: Path to save figure
        """
        num_features = len(features_df.columns)
        cols = 3
        rows = (num_features + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
        axes = axes.flatten()
        
        for idx, col in enumerate(features_df.columns):
            axes[idx].hist(features_df[col], bins=20, edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}')
            axes[idx].set_xlabel('Value')
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(num_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_correlation_matrix(self, features_df, save_path=None):
        """
        Plot correlation matrix of features
        
        Args:
            features_df: DataFrame with extracted features
            save_path: Path to save figure
        """
        plt.figure(figsize=(12, 10))
        
        correlation_matrix = features_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics_dict, save_path=None):
        """
        Plot comparison of evaluation metrics
        
        Args:
            metrics_dict: Dictionary of metrics {metric_name: value}
            save_path: Path to save figure
        """
        metrics_names = list(metrics_dict.keys())
        metrics_values = list(metrics_dict.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(metrics_names, metrics_values, color='steelblue', edgecolor='black', alpha=0.7)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Segmentation Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        plt.show()
