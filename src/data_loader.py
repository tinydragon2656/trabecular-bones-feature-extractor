"""Data loading and preprocessing module"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import albumentations as A
from tqdm import tqdm


class DataLoader:
    """Load and preprocess 2D bone imaging data"""

    def __init__(self, image_dir, mask_dir, img_size=256, augment=True):
        """
        Initialize data loader
        
        Args:
            image_dir: Directory containing original images
            mask_dir: Directory containing ground truth masks
            img_size: Target image size
            augment: Whether to apply data augmentation
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment
        self.augmentation = self._get_augmentation()

    def _get_augmentation(self):
        """Define augmentation pipeline"""
        return A.Compose([
            A.Rotate(limit=15, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.3),
            A.GaussNoise(p=0.2),
            A.Blur(blur_limit=3, p=0.2),
            A.RandomBrightnessContrast(p=0.2),
        ])

    def load_images(self):
        """Load all images and masks"""
        images, masks = [], []
        
        image_files = sorted([f for f in os.listdir(self.image_dir) 
                            if f.endswith(('.png', '.jpg', '.tif', '.tiff'))])
        
        print(f"Loading {len(image_files)} images...")
        
        for img_file in tqdm(image_files):
            # Load image
            img_path = os.path.join(self.image_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                print(f"Warning: Could not load {img_file}")
                continue
            
            # Load corresponding mask
            mask_path = os.path.join(self.mask_dir, img_file)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if mask is None:
                print(f"Warning: Could not load mask for {img_file}")
                continue
            
            # Resize
            img = cv2.resize(img, (self.img_size, self.img_size))
            mask = cv2.resize(mask, (self.img_size, self.img_size))
            
            # Normalize
            img = img.astype('float32') / 255.0
            mask = mask.astype('float32') / 255.0
            
            images.append(img)
            masks.append(mask)
        
        return np.array(images), np.array(masks)

    def split_data(self, images, masks, train_split=0.6, val_split=0.2, test_split=0.2, random_state=42):
        """
        Split data into train, validation, and test sets
        
        Args:
            images: Array of images
            masks: Array of masks
            train_split: Fraction for training
            val_split: Fraction for validation
            test_split: Fraction for testing
            random_state: Random seed
        """
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, masks, test_size=test_split, random_state=random_state
        )
        
        # Second split: train vs val
        val_ratio = val_split / (1 - test_split)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state
        )
        
        return (X_train, X_val, X_test), (y_train, y_val, y_test)

    def prepare_datasets(self):
        """
        Load and prepare datasets with augmentation
        
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        # Load images
        images, masks = self.load_images()
        
        # Add channel dimension
        images = images[..., np.newaxis]
        masks = masks[..., np.newaxis]
        
        # Split data
        (X_train, X_val, X_test), (y_train, y_val, y_test) = self.split_data(images, masks)
        
        # Apply augmentation to training set if enabled
        if self.augment:
            print("Applying data augmentation to training set...")
            X_train_aug, y_train_aug = [], []
            
            for img, mask in tqdm(zip(X_train, y_train)):
                # Original
                X_train_aug.append(img)
                y_train_aug.append(mask)
                
                # Augmented
                augmented = self.augmentation(image=img[..., 0], mask=mask[..., 0])
                X_train_aug.append(augmented['image'][..., np.newaxis])
                y_train_aug.append(augmented['mask'][..., np.newaxis])
            
            X_train = np.array(X_train_aug)
            y_train = np.array(y_train_aug)
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
