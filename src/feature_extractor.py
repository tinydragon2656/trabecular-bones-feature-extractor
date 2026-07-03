"""Trabecular bone feature extraction module"""

import numpy as np
from scipy import ndimage
from scipy.stats import entropy
from skimage import measure, morphology
from skimage.feature import greycomatrix, greycoprops
from tqdm import tqdm


class FeatureExtractor:
    """Extract comprehensive trabecular bone features from 2D segmentation masks"""
    
    def __init__(self):
        self.features_list = []
    
    def extract_features(self, binary_mask):
        """
        Extract all trabecular bone features from a binary mask
        
        Args:
            binary_mask: Binary segmentation mask (0 and 1)
        
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Ensure binary mask
        binary_mask = binary_mask.astype(bool).astype(np.uint8)
        
        # 1. Bone Volume Fraction (BV/TV)
        features['BV_TV'] = self._calculate_bone_volume_fraction(binary_mask)
        
        # 2. Trabecular Area
        features['trabecular_area'] = np.count_nonzero(binary_mask)
        
        # 3. Trabecular Number
        features['trabecular_number'] = self._calculate_trabecular_number(binary_mask)
        
        # 4. Trabecular Thickness
        th_mean, th_max = self._calculate_trabecular_thickness(binary_mask)
        features['trabecular_thickness_mean'] = th_mean
        features['trabecular_thickness_max'] = th_max
        
        # 5. Trabecular Separation
        features['trabecular_separation_mean'] = self._calculate_trabecular_separation(binary_mask)
        
        # 6. Perimeter
        features['perimeter'] = self._calculate_perimeter(binary_mask)
        
        # 7. Skeleton Density
        features['skeleton_density'] = self._calculate_skeleton_density(binary_mask)
        
        # 8. Fractal Dimension
        features['fractal_dimension'] = self._calculate_fractal_dimension(binary_mask)
        
        # 9. Texture Features (GLCM)
        texture_features = self._calculate_texture_features(binary_mask)
        features.update(texture_features)
        
        # 10. Entropy
        features['entropy'] = self._calculate_entropy(binary_mask)
        
        # Additional morphological features
        features.update(self._calculate_morphological_features(binary_mask))
        
        return features
    
    def _calculate_bone_volume_fraction(self, binary_mask):
        """Calculate bone volume fraction (BV/TV)"""
        return np.count_nonzero(binary_mask) / binary_mask.size
    
    def _calculate_trabecular_number(self, binary_mask):
        """Calculate number of trabecular structures"""
        labeled_array, num_features = measure.label(binary_mask)
        return num_features
    
    def _calculate_trabecular_thickness(self, binary_mask):
        """Calculate trabecular thickness using distance transform"""
        distance_map = ndimage.distance_transform_edt(binary_mask)
        valid_distances = distance_map[distance_map > 0]
        
        if len(valid_distances) == 0:
            return 0, 0
        
        mean_thickness = 2 * np.mean(valid_distances)
        max_thickness = 2 * np.max(valid_distances)
        
        return mean_thickness, max_thickness
    
    def _calculate_trabecular_separation(self, binary_mask):
        """Calculate trabecular separation"""
        inverted_mask = 1 - binary_mask
        distance_map_bg = ndimage.distance_transform_edt(inverted_mask)
        valid_distances = distance_map_bg[distance_map_bg > 0]
        
        if len(valid_distances) == 0:
            return 0
        
        return 2 * np.mean(valid_distances)
    
    def _calculate_perimeter(self, binary_mask):
        """Calculate perimeter of trabecular structures"""
        contours = measure.find_contours(binary_mask, 0.5)
        total_perimeter = sum([len(contour) for contour in contours])
        return total_perimeter
    
    def _calculate_skeleton_density(self, binary_mask):
        """Calculate skeleton density (skeletonized bone fraction)"""
        skeleton = morphology.skeletonize(binary_mask)
        return np.count_nonzero(skeleton) / binary_mask.size
    
    def _calculate_fractal_dimension(self, binary_mask):
        """Calculate fractal dimension using box-counting"""
        max_box_size = min(binary_mask.shape) // 4
        
        counts = []
        sizes = []
        
        for box_size in range(1, max_box_size, 2):
            count = 0
            for i in range(0, binary_mask.shape[0], box_size):
                for j in range(0, binary_mask.shape[1], box_size):
                    if np.sum(binary_mask[i:i+box_size, j:j+box_size]) > 0:
                        count += 1
            counts.append(count)
            sizes.append(box_size)
        
        # Linear fit in log-log space
        if len(sizes) > 1:
            coefficients = np.polyfit(np.log(sizes), np.log(counts), 1)
            return -coefficients[0]
        return 0
    
    def _calculate_texture_features(self, binary_mask):
        """Calculate GLCM texture features"""
        try:
            glcm = greycomatrix(binary_mask.astype(np.uint8), [1], [0], 2)
            
            features = {
                'contrast': greycoprops(glcm, 'contrast')[0, 0],
                'dissimilarity': greycoprops(glcm, 'dissimilarity')[0, 0],
                'homogeneity': greycoprops(glcm, 'homogeneity')[0, 0],
                'energy': greycoprops(glcm, 'energy')[0, 0],
                'correlation': greycoprops(glcm, 'correlation')[0, 0],
            }
        except:
            features = {
                'contrast': 0,
                'dissimilarity': 0,
                'homogeneity': 0,
                'energy': 0,
                'correlation': 0,
            }
        
        return features
    
    def _calculate_entropy(self, binary_mask):
        """Calculate entropy (disorder measure)"""
        hist = np.histogram(binary_mask.flatten(), bins=2)[0]
        hist = hist[hist > 0]
        return entropy(hist)
    
    def _calculate_morphological_features(self, binary_mask):
        """Calculate additional morphological features"""
        labeled_array, num_features = measure.label(binary_mask)
        
        features = {}
        
        if num_features > 0:
            # Region properties
            props = measure.regionprops(labeled_array)
            
            areas = [prop.area for prop in props]
            solidity = [prop.solidity for prop in props]
            eccentricity = [prop.eccentricity for prop in props]
            
            features['mean_trabecular_area'] = np.mean(areas) if areas else 0
            features['std_trabecular_area'] = np.std(areas) if areas else 0
            features['mean_solidity'] = np.mean(solidity) if solidity else 0
            features['mean_eccentricity'] = np.mean(eccentricity) if eccentricity else 0
        else:
            features['mean_trabecular_area'] = 0
            features['std_trabecular_area'] = 0
            features['mean_solidity'] = 0
            features['mean_eccentricity'] = 0
        
        return features
    
    def extract_batch_features(self, masks):
        """
        Extract features from multiple masks
        
        Args:
            masks: Array of binary masks
        
        Returns:
            List of feature dictionaries
        """
        features_list = []
        
        for mask in tqdm(masks, desc="Extracting features"):
            features = self.extract_features(mask)
            features_list.append(features)
        
        return features_list
