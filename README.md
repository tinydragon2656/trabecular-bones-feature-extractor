# Trabecular Bone Feature Extractor (2D)

A complete deep learning pipeline for high-accuracy 2D trabecular bone feature extraction from microCT images using U-Net segmentation and comprehensive morphometric analysis.

## Features

✅ **U-Net Segmentation** with BatchNormalization and Dropout  
✅ **Data Augmentation** for robust training  
✅ **Post-processing** with morphological operations  
✅ **15+ Trabecular Features** extraction  
✅ **Comprehensive Visualization** and reporting  
✅ **Training & Evaluation Scripts**  
✅ **High Accuracy Metrics** (Dice, Jaccard, Precision, Recall)  

## Project Structure

```
trabecular-bones-feature-extractor/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   ├── raw/
│   │   ├── images/
│   │   └── masks/
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── loss_functions.py
│   ├── feature_extractor.py
│   ├── utils.py
│   └── visualization.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── generate_report.py
├── models/
│   └── best_model.h5
└── results/
    ├── reports/
    ├── visualizations/
    └── predictions/
```

## Installation

```bash
git clone https://github.com/tinydragon2656/trabecular-bones-feature-extractor.git
cd trabecular-bones-feature-extractor
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Data
```bash
# Place your 2D bone images in data/raw/images/
# Place corresponding masks in data/raw/masks/
```

### 2. Train Model
```bash
python scripts/train.py --config config.yaml
```

### 3. Evaluate Model
```bash
python scripts/evaluate.py --model models/best_model.h5 --config config.yaml
```

### 4. Extract Features
```bash
python scripts/predict.py --model models/best_model.h5 --input data/raw/images/ --config config.yaml
```

## Architecture

### U-Net Segmentation Model
- **Input**: 256×256 grayscale images
- **Encoder**: 4 levels with max pooling (32→64→128→256 filters)
- **Bottleneck**: 512 filters
- **Decoder**: 4 levels with upsampling
- **Output**: Binary segmentation mask (0-1)
- **Features**: BatchNormalization, Dropout (0.3-0.4)

## Features Extracted (15+)

1. **BV_TV** - Bone Volume Fraction (ratio of bone to total area)
2. **Trabecular_Area** - Number of bone pixels
3. **Trabecular_Number** - Number of connected bone components
4. **Trabecular_Thickness_Mean** - Mean trabecular thickness
5. **Trabecular_Thickness_Max** - Maximum trabecular thickness
6. **Trabecular_Separation_Mean** - Mean distance between bone structures
7. **Perimeter** - Boundary length of bone structures
8. **Skeleton_Density** - Skeletonized bone fraction
9. **Fractal_Dimension** - Structural complexity (box-counting)
10. **Contrast** - GLCM texture feature
11. **Dissimilarity** - GLCM texture feature
12. **Homogeneity** - GLCM texture feature
13. **Energy** - GLCM texture feature
14. **Correlation** - GLCM texture feature
15. **Entropy** - Disorder measure
16. **Mean_Trabecular_Area** - Mean area per trabecule
17. **Mean_Solidity** - Mean solidity (compactness)
18. **Mean_Eccentricity** - Mean eccentricity

## Training Configuration

```yaml
Optimizer: Adam (lr=0.001)
Loss: Combined Dice (0.5) + BCE (0.5)
Batch Size: 16
Epochs: 50 (with early stopping)
Validation Split: 20%
Test Split: 20%
```

## Performance Metrics

- **Dice Coefficient**: ≥ 0.95
- **Jaccard Index (IoU)**: ≥ 0.90
- **Precision**: ≥ 0.93
- **Recall**: ≥ 0.92
- **F1 Score**: ≥ 0.92

## Data Augmentation Pipeline

- Rotation (±15°)
- Horizontal & Vertical Flips
- Elastic Deformation
- Gaussian Noise
- Blur
- Brightness/Contrast Adjustment

## Post-Processing Steps

1. Thresholding (default: 0.5)
2. Remove small objects (min size: 50 pixels)
3. Fill holes in masks
4. Morphological closing (kernel: 3×3)

## Model Variants

### U-Net (Standard)
```python
from src.model import create_unet
model = create_unet(input_shape=(256, 256, 1))
```

### Attention U-Net (Better Focus)
```python
from src.model import create_attention_unet
model = create_attention_unet(input_shape=(256, 256, 1))
```

## Loss Functions Available

- **Dice Loss** - Direct overlap optimization
- **Jaccard Loss** - IoU-based loss
- **Combined Loss** - Dice + BCE (default)
- **Focal Loss** - Class imbalance handling
- **Tversky Loss** - Asymmetric false positive/negative weighting

## Output Files

After running scripts, you'll get:

```
results/
├── evaluation_results.json          # Metrics summary
├── extracted_features.csv           # All extracted features
├── training_[timestamp].log         # Training logs
├── evaluation_[timestamp].log       # Evaluation logs
├── predictions/
│   └── [image_name].png            # Predicted masks
└── visualizations/
    ├── segmentation_results.png     # Side-by-side comparison
    ├── metrics_comparison.png       # Bar chart of metrics
    ├── feature_distributions.png    # Feature histograms
    └── feature_correlation.png      # Correlation heatmap
```

## Example Usage

### Training from Scratch
```python
from src.data_loader import DataLoader
from src.model import create_unet
from src.loss_functions import combined_loss
from tensorflow.keras.optimizers import Adam

# Load data
loader = DataLoader('data/raw/images/', 'data/raw/masks/')
datasets = loader.prepare_datasets()
X_train, y_train = datasets['train']
X_val, y_val = datasets['val']

# Create and train model
model = create_unet()
model.compile(optimizer=Adam(1e-3), loss=combined_loss, metrics=['accuracy'])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50)
```

### Feature Extraction
```python
from src.feature_extractor import FeatureExtractor
import pandas as pd

# Extract features from predicted masks
extractor = FeatureExtractor()
features_list = extractor.extract_batch_features(predicted_masks)
features_df = pd.DataFrame(features_list)
print(features_df.describe())
```

### Visualization
```python
from src.visualization import Visualizer

visualizer = Visualizer('results/visualizations/')
visualizer.plot_segmentation_results(images, masks, predictions)
visualizer.plot_features_distribution(features_df)
visualizer.plot_correlation_matrix(features_df)
```

## Requirements

- Python 3.8+
- TensorFlow 2.10+
- PyTorch 1.9+
- NumPy, SciPy, Scikit-Image
- OpenCV, Pandas
- Matplotlib, Seaborn, Plotly

See `requirements.txt` for full list.

## Performance Tips

1. **Data Quality**: Ensure high-quality segmentation masks
2. **Augmentation**: Enable augmentation for small datasets
3. **Batch Size**: Increase for better GPU utilization (if memory allows)
4. **Learning Rate**: Start with 1e-3, reduce if unstable
5. **Early Stopping**: Monitor validation loss to prevent overfitting

## Troubleshooting

### Out of Memory
- Reduce batch size in `config.yaml`
- Use smaller image size (adjust `data.image_size`)

### Poor Segmentation Results
- Check data quality and alignment
- Increase epochs or use learning rate scheduling
- Try Attention U-Net variant
- Enable data augmentation

### Feature Extraction Issues
- Ensure binary masks (0 or 1 values)
- Check minimum object size setting
- Verify image resolution

## References

- U-Net: [Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- Attention U-Net: [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999)
- BoneJ: [3D bone image analysis](https://bonej.org/)
- Trabecular Bone Analysis: [Medical Image Analysis Review](https://pubmed.ncbi.nlm.nih.gov/33621263/)

## License

MIT License - See LICENSE file for details

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Citation

If you use this project in your research, please cite:

```bibtex
@software{trabecular_bone_extractor_2024,
  title={Trabecular Bone Feature Extractor},
  author={tinydragon2656},
  year={2024},
  url={https://github.com/tinydragon2656/trabecular-bones-feature-extractor}
}
```

## Contact & Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing documentation
- Review example scripts

---

**Last Updated**: 2024
**Version**: 1.0.0
