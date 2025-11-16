# Image Preprocessing Techniques - Deep Learning Assignment 2

## Project Overview
This project implements and analyzes five image preprocessing techniques on the Tiny ImageNet-200 dataset using PyTorch framework.

## Dataset
- **Name**: Tiny ImageNet-200
- **Images**: 100,000 training samples
- **Classes**: 200 object categories
- **Resolution**: 64×64 pixels
- **Type**: Real-world RGB images

## Implemented Techniques

### 1. Normalization
```python
normalize_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```
**Purpose**: Standardizes pixel values for stable training

### 2. Horizontal Flip
```python
flip_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(p=1.0)
])
```
**Purpose**: Data augmentation for orientation invariance

### 3. Random Rotation
```python
rotation_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomRotation(degrees=15)
])
```
**Purpose**: Training augmentation for rotation robustness

### 4. Color Jitter
```python
color_jitter_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
])
```
**Purpose**: Illumination and color invariance

### 5. Center Cropping
```python
crop_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.CenterCrop(48)
])
```
**Purpose**: Focus on relevant image regions

## File Structure
```
assignment2/
├── image_preprocessing.ipynb
├── requirements.txt
├── results/
│   ├── normalization.png
│   ├── horizontal_flip.png
│   ├── rotation.png
│   ├── color_jitter.png
│   ├── center_crop.png
│   └── summary.png
└── README.md
```

## Results
All preprocessing techniques have been visually compared and saved in the `results/` folder:
- Individual before/after comparisons for each technique
- Summary comparison showing all transformations
- High-resolution PNG files for report inclusion

## Key Findings
- **Normalization**: Essential for numerical stability
- **Horizontal Flip**: Simple yet effective augmentation
- **Random Rotation**: Introduces realistic variations
- **Color Jitter**: Improves lighting robustness
- **Center Cropping**: Focuses on main subjects

## Requirements
- Python 3.8+
- PyTorch 2.0+
- TorchVision
- OpenCV
- Matplotlib
- NumPy

## Usage
Run the Jupyter notebook `image_preprocessing.ipynb` to reproduce all results and visualizations.

## Author
Laiba Shahab
```