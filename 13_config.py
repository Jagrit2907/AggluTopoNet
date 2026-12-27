"""13_config.py: Centralized configuration, hyperparameters, file paths, and random seeds."""
import os
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Classes
CLASSES = [
    "A negative", "A positive", "AB negative", "AB positive",
    "B negative", "B positive", "O negative", "O positive"
]
NUM_CLASSES = len(CLASSES)

# Random Seed
RANDOM_SEED = 42

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Image & ROI parameters
IMAGE_SIZE = (1280, 590)  # Width, Height
ROI_BOXES = [
    {"name": "Well_1_Anti_A",  "norm_box": [0.10, 0.24, 0.28, 0.76]},
    {"name": "Well_2_Anti_B",  "norm_box": [0.32, 0.24, 0.50, 0.76]},
    {"name": "Well_3_Anti_AB", "norm_box": [0.54, 0.24, 0.72, 0.76]},
    {"name": "Well_4_Anti_D",  "norm_box": [0.76, 0.24, 0.94, 0.76]},
]

# Model & Feature Dimensions
CNN_FEATURE_DIM = 576  # MobileNetV3-Small pooled embedding
TOPO_DESCRIPTORS_PER_ROI = 11
TOTAL_TOPO_DIM = len(ROI_BOXES) * TOPO_DESCRIPTORS_PER_ROI  # 44
FUSED_FEATURE_DIM = CNN_FEATURE_DIM + TOTAL_TOPO_DIM       # 620

# Hyperparameters
TOPOLOGICAL_WEIGHT = 3.0    # w: relative scaling for persistent homology
REGULARIZATION_ALPHA = 10.0  # L2 penalty for linear classification manifold
SVM_C = 1.0                 # Comparative SVM regularizer

# Tracking
USE_WANDB = False  # Set to True if wandb is installed and authenticated
WANDB_PROJECT = "AggluTopoNet-Blood-Group-Detection"
