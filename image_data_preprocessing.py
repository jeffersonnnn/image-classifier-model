import os
import numpy as np
from typing import List

def load_image_data(image_paths: List[str]) -> np.ndarray:
    """Load image data from a list of image paths"""
    images = []
    for path in image_paths:
        image = np.load(path)
        images.append(image)
    return np.array(images)

def preprocess_image_data(image_data: np.ndarray) -> np.ndarray:
    """Preprocess image data by normalizing pixel values"""
    return image_data / 255.0