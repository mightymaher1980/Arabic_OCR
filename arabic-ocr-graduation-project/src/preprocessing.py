from pathlib import Path
import numpy as np
from PIL import Image

def load_images(image_paths, target_size=(32, 32)):
    images = []

    for path in image_paths:
        image = Image.open(path).convert("L").resize(target_size)
        array = np.asarray(image, dtype=np.float32) / 255.0
        images.append(array)

    return np.asarray(images)[..., None]

def check_missing_values(X):
    return int(np.isnan(X).sum())

def count_exact_duplicates(X):
    flat = X.reshape(len(X), -1)
    return int(len(flat) - np.unique(flat, axis=0).shape[0])
