from pathlib import Path
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

ARABIC_LETTERS = [
    "ا", "ب", "ت", "ث", "ج", "ح", "خ",
    "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق",
    "ك", "ل", "م", "ن", "ه", "و", "ي"
]

def discover_images(root):
    root = Path(root)
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

def load_class_folders(root):
    root = Path(root)
    class_dirs = [
        p for p in root.rglob("*")
        if p.is_dir() and any(
            f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            for f in p.iterdir()
        )
    ]

    class_dirs = sorted(class_dirs)

    X, y = [], []

    for label, folder in enumerate(class_dirs):
        images = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        for path in images:
            image = Image.open(path).convert("L").resize((32, 32))
            X.append(np.asarray(image, dtype=np.float32) / 255.0)
            y.append(label)

    if not X:
        raise ValueError("No class-folder images were found.")

    return np.asarray(X)[..., None], np.asarray(y)
