import numpy as np
from PIL import Image

ARABIC_LETTERS = [
    "ا", "ب", "ت", "ث", "ج", "ح", "خ",
    "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق",
    "ك", "ل", "م", "ن", "ه", "و", "ي"
]

def preprocess_image(image):
    if image is None:
        raise ValueError("No image was provided.")

    image = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    image = image.convert("L").resize((32, 32))

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = array.reshape(1, 32, 32, 1)

    return array
