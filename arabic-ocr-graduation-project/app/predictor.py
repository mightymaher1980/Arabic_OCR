import sys
from pathlib import Path

# Support both direct execution and package import.
_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import numpy as np
from utils import ARABIC_LETTERS, preprocess_image


def predict(model, image):
    array = preprocess_image(image)
    probabilities = model.predict(array, verbose=0)[0]

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])

    top_indices = np.argsort(probabilities)[-5:][::-1]
    top_predictions = [
        {
            "character": ARABIC_LETTERS[int(i)],
            "confidence": float(probabilities[i])
        }
        for i in top_indices
    ]

    return {
        "character": ARABIC_LETTERS[index],
        "confidence": confidence,
        "top_predictions": top_predictions
    }
