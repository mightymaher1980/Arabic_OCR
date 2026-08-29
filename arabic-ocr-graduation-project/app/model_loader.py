from pathlib import Path
import tensorflow as tf

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "arabic_ocr_cnn.keras"

def load_model(model_path=DEFAULT_MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Train the model in Colab and place the saved .keras file in models/."
        )
    return tf.keras.models.load_model(model_path)
