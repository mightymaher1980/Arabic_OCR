# Arabic Handwritten Character Recognition — Web Application

This folder contains the Gradio web application for the Arabic Handwritten Character Recognition graduation project.

---

## Prerequisites

1. Python 3.10 or later.
2. A trained model file saved at `models/arabic_ocr_cnn.keras` (relative to the project root).
   Train the model by running the notebook `notebooks/Arabic_OCR_Training.ipynb` in Google Colab, then download the saved `.keras` file and place it there.

---

## Install dependencies

From the project root directory:

```bash
pip install -r requirements.txt
```

---

## Running the application

### Option A — from the project root (recommended)

```bash
python app.py
```

### Option B — from inside the `app/` directory

```bash
cd app
python app.py
```

Both launch a local Gradio server bound to `127.0.0.1`. Open the URL printed in the terminal (e.g. `http://127.0.0.1:7860`) in your browser.

---

## Using the interface

1. Click **Upload an Arabic character** and select an image file.
2. The image must contain **one isolated handwritten Arabic character**.
3. The model returns:
   - **Prediction** — the recognized Arabic character and its confidence score.
   - **Top 5 predictions** — the five most likely characters with their confidence scores.

---

## File descriptions

| File | Purpose |
|---|---|
| `app.py` | Gradio interface definition and entry point |
| `model_loader.py` | Loads the saved Keras model from `models/` |
| `predictor.py` | Runs inference and formats the prediction result |
| `utils.py` | Image preprocessing and Arabic letter name mapping |

---

## Deployment on Hugging Face Spaces

This folder is designed to be deployed as a Gradio application on Hugging Face Spaces:

1. Create a new Space with the **Gradio** SDK.
2. Upload all files from the project root.
3. Upload the trained model to `models/arabic_ocr_cnn.keras` (or use Git LFS).
4. Set the **App file** to `app.py`.
