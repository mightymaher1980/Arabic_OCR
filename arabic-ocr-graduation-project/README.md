# Arabic Handwritten Character Recognition Using CNN

## Graduation Project – Data Science and AI Diploma

This project implements an Arabic handwritten character recognition system using a Convolutional Neural Network (CNN).

### Project scope

The system recognizes **isolated handwritten Arabic characters** from images. It is an OCR-related computer-vision project, but it does not currently recognize complete Arabic sentences or paragraphs.

### Main workflow

1. Dataset loading and exploration
2. Data-quality checks
3. Image preprocessing
4. Visualization
5. Class-balance analysis
6. Baseline CNN
7. Improved CNN
8. Overfitting/underfitting analysis
9. Model evaluation
10. Confusion matrix and error analysis
11. Web prediction interface
12. Deployment

### Repository structure

```text
arabic-ocr-graduation-project/
├── app/
│   ├── app.py
│   ├── model_loader.py
│   ├── predictor.py
│   └── utils.py
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_baseline.py
│   ├── train_model.py
│   └── evaluate.py
├── notebooks/
│   └── Arabic_OCR_Training.ipynb
├── models/
│   └── arabic_ocr_cnn.keras
├── reports/
│   ├── figures/
│   ├── results.md
│   └── project_report.md
├── demo/
│   └── sample_images/
├── data/
├── requirements.txt
├── .gitignore
└── README.md
```

### Dataset

The project is designed for the Arabic Handwritten Characters Dataset (AHCD), containing 28 Arabic character classes.

Do **not** commit the raw dataset or private API keys to GitHub.

### Running the project

#### Training

Training is intended for Google Colab/GPU. Open:

`notebooks/Arabic_OCR_Training.ipynb`

The notebook performs the complete research workflow and saves the trained model.

#### Running the application locally

```bash
pip install -r requirements.txt
python app/app.py
```

The application opens a Gradio interface for uploading an isolated handwritten Arabic character.

### Deployment

The `app/` folder is designed to be deployable as a Gradio application on Hugging Face Spaces.

### Important

The repository intentionally does not contain fabricated performance numbers. Accuracy, precision, recall and F1-score must be generated from the actual model run.
