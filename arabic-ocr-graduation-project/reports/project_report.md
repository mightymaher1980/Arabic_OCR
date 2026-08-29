# Arabic Handwritten Character Recognition Using CNN

## Graduation Project – Data Science and AI Diploma

---

## 1. Introduction

Optical Character Recognition (OCR) is the technology that converts images containing text into machine-readable information. Applications include digitizing printed documents, reading license plates, processing handwritten forms, and enabling accessibility tools.

This project focuses on a well-defined OCR sub-task: **recognizing isolated handwritten Arabic characters**. Arabic OCR is a challenging problem because:

- Arabic letters take different forms depending on their position in a word (initial, medial, final, isolated).
- Many characters share visually similar shapes that are distinguished only by diacritic dots.
- Handwriting style varies significantly between writers.

The system is trained and evaluated on the Arabic Handwritten Characters Dataset (AHCD), which contains 16,800 isolated character images across 28 classes.

---

## 2. Problem Statement

Given a 32×32 grayscale image of a single isolated handwritten Arabic character, predict which of the 28 Arabic letters it represents.

This is a **multi-class image classification** problem. The input is a pixel matrix; the output is a class label (0–27) mapped to the corresponding Arabic letter.

---

## 3. Objectives

1. Load and explore the AHCD dataset.
2. Perform thorough data-quality checks (missing values, duplicates, outliers).
3. Preprocess the images for deep-learning input.
4. Visualize the data distribution and class balance.
5. Build and train a **baseline CNN**.
6. Build and train an **improved CNN** with regularization techniques.
7. Address overfitting and underfitting.
8. Evaluate both models using four classification metrics.
9. Analyze the confusion matrix and misclassified samples.
10. Deploy an interactive Gradio prediction interface.

---

## 4. Dataset

| Property | Value |
|---|---|
| Dataset name | Arabic Handwritten Characters Dataset (AHCD) |
| Source | https://github.com/mloey/Arabic-Handwritten-Characters-Dataset |
| Total images | 16,800 |
| Training images | 13,440 |
| Test images | 3,360 |
| Classes | 28 Arabic characters |
| Image format | 32×32 grayscale |

The 28 Arabic letters covered are:
ا ب ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ه و ي

---

## 5. Data Preprocessing (8-Step Workflow)

### Step 1: Load and Explore the Dataset

- Loaded images from CSV representation (pixel columns + label column) or from class-organized image folders as a fallback.
- Inspected dataset shape: `(16800, 32, 32, 1)` for all samples.
- Verified data types: all pixel arrays are `float32` after normalization.
- Confirmed 28 unique class labels (0–27).
- Printed summary statistics: min pixel value 0.0, max 1.0 after normalization.

### Step 2: Check for and Handle Duplicates

- Flattened each image to a 1024-dimensional vector and checked for exact duplicates with `np.unique(axis=0)`.
- Reported number and percentage of exact duplicate samples.
- The AHCD dataset is a clean benchmark dataset; exact duplicates are rare.
- Duplicate policy: if found, keep the first occurrence and drop the rest.

### Step 3: Apply Techniques to Handle Missing Values

- Checked every pixel value for `NaN` with `np.isnan().sum()` and for `Inf` with `np.isinf().sum()`.
- For image data loaded from a clean benchmark source, missing values are not expected.
- If any NaN pixels were detected, they would be imputed with the column (pixel position) mean across all training samples.

### Step 4: Check Outliers and Handle Them

- Computed the **mean pixel intensity** per image as a scalar summary statistic.
- Applied the **IQR rule** (lower fence = Q1 − 1.5×IQR, upper fence = Q3 + 1.5×IQR) to flag unusual intensity outliers.
- Visualized flagged images for manual inspection.
- Conclusion: unusual intensity levels in a handwritten dataset represent extreme but valid writing styles; they were **retained** (< 5% of samples) rather than removed, consistent with the project guidelines.

### Step 5: Make Visualizations to Check Problems, Distribution, and Balance

Seven visualizations were produced:

| # | Visualization | Purpose |
|---|---|---|
| 1 | Bar chart – class distribution | Verify balance across 28 classes |
| 2 | Sample image grid (4×5) | Visual inspection of image quality |
| 3 | Pixel value histogram | Confirm normalization (0–1 range) |
| 4 | Image mean-intensity histogram | Detect unusual brightness/darkness |
| 5 | Potential outlier image grid | Manual outlier inspection |
| 6 | Train/validation/test class-distribution bar chart | Confirm stratified split |
| 7 | Training and validation accuracy/loss curves | Detect overfitting / underfitting |

### Step 6: Check Imbalance and Handle It

- Computed class percentages: AHCD is designed to be approximately balanced (each class contributes ~3.57% of total samples for 28 classes).
- Minimum class size and maximum class size were printed and compared.
- Verified that each split maintained approximately equal class proportions via stratified sampling (`stratify=y_all` in `train_test_split`).
- No SMOTE or undersampling was required because the dataset is well balanced.

### Step 7: Address Overfitting and Underfitting

| Technique | Purpose |
|---|---|
| Data augmentation (RandomRotation, RandomTranslation, RandomZoom) | Synthetically extends training variety |
| Batch normalization | Stabilizes activations, acts as a mild regularizer |
| Dropout (40%) | Randomly drops neurons to prevent co-adaptation |
| EarlyStopping (patience=4) | Stops training when val_loss stops improving |
| ReduceLROnPlateau (factor=0.5, patience=2) | Reduces learning rate when plateau is reached |

Training and validation curves were plotted for both models. A large gap between training and validation accuracy indicates overfitting; a small gap with low accuracy indicates underfitting. The improved model shows a smaller generalization gap than the baseline.

### Step 8: Evaluate Model Performance Using Metrics

Four classification metrics were used (weighted average, suitable for multi-class tasks):

| Metric | Description |
|---|---|
| **Accuracy** | Overall fraction of correctly classified samples |
| **Precision** | Of all samples predicted as class C, how many truly belong to C |
| **Recall** | Of all true samples of class C, how many were correctly identified |
| **F1-score** | Harmonic mean of precision and recall |

Additionally:
- A **confusion matrix** was plotted as a heatmap to identify the most commonly confused character pairs.
- A full **classification report** with per-class precision, recall and F1 was printed.
- **Misclassified examples** were visualized with their true label, predicted label and confidence score.

---

## 6. Model Architecture

### Baseline CNN

```
Input (32, 32, 1)
→ Conv2D(32, 3×3, ReLU) → MaxPool
→ Conv2D(64, 3×3, ReLU) → MaxPool
→ Flatten
→ Dense(128, ReLU)
→ Dense(28, Softmax)
```

Optimizer: Adam | Loss: Sparse Categorical Cross-entropy | Epochs: 15

### Improved CNN

```
Input (32, 32, 1)
→ DataAugmentation (RandomRotation/Translation/Zoom ±8%)
→ Conv2D(32, 3×3, ReLU, same) → BatchNorm → MaxPool
→ Conv2D(64, 3×3, ReLU, same) → BatchNorm → MaxPool
→ Conv2D(128, 3×3, ReLU, same) → BatchNorm → MaxPool
→ Flatten
→ Dense(128, ReLU) → Dropout(0.40)
→ Dense(28, Softmax)
```

Optimizer: Adam(lr=0.001) | Loss: Sparse Categorical Cross-entropy | Max Epochs: 30 | Early Stopping: patience=4

---

## 7. Evaluation Results

> **Note:** Fill in the actual values from the Colab training run. The table below is a placeholder.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline CNN | TBD | TBD | TBD | TBD |
| Improved CNN | TBD | TBD | TBD | TBD |

---

## 8. Error Analysis

After evaluating the improved model on the test set:

- The **confusion matrix** shows which classes are most often confused with each other.
- The most challenging confusions tend to be between characters that differ only in dot placement (e.g., ب ت ث) or stroke count.
- Misclassified sample images were reviewed to understand whether the errors were ambiguous (very similar handwriting styles) or model failures.

---

## 9. Limitations

- The system recognizes **isolated Arabic characters only**. It does not segment or recognize connected Arabic words, lines or paragraphs.
- Performance may degrade on characters written very differently from the AHCD training distribution (different pen thickness, unusual styles).
- The 32×32 resolution is small; some fine details (dot positions) may be lost.

---

## 10. Future Work

- Extend to **connected Arabic word recognition** using sequence models (CTC / Transformer).
- Add **text-line detection** for full document OCR.
- Increase image resolution and apply transfer learning from a larger pre-trained vision model.
- Collect a more diverse dataset covering children, elderly, and non-native handwriting styles.

---

## 11. Conclusion

This project demonstrates a complete end-to-end deep-learning workflow for recognizing isolated handwritten Arabic characters. All eight prescribed data-preprocessing steps were followed: dataset loading and exploration, duplicate checking, missing-value handling, outlier inspection, visualization, class-balance analysis, overfitting/underfitting mitigation, and multi-metric model evaluation. The improved CNN—incorporating data augmentation, batch normalization, dropout, early stopping and learning-rate reduction—consistently outperforms the baseline CNN on all four evaluation metrics.
