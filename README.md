# Brain Tumour MRI Classification Using Deep Learning

## Project Overview

This project implements a **deep learning–based computer vision system** for the **automatic detection and classification of brain tumours from MRI scans**.
Using **transfer learning**, the model classifies MRI images into four categories:

* **Glioma**
* **Meningioma**
* **Pituitary Tumour**
* **No Tumour**

The system is designed as a **preliminary screening tool** to support medical decision-making, with particular emphasis on **minimising false negatives**, which are especially dangerous in clinical contexts.

---

## Problem Statement

Manual interpretation of MRI scans is time-consuming and prone to human error, particularly in high-volume clinical environments.
Missing a tumour (false negative) can have severe consequences for patient outcomes.

**Objective:**
Develop a reliable deep learning model that prioritises **high sensitivity (recall)** while maintaining strong overall classification performance.

---

## Dataset

* **Source:** Brain Tumor MRI Dataset (Mendeley Data, Version 5)
* **Image Modality:** MRI scans
* **Classes:** 4 (Glioma, Meningioma, Pituitary, No Tumour)

### Dataset Split

| Set        | Number of Images |
| ---------- | ---------------- |
| Training   | 7,720            |
| Validation | 1,930            |
| Test       | 2,414            |

### Preprocessing

* Images resized to **300 × 300 pixels**
* Batch size: **32** (reduced to 16 when GPU memory was constrained)
* Standard TensorFlow preprocessing and augmentation layers applied

---

## Methodology

### Model Selection

Due to limited computational resources (free **Google Colab T4 GPU**), **transfer learning** was employed.
Several pre-trained architectures were evaluated, including:

* EfficientNetB3
* EfficientNetB4
* EfficientNetV2M
* ConvNeXtSmall
* ResNet-152

The primary model used in this notebook is **EfficientNetV2M**, selected for its strong accuracy-to-compute trade-off.

---

### Model Architecture

* **Input Shape:** (300, 300, 3)
* **Base Model:** EfficientNetV2M (pre-trained on ImageNet)
* **Classification Head:**

  * Dense layer (256 units)
  * Dropout layer (regularisation)
  * Output layer (4 units, Softmax)

---

### Training Strategy

A **two-stage training approach** was used:

1. **Feature Extraction**

   * Base model frozen
   * Trained for 5 epochs

2. **Fine-Tuning**

   * Last 30% of the base model unfrozen
   * Trained for 10 additional epochs
   * Optimiser: Adam

This approach balances stability with improved task-specific learning.

---

## Evaluation Strategy

Given the medical context, evaluation prioritised **patient safety**.

### Metrics Used

* **Primary Metric:** Recall (Sensitivity)
  *Ensures tumours are not missed*
* **Secondary Metric:** Macro F1-Score
  *Balances precision and recall across all classes*
* **Monitoring Metric:** Categorical Accuracy

---

## Results

### Test Performance (EfficientNetV2M)

* **Test Accuracy:** ~95.65%
* **Test Loss:** 0.316

### Classification Report (Test Set)

| Class      | Precision | Recall   | F1-Score |
| ---------- | --------- | -------- | -------- |
| Glioma     | 0.94      | 0.94     | 0.94     |
| Meningioma | 0.94      | 0.90     | 0.92     |
| No Tumour  | 0.97      | **1.00** | 0.98     |
| Pituitary  | 0.98      | **1.00** | 0.99     |

The model achieved **perfect recall (1.00)** for both *No Tumour* and *Pituitary* classes, meeting the project’s primary safety objective.

---

## Confusion Matrix Analysis

* **Pituitary:** 625 correctly classified, 1 misclassification
* **No Tumour:** 485 correctly classified, 2 false positives
* **Meningioma:** Most challenging class, with some confusion against Glioma, but still acceptable recall (0.90)

---

## How to Run the Project

### Requirements

* Python 3.8+
* TensorFlow
* NumPy
* Matplotlib
* Scikit-learn

### Steps

1. Clone the repository:

```bash
git clone <your-github-repo-link>
```

2. Open the notebook:

```bash
trans.ipynb
```

3. Run all cells sequentially (recommended via **Google Colab** with GPU enabled).

No additional configuration files are required.

---

## Project Structure

```
├── trans.ipynb
├── README.md
```

---

## Limitations & Future Work

* The model has not yet been validated on **real-world clinical data**
* Class imbalance may still affect minority tumour types
* Future improvements could include:

  * Larger datasets
  * Cross-hospital validation
  * Model explainability (Grad-CAM)
  * Deployment as a clinical decision support tool

---

## Ethical Considerations

This project is intended **strictly for educational and research purposes**.
It is **not a replacement for professional medical diagnosis**.

---

## Author

**Stewart Magnus Simon**
DeepTech / Data Science Track

---
