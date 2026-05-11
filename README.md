# Hybrid EEG Alzheimer Detection

A hybrid deep learning and machine learning pipeline for Alzheimer's Disease (AD) detection using EEG signals.

This project combines:
- handcrafted EEG features,
- deep CNN embeddings,
- feature fusion,
- PCA dimensionality reduction,
- SMOTE balancing,
- and SVM classification.

The implementation follows a subject-wise evaluation strategy using Nested Cross Validation to ensure robust and unbiased performance estimation.

---

# Features

## EEG Preprocessing
- Band-pass filtering (0.5–45 Hz)
- Average or mastoid re-referencing
- ICA artifact removal
- Fixed-length epoch segmentation

## Handcrafted Features
- Band power (Delta, Theta, Alpha, Beta)
- Spectral entropy
- Alpha entropy
- Hjorth parameters
- Inter-hemispheric alpha coherence

## Deep Learning
- 1D CNN feature extractor
- Learned EEG embeddings
- Early stopping & learning-rate scheduling

## Machine Learning
- Feature selection (ANOVA F-test)
- PCA dimensionality reduction
- SMOTE oversampling
- RBF-SVM with GridSearchCV

## Evaluation
- Subject-wise GroupKFold
- Nested cross-validation
- Classification report per fold

---

# Pipeline Overview

EEG Signals
↓
Preprocessing (MNE)
↓
Epoch Extraction
↓
Handcrafted Features + CNN Embeddings
↓
Feature Fusion
↓
Normalization + PCA
↓
SMOTE
↓
SVM Classification
↓
Nested Cross Validation

---

# Technologies Used

- Python
- MNE
- TensorFlow / Keras
- Scikit-learn
- NumPy
- SciPy
- imbalanced-learn

---

