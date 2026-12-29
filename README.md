<div align="center">

# 🩺 ANN-06 Diabetes Prediction System

**CSC-342(L) Artificial Neural Networks and Deep Learning — Final Term Project**

![Python](https://img.shields.io/badge/Python-3.11-0F766E?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-ANN%20MLP-0B4F4A?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-14B8A6?style=for-the-badge&logo=streamlit&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-79.31%25-F59E0B?style=for-the-badge)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.8631-0F766E?style=for-the-badge)

**[▶ Open the live application](https://csc342-diabetes-15166.streamlit.app/)**

![Diabetes Prediction System — Live Prediction](screenshots/application.png)

</div>

- **Student:** AMIR HAMZA
- **Registration number:** 15166
- **Assigned project:** ANN-06 — Diabetes Prediction System (ANN / MLP category)
- **Live application:** https://csc342-diabetes-15166.streamlit.app/
- **GitHub repository:** https://github.com/amirhamza15166/CSC342-Project-15166-DiabetesPredictionSystem

> **Educational demonstration only.** This system is a university project, not a
> clinical diagnostic tool. The Pima dataset contains females aged 21+ of Pima
> Indian heritage, so predictions do not generalise to other populations.

## Problem statement

Predict diabetes status (diabetic / non-diabetic) and its probability from eight
diagnostic measurements: pregnancies, glucose, diastolic blood pressure, skin
thickness, insulin, BMI, diabetes pedigree function and age.

## Dataset

[Pima Indians Diabetes Database on Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
(original source: UCI Machine Learning Repository; National Institute of
Diabetes and Digestive and Kidney Diseases). 768 records, 8 numeric features,
binary target `Outcome` (500 non-diabetic, 268 diabetic). The CSV was downloaded from Kaggle on 2026-12-26, verified
(768×9, SHA-256 `698c203a…a72`, identical row-for-row to the UCI/OpenML
original) and is included at `dataset/diabetes.csv`; see
`dataset/dataset_information.txt`.

## Approach

- **Missing values:** 0 is physiologically impossible for Glucose (5),
  BloodPressure (35), SkinThickness (227), Insulin (374) and BMI (11), so 0 is
  treated as missing and replaced with the **training-split median**.
- **Encoding:** none required — all inputs are numeric and the target is binary.
- **Scaling:** `StandardScaler` fitted on the training split only.
- **Split:** stratified 70% train (537) / 15% validation (115) / 15% test (116),
  seed 42. The test set is used once, for final evaluation; the app's default
  model is selected by validation F1-score.
- **Two ANN configurations trained from scratch** with TensorFlow/Keras:
  - **Config A — Baseline MLP:** Input(8) → Dense(32, ReLU) → Dense(16, ReLU) →
    Dense(1, Sigmoid); Adam lr=0.001; fixed 100 epochs.
  - **Config B — Final Tuned MLP Ensemble:** Input(11 = 8 diagnostic + 3
    engineered interactions: Glucose×BMI, Age×BMI, Glucose/Age) →
    Dense(64, ReLU) → BatchNorm → Dropout(0.30) → Dense(32, ReLU) →
    Dropout(0.20) → Dense(1, Sigmoid); Adam lr=0.0005 with
    ReduceLROnPlateau, early stopping on validation loss, balanced class
    weights, and **5 independently seeded models whose probabilities are
    averaged**. Decision threshold 0.50 (best validation accuracy with a
    recall ≥ 0.70 guard).
- Both use binary cross-entropy loss and batch size 32.

## Results (held-out test set, 116 records)

| Metric | Config A — Baseline MLP | Config B — Tuned MLP |
|---|---|---|
| Accuracy | 75.86% | 79.31% |
| Precision | 69.70% | 69.77% |
| Recall | 56.10% | 73.17% |
| F1-score | 62.16% | 71.43% |
| ROC-AUC | 0.8416 | 0.8631 |
| Confusion matrix [[TN, FP], [FN, TP]] | [[65, 10], [18, 23]] | [[62, 13], [11, 30]] |
| Validation F1 (selection criterion) | 58.54% | 68.13% |

Config B is the selected model (best validation accuracy/F1 among the
candidates tried): the ensemble, engineered interactions, dropout, batch
normalization, early stopping, learning-rate reduction and balanced class
weights improved recall from
56.10% to 73.17% — important for a
screening task, where a missed diabetic case costs more than a false alarm.
Full metrics: `results/metrics.json`; comparison table:
`results/model_comparison.csv`.

![Training and validation loss](results/loss.png)
![Training and validation accuracy](results/accuracy.png)
![Confusion matrices](results/confusion_matrix.png)

## Streamlit application

`app.py` is a clinical-dashboard Streamlit app with a custom clinical-teal
design system (gradient hero banner, KPI cards, pill tabs, dark-teal sidebar;
base theme in `.streamlit/config.toml`):

- **Sidebar:** project identity, educational disclaimer, selector to switch
  between Config A and Config B, dataset link.
- **Presentation header + KPI cards:** student/project summary card and the
  selected model's test accuracy, precision, recall, F1 and ROC-AUC with
  differences versus the other configuration.
- **Live Prediction tab:** eight validated inputs with help text, one-click
  low-risk / high-risk sample patients, probability gauge, and reference-range
  context for the entered values. Entering 0 for an unknown measurement uses
  the same training-median imputation as training.
- **Model Performance & Comparison tab:** side-by-side configuration table,
  confusion-matrix heatmap, ROC curve, permutation feature importance and
  training curves.
- **Data & Methodology tab:** filterable dataset preview, class distribution,
  Kaggle provenance, preprocessing details and architecture diagram.

The app loads the actual trained `.keras` models (cached with
`st.cache_resource`) and applies the exact preprocessing in
`models/preprocessor.json`. No prediction is hardcoded.

![Streamlit application - Live Prediction](screenshots/application.png)

![Streamlit application - Model Performance and Comparison](screenshots/application_performance.png)

![Streamlit application - Data and Methodology](screenshots/application_methodology.png)

## Installation and running locally

```bash
git clone https://github.com/amirhamza15166/CSC342-Project-15166-DiabetesPredictionSystem.git
cd CSC342-Project-15166-DiabetesPredictionSystem
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Retrain both models from scratch (regenerates `models/` and `results/`):

```bash
python src/train_model.py
```

The training walkthrough is also in `notebooks/model_training.ipynb`.

## Deployment (Streamlit Community Cloud)

This project is deployed on Streamlit Community Cloud from the GitHub
repository above (branch `main`, main file `app.py`, Python 3.11):
https://csc342-diabetes-15166.streamlit.app/

To redeploy: open https://share.streamlit.io/, sign in with GitHub, select
this repository and branch `main`, set the main file to `app.py`, and deploy.
Dependencies are pinned in `requirements.txt`; no secrets are required.

## Project structure

```
CSC342-Project-15166-DiabetesPredictionSystem/
├── app.py                          # Streamlit application
├── .streamlit/config.toml          # native Streamlit theme
├── dataset/
│   ├── diabetes.csv
│   └── dataset_information.txt
├── notebooks/model_training.ipynb  # training walkthrough
├── src/train_model.py              # reproducible training pipeline
├── models/
│   ├── model_config_a.keras
│   ├── model_config_b_member1..5.keras  # final ensemble members
│   ├── model_config_b.keras        # ensemble member 1
│   ├── trained_model.keras         # selected model (Config B member 1)
│   └── preprocessor.json           # medians + scaler statistics
├── results/                        # metrics.json, comparison CSV, graphs
├── screenshots/
├── requirements.txt
├── README.md
└── Project_Report.pdf
```

## Technologies

Python, TensorFlow/Keras, Streamlit, scikit-learn, pandas, NumPy, Plotly,
Matplotlib, Seaborn.

## Limitations

Small single-population dataset; heavy missingness in Insulin and
SkinThickness; a single split gives a small test set, so small metric
differences are within noise; no clinical validation. Educational use only.
