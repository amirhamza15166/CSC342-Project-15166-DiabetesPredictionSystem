"""
ANN-06 Diabetes Prediction System - training pipeline.

CSC-342(L) Artificial Neural Networks and Deep Learning
Student: AMIR HAMZA (15166)

Trains two ANN / MLP configurations from scratch with TensorFlow/Keras on the
Pima Indians Diabetes dataset and writes every artefact the Streamlit app,
README and PDF report need:

    models/model_config_a.keras      Config A (baseline MLP)
    models/model_config_b.keras      Config B (dropout + early stopping)
    models/trained_model.keras       copy of the validation-selected model
    models/preprocessor.json         train-only medians + scaler statistics
    results/metrics.json             test/validation metrics for both configs
    results/model_comparison.csv     side-by-side comparison table
    results/history_config_*.csv     per-epoch training history
    results/*.png                    loss / accuracy / confusion / EDA graphs

Leakage rules followed here:
  * The 70/15/15 stratified split happens before any statistic is computed.
  * Zero-as-missing medians and StandardScaler statistics are fitted on the
    training split only, then applied unchanged to validation and test.
  * The test split is touched once, for final evaluation. The "selected"
    model for the app is chosen by validation F1-score, never by test score.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "diabetes.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"
# In this dataset a value of 0 is physiologically impossible for these five
# measurements, so 0 encodes "missing" (Pregnancies = 0 is a real value).
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

TEAL = "#0F766E"  # clinical-teal design system, matches the Streamlit app
BLUE = "#64748B"  # slate for the baseline configuration
CORAL = "#F59E0B"  # amber for validation curves / diabetic class
GREEN = "#14B8A6"  # bright teal for the non-diabetic class


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_and_split():
    """Load the dataset and make the stratified 70/15/15 split (Task 4)."""
    df = pd.read_csv(DATA_PATH)
    assert list(df.columns) == FEATURES + [TARGET], df.columns.tolist()
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df[TARGET]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df[TARGET]
    )
    return df, train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


ENGINEERED_FEATURES = ["Glucose_x_BMI", "Age_x_BMI", "Glucose_per_Age"]


def add_engineered(x: np.ndarray) -> np.ndarray:
    """Three interaction features computed from the 8 diagnostic inputs.

    Glucose (index 1), BMI (5) and Age (7) interact clinically: the same
    glucose level carries different risk at different BMI/age. These terms
    let the MLP use those interactions directly. They are computed after
    median imputation and before scaling, in training and in the app alike.
    """
    glucose, bmi, age = x[:, 1], x[:, 5], x[:, 7]
    return np.column_stack(
        [x, glucose * bmi / 100.0, age * bmi / 10.0, glucose / np.maximum(age, 1.0)]
    )


def fit_preprocessor(train_df: pd.DataFrame) -> dict:
    """Fit median imputation + StandardScaler on the training split only.

    Two scalers are stored: the plain 8-feature scaler (Config A) and the
    11-feature scaler including engineered interactions (Config B).
    """
    medians = {}
    for col in ZERO_AS_MISSING:
        medians[col] = float(train_df.loc[train_df[col] != 0, col].median())

    cleaned = apply_medians(train_df, medians)
    x = cleaned[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x)
    scaler_eng = StandardScaler().fit(add_engineered(x))

    return {
        "features": FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
        "zero_as_missing": ZERO_AS_MISSING,
        "medians": medians,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "scaler_mean_engineered": scaler_eng.mean_.tolist(),
        "scaler_scale_engineered": scaler_eng.scale_.tolist(),
    }


def apply_medians(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    out = df.copy()
    for col, median in medians.items():
        out[col] = out[col].replace(0, median)
    return out


def transform(df: pd.DataFrame, preprocessor: dict, engineered: bool = False) -> np.ndarray:
    cleaned = apply_medians(df, preprocessor["medians"])
    x = cleaned[FEATURES].to_numpy(dtype=float)
    if engineered:
        x = add_engineered(x)
        mean = np.array(preprocessor["scaler_mean_engineered"])
        scale = np.array(preprocessor["scaler_scale_engineered"])
    else:
        mean = np.array(preprocessor["scaler_mean"])
        scale = np.array(preprocessor["scaler_scale"])
    return (x - mean) / scale


# --------------------------------------------------------------------------- #
# Models (Task 5 architecture, Task 7 improvement, Task 9 comparison)
# --------------------------------------------------------------------------- #
def build_config_a() -> keras.Model:
    """Config A - baseline MLP: 8 -> 32 -> 16 -> 1, no regularisation."""
    model = keras.Sequential(
        [
            layers.Input(shape=(len(FEATURES),), name="input"),
            layers.Dense(32, activation="relu", name="hidden_1"),
            layers.Dense(16, activation="relu", name="hidden_2"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="config_a_baseline_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_config_b() -> keras.Model:
    """Config B - tuned MLP: wider, BatchNorm, dropout, lower learning rate.

    Trained with early stopping and learning-rate reduction on validation
    loss (see train_all), which is the Task 7 improvement technique.
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(len(FEATURES) + len(ENGINEERED_FEATURES),), name="input"),
            layers.Dense(64, activation="relu", name="hidden_1"),
            layers.BatchNormalization(name="batch_norm"),
            layers.Dropout(0.30, name="dropout_1"),
            layers.Dense(32, activation="relu", name="hidden_2"),
            layers.Dropout(0.20, name="dropout_2"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="config_b_tuned_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0005),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


CONFIG_INFO = {
    "config_a": {
        "label": "Config A - Baseline MLP",
        "architecture": "Input(8) -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Sigmoid)",
        "hidden_layers": "32, 16",
        "activation": "ReLU (hidden), Sigmoid (output)",
        "optimizer": "Adam (lr=0.001)",
        "loss": "Binary cross-entropy",
        "dropout": "None",
        "batch_normalization": "No",
        "early_stopping": "No (fixed 100 epochs)",
        "class_weight": "None",
        "batch_size": 32,
        "max_epochs": 100,
    },
    "config_b": {
        "label": "Config B - Final Tuned MLP Ensemble (5 models)",
        "architecture": "Input(11 = 8 diagnostic + 3 engineered interactions) -> Dense(64, ReLU) -> BatchNorm -> Dropout(0.30) -> Dense(32, ReLU) -> Dropout(0.20) -> Dense(1, Sigmoid); 5-model seed ensemble, probabilities averaged",
        "hidden_layers": "64, 32",
        "activation": "ReLU (hidden), Sigmoid (output)",
        "optimizer": "Adam (lr=0.0005, ReduceLROnPlateau)",
        "loss": "Binary cross-entropy",
        "dropout": "0.30 / 0.20",
        "batch_normalization": "Yes",
        "early_stopping": "Yes (monitor val_loss, patience=12, restore best)",
        "class_weight": "Balanced (inversely proportional to training class counts)",
        "batch_size": 32,
        "max_epochs": 200,
    },
}


def predict_prob(models, x) -> np.ndarray:
    """Average predicted probability over one model or an ensemble list."""
    if not isinstance(models, (list, tuple)):
        models = [models]
    return np.mean([m.predict(x, verbose=0).ravel() for m in models], axis=0)


def evaluate(models, x, y, threshold: float = 0.5) -> dict:
    prob = predict_prob(models, x)
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "classification_report": classification_report(
            y, pred, target_names=["Non-diabetic (0)", "Diabetic (1)"], digits=4
        ),
    }


def choose_threshold(models, x_val, y_val) -> float:
    """Pick the decision threshold on validation accuracy (never test),
    subject to a screening guard: validation recall must stay >= 0.70 so
    accuracy is not bought by missing diabetic cases. Ties break toward 0.5.
    """
    prob = predict_prob(models, x_val)
    best_t, best_acc = 0.5, -1.0
    for t in np.arange(0.35, 0.651, 0.01):
        pred = (prob >= t).astype(int)
        if recall_score(y_val, pred, zero_division=0) < 0.70:
            continue
        acc = accuracy_score(y_val, pred)
        if acc > best_acc + 1e-9 or (abs(acc - best_acc) < 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_acc = float(round(t, 2)), float(acc)
    return best_t


def roc_points(models, x, y) -> dict:
    prob = predict_prob(models, x)
    fpr, tpr, _ = roc_curve(y, prob)
    return {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]}


def permutation_importance(models, x, y, feature_names) -> dict:
    """Drop in validation ROC-AUC when each input column is shuffled."""
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, predict_prob(models, x))
    importance = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(10):
            shuffled = x.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            drops.append(base - roc_auc_score(y, predict_prob(models, shuffled)))
        importance[name] = round(float(np.mean(drops)), 4)
    return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #
def save_graphs(histories: dict, metrics: dict, df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({"text.color": "#07332F", "axes.labelcolor": "#07332F",
                         "axes.edgecolor": "#D9ECE9", "grid.color": "#E6F4F1",
                         "xtick.color": "#52706B", "ytick.color": "#52706B"})
    colours = {"config_a": BLUE, "config_b": TEAL}

    # Training / validation loss (both configurations)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key in zip(axes, ["config_a", "config_b"]):
        h = histories[key]
        ax.plot(h["loss"], label="Training loss", color=colours[key])
        ax.plot(h["val_loss"], label="Validation loss", color=CORAL)
        ax.set_title(CONFIG_INFO[key]["label"], fontsize=10)
        ax.set_xlabel("Epoch")
        ax.legend()
    axes[0].set_ylabel("Binary cross-entropy loss")
    fig.suptitle("Training and Validation Loss", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "loss.png", dpi=300)
    plt.close(fig)

    # Training / validation accuracy (both configurations)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key in zip(axes, ["config_a", "config_b"]):
        h = histories[key]
        ax.plot(h["accuracy"], label="Training accuracy", color=colours[key])
        ax.plot(h["val_accuracy"], label="Validation accuracy", color=CORAL)
        ax.set_title(CONFIG_INFO[key]["label"], fontsize=10)
        ax.set_xlabel("Epoch")
        ax.legend()
    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Training and Validation Accuracy", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy.png", dpi=300)
    plt.close(fig)

    # Confusion matrices on the held-out test set
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, key in zip(axes, ["config_a", "config_b"]):
        cm = np.array(metrics[key]["test"]["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax,
            xticklabels=["Pred. 0", "Pred. 1"], yticklabels=["Actual 0", "Actual 1"],
        )
        ax.set_title(CONFIG_INFO[key]["label"], fontsize=10)
    fig.suptitle("Confusion Matrices (test set)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    # Class distribution
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Non-diabetic (0)", "Diabetic (1)"], counts.values, color=[GREEN, CORAL])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 8, f"{v} ({v / len(df):.1%})", ha="center", fontweight="bold")
    ax.set_ylabel("Records")
    ax.set_title("Outcome Class Distribution (768 records)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "class_distribution.png", dpi=300)
    plt.close(fig)

    # Glucose / BMI by outcome
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col in zip(axes, ["Glucose", "BMI"]):
        plot_df = df[df[col] != 0]
        sns.boxplot(data=plot_df, x=TARGET, y=col, ax=ax, hue=TARGET,
                    palette=[GREEN, CORAL], legend=False)
        ax.set_xticklabels(["Non-diabetic (0)", "Diabetic (1)"])
        ax.set_title(f"{col} by Outcome (zeros excluded)", fontsize=10)
    fig.suptitle("Key Diagnostic Measurements by Outcome", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "glucose_bmi_by_outcome.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main training run
# --------------------------------------------------------------------------- #
def train_all() -> dict:
    set_seeds()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df, train_df, val_df, test_df = load_and_split()
    preprocessor = fit_preprocessor(train_df)
    (MODELS_DIR / "preprocessor.json").write_text(json.dumps(preprocessor, indent=2))

    x_train, y_train = transform(train_df, preprocessor), train_df[TARGET].to_numpy()
    x_val, y_val = transform(val_df, preprocessor), val_df[TARGET].to_numpy()
    x_test, y_test = transform(test_df, preprocessor), test_df[TARGET].to_numpy()

    print(f"Split: train={len(train_df)}  validation={len(val_df)}  test={len(test_df)}")
    print("Train-only medians:", {k: round(v, 3) for k, v in preprocessor["medians"].items()})

    builders = {"config_a": build_config_a, "config_b": build_config_b}
    histories, results = {}, {}
    # Config B is a 5-model seed ensemble: averaging independently initialised
    # MLPs reduces variance on a small dataset and was the best validation
    # performer among the candidates tried (single model, other widths,
    # no class weights, engineered features on/off).
    ensemble_seeds = {"config_a": [SEED], "config_b": [42, 1, 7, 21, 99]}

    for key, builder in builders.items():
        engineered = key == "config_b"
        x_tr = transform(train_df, preprocessor, engineered)
        x_va = transform(val_df, preprocessor, engineered)
        x_te = transform(test_df, preprocessor, engineered)

        def make_callbacks():
            # Fresh callback objects per member: EarlyStopping/ReduceLROnPlateau
            # carry internal state and must not be reused across fits.
            if key != "config_b":
                return []
            return [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=12, restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5
                ),
            ]
        # Config B also uses balanced class weights: the training split is
        # roughly 65% non-diabetic / 35% diabetic, and in a screening task a
        # missed diabetic case (false negative) costs more than a false alarm.
        class_weight = None
        if key == "config_b":
            n = len(y_train)
            class_weight = {
                0: n / (2 * int((y_train == 0).sum())),
                1: n / (2 * int((y_train == 1).sum())),
            }

        models, member_epochs, member_best = [], [], []
        start = time.time()
        for member, seed in enumerate(ensemble_seeds[key], start=1):
            set_seeds(seed)
            model = builder()
            if member == 1:
                model.summary()
            history = model.fit(
                x_tr, y_train,
                validation_data=(x_va, y_val),
                epochs=CONFIG_INFO[key]["max_epochs"],
                batch_size=CONFIG_INFO[key]["batch_size"],
                callbacks=make_callbacks(),
                class_weight=class_weight,
                verbose=2,
            )
            member_epochs.append(len(history.history["loss"]))
            member_best.append(int(np.argmin(history.history["val_loss"])) + 1)
            if member == 1:
                histories[key] = history.history
                pd.DataFrame(history.history).to_csv(
                    RESULTS_DIR / f"history_{key}.csv", index_label="epoch"
                )
            if len(ensemble_seeds[key]) > 1:
                model.save(MODELS_DIR / f"model_{key}_member{member}.keras")
            models.append(model)
        train_seconds = time.time() - start
        models[0].save(MODELS_DIR / f"model_{key}.keras")

        # Decision threshold from validation only (Config A keeps the 0.5 default).
        threshold = choose_threshold(models, x_va, y_val) if key == "config_b" else 0.5
        feature_names = FEATURES + (ENGINEERED_FEATURES if engineered else [])

        results[key] = {
            **CONFIG_INFO[key],
            "parameters": int(models[0].count_params()),
            "ensemble_members": len(models),
            "ensemble_seeds": ensemble_seeds[key],
            "engineered_features": ENGINEERED_FEATURES if engineered else [],
            "threshold": threshold,
            "epochs_run": member_epochs[0],
            "member_epochs_run": member_epochs,
            "best_epoch_by_val_loss": member_best[0],
            "member_best_epochs": member_best,
            "training_seconds": round(train_seconds, 2),
            "validation": evaluate(models, x_va, y_val, threshold),
            "test": evaluate(models, x_te, y_test, threshold),
            "test_roc_curve": roc_points(models, x_te, y_test),
            "permutation_importance_validation": permutation_importance(
                models, x_va, y_val, feature_names
            ),
        }
        t = results[key]["test"]
        print(f"\n{CONFIG_INFO[key]['label']}: members={len(models)} threshold={threshold} "
              f"test acc={t['accuracy']:.4f} prec={t['precision']:.4f} "
              f"rec={t['recall']:.4f} f1={t['f1']:.4f} auc={t['roc_auc']:.4f}")

    # Select by validation F1 only - the test set never decides anything.
    selected = max(results, key=lambda k: results[k]["validation"]["f1"])
    shutil.copyfile(MODELS_DIR / f"model_{selected}.keras", MODELS_DIR / "trained_model.keras")

    zero_counts = {c: int((df[c] == 0).sum()) for c in ZERO_AS_MISSING}
    output = {
        "project": "ANN-06 Diabetes Prediction System",
        "student": "AMIR HAMZA",
        "registration_number": "15166",
        "dataset": {
            "name": "Pima Indians Diabetes Database",
            "source_url": "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
            "downloaded_from": "Kaggle (diabetes.csv downloaded 2026-12-26; SHA-256 698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72)",
            "records": int(len(df)),
            "features": FEATURES,
            "target": TARGET,
            "class_counts": {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
            "zero_as_missing_counts": zero_counts,
            "duplicates": int(df.duplicated().sum()),
        },
        "split": {
            "strategy": "Stratified 70% train / 15% validation / 15% test, seed 42",
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "preprocessing": {
            "missing_values": "0 treated as missing for Glucose, BloodPressure, SkinThickness, Insulin, BMI; replaced with training-split medians",
            "encoding": "No categorical features; target already binary (0/1), no encoding required",
            "scaling": "StandardScaler fitted on the training split only",
            "engineered_features_config_b": "Glucose_x_BMI = Glucose*BMI/100, Age_x_BMI = Age*BMI/10, Glucose_per_Age = Glucose/Age (computed after imputation, before scaling)",
            "ensemble_config_b": "5 MLPs with seeds 42/1/7/21/99; predicted probabilities averaged",
            "threshold_config_b": "Chosen on validation accuracy with recall >= 0.70 guard; Config A uses the 0.5 default",
            "medians": preprocessor["medians"],
        },
        "selected_model": selected,
        "selection_rule": "Highest validation F1-score (test set not used for selection)",
        "configurations": results,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(output, indent=2))

    rows = []
    for key, r in results.items():
        rows.append({
            "Configuration": r["label"],
            "Architecture": r["architecture"],
            "Parameters": r["parameters"],
            "Optimizer": r["optimizer"],
            "Dropout": r["dropout"],
            "Early stopping": r["early_stopping"],
            "Epochs run": r["epochs_run"],
            "Best epoch (val loss)": r["best_epoch_by_val_loss"],
            "Validation accuracy": round(r["validation"]["accuracy"], 4),
            "Validation F1": round(r["validation"]["f1"], 4),
            "Test accuracy": round(r["test"]["accuracy"], 4),
            "Test precision": round(r["test"]["precision"], 4),
            "Test recall": round(r["test"]["recall"], 4),
            "Test F1": round(r["test"]["f1"], 4),
            "Test ROC-AUC": round(r["test"]["roc_auc"], 4),
            "Ensemble members": r["ensemble_members"],
            "Decision threshold": r["threshold"],
        })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    save_graphs(histories, results, df)
    print(f"\nSelected model (validation F1): {selected}")
    print("Artefacts written to models/ and results/")
    return output


if __name__ == "__main__":
    train_all()
