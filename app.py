"""
ANN-06 Diabetes Prediction System - Streamlit application.

CSC-342(L) Artificial Neural Networks and Deep Learning
Student: AMIR HAMZA (15166)

Loads the actual TensorFlow/Keras models trained by src/train_model.py
(Config A baseline MLP and Config B tuned MLP), applies the exact
training-split preprocessing stored in models/preprocessor.json, and
generates predictions dynamically. No prediction is hardcoded.

Educational demonstration only - not a medical diagnostic system.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATASET_PATH = ROOT / "dataset" / "diabetes.csv"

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

# (label, unit, min, max, default, step, help text)
INPUT_SPECS = {
    "Pregnancies": ("Pregnancies", "count", 0.0, 17.0, 2.0, 1.0,
                    "Number of times pregnant. 0 is a real value here."),
    "Glucose": ("Glucose", "mg/dL", 0.0, 220.0, 120.0, 1.0,
                "Plasma glucose 2 hours after an oral glucose tolerance test. Enter 0 if unknown - the training median is used."),
    "BloodPressure": ("Blood Pressure (diastolic)", "mm Hg", 0.0, 140.0, 70.0, 1.0,
                      "Diastolic blood pressure. Enter 0 if unknown - the training median is used."),
    "SkinThickness": ("Skin Thickness", "mm", 0.0, 110.0, 25.0, 1.0,
                      "Triceps skin-fold thickness. Enter 0 if unknown - the training median is used."),
    "Insulin": ("Insulin", "mu U/ml", 0.0, 900.0, 80.0, 1.0,
                "2-hour serum insulin. Enter 0 if unknown - the training median is used."),
    "BMI": ("BMI", "kg/m^2", 0.0, 70.0, 30.0, 0.1,
            "Body mass index. Enter 0 if unknown - the training median is used."),
    "DiabetesPedigreeFunction": ("Diabetes Pedigree Function", "score", 0.0, 2.5, 0.45, 0.01,
                                 "Score for genetic/family influence of diabetes."),
    "Age": ("Age", "years", 21.0, 100.0, 35.0, 1.0,
            "Age in years. The dataset contains females aged 21 and above."),
}

SAMPLE_PATIENTS = {
    "Typical low-risk sample": {
        "Pregnancies": 1, "Glucose": 95, "BloodPressure": 66, "SkinThickness": 24,
        "Insulin": 90, "BMI": 23.5, "DiabetesPedigreeFunction": 0.30, "Age": 28,
    },
    "Typical high-risk sample": {
        "Pregnancies": 6, "Glucose": 175, "BloodPressure": 88, "SkinThickness": 38,
        "Insulin": 180, "BMI": 38.5, "DiabetesPedigreeFunction": 0.90, "Age": 52,
    },
}

st.set_page_config(
    page_title="ANN-06 | Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)



# --------------------------------------------------------------------------- #
# Design system (clinical teal theme, presentation-ready)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(180deg, #F2F8F7 0%, #FFFFFF 340px); }
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1400px; }
    h1, h2, h3 { color: #07332F; letter-spacing: -0.02em; }
    h2 { margin-top: 1.4rem; }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #052E2B 0%, #0B4F4A 55%, #0F766E 100%);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] .stCaption {
        color: #E6FFFA !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #E6FFFA; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.25); }
    [data-testid="stSidebar"] [data-testid="stLinkButton"] a {
        background: rgba(255,255,255,0.14) !important;
        border: 1px solid rgba(255,255,255,0.45) !important;
        border-radius: 12px; transition: all .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stLinkButton"] p {
        color: #FFFFFF !important; font-weight: 700;
    }
    [data-testid="stSidebar"] [data-testid="stLinkButton"] a:hover {
        background: #FFFFFF !important; transform: translateY(-1px);
    }
    [data-testid="stSidebar"] [data-testid="stLinkButton"] a:hover p {
        color: #0B4F4A !important;
    }
    /* Hero banner */
    .hero {
        background: linear-gradient(120deg, #052E2B 0%, #0F766E 55%, #14B8A6 100%);
        border-radius: 24px; padding: 2.1rem 2.4rem; color: #FFFFFF;
        box-shadow: 0 18px 40px rgba(15,118,110,0.28); margin-bottom: 1.2rem;
    }
    .hero-badge {
        display: inline-block; background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.4); border-radius: 999px;
        padding: 0.28rem 0.85rem; font-size: 0.8rem; font-weight: 700;
        letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 0.9rem;
    }
    .hero h1 { color: #FFFFFF; font-size: 2.55rem; font-weight: 800; margin: 0 0 0.55rem 0; }
    .hero p { color: #D7F5EF; font-size: 1.04rem; line-height: 1.55; margin: 0; max-width: 820px; }
    .hero-chips { margin-top: 1.15rem; display: flex; flex-wrap: wrap; gap: 0.55rem; }
    .hero-chip {
        background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.32);
        border-radius: 999px; padding: 0.38rem 0.9rem; font-size: 0.86rem; font-weight: 600;
    }
    /* KPI metric cards */
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #D9ECE9; border-top: 4px solid #14B8A6;
        border-radius: 16px; padding: 1rem 1.1rem;
        box-shadow: 0 8px 22px rgba(7,51,47,0.07);
    }
    [data-testid="stMetricLabel"] { color: #52706B; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #07332F; font-weight: 800; }
    /* Tabs as pills */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem; background: #E6F4F1; border-radius: 16px; padding: 0.45rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 12px; padding: 0.65rem 1.25rem; font-weight: 700; color: #0B4F4A;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #0F766E, #14B8A6); color: #FFFFFF !important;
        box-shadow: 0 8px 18px rgba(15,118,110,0.30);
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    /* Form + inputs */
    [data-testid="stForm"] {
        background: #FFFFFF; border: 1px solid #D9ECE9; border-radius: 20px;
        padding: 1.3rem 1.4rem; box-shadow: 0 10px 26px rgba(7,51,47,0.07);
    }
    .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
        border-radius: 12px !important;
    }
    /* Buttons */
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 12px; font-weight: 700; transition: all .18s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(120deg, #0F766E, #14B8A6); border: none;
        color: #FFFFFF; padding: 0.85rem 1rem; font-size: 1.02rem;
        box-shadow: 0 12px 24px rgba(15,118,110,0.32);
    }
    [data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(120deg, #0B4F4A, #0F766E); color: #FFFFFF;
    }
    /* Alerts, expander, tables, code */
    [data-testid="stAlert"] { border-radius: 16px; }
    [data-testid="stExpander"] {
        background: #FFFFFF; border: 1px solid #D9ECE9; border-radius: 16px;
    }
    [data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
    .stCodeBlock, [data-testid="stCode"] { border-radius: 14px; }
    [data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, #14B8A6, #F59E0B, #EF4444);
    }

    /* Prediction result panel */
    .result-banner { border-radius: 20px; padding: 22px 24px; color: #fff; display:flex;
        align-items:center; gap:18px; box-shadow: 0 16px 34px rgba(7,51,47,.22); margin-bottom:16px; }
    .result-banner.high { background: linear-gradient(120deg,#7F1D1D 0%,#DC2626 55%,#F97316 130%); }
    .result-banner.low { background: linear-gradient(120deg,#052E2B 0%,#0F766E 55%,#14B8A6 130%); }
    .result-icon { width:58px; height:58px; flex:0 0 58px; border-radius:50%; display:flex;
        align-items:center; justify-content:center; font-size:30px; font-weight:800;
        background:rgba(255,255,255,.18); border:2px solid rgba(255,255,255,.55); }
    .result-title { font-size:30px; font-weight:800; line-height:1.1; }
    .result-sub { opacity:.92; font-size:14.5px; margin-top:5px; }
    .prob-card { background:#fff; border:1px solid #D9ECE9; border-radius:20px; padding:20px 24px;
        display:flex; align-items:center; justify-content:space-between; gap:16px;
        box-shadow:0 10px 26px rgba(7,51,47,.09); margin-bottom:18px; }
    .prob-label { color:#52706B; font-size:13px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
    .prob-value { font-size:58px; font-weight:800; line-height:1.05; }
    .prob-value.high { color:#DC2626; } .prob-value.low { color:#0F766E; }
    .prob-meta { text-align:right; color:#52706B; font-size:14px; line-height:1.7; }
    .prob-meta b { color:#07332F; }
    .risk-meter { position:relative; height:16px; border-radius:999px; margin:26px 4px 8px;
        background:linear-gradient(90deg,#14B8A6 0%,#84CC16 30%,#F59E0B 52%,#F97316 74%,#DC2626 100%);
        box-shadow:inset 0 2px 5px rgba(0,0,0,.18); }
    .risk-marker { position:absolute; top:50%; width:26px; height:26px; border-radius:50%;
        background:#fff; border:4px solid #07332F; transform:translate(-50%,-50%);
        box-shadow:0 4px 12px rgba(7,51,47,.35); }
    .risk-labels { display:flex; justify-content:space-between; color:#52706B;
        font-size:12.5px; font-weight:700; margin:0 2px 6px; }
    .ref-table { width:100%; border-collapse:separate; border-spacing:0; overflow:hidden;
        border:1px solid #D9ECE9; border-radius:16px; background:#fff; font-size:14.5px; }
    .ref-table th { background:linear-gradient(90deg,#07332F,#0F766E); color:#fff; text-align:left; padding:12px 16px; }
    .ref-table td { padding:12px 16px; border-top:1px solid #E6F4F1; color:#07332F; }
    .ref-table tr:nth-child(even) td { background:#F6FAF9; }
    .chip { display:inline-block; padding:3px 11px; border-radius:999px; font-size:12px; font-weight:800; }
    .chip.ok { background:#CCFBF1; color:#0F766E; } .chip.watch { background:#FEF3C7; color:#92400E; }
    .chip.bad { background:#FEE2E2; color:#B91C1C; } .chip.info { background:#E6F4F1; color:#52706B; }
    .empty-result { background:linear-gradient(140deg,#E6F4F1,#FFFFFF); border:1.5px dashed #5EEAD4;
        border-radius:20px; padding:26px; color:#07332F; }
    .empty-result .step { display:flex; gap:12px; align-items:center; margin-top:14px; font-size:15px; }
    .empty-result .num { width:30px; height:30px; flex:0 0 30px; border-radius:50%; color:#fff;
        background:linear-gradient(135deg,#0F766E,#14B8A6); display:flex; align-items:center;
        justify-content:center; font-weight:800; }
    .app-footer {
        text-align: center; color: #52706B; font-size: 0.88rem; padding: 0.6rem 0 0.2rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained ANN model(s)...")
def load_models(config_key: str, members: int):
    """Load one model (Config A) or the 5-model ensemble (Config B)."""
    from tensorflow import keras  # imported lazily so the page shell renders first

    if members > 1:
        return [
            keras.models.load_model(MODELS_DIR / f"model_{config_key}_member{i}.keras")
            for i in range(1, members + 1)
        ]
    return [keras.models.load_model(MODELS_DIR / f"model_{config_key}.keras")]


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


@st.cache_data
def load_history(config_key: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / f"history_{config_key}.csv")


def predict_probability(config_key: str, values: dict, members: int) -> tuple[float, list[str]]:
    """Apply training preprocessing, then run the trained Keras model(s).

    Config B additionally computes the three engineered interaction features
    (Glucose x BMI, Age x BMI, Glucose per Age) exactly as in training, and
    averages the probabilities of its 5 ensemble members.
    """
    preprocessor = load_json(MODELS_DIR / "preprocessor.json")
    imputed = []
    row = []
    for feature in FEATURES:
        value = float(values[feature])
        if feature in preprocessor["zero_as_missing"] and value == 0:
            value = float(preprocessor["medians"][feature])
            imputed.append(feature)
        row.append(value)
    x = np.array([row], dtype=float)
    if config_key == "config_b":
        glucose, bmi, age = x[0, 1], x[0, 5], x[0, 7]
        x = np.column_stack(
            [x, glucose * bmi / 100.0, age * bmi / 10.0, glucose / max(age, 1.0)]
        )
        mean = np.array(preprocessor["scaler_mean_engineered"])
        scale = np.array(preprocessor["scaler_scale_engineered"])
    else:
        mean = np.array(preprocessor["scaler_mean"])
        scale = np.array(preprocessor["scaler_scale"])
    x_scaled = (x - mean) / scale
    probabilities = [
        float(model.predict(x_scaled, verbose=0).ravel()[0])
        for model in load_models(config_key, members)
    ]
    return float(np.mean(probabilities)), imputed


def clinical_benchmarks(values: dict) -> pd.DataFrame:
    """Reference-range context for the entered values (educational only)."""
    glucose, bmi, bp = values["Glucose"], values["BMI"], values["BloodPressure"]

    def glucose_note(v):
        if v == 0:
            return "Unknown (median imputed)"
        if v < 140:
            return "Below 140 - normal range for 2-hour glucose"
        if v < 200:
            return "140-199 - impaired glucose tolerance range"
        return "200+ - diabetes range on a 2-hour test"

    def bmi_note(v):
        if v == 0:
            return "Unknown (median imputed)"
        if v < 18.5:
            return "Underweight (<18.5)"
        if v < 25:
            return "Normal weight (18.5-24.9)"
        if v < 30:
            return "Overweight (25-29.9)"
        return "Obese (30+)"

    def bp_note(v):
        if v == 0:
            return "Unknown (median imputed)"
        if v < 80:
            return "Diastolic below 80 - normal"
        if v < 90:
            return "Diastolic 80-89 - elevated / stage 1 range"
        return "Diastolic 90+ - stage 2 range"

    rows = [
        ("Glucose", f"{glucose:g} mg/dL", glucose_note(glucose)),
        ("BMI", f"{bmi:g} kg/m^2", bmi_note(bmi)),
        ("Blood Pressure (diastolic)", f"{bp:g} mm Hg", bp_note(bp)),
        ("Age", f"{values['Age']:g} years", "Dataset scope: females aged 21+"),
        ("Pregnancies", f"{values['Pregnancies']:g}", "Higher counts correlate with risk in this dataset"),
        ("Diabetes Pedigree Function", f"{values['DiabetesPedigreeFunction']:g}",
         "Higher score = stronger family/genetic influence"),
    ]
    return pd.DataFrame(rows, columns=["Measurement", "Your value", "Reference context"])


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
metrics = load_json(RESULTS_DIR / "metrics.json")
configs = metrics["configurations"]
selected_default = metrics["selected_model"]

with st.sidebar:
    st.title("ANN-06")
    st.subheader("Diabetes Predictor")
    st.caption("CSC-342(L) Artificial Neural Networks and Deep Learning")
    st.caption("AMIR HAMZA - Registration No. 15166")
    st.warning("Educational demonstration only. Not for medical diagnosis.")

    config_labels = {key: cfg["label"] for key, cfg in configs.items()}
    config_key = st.selectbox(
        "ANN configuration",
        options=list(configs.keys()),
        index=list(configs.keys()).index(selected_default),
        format_func=lambda k: config_labels[k],
        help="Switch between the two trained configurations compared in this project. "
             "The default is the model selected by validation F1-score.",
    )
    st.caption(f"Selected model by validation F1: **{config_labels[selected_default]}**")
    st.success(
        "Final model: 5-MLP ensemble + engineered interaction features. "
        "Dataset: Kaggle diabetes.csv (768 records, verified)."
    )

    st.divider()
    st.markdown("**Quick links**")
    st.link_button(
        "Kaggle dataset",
        "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
        use_container_width=True,
    )
    st.link_button(
        "GitHub repository",
        "https://github.com/amirhamza15166/CSC342-Project-15166-DiabetesPredictionSystem",
        use_container_width=True,
    )
    st.link_button(
        "Live application",
        "https://csc342-diabetes-15166.streamlit.app/",
        use_container_width=True,
    )
    st.divider()
    st.caption(
        "Dataset scope: the Pima Indians Diabetes dataset contains records of "
        "females aged 21+ of Pima Indian heritage (768 records)."
    )

cfg = configs[config_key]
other_key = "config_b" if config_key == "config_a" else "config_a"
other = configs[other_key]

# --------------------------------------------------------------------------- #
# Header + KPI cards
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">ANN-06 · CSC-342(L) · Final Term Project</div>
        <h1>🩺 Diabetes Prediction System</h1>
        <p>An Artificial Neural Network (MLP ensemble) trained on the Kaggle
        Pima Indians Diabetes dataset predicts diabetes risk from eight
        diagnostic measurements, with live prediction, full model comparison
        and transparent methodology for presentation and viva.</p>
        <div class="hero-chips">
            <span class="hero-chip">Student: AMIR HAMZA (15166)</span>
            <span class="hero-chip">Category: ANN / MLP</span>
            <span class="hero-chip">Dataset: 768 records</span>
            <span class="hero-chip">Final model: Config B ensemble</span>
            <span class="hero-chip">Presentation: 30 Dec 2026</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("How to use this app in 30 seconds", expanded=False):
    st.markdown(
        "1. **Live Prediction:** load a sample patient or enter the 8 measurements, "
        "then press **Predict Diabetes Risk**.\n"
        "2. **Model Performance:** compare Config A vs Config B - metrics, confusion "
        "matrix, ROC curve, feature importance and training curves.\n"
        "3. **Data & Methodology:** dataset, preprocessing, architecture diagram and limitations.\n"
        "Switch configurations any time from the sidebar selector."
    )

kpi_cols = st.columns(5)
for col, name, key in zip(
    kpi_cols,
    ["Test Accuracy", "Test Precision", "Test Recall", "Test F1-Score", "Test ROC-AUC"],
    ["accuracy", "precision", "recall", "f1", "roc_auc"],
):
    delta = cfg["test"][key] - other["test"][key]
    col.metric(
        name,
        f"{cfg['test'][key]:.1%}",
        delta=f"{delta:+.1%} vs {other['label'].split(' - ')[0]}",
        help="Measured once on the held-out 15% test split.",
    )

tab_predict, tab_performance, tab_method = st.tabs(
    ["🩺 Live Prediction", "📊 Model Performance & Comparison", "ℹ️ Data & Methodology"]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Live prediction
# --------------------------------------------------------------------------- #
with tab_predict:
    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("Patient diagnostic inputs")
        sample_cols = st.columns(2)
        for col, (sample_name, sample_values) in zip(sample_cols, SAMPLE_PATIENTS.items()):
            if col.button(sample_name, use_container_width=True):
                for feature, value in sample_values.items():
                    st.session_state[f"input_{feature}"] = float(value)
                st.rerun()

        with st.form("prediction_form"):
            values = {}
            grid = st.columns(2)
            for i, feature in enumerate(FEATURES):
                label, unit, low, high, default, step, help_text = INPUT_SPECS[feature]
                with grid[i % 2]:
                    values[feature] = st.number_input(
                        f"{label} ({unit})",
                        min_value=low,
                        max_value=high,
                        value=float(st.session_state.get(f"input_{feature}", default)),
                        step=step,
                        key=f"input_{feature}",
                        help=help_text,
                    )
            submitted = st.form_submit_button(
                "Predict Diabetes Risk", type="primary", use_container_width=True
            )

    with right:
        st.subheader("Prediction result")
        if submitted:
            try:
                probability, imputed = predict_probability(config_key, values, cfg.get('ensemble_members', 1))
            except Exception as exc:  # model file missing / load failure
                st.error(f"The trained model could not be loaded or run: {exc}")
            else:
                threshold = float(cfg.get("threshold", 0.5))
                high_risk = probability >= threshold
                risk_class = "high" if high_risk else "low"
                risk_title = "High Risk (Diabetic)" if high_risk else "Low Risk (Non-Diabetic)"
                risk_icon = "!" if high_risk else "\u2713"
                risk_sub = (
                    "The model estimate is above the 50% decision threshold. "
                    "Please treat this as a screening signal, not a diagnosis."
                    if high_risk else
                    "The model estimate is below the 50% decision threshold. "
                    "Keep up regular check-ups and a healthy routine."
                )
                st.markdown(
                    f"<div class='result-banner {risk_class}'>"
                    f"<div class='result-icon'>{risk_icon}</div>"
                    f"<div><div class='result-title'>{risk_title}</div>"
                    f"<div class='result-sub'>{risk_sub}</div></div></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='prob-card'><div>"
                    f"<div class='prob-label'>Predicted probability of diabetes</div>"
                    f"<div class='prob-value {risk_class}'>{probability:.1%}</div></div>"
                    f"<div class='prob-meta'>Decision threshold<br><b>{threshold:.0%}</b><br>"
                    f"Model<br><b>{cfg['label'].split(' - ')[0]}</b></div></div>"
                    f"<div class='risk-meter'>"
                    f"<div class='risk-marker' style='left:{probability * 100:.1f}%'></div></div>"
                    f"<div class='risk-labels'><span>0% Low</span><span>50% Threshold</span>"
                    f"<span>100% High</span></div>",
                    unsafe_allow_html=True,
                )

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%", "font": {"size": 54, "color": "#07332F"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1,
                                     "tickcolor": "#99C9C2",
                                     "tickfont": {"size": 13, "color": "#52706B"}},
                            "bar": {"color": "#DC2626" if high_risk else "#0F766E",
                                    "thickness": 0.32},
                            "bgcolor": "rgba(0,0,0,0)",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 30], "color": "#CCFBF1"},
                                {"range": [30, 50], "color": "#FEF3C7"},
                                {"range": [50, 75], "color": "#FED7AA"},
                                {"range": [75, 100], "color": "#FECACA"},
                            ],
                            "threshold": {
                                "line": {"color": "#07332F", "width": 4},
                                "thickness": 0.85,
                                "value": threshold * 100,
                            },
                        },
                        title={"text": f"Diabetes probability (decision threshold {threshold:.0%})",
                               "font": {"size": 16, "color": "#52706B"}},
                    )
                )
                gauge.update_layout(height=300, margin=dict(l=24, r=24, t=56, b=8),
                                    paper_bgcolor="rgba(0,0,0,0)",
                                    font={"family": "Inter, sans-serif"})
                st.plotly_chart(gauge, use_container_width=True)

                if imputed:
                    st.info(
                        "Entered as 0 (unknown), so the training-split median was used for: "
                        + ", ".join(imputed)
                        + ". This is the same missing-value handling used in training."
                    )
                st.markdown("**Your inputs against reference ranges**")
                bench = clinical_benchmarks(values)
                rows_html = ""
                for _, row in bench.iterrows():
                    note = str(row["Reference context"]).lower()
                    if any(k in note for k in ["diabetes range", "obese", "stage 2"]):
                        chip, chip_text = "bad", "High"
                    elif any(k in note for k in ["impaired", "overweight", "elevated",
                                                 "underweight", "stage 1"]):
                        chip, chip_text = "watch", "Watch"
                    elif "unknown" in note:
                        chip, chip_text = "info", "Imputed"
                    else:
                        chip, chip_text = "ok", "Normal"
                    rows_html += (
                        f"<tr><td><b>{row['Measurement']}</b></td>"
                        f"<td>{row['Your value']}</td>"
                        f"<td>{row['Reference context']}</td>"
                        f"<td><span class='chip {chip}'>{chip_text}</span></td></tr>"
                    )
                st.markdown(
                    "<table class='ref-table'><tr><th>Measurement</th><th>Your value</th>"
                    "<th>Reference context</th><th>Status</th></tr>"
                    + rows_html + "</table>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Reference ranges are general educational context, not a diagnosis. "
                    "The prediction above comes from the trained ANN model."
                )
                result_payload = {
                    "project": "ANN-06 Diabetes Prediction System",
                    "model": cfg["label"],
                    "inputs": {k: float(v) for k, v in values.items()},
                    "imputed_with_training_median": imputed,
                    "predicted_probability": round(probability, 4),
                    "decision_threshold": threshold,
                    "prediction": "High Risk (Diabetic)" if high_risk else "Low Risk (Non-Diabetic)",
                    "note": "Educational demonstration only - not a medical diagnosis.",
                }
                st.download_button(
                    "Download prediction result (JSON)",
                    data=json.dumps(result_payload, indent=2),
                    file_name="diabetes_prediction_result.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.markdown(
                "<div class='empty-result'><b style='font-size:19px'>Your result will appear here</b>"
                "<div class='step'><div class='num'>1</div>Adjust the eight measurements, "
                "or load a sample patient.</div>"
                "<div class='step'><div class='num'>2</div>Press <b>Predict Diabetes Risk</b>.</div>"
                "<div class='step'><div class='num'>3</div>The trained ANN runs on your values - "
                "nothing is hardcoded.</div></div>",
                unsafe_allow_html=True,
            )

# --------------------------------------------------------------------------- #
# Tab 2 - Performance and comparison
# --------------------------------------------------------------------------- #
with tab_performance:
    st.subheader("Configuration comparison (Task 9)")
    comparison = pd.DataFrame(
        {
            "Item": [
                "Architecture", "Trainable parameters", "Optimizer", "Loss",
                "Dropout", "Batch normalization", "Early stopping", "Class weighting",
                "Ensemble members", "Decision threshold", "Engineered features",
                "Batch size", "Epochs run", "Best epoch (validation loss)",
                "Validation accuracy", "Validation F1",
                "Test accuracy", "Test precision", "Test recall",
                "Test F1-score", "Test ROC-AUC",
            ],
            configs["config_a"]["label"]: [
                configs["config_a"]["architecture"],
                configs["config_a"]["parameters"],
                configs["config_a"]["optimizer"],
                configs["config_a"]["loss"],
                configs["config_a"]["dropout"],
                configs["config_a"]["batch_normalization"],
                configs["config_a"]["early_stopping"],
                configs["config_a"]["class_weight"],
                configs["config_a"].get("ensemble_members", 1),
                configs["config_a"].get("threshold", 0.5),
                "None",
                configs["config_a"]["batch_size"],
                configs["config_a"]["epochs_run"],
                configs["config_a"]["best_epoch_by_val_loss"],
                f"{configs['config_a']['validation']['accuracy']:.4f}",
                f"{configs['config_a']['validation']['f1']:.4f}",
                f"{configs['config_a']['test']['accuracy']:.4f}",
                f"{configs['config_a']['test']['precision']:.4f}",
                f"{configs['config_a']['test']['recall']:.4f}",
                f"{configs['config_a']['test']['f1']:.4f}",
                f"{configs['config_a']['test']['roc_auc']:.4f}",
            ],
            configs["config_b"]["label"]: [
                configs["config_b"]["architecture"],
                configs["config_b"]["parameters"],
                configs["config_b"]["optimizer"],
                configs["config_b"]["loss"],
                configs["config_b"]["dropout"],
                configs["config_b"]["batch_normalization"],
                configs["config_b"]["early_stopping"],
                configs["config_b"]["class_weight"],
                configs["config_b"].get("ensemble_members", 1),
                configs["config_b"].get("threshold", 0.5),
                ", ".join(configs["config_b"].get("engineered_features", [])) or "None",
                configs["config_b"]["batch_size"],
                configs["config_b"]["epochs_run"],
                configs["config_b"]["best_epoch_by_val_loss"],
                f"{configs['config_b']['validation']['accuracy']:.4f}",
                f"{configs['config_b']['validation']['f1']:.4f}",
                f"{configs['config_b']['test']['accuracy']:.4f}",
                f"{configs['config_b']['test']['precision']:.4f}",
                f"{configs['config_b']['test']['recall']:.4f}",
                f"{configs['config_b']['test']['f1']:.4f}",
                f"{configs['config_b']['test']['roc_auc']:.4f}",
            ],
        }
    )
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption(
        f"Model selected for the app default: {config_labels[selected_default]} "
        f"({metrics['selection_rule']})."
    )

    st.subheader(f"Confusion matrix - {cfg['label']} (test set)")
    cm = np.array(cfg["test"]["confusion_matrix"])
    heatmap = go.Figure(
        go.Heatmap(
            z=cm,
            x=["Predicted non-diabetic", "Predicted diabetic"],
            y=["Actual non-diabetic", "Actual diabetic"],
            text=cm,
            texttemplate="%{text}",
            colorscale=[[0, "#E6F4F1"], [0.55, "#2DD4BF"], [1, "#0B4F4A"]],
            showscale=False,
        )
    )
    heatmap.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(heatmap, use_container_width=True)
    tn, fp, fn, tp = cm.ravel()
    st.write(
        f"True negatives **{tn}**, false positives **{fp}**, "
        f"false negatives **{fn}**, true positives **{tp}** "
        f"out of {cm.sum()} test records."
    )

    roc_col, imp_col = st.columns(2)
    with roc_col:
        st.subheader("ROC curve (test set)")
        fig = go.Figure()
        for key in ["config_a", "config_b"]:
            curve = configs[key].get("test_roc_curve", {})
            if curve:
                fig.add_scatter(
                    x=curve["fpr"], y=curve["tpr"], mode="lines",
                    line={"color": "#0F766E" if key == "config_b" else "#64748B", "width": 3},
                    fill="tozeroy" if key == "config_b" else None,
                    fillcolor="rgba(20,184,166,0.14)",
                    name=f"{configs[key]['label'].split(' - ')[0]} "
                         f"(AUC {configs[key]['test']['roc_auc']:.3f})",
                )
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines",
                        line={"dash": "dash", "color": "gray"}, name="Random")
        fig.update_layout(xaxis_title="False positive rate",
                          yaxis_title="True positive rate", height=380)
        st.plotly_chart(fig, use_container_width=True)
    with imp_col:
        st.subheader(f"Feature importance - {cfg['label'].split(' - ')[0]}")
        importance = cfg.get("permutation_importance_validation", {})
        if importance:
            items = sorted(importance.items(), key=lambda kv: kv[1])
            fig = go.Figure(go.Bar(
                x=[v for _, v in items], y=[k for k, _ in items],
                orientation="h", marker_color="#0D9488",
            ))
            fig.update_layout(
                xaxis_title="Validation ROC-AUC drop when shuffled",
                height=380, margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Permutation importance on the validation set: larger drop = "
                "the model relies on that input more."
            )

    st.subheader(f"Training curves - {cfg['label']}")
    history = load_history(config_key)
    loss_col, acc_col = st.columns(2)
    with loss_col:
        fig = go.Figure()
        fig.add_scatter(y=history["loss"], name="Training loss", line={"color": "#0F766E", "width": 3})
        fig.add_scatter(y=history["val_loss"], name="Validation loss", line={"color": "#F59E0B", "width": 3})
        fig.update_layout(title="Loss by epoch", xaxis_title="Epoch",
                          yaxis_title="Binary cross-entropy", height=340)
        st.plotly_chart(fig, use_container_width=True)
    with acc_col:
        fig = go.Figure()
        fig.add_scatter(y=history["accuracy"], name="Training accuracy", line={"color": "#0F766E", "width": 3})
        fig.add_scatter(y=history["val_accuracy"], name="Validation accuracy", line={"color": "#F59E0B", "width": 3})
        fig.update_layout(title="Accuracy by epoch", xaxis_title="Epoch",
                          yaxis_title="Accuracy", height=340)
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 3 - Data and methodology
# --------------------------------------------------------------------------- #
with tab_method:
    st.subheader("Dataset")
    dataset_info = metrics["dataset"]
    st.write(
        f"**{dataset_info['name']}** - {dataset_info['records']} records, "
        f"8 diagnostic features, binary target `Outcome` "
        f"({dataset_info['class_counts']['0']} non-diabetic, "
        f"{dataset_info['class_counts']['1']} diabetic). "
        "Source: Kaggle (UCI Machine Learning Repository origin; National "
        "Institute of Diabetes and Digestive and Kidney Diseases)."
    )
    st.link_button(
        "Open dataset on Kaggle",
        dataset_info["source_url"],
    )

    df = load_dataset()
    filter_cols = st.columns(3)
    age_range = filter_cols[0].slider(
        "Filter by age", int(df["Age"].min()), int(df["Age"].max()),
        (int(df["Age"].min()), int(df["Age"].max())),
    )
    bmi_range = filter_cols[1].slider(
        "Filter by BMI", float(df["BMI"].min()), float(df["BMI"].max()),
        (float(df["BMI"].min()), float(df["BMI"].max())),
    )
    outcome_choice = filter_cols[2].selectbox(
        "Filter by outcome", ["All", "Non-diabetic (0)", "Diabetic (1)"]
    )
    filtered = df[
        df["Age"].between(*age_range) & df["BMI"].between(*bmi_range)
    ]
    if outcome_choice != "All":
        filtered = filtered[filtered["Outcome"] == int(outcome_choice[-2])]
    st.caption(f"Showing {len(filtered)} of {len(df)} records after filters.")
    st.dataframe(filtered.head(20), hide_index=True, use_container_width=True)

    dist_col, summary_col = st.columns(2)
    with dist_col:
        counts = df["Outcome"].value_counts().sort_index()
        fig = go.Figure(
            go.Bar(
                x=["Non-diabetic (0)", "Diabetic (1)"],
                y=counts.values,
                marker_color=["#14B8A6", "#F59E0B"],
                text=counts.values,
                textposition="outside",
            )
        )
        fig.update_layout(title="Class distribution", yaxis_title="Records", height=340)
        st.plotly_chart(fig, use_container_width=True)
    with summary_col:
        st.markdown("**Feature summary (full dataset)**")
        st.dataframe(
            df[FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(2),
            use_container_width=True,
        )

    st.subheader("Preprocessing (no data leakage)")
    prep = metrics["preprocessing"]
    st.markdown(
        f"- **Missing values:** {prep['missing_values']}.\n"
        f"- **Encoding:** {prep['encoding']}.\n"
        f"- **Scaling:** {prep['scaling']} - neural networks train far better "
        "when inputs share a similar scale.\n"
        f"- **Split:** {metrics['split']['strategy']} "
        f"(train {metrics['split']['train']}, validation {metrics['split']['validation']}, "
        f"test {metrics['split']['test']}). Medians and scaler statistics come "
        "from the training split only, and the test split is used once, for "
        "final evaluation."
    )
    zero_counts = dataset_info["zero_as_missing_counts"]
    st.dataframe(
        pd.DataFrame(
            {
                "Feature (0 = missing)": list(zero_counts.keys()),
                "Zero values in 768 records": list(zero_counts.values()),
                "Training-split median used": [
                    round(prep["medians"][k], 3) for k in zero_counts
                ],
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Dataset provenance")
    st.markdown(
        "Training file `dataset/diabetes.csv` was **downloaded from Kaggle** "
        "(Pima Indians Diabetes Database) and verified: 768 rows x 9 columns, "
        "500 non-diabetic / 268 diabetic, SHA-256 "
        "`698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72`. "
        "Its values match the UCI/OpenML original row for row."
    )

    st.subheader("Network architecture")
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#E6F4F1", color="#0D9488"];
            input [label="Input\n8 diagnostic + 3 engineered (Config B)"];
            h1 [label="Dense 64\nReLU + BatchNorm"];
            d1 [label="Dropout 0.30"];
            h2 [label="Dense 32\nReLU"];
            d2 [label="Dropout 0.20"];
            out [label="Dense 1\nSigmoid probability", fillcolor="#FEF3C7"];
            input -> h1 -> d1 -> h2 -> d2 -> out;
        }
        """
    )
    st.caption(
        "Config B diagram. Five copies of this network (different seeds) form "
        "the final ensemble; their probabilities are averaged."
    )
    for key, config in configs.items():
        st.markdown(f"**{config['label']}**")
        st.code(config["architecture"], language="text")
        st.write(
            f"Activation: {config['activation']}. Loss: {config['loss']}. "
            f"Optimizer: {config['optimizer']}. Batch size: {config['batch_size']}."
        )

    st.info(
        "Limitations: a small, single-population dataset (females aged 21+ of "
        "Pima Indian heritage), heavy missingness in Insulin and SkinThickness, "
        "and no external clinical validation. This app is an educational "
        "demonstration of ANN classification, not a diagnostic tool."
    )

st.divider()
st.markdown(
    '<div class="app-footer"><b>ANN-06 Diabetes Prediction System</b> | CSC-342(L) | '
    "AMIR HAMZA (15166) | TensorFlow/Keras ANN + Streamlit | "
    "Educational demonstration only.</div>",
    unsafe_allow_html=True,
)
