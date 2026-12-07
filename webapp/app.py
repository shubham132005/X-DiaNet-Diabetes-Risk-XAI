"""
Streamlit Web Application:
An Explainable Deep Learning Framework for Diabetes Risk Prediction with Cross-Dataset Validation
"""

import glob
import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from model_utils import (
    compute_all_metrics,
    explain_single_instance,
    load_checkpoint_bundle,
    load_cohort_csv,
    predict_bundle_components,
    prepare_d1_full,
    prepare_d2_full,
    project_cdv1_d1_d2,
    project_cdv2_d2_d3,
)
from train_export import export_all_checkpoints

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR = BASE_DIR / "res_metric"
ASSETS_DIR = APP_DIR / "assets"
PROJECT_TITLE = "An Explainable Deep Learning Framework for Diabetes Risk Prediction with Cross-Dataset Validation"

CORE_TAGS = ["D2_DPD100K", "D1_BRFSS2015", "D1_CDV1", "D2_CDV2"]
OPTIONAL_TAGS = ["D3_Hospitals130"]

HIGH_IS_BEST = [
    "Acc (%)", "Prec (%)", "Rec (%)", "Spec (%)", "F1 (%)",
    "ROC-AUC", "MCC", "PR-AUC", "BalAcc (%)", "Kappa", "Sens@90Spec (%)",
]
LOW_IS_BEST = ["ECE", "Brier", "LogLoss"]

st.set_page_config(
    page_title="X-DiaNet | Diabetes Risk & Cross-Dataset XAI",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #142846 0%, #0d7377 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 14px rgba(20, 40, 70, 0.16);
    }
    .hero-banner h2 { margin: 0 0 0.3rem 0; font-size: 1.45rem; color: #ffffff; }
    .hero-banner p { margin: 0; font-size: 0.92rem; opacity: 0.94; }
    .disclaimer-box {
        background-color: #fff8eb;
        border-left: 5px solid #b4690e;
        padding: 0.72rem 1rem;
        border-radius: 6px;
        font-size: 0.87rem;
        color: #3d2c0b;
        margin-bottom: 1rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .risk-low { background-color: #dcfce7; color: #166534; }
    .risk-mod { background-color: #fef3c7; color: #92400e; }
    .risk-high { background-color: #fee2e2; color: #991b1b; }
    .xai-card {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #0d7377;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #0f172a;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero-banner">
      <h2>{PROJECT_TITLE}</h2>
      <p><b>X-DiaNet</b> (Feature-Tokenizer GLU-SE Attention) + Tabular ResNet + XGBoost | Temperature-Scaled Calibration | SHAP &amp; LIME | Galgotias University Capstone (Shubham Sharma &amp; Keshav Kumar Jha; Guide: Pravesh Tanwar)</p>
    </div>
    <div class="disclaimer-box">
      <b>Research Disclaimer:</b> This application is an academic research and explainability prototype. It is <b>not</b> a clinically validated diagnostic tool and must not replace standardized laboratory testing (HbA1c / fasting plasma glucose) or physician judgment.
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_bundle(tag: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_checkpoint_bundle(CKPT_DIR, tag, device=device)


@st.cache_data(show_spinner=False)
def get_cohort_df(cohort_id: str) -> pd.DataFrame:
    return load_cohort_csv(BASE_DIR, cohort_id)


@st.cache_data(show_spinner=False)
def read_bench_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def checkpoints_ready(tags) -> bool:
    return all((CKPT_DIR / f"{t}_meta.joblib").exists() and (CKPT_DIR / f"{t}_xdianet.pt").exists() for t in tags)


def build_checkpoints_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for f in sorted(CKPT_DIR.glob("*")):
            if f.is_file():
                zf.write(f, arcname=f.name)
    buf.seek(0)
    return buf.getvalue()


def build_raw_df_from_values(cohort: str, vals: dict, align_cols=None) -> pd.DataFrame:
    """Construct raw feature DataFrame matching the selected cohort checkpoint schema."""
    if cohort == "D2_DPD100K":
        raw_row = pd.DataFrame([{
            "gender": vals["gender"],
            "age": float(vals["age"]),
            "hypertension": int(vals["htn"]),
            "heart_disease": int(vals["hd"]),
            "smoking_history": vals["smoke"],
            "bmi": float(vals["bmi"]),
            "HbA1c_level": float(vals["hba1c"]),
            "blood_glucose_level": float(vals["glucose"]),
        }])
        raw_df, _ = prepare_d2_full(raw_row, align_cols=align_cols)
        return raw_df
    if cohort == "D1_BRFSS2015":
        raw_row = pd.DataFrame([{
            "HighBP": float(vals["highbp"]),
            "HighChol": float(vals["highchol"]),
            "CholCheck": 1.0,
            "BMI": float(vals["bmi"]),
            "Smoker": float(vals["smoker"]),
            "Stroke": 0.0,
            "HeartDiseaseorAttack": float(vals["hd"]),
            "PhysActivity": float(vals["phys_act"]),
            "Fruits": 1.0,
            "Veggies": 1.0,
            "HvyAlcoholConsump": 0.0,
            "AnyHealthcare": 1.0,
            "NoDocbcCost": 0.0,
            "GenHlth": float(vals["genhlth"]),
            "MentHlth": float(vals["menthlth"]),
            "PhysHlth": float(vals["physhlth"]),
            "DiffWalk": float(vals["diffwalk"]),
            "Sex": float(vals["sex"]),
            "Age": float(vals["age_lvl"]),
            "Education": 4.0,
            "Income": 5.0,
            "Diabetes_binary": 0.0,
        }])
        raw_df, _ = prepare_d1_full(raw_row)
        return raw_df
    if cohort == "D1_CDV1":
        age_yrs = float(vals["age_yrs"])
        bmi = float(vals["bmi"])
        hbp = float(vals["hbp"])
        hd = float(vals["hd"])
        return pd.DataFrame([{
            "Age": age_yrs,
            "BMI": bmi,
            "Sex": float(vals["sex"]),
            "HighBP": hbp,
            "HeartDisease": hd,
            "Smoker": float(vals["smk"]),
            "Age_x_BMI": age_yrs * bmi,
            "Cardio_Burden": hbp + hd,
        }])
    return pd.DataFrame([{
        "Age": float(vals["age_yrs"]),
        "Sex": float(vals["sex"]),
        "HbA1c_band": float(vals["a1c_band"]),
        "Glucose_band": float(vals["glu_band"]),
    }])


def make_sample_csv(cohort: str) -> str:
    """Create a 5-row downloadable sample CSV matching the selected cohort schema."""
    if cohort == "D2_DPD100K":
        df = pd.DataFrame([
            {"gender": "Female", "age": 29.0, "hypertension": 0, "heart_disease": 0, "smoking_history": "never", "bmi": 22.4, "HbA1c_level": 4.9, "blood_glucose_level": 92, "diabetes": 0},
            {"gender": "Male", "age": 49.0, "hypertension": 0, "heart_disease": 0, "smoking_history": "former", "bmi": 29.2, "HbA1c_level": 6.1, "blood_glucose_level": 136, "diabetes": 0},
            {"gender": "Female", "age": 54.0, "hypertension": 1, "heart_disease": 0, "smoking_history": "never", "bmi": 31.5, "HbA1c_level": 6.8, "blood_glucose_level": 160, "diabetes": 1},
            {"gender": "Male", "age": 64.0, "hypertension": 1, "heart_disease": 1, "smoking_history": "current", "bmi": 35.8, "HbA1c_level": 7.9, "blood_glucose_level": 215, "diabetes": 1},
            {"gender": "Female", "age": 41.0, "hypertension": 0, "heart_disease": 0, "smoking_history": "No Info", "bmi": 26.0, "HbA1c_level": 5.6, "blood_glucose_level": 110, "diabetes": 0},
        ])
    elif cohort == "D1_BRFSS2015":
        df = pd.DataFrame([
            {"Diabetes_binary": 0, "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 22, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0, "Age": 3, "Education": 5, "Income": 7},
            {"Diabetes_binary": 0, "HighBP": 1, "HighChol": 0, "CholCheck": 1, "BMI": 28, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3, "MentHlth": 2, "PhysHlth": 3, "DiffWalk": 0, "Sex": 1, "Age": 8, "Education": 4, "Income": 5},
            {"Diabetes_binary": 1, "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 34, "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 4, "MentHlth": 5, "PhysHlth": 12, "DiffWalk": 1, "Sex": 1, "Age": 11, "Education": 3, "Income": 4},
            {"Diabetes_binary": 1, "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 38, "Smoker": 1, "Stroke": 1, "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 1, "Veggies": 0, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 5, "MentHlth": 10, "PhysHlth": 20, "DiffWalk": 1, "Sex": 0, "Age": 12, "Education": 3, "Income": 3},
            {"Diabetes_binary": 0, "HighBP": 0, "HighChol": 1, "CholCheck": 1, "BMI": 25, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 2, "MentHlth": 1, "PhysHlth": 1, "DiffWalk": 0, "Sex": 0, "Age": 5, "Education": 6, "Income": 8},
        ])
    elif cohort == "D1_CDV1":
        df = pd.DataFrame([
            {"Age": 29.0, "BMI": 22.5, "Sex": 0.0, "HighBP": 0.0, "HeartDisease": 0.0, "Smoker": 0.0, "Age_x_BMI": 652.5, "Cardio_Burden": 0.0, "target": 0},
            {"Age": 52.0, "BMI": 29.5, "Sex": 1.0, "HighBP": 1.0, "HeartDisease": 0.0, "Smoker": 0.0, "Age_x_BMI": 1534.0, "Cardio_Burden": 1.0, "target": 0},
            {"Age": 61.0, "BMI": 33.2, "Sex": 0.0, "HighBP": 1.0, "HeartDisease": 1.0, "Smoker": 0.0, "Age_x_BMI": 2025.2, "Cardio_Burden": 2.0, "target": 1},
            {"Age": 68.0, "BMI": 35.0, "Sex": 1.0, "HighBP": 1.0, "HeartDisease": 1.0, "Smoker": 1.0, "Age_x_BMI": 2380.0, "Cardio_Burden": 2.0, "target": 1},
            {"Age": 40.0, "BMI": 24.8, "Sex": 0.0, "HighBP": 0.0, "HeartDisease": 0.0, "Smoker": 0.0, "Age_x_BMI": 992.0, "Cardio_Burden": 0.0, "target": 0},
        ])
    else:
        df = pd.DataFrame([
            {"Age": 32.0, "Sex": 0.0, "HbA1c_band": 0.0, "Glucose_band": 0.0, "target": 0},
            {"Age": 55.0, "Sex": 1.0, "HbA1c_band": 1.0, "Glucose_band": 1.0, "target": 0},
            {"Age": 66.0, "Sex": 0.0, "HbA1c_band": 2.0, "Glucose_band": 1.0, "target": 1},
            {"Age": 71.0, "Sex": 1.0, "HbA1c_band": 2.0, "Glucose_band": 2.0, "target": 1},
            {"Age": 45.0, "Sex": 1.0, "HbA1c_band": 0.0, "Glucose_band": 1.0, "target": 0},
        ])
    return df.to_csv(index=False)


def human_figure_title(filename: str) -> str:
    """Convert raw res_metric PNG filename into a clean academic caption."""
    stem = Path(filename).stem
    replacements = {
        "roc_": "ROC Curve — ",
        "pr_": "Precision-Recall Curve — ",
        "calibration_": "Reliability Calibration — ",
        "cm_": "Confusion Matrix — ",
        "shap_beeswarm_": "Global SHAP Summary — ",
        "shap_waterfall_": "Local SHAP Waterfall — ",
        "lime_local_": "Local LIME Surrogate — ",
        "fig_cross_dataset_comparison": "Cross-Dataset vs Within-Dataset ROC-AUC & ECE Comparison",
        "D1_BRFSS2015": "D1 (CDC BRFSS 2015)",
        "D2_DPD100K": "D2 (DPD-100K EHR)",
        "D3_Hospitals130": "D3 (130-US Hospitals)",
        "CDV1A_D1_to_D2": "CDV-1A (D1 → D2 Transfer)",
        "CDV1B_D2_to_D1": "CDV-1B (D2 → D1 Transfer)",
        "CDV2A_D2_to_D3": "CDV-2A (D2 → D3 Transfer)",
        "D1_CDV1": "D1 CDV-1 Source",
        "D2_CDV1": "D2 CDV-1 Source",
    }
    title = stem
    for k, v in replacements.items():
        title = title.replace(k, v)
    return f"{title} ({filename})"


def style_metrics_df(df: pd.DataFrame):
    """Highlight best metric values cleanly without altering non-numeric columns."""
    hi_cols = [c for c in HIGH_IS_BEST if c in df.columns]
    lo_cols = [c for c in LOW_IS_BEST if c in df.columns]
    num_fmt = {}
    for c in df.columns:
        if c in ["ROC-AUC", "MCC", "ECE", "PR-AUC", "Brier", "LogLoss", "Kappa"]:
            num_fmt[c] = "{:.4f}"
        elif "(%)" in c:
            num_fmt[c] = "{:.2f}"
    styler = df.style.format(num_fmt, na_rep="—")
    if hi_cols:
        styler = styler.highlight_max(subset=hi_cols, props="background-color: #0f766e; color: #ffffff; font-weight: 600;")
    if lo_cols:
        styler = styler.highlight_min(subset=lo_cols, props="background-color: #1d4ed8; color: #ffffff; font-weight: 600;")
    return styler


def set_preset_state(preset_dict: dict):
    """Apply preset dictionary values directly to Streamlit session_state keys."""
    for k, v in preset_dict.items():
        st.session_state[k] = v


# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Model & Evaluation Controls")
    selected_cohort = st.selectbox(
        "Active Model / Manifold",
        options=[
            ("D2_DPD100K", "D2: DPD-100K (Clinical Labs + EHR)"),
            ("D1_BRFSS2015", "D1: CDC BRFSS 2015 (Population Survey)"),
            ("D1_CDV1", "CDV-1 Manifold (D1 Survey -> D2 EHR)"),
            ("D2_CDV2", "CDV-2 Manifold (D2 EHR -> D3 Lab Risk)"),
        ],
        format_func=lambda x: x[1],
    )[0]

    threshold = st.slider("Classification Threshold (τ)", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

    has_core = checkpoints_ready(CORE_TAGS)
    has_d3 = checkpoints_ready(OPTIONAL_TAGS)
    if has_core:
        status_note = "All 4 Core Checkpoints Loaded" + (" + D3" if has_d3 else " (D3 optional)")
        st.success(status_note)
        if st.button("Prepare Checkpoints Backup Zip"):
            st.session_state["ckpt_zip_ready"] = build_checkpoints_zip_bytes()
        if st.session_state.get("ckpt_zip_ready") is not None:
            st.download_button(
                "Download checkpoints_backup.zip",
                data=st.session_state["ckpt_zip_ready"],
                file_name="checkpoints_backup.zip",
                mime="application/zip",
            )
    else:
        st.warning("Core checkpoints not yet exported in `checkpoints/`.")
        if st.button("Train & Export Checkpoints from D1/D2/D3 Zips", type="primary"):
            status_box = st.empty()
            with st.spinner("Training X-DiaNet, TabularResNet & XGBoost checkpoints..."):
                export_all_checkpoints(BASE_DIR, progress_cb=lambda msg: status_box.info(msg))
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    st.markdown(
        """
        **Cohort Overview**
        - **D1:** CDC BRFSS 2015 (`253,680 × 22`)
        - **D2:** DPD-100K EHR (`100,000 × 9`)
        - **D3:** 130-US Hospitals (`101,766 × 50`)
        """
    )
    st.caption("Mandatory 8 Metrics: Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC, MCC, Expected Calibration Error (ECE).")


tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live Patient Risk & XAI",
    "2. Batch & Cross-Dataset Evaluator",
    "3. Verified Benchmarks & 300-DPI Gallery",
    "4. Architecture & 8-Metric Formulas",
])


# ==================== TAB 1: LIVE SINGLE-PATIENT PREDICTOR + XAI ====================
with tab1:
    st.subheader("Single-Patient Risk Prediction, Calibration & Real-Time XAI")
    if not checkpoints_ready([selected_cohort]):
        st.info("Export checkpoints via the sidebar (or copy `checkpoints/` into the workspace) to run live inference.")
    else:
        bundle = get_bundle(selected_cohort)

        if selected_cohort == "D2_DPD100K":
            defaults = {
                "d2_age": 54.0, "d2_gender": "Female", "d2_bmi": 31.5, "d2_hba1c": 6.8,
                "d2_glucose": 160.0, "d2_htn": 0, "d2_hd": 0, "d2_smoke": "never",
            }
            for k, v in defaults.items():
                st.session_state.setdefault(k, v)

            p1, p2, p3 = st.columns(3)
            p1.button("Preset: Low-Risk Control", on_click=set_preset_state, args=({
                "d2_age": 29.0, "d2_gender": "Female", "d2_bmi": 22.4, "d2_hba1c": 4.9,
                "d2_glucose": 92.0, "d2_htn": 0, "d2_hd": 0, "d2_smoke": "never",
            },))
            p2.button("Preset: Borderline Prediabetic", on_click=set_preset_state, args=({
                "d2_age": 49.0, "d2_gender": "Male", "d2_bmi": 29.2, "d2_hba1c": 6.1,
                "d2_glucose": 136.0, "d2_htn": 0, "d2_hd": 0, "d2_smoke": "former",
            },))
            p3.button("Preset: High-Risk Cardiometabolic", on_click=set_preset_state, args=({
                "d2_age": 64.0, "d2_gender": "Male", "d2_bmi": 35.8, "d2_hba1c": 7.9,
                "d2_glucose": 215.0, "d2_htn": 1, "d2_hd": 1, "d2_smoke": "current",
            },))

            c1, c2, c3, c4 = st.columns(4)
            age = c1.number_input("Age (years)", min_value=1.0, max_value=100.0, step=1.0, key="d2_age")
            gender = c2.selectbox("Gender", ["Female", "Male", "Other"], key="d2_gender")
            bmi = c3.number_input("BMI (kg/m²)", min_value=10.0, max_value=70.0, step=0.1, key="d2_bmi")
            hba1c = c4.number_input("HbA1c Level (%)", min_value=3.5, max_value=15.0, step=0.1, key="d2_hba1c")

            c5, c6, c7, c8 = st.columns(4)
            glucose = c5.number_input("Blood Glucose (mg/dL)", min_value=50.0, max_value=400.0, step=1.0, key="d2_glucose")
            htn = c6.selectbox("Hypertension", [0, 1], format_func=lambda v: "Yes" if v else "No", key="d2_htn")
            hd = c7.selectbox("Heart Disease", [0, 1], format_func=lambda v: "Yes" if v else "No", key="d2_hd")
            smoke = c8.selectbox("Smoking History", ["never", "former", "current", "ever", "not current", "No Info"], key="d2_smoke")

            current_vals = {
                "age": age, "gender": gender, "bmi": bmi, "hba1c": hba1c,
                "glucose": glucose, "htn": htn, "hd": hd, "smoke": smoke,
            }

        elif selected_cohort == "D1_BRFSS2015":
            defaults = {
                "d1_age": 9, "d1_sex": 0, "d1_bmi": 32.0, "d1_gen": 4,
                "d1_bp": True, "d1_chol": True, "d1_hd": False, "d1_walk": False,
                "d1_act": False, "d1_smk": False, "d1_phys": 5, "d1_ment": 2,
            }
            for k, v in defaults.items():
                st.session_state.setdefault(k, v)

            p1, p2, p3 = st.columns(3)
            p1.button("Preset: Low-Risk Control", on_click=set_preset_state, args=({
                "d1_age": 3, "d1_sex": 0, "d1_bmi": 22.0, "d1_gen": 1,
                "d1_bp": False, "d1_chol": False, "d1_hd": False, "d1_walk": False,
                "d1_act": True, "d1_smk": False, "d1_phys": 0, "d1_ment": 0,
            },))
            p2.button("Preset: Borderline Survey Profile", on_click=set_preset_state, args=({
                "d1_age": 8, "d1_sex": 1, "d1_bmi": 29.0, "d1_gen": 3,
                "d1_bp": True, "d1_chol": False, "d1_hd": False, "d1_walk": False,
                "d1_act": True, "d1_smk": False, "d1_phys": 3, "d1_ment": 2,
            },))
            p3.button("Preset: High-Risk Multi-Morbidity", on_click=set_preset_state, args=({
                "d1_age": 11, "d1_sex": 1, "d1_bmi": 36.5, "d1_gen": 5,
                "d1_bp": True, "d1_chol": True, "d1_hd": True, "d1_walk": True,
                "d1_act": False, "d1_smk": True, "d1_phys": 18, "d1_ment": 10,
            },))

            c1, c2, c3, c4 = st.columns(4)
            age_lvl = c1.slider("CDC Age Bracket (1: 18-24 ... 13: 80+)", 1, 13, key="d1_age")
            sex = c2.selectbox("Sex", [0, 1], format_func=lambda v: "Male" if v else "Female", key="d1_sex")
            bmi = c3.number_input("BMI (kg/m²)", 12.0, 70.0, step=0.5, key="d1_bmi")
            genhlth = c4.slider("General Health (1=Excellent ... 5=Poor)", 1, 5, key="d1_gen")

            c5, c6, c7, c8 = st.columns(4)
            highbp = c5.checkbox("High Blood Pressure", key="d1_bp")
            highchol = c6.checkbox("High Cholesterol", key="d1_chol")
            hd = c7.checkbox("Heart Disease / Attack", key="d1_hd")
            diffwalk = c8.checkbox("Difficulty Walking", key="d1_walk")

            c9, c10, c11, c12 = st.columns(4)
            phys_act = c9.checkbox("Physical Activity (30d)", key="d1_act")
            smoker = c10.checkbox("Smoker (100+ cigarettes)", key="d1_smk")
            physhlth = c11.slider("Poor Physical Health Days (30d)", 0, 30, key="d1_phys")
            menthlth = c12.slider("Poor Mental Health Days (30d)", 0, 30, key="d1_ment")

            current_vals = {
                "age_lvl": age_lvl, "sex": sex, "bmi": bmi, "genhlth": genhlth,
                "highbp": highbp, "highchol": highchol, "hd": hd, "diffwalk": diffwalk,
                "phys_act": phys_act, "smoker": smoker, "physhlth": physhlth, "menthlth": menthlth,
            }

        elif selected_cohort == "D1_CDV1":
            defaults = {
                "cdv1_age": 58.0, "cdv1_bmi": 31.0, "cdv1_sex": 0.0,
                "cdv1_hbp": True, "cdv1_hd": False, "cdv1_smk": False,
            }
            for k, v in defaults.items():
                st.session_state.setdefault(k, v)

            p1, p2, p3 = st.columns(3)
            p1.button("Preset: Low-Risk Control", on_click=set_preset_state, args=({
                "cdv1_age": 29.0, "cdv1_bmi": 22.5, "cdv1_sex": 0.0,
                "cdv1_hbp": False, "cdv1_hd": False, "cdv1_smk": False,
            },))
            p2.button("Preset: Borderline Cardiometabolic", on_click=set_preset_state, args=({
                "cdv1_age": 52.0, "cdv1_bmi": 29.5, "cdv1_sex": 1.0,
                "cdv1_hbp": True, "cdv1_hd": False, "cdv1_smk": False,
            },))
            p3.button("Preset: High-Risk Transfer Case", on_click=set_preset_state, args=({
                "cdv1_age": 68.0, "cdv1_bmi": 35.0, "cdv1_sex": 1.0,
                "cdv1_hbp": True, "cdv1_hd": True, "cdv1_smk": True,
            },))

            c1, c2, c3 = st.columns(3)
            age_yrs = c1.number_input("Age (years)", 18.0, 95.0, step=1.0, key="cdv1_age")
            bmi = c2.number_input("BMI (kg/m²)", 12.0, 70.0, step=0.5, key="cdv1_bmi")
            sex = c3.selectbox("Sex", [0.0, 1.0], format_func=lambda v: "Male" if v == 1.0 else "Female", key="cdv1_sex")

            c4, c5, c6 = st.columns(3)
            hbp = c4.checkbox("Hypertension / High BP", key="cdv1_hbp")
            hd = c5.checkbox("Heart Disease", key="cdv1_hd")
            smk = c6.checkbox("Smoking History", key="cdv1_smk")

            current_vals = {"age_yrs": age_yrs, "bmi": bmi, "sex": sex, "hbp": hbp, "hd": hd, "smk": smk}

        else:  # D2_CDV2
            defaults = {"cdv2_age": 62.0, "cdv2_sex": 0.0, "cdv2_a1c": 1.0, "cdv2_glu": 1.0}
            for k, v in defaults.items():
                st.session_state.setdefault(k, v)

            p1, p2, p3 = st.columns(3)
            p1.button("Preset: Low-Risk Glycemic", on_click=set_preset_state, args=({
                "cdv2_age": 32.0, "cdv2_sex": 0.0, "cdv2_a1c": 0.0, "cdv2_glu": 0.0,
            },))
            p2.button("Preset: Borderline Lab Profile", on_click=set_preset_state, args=({
                "cdv2_age": 55.0, "cdv2_sex": 1.0, "cdv2_a1c": 1.0, "cdv2_glu": 1.0,
            },))
            p3.button("Preset: High-Risk Hyperglycemic", on_click=set_preset_state, args=({
                "cdv2_age": 71.0, "cdv2_sex": 1.0, "cdv2_a1c": 2.0, "cdv2_glu": 2.0,
            },))

            c1, c2, c3, c4 = st.columns(4)
            age_yrs = c1.number_input("Age (years)", 18.0, 95.0, step=1.0, key="cdv2_age")
            sex = c2.selectbox("Sex", [0.0, 1.0], format_func=lambda v: "Male" if v == 1.0 else "Female", key="cdv2_sex")
            a1c_band = c3.selectbox(
                "HbA1c Band", [0.0, 1.0, 2.0],
                format_func=lambda v: {0.0: "Normal (<6.5%)", 1.0: "Borderline (6.5-7.9%)", 2.0: "High (>=8.0%)"}[v],
                key="cdv2_a1c",
            )
            glu_band = c4.selectbox(
                "Glucose Band", [0.0, 1.0, 2.0],
                format_func=lambda v: {0.0: "Normal (<140)", 1.0: "Elevated (140-199)", 2.0: "High (>=200)"}[v],
                key="cdv2_glu",
            )

            current_vals = {"age_yrs": age_yrs, "sex": sex, "a1c_band": a1c_band, "glu_band": glu_band}

        raw_df = build_raw_df_from_values(selected_cohort, current_vals, align_cols=bundle["raw_cols"])

        if st.button("Predict Calibrated Risk & Generate SHAP + LIME Explanations", type="primary"):
            X_scaled = bundle["prep"].transform(raw_df)
            preds = predict_bundle_components(bundle, X_scaled)
            with st.spinner("Computing real-time SHAP and LIME feature attributions..."):
                exp = explain_single_instance(bundle, X_scaled)
            pred_id = st.session_state.get("pred_counter", 0) + 1
            st.session_state["pred_counter"] = pred_id
            st.session_state["last_prediction"] = {
                "id": pred_id,
                "cohort": selected_cohort,
                "vals": current_vals.copy(),
                "preds": {k: float(v[0]) for k, v in preds.items()},
                "exp": exp,
                "T": float(bundle["T"]),
            }

        saved = st.session_state.get("last_prediction")
        if saved and saved["cohort"] == selected_cohort:
            preds = saved["preds"]
            exp = saved["exp"]
            T_val = saved["T"]
            p_cal = preds["Hybrid + T-Scale"]
            p_raw = preds["Hybrid (Uncalibrated)"]
            cal_shift = (p_cal - p_raw) * 100.0

            if p_cal >= threshold:
                badge_cls, risk_label = "risk-high", "Elevated Risk (Actionable Screening)"
            elif p_cal >= 0.25:
                badge_cls, risk_label = "risk-mod", "Moderate Borderline Risk"
            else:
                badge_cls, risk_label = "risk-low", "Low Risk"

            st.markdown(f'<span class="risk-badge {badge_cls}">{risk_label}</span>', unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Calibrated Risk (p_cal)", f"{p_cal * 100:.2f}%", delta=f"T={T_val:.2f} (Δ={cal_shift:+.2f}%)")
            m2.metric("Raw Hybrid (p_raw)", f"{p_raw * 100:.2f}%", delta="Positive (1)" if p_cal >= threshold else "Negative (0)")
            m3.metric("X-DiaNet Prob", f"{preds['X-DiaNet'] * 100:.2f}%")
            m4.metric("XGBoost / ResNet", f"{preds['XGBoost'] * 100:.1f}% / {preds['Tabular ResNet'] * 100:.1f}%")

            # Model probability agreement strip
            fig_bar, ax_b = plt.subplots(figsize=(9.5, 2.2), dpi=130)
            m_names = ["XGBoost", "Tabular ResNet", "X-DiaNet", "Hybrid (Uncalibrated)", "Hybrid + T-Scale"]
            m_vals = [preds[m] * 100.0 for m in m_names]
            bar_cols = ["#64748b", "#3b82f6", "#0d9488", "#f59e0b", "#142846"]
            bars = ax_b.barh(m_names, m_vals, color=bar_cols, height=0.58)
            ax_b.axvline(threshold * 100.0, color="#dc2626", linestyle="--", lw=1.4, label=f"Decision τ = {threshold * 100:.0f}%")
            ax_b.set_xlim(0, 108)
            ax_b.set_xlabel("Predicted Probability (%)")
            ax_b.set_title("Model Disagreement & Temperature-Scaling Calibration Check", fontsize=10)
            for bar, val in zip(bars, m_vals):
                ax_b.text(min(val + 1.5, 100), bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
            ax_b.legend(loc="lower right", fontsize=8)
            ax_b.grid(axis="x", alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

            # Plain-English SHAP summary + Report Download
            df_shap_all = pd.DataFrame({"Feature": exp["feature_names"], "SHAP": exp["shap_values"]})
            top_pos = df_shap_all[df_shap_all["SHAP"] > 0].sort_values("SHAP", ascending=False).head(3)
            top_neg = df_shap_all[df_shap_all["SHAP"] < 0].sort_values("SHAP", ascending=True).head(3)
            pos_txt = ", ".join(f"{r.Feature} ({r.SHAP:+.3f})" for r in top_pos.itertuples()) or "None significant"
            neg_txt = ", ".join(f"{r.Feature} ({r.SHAP:+.3f})" for r in top_neg.itertuples()) or "None significant"

            st.markdown(
                f"""
                <div class="xai-card">
                  <b>Clinical XAI Summary:</b> Starting from cohort baseline <code>{exp['base_value']:.3f}</code>,
                  <b>Hybrid + T-Scale</b> yields calibrated risk <b>{p_cal * 100:.2f}%</b> (vs raw <code>{p_raw * 100:.2f}%</code>).<br>
                  &bull; <b>Top Risk-Increasing Drivers:</b> {pos_txt}<br>
                  &bull; <b>Top Protective Drivers:</b> {neg_txt}
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_l, col_r = st.columns(2)
            with col_l:
                df_shap = df_shap_all.assign(Abs=lambda d: d["SHAP"].abs()).sort_values("Abs", ascending=False).head(8).iloc[::-1]
                fig_s, ax_s = plt.subplots(figsize=(6.2, 4.2), dpi=140)
                colors = ["#b91c1c" if v > 0 else "#1d4ed8" for v in df_shap["SHAP"]]
                ax_s.barh(df_shap["Feature"], df_shap["SHAP"], color=colors)
                ax_s.axvline(0, color="#334155", lw=1)
                ax_s.set_title(f"Local SHAP Contributions (Base={exp['base_value']:.3f} → Pred={p_cal:.3f})")
                ax_s.set_xlabel("SHAP Value (Impact on Calibrated Probability)")
                plt.tight_layout()
                st.pyplot(fig_s)
                plt.close(fig_s)

            with col_r:
                lime_df = pd.DataFrame(exp["lime_list"], columns=["Condition", "Weight"]).iloc[::-1]
                fig_lm, ax_lm = plt.subplots(figsize=(6.2, 4.2), dpi=140)
                colors_l = ["#047857" if v > 0 else "#dc2626" for v in lime_df["Weight"]]
                ax_lm.barh(lime_df["Condition"], lime_df["Weight"], color=colors_l)
                ax_lm.axvline(0, color="#334155", lw=1)
                ax_lm.set_title("Local LIME Surrogate Feature Rules")
                ax_lm.set_xlabel("Local Linear Weight")
                plt.tight_layout()
                st.pyplot(fig_lm)
                plt.close(fig_lm)

            # Interactive What-If Counterfactual Simulator
            with st.expander("Interactive 'What-If' Modifiable Risk Simulator (Real-Time Counterfactual)", expanded=True):
                st.caption("Adjust modifiable clinical or lifestyle indicators below to see how calibrated risk shifts instantaneously:")
                sim_vals = saved["vals"].copy()
                sk = f"sim_{saved.get('id', 0)}_{selected_cohort}"
                if selected_cohort == "D2_DPD100K":
                    w1, w2, w3, w4 = st.columns(4)
                    sim_vals["bmi"] = w1.slider("Target BMI (kg/m²)", 10.0, 70.0, float(np.clip(sim_vals["bmi"], 10.0, 70.0)), 0.5, key=f"{sk}_bmi")
                    sim_vals["hba1c"] = w2.slider("Target HbA1c (%)", 3.5, 15.0, float(np.clip(sim_vals["hba1c"], 3.5, 15.0)), 0.1, key=f"{sk}_a1c")
                    sim_vals["glucose"] = w3.slider("Target Glucose (mg/dL)", 50.0, 400.0, float(np.clip(sim_vals["glucose"], 50.0, 400.0)), 5.0, key=f"{sk}_glu")
                    sim_vals["smoke"] = w4.selectbox(
                        "Target Smoking Status",
                        ["never", "former", "current", "ever", "not current", "No Info"],
                        index=["never", "former", "current", "ever", "not current", "No Info"].index(sim_vals["smoke"]),
                        key=f"{sk}_smk",
                    )
                elif selected_cohort == "D1_BRFSS2015":
                    w1, w2, w3, w4 = st.columns(4)
                    sim_vals["bmi"] = w1.slider("Target BMI (kg/m²)", 12.0, 70.0, float(np.clip(sim_vals["bmi"], 12.0, 70.0)), 0.5, key=f"{sk}_bmi")
                    sim_vals["genhlth"] = w2.slider("Target General Health (1=Best..5)", 1, 5, int(np.clip(sim_vals["genhlth"], 1, 5)), key=f"{sk}_gen")
                    sim_vals["highbp"] = w3.checkbox("High BP Managed (Off=Controlled)", value=bool(sim_vals["highbp"]), key=f"{sk}_bp")
                    sim_vals["phys_act"] = w4.checkbox("Regular Physical Activity", value=bool(sim_vals["phys_act"]), key=f"{sk}_act")
                elif selected_cohort == "D1_CDV1":
                    w1, w2, w3 = st.columns(3)
                    sim_vals["bmi"] = w1.slider("Target BMI (kg/m²)", 12.0, 70.0, float(np.clip(sim_vals["bmi"], 12.0, 70.0)), 0.5, key=f"{sk}_bmi")
                    sim_vals["hbp"] = w2.checkbox("High BP Present", value=bool(sim_vals["hbp"]), key=f"{sk}_bp")
                    sim_vals["smk"] = w3.checkbox("Active Smoking", value=bool(sim_vals["smk"]), key=f"{sk}_smk")
                else:
                    w1, w2 = st.columns(2)
                    sim_vals["a1c_band"] = w1.selectbox(
                        "Target HbA1c Band", [0.0, 1.0, 2.0],
                        index=[0.0, 1.0, 2.0].index(float(sim_vals["a1c_band"])),
                        format_func=lambda v: {0.0: "Normal (<6.5%)", 1.0: "Borderline (6.5-7.9%)", 2.0: "High (>=8.0%)"}[v],
                        key=f"{sk}_a1c",
                    )
                    sim_vals["glu_band"] = w2.selectbox(
                        "Target Glucose Band", [0.0, 1.0, 2.0],
                        index=[0.0, 1.0, 2.0].index(float(sim_vals["glu_band"])),
                        format_func=lambda v: {0.0: "Normal (<140)", 1.0: "Elevated (140-199)", 2.0: "High (>=200)"}[v],
                        key=f"{sk}_glu",
                    )

                sim_df = build_raw_df_from_values(selected_cohort, sim_vals, align_cols=bundle["raw_cols"])
                sim_preds = predict_bundle_components(bundle, bundle["prep"].transform(sim_df))
                p_sim = float(sim_preds["Hybrid + T-Scale"][0])
                delta_sim = (p_sim - p_cal) * 100.0

                s1, s2, s3 = st.columns(3)
                s1.metric("Original Calibrated Risk", f"{p_cal * 100:.2f}%")
                s2.metric("Simulated Counterfactual Risk", f"{p_sim * 100:.2f}%", delta=f"{delta_sim:+.2f}% pts", delta_color="inverse")
                s3.metric(
                    "Threshold Crossing",
                    "Drops Below τ" if (p_cal >= threshold > p_sim) else ("Crosses Above τ" if (p_cal < threshold <= p_sim) else "Unchanged Tier"),
                )

            report_lines = [
                PROJECT_TITLE,
                "=" * 72,
                f"Active Model / Cohort : {selected_cohort}",
                f"Threshold (tau)       : {threshold:.2f}",
                f"Temperature (T)       : {T_val:.4f}",
                f"Calibrated Risk p_cal : {p_cal * 100:.2f}% ({risk_label})",
                f"Raw Hybrid p_raw      : {p_raw * 100:.2f}%",
                f"Component Probs       : X-DiaNet={preds['X-DiaNet']*100:.2f}%, ResNet={preds['Tabular ResNet']*100:.2f}%, XGBoost={preds['XGBoost']*100:.2f}%",
                "",
                "Input Parameters:",
                *[f"  - {k}: {v}" for k, v in saved["vals"].items()],
                "",
                f"Top Risk-Increasing SHAP Drivers : {pos_txt}",
                f"Top Protective SHAP Drivers      : {neg_txt}",
                "",
                "Disclaimer: Academic prototype only; not for clinical diagnosis.",
            ]
            st.download_button(
                "Download Patient XAI Audit Report (.txt)",
                data="\n".join(report_lines),
                file_name=f"xai_patient_report_{selected_cohort}.txt",
                mime="text/plain",
            )


# ==================== TAB 2: BATCH & CROSS-DATASET EVALUATOR ====================
with tab2:
    st.subheader("Live 8-Metric Evaluation & Cross-Dataset Validation Runner")
    if not checkpoints_ready(["D1_CDV1", "D2_DPD100K", "D2_CDV2"]):
        st.info("Export checkpoints first via the sidebar button to run live batch & cross-dataset evaluations.")
    else:
        eval_mode = st.radio(
            "Evaluation Mode",
            [
                "Cross-Dataset CDV-1A: Train D1 (BRFSS) → Evaluate D2 (DPD-100K)",
                "Cross-Dataset CDV-2A: Train D2 (DPD-100K) → Evaluate D3 (130-US Hospitals Lab)",
                "Within-Dataset Test Sample: D2 (DPD-100K)",
                "Upload Custom CSV (Matching Active Model Schema)",
            ],
        )

        uploaded_csv = None
        if eval_mode.startswith("Upload"):
            col_up1, col_up2 = st.columns([3, 1])
            with col_up1:
                uploaded_csv = st.file_uploader(f"Upload CSV file matching `{selected_cohort}` schema", type=["csv"])
            with col_up2:
                st.write("")
                st.download_button(
                    f"Download {selected_cohort} Sample CSV",
                    data=make_sample_csv(selected_cohort),
                    file_name=f"sample_{selected_cohort}.csv",
                    mime="text/csv",
                )

        if st.button("Run Live 8-Metric Audit", type="primary"):
            with st.spinner("Running inference and computing all 8 metrics + extended diagnostics..."):
                if eval_mode.startswith("Cross-Dataset CDV-1A"):
                    b = get_bundle("D1_CDV1")
                    df_tgt = get_cohort_df("D2")
                    X_df, y_true = project_cdv1_d1_d2(df_tgt, "D2")
                elif eval_mode.startswith("Cross-Dataset CDV-2A"):
                    b = get_bundle("D2_CDV2")
                    df_tgt = get_cohort_df("D3")
                    X_df, y_true = project_cdv2_d2_d3(df_tgt, "D3")
                elif eval_mode.startswith("Within-Dataset"):
                    b = get_bundle("D2_DPD100K")
                    df_tgt = get_cohort_df("D2")
                    X_df, y_true = prepare_d2_full(df_tgt, align_cols=b["raw_cols"])
                    X_df = X_df.iloc[-15000:]
                    y_true = y_true[-15000:]
                else:
                    if uploaded_csv is None:
                        st.error("Please upload a CSV file first.")
                        st.stop()
                    b = get_bundle(selected_cohort)
                    df_u = pd.read_csv(uploaded_csv)
                    target_candidates = [c for c in ["diabetes", "Diabetes_binary", "Outcome", "target"] if c in df_u.columns]
                    has_target = len(target_candidates) > 0
                    if selected_cohort == "D2_DPD100K" and "HbA1c_level" in df_u.columns:
                        X_df, y_parsed = prepare_d2_full(df_u, align_cols=b["raw_cols"])
                        y_true = y_parsed if "diabetes" in df_u.columns else (df_u[target_candidates[0]].values if has_target else None)
                    elif selected_cohort == "D1_BRFSS2015" and "HighBP" in df_u.columns:
                        X_df, y_parsed = prepare_d1_full(df_u if "Diabetes_binary" in df_u.columns else df_u.assign(Diabetes_binary=0))
                        y_true = y_parsed if "Diabetes_binary" in df_u.columns else (df_u[target_candidates[0]].values if has_target else None)
                    else:
                        y_true = df_u[target_candidates[0]].values if has_target else None
                        X_df = df_u.drop(columns=target_candidates)

                X_sc = b["prep"].transform(X_df)
                comp = predict_bundle_components(b, X_sc)

                if y_true is not None and len(np.unique(y_true)) > 1:
                    rows = []
                    for mname, probs in comp.items():
                        m = compute_all_metrics(y_true, probs, threshold=threshold)
                        m["Model"] = mname
                        rows.append(m)
                    df_m = pd.DataFrame(rows).set_index("Model")
                    st.dataframe(style_metrics_df(df_m), use_container_width=True)
                    st.download_button(
                        "Download 8-Metric Audit CSV",
                        data=df_m.to_csv(),
                        file_name="live_audit_metrics.csv",
                        mime="text/csv",
                    )

                    r1c1, r1c2 = st.columns(2)
                    with r1c1:
                        fig_roc, ax = plt.subplots(figsize=(5.5, 4.0), dpi=140)
                        for mname, p in comp.items():
                            fpr, tpr, _ = roc_curve(y_true, p)
                            ax.plot(fpr, tpr, lw=1.8, label=mname)
                        ax.plot([0, 1], [0, 1], "k--", lw=1)
                        ax.set_title("ROC Curves")
                        ax.set_xlabel("False Positive Rate")
                        ax.set_ylabel("True Positive Rate")
                        ax.legend(fontsize=7.5)
                        ax.grid(alpha=0.3)
                        plt.tight_layout()
                        st.pyplot(fig_roc)
                        plt.close(fig_roc)

                    with r1c2:
                        fig_pr, ax = plt.subplots(figsize=(5.5, 4.0), dpi=140)
                        for mname, p in comp.items():
                            prec_arr, rec_arr, _ = precision_recall_curve(y_true, p)
                            ax.plot(rec_arr, prec_arr, lw=1.8, label=mname)
                        ax.set_title("Precision-Recall Curves")
                        ax.set_xlabel("Recall")
                        ax.set_ylabel("Precision")
                        ax.legend(fontsize=7.5)
                        ax.grid(alpha=0.3)
                        plt.tight_layout()
                        st.pyplot(fig_pr)
                        plt.close(fig_pr)

                    r2c1, r2c2 = st.columns(2)
                    with r2c1:
                        fig_cal, ax = plt.subplots(figsize=(5.5, 4.0), dpi=140)
                        ax.plot([0, 1], [0, 1], "k--", label="Ideal")
                        for mname in ["XGBoost", "X-DiaNet", "Hybrid (Uncalibrated)", "Hybrid + T-Scale"]:
                            pt, pp = calibration_curve(y_true, comp[mname], n_bins=10)
                            ax.plot(pp, pt, "s-", lw=1.6, label=mname)
                        ax.set_title("Reliability Calibration")
                        ax.set_xlabel("Mean Predicted Confidence")
                        ax.set_ylabel("Empirical Positive Rate")
                        ax.legend(fontsize=7.5)
                        ax.grid(alpha=0.3)
                        plt.tight_layout()
                        st.pyplot(fig_cal)
                        plt.close(fig_cal)

                    with r2c2:
                        best_row = df_m.loc["Hybrid + T-Scale"]
                        cm_arr = np.array([[int(best_row["TN"]), int(best_row["FP"])], [int(best_row["FN"]), int(best_row["TP"])]])
                        fig_cm, ax = plt.subplots(figsize=(5.0, 4.0), dpi=140)
                        sns.heatmap(
                            cm_arr, annot=True, fmt="d", cmap="Blues",
                            xticklabels=["Neg (0)", "Pos (1)"], yticklabels=["Neg (0)", "Pos (1)"], ax=ax,
                        )
                        ax.set_title(f"Hybrid + T-Scale Confusion Matrix (τ={threshold:.2f})")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        plt.tight_layout()
                        st.pyplot(fig_cm)
                        plt.close(fig_cm)

                    # Threshold sensitivity sweep for Hybrid + T-Scale
                    taus = np.linspace(0.10, 0.90, 17)
                    sweep = [compute_all_metrics(y_true, comp["Hybrid + T-Scale"], threshold=float(t)) for t in taus]
                    fig_sw, ax_sw = plt.subplots(figsize=(10.0, 3.0), dpi=130)
                    ax_sw.plot(taus, [s["Rec (%)"] for s in sweep], "o-", label="Recall (%)", lw=1.8)
                    ax_sw.plot(taus, [s["Prec (%)"] for s in sweep], "s-", label="Precision (%)", lw=1.8)
                    ax_sw.plot(taus, [s["F1 (%)"] for s in sweep], "^-", label="F1-Score (%)", lw=1.8)
                    ax_sw.plot(taus, [s["Spec (%)"] for s in sweep], "d--", label="Specificity (%)", lw=1.5)
                    ax_sw.axvline(threshold, color="#dc2626", linestyle="--", lw=1.3, label=f"Active τ={threshold:.2f}")
                    ax_sw.set_title("Decision Threshold (τ) Trade-off Sweep — Hybrid Ensemble + Temperature Scaling")
                    ax_sw.set_xlabel("Classification Threshold (τ)")
                    ax_sw.set_ylabel("Metric (%)")
                    ax_sw.legend(ncol=5, fontsize=8, loc="lower center")
                    ax_sw.grid(alpha=0.25)
                    plt.tight_layout()
                    st.pyplot(fig_sw)
                    plt.close(fig_sw)
                else:
                    out_df = X_df.copy()
                    out_df["p_calibrated"] = comp["Hybrid + T-Scale"]
                    out_df["p_raw_hybrid"] = comp["Hybrid (Uncalibrated)"]
                    out_df["pred_label"] = (comp["Hybrid + T-Scale"] >= threshold).astype(int)
                    st.info("Single-class or unlabeled batch detected — showing calibrated risk scores.")
                    st.dataframe(out_df.head(50), use_container_width=True)
                    st.download_button(
                        "Download Predictions CSV",
                        out_df.to_csv(index=False),
                        file_name="diabetes_risk_predictions.csv",
                        mime="text/csv",
                    )


# ==================== TAB 3: VERIFIED BENCHMARKS & 300-DPI GALLERY ====================
with tab3:
    st.subheader("Verified Experimental Tables & 300-DPI Publication Figures (`res_metric/`)")
    csv_files = sorted(glob.glob(str(RES_DIR / "*.csv")))
    if not csv_files:
        st.info("No CSV files found in `res_metric/`.")
    else:
        chosen_csv = st.selectbox("Select Benchmark CSV", csv_files, format_func=lambda p: Path(p).name)
        df_bench = read_bench_csv(chosen_csv)
        name_col = "Model" if "Model" in df_bench.columns else ("Transfer Experiment" if "Transfer Experiment" in df_bench.columns else df_bench.columns[0])

        c_k1, c_k2, c_k3 = st.columns(3)
        if "ROC-AUC" in df_bench.columns:
            best_auc_row = df_bench.loc[df_bench["ROC-AUC"].idxmax()]
            c_k1.metric("Peak ROC-AUC", f"{best_auc_row['ROC-AUC']:.4f}", delta=str(best_auc_row[name_col]))
        if "ECE" in df_bench.columns:
            best_ece_row = df_bench.loc[df_bench["ECE"].idxmin()]
            c_k2.metric("Lowest Calibration Error (ECE)", f"{best_ece_row['ECE']:.4f}", delta=str(best_ece_row[name_col]))
        if "F1 (%)" in df_bench.columns:
            best_f1_row = df_bench.loc[df_bench["F1 (%)"].idxmax()]
            c_k3.metric("Peak F1-Score", f"{best_f1_row['F1 (%)']:.2f}%", delta=str(best_f1_row[name_col]))

        st.dataframe(style_metrics_df(df_bench), use_container_width=True)

    st.divider()
    png_files = sorted(glob.glob(str(RES_DIR / "*.png")))
    if png_files:
        cat = st.selectbox(
            "Filter Figure Category (lazy-loaded for fast browsing)",
            ["Comparison", "ROC", "PR", "Calibration", "Confusion Matrix", "SHAP", "LIME", "All (39 Figures)"],
        )
        filtered = []
        for p in png_files:
            n = Path(p).name.lower()
            if cat.startswith("All"):
                filtered.append(p)
            elif cat == "Comparison" and "comparison" in n:
                filtered.append(p)
            elif cat == "ROC" and n.startswith("roc_"):
                filtered.append(p)
            elif cat == "PR" and n.startswith("pr_"):
                filtered.append(p)
            elif cat == "Calibration" and n.startswith("calibration_"):
                filtered.append(p)
            elif cat == "Confusion Matrix" and n.startswith("cm_"):
                filtered.append(p)
            elif cat == "SHAP" and n.startswith("shap_"):
                filtered.append(p)
            elif cat == "LIME" and n.startswith("lime_"):
                filtered.append(p)

        cols = st.columns(2)
        for idx, p in enumerate(filtered):
            with cols[idx % 2]:
                st.image(p, caption=human_figure_title(Path(p).name), use_container_width=True)


# ==================== TAB 4: ARCHITECTURE & 8 METRICS FORMULATION ====================
with tab4:
    st.subheader("X-DiaNet Architecture, Cross-Dataset Validation & Section 4.8 Metric Formulas")

    st.markdown(
        """
        - **X-DiaNet Core:** Continuous per-feature linear tokenization + `[CLS]` token → Gated Linear Unit (GLU) residual block with Squeeze-and-Excitation (SE) channel attention → 2-layer Multi-Head Self-Attention → Focal-Weighted BCE loss.
        - **Hybrid Ensemble & Calibration:** Convex logit fusion of `X-DiaNet`, `Tabular ResNet`, and `XGBoost`, calibrated via validation-set Temperature Scaling:
          $$\\hat{p}_{\\text{cal}} = \\sigma\\left(\\frac{w_1 z_{\\text{X-DiaNet}} + w_2 z_{\\text{ResNet}} + w_3 z_{\\text{XGB}}}{T}\\right)$$
        - **All Eight Mandatory Metrics:**
          1. **Accuracy** $= \\frac{TP+TN}{TP+TN+FP+FN}$
          2. **Precision** $= \\frac{TP}{TP+FP}$
          3. **Recall / Sensitivity** $= \\frac{TP}{TP+FN}$
          4. **Specificity** $= \\frac{TN}{TN+FP}$
          5. **F1-Score** $= \\frac{2 \\cdot \\text{Precision} \\cdot \\text{Recall}}{\\text{Precision} + \\text{Recall}}$
          6. **ROC-AUC** $= \\int_0^1 \\text{TPR}(\\text{FPR})\\,d(\\text{FPR})$
          7. **MCC** $= \\frac{TP\\cdot TN - FP\\cdot FN}{\\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$
          8. **ECE** $= \\sum_{m=1}^{M} \\frac{|B_m|}{N}|\\text{acc}(B_m) - \\text{conf}(B_m)|$
        """
    )

    diag_specs = [
        ("fig_1_methodology_flowchart.png", "Figure 1: End-to-End Methodology Flowchart"),
        ("fig_2_system_architecture.png", "Figure 2: System & Hybrid Ensemble Architecture"),
        ("fig_3_preprocessing_pipeline.png", "Figure 3: Leak-Free Clinical Preprocessing Pipeline"),
        ("fig_4_xdianet_architecture.png", "Figure 4: X-DiaNet Tokenization & GLU-SE Attention Architecture"),
        ("fig_5_xai_workflow.png", "Figure 5: Dual SHAP + LIME Explainability Workflow"),
        ("fig_6_cross_dataset_validation.png", "Figure 6: Cross-Dataset Validation Protocols (CDV-1 & CDV-2)"),
    ]
    available_diags = [(ASSETS_DIR / fn, cap) for fn, cap in diag_specs if (ASSETS_DIR / fn).exists()]
    if available_diags:
        st.divider()
        if st.checkbox("Show Conceptual Architecture & Workflow Diagrams (6 Figures)", value=False):
            d_cols = st.columns(2)
            for i, (fpath, cap) in enumerate(available_diags):
                with d_cols[i % 2]:
                    st.image(str(fpath), caption=cap, use_container_width=True)
