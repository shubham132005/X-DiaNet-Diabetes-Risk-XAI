"""
Core ML/DL models, preprocessing, 8-metric evaluation, Temperature Scaling,
and SHAP/LIME explainability helpers for:
'An Explainable Deep Learning Framework for Diabetes Risk Prediction with Cross-Dataset Validation'.
"""

import os
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

SEED = 42

BRFSS_AGE_MIDPOINTS = {
    1: 21.0, 2: 27.0, 3: 32.0, 4: 37.0, 5: 42.0, 6: 47.0, 7: 52.0,
    8: 57.0, 9: 62.0, 10: 67.0, 11: 72.0, 12: 77.0, 13: 82.0,
}

HOSP_AGE_MIDPOINTS = {
    "[0-10)": 5.0, "[10-20)": 15.0, "[20-30)": 25.0, "[30-40)": 35.0,
    "[40-50)": 45.0, "[50-60)": 55.0, "[60-70)": 65.0, "[70-80)": 75.0,
    "[80-90)": 85.0, "[90-100)": 95.0,
}


def map_icd9_group(code) -> str:
    """Group ICD-9 primary diagnosis codes following Strack et al. (2014)."""
    if pd.isna(code) or str(code) == "?":
        return "Missing"
    s = str(code)
    if s.startswith(("E", "V")):
        return "Other"
    try:
        num = float(s)
    except ValueError:
        return "Other"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 250 <= num < 251:
        return "Diabetes"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def prepare_d1_full(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Prepare D1 (CDC BRFSS 2015) full feature matrix and binary target."""
    d = df.drop_duplicates().copy().reset_index(drop=True)
    y = d["Diabetes_binary"].values.astype(np.float32)
    X = d.drop(columns=["Diabetes_binary"]).copy()
    X["Age_yrs"] = X["Age"].map(BRFSS_AGE_MIDPOINTS).astype(float)
    X["BMI_x_Age"] = X["BMI"] * X["Age_yrs"]
    X["Cardio_Burden"] = X["HighBP"] + X["HeartDiseaseorAttack"] + X["Stroke"]
    X["Phys_Ment_Days"] = X["PhysHlth"] + X["MentHlth"]
    return X, y


def prepare_d2_full(df: pd.DataFrame, align_cols: Optional[List[str]] = None) -> Tuple[pd.DataFrame, np.ndarray]:
    """Prepare D2 (DPD-100K) full feature matrix and binary target."""
    d = df.drop_duplicates().copy().reset_index(drop=True)
    y = d["diabetes"].values.astype(np.float32) if "diabetes" in d.columns else np.zeros(len(d), dtype=np.float32)
    X = d.drop(columns=["diabetes"]) if "diabetes" in d.columns else d.copy()
    X["Glu_per_BMI"] = X["blood_glucose_level"] / np.clip(X["bmi"], 10.0, None)
    X["Age_x_BMI"] = X["age"] * X["bmi"]
    X["HbA1c_x_Glu"] = X["HbA1c_level"] * X["blood_glucose_level"]
    X["Cardio_Burden"] = X["hypertension"] + X["heart_disease"]
    X = pd.get_dummies(X, columns=["gender", "smoking_history"], drop_first=False, dtype=float)
    if align_cols is not None:
        X = X.reindex(columns=align_cols, fill_value=0.0)
    return X, y


def prepare_d3_full(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Prepare D3 (UCI Diabetes 130-US Hospitals) following Strack et al. (2014)."""
    d = df.copy()
    d = d[~d["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    d = d.drop_duplicates(subset=["patient_nbr"], keep="first").reset_index(drop=True)
    y = (d["readmitted"] == "<30").astype(np.float32).values

    drop_cols = ["encounter_id", "patient_nbr", "weight", "payer_code", "readmitted", "examide", "citoglipton"]
    X = d.drop(columns=[c for c in drop_cols if c in d.columns]).replace("?", np.nan)
    X["age_yrs"] = X["age"].map(HOSP_AGE_MIDPOINTS).fillna(65.0)
    X = X.drop(columns=["age"])
    X["diag1_grp"] = X["diag_1"].apply(map_icd9_group)
    X = X.drop(columns=["diag_1", "diag_2", "diag_3"])

    X["A1C_measured"] = (X["A1Cresult"] != "None").astype(float)
    X["Glu_measured"] = (X["max_glu_serum"] != "None").astype(float)
    X["A1C_ord"] = X["A1Cresult"].map({"None": 0, "Norm": 1, ">7": 2, ">8": 3}).fillna(0)
    X["Glu_ord"] = X["max_glu_serum"].map({"None": 0, "Norm": 1, ">200": 2, ">300": 3}).fillna(0)
    X = X.drop(columns=["A1Cresult", "max_glu_serum"])

    med_cols = [c for c in X.columns if c in [
        "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
        "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
        "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
        "insulin", "glyburide-metformin", "glipizide-metformin",
        "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
    ]]
    X["n_med_changes"] = (X[med_cols].isin(["Up", "Down"])).sum(axis=1).astype(float)
    X["n_med_active"] = (X[med_cols] != "No").sum(axis=1).astype(float)
    X = X.drop(columns=med_cols)

    X["race"] = X["race"].fillna("Missing")
    X["medical_specialty"] = X["medical_specialty"].fillna("Missing")
    top_specs = X["medical_specialty"].value_counts().nlargest(12).index
    X["medical_specialty"] = np.where(X["medical_specialty"].isin(top_specs), X["medical_specialty"], "Other")

    cat_cols = ["race", "gender", "medical_specialty", "diag1_grp", "change", "diabetesMed"]
    X = pd.get_dummies(X, columns=[c for c in cat_cols if c in X.columns], drop_first=False, dtype=float)
    return X, y


def project_cdv1_d1_d2(df: pd.DataFrame, cohort: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Project D1 or D2 onto the 6-feature Demographic-Cardiometabolic CDV-1 manifold."""
    d = df.drop_duplicates().copy().reset_index(drop=True)
    if cohort == "D1":
        out = pd.DataFrame({
            "Age": d["Age"].map(BRFSS_AGE_MIDPOINTS).astype(float),
            "BMI": d["BMI"].astype(float),
            "Sex": d["Sex"].astype(float),
            "HighBP": d["HighBP"].astype(float),
            "HeartDisease": d["HeartDiseaseorAttack"].astype(float),
            "Smoker": d["Smoker"].astype(float),
        })
        y = d["Diabetes_binary"].values.astype(np.float32) if "Diabetes_binary" in d.columns else np.zeros(len(d), dtype=np.float32)
    else:
        smoke_map = {"never": 0.0, "current": 1.0, "former": 1.0, "ever": 1.0, "not current": 1.0, "No Info": np.nan}
        out = pd.DataFrame({
            "Age": d["age"].astype(float),
            "BMI": d["bmi"].astype(float),
            "Sex": (d["gender"] == "Male").astype(float),
            "HighBP": d["hypertension"].astype(float),
            "HeartDisease": d["heart_disease"].astype(float),
            "Smoker": d["smoking_history"].map(smoke_map).astype(float),
        })
        y = d["diabetes"].values.astype(np.float32) if "diabetes" in d.columns else np.zeros(len(d), dtype=np.float32)
    out["Age_x_BMI"] = out["Age"] * out["BMI"]
    out["Cardio_Burden"] = out["HighBP"] + out["HeartDisease"]
    return out, y


def project_cdv2_d2_d3(df: pd.DataFrame, cohort: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """Project D2 or D3 onto the Glycemic-Demographic CDV-2 manifold."""
    if cohort == "D2":
        d = df.drop_duplicates().copy().reset_index(drop=True)
        out = pd.DataFrame({
            "Age": d["age"].astype(float),
            "Sex": (d["gender"] == "Male").astype(float),
            "HbA1c_band": np.where(d["HbA1c_level"] < 6.5, 0.0, np.where(d["HbA1c_level"] < 8.0, 1.0, 2.0)),
            "Glucose_band": np.where(d["blood_glucose_level"] < 140, 0.0, np.where(d["blood_glucose_level"] < 200, 1.0, 2.0)),
        })
        y = d["diabetes"].values.astype(np.float32)
    else:
        d = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])].drop_duplicates("patient_nbr").copy()
        d = d[(d["A1Cresult"] != "None") | (d["max_glu_serum"] != "None")].reset_index(drop=True)
        a1c_map = {"None": np.nan, "Norm": 0.0, ">7": 1.0, ">8": 2.0}
        glu_map = {"None": np.nan, "Norm": 0.0, ">200": 2.0, ">300": 2.0}
        out = pd.DataFrame({
            "Age": d["age"].map(HOSP_AGE_MIDPOINTS).astype(float),
            "Sex": (d["gender"] == "Male").astype(float),
            "HbA1c_band": d["A1Cresult"].map(a1c_map).astype(float),
            "Glucose_band": d["max_glu_serum"].map(glu_map).astype(float),
        })
        y = ((d["readmitted"] == "<30") | (d["A1Cresult"] == ">8") | (d["max_glu_serum"].isin([">200", ">300"]))).astype(np.float32).values
    return out, y


class ClinicalPreprocessor:
    """Train-isolated clinical preprocessor supporting median/KNN imputation and RobustScaler."""

    def __init__(self, max_smote_rows: int = 40000):
        self.max_smote_rows = max_smote_rows
        self.imputer = None
        self.scaler = RobustScaler()
        self.feature_names_: Optional[List[str]] = None
        self.miss_cols_: List[str] = []

    def _add_missing_flags(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        X = X.copy()
        if fit:
            self.miss_cols_ = [c for c in X.columns if X[c].isna().any()]
        for c in self.miss_cols_:
            X[f"miss_{c}"] = X[c].isna().astype(np.float32)
        return X

    def fit_transform(self, X_train: pd.DataFrame, y_train: Optional[np.ndarray] = None, apply_smote: bool = False):
        from imblearn.over_sampling import SMOTE

        X_flagged = self._add_missing_flags(X_train, fit=True)
        self.feature_names_ = X_flagged.columns.tolist()
        if len(X_flagged) <= 10000:
            self.imputer = KNNImputer(n_neighbors=5)
        else:
            self.imputer = SimpleImputer(strategy="median")
        X_imp = self.imputer.fit_transform(X_flagged)
        X_sc = self.scaler.fit_transform(X_imp).astype(np.float32)
        if apply_smote and y_train is not None:
            if len(X_sc) > self.max_smote_rows:
                X_sub, _, y_sub, _ = train_test_split(
                    X_sc, y_train, train_size=self.max_smote_rows, stratify=y_train, random_state=SEED
                )
            else:
                X_sub, y_sub = X_sc, y_train
            sm = SMOTE(k_neighbors=5, random_state=SEED)
            X_res, y_res = sm.fit_resample(X_sub, y_sub)
            return X_res.astype(np.float32), np.asarray(y_res, dtype=np.float32)
        return X_sc, (None if y_train is None else np.asarray(y_train, dtype=np.float32))

    def transform(self, X_eval: pd.DataFrame) -> np.ndarray:
        X_flagged = self._add_missing_flags(X_eval, fit=False)
        X_aligned = X_flagged.reindex(columns=self.feature_names_, fill_value=0.0)
        return self.scaler.transform(self.imputer.transform(X_aligned)).astype(np.float32)


class FocalWeightedBCELoss(nn.Module):
    """Convex combination of Focal Loss and class-weighted Binary Cross-Entropy."""

    def __init__(self, pos_weight: float = 1.0, gamma: float = 2.0, alpha: float = 0.5):
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight], dtype=torch.float32)
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        pw = self.pos_weight.to(logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = ((1.0 - pt) ** self.gamma) * bce
        return torch.mean(self.alpha * focal + (1.0 - self.alpha) * bce)


class TabularResNet(nn.Module):
    """Residual MLP baseline for tabular data."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.block1 = nn.Sequential(
            nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Sequential(nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h).squeeze(-1)


class GatedResidualSEBlock(nn.Module):
    """Gated Linear Unit residual block with Squeeze-and-Excitation channel recalibration."""

    def __init__(self, d_token: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(d_token)
        self.fc_u = nn.Linear(d_token, d_token)
        self.fc_v = nn.Linear(d_token, d_token)
        self.drop = nn.Dropout(dropout)
        bottleneck = max(8, d_token // 4)
        self.se = nn.Sequential(
            nn.Linear(d_token, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, d_token), nn.Sigmoid(),
        )

    def forward(self, h):
        hn = self.norm(h)
        glu = F.gelu(self.fc_u(hn)) * torch.sigmoid(self.fc_v(hn))
        glu = self.drop(glu)
        se_weights = self.se(glu.mean(dim=1, keepdim=True))
        return h + glu * se_weights


class XDiaNet(nn.Module):
    """Proposed Feature-Tokenizer + GLU-SE Residual + Multi-Head Self-Attention Network."""

    def __init__(self, in_dim: int, d_token: int = 32, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.w = nn.Parameter(torch.randn(in_dim, d_token) * 0.02)
        self.b = nn.Parameter(torch.zeros(in_dim, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.grn_se = GatedResidualSEBlock(d_token, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, d_token // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token // 2, 1),
        )

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.w.unsqueeze(0) + self.b.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        h = torch.cat([cls, tokens], dim=1)
        h = self.grn_se(h)
        h = self.transformer(h)
        return self.head(h[:, 0, :]).squeeze(-1)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over M confidence bins."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        mask = (y_prob > bins[i]) & (y_prob <= bins[i + 1]) if i > 0 else (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5, n_bins: int = 10) -> Dict:
    """Evaluate all 8 mandatory institutional metrics plus extended clinical metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
    spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    mcc = matthews_corrcoef(y_true, y_pred)
    ece = compute_ece(y_true, y_prob, n_bins=n_bins)

    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100.0
    brier = brier_score_loss(y_true, y_prob)
    lloss = log_loss(y_true, y_prob, labels=[0, 1])
    kappa = cohen_kappa_score(y_true, y_pred)
    if len(np.unique(y_true)) > 1:
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        idx_90 = np.where((1.0 - fpr_arr) >= 0.90)[0]
        sens_at_90spec = float(np.max(tpr_arr[idx_90]) * 100.0) if len(idx_90) > 0 else 0.0
    else:
        sens_at_90spec = float("nan")

    return {
        "Acc (%)": round(acc, 2),
        "Prec (%)": round(prec, 2),
        "Rec (%)": round(rec, 2),
        "Spec (%)": round(spec, 2),
        "F1 (%)": round(f1, 2),
        "ROC-AUC": round(auc, 4) if not np.isnan(auc) else None,
        "MCC": round(mcc, 4),
        "ECE": round(ece, 4),
        "PR-AUC": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "BalAcc (%)": round(bal_acc, 2),
        "Brier": round(brier, 4),
        "LogLoss": round(lloss, 4),
        "Kappa": round(kappa, 4),
        "Sens@90Spec (%)": round(sens_at_90spec, 2) if not np.isnan(sens_at_90spec) else None,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_cohort_csv(base_dir: Path, cohort_id: str) -> pd.DataFrame:
    """Read D1, D2, or D3 directly from extracted data/ or zip archives in base_dir."""
    mapping = {
        "D1": ("D1.zip", "diabetes_binary_health_indicators_BRFSS2015.csv"),
        "D2": ("D2.zip", "diabetes_prediction_dataset.csv"),
        "D3": ("D3.zip", "diabetic_data.csv"),
    }
    zip_name, csv_name = mapping[cohort_id]
    extracted_path = base_dir / "data" / cohort_id / csv_name
    if extracted_path.exists():
        return pd.read_csv(extracted_path)
    zip_path = base_dir / zip_name
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(csv_name) as f:
                return pd.read_csv(f)
    raise FileNotFoundError(f"Could not find {extracted_path} or {zip_path}.")


def load_checkpoint_bundle(ckpt_dir: Path, tag: str, device: torch.device = torch.device("cpu")) -> Dict:
    """Load saved PyTorch weights, XGBoost model, preprocessor, ensemble weights, and Temperature T."""
    meta = joblib.load(ckpt_dir / f"{tag}_meta.joblib")
    in_dim = meta["in_dim"]

    resnet = TabularResNet(in_dim=in_dim).to(device)
    resnet.load_state_dict(torch.load(ckpt_dir / f"{tag}_resnet.pt", map_location=device))
    resnet.eval()

    xdianet = XDiaNet(in_dim=in_dim, d_token=meta.get("d_token", 32), n_heads=4, n_layers=2).to(device)
    xdianet.load_state_dict(torch.load(ckpt_dir / f"{tag}_xdianet.pt", map_location=device))
    xdianet.eval()

    return {
        "prep": meta["prep"],
        "xgb": meta["xgb"],
        "resnet": resnet,
        "xdianet": xdianet,
        "w": meta["w"],
        "T": meta["T"],
        "bg_sample": meta.get("bg_sample"),
        "raw_cols": meta.get("raw_cols"),
    }


@torch.no_grad()
def predict_bundle_components(bundle: Dict, X_scaled: np.ndarray, batch_size: int = 2048) -> Dict[str, np.ndarray]:
    """Return component probabilities and calibrated Hybrid Ensemble probability."""
    X_scaled = np.asarray(X_scaled, dtype=np.float32)
    p_xgb = bundle["xgb"].predict_proba(X_scaled)[:, 1]
    z_xgb = prob_to_logit(p_xgb)

    res_logits, xd_logits = [], []
    device = next(bundle["xdianet"].parameters()).device
    for i in range(0, len(X_scaled), batch_size):
        xb = torch.tensor(X_scaled[i:i + batch_size], dtype=torch.float32, device=device)
        res_logits.append(bundle["resnet"](xb).cpu().numpy())
        xd_logits.append(bundle["xdianet"](xb).cpu().numpy())
    z_res = np.concatenate(res_logits)
    z_xd = np.concatenate(xd_logits)

    w, T = bundle["w"], bundle["T"]
    z_ens = w[0] * z_xd + w[1] * z_res + w[2] * z_xgb
    return {
        "XGBoost": p_xgb,
        "Tabular ResNet": 1.0 / (1.0 + np.exp(-z_res)),
        "X-DiaNet": 1.0 / (1.0 + np.exp(-z_xd)),
        "Hybrid (Uncalibrated)": 1.0 / (1.0 + np.exp(-z_ens)),
        "Hybrid + T-Scale": 1.0 / (1.0 + np.exp(-z_ens / T)),
    }


def explain_single_instance(
    bundle: Dict,
    x_row_scaled: np.ndarray,
    nsamples: int = 56,
    bg_size: int = 8,
    lime_samples: int = 200,
):
    """Compute local SHAP attributions and LIME weights for a single standardized sample (1, d)."""
    feat_names = bundle["prep"].feature_names_
    bg = bundle["bg_sample"]
    if bg is None:
        bg = np.zeros((1, len(feat_names)), dtype=np.float32)

    def _prob_fn(X_np):
        return predict_bundle_components(bundle, X_np)["Hybrid + T-Scale"]

    explainer = shap.KernelExplainer(_prob_fn, bg[:min(bg_size, len(bg))])
    shap_vals = explainer.shap_values(x_row_scaled, nsamples=nsamples, silent=True)[0]
    base_val = float(explainer.expected_value)

    lime_data = bg if len(bg) >= 50 else np.vstack([bg] * 20)
    k_top = min(8, len(feat_names))
    if HAS_LIME:
        lime_exp = LimeTabularExplainer(
            training_data=lime_data,
            feature_names=feat_names,
            class_names=["Low Risk (0)", "Elevated Risk (1)"],
            mode="classification",
            random_state=SEED,
        )

        def _lime_prob(X_np):
            p1 = _prob_fn(X_np)
            return np.column_stack([1.0 - p1, p1])

        exp_lime = lime_exp.explain_instance(
            x_row_scaled[0], _lime_prob, num_features=k_top, num_samples=lime_samples
        )
        lime_list = exp_lime.as_list()
    else:
        # Pure scikit-learn local weighted linear surrogate fallback (avoids scikit-image build on newer Python)
        rng = np.random.RandomState(SEED)
        stds = np.maximum(np.std(lime_data, axis=0), 0.15)
        pert = x_row_scaled[0] + rng.normal(0.0, 1.0, size=(lime_samples, len(feat_names))) * stds
        pert[0] = x_row_scaled[0]
        probs_p = _prob_fn(pert.astype(np.float32))
        dists = np.linalg.norm((pert - x_row_scaled[0]) / stds, axis=1)
        weights = np.exp(-(dists ** 2) / (0.75 * len(feat_names)))
        surrogate = Ridge(alpha=1.0).fit(pert, probs_p, sample_weight=weights)
        coefs = surrogate.coef_
        top_idx = np.argsort(np.abs(coefs))[::-1][:k_top]
        lime_list = [(f"{feat_names[i]} (z={x_row_scaled[0, i]:.2f})", float(coefs[i])) for i in top_idx]

    return {
        "feature_names": feat_names,
        "shap_values": shap_vals,
        "base_value": base_val,
        "lime_list": lime_list,
    }
