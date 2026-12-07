# An Explainable Deep Learning Framework for Diabetes Risk Prediction with Cross-Dataset Validation

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-X--DiaNet-ee4c2c?logo=pytorch)
![XGBoost](https://img.shields.io/badge/XGBoost-Hybrid%20Ensemble-0f766e)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?logo=streamlit)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME%20%2B%20What--If-7c3aed)

An end-to-end **interpretable, probability-calibrated deep tabular learning framework (`X-DiaNet`)** and interactive **Streamlit clinical decision-support prototype** evaluated across **three large-scale public health & hospital cohorts (455,446 total records)** with strict leak-free preprocessing, post-hoc **Temperature Scaling**, **SHAP + LIME** explanations, and **two zero-shot Cross-Dataset Validation (`CDV-1` & `CDV-2`)** transfer protocols.

> **Academic Attribution:** BT0544 Capstone Project — School of Computer Science and Engineering, **Galgotias University**  
> **Authors:** Shubham Sharma & Keshav Kumar Jha | **Project Guide:** Pravesh Tanwar

---

## Key Engineering & Research Highlights

1. **X-DiaNet Architecture:** Continuous per-feature linear tokenization + `[CLS]` token → **Gated Linear Unit (GLU)** residual block with **Squeeze-and-Excitation (SE)** channel attention → 2-layer Multi-Head Self-Attention → Focal-Weighted BCE loss.
2. **Calibrated Hybrid Logit-Fusion Ensemble:** Learns convex logit weights over `X-DiaNet`, `Tabular ResNet`, and `XGBoost`, followed by NLL-optimized **Temperature Scaling ($T$)** to drive down Expected Calibration Error (ECE).
3. **True Zero-Shot Cross-Dataset Validation (`CDV-1` & `CDV-2`):** Evaluates external generalization across distinct clinical populations without target-domain fine-tuning:
   - **CDV-1 (`D1 ↔ D2`):** Demographic–Cardiometabolic shared manifold between CDC BRFSS survey (`D1`) and EHR records (`D2`).
   - **CDV-2 (`D2 ↔ D3`):** Glycemic–Demographic transfer between EHR labs (`D2`) and 130-US Hospital encounters (`D3`).
4. **Interactive Web Application (`webapp/app.py`):**
   - **Tab 1:** Live single-patient calibrated risk prediction, raw vs. temperature-scaled calibration comparison, one-click clinical presets, real-time **SHAP & LIME** charts, **What-If Counterfactual Simulator**, and downloadable patient XAI report.
   - **Tab 2:** Live 8-metric batch & cross-dataset evaluator (`CDV-1A`, `CDV-2A`, custom CSV upload with schema template download, ROC, PR, Calibration, Confusion Matrix, and Decision Threshold `τ` sweep).
   - **Tab 3 & Tab 4:** Verified 8-metric benchmark tables, 300-DPI figure gallery, and architecture/formula reference.

![X-DiaNet Architecture](webapp/assets/fig_4_xdianet_architecture.png)

---

## Verified Benchmark Results (All 8 Mandatory Metrics)

### Within-Dataset Test Performance (Calibrated Hybrid Ensemble vs. Baselines)

| Cohort | Records | Key Model | Acc (%) | Prec (%) | Rec (%) | Spec (%) | F1 (%) | ROC-AUC | MCC | ECE (Post-$T$) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1: CDC BRFSS 2015** | 253,680 | Hybrid Ensemble + T-Scale ($T=0.57$) | 82.05 | 42.64 | 50.35 | 87.77 | 46.18 | **0.8176** | **0.3567** | **0.0852** *(from 0.1367)* |
| **D2: DPD-100K EHR** | 100,000 | Hybrid Ensemble + T-Scale ($T=0.51$) | 95.18 | 69.75 | 80.11 | 96.64 | 74.57 | **0.9763** | 0.7213 | **0.0343** *(from 0.0573)* |
| **D2: DPD-100K EHR** | 100,000 | X-DiaNet (Standalone Proposed DL) | 87.30 | 40.44 | **93.08** | 86.74 | 56.38 | 0.9748 | 0.5627 | 0.1058 |
| **D3: 130-US Hospitals** | 101,766 | Hybrid Ensemble + T-Scale ($T=0.60$) | 91.00 | 41.67 | 0.53 | 99.93 | 1.05 | 0.6332 | 0.0387 | **0.0110** *(from 0.1035)* |

### Zero-Shot Cross-Dataset Generalization (`CDV-1` & `CDV-2`)

| Transfer Protocol | Model | Acc (%) | Rec (%) | Spec (%) | F1 (%) | ROC-AUC | PR-AUC | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CDV-1A (`D1 → D2`)** | XGBoost (Tree Baseline) | 29.15 | 96.13 | 22.67 | 19.32 | 0.6461 | 0.1257 | 0.1309 |
| **CDV-1A (`D1 → D2`)** | **X-DiaNet (Proposed DL)** | **86.30** | 47.45 | **90.06** | **37.93** | **0.8279** | 0.3088 | 0.3138 |
| **CDV-1A (`D1 → D2`)** | Hybrid Ensemble + T | 80.80 | 63.59 | 82.47 | 36.89 | 0.8269 | 0.3064 | **0.3175** |
| **CDV-1B (`D2 → D1`)** | **X-DiaNet (Proposed DL)** | 45.79 | 93.37 | 37.20 | 34.51 | **0.7702** | **0.3606** | 0.2349 |
| **CDV-2A (`D2 → D3`)** | **Hybrid Ensemble + T** | 51.43 | **84.19** | 43.69 | **39.87** | 0.8014 | **0.7095** | **0.2255** |
| **CDV-2B (`D3 → D2`)** | Tabular ResNet | 66.85 | **86.23** | 64.97 | 31.45 | **0.8716** | **0.6128** | 0.2970 |
| **CDV-2B (`D3 → D2`)** | **X-DiaNet (Proposed DL)** | **89.47** | 58.91 | **92.42** | **49.67** | 0.8042 | 0.2892 | **0.4463** |

![Cross-Dataset vs Within-Dataset Comparison](res_metric/fig_cross_dataset_comparison.png)

---

## Repository Structure

```text
X-DiaNet-Diabetes-Risk-XAI/
├── README.md
├── requirements.txt                  # Root dependencies for Streamlit Community Cloud
├── .streamlit/config.toml            # Dark theme & server settings
├── webapp/
│   ├── app.py                        # Main Streamlit entrypoint
│   ├── model_utils.py                # X-DiaNet, ResNet, preprocessing, 8-metric & XAI core
│   ├── train_export.py               # Checkpoint trainer/exporter
│   └── assets/                       # Conceptual architecture & workflow diagrams
├── checkpoints/                      # Pre-trained weights (*.pt, *.joblib) for instant startup
├── res_metric/                       # Verified experimental CSVs & 300-DPI figures
├── notebooks/
│   └── Diabetes_Risk_Prediction_Colab.ipynb
├── D1.zip                            # CDC BRFSS 2015 dataset
├── D2.zip                            # DPD-100K EHR dataset
└── D3.zip                            # UCI Diabetes 130-US Hospitals dataset
```

---

## Deploy Permanently on Streamlit Community Cloud (Free Public URL)

1. **Include Trained Checkpoints (One-Time Step):**  
   Extract your downloaded `checkpoints_backup.zip` from Colab into `checkpoints/` so the deployed app boots directly with all models ready.
2. **Push this folder to a GitHub repository.**
3. Go to **[share.streamlit.io](https://share.streamlit.io)** → **Create app** → select your GitHub repo:
   - **Branch:** `main`
   - **Main file path:** `webapp/app.py`
4. Click **Deploy** — you get a permanent `https://<your-app>.streamlit.app` URL that updates automatically on every GitHub push.

### Run Locally

```bash
pip install -r requirements.txt
streamlit run webapp/app.py
```

---

> **Research Disclaimer:** This repository and web application are strictly for academic research and explainable AI demonstration. They are **not** intended for clinical diagnosis or treatment decisions.
