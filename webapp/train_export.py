"""
Train and export X-DiaNet + TabularResNet + XGBoost + Temperature Scaling checkpoints
directly from D1.zip, D2.zip, and D3.zip for the Streamlit research dashboard.
"""

import time
import warnings
from pathlib import Path
from typing import Callable, Dict, Tuple

import joblib
import numpy as np
import shap
import torch
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model_utils import (
    SEED,
    ClinicalPreprocessor,
    FocalWeightedBCELoss,
    TabularResNet,
    XDiaNet,
    load_cohort_csv,
    prepare_d1_full,
    prepare_d2_full,
    prepare_d3_full,
    prob_to_logit,
    project_cdv1_d1_d2,
    project_cdv2_d2_d3,
)

warnings.filterwarnings("ignore")


def _make_amp(device: torch.device):
    use_amp = device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=use_amp)
    return scaler, autocast_fn


def _train_torch(model, X_tr, y_tr, X_val, y_val, device, epochs=10, batch_size=2048, lr=2e-3, patience=3):
    model = model.to(device)
    criterion = FocalWeightedBCELoss(pos_weight=1.0, gamma=2.0, alpha=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
    scaler, autocast_fn = _make_amp(device)

    best_auc, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with autocast_fn():
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = []
            for i in range(0, len(X_val), 4096):
                xb = torch.tensor(X_val[i:i + 4096], dtype=torch.float32, device=device)
                val_logits.append(model(xb).cpu().numpy())
            val_probs = 1.0 / (1.0 + np.exp(-np.concatenate(val_logits)))
            auc = roc_auc_score(y_val, val_probs)
            if auc > best_auc + 1e-4:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state)
    return model


def _predict_logits(model, X_np, device):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X_np), 4096):
            xb = torch.tensor(X_np[i:i + 4096], dtype=torch.float32, device=device)
            outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs)


def _fit_temperature(logits_val, y_val) -> float:
    def nll(T_arr):
        T = max(float(T_arr[0]), 1e-3)
        p = np.clip(1.0 / (1.0 + np.exp(-logits_val / T)), 1e-7, 1.0 - 1e-7)
        return -np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p))

    return float(minimize(nll, x0=[1.0], bounds=[(0.05, 10.0)], method="L-BFGS-B").x[0])


def _optimize_weights(logits_list, y_val):
    best_auc, best_w = -1.0, [1 / 3, 1 / 3, 1 / 3]
    grid = np.linspace(0.0, 1.0, 11)
    for w1 in grid:
        for w2 in grid:
            w3 = 1.0 - w1 - w2
            if w3 < -1e-9:
                continue
            w3 = max(0.0, w3)
            z = w1 * logits_list[0] + w2 * logits_list[1] + w3 * logits_list[2]
            auc = roc_auc_score(y_val, 1.0 / (1.0 + np.exp(-z)))
            if auc > best_auc:
                best_auc, best_w = auc, [float(w1), float(w2), float(w3)]
    return best_w


def train_and_save_tag(X_df, y, ckpt_dir: Path, tag: str, device: torch.device, epochs: int = 10):
    X_tmp, _, y_tmp, _ = train_test_split(X_df, y, test_size=0.15, stratify=y, random_state=SEED)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.15 / 0.85, stratify=y_tmp, random_state=SEED)

    prep = ClinicalPreprocessor(max_smote_rows=20000)
    X_tr_p, y_tr_p = prep.fit_transform(X_tr, y_tr, apply_smote=True)
    X_val_p = prep.transform(X_val)

    in_dim = X_tr_p.shape[1]
    xgb_clf = xgb.XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.07,
        tree_method="hist", device="cuda" if device.type == "cuda" else "cpu",
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    xgb_clf.fit(X_tr_p, y_tr_p)

    resnet = _train_torch(TabularResNet(in_dim), X_tr_p, y_tr_p, X_val_p, y_val, device, epochs=epochs)
    xdianet = _train_torch(XDiaNet(in_dim, d_token=32, n_heads=4, n_layers=2), X_tr_p, y_tr_p, X_val_p, y_val, device, epochs=epochs)

    z_xgb_val = prob_to_logit(xgb_clf.predict_proba(X_val_p)[:, 1])
    z_res_val = _predict_logits(resnet, X_val_p, device)
    z_xd_val = _predict_logits(xdianet, X_val_p, device)

    w = _optimize_weights([z_xd_val, z_res_val, z_xgb_val], y_val)
    T_opt = _fit_temperature(w[0] * z_xd_val + w[1] * z_res_val + w[2] * z_xgb_val, y_val)

    bg_sample = shap.kmeans(X_tr_p[:min(1500, len(X_tr_p))], 20).data.astype(np.float32)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(resnet.state_dict(), ckpt_dir / f"{tag}_resnet.pt")
    torch.save(xdianet.state_dict(), ckpt_dir / f"{tag}_xdianet.pt")
    joblib.dump(
        {
            "prep": prep,
            "xgb": xgb_clf,
            "w": w,
            "T": T_opt,
            "in_dim": in_dim,
            "d_token": 32,
            "bg_sample": bg_sample,
            "raw_cols": X_df.columns.tolist(),
        },
        ckpt_dir / f"{tag}_meta.joblib",
    )


def export_all_checkpoints(base_dir: Path, progress_cb: Callable[[str], None] = lambda m: print(m, flush=True)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = base_dir / "checkpoints"

    progress_cb(f"Loading D1, D2, D3 on device={device}...")
    df_d1 = load_cohort_csv(base_dir, "D1")
    df_d2 = load_cohort_csv(base_dir, "D2")
    df_d3 = load_cohort_csv(base_dir, "D3")

    tasks: Dict[str, Tuple] = {
        "D2_DPD100K": prepare_d2_full(df_d2),
        "D1_BRFSS2015": prepare_d1_full(df_d1),
        "D1_CDV1": project_cdv1_d1_d2(df_d1, "D1"),
        "D2_CDV2": project_cdv2_d2_d3(df_d2, "D2"),
        "D3_Hospitals130": prepare_d3_full(df_d3),
    }
    for idx, (tag, (X_df, y)) in enumerate(tasks.items(), start=1):
        if (ckpt_dir / f"{tag}_meta.joblib").exists() and (ckpt_dir / f"{tag}_xdianet.pt").exists():
            progress_cb(f"[{idx}/{len(tasks)}] Checkpoint '{tag}' already exists — skipping.")
            continue
        t0 = time.time()
        progress_cb(f"[{idx}/{len(tasks)}] Training '{tag}' (N={len(X_df):,}, d={X_df.shape[1]})...")
        train_and_save_tag(X_df, y, ckpt_dir, tag, device=device, epochs=10)
        progress_cb(f"[{idx}/{len(tasks)}] Saved '{tag}' in {time.time()-t0:.1f}s")
    progress_cb("All 5 web-app checkpoints exported successfully!")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    export_all_checkpoints(root)
