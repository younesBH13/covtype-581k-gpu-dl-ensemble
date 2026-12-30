"""Hard 581,012-Row Multi-Class Geospatial ML (Kaggle Covtype): PyTorch Tabular ResNet (RTX 4060) + XGBoost GPU + LightGBM."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.datasets import fetch_covtype
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CHARTS_DIR = BASE_DIR / "charts"
REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})

CLASS_NAMES = [
    "Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine",
    "Cottonwood/Willow", "Aspen", "Douglas-fir", "Krummholz",
]


def engineer_geospatial_features(X: np.ndarray) -> np.ndarray:
    """Add domain-specific hydrology, road/fire distance, and hillshade interactions."""
    # First 10 columns of covtype are continuous geospatial measurements
    elev = X[:, 0:1]
    aspect = X[:, 1:2]
    slope = X[:, 2:3]
    hd_hydro = X[:, 3:4]
    vd_hydro = X[:, 4:5]
    hd_road = X[:, 5:6]
    hs_9am = X[:, 6:7]
    hs_noon = X[:, 7:8]
    hs_3pm = X[:, 8:9]
    hd_fire = X[:, 9:10]

    euclid_hydro = np.sqrt(hd_hydro ** 2 + vd_hydro ** 2)
    elev_minus_vd_hydro = elev - vd_hydro
    elev_plus_vd_hydro = elev + vd_hydro
    hydro_road_sum = hd_hydro + hd_road
    hydro_fire_sum = hd_hydro + hd_fire
    road_fire_sum = hd_road + hd_fire
    hs_mean = (hs_9am + hs_noon + hs_3pm) / 3.0
    hs_diff_noon_9 = hs_noon - hs_9am
    aspect_sin = np.sin(np.deg2rad(aspect))
    aspect_cos = np.cos(np.deg2rad(aspect))

    extra = np.hstack([
        euclid_hydro, elev_minus_vd_hydro, elev_plus_vd_hydro,
        hydro_road_sum, hydro_fire_sum, road_fire_sum,
        hs_mean, hs_diff_noon_9, aspect_sin, aspect_cos,
    ]).astype(np.float32)
    return np.hstack([X.astype(np.float32), extra])


class TabularResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 7, hidden: int = 384) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU())
        self.res1 = TabularResBlock(hidden, 0.15)
        self.res2 = TabularResBlock(hidden, 0.15)
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


def train_pytorch_resnet(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, epochs: int = 16) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch TabularResNet training on: {device}")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.int64)))
    loader = DataLoader(ds, batch_size=2048, shuffle=True, drop_last=False)

    model = TabularResNet(X_tr_s.shape[1], num_classes=7, hidden=384).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(yb)
        sched.step()
        if ep in (1, 8, epochs):
            print(f"  Epoch {ep}/{epochs} - Loss: {ep_loss / len(X_tr_s):.4f}")

    model.eval()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X_te_s), 8192):
            xb = torch.from_numpy(X_te_s[i:i + 8192]).to(device)
            probs_list.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.vstack(probs_list)


def main() -> None:
    t0 = time.time()
    data = fetch_covtype()
    X_raw = data.data
    y = (data.target - 1).astype(int)  # 0..6

    X_feat = engineer_geospatial_features(X_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X_feat, y, test_size=0.20, stratify=y, random_state=42)

    # 1. XGBoost on RTX 4060 GPU
    print("Training XGBoost (GPU)...")
    xgb = XGBClassifier(
        n_estimators=550, max_depth=10, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.80, reg_lambda=2.0,
        objective="multi:softprob", num_class=7,
        tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu",
        eval_metric="mlogloss", random_state=42,
    )
    xgb.fit(X_tr, y_tr)
    p_xgb = xgb.predict_proba(X_te)

    # 2. LightGBM Multi-Class
    print("Training LightGBM...")
    lgb = LGBMClassifier(
        n_estimators=500, num_leaves=95, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.80, objective="multiclass", num_class=7,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    lgb.fit(X_tr, y_tr)
    p_lgb = lgb.predict_proba(X_te)

    # 3. PyTorch Tabular ResNet on RTX 4060 GPU
    p_mlp = train_pytorch_resnet(X_tr, y_tr, X_te, epochs=16)

    # 4. Weighted Deep + GBDT Ensemble
    p_ens = 0.50 * p_xgb + 0.30 * p_lgb + 0.20 * p_mlp

    preds_map = {
        "LightGBM": p_lgb,
        "PyTorch TabularResNet (GPU)": p_mlp,
        "XGBoost (GPU)": p_xgb,
        "GPU Hybrid Ensemble": p_ens,
    }

    results = {}
    for name, probs in preds_map.items():
        pred = np.argmax(probs, axis=1)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_te, pred, average="weighted")), 4),
            "log_loss": round(float(log_loss(y_te, probs)), 4),
        }

    # Chart 1: Model Benchmark
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.suptitle("581,012-Row Covtype 7-Class Geospatial ML — RTX 4060 Hybrid Ensemble", fontsize=13.5, fontweight="bold", y=0.98)

    names = list(results.keys())
    accs = [results[n]["accuracy"] * 100 for n in names]
    mf1s = [results[n]["macro_f1"] * 100 for n in names]
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, accs, w, label="Accuracy (%)", color="#3B82F6")
    axes[0].bar(x + w / 2, mf1s, w, label="Macro-F1 (%)", color="#10B981")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12, fontsize=8.5)
    axes[0].set_ylim(75, 102)
    axes[0].set_title("Accuracy & Macro-F1 (116,203 Holdout Samples)")
    axes[0].legend(loc="lower right")
    for i, (a, f) in enumerate(zip(accs, mf1s)):
        axes[0].text(i - w / 2, a + 0.4, f"{a:.2f}%", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i + w / 2, f + 0.4, f"{f:.2f}%", ha="center", fontsize=8, fontweight="bold")

    # Normalized Confusion Matrix
    ens_pred = np.argmax(p_ens, axis=1)
    cm_norm = confusion_matrix(y_te, ens_pred, normalize="true") * 100
    sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Greens", cbar=False, ax=axes[1],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axes[1].set_title(f"Hybrid Ensemble Row-Normalized Accuracy (%)\n(Acc: {results['GPU Hybrid Ensemble']['accuracy']*100:.2f}% | Macro-F1: {results['GPU Hybrid Ensemble']['macro_f1']*100:.2f}%)")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(CHARTS_DIR / "01-Covtype-581k-GPU-Ensemble.png", dpi=300)
    plt.close(fig)

    elapsed = round(time.time() - t0, 1)
    summary = {
        "dataset": "Forest Cover Type (581,012 rows, 7 classes, 64 engineered features)",
        "train_rows": int(len(y_tr)),
        "test_rows": int(len(y_te)),
        "elapsed_sec": elapsed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models": results,
    }
    (REPORTS_DIR / "covtype_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
