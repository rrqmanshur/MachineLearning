"""Latih model Logistic Regression (PyTorch) untuk prediksi customer churn
dan simpan ke backend/model/churn_model.pth.

Mengikuti Tugas Besar Part 2:
  - TotalCharges -> numerik, kosong diisi 0; customerID dihapus
  - Target Yes/No -> 1/0
  - StandardScaler untuk tenure, MonthlyCharges, TotalCharges
  - OneHotEncoder(drop='first') untuk fitur kategorikal
  - Split 80/20 stratified (random_state=42)
  - Penanganan imbalance: class_weight='balanced'
  - Regularisasi L2 setara C = 1.0 (optimizer L-BFGS)

Jalankan:  python train_model.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
OUT_DIR = Path(__file__).parent / "model"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
C = 1.0
SEED = 42


def main() -> None:
    torch.manual_seed(SEED)
    df = pd.read_csv(URL)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns=["customerID"])
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})
    cat_cols = [c for c in X.columns if c not in NUM_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    print(f"Dataset: {df.shape} | Train: {X_train.shape} | Test: {X_test.shape} "
          f"| Churn rate: {y.mean():.2%}")

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ])
    Xtr = torch.tensor(prep.fit_transform(X_train), dtype=torch.float32)
    Xte = torch.tensor(prep.transform(X_test), dtype=torch.float32)
    ytr = torch.tensor(y_train.values, dtype=torch.float32)

    # class_weight='balanced'
    n, n_pos = len(ytr), ytr.sum().item()
    w_neg, w_pos = n / (2 * (n - n_pos)), n / (2 * n_pos)
    sample_w = torch.where(ytr == 1, torch.tensor(w_pos), torch.tensor(w_neg))

    model = torch.nn.Linear(Xtr.shape[1], 1)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=500,
                            tolerance_grad=1e-9, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = model(Xtr).squeeze(1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, ytr, weight=sample_w, reduction="sum")
        loss = 0.5 * (model.weight ** 2).sum() + C * bce  # objektif ala sklearn
        loss = loss / (C * n)
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)

    def scores(Xm, ym):
        with torch.no_grad():
            p = torch.sigmoid(model(Xm).squeeze(1)).numpy()
        pred = (p >= 0.5).astype(int)
        return {
            "roc_auc": roc_auc_score(ym, p), "accuracy": accuracy_score(ym, pred),
            "precision": precision_score(ym, pred), "recall": recall_score(ym, pred),
            "f1": f1_score(ym, pred),
        }

    tr, te = scores(Xtr, y_train.values), scores(Xte, y_test.values)
    print("Train:", {k: round(v, 4) for k, v in tr.items()})
    print("Test :", {k: round(v, 4) for k, v in te.items()})

    num = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    categories = {c: [str(v) for v in cats]
                  for c, cats in zip(cat_cols, ohe.categories_)}
    checkpoint = {
        "state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "num_cols": NUM_COLS,
        "cat_cols": cat_cols,
        "scaler_mean": num.mean_.tolist(),
        "scaler_scale": num.scale_.tolist(),
        "categories": categories,
        "feature_names": prep.get_feature_names_out().tolist(),
        "metrics": {"train": tr, "test": te},
        "hyperparameters": {"C": C, "class_weight": "balanced",
                            "optimizer": "LBFGS", "seed": SEED},
    }
    OUT_DIR.mkdir(exist_ok=True)
    torch.save(checkpoint, OUT_DIR / "churn_model.pth")
    (OUT_DIR / "metrics.json").write_text(json.dumps(checkpoint["metrics"], indent=2))
    print(f"Model tersimpan: {OUT_DIR / 'churn_model.pth'}")


if __name__ == "__main__":
    main()
