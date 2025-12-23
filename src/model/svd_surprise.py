# -*- coding: utf-8 -*-
"""
svd_surprise.py (FAST OPTIMIZED VERSION + EPOCH LOG + CV FIX)

- FIX lỗi Surprise: cross-validate không cho phép cv=1 → cv=2
- FAST CV chỉ dùng sample nhỏ để tiết kiệm thời gian
- Final training dùng full dataset
"""

import os
import json
import pickle
from typing import Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from surprise import Dataset, Reader
from surprise.model_selection import cross_validate


# ======================================================
# PATHS
# ======================================================
DATA_DIR = "D:/MovieLens-MF-Recommender/data/processed"
MODEL_DIR = "D:/MovieLens-MF-Recommender/models"
DIAGRAM_DIR = "D:/MovieLens-MF-Recommender/docs/diagrams"

RATINGS_CSV = os.path.join(DATA_DIR, "ratings_processed.csv")
HYPERPARAMS_JSON = os.path.join(DATA_DIR, "hyperparameters.json")

SVD_MODEL_PATH = os.path.join(MODEL_DIR, "svd_model.pkl")
CV_PLOT_PATH = os.path.join(DIAGRAM_DIR, "svd_cv_results.png")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DIAGRAM_DIR, exist_ok=True)


# ======================================================
# 1) Load hyperparameters
# ======================================================
def load_hyperparameters(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ======================================================
# 2) Load ratings with FAST SAMPLING for CV
# ======================================================
def load_ratings(csv_path: str, sample_size: int = 2_000_000, for_cv=True) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {"user_index", "movie_index", "rating"}
    if not required.issubset(df.columns):
        raise ValueError("CSV phải chứa các cột: user_index, movie_index, rating")

    # ========= FAST MODE: only sample for CV to reduce training time =========
    if for_cv and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
        print(f"[FAST CV] Using SAMPLE = {sample_size} rows")
    else:
        print(f"[FULL TRAIN] Using full dataset: {len(df)} rows")

    df["userId"] = df["user_index"].astype(str)
    df["itemId"] = df["movie_index"].astype(str)
    df["rating"] = df["rating"].astype(float)

    return df[["userId", "itemId", "rating"]]


# ======================================================
# 3) Prepare Surprise Dataset
# ======================================================
def prepare_surprise_dataset(df: pd.DataFrame) -> Dataset:
    reader = Reader(rating_scale=(df["rating"].min(), df["rating"].max()))
    return Dataset.load_from_df(df, reader)


# ======================================================
# 4) FAST CV MODE (cv=2)
# ======================================================
def run_svd_cv_fast(data: Dataset, real_params: Dict[str, Any]) -> Dict[str, Any]:
    fast_params = {
        "n_factors": min(real_params.get("n_factors", 50), 20),
        "lr_all": real_params.get("lr_all", 0.005),
        "reg_all": real_params.get("reg_all", 0.02),
        "n_epochs": min(real_params.get("n_epochs", 20), 3)
    }

    print("\n=== FAST CV MODE (cv=2, sample dataset) ===")
    print("Tham số CV nhanh:", fast_params)

    from surprise import SVD
    algo = SVD(**fast_params)

    cv_res = cross_validate(
        algo,
        data,
        measures=["RMSE", "MAE"],
        cv=2,              # FIX: Surprise requires at least 2 folds
        verbose=True,
        n_jobs=1
    )

    return {
        "mode": "fast_cv",
        "test_rmse": cv_res.get("test_rmse", []),
        "test_mae": cv_res.get("test_mae", []),
    }


# ======================================================
# 5) Custom SVD có in log Epoch
# ======================================================
from surprise.prediction_algorithms.matrix_factorization import SVD as SVDBase
import numpy as np

class SVD_Custom(SVDBase):
    """
    Custom SVD with epoch logging.
    Fix: Surprise does not guarantee lr_all/reg_all exist when overriding sgd(),
    so we initialize them manually.
    """

    def __init__(self, n_factors=50, lr_all=0.005, reg_all=0.02, n_epochs=20, **kwargs):
        super().__init__(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            **kwargs
        )
        # Ensure parameters always exist
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.n_epochs = n_epochs
        self.n_factors = n_factors

    def sgd(self, trainset):

        if not hasattr(self, "pu") or not hasattr(self, "qi"):
            n_users = trainset.n_users
            n_items = trainset.n_items
            n_factors = self.n_factors

            # Random init
            self.pu = np.random.normal(0, 0.1, (n_users, n_factors))
            self.qi = np.random.normal(0, 0.1, (n_items, n_factors))
            self.bu = np.zeros(n_users, dtype=np.float64)
            self.bi = np.zeros(n_items, dtype=np.float64)

        pu = self.pu
        qi = self.qi
        bu = self.bu
        bi = self.bi
        lr = self.lr_all
        reg = self.reg_all
        global_mean = trainset.global_mean

        # Training loop
        for epoch in range(self.n_epochs):
            total_loss = 0
            count = 0

            for u, i, r in trainset.all_ratings():
                pred = global_mean + bu[u] + bi[i] + np.dot(pu[u], qi[i])
                err = r - pred

                bu[u] += lr * (err - reg * bu[u])
                bi[i] += lr * (err - reg * bi[i])

                pu[u] += lr * (err * qi[i] - reg * pu[u])
                qi[i] += lr * (err * pu[u] - reg * qi[i])

                total_loss += err ** 2
                count += 1

            rmse_epoch = np.sqrt(total_loss / count)
            print(f"[Epoch {epoch+1}/{self.n_epochs}] RMSE = {rmse_epoch:.5f}")

        print("Huấn luyện SGD hoàn tất.")





# ======================================================
# 6) Train Final Model (FULL MODE)
# ======================================================
def train_final_model(data: Dataset, params: Dict[str, Any]):
    print("\n=== TRAINING FINAL SVD (FULL MODE) ===")
    print("Final training params:", params)

    algo = SVD_Custom(
        n_factors=params["n_factors"],
        lr_all=params["lr_all"],
        reg_all=params["reg_all"],
        n_epochs=params["n_epochs"]
    )

    trainset = data.build_full_trainset()
    algo.fit(trainset)

    return algo


# ======================================================
# 7) Save model
# ======================================================
def save_model(algo, path: str):
    with open(path, "wb") as f:
        pickle.dump(algo, f)
    print(f"Mô hình đã lưu → {path}")


# ======================================================
# 8) Plot CV
# ======================================================
def plot_cv_results(summary: Dict[str, Any], save_path: str):

    if summary["mode"] != "fast_cv":
        return

    rmse = summary["test_rmse"]

    plt.figure(figsize=(6, 4))
    plt.plot([1, 2], rmse, marker="o")
    plt.title("FAST CV RMSE (cv=2)")
    plt.xlabel("Fold")
    plt.ylabel("RMSE")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

    print(f"Biểu đồ CV đã lưu → {save_path}")


# ======================================================
# MAIN
# ======================================================
if __name__ == "__main__":

    # Load hyperparameters
    hparams = load_hyperparameters(HYPERPARAMS_JSON)
    svd_hp = hparams.get("svd", {})

    default_params = {
        "n_factors": svd_hp.get("n_factors", 50),
        "lr_all": svd_hp.get("lr_all", 0.005),
        "reg_all": svd_hp.get("reg_all", 0.02),
        "n_epochs": svd_hp.get("n_epochs", 10),
    }

    print("Final target params:", default_params)

    # =================== LOAD SAMPLE FOR FAST CV ===================
    df_cv = load_ratings(RATINGS_CSV, sample_size=2_000_000, for_cv=True)
    data_cv = prepare_surprise_dataset(df_cv)

    summary = run_svd_cv_fast(data_cv, default_params)
    plot_cv_results(summary, CV_PLOT_PATH)

    # =================== LOAD FULL DATA FOR TRAIN ===================
    df_full = load_ratings(RATINGS_CSV, for_cv=False)
    data_full = prepare_surprise_dataset(df_full)

    final_algo = train_final_model(data_full, default_params)
    save_model(final_algo, SVD_MODEL_PATH)

    print("\n=== ALL DONE ===")
