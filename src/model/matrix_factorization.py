# -*- coding: utf-8 -*-
"""
matrix_factorization_fixed.py

Huấn luyện Matrix Factorization (MF) bằng Mini-batch SGD với mapping user/item ID
"""

import os
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import load_npz

# -----------------------------
# Đường dẫn input/output
# -----------------------------
DATA_DIR = "D:/MovieLens-MF-Recommender/data/processed"
MODEL_DIR = "D:/MovieLens-MF-Recommender/models"
DIAGRAM_DIR = "D:/MovieLens-MF-Recommender/docs/diagrams"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DIAGRAM_DIR, exist_ok=True)

# -----------------------------
# Load dữ liệu và hyperparameters
# -----------------------------
def load_data(train_path: str, sparse_path: str):
    with open(train_path, "rb") as f:
        train_data = pickle.load(f)
    R = load_npz(sparse_path)
    return train_data, R

def load_hyperparameters(hyper_path: str):
    with open(hyper_path, "r") as f:
        hyperparams = json.load(f)
    return hyperparams

# -----------------------------
# Map user/item IDs sang 0..n-1
# -----------------------------
def map_ids(train_data):
    user_ids = sorted(train_data.keys())
    user2idx = {u: idx for idx, u in enumerate(user_ids)}

    item_set = set()
    for items in train_data.values():
        if isinstance(items, dict):
            item_set.update(items.keys())
        elif isinstance(items, list):
            for t in items:
                if isinstance(t, tuple):
                    item_set.add(t[0])
                elif isinstance(t, int):
                    item_set.add(t)
    item_ids = sorted(item_set)
    item2idx = {i: idx for idx, i in enumerate(item_ids)}

    mapped_data = {}
    for u, items in train_data.items():
        u_idx = user2idx[u]
        mapped_items = []
        if isinstance(items, dict):
            for i, r in items.items():
                mapped_items.append((item2idx[i], r))
        elif isinstance(items, list):
            for t in items:
                if isinstance(t, tuple):
                    mapped_items.append((item2idx[t[0]], t[1]))
                elif isinstance(t, int):
                    mapped_items.append((item2idx[t], 1.0))
        mapped_data[u_idx] = mapped_items
    return mapped_data, user2idx, item2idx

# -----------------------------
# Chuyển dict -> list [(u,i,r)]
# -----------------------------
def dict_to_list(train_data):
    data_list = []
    for u, items in train_data.items():
        for i, r in items:
            data_list.append((u, i, r))
    return data_list

# -----------------------------
# Khởi tạo latent factors
# -----------------------------
def initialize_factors(n_users, n_items, n_factors, seed=42):
    np.random.seed(seed)
    P = np.random.normal(scale=0.1, size=(n_users, n_factors))
    Q = np.random.normal(scale=0.1, size=(n_items, n_factors))
    return P, Q

# -----------------------------
# Mini-batch SGD update
# -----------------------------
def sgd_batch(train_data_list, P, Q, lr, reg, batch_size=1024):
    np.random.shuffle(train_data_list)
    n = len(train_data_list)
    loss = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = train_data_list[start:end]
        for u, i, r in batch:
            pred = np.dot(P[u], Q[i])
            err = r - pred
            P[u] += lr * (err * Q[i] - reg * P[u])
            Q[i] += lr * (err * P[u] - reg * Q[i])
            loss += err**2
    # Regularization
    loss += reg * (np.linalg.norm(P)**2 + np.linalg.norm(Q)**2)
    return loss

# -----------------------------
# Huấn luyện MF
# -----------------------------
def train_mf(train_data_dict, n_users, n_items, n_factors=20, lr=0.01, reg=0.02, n_epochs=50, batch_size=1024):
    P, Q = initialize_factors(n_users, n_items, n_factors)
    train_data_list = dict_to_list(train_data_dict)
    losses = []
    for epoch in range(n_epochs):
        loss = sgd_batch(train_data_list, P, Q, lr, reg, batch_size)
        losses.append(loss)
        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {loss:.4f}")
    return P, Q, losses

# -----------------------------
# Lưu mô hình
# -----------------------------
def save_model(P, Q, hyperparams, model_path, npy_dir):
    os.makedirs(npy_dir, exist_ok=True)
    np.save(os.path.join(npy_dir, "user_factors.npy"), P)
    np.save(os.path.join(npy_dir, "item_factors.npy"), Q)
    model_dict = {"P": P, "Q": Q, "hyperparameters": hyperparams}
    with open(model_path, "wb") as f:
        pickle.dump(model_dict, f)

# -----------------------------
# Vẽ loss curve
# -----------------------------
def plot_loss_curve(losses, save_path):
    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(losses)+1), losses, marker='o')
    plt.title("MF Training Loss Curve (Mini-batch SGD)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

# -----------------------------
# Main script
# -----------------------------
if __name__ == "__main__":
    # Load dữ liệu
    train_data, R = load_data(
        os.path.join(DATA_DIR, "train_data.pkl"),
        os.path.join(DATA_DIR, "sparse_matrix.npz")
    )
    n_users, n_items = R.shape

    # Map user/item IDs
    train_data_mapped, user2idx, item2idx = map_ids(train_data)

    n_users = len(user2idx)
    n_items = len(item2idx)

    # Load hyperparameters
    hyperparams = load_hyperparameters(os.path.join(DATA_DIR, "hyperparameters.json"))
    n_factors = hyperparams.get("n_factors", 20)
    lr = hyperparams.get("lr", 0.01)
    reg = hyperparams.get("reg", 0.02)
    n_epochs = hyperparams.get("n_epochs", 50)
    batch_size = hyperparams.get("batch_size", 1024)

    # Train MF
    P, Q, losses = train_mf(train_data_mapped, n_users, n_items, n_factors, lr, reg, n_epochs, batch_size)

    # Lưu mô hình
    save_model(P, Q, hyperparams, 
               os.path.join(MODEL_DIR, "mf_model.pkl"), 
               MODEL_DIR)

    # Vẽ đồ thị loss curve
    plot_loss_curve(losses, os.path.join(DIAGRAM_DIR, "mf_loss_curve.png"))

    print("Training hoàn tất! Mô hình đã lưu tại:", MODEL_DIR)
