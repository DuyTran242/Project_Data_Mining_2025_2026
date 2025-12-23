"""
src/visualization/plot_distribution.py

Nhiệm vụ:
 - Load dữ liệu từ /data/raw (dùng data_loader.py)
 - Vẽ histogram phân phối rating
 - Vẽ phân phối số rating/user
 - Vẽ phân phối số rating/movie
 - Lưu biểu đồ vào docs/diagrams/
 - Lưu thêm dataset_summary.json

Chạy:
 python src/visualization/plot_distribution.py --data-dir "D:/data/raw" --out-dir "docs/diagrams"

Ghi chú:
 - Hỗ trợ tối ưu RAM bằng dtype
 - Có thể bật seaborn để biểu đồ đẹp hơn
"""

import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
import sys

# Thêm thư mục gốc của project vào sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

import seaborn as sns
sns.set(style="whitegrid")  # Làm biểu đồ đẹp hơn – an toàn vì không dùng python_user_visible

# Import hàm load ratings
from src.preprocessing.data_loader import load_ratings


def ensure_dir(path: str):
    """
    Tạo thư mục nếu chưa tồn tại.
    """
    os.makedirs(path, exist_ok=True)


def save_summary_json(n_users: int, n_movies: int, n_ratings: int,
                      sparsity: float, out_dir: str):
    """
    Lưu các thống kê dataset vào file dataset_summary.json
    """
    summary = {
        "n_users": n_users,
        "n_movies": n_movies,
        "n_ratings": n_ratings,
        "sparsity": sparsity
    }

    out_path = os.path.join(out_dir, "dataset_summary.json")

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)

    print(f"Saved summary → {out_path}")


def plot_rating_distribution(ratings_df, out_path: str, bins: int = 10):
    """
    Vẽ histogram phân phối rating.
    """
    plt.figure(figsize=(8, 5))
    sns.histplot(ratings_df["rating"].dropna(), bins=bins, kde=False)
    plt.title("Rating distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_user_activity_distribution(ratings_df, out_path: str, max_bins: int = 100):
    """
    Vẽ histogram số rating theo user.
    """
    counts = ratings_df.groupby("userId")["rating"].count()
    bins = min(max_bins, int(np.sqrt(len(counts))) + 1)

    plt.figure(figsize=(8, 5))
    sns.histplot(counts, bins=bins, kde=False)
    plt.title("Number of ratings per user (user activity)")
    plt.xlabel("Ratings per user")
    plt.ylabel("Number of users")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_movie_popularity_distribution(ratings_df, out_path: str, max_bins: int = 100):
    """
    Vẽ histogram số rating theo movie.
    """
    counts = ratings_df.groupby("movieId")["rating"].count()
    bins = min(max_bins, int(np.sqrt(len(counts))) + 1)

    plt.figure(figsize=(8, 5))
    sns.histplot(counts, bins=bins, kde=False)
    plt.title("Number of ratings per movie (movie popularity)")
    plt.xlabel("Ratings per movie")
    plt.ylabel("Number of movies")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main(data_dir: str, out_dir: str):
    """
    Load ratings, tính toán thống kê, vẽ biểu đồ.
    """
    ensure_dir(out_dir)

    # Load dữ liệu từ file raw
    ratings = load_ratings(data_dir)

    # Thống kê cơ bản
    n_users = ratings["userId"].nunique()
    n_movies = ratings["movieId"].nunique()
    n_ratings = len(ratings)
    sparsity = 1.0 - (n_ratings / (n_users * n_movies))

    print("Dataset summary:")
    print(f" • Users:       {n_users}")
    print(f" • Movies:      {n_movies}")
    print(f" • Ratings:     {n_ratings}")
    print(f" • Sparsity:    {sparsity:.6f}")

    # Lưu file summary.json
    save_summary_json(n_users, n_movies, n_ratings, sparsity, out_dir)

    # Đường dẫn lưu biểu đồ
    rating_png = os.path.join(out_dir, "rating_distribution.png")
    user_png = os.path.join(out_dir, "user_activity_distribution.png")
    movie_png = os.path.join(out_dir, "movie_popularity_distribution.png")

    print(f"Saving plots to {out_dir} ...")

    # Vẽ các biểu đồ
    plot_rating_distribution(ratings, rating_png)
    plot_user_activity_distribution(ratings, user_png)
    plot_movie_popularity_distribution(ratings, movie_png)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot distributions for MovieLens raw dataset")
    parser.add_argument("--data-dir", type=str, default=os.path.join("data", "raw"),
                        help="Thư mục chứa ratings.csv")
    parser.add_argument("--out-dir", type=str, default=os.path.join("docs", "diagrams"),
                        help="Thư mục lưu biểu đồ")
    args = parser.parse_args()

    main(args.data_dir, args.out_dir)
