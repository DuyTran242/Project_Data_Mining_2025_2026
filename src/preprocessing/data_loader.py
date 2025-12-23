"""
src/preprocessing/data_loader.py

Hàm load dữ liệu raw của MovieLens (ratings, movies, tags, links, genome-tags, genome-scores).
Các hàm trả pandas.DataFrame vào memory để gọi tiếp (không ghi file).
Kèm một số hàm tiện ích: basic_stats, compute_sparsity.
"""

import os
from typing import Optional, Dict, Tuple
import pandas as pd


def _read_csv_if_exists(path: str, usecols=None, dtype=None, parse_dates=None) -> Optional[pd.DataFrame]:
    """
    Đọc file CSV nếu tồn tại, trả về DataFrame hoặc None nếu không có file.
    - path: đường dẫn đầy đủ tới file CSV
    - usecols: (optional) danh sách cột cần đọc để tăng tốc
    - dtype: (optional) dict dtype để tối ưu memory
    - parse_dates: (optional) danh sách cột cần parse thành datetime
    """
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, usecols=usecols, dtype=dtype, parse_dates=parse_dates)


def load_ratings(data_dir: str) -> pd.DataFrame:
    """
    Load ratings.csv từ data_dir.
    Trả về DataFrame có các cột tối thiểu: ['userId','movieId','rating','timestamp'].
    Nếu file không tồn tại => raise FileNotFoundError.
    """
    path = os.path.join(data_dir, "ratings.csv")
    df = _read_csv_if_exists(path)
    if df is None:
        raise FileNotFoundError(f"ratings.csv not found in {data_dir}")
    # Kiểm tra các cột quan trọng
    expected = {"userId", "movieId", "rating", "timestamp"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"ratings.csv thiếu cột: {missing}")
    return df


def load_movies(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load movies.csv (nếu có).
    Cột chuẩn: ['movieId','title','genres'].
    Trả về DataFrame hoặc None nếu file không tồn tại.
    """
    path = os.path.join(data_dir, "movies.csv")
    return _read_csv_if_exists(path)


def load_tags(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load tags.csv (nếu có).
    Cột chuẩn: ['userId','movieId','tag','timestamp'].
    """
    path = os.path.join(data_dir, "tags.csv")
    return _read_csv_if_exists(path)


def load_links(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load links.csv (nếu có).
    Cột: ['movieId','imdbId','tmdbId'].
    """
    path = os.path.join(data_dir, "links.csv")
    return _read_csv_if_exists(path, dtype={"movieId": object, "imdbId": object, "tmdbId": object})


def load_genome_tags(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load genome-tags.csv (nếu có).
    Cột: ['tagId','tag'].
    """
    path = os.path.join(data_dir, "genome-tags.csv")
    return _read_csv_if_exists(path)


def load_genome_scores(data_dir: str) -> Optional[pd.DataFrame]:
    """
    Load genome-scores.csv (nếu có).
    Cột: ['movieId','tagId','relevance'].
    """
    path = os.path.join(data_dir, "genome-scores.csv")
    return _read_csv_if_exists(path)


def load_all(data_dir: str) -> Dict[str, Optional[pd.DataFrame]]:
    """
    Tiện ích load tất cả file raw (ratings, movies, tags, links, genome-tags, genome-scores).
    Trả về dict: {'ratings': df_or_None, 'movies': df_or_None, ...}
    """
    return {
        "ratings": load_ratings(data_dir),
        "movies": load_movies(data_dir),
        "tags": load_tags(data_dir),
        "links": load_links(data_dir),
        "genome_tags": load_genome_tags(data_dir),
        "genome_scores": load_genome_scores(data_dir),
    }


# -------------------------
# Utility statistics
# -------------------------
def basic_stats(ratings_df: pd.DataFrame) -> Dict[str, int]:
    """
    Trả về các stats cơ bản từ ratings:
    - n_users: số user duy nhất
    - n_movies: số movie duy nhất
    - n_ratings: tổng rating
    """
    n_users = int(ratings_df["userId"].nunique())
    n_movies = int(ratings_df["movieId"].nunique())
    n_ratings = int(len(ratings_df))
    return {"n_users": n_users, "n_movies": n_movies, "n_ratings": n_ratings}


def compute_sparsity(ratings_df: pd.DataFrame) -> float:
    """
    Tính sparsity của ma trận user-item:
    sparsity = 1 - (#ratings / (n_users * n_movies))
    Trả về float giữa 0 và 1 (giá trị càng gần 1 nghĩa là càng thưa).
    """
    stats = basic_stats(ratings_df)
    denom = stats["n_users"] * stats["n_movies"]
    if denom == 0:
        return 1.0
    return 1.0 - (stats["n_ratings"] / denom)


# Nếu chạy file này trực tiếp, ta có thể in ra thông tin nhanh
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Quick load raw MovieLens files and print summary.")
    parser.add_argument("--data-dir", type=str, default=os.path.join("data", "raw"), help="Đường dẫn tới thư mục chứa raw CSV")
    args = parser.parse_args()

    dfs = load_all(args.data_dir)
    ratings = dfs["ratings"]
    print("Loaded files summary:")
    for k, v in dfs.items():
        if v is None:
            print(f" - {k}: NOT FOUND")
        else:
            print(f" - {k}: {v.shape}")

    if ratings is not None:
        stats = basic_stats(ratings)
        sparsity = compute_sparsity(ratings)
        print("\nRatings stats:")
        print(stats)
        print(f"Sparsity: {sparsity:.6f}")
