"""
STEP 2 – Cleaning & Preprocessing cho MovieLens Dataset

Nhiệm vụ:
 - Xử lý missing value
 - Chuẩn hóa dữ liệu (tag lowercase, tách genre)
 - Lọc user/movie theo số lượng rating tối thiểu
 - Tách Year từ Title
 - Lưu file cleaned vào data/processed/

Input:  data/raw/*.csv
Output: data/processed/*.csv

Chạy:
 python src/preprocessing/preprocessing.py --raw-dir "data/raw" --out-dir "data/processed"
"""

import os
import argparse
import pandas as pd
import re

# ============================
#       HÀM TIỆN ÍCH
# ============================

def ensure_dir(path: str):
    """Tạo thư mục nếu chưa tồn tại."""
    os.makedirs(path, exist_ok=True)


def read_csv_safe(path: str):
    """Đọc CSV và thông báo nếu thiếu file."""
    if not os.path.exists(path):
        print(f"[WARNING] Không tìm thấy file: {path} → bỏ qua.")
        return None
    return pd.read_csv(path)


# ============================
#    CLEANING FUNCTIONS
# ============================

def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch file ratings:
     - Loại bỏ missing userId, movieId, rating
     - Lọc user có >=20 rating
     - Lọc movie có >=50 rating
    """
    print(" Cleaning ratings.csv ...")

    # Drop missing essential info
    df = df.dropna(subset=["userId", "movieId", "rating"])

    # Convert to int
    df["userId"] = df["userId"].astype(int)
    df["movieId"] = df["movieId"].astype(int)

    # Lọc user >= 20 rating
    user_counts = df["userId"].value_counts()
    valid_users = user_counts[user_counts >= 20].index
    df = df[df["userId"].isin(valid_users)]

    # Lọc movie >= 50 rating
    movie_counts = df["movieId"].value_counts()
    valid_movies = movie_counts[movie_counts >= 50].index
    df = df[df["movieId"].isin(valid_movies)]

    print(f" Remaining ratings: {len(df)}")
    print(f" Unique users: {df['userId'].nunique()}")
    print(f" Unique movies: {df['movieId'].nunique()}")

    return df


def extract_year_from_title(title: str):
    """
    Tách year từ title.
    Ví dụ:
      - "Titanic (1997)" → ("Titanic", 1997)
      - "Toy Story (1995)" → ("Toy Story", 1995)
    """
    match = re.search(r"\((\d{4})\)", title)
    if match:
        year = int(match.group(1))
        title_clean = title[:match.start()].strip()
        return title_clean, year
    return title, None


def clean_movies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch movies.csv:
     - split genres thành list
     - tách Year ra khỏi Title
    """
    print(" Cleaning movies.csv ...")

    # Tách năm
    df["title_clean"], df["year"] = zip(*df["title"].apply(extract_year_from_title))

    # Tách genre thành list
    df["genres"] = df["genres"].apply(lambda g: g.split("|") if isinstance(g, str) else [])

    print(f"✔ Cleaned movies: {len(df)}")
    return df


def clean_tags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chuẩn hóa tag:
     - lowercase
     - remove punctuation
     - thay missing bằng ""
    """
    print(" Cleaning tags.csv ...")

    df["tag"] = df["tag"].fillna("").astype(str)

    # remove punctuation
    df["tag"] = df["tag"].str.lower().str.replace(r"[^\w\s]", "", regex=True)

    return df


def clean_genome_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Chỉ giữ lại dữ liệu numeric, drop missing (hiếm xảy ra)."""
    print(" Cleaning genome-scores.csv ...")
    df = df.dropna()
    return df


# ============================
#         MAIN FUNCTION
# ============================

def process_all(raw_dir: str, out_dir: str):
    """Tiến hành toàn bộ bước cleaning."""
    ensure_dir(out_dir)

    # ===== LOAD RAW DATA =====
    print(" Loading raw CSV files...")
    ratings = read_csv_safe(os.path.join(raw_dir, "ratings.csv"))
    movies = read_csv_safe(os.path.join(raw_dir, "movies.csv"))
    tags = read_csv_safe(os.path.join(raw_dir, "tags.csv"))
    genome_scores = read_csv_safe(os.path.join(raw_dir, "genome-scores.csv"))

    # ===== CLEANING =====
    if ratings is not None:
        ratings_clean = clean_ratings(ratings)
        ratings_clean.to_csv(os.path.join(out_dir, "ratings_clean.csv"), index=False)
        print(" Saved ratings_clean.csv")

    if movies is not None:
        movies_clean = clean_movies(movies)
        movies_clean.to_csv(os.path.join(out_dir, "movies_clean.csv"), index=False)
        print(" Saved movies_clean.csv")

    if tags is not None:
        tags_clean = clean_tags(tags)
        tags_clean.to_csv(os.path.join(out_dir, "tags_clean.csv"), index=False)
        print(" Saved tags_clean.csv")

    if genome_scores is not None:
        genome_scores_clean = clean_genome_scores(genome_scores)
        genome_scores_clean.to_csv(os.path.join(out_dir, "genome_scores_clean.csv"), index=False)
        print(" Saved genome_scores_clean.csv")

    print("\n STEP 2 COMPLETED – All cleaned files saved.")





# src/preprocessing/preprocessing.py

import os
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, save_npz


# =============================================================
# 1. Load ratings_processed.csv
# =============================================================
def load_processed_ratings(path: str) -> pd.DataFrame:
    """
    Đọc ratings_processed.csv đã generate ở Step 3.
    File này phải chứa:
        - user_index
        - movie_index
        - rating
        - timestamp

    Parameters
    ----------
    path : str

    Returns
    -------
    DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File không tồn tại: {path}")

    df = pd.read_csv(path)
    required_cols = {"user_index", "movie_index", "rating"}

    if not required_cols.issubset(df.columns):
        raise ValueError(f"ratings_processed.csv thiếu cột cần thiết: {required_cols}")

    return df


# =============================================================
# 2. Build sparse matrix (CSR)
# =============================================================
def build_sparse_matrix(df: pd.DataFrame):
    """
    Tạo sparse matrix dạng CSR từ dataframe ratings.

    Thứ tự index:
        user_index: 0 → n_users-1
        movie_index: 0 → n_items-1

    Matrix shape:
        (n_users, n_items)

    Parameters
    ----------
    df : DataFrame
        Bảng ratings đã encode (Step 3)

    Returns
    -------
    sparse_matrix : csr_matrix
    """
    print(" Building sparse matrix (CSR format)...")

    # Tổng số user và movie
    n_users = df["user_index"].max() + 1
    n_items = df["movie_index"].max() + 1

    print(f"  ➤ Users: {n_users}")
    print(f"  ➤ Items: {n_items}")
    print(f"  ➤ Interactions: {len(df)}")

    # Tạo ma trận CSR
    sparse_matrix = csr_matrix(
        (df["rating"], (df["user_index"], df["movie_index"])),
        shape=(n_users, n_items),
        dtype=np.float32
    )

    print("   Sparse matrix created.")
    return sparse_matrix


# =============================================================
# 3. Save sparse matrix (.npz)
# =============================================================
def save_sparse_matrix(matrix: csr_matrix, path: str):
    """
    Lưu sparse matrix dạng .npz.
    Dùng scipy.sparse.save_npz để giảm dung lượng.

    Parameters
    ----------
    matrix : csr_matrix
    path : str
    """
    save_npz(path, matrix)
    print(f"  ✔ Saved sparse matrix to {path}")


# =============================================================
# 4. Hàm thực thi toàn bộ STEP 4
# =============================================================
def generate_sparse_matrix(
    processed_rating_path="d:/MovieLens-MF-Recommender/data/processed/ratings_processed.csv",
    out_matrix_path="d:/MovieLens-MF-Recommender/data/processed/sparse_matrix.npz",
):
    """
    Thực hiện toàn bộ STEP 4:
        - Load ratings_processed.csv
        - Build sparse matrix CSR
        - Save sparse_matrix.npz
    """

    print(" STEP 4: Generate Sparse Matrix")

    # Load ratings
    df = load_processed_ratings(processed_rating_path)

    # Build CSR matrix
    matrix = build_sparse_matrix(df)

    # Save output
    save_sparse_matrix(matrix, out_matrix_path)

    print(" DONE — Step 4 completed.")


# =============================================================
# 5. Chạy trực tiếp file
# =============================================================
if __name__ == "__main__":
    generate_sparse_matrix()

# ============================
#       ENTRY POINT
# ============================

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="STEP 2 – Cleaning MovieLens Raw Data")
#     parser.add_argument("--raw-dir", type=str, default="data/raw",
#                         help="Thư mục chứa file raw CSV")
#     parser.add_argument("--out-dir", type=str, default="data/processed",
#                         help="Thư mục lưu file đã tiền xử lý")
#     args = parser.parse_args()

#     process_all(args.raw_dir, args.out_dir)
