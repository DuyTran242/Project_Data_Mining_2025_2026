# src/preprocessing/encoding.py

import os
import pandas as pd
import pickle


# =============================================================
# 1. Hàm load và kiểm tra file ratings_clean.csv
# =============================================================
def load_clean_ratings(path: str) -> pd.DataFrame:
    """
    Đọc file ratings_clean.csv đã được xử lý ở Step 2.

    Parameters
    ----------
    path : str
        Đường dẫn file (ví dụ: data/processed/ratings_clean.csv)

    Returns
    -------
    DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File không tồn tại: {path}")

    df = pd.read_csv(path)
    required_cols = {"userId", "movieId", "rating", "timestamp"}

    if not required_cols.issubset(df.columns):
        raise ValueError(f"ratings_clean.csv thiếu cột cần thiết: {required_cols}")

    return df


# =============================================================
# 2. Encode userId -> user_index
# =============================================================
def encode_users(df: pd.DataFrame):
    """
    Encode userId về index từ 0..n_users-1.

    Parameters
    ----------
    df : DataFrame
        Bảng rating sau cleaning.

    Returns
    -------
    df : DataFrame
        Bảng đã có cột user_index.
    user_mapping : dict
        Bản đồ {original_userId → encoded_index}.
    """
    unique_users = df["userId"].unique()
    user_mapping = {uid: idx for idx, uid in enumerate(unique_users)}

    df["user_index"] = df["userId"].map(user_mapping)
    return df, user_mapping


# =============================================================
# 3. Encode movieId -> movie_index
# =============================================================
def encode_movies(df: pd.DataFrame):
    """
    Encode movieId về index từ 0..n_movies-1.

    Parameters
    ----------
    df : DataFrame

    Returns
    -------
    df : DataFrame
        Bảng đã có cột movie_index.
    item_mapping : dict
        Bản đồ {original_movieId → encoded_index}.
    """
    unique_movies = df["movieId"].unique()
    item_mapping = {mid: idx for idx, mid in enumerate(unique_movies)}

    df["movie_index"] = df["movieId"].map(item_mapping)
    return df, item_mapping


# =============================================================
# 4. Lưu mapping ra file .pkl
# =============================================================
def save_mapping(mapping: dict, path: str):
    """
    Lưu dictionary mapping dưới dạng pickle.
    """
    with open(path, "wb") as f:
        pickle.dump(mapping, f)


# =============================================================
# 5. Lưu bảng ratings_processed.csv
# =============================================================
def save_processed_ratings(df: pd.DataFrame, path: str):
    """
    Lưu file đầu ra chỉ chứa:
    user_index, movie_index, rating, timestamp
    """
    out_df = df[["user_index", "movie_index", "rating", "timestamp"]]
    out_df.to_csv(path, index=False)


# =============================================================
# 6. Hàm chính thực thi toàn bộ Step 3
# =============================================================
def encode_rating_data(
    clean_rating_path="d:/MovieLens-MF-Recommender/data/processed/ratings_clean.csv",
    output_rating_path="d:/MovieLens-MF-Recommender/data/processed/ratings_processed.csv",
    user_mapping_path="d:/MovieLens-MF-Recommender/data/processed/user_mapping.pkl",
    item_mapping_path="d:/MovieLens-MF-Recommender/data/processed/item_mapping.pkl",
):
    """
    Thực hiện toàn bộ STEP 3:
    - Load ratings_clean.csv
    - Encode userId -> user_index
    - Encode movieId -> movie_index
    - Lưu ratings_processed.csv
    - Lưu user_mapping.pkl & item_mapping.pkl
    """

    print(" Loading cleaned ratings...")
    df = load_clean_ratings(clean_rating_path)

    print(" Encoding users...")
    df, user_mapping = encode_users(df)

    print(" Encoding movies...")
    df, item_mapping = encode_movies(df)

    print(" Saving processed ratings...")
    save_processed_ratings(df, output_rating_path)

    print(" Saving user mapping...")
    save_mapping(user_mapping, user_mapping_path)

    print(" Saving item mapping...")
    save_mapping(item_mapping, item_mapping_path)

    print(" DONE — STEP 3 completed.")
    print(f"Users encoded: {len(user_mapping)}")
    print(f"Movies encoded: {len(item_mapping)}")


# =============================================================
# 7. Chạy trực tiếp file
# =============================================================
if __name__ == "__main__":
    encode_rating_data()
