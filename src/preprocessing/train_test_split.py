# src/preprocessing/train_test_split.py

import os
import pickle
import numpy as np
from scipy.sparse import load_npz


# =============================================================
# 1. Load sparse matrix
# =============================================================
def load_sparse_matrix(path: str):
    """
    Load sparse_matrix.npz đã tạo từ Step 4.
    Dạng: CSR matrix (n_users × n_items)

    Parameters
    ----------
    path : str
        Đường dẫn sparse_matrix.npz

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File không tồn tại: {path}")

    print(f" Loading sparse matrix from {path}")
    mat = load_npz(path)
    print("  ✔ Loaded.")
    print(f"  Shape = {mat.shape}, nnz = {mat.nnz}")

    return mat


# =============================================================
# 2. Split train–test theo Leave-One-Out
# =============================================================
def leave_one_out_split(mat):
    """
    Thực hiện Leave-One-Out per user:
        - Mỗi user chọn 1 item cuối cùng (hoặc ngẫu nhiên) làm test.
        - Các item còn lại → train.

    Parameters
    ----------
    mat : csr_matrix
        Ma trận user–item (rating)

    Returns
    -------
    train_data : dict
        Danh sách interaction của train
        {
            "user_index": [],
            "item_index": [],
            "rating": []
        }

    test_data : dict
        Test set dạng:
        {
            user_index: (item_index, rating)
        }
    """

    n_users, _ = mat.shape
    train_users = []
    train_items = []
    train_ratings = []

    test_data = {}  # mỗi user → 1 test item

    print(" Performing Leave-One-Out split...")

    for user in range(n_users):
        # Lấy tất cả item mà user rating
        start, end = mat.indptr[user], mat.indptr[user+1]
        item_indices = mat.indices[start:end]
        rating_values = mat.data[start:end]

        if len(item_indices) == 0:
            # User không có rating → bỏ qua
            continue

        # Chọn 1 test item: ở đây lấy item cuối cùng
        test_item = item_indices[-1]
        test_rating = rating_values[-1]

        test_data[user] = (int(test_item), float(test_rating))

        # Phần còn lại vào train
        if len(item_indices) > 1:
            for i in range(len(item_indices) - 1):
                train_users.append(user)
                train_items.append(int(item_indices[i]))
                train_ratings.append(float(rating_values[i]))

    print("   DONE split!")
    print(f"  Train interactions = {len(train_users)}")
    print(f"  Test users = {len(test_data)}")

    train_data = {
        "user_index": train_users,
        "item_index": train_items,
        "rating": train_ratings
    }

    return train_data, test_data


# =============================================================
# 3. Save output to pickle
# =============================================================
def save_pickle(data, path: str):
    """
    Lưu object Python thành file pickle.

    Parameters
    ----------
    data : object
    path : str
    """
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"  ✔ Saved: {path}")


# =============================================================
# 4. Thực thi toàn bộ STEP 5
# =============================================================
def generate_train_test_split(
    matrix_path="d:/MovieLens-MF-Recommender/data/processed/sparse_matrix.npz",
    train_out="d:/MovieLens-MF-Recommender/data/processed/train_data.pkl",
    test_out="d:/MovieLens-MF-Recommender/data/processed/test_data.pkl"
):
    """
    Thực hiện toàn bộ STEP 5:
        - Load sparse_matrix.npz
        - Train–test split (Leave-One-Out)
        - Lưu train_data.pkl và test_data.pkl
    """

    print(" STEP 5: Train-Test Split")

    # Load matrix
    mat = load_sparse_matrix(matrix_path)

    # Split
    train_data, test_data = leave_one_out_split(mat)

    # Save output
    save_pickle(train_data, train_out)
    save_pickle(test_data, test_out)

    print(" DONE — Step 5 complete!")


# =============================================================
# 5. Chạy trực tiếp file
# =============================================================
if __name__ == "__main__":
    generate_train_test_split()
