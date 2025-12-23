# from scipy.sparse import load_npz

# mat = load_npz("d:/MovieLens-MF-Recommender/data/processed/sparse_matrix.npz")
# print(mat.shape)
# print(mat.nnz)   # số ratings
# Load model
import numpy as np, pickle
model = pickle.load(open("D:/MovieLens-MF-Recommender/models/mf_model.pkl", "rb"))
P, Q = model["P"], model["Q"]

# Predict rating user 0 cho item 0
pred = np.dot(P[0], Q[0])
print(pred)


