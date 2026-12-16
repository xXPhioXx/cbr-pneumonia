from typing import Any, Dict

import numpy as np

from db.database import DISCRETE_COLS


def _discrete_prob_matrix(
    col_values: np.ndarray, col_vdm: Dict[str, Dict[str, float]], prior: Dict[str, float]
) -> np.ndarray:
    """
    Mengubah array kategori shape (N,) menjadi matriks probabilitas (N, 2)
    dengan urutan kolom [Pr(No), Pr(Yes)].
    """
    n = len(col_values)
    probs = np.empty((n, 2), dtype=np.float32)
    p_prior_no = prior["No"]
    p_prior_yes = prior["Yes"]
    for idx, val in enumerate(col_values):
        entry = col_vdm.get(val)
        if entry is None:
            probs[idx, 0] = p_prior_no
            probs[idx, 1] = p_prior_yes
        else:
            probs[idx, 0] = entry["No"]
            probs[idx, 1] = entry["Yes"]
    return probs


def compute_feature_sq_distances(
    X_q_cont: np.ndarray,
    X_q_disc: np.ndarray,
    X_r_cont: np.ndarray,
    X_r_disc: np.ndarray,
    vdm_table: Dict[str, Any],
) -> np.ndarray:
    """
    Menghitung tensor jarak kuadrat per atribut d_i^2(t, r) secara tervektorisasi.
    - t (query/target): index baris pada axis 0 (shape n_q)
    - r (reference): index kolom pada axis 1 (shape n_r)
    - atribut i: axis 2 (3 kontinu + 9 diskrit = 12)
    Mengembalikan array float32 shape (n_q, n_r, 12).
    """
    n_q = X_q_cont.shape[0]
    n_r = X_r_cont.shape[0]
    n_cont = X_q_cont.shape[1]
    n_disc = len(DISCRETE_COLS)
    M = np.empty((n_q, n_r, n_cont + n_disc), dtype=np.float32)

    # 1. Atribut kontinu: (z_t - z_r)^2
    for i in range(n_cont):
        diff = X_q_cont[:, i : i + 1] - X_r_cont[:, i : i + 1].T
        M[:, :, i] = diff * diff

    # 2. Atribut diskrit: VDM (Persamaan 4 & 6 Gu et al., 2017)
    # vdm_i(t, r) = sum_a (P(y=a|x_{t,i}) - P(y=a|x_{r,i}))^2 * sqrt(sum_a P(y=a|x_{t,i})^2)
    prior = vdm_table["__prior__"]
    for j, col in enumerate(DISCRETE_COLS):
        col_vdm = vdm_table[col]
        P_t = _discrete_prob_matrix(X_q_disc[:, j], col_vdm, prior)  # (n_q, 2)
        P_r = _discrete_prob_matrix(X_r_disc[:, j], col_vdm, prior)  # (n_r, 2)

        diff_p = P_t[:, None, :] - P_r[None, :, :]  # (n_q, n_r, 2)
        sq_diff_sum = np.sum(diff_p * diff_p, axis=2)  # (n_q, n_r)
        norm_t = np.sqrt(np.sum(P_t * P_t, axis=1))[:, None]  # (n_q, 1)
        M[:, :, n_cont + j] = sq_diff_sum * norm_t

    return M


def compute_whvdm_distances(
    X_q_cont: np.ndarray,
    X_q_disc: np.ndarray,
    X_r_cont: np.ndarray,
    X_r_disc: np.ndarray,
    vdm_table: Dict[str, Any],
    weights: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Menghitung matriks jarak WHVDM(t, r) = sqrt(sum_i w_i * d_i^2(t, r))
    dengan chunking agar hemat memori bahkan jika dataset membesar.
    Mengembalikan array float64 shape (n_q, n_r).
    """
    w = np.asarray(weights, dtype=np.float32)
    n_q = X_q_cont.shape[0]
    n_r = X_r_cont.shape[0]
    dists = np.empty((n_q, n_r), dtype=np.float64)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        M_batch = compute_feature_sq_distances(
            X_q_cont[start:end],
            X_q_disc[start:end],
            X_r_cont,
            X_r_disc,
            vdm_table,
        )
        dist_sq = np.maximum(M_batch @ w, 0.0)
        dists[start:end] = np.sqrt(dist_sq)

    return dists