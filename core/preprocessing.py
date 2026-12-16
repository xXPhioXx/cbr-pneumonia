from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from db.database import CONTINUOUS_COLS, DISCRETE_COLS, DISCRETE_OPTIONS

SPLIT_RATIOS = {
    "67:33": 2.0 / 3.0,
    "80:20": 0.80,
    "70:30": 0.70,
}


def stratified_split_indices(
    df: pd.DataFrame, split_name: str, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membagi indeks baris dataframe secara terstratifikasi berdasarkan kolom diagnosis.
    Mengembalikan (train_positions, test_positions) relatif terhadap df.
    """
    train_ratio = SPLIT_RATIOS[split_name]
    positions = np.arange(len(df))
    y = df["diagnosis"].values
    train_pos, test_pos = train_test_split(
        positions,
        train_size=train_ratio,
        stratify=y,
        random_state=random_state,
    )
    return np.sort(train_pos), np.sort(test_pos)


def fit_preprocess_params(train_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Menghitung seluruh parameter praproses HANYA dari Reference Set (train_df):
    - Median untuk imputasi atribut kontinu
    - Mean & Std (populasi, ddof=0) setelah imputasi
    - Tabel probabilitas kondisional VDM & prior kelas
    """
    medians: Dict[str, float] = {}
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}

    imputed_cont = pd.DataFrame(index=train_df.index)
    for col in CONTINUOUS_COLS:
        series = pd.to_numeric(train_df[col], errors="coerce")
        med = float(series.median())
        if np.isnan(med):
            med = 0.0
        medians[col] = med
        filled = series.fillna(med).astype(float)
        imputed_cont[col] = filled
        means[col] = float(filled.mean())
        stds[col] = float(filled.std(ddof=0))

    y_vals = train_df["diagnosis"].astype(str).values
    n_total = len(train_df)
    n_yes = int(np.sum(y_vals == "Yes"))
    n_no = int(np.sum(y_vals == "No"))

    vdm_table: Dict[str, Any] = {
        "__prior__": {
            "Yes": float(n_yes / n_total) if n_total > 0 else 0.5,
            "No": float(n_no / n_total) if n_total > 0 else 0.5,
        }
    }

    for col in DISCRETE_COLS:
        col_vals = train_df[col].fillna("Unknown").astype(str).values
        categories = set(DISCRETE_OPTIONS[col]).union(set(col_vals))
        col_probs: Dict[str, Dict[str, float]] = {}
        for cat in categories:
            mask = col_vals == cat
            n_iv = int(np.sum(mask))
            if n_iv > 0:
                p_yes = float(np.sum(mask & (y_vals == "Yes")) / n_iv)
                p_no = float(np.sum(mask & (y_vals == "No")) / n_iv)
                col_probs[cat] = {"Yes": p_yes, "No": p_no}
            else:
                # Fallback ke prior probabilitas kelas pada R
                col_probs[cat] = dict(vdm_table["__prior__"])
        vdm_table[col] = col_probs

    return {
        "median": medians,
        "mean": means,
        "std": stds,
        "vdm_table": vdm_table,
    }


def transform_features(
    df: pd.DataFrame, params: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mentransformasi DataFrame menjadi:
    - X_cont: float32 array shape (N, 3) terimputasi + z-score
    - X_disc: object/str array shape (N, 9) kategori diskrit bersih
    """
    medians = params["median"]
    means = params["mean"]
    stds = params["std"]

    n = len(df)
    X_cont = np.zeros((n, len(CONTINUOUS_COLS)), dtype=np.float32)
    for j, col in enumerate(CONTINUOUS_COLS):
        series = pd.to_numeric(df[col], errors="coerce").fillna(medians[col]).astype(float)
        sigma = stds[col]
        if sigma > 0:
            z = (series.values - means[col]) / sigma
        else:
            z = np.zeros(n, dtype=float)
        X_cont[:, j] = z.astype(np.float32)

    X_disc = np.empty((n, len(DISCRETE_COLS)), dtype=object)
    for j, col in enumerate(DISCRETE_COLS):
        vals = df[col].fillna("Unknown").astype(str).str.strip()
        vals = vals.replace({"": "Unknown", "-": "Unknown"})
        X_disc[:, j] = vals.values

    return X_cont, X_disc


def transform_single_case(
    case_dict: Dict[str, Any], params: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    single_df = pd.DataFrame([case_dict])
    return transform_features(single_df, params)