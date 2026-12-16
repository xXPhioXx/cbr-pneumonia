from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from core.ga_optimizer import run_ga_optimization
from core.preprocessing import (
    fit_preprocess_params,
    stratified_split_indices,
    transform_features,
)
from core.whvdm import compute_whvdm_distances


def evaluate_knn(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: Dict[str, Any],
    weights: List[float],
    k: int = 3,
) -> Dict[str, Any]:
    """
    Evaluasi model WHVDM-GA pada Data Uji (Test Set) menggunakan k-NN Majority Voting.
    Secara default k=3 agar selaras dengan konfigurasi Diagnosis Pasien.
    """
    X_tr_c, X_tr_d = transform_features(train_df, params)
    X_te_c, X_te_d = transform_features(test_df, params)

    dists = compute_whvdm_distances(
        X_te_c,
        X_te_d,
        X_tr_c,
        X_tr_d,
        params["vdm_table"],
        np.array(weights, dtype=np.float32),
    )

    # Konversi eksplisit ke NumPy ndarray murni (menghindari PyArrow extension array di Pandas terbaru)
    y_train = np.asarray(train_df["diagnosis"], dtype=str)
    y_test = np.asarray(test_df["diagnosis"], dtype=str)

    k_eff = min(k, len(y_train))
    top_k_idx = np.argsort(dists, axis=1)[:, :k_eff]
    top_k_labels = y_train[top_k_idx]
    yes_votes = np.sum(top_k_labels == "Yes", axis=1)
    no_votes = k_eff - yes_votes
    y_pred = np.where(yes_votes > no_votes, "Yes", "No")

    tp = int(np.sum((y_test == "Yes") & (y_pred == "Yes")))
    tn = int(np.sum((y_test == "No") & (y_pred == "No")))
    fp = int(np.sum((y_test == "No") & (y_pred == "Yes")))
    fn = int(np.sum((y_test == "Yes") & (y_pred == "No")))

    total = tp + tn + fp + fn
    correct_count = tp + tn
    accuracy = correct_count / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sens_x_spec = sensitivity * specificity
    f_measure = (
        (2.0 * precision * sensitivity) / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    yes_mask = y_train == "Yes"
    no_mask = y_train == "No"
    y_true_bin = (y_test == "Yes").astype(int)

    if np.any(yes_mask) and np.any(no_mask) and len(np.unique(y_true_bin)) == 2:
        d_min_yes = np.min(dists[:, yes_mask], axis=1)
        d_min_no = np.min(dists[:, no_mask], axis=1)
        scores = d_min_no / (d_min_yes + d_min_no + 1e-9)
        auc_val = float(roc_auc_score(y_true_bin, scores))
        fpr, tpr, _ = roc_curve(y_true_bin, scores)
        roc_data = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
        }
    else:
        auc_val = 0.0
        roc_data = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

    return {
        "k": int(k_eff),
        "test_count": int(total),
        "correct_count": int(correct_count),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "sens_x_spec": float(sens_x_spec),
        "f_measure": float(f_measure),
        "roc_auc": float(auc_val),
        "roc_curve": roc_data,
    }


def evaluate_1nn(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    params: Dict[str, Any],
    weights: List[float],
) -> Dict[str, Any]:
    return evaluate_knn(train_df, test_df, params, weights, k=1)


def run_benchmark_5_iterations(
    df: pd.DataFrame,
    split_name: str,
    seeds: List[int] = [42, 43, 44, 45, 46],
    k: int = 3,
) -> Dict[str, Any]:
    """
    Menjalankan pengulangan evaluasi pada 5 pembagian data acak terstratifikasi
    (Repeated Random Subsampling) untuk memeriksa kestabilan performa (Mean ± SD).
    """
    iter_records: List[Dict[str, Any]] = []
    metric_keys = [
        "accuracy",
        "sensitivity",
        "specificity",
        "sens_x_spec",
        "precision",
        "f_measure",
        "roc_auc",
    ]

    for seed in seeds:
        train_pos, test_pos = stratified_split_indices(df, split_name, random_state=seed)
        train_df = df.iloc[train_pos].reset_index(drop=True)
        test_df = df.iloc[test_pos].reset_index(drop=True)

        params = fit_preprocess_params(train_df)
        ga_res = run_ga_optimization(train_df, seed=seed)
        metrics = evaluate_knn(train_df, test_df, params, ga_res["weights"], k=k)

        record = {
            "seed": seed,
            "k": k,
            "train_count": len(train_df),
            "test_count": len(test_df),
            "correct_count": metrics["correct_count"],
            "ga_fitness": ga_res["best_fitness"],
            "ga_generations": ga_res["generations_run"],
        }
        for m_key in metric_keys:
            record[m_key] = metrics[m_key]
        iter_records.append(record)

    summary: Dict[str, Dict[str, float]] = {}
    for m_key in metric_keys:
        vals = [r[m_key] for r in iter_records]
        summary[m_key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    return {
        "split_name": split_name,
        "k": int(k),
        "iterations": iter_records,
        "summary": summary,
    }