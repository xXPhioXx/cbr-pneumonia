from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from core.preprocessing import fit_preprocess_params, transform_features
from core.whvdm import compute_feature_sq_distances

POP_SIZE = 20
MAX_GENERATIONS = 2000
STAGNATION_PATIENCE = 20
CROSSOVER_RATE = 0.80
MUTATION_RATE = 0.05
N_FEATURES = 12


def _normalize_weights(w: np.ndarray) -> np.ndarray:
    s = float(np.sum(w))
    if s <= 0.0:
        return np.full(len(w), 1.0 / len(w), dtype=np.float32)
    return (w / s).astype(np.float32)


def _precompute_5fold_tensors(
    ref_df: pd.DataFrame, seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Membagi Reference Set R menjadi 5 fold terstratifikasi secara ketat (bebas data leakage).
    Setiap fold menghitung median, z-score, dan tabel VDM hanya dari R_train^(f).
    Mengembalikan list [(M_f, y_train_f_int, y_val_f_int), ...] untuk 5 fold.
    """
    y_all = (ref_df["diagnosis"].values == "Yes").astype(np.int8)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for train_idx, val_idx in skf.split(np.zeros(len(ref_df)), y_all):
        fold_train_df = ref_df.iloc[train_idx]
        fold_val_df = ref_df.iloc[val_idx]

        params_f = fit_preprocess_params(fold_train_df)
        X_tr_c, X_tr_d = transform_features(fold_train_df, params_f)
        X_va_c, X_va_d = transform_features(fold_val_df, params_f)

        M_f = compute_feature_sq_distances(
            X_va_c, X_va_d, X_tr_c, X_tr_d, params_f["vdm_table"]
        )
        y_tr = y_all[train_idx]
        y_va = y_all[val_idx]
        folds_data.append((M_f, y_tr, y_va))

    return folds_data


def _evaluate_population(
    pop: np.ndarray,
    folds_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    total_ref: int,
) -> np.ndarray:
    """
    Mengevaluasi seluruh 20 kromosom sekaligus menggunakan perkalian tensor vektorisasi.
    pop: shape (20, 12) float32
    Mengembalikan fitness array shape (20,) float64.
    """
    W_T = pop.T  # (12, 20)
    correct_counts = np.zeros(pop.shape[0], dtype=np.int64)

    for M_f, y_tr, y_va in folds_data:
        # dist_sq_all: shape (n_val, n_train, 20)
        dist_sq_all = M_f @ W_T
        nearest_idx = np.argmin(dist_sq_all, axis=1)  # (n_val, 20)
        preds = y_tr[nearest_idx]  # (n_val, 20)
        correct_counts += np.sum(preds == y_va[:, None], axis=0)

    return correct_counts.astype(np.float64) / float(total_ref)


def run_ga_optimization(ref_df: pd.DataFrame, seed: int = 42) -> Dict[str, Any]:
    """
    Menjalankan Genetic Algorithm (Gu et al., 2017) dengan 5-fold CV ketat
    untuk menemukan vektor bobot optimal w = (w_1, ..., w_12).
    """
    rng = np.random.default_rng(seed)
    folds_data = _precompute_5fold_tensors(ref_df, seed=seed)
    total_ref = len(ref_df)

    # Inisialisasi populasi acak seragam [0, 1] lalu normalisasi
    pop = rng.random((POP_SIZE, N_FEATURES)).astype(np.float32)
    for i in range(POP_SIZE):
        pop[i] = _normalize_weights(pop[i])

    fitnesses = _evaluate_population(pop, folds_data, total_ref)
    best_idx = int(np.argmax(fitnesses))
    best_fitness = float(fitnesses[best_idx])
    best_weights = pop[best_idx].copy()

    history_best: List[float] = [best_fitness]
    history_mean: List[float] = [float(np.mean(fitnesses))]

    stagnation_count = 0
    generations_run = 0

    for gen in range(1, MAX_GENERATIONS + 1):
        generations_run = gen
        new_pop: List[np.ndarray] = []

        # 1. Elitisme: salin 1 kromosom terbaik utuh
        elite_idx = int(np.argmax(fitnesses))
        new_pop.append(pop[elite_idx].copy())

        # 2. Peluang seleksi Roulette-wheel
        total_fit = float(np.sum(fitnesses))
        if total_fit > 0.0:
            probs = fitnesses / total_fit
        else:
            probs = np.full(POP_SIZE, 1.0 / POP_SIZE, dtype=np.float64)

        # 3. Seleksi, Uniform Crossover (0.80), dan Uniform Mutation (0.05)
        while len(new_pop) < POP_SIZE:
            p_indices = rng.choice(POP_SIZE, size=2, replace=True, p=probs)
            p1 = pop[p_indices[0]].copy()
            p2 = pop[p_indices[1]].copy()

            if rng.random() < CROSSOVER_RATE:
                mask = rng.random(N_FEATURES) < 0.5
                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)
            else:
                c1 = p1
                c2 = p2

            for child in (c1, c2):
                mut_mask = rng.random(N_FEATURES) < MUTATION_RATE
                if np.any(mut_mask):
                    child[mut_mask] = rng.random(int(np.sum(mut_mask))).astype(np.float32)
                child = _normalize_weights(child)
                new_pop.append(child)
                if len(new_pop) >= POP_SIZE:
                    break

        pop = np.vstack(new_pop).astype(np.float32)
        fitnesses = _evaluate_population(pop, folds_data, total_ref)

        gen_best_idx = int(np.argmax(fitnesses))
        gen_best_fit = float(fitnesses[gen_best_idx])

        if gen_best_fit > best_fitness + 1e-12:
            best_fitness = gen_best_fit
            best_weights = pop[gen_best_idx].copy()
            stagnation_count = 0
        else:
            stagnation_count += 1

        history_best.append(best_fitness)
        history_mean.append(float(np.mean(fitnesses)))

        if stagnation_count >= STAGNATION_PATIENCE:
            break

    # Normalisasi presisi float64 agar sum(w) == 1.0
    w_final = best_weights.astype(np.float64)
    w_final = w_final / np.sum(w_final)

    return {
        "weights": [float(x) for x in w_final],
        "best_fitness": float(best_fitness),
        "generations_run": int(generations_run),
        "history": {
            "best_fitness": history_best,
            "mean_fitness": history_mean,
        },
    }