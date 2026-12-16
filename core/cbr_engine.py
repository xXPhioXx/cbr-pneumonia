from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from core.evaluator import evaluate_knn
from core.ga_optimizer import run_ga_optimization
from core.preprocessing import (
    fit_preprocess_params,
    stratified_split_indices,
    transform_features,
    transform_single_case,
)
from core.whvdm import compute_feature_sq_distances
from db.database import (
    DISCRETE_COLS,
    FEATURE_COLS,
    FEATURE_DISPLAY_NAMES,
    SPLIT_NAMES,
    get_all_cases_df,
    get_all_split_artifacts,
    get_split_artifact,
    get_split_raw_cases_df,
    init_db,
    save_split_results,
    seed_from_csv_if_empty,
    set_metadata,
    update_split_eval_metrics,
)


def sync_and_train_all_splits(
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Stratified Re-Split (seed=42), normalisasi ulang tanpa data leakage,
    optimasi GA 5-fold CV, dan evaluasi k=3 pada Test Set untuk 67:33, 80:20, 70:30.
    """
    df = get_all_cases_df()
    if len(df) == 0:
        raise ValueError("Database kasus kosong. Tidak dapat melakukan sinkronisasi.")

    results: Dict[str, Any] = {}
    total_steps = len(SPLIT_NAMES)

    for idx, split_name in enumerate(SPLIT_NAMES):
        if progress_callback:
            progress_callback(
                f"Melatih & mengevaluasi skenario {split_name}...",
                idx / total_steps,
            )

        train_pos, test_pos = stratified_split_indices(df, split_name, random_state=42)
        train_df = df.iloc[train_pos].reset_index(drop=True)
        test_df = df.iloc[test_pos].reset_index(drop=True)

        params = fit_preprocess_params(train_df)
        ga_res = run_ga_optimization(train_df, seed=42)
        eval_metrics = evaluate_knn(train_df, test_df, params, ga_res["weights"], k=3)

        assignments: List[tuple] = []
        normalized_rows: List[tuple] = []

        for role, subset_df in (("train", train_df), ("test", test_df)):
            X_c, X_d = transform_features(subset_df, params)
            for i in range(len(subset_df)):
                cid = int(subset_df.iloc[i]["id"])
                assignments.append((cid, role))
                normalized_rows.append(
                    (
                        split_name,
                        cid,
                        role,
                        float(X_c[i, 0]),
                        float(X_c[i, 1]),
                        float(X_c[i, 2]),
                        str(X_d[i, 0]),
                        str(X_d[i, 1]),
                        str(X_d[i, 2]),
                        str(X_d[i, 3]),
                        str(X_d[i, 4]),
                        str(X_d[i, 5]),
                        str(X_d[i, 6]),
                        str(X_d[i, 7]),
                        str(X_d[i, 8]),
                        str(subset_df.iloc[i]["diagnosis"]),
                    )
                )

        artifact_payload = {
            "train_count": len(train_df),
            "test_count": len(test_df),
            "median": params["median"],
            "mean": params["mean"],
            "std": params["std"],
            "vdm_table": params["vdm_table"],
            "ga_weights": ga_res["weights"],
            "ga_fitness": ga_res["best_fitness"],
            "ga_generations": ga_res["generations_run"],
            "ga_history": ga_res["history"],
            "eval_metrics": eval_metrics,
        }

        save_split_results(split_name, assignments, normalized_rows, artifact_payload)
        results[split_name] = artifact_payload

    set_metadata("needs_sync", "false")
    set_metadata("pending_changes_count", "0")
    set_metadata("last_sync_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    if progress_callback:
        progress_callback("Sinkronisasi seluruh skenario selesai.", 1.0)

    return results


def ensure_k3_eval_synced() -> None:
    """
    Jika database lama masih menyimpan evaluasi k=1, selaraskan evaluasi Test Set ke k=3
    menggunakan bobot GA & pembagian data yang sudah tersimpan (tanpa melatih ulang GA).
    """
    artifacts = get_all_split_artifacts()
    for split_name, art in artifacts.items():
        if art.get("eval_metrics", {}).get("k") != 3:
            train_df = get_split_raw_cases_df(split_name, "train")
            test_df = get_split_raw_cases_df(split_name, "test")
            if len(train_df) == 0 or len(test_df) == 0:
                continue
            params = {
                "median": art["median"],
                "mean": art["mean"],
                "std": art["std"],
                "vdm_table": art["vdm_table"],
            }
            eval_k3 = evaluate_knn(train_df, test_df, params, art["ga_weights"], k=3)
            update_split_eval_metrics(split_name, eval_k3)


def ensure_system_initialized() -> None:
    init_db()
    seed_from_csv_if_empty()
    artifacts = get_all_split_artifacts()
    if len(artifacts) < len(SPLIT_NAMES):
        sync_and_train_all_splits()
    else:
        ensure_k3_eval_synced()


def retrieve_and_reuse(
    patient_features: Dict[str, Any], split_name: str, k: int = 3
) -> Dict[str, Any]:
    """
    Tahap Retrieve & Reuse:
    - Hitung WHVDM(t, r) ke seluruh Reference Set (train)
    - Ambil Top-k (k=3) untuk Majority Voting
    - Kembalikan juga daftar lengkap jarak semua kasus referensi untuk disimpan di Log WHVDM
    """
    artifact = get_split_artifact(split_name)
    if not artifact:
        raise ValueError(f"Artefak untuk split {split_name} belum tersedia.")

    train_df = get_split_raw_cases_df(split_name, "train")
    params = {
        "median": artifact["median"],
        "mean": artifact["mean"],
        "std": artifact["std"],
        "vdm_table": artifact["vdm_table"],
    }
    weights = np.array(artifact["ga_weights"], dtype=np.float32)

    X_r_c, X_r_d = transform_features(train_df, params)
    X_q_c, X_q_d = transform_single_case(patient_features, params)

    M = compute_feature_sq_distances(X_q_c, X_q_d, X_r_c, X_r_d, params["vdm_table"])
    weighted_sq = M[0] * weights[None, :]
    total_dist_sq = np.maximum(np.sum(weighted_sq, axis=1), 0.0)
    whvdm_dists = np.sqrt(total_dist_sq)

    sorted_indices = np.argsort(whvdm_dists)
    top_indices = sorted_indices[:k]

    all_distances: List[Dict[str, Any]] = []
    for rank, idx in enumerate(sorted_indices, start=1):
        row = train_df.iloc[int(idx)]
        all_distances.append(
            {
                "rank": rank,
                "case_id": int(row["id"]),
                "patient_id": str(row["patient_id"]),
                "diagnosis": str(row["diagnosis"]),
                "whvdm": float(whvdm_dists[int(idx)]),
            }
        )

    top_cases: List[Dict[str, Any]] = []
    vote_yes = 0
    vote_no = 0

    for rank, idx in enumerate(top_indices, start=1):
        row = train_df.iloc[int(idx)]
        diag = str(row["diagnosis"])
        if diag == "Yes":
            vote_yes += 1
        else:
            vote_no += 1

        contrib = {
            FEATURE_DISPLAY_NAMES[col]: float(weighted_sq[int(idx), j])
            for j, col in enumerate(FEATURE_COLS)
        }

        case_info = {
            "rank": rank,
            "id": int(row["id"]),
            "patient_id": str(row["patient_id"]),
            "whvdm_distance": float(whvdm_dists[int(idx)]),
            "diagnosis": diag,
            "age": None if row["age"] is None or np.isnan(row["age"]) else float(row["age"]),
            "oxygen_saturation": (
                None
                if row["oxygen_saturation"] is None or np.isnan(row["oxygen_saturation"])
                else float(row["oxygen_saturation"])
            ),
            "temperature": (
                None
                if row["temperature"] is None or np.isnan(row["temperature"])
                else float(row["temperature"])
            ),
            "contributions": contrib,
        }
        for col in DISCRETE_COLS:
            case_info[col] = str(row[col])
        top_cases.append(case_info)

    predicted_diagnosis = "Yes" if vote_yes > vote_no else "No"
    winning_votes = max(vote_yes, vote_no)
    voting_support = (winning_votes / float(k)) * 100.0

    return {
        "split_used": split_name,
        "predicted_diagnosis": predicted_diagnosis,
        "vote_yes": vote_yes,
        "vote_no": vote_no,
        "winning_votes": winning_votes,
        "k": k,
        "voting_support": float(voting_support),
        "top_k": top_cases,
        "all_distances": all_distances,
        "ga_weights": [float(w) for w in artifact["ga_weights"]],
    }