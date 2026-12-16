import json
import os
import random
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(BASE_DIR, "db", "cbr_pneumonia.db")
CSV_PATH = os.path.join(BASE_DIR, "data", "pneumonia_dataset.csv")

CONTINUOUS_COLS = ["age", "oxygen_saturation", "temperature"]
DISCRETE_COLS = [
    "gender",
    "cough",
    "fever",
    "shortness_of_breath",
    "chest_pain",
    "fatigue",
    "confusion",
    "crackles",
    "sputum_color",
]
FEATURE_COLS = CONTINUOUS_COLS + DISCRETE_COLS

FEATURE_DISPLAY_NAMES = {
    "age": "Age",
    "oxygen_saturation": "Oxygen_saturation",
    "temperature": "Temperature",
    "gender": "Gender",
    "cough": "Cough",
    "fever": "Fever",
    "shortness_of_breath": "Shortness_of_breath",
    "chest_pain": "Chest_pain",
    "fatigue": "Fatigue",
    "confusion": "Confusion",
    "crackles": "Crackles",
    "sputum_color": "Sputum_color",
}

DISCRETE_OPTIONS = {
    "gender": ["M", "F", "Unknown"],
    "cough": ["None", "Dry", "Wet", "Bloody", "Unknown"],
    "fever": ["None", "Low", "Moderate", "High", "Unknown"],
    "shortness_of_breath": ["None", "Mild", "Moderate", "Severe", "Unknown"],
    "chest_pain": ["None", "Mild", "Moderate", "Severe", "Unknown"],
    "fatigue": ["None", "Mild", "Moderate", "Severe", "Unknown"],
    "confusion": ["No", "Yes", "Unknown"],
    "crackles": ["No", "Yes", "Unknown"],
    "sputum_color": ["Clear", "Yellow", "Green", "Bloody", "Unknown"],
}

SPLIT_NAMES = ["67:33", "80:20", "70:30"]


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            age REAL,
            oxygen_saturation REAL,
            temperature REAL,
            gender TEXT NOT NULL,
            cough TEXT NOT NULL,
            fever TEXT NOT NULL,
            shortness_of_breath TEXT NOT NULL,
            chest_pain TEXT NOT NULL,
            fatigue TEXT NOT NULL,
            confusion TEXT NOT NULL,
            crackles TEXT NOT NULL,
            sputum_color TEXT NOT NULL,
            diagnosis TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'original',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS revise_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            age REAL,
            oxygen_saturation REAL,
            temperature REAL,
            gender TEXT NOT NULL,
            cough TEXT NOT NULL,
            fever TEXT NOT NULL,
            shortness_of_breath TEXT NOT NULL,
            chest_pain TEXT NOT NULL,
            fatigue TEXT NOT NULL,
            confusion TEXT NOT NULL,
            crackles TEXT NOT NULL,
            sputum_color TEXT NOT NULL,
            split_used TEXT NOT NULL,
            predicted_diagnosis TEXT NOT NULL,
            vote_yes INTEGER NOT NULL,
            vote_no INTEGER NOT NULL,
            top_k_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending',
            final_diagnosis TEXT,
            revise_note TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            reviewed_at TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS diagnosis_whvdm_logs (
            queue_id INTEGER PRIMARY KEY,
            patient_id TEXT NOT NULL,
            split_used TEXT NOT NULL,
            distances_json TEXT NOT NULL,
            top_k_json TEXT NOT NULL,
            ga_weights_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS split_assignments (
            split_name TEXT NOT NULL,
            case_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            PRIMARY KEY (split_name, case_id),
            FOREIGN KEY (case_id) REFERENCES cases(id) ON DELETE CASCADE
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS split_artifacts (
            split_name TEXT PRIMARY KEY,
            train_count INTEGER NOT NULL,
            test_count INTEGER NOT NULL,
            median_json TEXT NOT NULL,
            mean_json TEXT NOT NULL,
            std_json TEXT NOT NULL,
            vdm_table_json TEXT NOT NULL,
            ga_weights_json TEXT NOT NULL,
            ga_fitness REAL NOT NULL,
            ga_generations INTEGER NOT NULL,
            ga_history_json TEXT NOT NULL,
            eval_metrics_json TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS split_normalized_data (
            split_name TEXT NOT NULL,
            case_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            age_z REAL NOT NULL,
            oxygen_z REAL NOT NULL,
            temp_z REAL NOT NULL,
            gender TEXT NOT NULL,
            cough TEXT NOT NULL,
            fever TEXT NOT NULL,
            shortness_of_breath TEXT NOT NULL,
            chest_pain TEXT NOT NULL,
            fatigue TEXT NOT NULL,
            confusion TEXT NOT NULL,
            crackles TEXT NOT NULL,
            sputum_color TEXT NOT NULL,
            diagnosis TEXT NOT NULL,
            PRIMARY KEY (split_name, case_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_5iter_cache (
            split_name TEXT PRIMARY KEY,
            results_json TEXT NOT NULL,
            case_count_at_run INTEGER NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS app_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )

    defaults = {
        "needs_sync": "false",
        "pending_changes_count": "0",
        "last_sync_at": "",
        "active_split": "67:33",
    }
    for k, v in defaults.items():
        cur.execute(
            "INSERT OR IGNORE INTO app_metadata (key, value) VALUES (?, ?)",
            (k, v),
        )

    conn.commit()
    conn.close()


def _clean_float(val: Any) -> Optional[float]:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("", "-", "NULL", "null", "None", "nan", "NaN"):
        return None
    return float(s)


def _clean_discrete(val: Any, col: str) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip()
    if s in ("", "-", "NULL", "null", "None", "nan", "NaN"):
        return "Unknown"
    if s in DISCRETE_OPTIONS[col]:
        return s
    return "Unknown"


def seed_from_csv_if_empty(csv_path: str = CSV_PATH) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM cases")
    count = cur.fetchone()[0]
    if count > 0:
        conn.close()
        return count

    if not os.path.exists(csv_path):
        conn.close()
        raise FileNotFoundError(
            f"Dataset CSV tidak ditemukan di: {csv_path}."
        )

    df = pd.read_csv(csv_path)
    rows_to_insert = []
    for _, row in df.iterrows():
        rows_to_insert.append(
            (
                str(row["PatientID"]).strip(),
                _clean_float(row["Age"]),
                _clean_float(row["Oxygen_saturation"]),
                _clean_float(row["Temperature"]),
                _clean_discrete(row["Gender"], "gender"),
                _clean_discrete(row["Cough"], "cough"),
                _clean_discrete(row["Fever"], "fever"),
                _clean_discrete(row["Shortness_of_breath"], "shortness_of_breath"),
                _clean_discrete(row["Chest_pain"], "chest_pain"),
                _clean_discrete(row["Fatigue"], "fatigue"),
                _clean_discrete(row["Confusion"], "confusion"),
                _clean_discrete(row["Crackles"], "crackles"),
                _clean_discrete(row["Sputum_color"], "sputum_color"),
                str(row["Diagnosis"]).strip(),
                "original",
            )
        )

    cur.executemany(
        """
        INSERT INTO cases (
            patient_id, age, oxygen_saturation, temperature,
            gender, cough, fever, shortness_of_breath, chest_pain,
            fatigue, confusion, crackles, sputum_color, diagnosis, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    inserted = len(rows_to_insert)
    conn.close()
    return inserted


def generate_unique_patient_id() -> str:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT patient_id FROM cases")
    used = {r[0] for r in cur.fetchall()}
    cur.execute("SELECT patient_id FROM revise_queue")
    used.update(r[0] for r in cur.fetchall())
    conn.close()

    for _ in range(10000):
        candidate = f"PNEU{random.randint(1000, 9999)}"
        if candidate not in used:
            return candidate
    while True:
        candidate = f"PNEU{random.randint(10000, 99999)}"
        if candidate not in used:
            return candidate


def get_metadata() -> Dict[str, str]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT key, value FROM app_metadata")
    meta = {row["key"]: row["value"] for row in cur.fetchall()}
    conn.close()
    return meta


def set_metadata(key: str, value: str) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO app_metadata (key, value) VALUES (?, ?)",
        (key, str(value)),
    )
    conn.commit()
    conn.close()


def mark_needs_sync(increment: int = 1) -> None:
    meta = get_metadata()
    current_pending = int(meta.get("pending_changes_count", "0"))
    set_metadata("needs_sync", "true")
    set_metadata("pending_changes_count", str(current_pending + increment))


def get_all_cases_df() -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM cases ORDER BY id ASC", conn)
    conn.close()
    return df


def get_case_count() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM cases")
    c = cur.fetchone()[0]
    conn.close()
    return int(c)


def get_case_by_id(case_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM cases WHERE id = ?", (case_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else None


def insert_case(data: Dict[str, Any], source: str = "manual_crud") -> int:
    conn = get_connection()
    cur = conn.cursor()
    patient_id = data.get("patient_id") or generate_unique_patient_id()
    cur.execute(
        """
        INSERT INTO cases (
            patient_id, age, oxygen_saturation, temperature,
            gender, cough, fever, shortness_of_breath, chest_pain,
            fatigue, confusion, crackles, sputum_color, diagnosis, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            _clean_float(data["age"]),
            _clean_float(data["oxygen_saturation"]),
            _clean_float(data["temperature"]),
            data["gender"],
            data["cough"],
            data["fever"],
            data["shortness_of_breath"],
            data["chest_pain"],
            data["fatigue"],
            data["confusion"],
            data["crackles"],
            data["sputum_color"],
            data["diagnosis"],
            source,
        ),
    )
    new_id = cur.lastrowid
    conn.commit()
    conn.close()
    mark_needs_sync(1)
    return int(new_id)


def update_case(case_id: int, data: Dict[str, Any]) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE cases SET
            age = ?,
            oxygen_saturation = ?,
            temperature = ?,
            gender = ?,
            cough = ?,
            fever = ?,
            shortness_of_breath = ?,
            chest_pain = ?,
            fatigue = ?,
            confusion = ?,
            crackles = ?,
            sputum_color = ?,
            diagnosis = ?
        WHERE id = ?
        """,
        (
            _clean_float(data["age"]),
            _clean_float(data["oxygen_saturation"]),
            _clean_float(data["temperature"]),
            data["gender"],
            data["cough"],
            data["fever"],
            data["shortness_of_breath"],
            data["chest_pain"],
            data["fatigue"],
            data["confusion"],
            data["crackles"],
            data["sputum_color"],
            data["diagnosis"],
            case_id,
        ),
    )
    conn.commit()
    conn.close()
    mark_needs_sync(1)


def delete_case(case_id: int) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM split_assignments WHERE case_id = ?", (case_id,))
    cur.execute("DELETE FROM split_normalized_data WHERE case_id = ?", (case_id,))
    cur.execute("DELETE FROM cases WHERE id = ?", (case_id,))
    conn.commit()
    conn.close()
    mark_needs_sync(1)


def insert_revise_queue_item(
    patient_id: str,
    features: Dict[str, Any],
    split_used: str,
    predicted_diagnosis: str,
    vote_yes: int,
    vote_no: int,
    top_k_list: List[Dict[str, Any]],
) -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO revise_queue (
            patient_id, age, oxygen_saturation, temperature,
            gender, cough, fever, shortness_of_breath, chest_pain,
            fatigue, confusion, crackles, sputum_color,
            split_used, predicted_diagnosis, vote_yes, vote_no, top_k_json, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending')
        """,
        (
            patient_id,
            _clean_float(features["age"]),
            _clean_float(features["oxygen_saturation"]),
            _clean_float(features["temperature"]),
            features["gender"],
            features["cough"],
            features["fever"],
            features["shortness_of_breath"],
            features["chest_pain"],
            features["fatigue"],
            features["confusion"],
            features["crackles"],
            features["sputum_color"],
            split_used,
            predicted_diagnosis,
            int(vote_yes),
            int(vote_no),
            json.dumps(top_k_list),
        ),
    )
    qid = cur.lastrowid
    conn.commit()
    conn.close()
    return int(qid)


def save_whvdm_log(
    queue_id: int,
    patient_id: str,
    split_used: str,
    all_distances: List[Dict[str, Any]],
    top_k_list: List[Dict[str, Any]],
    ga_weights: List[float],
) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR REPLACE INTO diagnosis_whvdm_logs (
            queue_id, patient_id, split_used, distances_json, top_k_json, ga_weights_json
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            int(queue_id),
            patient_id,
            split_used,
            json.dumps(all_distances),
            json.dumps(top_k_list),
            json.dumps(ga_weights),
        ),
    )
    conn.commit()
    conn.close()


def get_whvdm_log(queue_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM diagnosis_whvdm_logs WHERE queue_id = ?", (int(queue_id),))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "queue_id": row["queue_id"],
        "patient_id": row["patient_id"],
        "split_used": row["split_used"],
        "distances": json.loads(row["distances_json"]),
        "top_k": json.loads(row["top_k_json"]),
        "ga_weights": json.loads(row["ga_weights_json"]),
        "created_at": row["created_at"],
    }


def get_revise_queue_df(status: Optional[str] = None) -> pd.DataFrame:
    conn = get_connection()
    if status:
        df = pd.read_sql_query(
            "SELECT * FROM revise_queue WHERE status = ? ORDER BY id DESC",
            conn,
            params=(status,),
        )
    else:
        df = pd.read_sql_query("SELECT * FROM revise_queue ORDER BY id DESC", conn)
    conn.close()
    return df


def resolve_revise_item(
    queue_id: int,
    action: str,
    final_diagnosis: Optional[str] = None,
    revise_note: str = "",
) -> Optional[int]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM revise_queue WHERE id = ?", (queue_id,))
    row = cur.fetchone()
    if not row:
        conn.close()
        return None
    item = dict(row)

    new_case_id = None
    if action in ("Approved", "Edited"):
        diag = item["predicted_diagnosis"] if action == "Approved" else final_diagnosis
        cur.execute(
            """
            INSERT INTO cases (
                patient_id, age, oxygen_saturation, temperature,
                gender, cough, fever, shortness_of_breath, chest_pain,
                fatigue, confusion, crackles, sputum_color, diagnosis, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'retained')
            """,
            (
                item["patient_id"],
                item["age"],
                item["oxygen_saturation"],
                item["temperature"],
                item["gender"],
                item["cough"],
                item["fever"],
                item["shortness_of_breath"],
                item["chest_pain"],
                item["fatigue"],
                item["confusion"],
                item["crackles"],
                item["sputum_color"],
                diag,
            ),
        )
        new_case_id = int(cur.lastrowid)
        cur.execute(
            """
            UPDATE revise_queue
            SET status = ?, final_diagnosis = ?, revise_note = ?, reviewed_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (action, diag, revise_note, queue_id),
        )
        conn.commit()
        conn.close()
        mark_needs_sync(1)
    else:
        cur.execute(
            """
            UPDATE revise_queue
            SET status = 'Rejected', final_diagnosis = NULL, revise_note = ?, reviewed_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (revise_note, queue_id),
        )
        conn.commit()
        conn.close()

    return new_case_id


def save_split_results(
    split_name: str,
    assignments: List[Tuple[int, str]],
    normalized_rows: List[Tuple[Any, ...]],
    artifacts: Dict[str, Any],
) -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("DELETE FROM split_assignments WHERE split_name = ?", (split_name,))
    cur.executemany(
        "INSERT INTO split_assignments (split_name, case_id, role) VALUES (?, ?, ?)",
        [(split_name, int(cid), role) for cid, role in assignments],
    )

    cur.execute("DELETE FROM split_normalized_data WHERE split_name = ?", (split_name,))
    cur.executemany(
        """
        INSERT INTO split_normalized_data (
            split_name, case_id, role, age_z, oxygen_z, temp_z,
            gender, cough, fever, shortness_of_breath, chest_pain,
            fatigue, confusion, crackles, sputum_color, diagnosis
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        normalized_rows,
    )

    cur.execute(
        """
        INSERT OR REPLACE INTO split_artifacts (
            split_name, train_count, test_count,
            median_json, mean_json, std_json, vdm_table_json,
            ga_weights_json, ga_fitness, ga_generations, ga_history_json,
            eval_metrics_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """,
        (
            split_name,
            int(artifacts["train_count"]),
            int(artifacts["test_count"]),
            json.dumps(artifacts["median"]),
            json.dumps(artifacts["mean"]),
            json.dumps(artifacts["std"]),
            json.dumps(artifacts["vdm_table"]),
            json.dumps(artifacts["ga_weights"]),
            float(artifacts["ga_fitness"]),
            int(artifacts["ga_generations"]),
            json.dumps(artifacts["ga_history"]),
            json.dumps(artifacts["eval_metrics"]),
        ),
    )

    conn.commit()
    conn.close()


def update_split_eval_metrics(split_name: str, eval_metrics: Dict[str, Any]) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE split_artifacts
        SET eval_metrics_json = ?, updated_at = CURRENT_TIMESTAMP
        WHERE split_name = ?
        """,
        (json.dumps(eval_metrics), split_name),
    )
    conn.commit()
    conn.close()


def get_split_artifact(split_name: str) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM split_artifacts WHERE split_name = ?", (split_name,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    return {
        "split_name": d["split_name"],
        "train_count": d["train_count"],
        "test_count": d["test_count"],
        "median": json.loads(d["median_json"]),
        "mean": json.loads(d["mean_json"]),
        "std": json.loads(d["std_json"]),
        "vdm_table": json.loads(d["vdm_table_json"]),
        "ga_weights": json.loads(d["ga_weights_json"]),
        "ga_fitness": d["ga_fitness"],
        "ga_generations": d["ga_generations"],
        "ga_history": json.loads(d["ga_history_json"]),
        "eval_metrics": json.loads(d["eval_metrics_json"]),
        "updated_at": d["updated_at"],
    }


def get_all_split_artifacts() -> Dict[str, Dict[str, Any]]:
    res = {}
    for s in SPLIT_NAMES:
        art = get_split_artifact(s)
        if art:
            res[s] = art
    return res


def get_split_normalized_df(split_name: str, role: Optional[str] = None) -> pd.DataFrame:
    conn = get_connection()
    if role:
        df = pd.read_sql_query(
            """
            SELECT sn.*, c.patient_id
            FROM split_normalized_data sn
            JOIN cases c ON sn.case_id = c.id
            WHERE sn.split_name = ? AND sn.role = ?
            ORDER BY sn.case_id ASC
            """,
            conn,
            params=(split_name, role),
        )
    else:
        df = pd.read_sql_query(
            """
            SELECT sn.*, c.patient_id
            FROM split_normalized_data sn
            JOIN cases c ON sn.case_id = c.id
            WHERE sn.split_name = ?
            ORDER BY sn.role DESC, sn.case_id ASC
            """,
            conn,
            params=(split_name,),
        )
    conn.close()
    return df


def get_split_raw_cases_df(split_name: str, role: str) -> pd.DataFrame:
    conn = get_connection()
    df = pd.read_sql_query(
        """
        SELECT c.*
        FROM cases c
        JOIN split_assignments sa ON c.id = sa.case_id
        WHERE sa.split_name = ? AND sa.role = ?
        ORDER BY c.id ASC
        """,
        conn,
        params=(split_name, role),
    )
    conn.close()
    return df


def save_benchmark_5iter(split_name: str, results: Dict[str, Any], case_count: int) -> None:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR REPLACE INTO benchmark_5iter_cache (
            split_name, results_json, case_count_at_run, updated_at
        ) VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        """,
        (split_name, json.dumps(results), int(case_count)),
    )
    conn.commit()
    conn.close()


def get_benchmark_5iter_all() -> Dict[str, Dict[str, Any]]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM benchmark_5iter_cache")
    rows = cur.fetchall()
    conn.close()
    out = {}
    for r in rows:
        out[r["split_name"]] = {
            "results": json.loads(r["results_json"]),
            "case_count_at_run": r["case_count_at_run"],
            "updated_at": r["updated_at"],
        }
    return out


def reset_database_to_csv(csv_path: str = CSV_PATH) -> int:
    conn = get_connection()
    cur = conn.cursor()

    for tbl in (
        "diagnosis_whvdm_logs",
        "split_assignments",
        "split_normalized_data",
        "split_artifacts",
        "benchmark_5iter_cache",
        "revise_queue",
        "cases",
    ):
        cur.execute(f"DELETE FROM {tbl}")

    try:
        cur.execute("DELETE FROM sqlite_sequence WHERE name IN ('cases', 'revise_queue')")
    except sqlite3.OperationalError:
        pass

    cur.execute("INSERT OR REPLACE INTO app_metadata (key, value) VALUES ('needs_sync', 'false')")
    cur.execute("INSERT OR REPLACE INTO app_metadata (key, value) VALUES ('pending_changes_count', '0')")
    cur.execute("INSERT OR REPLACE INTO app_metadata (key, value) VALUES ('last_sync_at', '')")
    cur.execute("INSERT OR REPLACE INTO app_metadata (key, value) VALUES ('active_split', '67:33')")

    conn.commit()
    conn.close()

    return seed_from_csv_if_empty(csv_path)