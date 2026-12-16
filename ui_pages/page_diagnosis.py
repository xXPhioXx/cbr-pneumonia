from datetime import datetime
import pandas as pd
import streamlit as st

from core.cbr_engine import retrieve_and_reuse
from db.database import (
    DISCRETE_COLS,
    DISCRETE_OPTIONS,
    FEATURE_DISPLAY_NAMES,
    generate_unique_patient_id,
    get_split_artifact,
    insert_revise_queue_item,
    save_whvdm_log,
)


def render(active_split: str) -> None:
    st.title("Diagnosis Pasien")
    st.caption(
        f"Skenario aktif: {active_split} | Metode: WHVDM + Genetic Algorithm | Pengambilan keputusan: k=3 Majority Voting"
    )

    art = get_split_artifact(active_split)
    if art:
        st.caption(f"Jumlah kasus referensi (data latih): {art['train_count']} kasus")

    if "draft_patient_id" not in st.session_state:
        st.session_state["draft_patient_id"] = generate_unique_patient_id()

    info1, info2 = st.columns(2)
    info1.info(f"ID Pasien Baru: **{st.session_state['draft_patient_id']}**")
    info2.info(f"Waktu Input: **{datetime.now().strftime('%Y-%m-%d %H:%M')}**")

    with st.form("diagnosis_form"):
        st.subheader("Input 12 Atribut Klinis Pasien")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (0-120 tahun)", min_value=0, max_value=120, value=45, step=1)
        oxygen_sat = c2.number_input("Oxygen_saturation (0-100%)", min_value=0, max_value=100, value=94, step=1)
        temperature = c3.number_input(
            "Temperature (30.0-45.0 C)",
            min_value=30.0,
            max_value=45.0,
            value=38.0,
            step=0.1,
            format="%.1f",
        )

        disc_inputs = {}
        cols_grid = st.columns(3)
        for idx, col in enumerate(DISCRETE_COLS):
            disc_inputs[col] = cols_grid[idx % 3].selectbox(
                FEATURE_DISPLAY_NAMES[col],
                options=DISCRETE_OPTIONS[col],
                key=f"diag_input_{col}",
            )

        submit_btn = st.form_submit_button(
            "Proses Diagnosis", type="primary", use_container_width=True
        )

    if submit_btn:
        patient_id = st.session_state["draft_patient_id"]
        features = {
            "age": age,
            "oxygen_saturation": oxygen_sat,
            "temperature": temperature,
            **disc_inputs,
        }

        reuse_res = retrieve_and_reuse(features, split_name=active_split, k=3)
        queue_id = insert_revise_queue_item(
            patient_id=patient_id,
            features=features,
            split_used=active_split,
            predicted_diagnosis=reuse_res["predicted_diagnosis"],
            vote_yes=reuse_res["vote_yes"],
            vote_no=reuse_res["vote_no"],
            top_k_list=reuse_res["top_k"],
        )
        save_whvdm_log(
            queue_id=queue_id,
            patient_id=patient_id,
            split_used=active_split,
            all_distances=reuse_res["all_distances"],
            top_k_list=reuse_res["top_k"],
            ga_weights=reuse_res["ga_weights"],
        )

        st.session_state["last_diagnosis_result"] = {
            "patient_id": patient_id,
            "queue_id": queue_id,
            **reuse_res,
        }
        st.session_state["draft_patient_id"] = generate_unique_patient_id()

    if "last_diagnosis_result" in st.session_state:
        res = st.session_state["last_diagnosis_result"]
        st.divider()
        st.subheader(f"Hasil Diagnosis Pasien {res['patient_id']}")

        pred = res["predicted_diagnosis"]
        r1, r2, r3 = st.columns(3)
        if pred == "Yes":
            r1.error(f"### Prediksi Diagnosis: {pred} (Pneumonia)")
        else:
            r1.success(f"### Prediksi Diagnosis: {pred} (Non-Pneumonia)")

        r2.metric(
            "Hasil Voting (k=3)",
            f"{res['vote_yes']} Yes vs {res['vote_no']} No",
        )
        r3.metric(
            "Dukungan Voting",
            f"{res['winning_votes']} dari {res['k']} suara ({res['voting_support']:.1f}%)",
        )

        st.info(
            f"Kasus {res['patient_id']} telah masuk ke antrean Revise & Retain "
            f"(ID Antrean: #{res['queue_id']}, Status: Pending) untuk ditinjau dokter."
        )

        st.subheader("Top 3 Kasus Terdekat")
        top3_rows = [
            {
                "Peringkat": item["rank"],
                "Case ID": item["id"],
                "PatientID": item["patient_id"],
                "Diagnosis": item["diagnosis"],
                "Nilai WHVDM": round(item["whvdm_distance"], 6),
            }
            for item in res["top_k"]
        ]
        st.dataframe(pd.DataFrame(top3_rows), use_container_width=True, hide_index=True)
        st.caption("Detail jarak terhadap seluruh kasus referensi dapat dilihat di halaman Evaluasi & Log.")