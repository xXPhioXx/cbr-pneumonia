import json
import pandas as pd
import streamlit as st

from core.cbr_engine import sync_and_train_all_splits
from db.database import (
    get_metadata,
    get_revise_queue_df,
    resolve_revise_item,
)


def render(active_split: str) -> None:
    st.title("Revise & Retain")
    st.caption("Validasi klinis kasus hasil diagnosis sebelum disimpan permanen ke basis kasus.")

    meta = get_metadata()
    needs_sync = meta.get("needs_sync", "false") == "true"
    pending_changes = int(meta.get("pending_changes_count", "0"))

    if needs_sync:
        st.warning(
            f"Terdapat {pending_changes} perubahan data yang belum disinkronkan. "
            "Selesaikan peninjauan kasus terlebih dahulu, lalu tekan tombol di bawah satu kali."
        )
        if st.button(
            "Terapkan Re-Split & Latih Ulang Semua Skenario",
            type="primary",
            use_container_width=True,
            key="page3_sync_btn",
        ):
            prog = st.progress(0.0, text="Memulai sinkronisasi...")
            sync_and_train_all_splits(
                progress_callback=lambda msg, p: prog.progress(p, text=msg)
            )
            prog.empty()
            st.success("Seluruh skenario telah di-re-split dan dilatih ulang.")
            st.rerun()

    pending_df = get_revise_queue_df(status="Pending")
    history_df = get_revise_queue_df()
    history_df = history_df[history_df["status"] != "Pending"]

    tab_pending, tab_history = st.tabs(
        [f"Antrean Pending ({len(pending_df)})", f"Riwayat Keputusan ({len(history_df)})"]
    )

    with tab_pending:
        if len(pending_df) == 0:
            st.info("Tidak ada kasus dalam antrean Pending.")
        else:
            for _, row in pending_df.iterrows():
                qid = int(row["id"])
                pid = row["patient_id"]
                pred = row["predicted_diagnosis"]
                with st.container(border=True):
                    h1, h2, h3 = st.columns([2, 2, 2])
                    h1.markdown(f"**{pid}** (Antrean #{qid})")
                    h2.markdown(f"**Prediksi Sistem:** {pred} ({row['vote_yes']} Yes vs {row['vote_no']} No)")
                    h3.markdown(f"**Split:** {row['split_used']} | **Masuk:** {row['created_at']}")

                    attr_df = pd.DataFrame(
                        [
                            {
                                "Age": row["age"],
                                "Oxygen_saturation": row["oxygen_saturation"],
                                "Temperature": row["temperature"],
                                "Gender": row["gender"],
                                "Cough": row["cough"],
                                "Fever": row["fever"],
                                "Shortness_of_breath": row["shortness_of_breath"],
                                "Chest_pain": row["chest_pain"],
                                "Fatigue": row["fatigue"],
                                "Confusion": row["confusion"],
                                "Crackles": row["crackles"],
                                "Sputum_color": row["sputum_color"],
                            }
                        ]
                    )
                    st.dataframe(attr_df, use_container_width=True, hide_index=True)

                    with st.expander("Lihat Top 3 Kasus Referensi"):
                        top_k = json.loads(row["top_k_json"])
                        top_summary = [
                            {
                                "Peringkat": x["rank"],
                                "Case ID": x["id"],
                                "PatientID": x["patient_id"],
                                "Diagnosis": x["diagnosis"],
                                "Nilai WHVDM": round(x["whvdm_distance"], 6),
                            }
                            for x in top_k
                        ]
                        st.dataframe(pd.DataFrame(top_summary), use_container_width=True, hide_index=True)

                    note_val = st.text_input(
                        "Catatan Revisi (Opsional)",
                        key=f"note_{qid}",
                        placeholder="Contoh: Dikonfirmasi berdasarkan hasil pemeriksaan klinis",
                    )

                    b1, b2, b3 = st.columns([1.2, 2.2, 1.2])
                    with b1:
                        if st.button(
                            f"Approve ({pred})",
                            key=f"app_{qid}",
                            type="primary",
                            use_container_width=True,
                        ):
                            resolve_revise_item(qid, "Approved", revise_note=note_val)
                            st.success(f"{pid} disetujui dan masuk ke basis kasus.")
                            st.rerun()

                    with b2:
                        ec1, ec2 = st.columns([1, 1.5])
                        gt_choice = ec1.selectbox(
                            "Ground Truth",
                            options=["Yes", "No"],
                            index=0 if pred == "No" else 1,
                            key=f"gt_{qid}",
                            label_visibility="collapsed",
                        )
                        if ec2.button(
                            f"Edit ke '{gt_choice}'",
                            key=f"edt_{qid}",
                            use_container_width=True,
                        ):
                            resolve_revise_item(
                                qid, "Edited", final_diagnosis=gt_choice, revise_note=note_val
                            )
                            st.success(f"{pid} direvisi ke '{gt_choice}' dan masuk ke basis kasus.")
                            st.rerun()

                    with b3:
                        if st.button(
                            "Reject",
                            key=f"rej_{qid}",
                            use_container_width=True,
                        ):
                            resolve_revise_item(qid, "Rejected", revise_note=note_val)
                            st.info(f"{pid} ditolak (tidak masuk ke basis kasus).")
                            st.rerun()

    with tab_history:
        if len(history_df) == 0:
            st.info("Belum ada riwayat keputusan dokter.")
        else:
            cols_show = [
                "id",
                "patient_id",
                "split_used",
                "predicted_diagnosis",
                "status",
                "final_diagnosis",
                "revise_note",
                "created_at",
                "reviewed_at",
            ]
            st.dataframe(history_df[cols_show], use_container_width=True, hide_index=True)