import json
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.evaluator import run_benchmark_5_iterations
from db.database import (
    FEATURE_COLS,
    FEATURE_DISPLAY_NAMES,
    SPLIT_NAMES,
    get_all_cases_df,
    get_all_split_artifacts,
    get_benchmark_5iter_all,
    get_case_count,
    get_revise_queue_df,
    get_whvdm_log,
    save_benchmark_5iter,
)


def render(active_split: str) -> None:
    st.title("Evaluasi & Log Perhitungan")
    st.caption("Evaluasi performa model pada data uji dan pemeriksaan log teknis GA serta WHVDM.")

    artifacts = get_all_split_artifacts()

    tab_eval, tab_ga, tab_whvdm = st.tabs(
        ["Evaluasi Model (k=3)", "Log GA", "Log WHVDM"]
    )

    # ==========================================================
    # TAB 1: EVALUASI MODEL RINGKAS (k=3)
    # ==========================================================
    with tab_eval:
        st.subheader("Performa Klasifikasi pada Data Uji (Konfigurasi Diagnosis: k=3 Majority Voting)")
        st.caption(
            "Seluruh angka di bawah diukur pada data uji (Test Set) yang tidak digunakan saat melatih model."
        )

        summary_rows = []
        for s in SPLIT_NAMES:
            art = artifacts.get(s)
            if not art:
                continue
            em = art["eval_metrics"]
            test_n = em.get("test_count", art["test_count"])
            correct_n = em.get("correct_count", em["tp"] + em["tn"])
            summary_rows.append(
                {
                    "Skenario Split": s,
                    "Data Latih": art["train_count"],
                    "Data Uji": test_n,
                    "Prediksi Benar": f"{correct_n} / {test_n}",
                    "Accuracy": f"{em['accuracy'] * 100:.2f}%",
                    "Sensitivity": f"{em['sensitivity'] * 100:.2f}%",
                    "Specificity": f"{em['specificity'] * 100:.2f}%",
                }
            )

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        with st.expander("Detail Opsional: Confusion Matrix per Skenario Split", expanded=False):
            cm_split = st.selectbox(
                "Pilih Skenario Split",
                options=SPLIT_NAMES,
                index=SPLIT_NAMES.index(active_split) if active_split in SPLIT_NAMES else 0,
                key="cm_split_select",
            )
            art = artifacts.get(cm_split)
            if art:
                em = art["eval_metrics"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("True Positive (TP)", em["tp"])
                c2.metric("True Negative (TN)", em["tn"])
                c3.metric("False Positive (FP)", em["fp"])
                c4.metric("False Negative (FN)", em["fn"])

                cm_z = [[em["tp"], em["fn"]], [em["fp"], em["tn"]]]
                cm_text = [
                    [f"TP: {em['tp']}", f"FN: {em['fn']}"],
                    [f"FP: {em['fp']}", f"TN: {em['tn']}"],
                ]
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm_z,
                        x=["Prediksi: Yes", "Prediksi: No"],
                        y=["Aktual: Yes", "Aktual: No"],
                        text=cm_text,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=False,
                    )
                )
                fig_cm.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
                st.plotly_chart(fig_cm, use_container_width=True)

        with st.expander("Evaluasi Lanjutan (Opsional): Pengulangan 5 Split Acak (Mean ± SD)", expanded=False):
            st.caption(
                "Menjalankan evaluasi ulang k=3 pada 5 pembagian data acak terstratifikasi (seed 42-46) "
                "untuk melihat kestabilan performa ketika komposisi split berubah (bukan perbandingan dengan algoritma lain)."
            )
            current_count = get_case_count()
            cached_bench = get_benchmark_5iter_all()

            if st.button("Jalankan Evaluasi Lanjutan 5 Iterasi", key="run_bench_btn"):
                df_cases = get_all_cases_df()
                prog = st.progress(0.0, text="Memulai evaluasi lanjutan...")
                for i, s_name in enumerate(SPLIT_NAMES):
                    prog.progress(i / len(SPLIT_NAMES), text=f"Memproses 5 iterasi split {s_name}...")
                    res_b = run_benchmark_5_iterations(df_cases, s_name, seeds=[42, 43, 44, 45, 46], k=3)
                    save_benchmark_5iter(s_name, res_b, current_count)
                prog.progress(1.0, text="Selesai.")
                prog.empty()
                cached_bench = get_benchmark_5iter_all()
                st.success("Evaluasi lanjutan selesai dan disimpan ke cache.")

            if cached_bench:
                agg_rows = []
                for s_name in SPLIT_NAMES:
                    if s_name not in cached_bench:
                        continue
                    item = cached_bench[s_name]
                    summ = item["results"]["summary"]
                    agg_rows.append(
                        {
                            "Skenario Split": s_name,
                            "Jumlah Data": item["case_count_at_run"],
                            "Accuracy Mean (SD)": f"{summ['accuracy']['mean']*100:.2f}% ({summ['accuracy']['std']*100:.2f}%)",
                            "Sensitivity Mean (SD)": f"{summ['sensitivity']['mean']*100:.2f}% ({summ['sensitivity']['std']*100:.2f}%)",
                            "Specificity Mean (SD)": f"{summ['specificity']['mean']*100:.2f}% ({summ['specificity']['std']*100:.2f}%)",
                        }
                    )
                st.dataframe(pd.DataFrame(agg_rows), use_container_width=True, hide_index=True)

    # ==========================================================
    # TAB 2: LOG GA (TANPA HITUNG ULANG)
    # ==========================================================
    with tab_ga:
        st.subheader("Log Optimasi Genetic Algorithm (GA)")
        st.caption(
            "Menampilkan riwayat fitness 5-Fold Cross-Validation (1-NN) yang tersimpan dari proses pelatihan terakhir tanpa menjalankan GA ulang."
        )

        ga_split = st.selectbox(
            "Pilih Skenario Split",
            options=SPLIT_NAMES,
            index=SPLIT_NAMES.index(active_split) if active_split in SPLIT_NAMES else 0,
            key="log_ga_split",
        )
        art_ga = artifacts.get(ga_split)
        if not art_ga:
            st.warning("Data optimasi GA belum tersedia.")
        else:
            g1, g2, g3 = st.columns(3)
            g1.metric("Best Fitness CV (Akurasi 5-Fold 1-NN)", f"{art_ga['ga_fitness'] * 100:.2f}%")
            g2.metric("Jumlah Generasi Dijalankan", art_ga["ga_generations"])
            g3.metric("Terakhir Diperbarui", str(art_ga["updated_at"]))

            hist = art_ga["ga_history"]
            best_list = hist.get("best_fitness", [])
            mean_list = hist.get("mean_fitness", [])
            ga_log_df = pd.DataFrame(
                {
                    "Generasi": list(range(len(best_list))),
                    "Best Fitness": [round(float(x), 6) for x in best_list],
                    "Mean Fitness": [round(float(x), 6) for x in mean_list],
                }
            )

            st.markdown("**Riwayat Fitness per Generasi**")
            st.dataframe(ga_log_df, use_container_width=True, hide_index=True)
            st.download_button(
                f"Unduh Log GA {ga_split} (CSV)",
                data=ga_log_df.to_csv(index=False).encode("utf-8"),
                file_name=f"log_ga_{ga_split.replace(':', '_')}.csv",
                mime="text/csv",
            )

            with st.expander("Grafik Konvergensi GA & Bobot Akhir 12 Atribut", expanded=False):
                fig_ga = go.Figure()
                fig_ga.add_trace(
                    go.Scatter(x=ga_log_df["Generasi"], y=ga_log_df["Best Fitness"], mode="lines", name="Best Fitness")
                )
                fig_ga.add_trace(
                    go.Scatter(
                        x=ga_log_df["Generasi"],
                        y=ga_log_df["Mean Fitness"],
                        mode="lines",
                        name="Mean Fitness",
                        line=dict(dash="dot"),
                    )
                )
                fig_ga.update_layout(
                    xaxis_title="Generasi",
                    yaxis_title="Fitness (Akurasi 5-Fold CV)",
                    height=340,
                )
                st.plotly_chart(fig_ga, use_container_width=True)

                w_df = pd.DataFrame(
                    {
                        "Atribut": [FEATURE_DISPLAY_NAMES[c] for c in FEATURE_COLS],
                        "Bobot Optimal (w_i)": [round(float(w), 6) for w in art_ga["ga_weights"]],
                    }
                ).sort_values("Bobot Optimal (w_i)", ascending=False)
                st.dataframe(w_df, use_container_width=True, hide_index=True)

    # ==========================================================
    # TAB 3: LOG WHVDM (TANPA HITUNG ULANG)
    # ==========================================================
    with tab_whvdm:
        st.subheader("Log Jarak WHVDM per Pasien Target")
        st.caption(
            "Menampilkan jarak WHVDM yang tersimpan saat diagnosis dijalankan terhadap seluruh kasus di Reference Set (tanpa menghitung ulang)."
        )

        queue_df = get_revise_queue_df()
        if len(queue_df) == 0:
            st.info("Belum ada riwayat diagnosis pasien. Jalankan diagnosis terlebih dahulu di halaman Diagnosis Pasien.")
        else:
            options_map = {
                int(r["id"]): f"Antrean #{int(r['id'])} — {r['patient_id']} (Prediksi: {r['predicted_diagnosis']}, Split: {r['split_used']}, Status: {r['status']})"
                for _, r in queue_df.iterrows()
            }
            selected_qid = st.selectbox(
                "Pilih Diagnosis / Pasien Target",
                options=list(options_map.keys()),
                format_func=lambda qid: options_map[qid],
                key="log_whvdm_qid",
            )

            log_data = get_whvdm_log(selected_qid)
            if not log_data:
                st.warning(
                    "Log jarak lengkap ke seluruh Reference Set belum tersedia untuk antrean lama ini. "
                    "Menampilkan Top 3 yang tersimpan pada antrean:"
                )
                row_q = queue_df[queue_df["id"] == selected_qid].iloc[0]
                top_k_old = json.loads(row_q["top_k_json"]) if row_q["top_k_json"] else []
                old_df = pd.DataFrame(
                    [
                        {
                            "Peringkat": x.get("rank"),
                            "Case ID": x.get("id"),
                            "PatientID": x.get("patient_id"),
                            "Diagnosis": x.get("diagnosis"),
                            "Nilai WHVDM": round(float(x.get("whvdm_distance", 0.0)), 6),
                        }
                        for x in top_k_old
                    ]
                )
                st.dataframe(old_df, use_container_width=True, hide_index=True)
            else:
                st.caption(
                    f"Pasien Target: {log_data['patient_id']} | Skenario Split: {log_data['split_used']} | "
                    f"Total Kasus Referensi: {len(log_data['distances'])} | Disimpan pada: {log_data['created_at']}"
                )

                dist_df = pd.DataFrame(
                    [
                        {
                            "Peringkat": d["rank"],
                            "Case ID": d["case_id"],
                            "PatientID": d["patient_id"],
                            "Diagnosis": d["diagnosis"],
                            "Nilai WHVDM": round(float(d["whvdm"]), 6),
                        }
                        for d in log_data["distances"]
                    ]
                )

                page_size = 25
                total_rows = len(dist_df)
                total_pages = max(1, math.ceil(total_rows / page_size))
                page_num = st.number_input(
                    "Halaman Log WHVDM",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                    key="log_whvdm_page",
                )
                s_idx = (int(page_num) - 1) * page_size
                e_idx = min(s_idx + page_size, total_rows)

                st.dataframe(dist_df.iloc[s_idx:e_idx], use_container_width=True, hide_index=True)
                st.caption(f"Menampilkan {s_idx + 1}-{e_idx} dari {total_rows} kasus referensi (jumlah halaman: {total_pages}).")

                st.download_button(
                    f"Unduh Seluruh Jarak WHVDM {log_data['patient_id']} (CSV)",
                    data=dist_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"log_whvdm_{log_data['patient_id']}.csv",
                    mime="text/csv",
                )

                with st.expander("Detail Teknis Opsional: Bobot GA & Kontribusi Atribut Top 3", expanded=False):
                    w_row = {
                        FEATURE_DISPLAY_NAMES[col]: round(float(log_data["ga_weights"][idx]), 6)
                        for idx, col in enumerate(FEATURE_COLS)
                    }
                    st.markdown("**Bobot GA yang Digunakan Saat Diagnosis:**")
                    st.dataframe(pd.DataFrame([w_row]), use_container_width=True, hide_index=True)

                    st.markdown("**Kontribusi Jarak Terbobot per Atribut (w_i * d_i^2) untuk Top 3:**")
                    contrib_rows = []
                    for item in log_data["top_k"]:
                        r_c = {
                            "Peringkat": item["rank"],
                            "Case ID": item["id"],
                            "PatientID": item["patient_id"],
                            "Nilai WHVDM": round(float(item["whvdm_distance"]), 6),
                        }
                        for k_name, v_val in item.get("contributions", {}).items():
                            r_c[k_name] = round(float(v_val), 6)
                        contrib_rows.append(r_c)
                    st.dataframe(pd.DataFrame(contrib_rows), use_container_width=True, hide_index=True)