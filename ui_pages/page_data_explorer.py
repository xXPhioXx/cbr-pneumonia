import math
import pandas as pd
import streamlit as st

from db.database import (
    DISCRETE_COLS,
    DISCRETE_OPTIONS,
    FEATURE_DISPLAY_NAMES,
    delete_case,
    generate_unique_patient_id,
    get_all_cases_df,
    get_case_by_id,
    get_metadata,
    get_split_normalized_df,
    insert_case,
    reset_database_to_csv,
    update_case,
)


def render(active_split: str) -> None:
    st.title("Data Explorer")
    st.caption("Basis kasus utama (12 atribut aktif; kolom Xray dan WBC_count tidak digunakan).")

    df_all = get_all_cases_df()
    needs_sync = get_metadata().get("needs_sync", "false") == "true"

    total_rows = len(df_all)
    yes_count = int((df_all["diagnosis"] == "Yes").sum()) if total_rows > 0 else 0
    no_count = int((df_all["diagnosis"] == "No").sum()) if total_rows > 0 else 0
    orig_count = int((df_all["source"] == "original").sum()) if total_rows > 0 else 0
    retained_count = int((df_all["source"] == "retained").sum()) if total_rows > 0 else 0
    manual_count = int((df_all["source"] == "manual_crud").sum()) if total_rows > 0 else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data Aktif", total_rows)
    k2.metric("Diagnosis (Yes / No)", f"{yes_count} / {no_count}")
    k3.metric("Sumber (Asli / Retain / CRUD)", f"{orig_count} / {retained_count} / {manual_count}")
    k4.metric("Status Model", "Perlu Sinkronisasi" if needs_sync else "Sinkron")

    st.divider()

    # Daftar semua kolom yang ada di database
    all_columns = list(df_all.columns) if len(df_all.columns) > 0 else [
        "id",
        "patient_id",
        "age",
        "oxygen_saturation",
        "temperature",
        "gender",
        "cough",
        "fever",
        "shortness_of_breath",
        "chest_pain",
        "fatigue",
        "confusion",
        "crackles",
        "sputum_color",
        "diagnosis",
        "source",
        "created_at",
    ]

    # Inisialisasi session state untuk ID multi-filter
    if "filter_ids" not in st.session_state:
        st.session_state["filter_ids"] = [1]
    if "filter_counter" not in st.session_state:
        st.session_state["filter_counter"] = 1

    with st.expander("Filter dan Urutkan Data", expanded=False):
        st.markdown("##### Filter Data (Multi-Filter)")

        # Tombol Aksi Tambah & Reset Filter
        btn_c1, btn_c2, _ = st.columns([1.5, 1.5, 3])
        with btn_c1:
            if st.button("Tambah Filter", key="btn_add_filter", use_container_width=True):
                st.session_state["filter_counter"] += 1
                st.session_state["filter_ids"].append(st.session_state["filter_counter"])
                st.rerun()
        with btn_c2:
            if st.button("Reset Semua Filter", key="btn_reset_all_filters", use_container_width=True):
                st.session_state["filter_counter"] += 1
                st.session_state["filter_ids"] = [st.session_state["filter_counter"]]
                st.rerun()

        filter_specs = []
        to_remove = None

        # Render setiap baris filter
        for idx, f_id in enumerate(st.session_state["filter_ids"]):
            # vertical_alignment="bottom" menyelaraskan tombol X sejajar persis dengan kotak input di sebelahnya
            try:
                fc1, fc2, fc3 = st.columns([1.3, 2.2, 0.35], vertical_alignment="bottom")
            except TypeError:
                fc1, fc2, fc3 = st.columns([1.3, 2.2, 0.35])

            with fc1:
                col_sel = st.selectbox(
                    f"Pilih Kolom #{idx + 1}",
                    options=["Tanpa Filter"] + all_columns,
                    key=f"filter_col_{f_id}",
                )

            with fc2:
                if col_sel == "Tanpa Filter":
                    st.selectbox(
                        f"Nilai / Rentang #{idx + 1}",
                        options=["- (Pilih kolom di sebelah kiri)"],
                        disabled=True,
                        key=f"disabled_val_{f_id}",
                    )
                else:
                    is_continuous = (
                        col_sel in ["age", "oxygen_saturation", "temperature", "id"]
                        or pd.api.types.is_numeric_dtype(df_all[col_sel])
                    )

                    if is_continuous:
                        series_clean = pd.to_numeric(df_all[col_sel], errors="coerce").dropna()
                        if len(series_clean) > 0:
                            if col_sel == "temperature":
                                min_c = float(series_clean.min())
                                max_c = float(series_clean.max())
                                if min_c == max_c:
                                    max_c = min_c + 1.0
                                r_val = st.slider(
                                    f"Rentang Angka: {col_sel}",
                                    min_value=round(min_c, 1),
                                    max_value=round(max_c, 1),
                                    value=(round(min_c, 1), round(max_c, 1)),
                                    step=0.1,
                                    format="%.1f",
                                    key=f"f_range_{f_id}",
                                )
                            else:
                                min_c = int(math.floor(series_clean.min()))
                                max_c = int(math.ceil(series_clean.max()))
                                if min_c == max_c:
                                    max_c = min_c + 1
                                r_val = st.slider(
                                    f"Rentang Angka: {col_sel}",
                                    min_value=min_c,
                                    max_value=max_c,
                                    value=(min_c, max_c),
                                    step=1,
                                    key=f"f_range_{f_id}",
                                )
                            filter_specs.append(
                                {"type": "continuous", "col": col_sel, "range": r_val}
                            )
                        else:
                            st.info(f"Kolom '{col_sel}' tidak memiliki data numerik.")
                    else:
                        unique_vals = sorted([str(x) for x in df_all[col_sel].dropna().unique()])
                        has_nan = df_all[col_sel].isna().any()
                        variant_opts = ["Semua"] + unique_vals
                        if has_nan:
                            variant_opts.append("Missing / NaN")

                        d_val = st.selectbox(
                            f"Pilih Varian Nilai: {col_sel}",
                            options=variant_opts,
                            index=0,
                            key=f"f_val_{f_id}",
                        )
                        if d_val != "Semua":
                            filter_specs.append(
                                {"type": "discrete", "col": col_sel, "val": d_val}
                            )

            with fc3:
                # Tombol X langsung diletakkan tanpa st.caption agar posisinya sejajar sempurna
                if st.button("✕", key=f"btn_del_filter_{f_id}", help=f"Hapus Filter #{idx + 1}"):
                    to_remove = f_id

        # Hapus filter baris jika tombol silang ditekan
        if to_remove is not None:
            st.session_state["filter_ids"].remove(to_remove)
            if len(st.session_state["filter_ids"]) == 0:
                st.session_state["filter_counter"] += 1
                st.session_state["filter_ids"] = [st.session_state["filter_counter"]]
            st.rerun()

        st.divider()

        # Baris Pengurutan (Seluruh Kolom)
        sc1, sc2 = st.columns([2, 1])
        sort_col = sc1.selectbox("Urutkan Berdasarkan", all_columns, index=0)
        sort_dir = sc2.radio("Arah Urutan", ["ASC", "DESC"], horizontal=True)

    # Terapkan Seluruh Filter Secara Bertingkat (AND)
    df_filtered = df_all.copy()

    for spec in filter_specs:
        col = spec["col"]
        if spec["type"] == "continuous":
            r_min, r_max = spec["range"]
            num_series = pd.to_numeric(df_filtered[col], errors="coerce")
            df_filtered = df_filtered[
                num_series.notna() & (num_series >= r_min) & (num_series <= r_max)
            ]
        elif spec["type"] == "discrete":
            target_val = spec["val"]
            if target_val == "Missing / NaN":
                df_filtered = df_filtered[df_filtered[col].isna()]
            else:
                df_filtered = df_filtered[df_filtered[col].astype(str) == target_val]

    # Proses Pengurutan
    df_filtered = df_filtered.sort_values(
        by=sort_col, ascending=(sort_dir == "ASC"), na_position="last"
    ).reset_index(drop=True)

    # Paginasi Tabel
    page_size = 25
    total_filtered = len(df_filtered)
    total_pages = max(1, math.ceil(total_filtered / page_size))

    current_page = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (int(current_page) - 1) * page_size
    end_idx = min(start_idx + page_size, total_filtered)

    st.dataframe(df_filtered.iloc[start_idx:end_idx], use_container_width=True, hide_index=True)
    st.caption(
        f"Menampilkan {start_idx + 1 if total_filtered > 0 else 0}-{end_idx} "
        f"dari {total_filtered} baris hasil filter (total database: {total_rows}, jumlah halaman: {total_pages})"
    )

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Unduh Data Mentah (CSV)",
        data=df_filtered.to_csv(index=False).encode("utf-8"),
        file_name="cases_raw_export.csv",
        mime="text/csv",
        use_container_width=True,
    )
    norm_df = get_split_normalized_df(active_split)
    dl2.download_button(
        f"Unduh Data Ternormalisasi Split {active_split} (CSV)",
        data=norm_df.to_csv(index=False).encode("utf-8"),
        file_name=f"normalized_data_{active_split.replace(':', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    edit_mode = st.toggle("Aktifkan Mode Edit Data (CRUD)", value=False)
    if not edit_mode:
        st.info("Mode baca aktif. Nyalakan tombol di atas untuk menambah, mengubah, atau menghapus data.")
        return

    tab_create, tab_update, tab_delete = st.tabs(["Tambah Data", "Ubah Data", "Hapus Data"])

    with tab_create:
        st.subheader("Tambah Kasus Baru")
        with st.form("crud_create_form"):
            cc1, cc2, cc3 = st.columns(3)
            new_age = cc1.number_input("Age (0-120)", min_value=0, max_value=120, value=45, step=1)
            new_oxy = cc2.number_input("Oxygen_saturation (0-100)", min_value=0, max_value=100, value=95, step=1)
            new_temp = cc3.number_input(
                "Temperature (30.0-45.0)",
                min_value=30.0,
                max_value=45.0,
                value=37.5,
                step=0.1,
                format="%.1f",
            )

            disc_vals = {}
            d_cols = st.columns(3)
            for idx, col in enumerate(DISCRETE_COLS):
                disc_vals[col] = d_cols[idx % 3].selectbox(
                    FEATURE_DISPLAY_NAMES[col],
                    options=DISCRETE_OPTIONS[col],
                    key=f"create_{col}",
                )

            new_diag = st.radio("Diagnosis (Ground Truth)", ["Yes", "No"], horizontal=True)
            if st.form_submit_button("Simpan Kasus Baru", type="primary"):
                pid = generate_unique_patient_id()
                new_id = insert_case(
                    {
                        "patient_id": pid,
                        "age": new_age,
                        "oxygen_saturation": new_oxy,
                        "temperature": new_temp,
                        "diagnosis": new_diag,
                        **disc_vals,
                    },
                    source="manual_crud",
                )
                st.success(f"Kasus berhasil ditambahkan (ID: {new_id}, PatientID: {pid}).")
                st.rerun()

    with tab_update:
        st.subheader("Ubah Kasus Berdasarkan ID")
        sel_id = st.number_input("Masukkan ID Kasus", min_value=1, value=1, step=1, key="update_case_id_input")
        existing = get_case_by_id(int(sel_id))
        if not existing:
            st.warning(f"Kasus dengan ID {int(sel_id)} tidak ditemukan.")
        else:
            st.caption(
                f"Mengubah ID {existing['id']} (PatientID: {existing['patient_id']}, "
                f"Diagnosis saat ini: {existing['diagnosis']})"
            )
            with st.form("crud_update_form"):
                uc1, uc2, uc3 = st.columns(3)
                u_age = uc1.number_input(
                    "Age (0-120)",
                    min_value=0,
                    max_value=120,
                    value=int(existing["age"]) if existing["age"] is not None else 45,
                    step=1,
                )
                u_oxy = uc2.number_input(
                    "Oxygen_saturation (0-100)",
                    min_value=0,
                    max_value=100,
                    value=int(existing["oxygen_saturation"]) if existing["oxygen_saturation"] is not None else 95,
                    step=1,
                )
                u_temp = uc3.number_input(
                    "Temperature (30.0-45.0)",
                    min_value=30.0,
                    max_value=45.0,
                    value=float(existing["temperature"]) if existing["temperature"] is not None else 37.0,
                    step=0.1,
                    format="%.1f",
                )

                u_disc = {}
                ud_cols = st.columns(3)
                for idx, col in enumerate(DISCRETE_COLS):
                    opts = DISCRETE_OPTIONS[col]
                    cur_v = existing[col] if existing[col] in opts else "Unknown"
                    u_disc[col] = ud_cols[idx % 3].selectbox(
                        FEATURE_DISPLAY_NAMES[col],
                        options=opts,
                        index=opts.index(cur_v),
                        key=f"upd_{sel_id}_{col}",
                    )

                u_diag = st.radio(
                    "Diagnosis",
                    ["Yes", "No"],
                    index=0 if existing["diagnosis"] == "Yes" else 1,
                    horizontal=True,
                )
                if st.form_submit_button("Simpan Perubahan", type="primary"):
                    update_case(
                        int(sel_id),
                        {
                            "age": u_age,
                            "oxygen_saturation": u_oxy,
                            "temperature": u_temp,
                            "diagnosis": u_diag,
                            **u_disc,
                        },
                    )
                    st.success(f"Kasus ID {int(sel_id)} berhasil diperbarui.")
                    st.rerun()

    with tab_delete:
        st.subheader("Hapus Kasus Berdasarkan ID")
        del_id = st.number_input("Masukkan ID Kasus yang Akan Dihapus", min_value=1, value=1, step=1, key="delete_case_id_input")
        target_del = get_case_by_id(int(del_id))
        if not target_del:
            st.warning(f"Kasus dengan ID {int(del_id)} tidak ditemukan.")
        else:
            st.caption(
                f"Target: ID {target_del['id']} | PatientID: {target_del['patient_id']} | "
                f"Usia: {target_del['age']} | Diagnosis: {target_del['diagnosis']}"
            )
            if st.button("Hapus Kasus", key="init_delete_btn"):
                st.session_state["confirm_delete_id"] = int(del_id)

            if st.session_state.get("confirm_delete_id") == int(del_id):
                st.warning(f"Yakin ingin menghapus permanen kasus ID {int(del_id)}?")
                dc1, dc2 = st.columns(2)
                if dc1.button("Ya, Hapus Permanen", type="primary", use_container_width=True):
                    delete_case(int(del_id))
                    st.session_state.pop("confirm_delete_id", None)
                    st.success(f"Kasus ID {int(del_id)} berhasil dihapus.")
                    st.rerun()
                if dc2.button("Batal", use_container_width=True):
                    st.session_state.pop("confirm_delete_id", None)
                    st.rerun()

    st.divider()
    st.subheader("Reset Database ke Data Awal CSV")
    st.caption("Mengembalikan 710 baris asli dari CSV, menghapus riwayat Revise & Log, lalu melatih ulang model.")
    if st.button("Reset ke Data CSV Awal", key="init_reset_db_btn"):
        st.session_state["confirm_reset_db"] = True

    if st.session_state.get("confirm_reset_db"):
        st.warning("Seluruh perubahan kasus, riwayat antrean, dan log perhitungan akan dihapus permanen.")
        rc1, rc2 = st.columns(2)
        if rc1.button("Konfirmasi Reset Penuh", type="primary", use_container_width=True):
            reset_database_to_csv()
            for key in ("system_initialized", "last_diagnosis_result", "draft_patient_id", "confirm_reset_db", "confirm_delete_id"):
                st.session_state.pop(key, None)
            st.rerun()
        if rc2.button("Batal Reset", use_container_width=True):
            st.session_state.pop("confirm_reset_db", None)
            st.rerun()