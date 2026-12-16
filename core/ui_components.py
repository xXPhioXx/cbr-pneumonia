from typing import Tuple

import streamlit as st

from core.cbr_engine import ensure_k3_eval_synced, sync_and_train_all_splits
from db.database import (
    SPLIT_NAMES,
    get_all_split_artifacts,
    get_case_count,
    get_metadata,
    init_db,
    seed_from_csv_if_empty,
    set_metadata,
)

NAV_PAGES = [
    "Data Explorer",
    "Diagnosis Pasien",
    "Revise & Retain",
    "Evaluasi & Log",
]


def render_global_sidebar() -> Tuple[str, str]:
    """
    Inisialisasi sistem (hanya sekali per sesi) dan render Sidebar Global:
    - Navigasi 4 halaman utama
    - Pemilih Skenario Split Aktif
    - Status Sinkronisasi & Tombol Latih Ulang
    Mengembalikan (selected_page, active_split).
    """
    if "system_initialized" not in st.session_state:
        init_db()
        seed_from_csv_if_empty()
        if len(get_all_split_artifacts()) < len(SPLIT_NAMES):
            st.info("Menyiapkan model awal untuk 3 skenario split (hanya berjalan sekali)...")
            prog = st.progress(0.0, text="Memulai pelatihan awal...")
            sync_and_train_all_splits(
                progress_callback=lambda msg, p: prog.progress(p, text=msg)
            )
            prog.empty()
        else:
            ensure_k3_eval_synced()
        st.session_state["system_initialized"] = True

    meta = get_metadata()
    needs_sync = meta.get("needs_sync", "false") == "true"
    pending_count = int(meta.get("pending_changes_count", "0"))
    active_split = meta.get("active_split", "67:33")
    last_sync_at = meta.get("last_sync_at", "")
    total_cases = get_case_count()

    with st.sidebar:
        st.markdown("### Sistem CBR Pneumonia")
        st.caption("Metode WHVDM + Genetic Algorithm")

        selected_page = st.radio(
            "Navigasi",
            options=NAV_PAGES,
            index=0,
            key="nav_page",
        )

        st.divider()
        selected_split = st.selectbox(
            "Skenario Split Aktif",
            options=SPLIT_NAMES,
            index=SPLIT_NAMES.index(active_split) if active_split in SPLIT_NAMES else 0,
            help="Data latih (Reference Set) yang digunakan pada halaman Diagnosis Pasien.",
        )
        if selected_split != active_split:
            set_metadata("active_split", selected_split)
            st.rerun()

        st.divider()
        st.markdown("### Status Sinkronisasi")
        if not needs_sync:
            st.success(f"Model Sinkron ({total_cases} kasus)")
            if last_sync_at:
                st.caption(f"Sinkronisasi terakhir: {last_sync_at}")
        else:
            st.warning(f"Terdapat {pending_count} perubahan data belum disinkronkan.")
            if st.button(
                "Terapkan Re-Split & Latih Ulang Semua Skenario",
                type="primary",
                use_container_width=True,
                key="sidebar_sync_btn",
            ):
                prog = st.progress(0.0, text="Memulai sinkronisasi...")
                sync_and_train_all_splits(
                    progress_callback=lambda msg, p: prog.progress(p, text=msg)
                )
                prog.empty()
                st.success("Seluruh skenario berhasil disinkronkan.")
                st.rerun()

    return selected_page, selected_split