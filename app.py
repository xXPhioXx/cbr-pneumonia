import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st

from core.ui_components import render_global_sidebar
from ui_pages import (
    page_data_explorer,
    page_diagnosis,
    page_evaluasi_log,
    page_revise_retain,
)

st.set_page_config(
    page_title="Sistem CBR Diagnosis Pneumonia",
    layout="wide",
    initial_sidebar_state="expanded",
)

selected_page, active_split = render_global_sidebar()

if selected_page == "Data Explorer":
    page_data_explorer.render(active_split)
elif selected_page == "Diagnosis Pasien":
    page_diagnosis.render(active_split)
elif selected_page == "Revise & Retain":
    page_revise_retain.render(active_split)
elif selected_page == "Evaluasi & Log":
    page_evaluasi_log.render(active_split)