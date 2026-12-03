"""Tardis v2 — TGV delays dashboard.

Run from the repository root:
    streamlit run app/dashboard.py
"""

import streamlit as st

st.set_page_config(
    page_title="Tardis — TGV delays",
    page_icon="🚄",
    layout="wide",
    initial_sidebar_state="auto",
)

import common  # noqa: E402,F401  (registers the Altair theme and the import path)

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/insights:", default=True),
    st.Page("views/map.py", title="Map", icon=":material/map:"),
    st.Page("views/forecast.py", title="Forecast", icon=":material/schedule:"),
    st.Page("views/compare.py", title="Compare two scenarios", icon=":material/compare_arrows:"),
    st.Page("views/method.py", title="Method & limits", icon=":material/menu_book:"),
]
st.navigation(pages).run()
