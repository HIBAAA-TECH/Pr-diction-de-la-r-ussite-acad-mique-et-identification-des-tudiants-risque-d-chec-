"""Éléments partagés par les pages : chargement en cache, style, formats."""
import streamlit as st

from src.config import MODEL_FILE, RESULTS_FILE
from src.data_loader import DataError, load_students
from src.prediction import ModelError, load_artifacts

CSS = """
<style>
.block-container {max-width: 1200px; padding-top: 3rem;}
[data-testid="stMetric"] {background: #f4f6f9; border-radius: 10px; padding: 14px 18px;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
h1 {font-size: 2rem !important;}
h2 {font-size: 1.4rem !important;}
h3 {font-size: 1.1rem !important;}
</style>
"""


def inject_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _students():
    return load_students()


@st.cache_resource(show_spinner=False)
def _artifacts(version):
    """`version` change à chaque réentraînement, ce qui renouvelle le cache."""
    return load_artifacts()


def get_data():
    """Dataset, ou message clair et arrêt de la page si le fichier pose problème."""
    try:
        return _students().copy()
    except DataError as exc:
        st.error(f"Impossible de charger les données. {exc}")
        st.stop()


def get_artifacts():
    """(classifieur, K-Means, résultats), ou message clair et arrêt de la page."""
    try:
        version = tuple(f.stat().st_mtime if f.exists() else 0 for f in (MODEL_FILE, RESULTS_FILE))
        return _artifacts(version)
    except ModelError as exc:
        st.error(str(exc))
        st.stop()


def pct(value: float, digits=1) -> str:
    """0.846 -> « 84,6 % »"""
    return f"{value * 100:.{digits}f} %".replace(".", ",")


def num(value: float, digits=2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def chart(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
