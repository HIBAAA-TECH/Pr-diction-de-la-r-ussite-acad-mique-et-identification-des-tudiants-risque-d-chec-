"""Point d'entrée de l'application : streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Réussite académique", page_icon="🎓", layout="wide")

from views import (  # noqa: E402  (set_page_config doit venir en premier)
    accueil, conclusion, exploration, modelisation, prediction, pretraitement, segmentation,
)
from views.common import inject_style  # noqa: E402

inject_style()

pages = [
    st.Page(accueil.render, title="Accueil", icon=":material/home:", url_path="accueil", default=True),
    st.Page(exploration.render, title="Exploration des données", icon=":material/query_stats:",
            url_path="exploration"),
    st.Page(pretraitement.render, title="Prétraitement", icon=":material/cleaning_services:",
            url_path="pretraitement"),
    st.Page(modelisation.render, title="Modélisation", icon=":material/model_training:",
            url_path="modelisation"),
    st.Page(segmentation.render, title="Segmentation", icon=":material/groups:", url_path="segmentation"),
    st.Page(prediction.render, title="Prédiction individuelle", icon=":material/person_search:",
            url_path="prediction"),
    st.Page(conclusion.render, title="Conclusion", icon=":material/flag:", url_path="conclusion"),
]
st.navigation(pages).run()
