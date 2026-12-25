"""Page 1 : présentation du projet."""
import streamlit as st

from src.config import TARGET
from src.eda import fig_target
from views.common import chart, get_artifacts, get_data, num, pct


def render():
    df = get_data()
    _, _, results = get_artifacts()

    st.title("Prédire la réussite académique et repérer les élèves à risque")
    st.write(
        "Peut-on repérer assez tôt les élèves risquant d'échouer, à partir de leur profil, de leurs "
        "habitudes et de leurs premiers résultats, afin de les accompagner avant l'examen final ?")

    cols = st.columns(4)
    cols[0].metric("Élèves", len(df))
    cols[1].metric("Taux d'échec", pct(1 - df[TARGET].mean()))
    cols[2].metric("Note finale moyenne", f"{num(df['G3'].mean(), 1)} / 20")
    cols[3].metric("Absences (médiane)", num(df["absences"].median(), 0))

    left, right = st.columns([3, 2], gap="large")
    with left:
        chart(fig_target(df), "accueil_cible")
        st.caption("Réussite : note finale d'au moins 10 sur 20.")
    with right:
        st.subheader("Objectifs")
        st.markdown(
            "- Prédire la réussite ou l'échec\n"
            "- Repérer les élèves à risque après la 1re période\n"
            "- Identifier les facteurs associés au résultat\n"
            "- Regrouper les élèves par profil\n"
            "- Proposer des pistes d'accompagnement")

    st.subheader("Démarche de Data Mining")
    st.markdown(
        "| Étape du processus | Dans ce projet |\n|---|---|\n"
        "| 1. Définition du problème | Classer chaque élève : réussite ou échec |\n"
        "| 2. Collecte et prétraitement | Données réelles UCI, nettoyage, encodage, normalisation |\n"
        "| 3. Choix du modèle | 4 algorithmes de classification et K-Means |\n"
        "| 4. Évaluation | Validation croisée, puis mesure finale sur des élèves jamais vus |\n"
        "| 5. Diffusion | Cette application |")
    st.info(f"Modèle utilisé par l'application : **{results['meilleur']}**.")

    st.subheader("Provenance des données")
    st.markdown(
        "**Student Performance**, P. Cortez et A. Silva (2008), "
        "[UCI Machine Learning Repository n° 320](https://archive.ics.uci.edu/dataset/320/student+performance), "
        "DOI 10.24432/C5TG7T. Fichier « portugais » : élèves de deux lycées du Portugal. "
        "Ce sont des **données réelles**.")
    st.warning(
        "Le dataset ne contient ni la participation en classe, ni l'usage des plateformes éducatives. "
        "Il porte sur des lycéens : les résultats ne se transposent pas directement à l'université.")
