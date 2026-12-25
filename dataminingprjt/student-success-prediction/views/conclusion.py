"""Page 7 : bilan du projet."""
import streamlit as st

from src.config import LABELS
from views.common import get_artifacts, num, pct


def render():
    _, _, results = get_artifacts()
    best = results["meilleur"]
    model, data = results["modeles"][best], results["dataset"]
    (found, missed), (false_alarm, _) = model["test"]["confusion"]
    low, high = results["recall_test_ic95"]

    st.title("Conclusion")
    cols = st.columns([2, 1.2, 1.4, 1.3])
    cols[0].metric("Meilleur algorithme", best)
    cols[1].metric("Échecs repérés (test)", f"{found} / {found + missed}")
    cols[2].metric("Precision (test)", pct(model["test"]["precision"], 0))
    cols[3].metric("F2 (validation croisée)", num(model["cv"]["f2"]))

    st.subheader("Réponse à la problématique")
    st.write(f"Oui, en partie. Dès la 1re période, le modèle repère {found} échecs sur {found + missed} parmi des "
             f"élèves jamais vus, au prix de {false_alarm} fausses alertes. C'est utile comme outil d'alerte, "
             "pas comme verdict.")
    top = " et ".join(LABELS[r["variable"]].lower() for r in results["importance"][:2])
    rule, f2 = results["regle_simple"], [s["f2"] for s in results["scenarios"]]
    groups = max(results["clustering"]["profils"], key=lambda p: p["taux_echec"])
    st.markdown(
        f"- Variables les plus utiles au modèle : **{top}**.\n"
        f"- La règle « alerter si G1 < 10 » fait **jeu égal** avec le modèle (F2 de {num(rule['cv']['f2'], 3)} contre "
        f"{num(model['cv']['f2'], 3)}). Le modèle ajoute une probabilité pour prioriser et reste utilisable sans aucune note (scénario évalué, hors formulaire).\n"
        f"- K-Means isole un groupe de {int(groups['effectif'])} élèves dont {pct(groups['taux_echec'], 0)} échouent, "
        "sans avoir utilisé le résultat final.\n"
        f"- Ajouter la note de 2e période fait passer le F2 de {num(f2[1], 3)} à {num(f2[2], 3)} : "
        "l'alerte précoce est donc justifiée.")

    st.subheader("Limites")
    st.markdown(
        f"- **Peu d'échecs** : {data['echecs']} au total, {data['echecs_test']} dans le test. Le recall est estimé "
        f"entre {pct(low, 0)} et {pct(high, 0)} (intervalle à 95 %).\n"
        "- **Population** : deux lycées portugais, avant 2008. Le modèle doit être réentraîné avant tout autre usage.\n"
        "- **Variables absentes** : participation en classe et plateformes éducatives.\n"
        "- **Données déclaratives** : temps d'étude, sorties et alcool sont déclarés par les élèves.\n"
        "- **Corrélation n'est pas causalité** : le modèle ne dit pas quelle action ferait réussir un élève.\n"
        "- **Équité** : le modèle utilise le sexe et le milieu familial. Un usage réel exigerait un audit des biais.")

    st.subheader("Perspectives")
    st.markdown(
        "- Collecter les données de l'établissement, avec participation et activité en ligne.\n"
        "- Tester d'autres méthodes : gradient boosting, règles d'association, classification hiérarchique (CAH).\n"
        "- Mesurer si les élèves signalés puis accompagnés progressent réellement.\n"
        "- Suivre la qualité du modèle chaque année et le réentraîner.")
