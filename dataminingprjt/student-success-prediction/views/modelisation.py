"""Page 4 : algorithmes, comparaison et évaluation."""
import subprocess
import sys

import pandas as pd
import streamlit as st

from src.classification import MODEL_NAMES
from src.config import ROOT
from src.eda import fig_confusion, fig_grouped_scores, fig_importance
from views.common import chart, get_artifacts, num, pct

EXPLANATIONS = {
    "Arbre de décision": "Pose une suite de questions (« G1 ≤ 8 ? ») qui séparent au mieux réussites et échecs. "
                         "Très lisible, mais instable : un petit changement des données peut modifier l'arbre.",
    "Random Forest": "Fait voter de nombreux arbres, chacun construit sur un échantillon et des variables tirés au "
                     "hasard. Plus stable qu'un arbre seul, mais moins lisible.",
    "KNN": "Cherche les K élèves les plus ressemblants et adopte leur résultat majoritaire. "
           "Sensible à l'échelle et au nombre de variables.",
    "Régression logistique": "Additionne les variables avec un poids appris, puis convertit le total en probabilité "
                             "entre 0 et 1. Simple, rapide et interprétable.",
}
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "f2": "F2",
           "roc_auc": "Aire ROC"}


def score_table(models: dict, source: str) -> pd.DataFrame:
    return pd.DataFrame({n: {METRICS[m]: models[n][source][m] for m in METRICS} for n in MODEL_NAMES}).T


def show_table(table: pd.DataFrame, highlight=True) -> None:
    styled = table.style.format("{:.3f}", decimal=",")
    st.dataframe(styled.highlight_max(axis=0, color="#cce3fd") if highlight else styled)


def render():
    _, _, results = get_artifacts()
    models, best = results["modeles"], results["meilleur"]
    st.title("Modélisation et évaluation")
    algo_tab, compare_tab, test_tab, scenario_tab, factor_tab = st.tabs(
        ["Algorithmes", "Comparaison", "Test final", "Moment de prédiction", "Facteurs"])

    with algo_tab:
        for name in MODEL_NAMES:
            with st.container(border=True):
                st.subheader(name)
                st.write(EXPLANATIONS[name])
                params = ", ".join(f"{k} = {v}" for k, v in models[name]["params"].items())
                st.caption(f"Réglages retenus : {params}. Seuil d'alerte : {pct(models[name]['threshold'], 0)} "
                           "de probabilité d'échec.")
        st.subheader("Relancer l'entraînement")
        st.write("Réentraîne tous les modèles et met à jour les résultats. Cela peut prendre quelques minutes.")
        if st.button("Relancer l'entraînement", icon=":material/refresh:"):
            with st.spinner("Entraînement en cours..."):
                try:
                    run = subprocess.run([sys.executable, "train.py"], cwd=ROOT, capture_output=True,
                                         text=True, encoding="utf-8", errors="replace", timeout=1800)
                except subprocess.TimeoutExpired:
                    st.error("Entraînement interrompu : durée maximale de 30 minutes dépassée.")
                    return
            if run.returncode == 0:
                st.success("Entraînement terminé. Changez de page ou rechargez pour voir les résultats à jour.")
                st.code(run.stdout)
            else:
                st.error("L'entraînement a échoué. Les anciens modèles restent disponibles.")
                st.code(run.stderr[-3000:])

    with compare_tab:
        st.write("Moyennes en **validation croisée** (5 plis, 3 répétitions) sur l'entraînement. "
                 "Precision, recall, F1 et F2 concernent la **classe échec**.")
        table = score_table(models, "cv")
        show_table(table)
        st.success(f"Modèle retenu : **{best}**, meilleur F2 en validation croisée "
                   f"({num(models[best]['cv']['f2'], 3)}).")
        st.caption("Écart-type du F2 entre plis : " + ", ".join(
            f"{n} ± {num(models[n]['cv_f2_std'])}" for n in MODEL_NAMES) +
            ". Un écart entre modèles plus petit que cette variation n'est pas décisif.")
        long = table[["Precision", "Recall", "F2"]].rename_axis("modele").reset_index().melt(
            "modele", var_name="variante", value_name="score")
        chart(fig_grouped_scores(long, "score", "Détection des échecs, par modèle", "Validation croisée"), "compare")

        st.subheader("Le Machine Learning fait-il mieux qu'une règle simple ?")
        rule = results["regle_simple"]
        st.write("Référence sans apprentissage : alerter tout élève dont la note **G1 est inférieure à 10**.")
        keys = ["accuracy", "precision", "recall", "f1", "f2"]
        show_table(pd.DataFrame({
            f"{best} (validation croisée)": models[best]["cv"], "Règle G1 < 10 (validation croisée)": rule["cv"],
            f"{best} (test)": models[best]["test"], "Règle G1 < 10 (test)": rule["test"],
        }).T[keys].astype(float).rename(columns=METRICS), highlight=False)
        early = results["scenarios"][0]
        st.warning(
            "**Les deux approches sont au même niveau** pour l'alerte après la 1re période : la note G1 contient "
            "l'essentiel de l'information. Le modèle apporte surtout une probabilité pour classer les élèves par "
            "priorité, et une prédiction possible **avant toute note** (scénario évalué, hors formulaire) : "
            f"recall de {pct(early['recall'], 0)}, precision de {pct(early['precision'], 0)}.")

        st.subheader("Pourquoi l'accuracy ne suffit pas")
        naive = results["reference_naive"]
        st.write(f"Prédire « réussite » pour tout le monde donne **{pct(naive['accuracy'])}** d'accuracy sur le test, "
                 "sans repérer **aucun** élève en échec (recall de 0 %).")
        st.markdown(
            "- **Recall** : parmi les élèves en échec, combien sont repérés ?\n"
            "- **Precision** : parmi les alertes, combien sont justifiées ?\n"
            "- **F1** : équilibre entre les deux.\n"
            "- **F2** : comme F1, mais le recall compte davantage. Manquer un élève en difficulté est plus grave "
            "que proposer une aide inutile.")

    with test_tab:
        data = results["dataset"]
        st.write(f"Mesure finale sur **{data['test']} élèves jamais utilisés**, dont {data['echecs_test']} échecs. "
                 "Ces résultats n'ont pas servi à choisir le modèle.")
        show_table(score_table(models, "test"))
        low, high = results["recall_test_ic95"]
        (found, missed), (false_alarm, _) = models[best]["test"]["confusion"]
        st.write(f"**{best}** repère **{found} échecs sur {found + missed}**, avec {false_alarm} fausses alertes. "
                 f"L'intervalle de confiance à 95 % du recall va de {pct(low, 0)} à {pct(high, 0)} : "
                 "il est large, car le test contient peu d'échecs.")
        cols = st.columns(2)
        for i, name in enumerate(MODEL_NAMES):
            with cols[i % 2]:
                title = name + (" (retenu)" if name == best else "")
                chart(fig_confusion(models[name]["test"]["confusion"], title), f"cm_{i}")

    with scenario_tab:
        f2 = [s["f2"] for s in results["scenarios"]]
        st.write(f"Résultats en validation croisée avec {best}. La note G1 fait passer le F2 de {num(f2[0], 3)} à "
                 f"{num(f2[1], 3)}. Ajouter G2 donne {num(f2[2], 3)}.")
        table = pd.DataFrame(results["scenarios"]).set_index("scenario")[list(METRICS)].rename(columns=METRICS)
        show_table(table)
        long = table[["Precision", "Recall", "F2"]].rename_axis("modele").reset_index().melt(
            "modele", var_name="variante", value_name="score")
        chart(fig_grouped_scores(long, "score", "Qualité selon le moment de la prédiction", "Validation croisée"),
              "scenarios")
        if f2[2] - f2[1] < 0.02:
            st.success("Attendre la 2e période n'apporte presque rien : l'application prédit donc "
                       "**après la 1re période**, quand il reste du temps pour agir.")
        else:
            st.write("L'application prédit **après la 1re période**, pour garder du temps pour agir.")

    with factor_tab:
        table = pd.DataFrame(results["importance"])
        chart(fig_importance(table), "importance")
        st.write("Chaque valeur indique combien le modèle perd en qualité quand on mélange la variable au hasard, "
                 "sur des élèves non vus à l'entraînement.")
        weak = sum(r["importance"] < 0.005 for r in results["importance"])
        st.write(f"{weak} variables sur {len(table)} ont une importance inférieure à 0,005 : "
                 "une fois G1 connue, elles n'apportent presque plus d'information.")
        st.caption("Ces facteurs aident à prédire. Ils ne prouvent pas qu'agir dessus changerait le résultat.")
