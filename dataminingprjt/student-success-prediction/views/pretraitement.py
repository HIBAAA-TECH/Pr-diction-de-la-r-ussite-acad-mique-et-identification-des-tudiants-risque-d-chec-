"""Page 3 : nettoyage et transformations."""
import pandas as pd
import streamlit as st

from src.config import LABELS, TARGET
from src.eda import fig_grouped_scores
from src.preprocessing import SCALERS, clean_data, make_degraded_copy, preprocess_preview, split_data
from views.common import chart, get_artifacts, get_data, pct


def render():
    df = get_data()
    _, _, results = get_artifacts()
    st.title("Prétraitement")
    quality_tab, demo_tab, transform_tab, balance_tab = st.tabs(
        ["Qualité des données", "Démonstration du nettoyage", "Transformations", "Déséquilibre des classes"])

    with quality_tab:
        r = results["nettoyage"]
        cols = st.columns(4)
        cols[0].metric("Doublons", r["doublons_supprimes"])
        cols[1].metric("Valeurs manquantes", r["valeurs_manquantes"])
        cols[2].metric("Valeurs hors domaine", r["valeurs_hors_domaine"])
        cols[3].metric("Lignes conservées", f"{r['lignes_apres']} / {r['lignes_avant']}")
        st.write("Le fichier d'origine est propre : le nettoyage est appliqué mais ne modifie rien.")
        st.markdown(
            "| Observation | Traitement |\n|---|---|\n"
            "| Variables nominales (texte) | Encodage one-hot |\n"
            "| Variables ordinales (ex. temps d'étude 1 à 4) | Gardées en nombres, l'ordre a un sens |\n"
            "| Échelles différentes (absences 0-32, sorties 1-5) | Normalisation z-score |\n"
            "| Environ 15 % d'échecs | Rééquilibrage et seuil de décision adapté |\n"
            "| Note finale G3 | Retirée, car elle définit la cible |\n"
            "| Lycée | Écarté, car il ne se généralise pas à d'autres établissements |")

    with demo_tab:
        st.warning("**Démonstration.** Les défauts ci-dessous sont ajoutés artificiellement à une copie du dataset. "
                   "Les modèles ne sont jamais entraînés sur cette copie.")
        degraded = make_degraded_copy(df)
        cleaned, report = clean_data(degraded)
        st.subheader("Avant et après nettoyage")
        st.dataframe(pd.DataFrame({
            "Avant": [len(degraded), report["doublons_supprimes"], report["textes_harmonises"],
                      report["valeurs_hors_domaine"]],
            "Après": [len(cleaned), int(cleaned.duplicated().sum()), 0, 0],
        }, index=["Lignes", "Doublons", "Textes mal saisis", "Valeurs impossibles (âge 999)"]))
        missing = pd.DataFrame({"Avant nettoyage": degraded.isna().sum(), "Après nettoyage": cleaned.isna().sum()})
        missing = missing[missing.sum(axis=1) > 0]
        missing.index = [LABELS[c] for c in missing.index]
        st.write("Valeurs manquantes. Les âges impossibles deviennent des valeurs manquantes, "
                 "imputées ensuite dans le pipeline :")
        st.dataframe(missing)

        st.subheader("Quelle stratégie pour les valeurs manquantes ?")
        loss = results["imputation"]["suppression"]
        st.write(f"**Suppression** : on perdrait {pct(loss['part_perdue'])} des élèves "
                 f"({loss['lignes_total'] - loss['lignes_conservees']} sur {loss['lignes_total']}). "
                 "C'est trop pour un petit dataset.")
        errors = pd.DataFrame(results["imputation"]["erreurs"])
        errors["Variable"] = errors["Variable"].map(LABELS)
        st.write("**Imputation** : erreur moyenne (RMSE) par rapport aux vraies valeurs masquées. "
                 "Le plus bas est le meilleur.")
        st.dataframe(errors.set_index("Variable").style.format("{:.2f}", decimal=",").highlight_min(axis=1, color="#cce3fd"))
        st.write("Aucune méthode ne gagne partout : les voisins aident pour la note G1, la moyenne pour les absences. Le pipeline utilise la "
                 "**médiane**, simple et peu sensible aux valeurs extrêmes ; elle n'intervient pas sur ce fichier complet.")

    with transform_tab:
        X_train, X_test, y_train, y_test = split_data(df)
        st.subheader("Séparation entraînement / test")
        st.dataframe(pd.DataFrame({
            "Élèves": [len(X_train), len(X_test)],
            "Échecs": [int((y_train == 0).sum()), int((y_test == 0).sum())],
            "Taux d'échec": [pct(1 - y_train.mean()), pct(1 - y_test.mean())],
        }, index=["Entraînement (80 %)", "Test (20 %)"]))
        st.success("**Pas de fuite de données** : médianes, moyennes et catégories sont calculées sur "
                   "l'entraînement seul, puis appliquées au test.")
        scaling = st.selectbox("Normalisation à visualiser", list(SCALERS), index=2)
        before, after = preprocess_preview(X_train, scaling=scaling)
        st.write("**Avant**")
        st.dataframe(before)
        st.write("**Après**")
        st.dataframe(after)

        st.subheader("Effet de la normalisation")
        rows = pd.DataFrame(results["normalisation"])
        chart(fig_grouped_scores(rows, "f2", "F2 sur la classe échec, selon la normalisation", "F2 (validation croisée)"),
              "scaling")
        st.write("Les arbres y sont presque insensibles, car ils comparent chaque variable à un seuil. "
                 "KNN et la régression logistique réagissent fortement. Résultat inattendu : KNN détecte mieux les "
                 "échecs **sans** normalisation. La note G1, d'amplitude plus grande, pèse alors davantage dans les "
                 "distances, et c'est la variable la plus utile. Nous gardons le z-score, qui évite de faire "
                 "dépendre le modèle des unités choisies.")

    with balance_tab:
        n_fail = int((df[TARGET] == 0).sum())
        st.write(f"Seulement **{n_fail} échecs sur {len(df)}** élèves. Sans correction, un modèle a intérêt à "
                 "prédire presque toujours « réussite ».")
        rows = pd.DataFrame(results["reequilibrage"])
        metric = st.segmented_control("Mesure", ["recall", "precision", "f2"], default="recall",
                                      format_func={"recall": "Recall", "precision": "Precision", "f2": "F2"}.get)
        metric = metric or "recall"
        chart(fig_grouped_scores(rows, metric, "Effet du rééquilibrage sur la détection des échecs",
                                 "Validation croisée"), "balance")
        st.caption("KNN n'accepte pas la pondération des classes. Le sur-échantillonnage duplique des élèves en échec "
                   "uniquement dans les données d'entraînement de chaque pli.")
