"""Prédiction pour un élève : probabilité, risque, facteurs et recommandations."""
import json

import joblib
import pandas as pd

from src.config import (
    CATEGORICAL, CLUSTER_FILE, DOMAINS, LABELS, MODEL_FILE, RESULTS_FILE, VALUE_LABELS, value_label,
)


class ModelError(Exception):
    """Modèle absent, illisible, ou saisie invalide."""


def load_artifacts() -> tuple[dict, dict, dict]:
    """Recharge le classifieur, le K-Means et les résultats sauvegardés."""
    try:
        bundle = joblib.load(MODEL_FILE)
        cluster = joblib.load(CLUSTER_FILE)
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelError("Modèles absents. Lancez d'abord : python train.py") from exc
    except Exception as exc:  # fichier corrompu ou versions incompatibles
        raise ModelError(f"Modèles illisibles ({exc}). Relancez : python train.py") from exc
    return bundle, cluster, results


def validate_student(student: dict, columns: list[str]) -> pd.DataFrame:
    """Vérifie la saisie et la convertit en tableau d'une ligne."""
    missing = [LABELS[c] for c in columns if student.get(c) is None]
    if missing:
        raise ModelError(f"Informations manquantes : {', '.join(missing)}")
    for col in columns:
        value = student[col]
        if col in CATEGORICAL:
            if value not in VALUE_LABELS[col]:
                raise ModelError(f"{LABELS[col]} : valeur inconnue « {value} »")
        else:
            low, high = DOMAINS[col]
            if isinstance(value, (str, bool)) or not low <= value <= high:
                raise ModelError(f"{LABELS[col]} : la valeur doit être comprise entre {low} et {high}")
    return pd.DataFrame([{c: student[c] for c in columns}])


def risk_level(p_fail: float, threshold: float) -> str:
    """Élevé dès le seuil d'alerte du modèle, modéré à partir de sa moitié."""
    if p_fail >= threshold:
        return "Élevé"
    return "Modéré" if p_fail >= threshold / 2 else "Faible"


def explain(model, row: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Contribution de chaque variable à la prédiction de cet élève.

    On remplace une variable à la fois par la valeur typique (médiane ou valeur
    fréquente de l'entraînement) et on mesure la variation de P(réussite).
    Effet négatif : la valeur de l'élève fait baisser ses chances estimées.
    Ce sont des associations apprises par le modèle, pas des causes.
    """
    changed = [c for c in row.columns if row.at[0, c] != reference[c]]
    columns = ["variable", "valeur", "reference", "effet"]
    if not changed:
        return pd.DataFrame(columns=columns)
    variants = pd.concat([row] * len(changed), ignore_index=True).astype(
        {c: float for c in row.columns if c not in CATEGORICAL})
    for i, col in enumerate(changed):
        variants.at[i, col] = reference[col]
    p_actual = model.predict_proba(row)[0, 1]
    effects = p_actual - model.predict_proba(variants)[:, 1]
    table = pd.DataFrame({
        "variable": changed,
        "valeur": [value_label(c, row.at[0, c]) for c in changed],
        "reference": [value_label(c, reference[c]) for c in changed],
        "effet": effects,
    }, columns=columns)
    return table.sort_values("effet", key=abs, ascending=False, ignore_index=True)


def recommend(student: dict, level: str) -> list[str]:
    """Conseils issus de règles pédagogiques explicites (et non du modèle).

    Ils ne portent que sur des éléments modifiables.
    """
    tips = []
    if student["G1"] < 10:
        tips.append("**Remise à niveau** : la note de 1re période est sous la moyenne. "
                    "Cibler les notions non acquises avec l'enseignant.")
    elif student["G1"] < 12:
        tips.append("**Consolider les acquis** : la note de 1re période laisse peu de marge. "
                    "Prévoir des exercices réguliers.")
    if student["failures"] > 0:
        tips.append("**Suivi individuel** : des échecs antérieurs justifient un point régulier avec un tuteur.")
    if student["absences"] >= 10:
        tips.append("**Assiduité** : rechercher la cause des absences et organiser le rattrapage des cours.")
    if student["studytime"] == 1:
        tips.append("**Temps d'étude** : viser progressivement au moins 2 à 5 heures par semaine, "
                    "avec un planning fixe.")
    if student["goout"] >= 4 and student["studytime"] <= 2:
        tips.append("**Équilibre** : réserver des créneaux de travail avant les sorties.")
    if student["Walc"] >= 4 or student["Dalc"] >= 3:
        tips.append("**Bien-être** : proposer un échange confidentiel avec un professionnel de santé scolaire.")
    if student["schoolsup"] == "no" and level != "Faible":
        tips.append("**Soutien scolaire** : proposer le dispositif de soutien de l'établissement.")
    if student["internet"] == "no":
        tips.append("**Ressources** : faciliter l'accès à Internet et aux supports de cours dans l'établissement.")
    if student["higher"] == "no" and level != "Faible":
        tips.append("**Orientation** : un entretien peut aider à préciser un projet motivant.")
    if not tips:
        tips.append("**Continuer ainsi** : aucun point d'alerte dans les informations saisies.")
    return tips


def predict_student(student: dict, bundle: dict, cluster: dict | None = None) -> dict:
    """Prédiction complète à partir des modèles entraînés."""
    row = validate_student(student, bundle["columns"])
    p_success = float(bundle["model"].predict_proba(row)[0, 1])
    level = risk_level(1 - p_success, bundle["threshold"])
    result = {
        "prediction": 0 if 1 - p_success >= bundle["threshold"] else 1,
        "p_success": p_success,
        "threshold": bundle["threshold"],
        "risk": level,
        "factors": explain(bundle["model"], row, bundle["reference"]),
        "recommendations": recommend(student, level),
    }
    if cluster is not None:
        label = int(cluster["model"].predict(row[cluster["features"]])[0])
        result["cluster"] = cluster["names"][label]
    return result
