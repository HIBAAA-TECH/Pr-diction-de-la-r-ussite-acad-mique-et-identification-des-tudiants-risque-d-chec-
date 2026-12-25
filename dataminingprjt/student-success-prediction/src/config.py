"""Configuration centrale : chemins, variables, constantes et couleurs."""
import os
from pathlib import Path

# Calcul parallèle, en laissant des cœurs libres pour le reste de la machine.
N_JOBS = max(1, (os.cpu_count() or 2) * 2 // 3)

# --- Reproductibilité -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
PASS_MARK = 10  # note finale minimale (sur 20) pour réussir

# --- Chemins ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RAW_CSV = DATA_DIR / "student-por.csv"  # fichier UCI d'origine, jamais modifié
STUDENTS_CSV = DATA_DIR / "students.csv"  # même contenu + variable Success
MODEL_FILE = MODELS_DIR / "best_model.pkl"
CLUSTER_FILE = MODELS_DIR / "kmeans.pkl"
RESULTS_FILE = MODELS_DIR / "results.json"

# --- Cible ------------------------------------------------------------------
TARGET = "Success"  # 1 = réussite, 0 = échec
FAIL = 0  # classe que l'on cherche à détecter
CLASS_NAMES = {1: "Réussite", 0: "Échec"}

# --- Variables --------------------------------------------------------------
# Notes disponibles selon le moment de l'année où l'on prédit.
SCENARIOS = {
    "Début d'année (sans note)": [],
    "Après la 1re période (G1)": ["G1"],
    "Après la 2e période (G1 + G2)": ["G1", "G2"],
}
DEFAULT_SCENARIO = "Après la 1re période (G1)"

# Variables quantitatives et ordinales (échelles ordonnées, donc numériques).
BASE_NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
# Variables qualitatives nominales (encodage one-hot).
CATEGORICAL = [
    "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
]
# `school` est écartée : l'identité d'un des deux lycées étudiés ne se
# généralise à aucun autre établissement.
EXCLUDED = ["school"]

# Domaine de validité de chaque variable numérique (intégrité de domaine).
DOMAINS = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4),
    "studytime": (1, 4), "failures": (0, 3), "famrel": (1, 5),
    "freetime": (1, 5), "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5),
    "health": (1, 5), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20),
    "G3": (0, 20),
}

LABELS = {
    "school": "Lycée", "sex": "Sexe", "age": "Âge", "address": "Zone d'habitation",
    "famsize": "Taille de la famille", "Pstatus": "Situation des parents",
    "Medu": "Niveau d'études de la mère", "Fedu": "Niveau d'études du père",
    "Mjob": "Profession de la mère", "Fjob": "Profession du père",
    "reason": "Raison du choix du lycée", "guardian": "Responsable légal",
    "traveltime": "Temps de trajet", "studytime": "Temps d'étude hebdomadaire",
    "failures": "Échecs antérieurs", "schoolsup": "Soutien scolaire de l'établissement",
    "famsup": "Soutien éducatif familial", "paid": "Cours particuliers payants",
    "activities": "Activités extrascolaires", "nursery": "École maternelle fréquentée",
    "higher": "Souhaite faire des études supérieures", "internet": "Accès à Internet",
    "romantic": "En couple", "famrel": "Qualité des relations familiales",
    "freetime": "Temps libre", "goout": "Sorties entre amis",
    "Dalc": "Alcool en semaine", "Walc": "Alcool le week-end",
    "health": "État de santé", "absences": "Absences",
    "G1": "Note 1re période", "G2": "Note 2e période", "G3": "Note finale",
    "Success": "Résultat",
}

VALUE_LABELS = {
    "sex": {"F": "Féminin", "M": "Masculin"},
    "address": {"U": "Urbaine", "R": "Rurale"},
    "famsize": {"LE3": "3 personnes ou moins", "GT3": "Plus de 3 personnes"},
    "Pstatus": {"T": "Vivent ensemble", "A": "Séparés"},
    "Mjob": {"teacher": "Enseignement", "health": "Santé", "services": "Services / administration",
             "at_home": "Au foyer", "other": "Autre"},
    "Fjob": {"teacher": "Enseignement", "health": "Santé", "services": "Services / administration",
             "at_home": "Au foyer", "other": "Autre"},
    "reason": {"home": "Proximité", "reputation": "Réputation", "course": "Offre de cours", "other": "Autre"},
    "guardian": {"mother": "Mère", "father": "Père", "other": "Autre"},
    "traveltime": {1: "< 15 min", 2: "15 à 30 min", 3: "30 min à 1 h", 4: "> 1 h"},
    "studytime": {1: "< 2 h", 2: "2 à 5 h", 3: "5 à 10 h", 4: "> 10 h"},
    "Medu": {0: "Aucun", 1: "Primaire (4 ans)", 2: "Collège", 3: "Secondaire", 4: "Supérieur"},
    "Fedu": {0: "Aucun", 1: "Primaire (4 ans)", 2: "Collège", 3: "Secondaire", 4: "Supérieur"},
    "failures": {0: "0", 1: "1", 2: "2", 3: "3 ou plus"},
}
for _col in ("schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"):
    VALUE_LABELS[_col] = {"yes": "Oui", "no": "Non"}

# --- Couleurs (palette vérifiée pour le daltonisme) --------------------------
COLOR_SUCCESS = "#257de0"
COLOR_FAIL = "#f47230"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CLASS_COLORS = {"Réussite": COLOR_SUCCESS, "Échec": COLOR_FAIL}


def numeric_features(scenario: str = DEFAULT_SCENARIO) -> list[str]:
    """Variables numériques disponibles dans le scénario choisi."""
    return BASE_NUMERIC + SCENARIOS[scenario]


def feature_columns(scenario: str = DEFAULT_SCENARIO) -> list[str]:
    """Toutes les variables d'entrée du scénario. G3 n'y figure jamais."""
    return numeric_features(scenario) + CATEGORICAL


def value_label(column: str, value) -> str:
    """Traduit une valeur codée en texte lisible."""
    mapping = VALUE_LABELS.get(column, {})
    if value in mapping:
        return mapping[value]
    if isinstance(value, float) and value.is_integer():
        return mapping.get(int(value), str(int(value)))
    return str(value)
