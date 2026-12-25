"""Nettoyage, démonstration sur données dégradées, et pipeline de prétraitement."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL, DEFAULT_SCENARIO, DOMAINS, RANDOM_STATE, TARGET, TEST_SIZE,
    feature_columns, numeric_features,
)

SCALERS = {"Aucune": None, "Min-max": MinMaxScaler, "Z-score": StandardScaler}


# --------------------------------------------------------------------------
# 1. Nettoyage (règles fixes : n'apprend rien des données, donc sans fuite)
# --------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Harmonise les textes, supprime les doublons, invalide les valeurs impossibles.

    Les valeurs hors domaine deviennent manquantes ; l'imputation est faite
    plus tard, dans le pipeline, à partir de l'entraînement seul.
    """
    df = df.copy()
    n_start = len(df)

    n_text = 0
    for col in [c for c in CATEGORICAL if c in df]:
        fixed = df[col].str.strip()
        if set(fixed.dropna().str.lower()) <= {"yes", "no"}:
            fixed = fixed.str.lower()
        n_text += int((fixed.notna() & (fixed != df[col])).sum())
        df[col] = fixed

    df = df.drop_duplicates().reset_index(drop=True)

    n_domain = 0
    for col, (low, high) in DOMAINS.items():
        if col in df:
            bad = df[col].notna() & ~df[col].between(low, high)
            n_domain += int(bad.sum())
            df[col] = df[col].mask(bad)

    report = {
        "lignes_avant": n_start,
        "lignes_apres": len(df),
        "doublons_supprimes": n_start - len(df),
        "textes_harmonises": n_text,
        "valeurs_hors_domaine": n_domain,
        "valeurs_manquantes": int(df.isna().sum().sum()),
    }
    return df, report


# --------------------------------------------------------------------------
# 2. Démonstration : copie volontairement dégradée du dataset réel
# --------------------------------------------------------------------------
DEMO_NUMERIC = ["age", "studytime", "absences", "G1"]
DEMO_CATEGORICAL = ["internet", "famsup"]


def make_degraded_copy(df: pd.DataFrame, missing_rate=0.08, n_duplicates=20) -> pd.DataFrame:
    """Ajoute des défauts ARTIFICIELS (manquants, doublons, erreurs de saisie).

    Sert uniquement à comparer les traitements à une vérité connue. Les modèles
    ne sont jamais entraînés sur cette copie. L'index d'origine est conservé.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    bad = df.copy()
    for col in DEMO_NUMERIC + DEMO_CATEGORICAL:
        rows = rng.choice(df.index, size=int(missing_rate * len(df)), replace=False)
        bad[col] = bad[col].mask(bad.index.isin(rows))
    # Erreurs de saisie : âges impossibles et casse / espaces incohérents.
    present = bad.index[bad["age"].notna()]
    bad.loc[rng.choice(present, size=6, replace=False), "age"] = 999
    present = bad.index[bad["internet"].notna()]
    rows = rng.choice(present, size=15, replace=False)
    bad.loc[rows, "internet"] = " " + bad.loc[rows, "internet"].str.upper()
    copies = bad.loc[rng.choice(bad.index, size=n_duplicates, replace=False)]
    return pd.concat([bad, copies])


def compare_imputations(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare les imputations en mesurant l'écart aux vraies valeurs masquées.

    Retourne l'erreur (RMSE, dans l'unité de la variable) et les chiffres sur
    la stratégie de suppression.
    """
    truth = df.reset_index(drop=True)
    degraded = make_degraded_copy(truth)
    degraded = degraded.loc[~degraded.index.duplicated()].sort_index()
    for col in DEMO_NUMERIC:
        degraded[col] = degraded[col].where(degraded[col].between(*DOMAINS[col]))

    # Toutes les variables numériques servent à trouver les voisins du KNN,
    # sauf G2 et G3 (inconnues au moment de la prédiction).
    cols = numeric_features()
    scaler = StandardScaler().fit(degraded[cols])
    knn = KNNImputer(n_neighbors=10).fit_transform(scaler.transform(degraded[cols]))
    knn = pd.DataFrame(scaler.inverse_transform(knn), columns=cols, index=degraded.index)

    rows = []
    for col in DEMO_NUMERIC:
        hidden = degraded[col].isna()
        real = truth.loc[hidden, col]
        filled = {
            "Moyenne": degraded[col].mean(),
            "Médiane": degraded[col].median(),
            "Valeur fréquente": degraded[col].mode()[0],
            "KNN (10 voisins)": knn.loc[hidden, col],
        }
        rows.append({"Variable": col, **{
            name: float(np.sqrt(((value - real) ** 2).mean())) for name, value in filled.items()
        }})

    used = DEMO_NUMERIC + DEMO_CATEGORICAL
    kept = int(degraded[used].notna().all(axis=1).sum())
    deletion = {"lignes_total": len(degraded), "lignes_conservees": kept,
                "part_perdue": 1 - kept / len(degraded)}
    return pd.DataFrame(rows), deletion


# --------------------------------------------------------------------------
# 3. Découpage et pipeline
# --------------------------------------------------------------------------
def split_data(df: pd.DataFrame):
    """Découpage stratifié 80/20 : même taux d'échec dans les deux ensembles.

    X contient toutes les variables possibles ; chaque pipeline ne retient que
    celles de son scénario.
    """
    X, y = df.drop(columns=["G3", TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor(scenario=DEFAULT_SCENARIO, scaling="Z-score") -> ColumnTransformer:
    """Imputation + normalisation + encodage, ajustés sur l'entraînement seul."""
    num_steps = [("imputation", SimpleImputer(strategy="median"))]
    if SCALERS[scaling] is not None:
        num_steps.append(("normalisation", SCALERS[scaling]()))
    categorical = Pipeline([
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_features(scenario)),
        ("cat", categorical, CATEGORICAL),
    ], verbose_feature_names_out=False)


def preprocess_preview(X_train: pd.DataFrame, n=8, scaling="Z-score") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quelques lignes avant et après transformation."""
    X = X_train[feature_columns()]
    pre = build_preprocessor(scaling=scaling).fit(X)
    after = pd.DataFrame(pre.transform(X.head(n)), columns=pre.get_feature_names_out(), index=X.index[:n])
    return X.head(n), after.round(2)
