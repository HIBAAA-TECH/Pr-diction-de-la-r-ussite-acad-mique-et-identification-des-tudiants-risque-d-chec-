"""Segmentation des élèves par K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import RANDOM_STATE, TARGET

# Comportements et résultats connus en cours d'année. Ni G3 ni Success :
# ils servent seulement, après coup, à décrire les groupes.
CLUSTER_FEATURES = ["G1", "failures", "absences", "studytime", "goout", "freetime", "Dalc", "Walc"]
K_RANGE = range(2, 9)


def _log_skewed(X: pd.DataFrame) -> pd.DataFrame:
    """Compresse les absences : quelques valeurs extrêmes fausseraient les distances."""
    X = X.copy()
    X["absences"] = np.log1p(X["absences"])
    return X


def make_kmeans(k: int) -> Pipeline:
    return Pipeline([
        ("log", FunctionTransformer(_log_skewed)),
        ("normalisation", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)),
    ])


def evaluate_k(df: pd.DataFrame) -> pd.DataFrame:
    """Inertie (coude), silhouette et stabilité pour chaque k.

    Stabilité : ressemblance (indice de Rand ajusté, 1 = identique) entre les
    groupes obtenus sur toutes les données et sur des échantillons de 80 %.
    """
    X = df[CLUSTER_FEATURES]
    rng = np.random.default_rng(RANDOM_STATE)
    samples = [rng.choice(len(X), int(0.8 * len(X)), replace=False) for _ in range(10)]
    rows = []
    for k in K_RANGE:
        model = make_kmeans(k).fit(X)
        labels = model.predict(X)
        stability = [adjusted_rand_score(labels[s], make_kmeans(k).fit_predict(X.iloc[s])) for s in samples]
        rows.append({
            "k": k,
            "inertie": float(model["kmeans"].inertia_),
            "silhouette": float(silhouette_score(model[:-1].transform(X), labels)),
            "stabilite": float(np.mean(stability)),
        })
    return pd.DataFrame(rows)


def elbow_k(table: pd.DataFrame) -> int:
    """Coude : point le plus éloigné de la droite joignant les extrémités."""
    x = (table["k"] - table["k"].min()) / (table["k"].max() - table["k"].min())
    y = (table["inertie"] - table["inertie"].min()) / (table["inertie"].max() - table["inertie"].min())
    return int(table.loc[(1 - x - y).idxmax(), "k"])


def choose_k(table: pd.DataFrame) -> int:
    """Plus grand k restant stable (>= 0,8) et proche de la meilleure silhouette.

    Le coude seul est peu marqué sur ces données : il est complété par ces deux
    critères. À qualité équivalente, un k plus grand décrit plus de profils.
    """
    good = table[(table["silhouette"] >= 0.95 * table["silhouette"].max()) & (table["stabilite"] >= 0.8)]
    return int(good["k"].max()) if len(good) else int(table.loc[table["silhouette"].idxmax(), "k"])


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Nomme les groupes d'après leurs moyennes réelles."""
    if len(profile) != 3:  # les noms ci-dessous ne valent que pour 3 profils
        return {int(i): f"Groupe {n + 1}" for n, i in enumerate(profile.index)}
    struggling = profile["failures"].idxmax()
    others = profile.drop(index=struggling)
    regular = others["G1"].idxmax()
    social = others.drop(index=regular).index[0]
    return {int(regular): "Réguliers et performants",
            int(social): "Moyens, très tournés vers les sorties",
            int(struggling): "En difficulté académique"}


def project_2d(model: Pipeline, df: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    """Projection ACP en 2 dimensions, pour la visualisation seulement."""
    Z = model[:-1].transform(df[CLUSTER_FEATURES])
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pd.DataFrame(pca.fit_transform(Z), columns=["axe1", "axe2"], index=df.index)
    return points, pca.explained_variance_ratio_.tolist()


def describe_clusters(df: pd.DataFrame, labels) -> pd.DataFrame:
    """Moyennes par groupe, effectif et taux d'échec observé."""
    grouped = df.groupby(np.asarray(labels))
    profile = grouped[CLUSTER_FEATURES].mean()
    profile["effectif"] = grouped.size()
    profile["taux_echec"] = 1 - grouped[TARGET].mean()
    return profile
