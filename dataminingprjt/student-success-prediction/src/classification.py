"""Classification : construction, comparaison, réglage et choix du modèle.

Règle d'or : toutes les décisions sont prises par validation croisée sur
l'ensemble d'entraînement. L'ensemble de test ne sert qu'à la mesure finale.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import DEFAULT_SCENARIO, N_JOBS, PASS_MARK, RANDOM_STATE, feature_columns
from src.evaluation import best_threshold, compute_metrics, f2_fail, predict_with_threshold
from src.preprocessing import build_preprocessor

MODEL_NAMES = ["Arbre de décision", "Random Forest", "KNN", "Régression logistique"]
IMBALANCE = ["Aucun", "Pondération", "Sur-échantillonnage"]


class OversampledClassifier(ClassifierMixin, BaseEstimator):
    """Duplique au hasard les élèves en échec avant d'entraîner le modèle.

    Le sur-échantillonnage a lieu dans fit(), donc uniquement sur les plis
    d'entraînement : aucun élève dupliqué ne se retrouve dans la validation.
    """

    def __init__(self, estimator=None, random_state=RANDOM_STATE):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        rng = np.random.default_rng(self.random_state)
        index = [np.arange(len(y))]
        for cls, count in zip(self.classes_, counts):
            index.append(rng.choice(np.flatnonzero(y == cls), size=counts.max() - count, replace=True))
        index = np.concatenate(index)
        self.estimator_ = clone(self.estimator).fit(X[index], y[index])
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X))


def _base_estimator(name: str, class_weight=None):
    if name == "Arbre de décision":
        return DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=class_weight)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight=class_weight)
    if name == "KNN":
        return KNeighborsClassifier()
    if name == "Régression logistique":
        return LogisticRegression(max_iter=2000, class_weight=class_weight)
    raise ValueError(f"Algorithme inconnu : {name}")


def build_model(name, scenario=DEFAULT_SCENARIO, scaling="Z-score", imbalance="Aucun") -> Pipeline:
    """Pipeline complet : prétraitement + algorithme."""
    if imbalance == "Pondération" and name == "KNN":
        raise ValueError("KNN n'accepte pas la pondération des classes.")
    estimator = _base_estimator(name, "balanced" if imbalance == "Pondération" else None)
    if imbalance == "Sur-échantillonnage":
        estimator = OversampledClassifier(estimator)
    return Pipeline([("pretraitement", build_preprocessor(scenario, scaling)), ("modele", estimator)])


# --------------------------------------------------------------------------
# Validation croisée
# --------------------------------------------------------------------------
def _cv(repeats=3):
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=RANDOM_STATE)


SCORING = {
    "f2": make_scorer(f2_fail),
    "recall": make_scorer(lambda y, p: compute_metrics(y, p)["recall"]),
    "precision": make_scorer(lambda y, p: compute_metrics(y, p)["precision"]),
    "accuracy": "accuracy",
}


def cv_scores(model, X, y) -> dict:
    """Moyenne sur 15 plis (5 plis x 3 répétitions), et écart-type du F2."""
    out = cross_validate(model, X, y, cv=_cv(), scoring=SCORING, n_jobs=N_JOBS)
    scores = {m: float(out[f"test_{m}"].mean()) for m in SCORING}
    scores["f2_std"] = float(out["test_f2"].std())
    return scores


def compare_preprocessing(X, y) -> tuple[list[dict], list[dict]]:
    """Itérations 1 et 2 : effet de la normalisation puis du rééquilibrage."""
    scaling_rows, imbalance_rows = [], []
    for name in MODEL_NAMES:
        for scaling in ["Aucune", "Min-max", "Z-score"]:
            scores = cv_scores(build_model(name, scaling=scaling), X, y)
            scaling_rows.append({"modele": name, "variante": scaling, **scores})
        for imbalance in IMBALANCE:
            if imbalance == "Pondération" and name == "KNN":
                continue
            scores = cv_scores(build_model(name, imbalance=imbalance), X, y)
            imbalance_rows.append({"modele": name, "variante": imbalance, **scores})
    return scaling_rows, imbalance_rows


# --------------------------------------------------------------------------
# Itération 3 : hyperparamètres
# --------------------------------------------------------------------------
PARAM_GRIDS = {
    "Arbre de décision": {"max_depth": [3, 4, 5, 7], "min_samples_leaf": [5, 10, 20]},
    "Random Forest": {"max_depth": [4, 7, None], "min_samples_leaf": [2, 5, 10]},
    "KNN": {"n_neighbors": [5, 11, 21, 31], "weights": ["uniform", "distance"]},
    "Régression logistique": {"alpha": [1, 3, 10, 30, 100, 300]},
}


def tune_model(name, X, y, scenario=DEFAULT_SCENARIO) -> tuple[Pipeline, dict, float]:
    """Recherche sur grille avec rééquilibrage (KNN : sur-échantillonnage)."""
    if name == "KNN":
        model = build_model(name, scenario, imbalance="Sur-échantillonnage")
        prefix = "modele__estimator__"
    else:
        model = build_model(name, scenario, imbalance="Pondération")
        prefix = "modele__"
    grid = {prefix + k: v for k, v in PARAM_GRIDS[name].items()}
    search = GridSearchCV(model, grid, scoring=SCORING["f2"], cv=_cv(2), n_jobs=N_JOBS).fit(X, y)
    params = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params, float(search.best_score_)


# --------------------------------------------------------------------------
# Itération 4 : calibration et seuil de décision
# --------------------------------------------------------------------------
def calibrated(model) -> CalibratedClassifierCV:
    """Corrige les probabilités, faussées par le rééquilibrage des classes."""
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return CalibratedClassifierCV(clone(model), method="sigmoid", cv=folds)


def _fold_p_fail(model, X_train, y_train, X_valid):
    """P(échec) d'un pli de validation (fonction isolée pour le calcul parallèle)."""
    return calibrated(model).fit(X_train, y_train).predict_proba(X_valid)[:, 0]


def threshold_cv(model, X, y, repeats=3) -> dict:
    """Évalue modèle + seuil sans biais de réglage.

    Pour chaque pli, le seuil est choisi sur les autres plis, puis appliqué au
    pli mis de côté. Le seuil final est choisi sur toutes les probabilités
    hors-pli (moyennées sur les répétitions).
    """
    y_arr = np.asarray(y)
    all_p, fold_metrics = [], []
    all_folds = [list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + r).split(X, y_arr))
                 for r in range(repeats)]
    predictions = iter(Parallel(n_jobs=N_JOBS)(
        delayed(_fold_p_fail)(model, X.iloc[train], y_arr[train], X.iloc[valid])
        for folds in all_folds for train, valid in folds))
    for folds in all_folds:
        p = np.zeros(len(y_arr))
        for _, valid in folds:
            p[valid] = next(predictions)
        for _, valid in folds:
            others = np.setdiff1d(np.arange(len(y_arr)), valid)
            threshold = best_threshold(y_arr[others], p[others])
            fold_metrics.append(compute_metrics(
                y_arr[valid], predict_with_threshold(p[valid], threshold), p[valid]))
        all_p.append(p)
    table = pd.DataFrame(fold_metrics).drop(columns="confusion")
    p_mean = np.mean(all_p, axis=0)
    return {
        "threshold": best_threshold(y_arr, p_mean),
        "scores": {k: float(v) for k, v in table.mean().items()},
        "f2_std": float(table["f2"].std()),
        "p_fail": p_mean,
    }


def simple_rule(X) -> np.ndarray:
    """Référence sans apprentissage : alerte si la note G1 est sous la moyenne."""
    return np.where(X["G1"] < PASS_MARK, 0, 1)


def simple_rule_cv(X, y, repeats=3) -> dict:
    """Évalue la règle sur les mêmes plis que les modèles, pour comparer à égalité."""
    y_arr, pred, rows = np.asarray(y), simple_rule(X), []
    for r in range(repeats):
        for _, valid in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + r).split(X, y_arr):
            rows.append(compute_metrics(y_arr[valid], pred[valid]))
    return {k: float(v) for k, v in pd.DataFrame(rows).drop(columns="confusion").mean().items()}


# --------------------------------------------------------------------------
# Facteurs globaux
# --------------------------------------------------------------------------
def global_importance(model, X, y, scenario=DEFAULT_SCENARIO) -> pd.DataFrame:
    """Importance par permutation, mesurée sur des plis non vus à l'entraînement.

    Valeur = baisse de l'aire ROC quand on mélange la variable.
    """
    cols = feature_columns(scenario)
    X = X[cols]
    values = []
    for train, valid in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X, y):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(fitted, X.iloc[valid], y.iloc[valid], scoring="roc_auc",
                                        n_repeats=20, random_state=RANDOM_STATE, n_jobs=N_JOBS)
        values.append(result.importances_mean)
    return (pd.DataFrame({"variable": cols, "importance": np.mean(values, axis=0)})
            .sort_values("importance", ascending=False, ignore_index=True))
