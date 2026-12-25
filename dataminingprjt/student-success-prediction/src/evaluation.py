"""Mesures d'évaluation. La classe « positive » est partout l'ÉCHEC (0)."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    fbeta_score, precision_score, recall_score, roc_auc_score,
)

from src.config import FAIL


def f2_fail(y_true, y_pred) -> float:
    """F2 de la classe échec : le recall pèse plus que la précision."""
    return fbeta_score(y_true, y_pred, beta=2, pos_label=FAIL, zero_division=0)


def predict_with_threshold(p_fail, threshold: float) -> np.ndarray:
    """0 (échec) si P(échec) atteint le seuil, sinon 1 (réussite)."""
    return np.where(np.asarray(p_fail) >= threshold, 0, 1)


def compute_metrics(y_true, y_pred, p_fail=None) -> dict:
    """Toutes les mesures ; precision, recall, F1 et F2 concernent l'échec."""
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=FAIL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=FAIL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=FAIL, zero_division=0),
        "f2": f2_fail(y_true, y_pred),
        # Lignes = réalité, colonnes = prédiction, ordre [échec, réussite].
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if p_fail is not None:
        is_fail = (np.asarray(y_true) == FAIL).astype(int)
        result["roc_auc"] = roc_auc_score(is_fail, p_fail)
        result["pr_auc"] = average_precision_score(is_fail, p_fail)
    return {k: v if isinstance(v, list) else float(v) for k, v in result.items()}


def best_threshold(y_true, p_fail) -> float:
    """Seuil sur P(échec) qui maximise le F2."""
    grid = np.round(np.arange(0.05, 0.71, 0.01), 2)
    scores = [f2_fail(y_true, predict_with_threshold(p_fail, t)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def wilson_interval(successes: int, n: int, z=1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion (adapté aux petits effectifs)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(center - half), float(center + half)
