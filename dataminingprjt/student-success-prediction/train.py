"""Entraînement complet : python train.py

Produit data/students.csv, models/best_model.pkl, models/kmeans.pkl et
models/results.json. L'application et les documents lisent ces fichiers :
aucun résultat n'est saisi à la main.
"""
import json
import os
import platform
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # le parallélisme est géré par joblib

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.classification import (
    MODEL_NAMES, calibrated, compare_preprocessing, global_importance, simple_rule, simple_rule_cv,
    threshold_cv, tune_model,
)
from src.clustering import (
    CLUSTER_FEATURES, choose_k, describe_clusters, elbow_k, evaluate_k, make_kmeans, name_clusters,
)
from src.config import (
    CATEGORICAL, CLUSTER_FILE, DEFAULT_SCENARIO, MODEL_FILE, MODELS_DIR, RANDOM_STATE, RESULTS_FILE,
    SCENARIOS, feature_columns,
)
from src.data_loader import export_students, load_students
from src.evaluation import compute_metrics, predict_with_threshold, wilson_interval
from src.preprocessing import clean_data, compare_imputations, split_data


def records(table: pd.DataFrame) -> list[dict]:
    return table.to_dict(orient="records")


def main() -> None:
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:5.0f} s] {message}", flush=True)

    export_students()
    df, cleaning = clean_data(load_students())
    X_train, X_test, y_train, y_test = split_data(df)
    log(f"Données : {len(X_train)} élèves en entraînement, {len(X_test)} en test")

    imputation, deletion = compare_imputations(df)
    scaling, imbalance = compare_preprocessing(X_train, y_train)
    log("Itérations 1 et 2 : normalisation et rééquilibrage")

    # Itérations 3 et 4 : hyperparamètres, puis calibration et seuil.
    models, tuned = {}, {}
    for name in MODEL_NAMES:
        tuned[name], params, tuning_f2 = tune_model(name, X_train, y_train)
        cv = threshold_cv(tuned[name], X_train, y_train)
        models[name] = {"params": params, "f2_apres_reglage": tuning_f2, "threshold": cv["threshold"],
                        "cv": cv["scores"], "cv_f2_std": cv["f2_std"]}
        log(f"{name} : F2 = {cv['scores']['f2']:.3f} en validation croisée")

    # Le choix se fait ICI, avant tout usage de l'ensemble de test.
    best = max(models, key=lambda n: models[n]["cv"]["f2"])
    log(f"Modèle retenu : {best}")

    scenarios = []
    for scenario in SCENARIOS:
        if scenario == DEFAULT_SCENARIO:
            scores = models[best]["cv"]
        else:
            model, _, _ = tune_model(best, X_train, y_train, scenario)
            scores = threshold_cv(model, X_train, y_train)["scores"]
        scenarios.append({"scenario": scenario, **scores})
    importance = global_importance(tuned[best], X_train, y_train)
    log("Scénarios et importance des variables")

    # Mesure finale sur le test.
    final_model = None
    for name in MODEL_NAMES:
        fitted = calibrated(tuned[name]).fit(X_train[feature_columns()], y_train)
        p_fail = fitted.predict_proba(X_test[feature_columns()])[:, 0]
        models[name]["test"] = compute_metrics(
            y_test, predict_with_threshold(p_fail, models[name]["threshold"]), p_fail)
        if name == best:
            final_model = fitted
    detected, missed = models[best]["test"]["confusion"][0]

    # Segmentation.
    k_table = evaluate_k(df)
    k = choose_k(k_table)
    kmeans = make_kmeans(k).fit(df[CLUSTER_FEATURES])
    labels = kmeans.predict(df[CLUSTER_FEATURES])
    profile = describe_clusters(df, labels)
    names = name_clusters(profile)
    log(f"K-Means : {k} groupes")

    reference = {c: (X_train[c].mode()[0] if c in CATEGORICAL else float(X_train[c].median()))
                 for c in feature_columns()}
    results = {
        "dataset": {"lignes": len(df), "echecs": int((df["Success"] == 0).sum()),
                    "train": len(X_train), "test": len(X_test),
                    "echecs_train": int((y_train == 0).sum()), "echecs_test": int((y_test == 0).sum())},
        "nettoyage": cleaning,
        "imputation": {"erreurs": records(imputation), "suppression": deletion},
        "normalisation": scaling,
        "reequilibrage": imbalance,
        "reference_naive": compute_metrics(y_test, np.ones(len(y_test), dtype=int)),
        "regle_simple": {"cv": simple_rule_cv(X_train, y_train),
                         "test": compute_metrics(y_test, simple_rule(X_test))},
        "modeles": models,
        "meilleur": best,
        "recall_test_ic95": wilson_interval(detected, detected + missed),
        "scenarios": scenarios,
        "importance": records(importance),
        "clustering": {"k_table": records(k_table), "k": k, "k_coude": elbow_k(k_table),
                       "profils": [{"nom": names[i], **row} for i, row in
                                   zip(profile.index, records(profile))]},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final_model, "name": best, "threshold": models[best]["threshold"],
                 "columns": feature_columns(), "reference": reference, "random_state": RANDOM_STATE},
                MODEL_FILE, compress=3)
    joblib.dump({"model": kmeans, "features": CLUSTER_FEATURES, "names": names}, CLUSTER_FILE, compress=3)
    RESULTS_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log("Modèles et résultats enregistrés dans models/")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
