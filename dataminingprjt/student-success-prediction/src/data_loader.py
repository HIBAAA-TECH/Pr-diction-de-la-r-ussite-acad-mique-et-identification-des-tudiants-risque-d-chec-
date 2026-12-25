"""Chargement du dataset et création de la variable cible."""
import pandas as pd

from src.config import CATEGORICAL, DOMAINS, EXCLUDED, PASS_MARK, RAW_CSV, STUDENTS_CSV, TARGET


class DataError(Exception):
    """Fichier de données absent ou invalide."""


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Lit le fichier UCI d'origine (séparateur « ; ») et vérifie ses colonnes."""
    try:
        df = pd.read_csv(path, sep=";")
    except FileNotFoundError as exc:
        raise DataError(f"Fichier introuvable : {path}") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataError(f"Fichier illisible : {path} ({exc})") from exc

    missing = (set(DOMAINS) | set(CATEGORICAL) | set(EXCLUDED)) - set(df.columns)
    if missing:
        raise DataError(f"Colonnes manquantes : {', '.join(sorted(missing))}")
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute Success : 1 si G3 >= 10, sinon 0."""
    df = df.copy()
    df[TARGET] = (df["G3"] >= PASS_MARK).astype(int)
    return df


def load_students() -> pd.DataFrame:
    """Dataset complet avec la cible, utilisé par tout le projet."""
    return add_target(load_raw())


def export_students() -> None:
    """Écrit data/students.csv (séparateur « , ») à partir du fichier d'origine."""
    load_students().to_csv(STUDENTS_CSV, index=False)
