"""Tests de l'interface : chaque page est exécutée réellement, sans navigateur."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT

PAGES = ["accueil", "exploration", "pretraitement", "modelisation", "segmentation", "prediction", "conclusion"]


def open_page(name: str) -> AppTest:
    script = (f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
              f"from views import {name}\n{name}.render()\n")
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("name", PAGES)
def test_page_runs(name):
    page = open_page(name)
    assert not page.exception
    assert not page.error
    assert page.title


def test_main_script_runs():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception


def submit(**values):
    page = open_page("prediction")
    for key, value in values.items():
        page.number_input(key=f"in_{key}").set_value(value)
    page.button[0].click().run()
    assert not page.exception
    return {m.label: m.value for m in page.metric}


def test_prediction_form():
    weak, strong = submit(G1=5, absences=25), submit(G1=17, absences=0)
    assert weak["Prédiction"] == "Risque d'échec" and weak["Niveau de risque"] == "Élevé"
    assert strong["Prédiction"] == "Réussite" and strong["Niveau de risque"] == "Faible"


def test_missing_model_shows_message(monkeypatch, tmp_path):
    monkeypatch.setattr("src.prediction.MODEL_FILE", tmp_path / "absent.pkl")
    monkeypatch.setattr("views.common.MODEL_FILE", tmp_path / "absent.pkl")
    page = open_page("prediction")
    assert not page.exception
    assert "python train.py" in page.error[0].value
