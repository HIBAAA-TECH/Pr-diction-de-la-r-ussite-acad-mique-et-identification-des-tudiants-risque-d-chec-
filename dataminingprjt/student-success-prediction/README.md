# Prédiction de la réussite académique

Projet de Data Mining : prédire la réussite ou l'échec d'un élève après la 1re période, repérer les élèves à risque et regrouper les élèves par profil. Les résultats sont présentés dans une application Streamlit.

## Installation (Windows, Python 3.13)

Dans PowerShell, depuis ce dossier :

```powershell
python -m venv "$env:USERPROFILE\.venvs\student-success"
& "$env:USERPROFILE\.venvs\student-success\Scripts\Activate.ps1"
pip install -r requirements.txt
```

L'environnement est placé hors de OneDrive pour éviter d'y synchroniser des milliers de fichiers. Si PowerShell refuse l'activation, exécutez d'abord `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Utilisation

| Commande | Effet |
|---|---|
| `streamlit run app.py` | Lance l'application sur http://localhost:8501 |
| `python train.py` | Réentraîne tous les modèles et met à jour les résultats |
| `python -m pytest` | Lance les tests |

Les modèles sont déjà fournis dans `models/` : l'application fonctionne sans réentraînement.

## Structure

```text
app.py               Navigation de l'application
train.py             Entraînement complet
views/               Les 7 pages
src/
  config.py          Chemins, variables, libellés, graine aléatoire
  data_loader.py     Chargement et création de Success
  preprocessing.py   Nettoyage, imputation, normalisation, encodage
  eda.py             Tableaux et graphiques
  classification.py  Modèles, validation croisée, réglage, seuil
  evaluation.py      Mesures
  clustering.py      K-Means
  prediction.py      Prédiction individuelle, facteurs, conseils
data/                Fichier UCI d'origine et students.csv
models/              best_model.pkl, kmeans.pkl, results.json
notebooks/           Analyse exécutée, avec graphiques
tests/               Tests des données, des modèles et de chaque page
docs/                Cahier des charges, rapport, guide de soutenance
```

`best_model.pkl` contient le prétraitement et le modèle dans un seul pipeline. Il n'y a donc pas de `scaler.pkl` séparé.

## Données

*Student Performance*, P. Cortez et A. Silva, UCI Machine Learning Repository n° 320, DOI [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T), licence CC BY 4.0. Fichier `student-por.csv`, téléchargé le 25 décembre 2026 : 649 lycéens portugais, 33 colonnes. Données réelles, non modifiées ; seule la colonne `Success` est ajoutée dans `students.csv`.

## Reproductibilité

`random_state = 42` partout et versions fixées dans `requirements.txt`. Tous les chiffres affichés par l'application viennent de `models/results.json`, écrit par `train.py`.

## Avertissement

Projet pédagogique. Le modèle ne doit pas servir à décider du parcours d'un élève réel.

## Réalisation par : 
GOUNAINE HIBA ET MOUSSAID EL IDRISSI HIBA / 5DDSIR2