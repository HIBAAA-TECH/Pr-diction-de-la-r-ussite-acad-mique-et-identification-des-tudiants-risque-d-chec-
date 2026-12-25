# Cahier des charges

## 1. Contexte

Thématique imposée : éducation, développement professionnel et réussite académique. Un établissement constate souvent l'échec d'un élève trop tard pour l'aider. Les données disponibles en cours d'année peuvent servir à alerter plus tôt.

## 2. Problématique

> Peut-on repérer assez tôt les élèves risquant d'échouer, à partir de leur profil, de leurs habitudes et de leurs premiers résultats, afin de les accompagner avant l'examen final ?

## 3. Objectifs

| Objectif | Type d'analyse | Critère de réussite |
|---|---|---|
| Prédire réussite ou échec | Prédictive, supervisée | F2 de la classe échec nettement supérieur à une prédiction naïve |
| Identifier les facteurs associés | Descriptive | Classement des variables, mesuré sur des élèves non vus |
| Regrouper les élèves | Descriptive, non supervisée | Groupes stables et interprétables |
| Aider à la décision | Application web | Prédiction individuelle expliquée, avec recommandations |

## 4. Utilisateurs

- **Équipe pédagogique** : repérer et accompagner les élèves.
- **Enseignant évaluateur** : vérifier la démarche et les résultats.

## 5. Besoins fonctionnels

1. Charger et contrôler le dataset.
2. Explorer les données : statistiques, distributions, corrélations, valeurs atypiques.
3. Montrer les données avant et après prétraitement.
4. Comparer arbre de décision, Random Forest, KNN et régression logistique.
5. Segmenter les élèves avec K-Means et justifier le nombre de groupes.
6. Prédire le résultat d'un élève : probabilité, niveau de risque, facteurs, recommandations.
7. Présenter les conclusions, limites et perspectives.

## 6. Besoins non fonctionnels

- **Reproductibilité** : graine aléatoire fixe, versions figées.
- **Fiabilité** : aucune fuite de données ; choix du modèle sans regarder le test.
- **Robustesse** : fichiers absents et saisies invalides signalés clairement.
- **Transparence** : données réelles sourcées, démonstrations artificielles signalées.
- **Lisibilité** : code modulaire et commenté, couleurs adaptées au daltonisme.

## 7. Contraintes techniques

Python 3, pandas, NumPy, Matplotlib, Seaborn, Plotly, scikit-learn, Streamlit, Joblib.

## 8. Hors périmètre

- Décision automatique sur le parcours d'un élève.
- Connexion au système d'information d'un établissement.
- Participation en classe et usage des plateformes : absents du dataset public, ils n'ont pas été inventés.

## 9. Livrables

Application, code source, modèles sauvegardés, notebook, tests, rapport, guide de soutenance et README.
