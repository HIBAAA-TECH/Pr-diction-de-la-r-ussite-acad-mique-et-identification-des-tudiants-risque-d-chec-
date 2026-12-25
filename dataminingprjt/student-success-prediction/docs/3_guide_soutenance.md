# Guide de soutenance

## 1. Le projet en 30 secondes

> « Nous avons cherché à repérer les élèves risquant d'échouer dès la 1re période. Sur 130 élèves jamais vus, notre modèle repère 17 échecs sur 20. Nous avons aussi découvert que la première note contient presque toute l'information : une règle simple fait aussi bien. Le modèle ajoute une probabilité pour savoir qui aider en priorité. »

## 2. Déroulé conseillé (10 minutes)

| Durée | Page de l'application | Message |
|---|---|---|
| 1 min | Accueil | Problématique, données réelles, 15 % d'échecs |
| 2 min | Exploration | Notes, échecs antérieurs et temps d'étude sont liés au résultat |
| 1 min 30 | Prétraitement | Nettoyage démontré sur une copie, pas de fuite de données |
| 2 min 30 | Modélisation | Pourquoi le F2, comparaison, test, règle simple |
| 1 min | Segmentation | 3 profils, trouvés sans connaître le résultat |
| 1 min 30 | Prédiction | Démonstration en direct |
| 30 s | Conclusion | Limites et perspectives |

**Démonstration :** saisissez G1 = 8 et 14 absences, puis changez seulement G1 en 15. Le risque baisse nettement, ce qui montre le poids de G1.

## 3. Comprendre chaque étape

**Séparer entraînement et test.** Comme des exercices et un examen : on n'évalue pas un élève sur des questions dont il a vu la correction.

**Fuite de données.** C'est laisser entrer dans l'entraînement une information du test ou du futur. Deux précautions : G3 est retirée, et la normalisation est calculée sur l'entraînement seul.

**Encodage one-hot.** « Mère : santé » devient une colonne valant 1 ou 0, car un algorithme calcule sur des nombres.

**Z-score.** On soustrait la moyenne et on divise par l'écart-type. Les variables deviennent comparables.

**Validation croisée.** On coupe l'entraînement en 5 parts. Chacune sert de validation à son tour. Répéter l'opération 3 fois réduit l'effet du hasard.

**Lire la matrice de confusion (modèle retenu, test).**

| | Prédit échec | Prédit réussite |
|---|---|---|
| **Échec réel** | 17 repérés | 3 manqués |
| **Réussite réelle** | 24 fausses alertes | 86 corrects |

- Recall = 17 / (17 + 3) = 85 %
- Precision = 17 / (17 + 24) = 41 %
- Accuracy = (17 + 86) / 130 = 79 %

**Seuil d'alerte.** Le modèle alerte dès 18 % de probabilité d'échec, et non 50 %. Comme un détecteur de fumée, on accepte des fausses alertes pour manquer peu de vrais cas.

**K-Means.** On place K centres, on rattache chaque élève au plus proche, on recalcule les centres, et on recommence jusqu'à stabilisation.

**Silhouette et stabilité.** La silhouette mesure si les groupes sont bien séparés. La stabilité vérifie qu'on retrouve les mêmes groupes avec une partie des élèves.

## 4. Questions probables

**Pourquoi votre accuracy est-elle inférieure à une prédiction naïve ?**
Prédire « réussite » pour tous donne 84,6 %, mais ne repère aucun échec. Nous perdons 5 points d'accuracy pour repérer 17 échecs sur 20.

**Si une règle simple fait aussi bien, à quoi sert le modèle ?**
Nous ne l'aurions pas su sans la comparaison. Le modèle classe les élèves par probabilité et fonctionne aussi sans aucune note, avec un recall de 72,5 %. Pour une simple alerte après G1, la règle suffit.

**Pourquoi la régression logistique plutôt que Random Forest ?**
Elle a le meilleur F2 en validation croisée. L'écart est toutefois inférieur à la variation entre plis. À performance équivalente, nous préférons le modèle le plus simple, ce qui rejoint le critère de concision du cours (p. 91).

**La régression logistique est-elle une régression ?**
Malgré son nom, elle sert à classer : elle prédit la probabilité d'une classe. La régression linéaire du cours prédit une quantité.

**Pourquoi ne pas avoir choisi le modèle sur le test ?**
Le test ne serait plus une évaluation honnête, car il aurait participé au choix.

**Pourquoi les scores baissent-ils sur le test ?**
Le test ne compte que 20 échecs : un élève représente 5 points de recall. L'intervalle à 95 % va de 64 % à 95 %.

**Vos données sont propres. Avez-vous vraiment fait du prétraitement ?**
Oui : encodage, normalisation, rééquilibrage et sélection des variables. Pour le nettoyage, nous avons abîmé une copie afin de comparer les méthodes à une vérité connue. Les modèles n'utilisent pas cette copie.

**Pourquoi 3 groupes alors que le coude indique 5 ?**
Le coude est peu visible. Avec 3 groupes, la silhouette (0,217 contre 0,136) et la stabilité (0,92 contre 0,81) sont meilleures.

**La normalisation dégrade KNN. Est-ce une erreur ?**
Non. Sans normalisation, G1 pèse plus lourd dans les distances, et c'est la variable la plus utile. C'est un hasard favorable, pas une règle générale.

**Le modèle est-il équitable ?**
Nous ne l'avons pas audité. Il utilise le sexe et le milieu familial, ce qui exigerait un contrôle avant tout usage réel.

## 5. Liens avec le cours

| Notion | Pages | Dans le projet |
|---|---|---|
| Processus Data Mining | 51-55 | Déroulement général |
| Types de données | 46 | Variables nominales et ordinales |
| Arbre, Random Forest, KNN | 39, 57-64 | Classification |
| K-Means | 68-70 | Segmentation |
| Doublons, erreurs, domaine | 80-81 | `clean_data` |
| Suppression, imputation | 86 | Comparaison des stratégies |
| Min-max, z-score | 88 | Comparaison des normalisations |
| Apprentissage et test | 89-90 | Découpage 80/20 |
| Pondérer les erreurs | 91 | Pondération des classes et F2 |

Techniques ajoutées, autorisées par les consignes : régression logistique, validation croisée, F2, calibration, silhouette et ACP.

## 6. Avant la présentation

1. Lancez `streamlit run app.py` et ouvrez chaque page une fois.
2. Ne relancez pas l'entraînement en direct : il prend une à deux minutes.
3. Gardez le notebook exécuté ouvert comme solution de secours.
