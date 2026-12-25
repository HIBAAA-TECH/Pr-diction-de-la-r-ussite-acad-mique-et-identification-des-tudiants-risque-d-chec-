# Rapport : prédiction de la réussite académique et identification des élèves à risque

Tous les résultats proviennent de `python train.py` et sont enregistrés dans `models/results.json`.

## 1. Résumé

- Après la 1re période, la régression logistique repère **17 échecs sur 20** parmi des élèves jamais vus, avec 24 fausses alertes.
- La note de 1re période (G1) contient l'essentiel de l'information. **La règle simple « alerter si G1 < 10 » fait jeu égal avec le modèle.**
- Attendre la note de 2e période n'améliore presque pas la détection : l'alerte précoce est justifiée.
- K-Means isole un groupe de 76 élèves dont **55 % échouent**, contre 6 % dans le groupe le plus régulier.

## 2. Problématique et objectifs

> Peut-on repérer assez tôt les élèves risquant d'échouer, à partir de leur profil, de leurs habitudes et de leurs premiers résultats, afin de les accompagner avant l'examen final ?

C'est un problème de **classification** : la variable à prédire, `Success`, vaut 1 si la note finale atteint 10/20, sinon 0. Une **segmentation** complète l'étude, sans variable à prédire.

## 3. Dataset

*Student Performance*, P. Cortez et A. Silva, UCI n° 320, DOI 10.24432/C5TG7T, licence CC BY 4.0. Fichier « portugais » : **649 élèves** de deux lycées du Portugal, 33 colonnes, données réelles.

| Famille | Variables |
|---|---|
| Profil | âge, sexe, zone d'habitation, famille, études et professions des parents |
| Scolarité | temps d'étude, échecs antérieurs, absences, soutien, cours particuliers |
| Vie personnelle | sorties, temps libre, alcool, santé, activités, Internet |
| Notes sur 20 | G1 (1re période), G2 (2e période), G3 (finale) |

Choix effectués :

- **Pas de fusion avec le fichier de mathématiques** : la source signale 382 élèves communs. Un même élève pourrait se trouver à la fois en entraînement et en test.
- **Participation en classe et plateformes éducatives** : absentes du dataset, elles n'ont pas été inventées.
- **Lycée** : écarté, car il ne se généralise pas à un autre établissement.

## 4. Analyse exploratoire

- **Qualité** : aucune valeur manquante, aucun doublon.
- **Déséquilibre** : 100 échecs sur 649, soit **15,4 %**.
- **Notes** : G1 est fortement corrélée à G3 (Spearman 0,88), et G2 encore plus (0,94). Les élèves en échec ont 7,8 de moyenne en G1, contre 12,1 pour les autres.
- **Valeurs atypiques** : 21 élèves dépassent 15 absences et 15 ont une note finale de 0, probablement par abandon ou absence à l'examen. Ce sont des cas plausibles et utiles : ils sont conservés.

| Facteur | Taux d'échec |
|---|---|
| Aucun échec antérieur / un échec | 9 % / 46 % |
| Souhaite des études supérieures : oui / non | 12 % / 48 % |
| Temps d'étude : moins de 2 h / 5 à 10 h | 24 % / 7 % |
| Internet : oui / non | 14 % / 21 % |

Ces écarts sont des associations. Ils ne prouvent pas une relation de cause à effet.

## 5. Prétraitement

| Constat | Traitement |
|---|---|
| Texte (sexe, profession...) | Encodage one-hot : une colonne 0/1 par modalité |
| Variables ordinales (temps d'étude de 1 à 4) | Conservées en nombres, car l'ordre a un sens |
| Échelles différentes | Normalisation z-score |
| Valeurs manquantes éventuelles | Médiane ou valeur la plus fréquente |
| Classes déséquilibrées | Pondération ou sur-échantillonnage |

**Éviter la fuite de données.** Les données sont d'abord séparées : 519 élèves en entraînement, 130 en test, avec le même taux d'échec. Médianes, moyennes et catégories sont calculées sur l'entraînement seul, grâce à un `Pipeline`.

**Comparer les traitements des valeurs manquantes.** Le fichier étant complet, 8 % de valeurs ont été masquées dans six variables d'une **copie de démonstration**, puis comparées aux vraies valeurs. L'erreur est le RMSE : plus il est bas, mieux c'est.

| Variable | Moyenne | Médiane | Valeur fréquente | KNN |
|---|---|---|---|---|
| Âge | 1,24 | **1,22** | 1,54 | 1,33 |
| Temps d'étude | 0,86 | 0,86 | 0,86 | **0,86** |
| Absences | **3,64** | 4,06 | 5,25 | 4,11 |
| G1 | 3,08 | 3,12 | 3,44 | **2,56** |

La suppression ferait perdre 41 % des lignes. Aucune imputation ne gagne partout ; la médiane est retenue pour sa simplicité et sa résistance aux valeurs extrêmes.

## 6. Algorithmes

| Algorithme | Principe | Pourquoi ce choix |
|---|---|---|
| Arbre de décision | Suite de questions | Vu en cours, « boîte blanche » lisible |
| Random Forest | Vote de nombreux arbres | Vu en cours, plus stable qu'un arbre |
| KNN | Majorité des K plus proches voisins | Vu en cours, montre l'effet des échelles |
| Régression logistique | Somme pondérée convertie en probabilité | Hors cours, simple et interprétable |

**Mesure de choix : le F2 de la classe échec.** Prédire « réussite » pour tous donne 84,6 % d'accuracy sur le test sans repérer aucun échec. Le F2 combine recall et precision en donnant plus d'importance au recall : manquer un élève en difficulté est plus grave qu'une aide inutile.

## 7. Itérations

Chaque décision est prise par validation croisée répétée (5 plis, 3 répétitions) sur l'entraînement.

1. **Normalisation.** Les arbres y sont presque insensibles. Pour la régression logistique, le z-score dépasse nettement min-max. Résultat inattendu : KNN obtient un meilleur F2 **sans** normalisation (0,45 contre 0,33), car G1, d'amplitude plus grande, pèse alors davantage dans les distances.
2. **Rééquilibrage.** La pondération fait passer le recall de Random Forest de 0,56 à 0,75. Celui de la régression logistique progresse aussi nettement.
3. **Hyperparamètres.** Recherche sur grille pour chaque algorithme.
4. **Probabilités et seuil.** Le rééquilibrage déforme les probabilités : elles sont recalibrées. Le seuil d'alerte est ensuite choisi pour maximiser le F2, au lieu du 50 % habituel.

## 8. Résultats

### Validation croisée (sert à choisir)

| Modèle | Accuracy | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|
| **Régression logistique** | 0,854 | 0,526 | **0,938** | 0,670 | **0,807** |
| Random Forest | **0,872** | **0,567** | 0,892 | **0,687** | 0,794 |
| Arbre de décision | 0,837 | 0,524 | 0,879 | 0,637 | 0,755 |
| KNN | 0,757 | 0,417 | 0,867 | 0,534 | 0,684 |

La régression logistique est retenue. Son avance sur Random Forest (0,013) est inférieure à la variation entre plis (environ 0,05) : les deux sont **pratiquement équivalents**. La régression logistique a l'avantage d'être plus simple.

### Test final (130 élèves, dont 20 échecs)

| Modèle | Accuracy | Precision | Recall | F2 | Échecs repérés | Fausses alertes |
|---|---|---|---|---|---|---|
| **Régression logistique** | 0,792 | 0,415 | 0,850 | 0,702 | 17 / 20 | 24 |
| Arbre de décision | 0,792 | 0,415 | 0,850 | 0,702 | 17 / 20 | 24 |
| Random Forest | 0,777 | 0,395 | 0,850 | 0,691 | 17 / 20 | 26 |
| KNN | 0,677 | 0,296 | 0,800 | 0,597 | 16 / 20 | 38 |

- L'accuracy (79,2 %) est **inférieure** à celle de la prédiction naïve (84,6 %). C'est le prix accepté pour repérer 17 échecs au lieu de 0.
- Les scores baissent par rapport à la validation croisée. Avec 20 échecs, le hasard du découpage pèse lourd : l'intervalle de confiance à 95 % du recall va de **64 % à 95 %**.

### Comparaison avec une règle simple

| Approche | F2 (validation croisée) | F2 (test) | Échecs repérés (test) | Fausses alertes (test) |
|---|---|---|---|---|
| Régression logistique | 0,807 | 0,702 | 17 / 20 | 24 |
| Alerter si G1 < 10 | 0,815 | 0,696 | 16 / 20 | 19 |

Les deux approches sont au même niveau. Pour une simple alerte après la 1re période, la règle suffit. Le modèle apporte deux choses :

- une **probabilité**, qui permet de classer les élèves par priorité ;
- une prédiction **avant toute note**, où la règle est inutilisable (tableau suivant).

### Moment de la prédiction

| Informations disponibles | Precision | Recall | F2 |
|---|---|---|---|
| Sans note | 0,396 | 0,725 | 0,617 |
| Avec G1 | 0,526 | 0,938 | 0,807 |
| Avec G1 et G2 | 0,547 | 0,925 | 0,808 |

L'application utilise G1 : attendre G2 ferait perdre du temps pour un gain négligeable. Le scénario sans note est évalué ici, mais n'est pas proposé dans le formulaire.

### Facteurs

Importance mesurée par la baisse de l'aire ROC quand une variable est mélangée : **G1 (0,328)**, puis les échecs antérieurs (0,012). Les autres sont proches de zéro : une fois G1 connue, elles n'ajoutent presque rien. Cela ne signifie pas qu'elles sont sans lien avec la réussite, car leur effet passe en partie par G1.

## 9. Segmentation

K-Means utilise G1, échecs antérieurs, absences, temps d'étude, sorties, temps libre et alcool. Ni `Success` ni G3 ne sont fournis.

**Nombre de groupes.** Le coude est peu marqué (repère géométrique : k = 5). Nous l'avons complété par la silhouette et la stabilité, qui conduisent à **k = 3** : silhouette de 0,217, proche du maximum de 0,219, et stabilité de 0,92 sur 1.

| Profil | Élèves | G1 | Échecs antérieurs | Absences | Sorties (1 à 5) | Taux d'échec |
|---|---|---|---|---|---|---|
| Réguliers et performants | 399 | 12,4 | 0,01 | 2,6 | 2,8 | 6 % |
| Moyens, très tournés vers les sorties | 174 | 10,5 | 0,11 | 5,3 | 4,0 | 20 % |
| En difficulté académique | 76 | 8,2 | 1,57 | 5,2 | 3,1 | 55 % |

La silhouette reste faible : ces profils sont des tendances, pas des catégories étanches.

## 10. Limites

- Peu d'échecs, donc des mesures incertaines.
- Deux lycées portugais seulement : le modèle doit être réentraîné pour un autre contexte.
- Habitudes déclarées par les élèves, donc parfois inexactes.
- Le modèle mesure des associations. Il ne dit pas quelle action ferait réussir un élève.
- Le sexe et le milieu familial font partie des variables : un usage réel exigerait un audit d'équité.
- Les recommandations suivent des règles pédagogiques écrites à la main, et non apprises.

## 11. Conclusion et perspectives

Il est possible de repérer la plupart des futurs échecs dès la 1re période. Le résultat le plus instructif est que la première note suffit presque à elle seule. Le Data Mining sert ici autant à **prédire** qu'à **savoir quelle information compte**.

Perspectives : collecter les données de l'établissement avec participation et activité en ligne, améliorer la prédiction avant toute note, tester le gradient boosting, les règles d'association et la CAH, puis mesurer l'effet réel de l'accompagnement.
