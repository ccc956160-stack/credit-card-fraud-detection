# Détection de fraude par carte bancaire

**Étudiante :** khadija boujaada 
**Professeur :** pr.t.ahajjam 
**Cours :** Machine Learning — rapport de projet

## Introduction

Ce projet compare des modèles de classification pour repérer les transactions potentiellement frauduleuses. Il comprend l’exploration des données, la préparation des variables, l’entraînement et l’évaluation chronologiques, puis une application Streamlit permettant de consulter les données et de tester une transaction.

Les chiffres de performance ci-dessous proviennent de l’exécution complète de `python -m src.train` et de `models/metrics.json`. Les statistiques descriptives proviennent des CSV présents dans `dataset/`. Le jeu de test officiel n’a pas servi à choisir le modèle ni le seuil.

## Données

Le projet utilise le jeu Kaggle *Credit Card Fraud Detection* de `kartik2112` :

| Fichier | Transactions | Fraudes | Taux de fraude |
|---|---:|---:|---:|
| `fraudTrain.csv` | 1 296 675 | 7 506 | 0,5789 % |
| `fraudTest.csv` | 555 719 | 2 145 | 0,3860 % |

Dans le jeu d’entraînement, 99,4211 % des transactions sont normales et 0,5789 % frauduleuses. Le déséquilibre est important. Le jeu de test comporte une prévalence différente, de 0,3860 %; les deux répartitions ne doivent donc pas être confondues.

## EDA

L’exploration du jeu d’entraînement met en évidence :

- un montant moyen de 67,67 pour les transactions normales et de 531,32 pour les fraudes; les médianes observées sont respectivement 47,28 et 396,505;
- des taux de fraude descriptifs plus élevés dans `shopping_net` (1,7561 %), `misc_net` (1,4458 %) et `grocery_pos` (1,4098 %);
- les taux horaires les plus élevés à 22 h (2,8829 %) et 23 h (2,8374 %).

Ces associations sont descriptives et ne démontrent pas une causalité. Les graphiques et tableaux exploratoires sont enregistrés dans [03_EDA.ipynb](../notebooks/03_EDA.ipynb).

## Préparation et Feature Engineering

Les colonnes de date et de naissance sont converties en dates. `src/features.py` calcule l’heure, le jour, le mois, le jour de semaine, l’indicateur de nuit, l’âge corrigé en fonction de l’anniversaire, la distance client-marchand par formule de Haversine et `log_amt`.

Les variables numériques sont standardisées et les variables catégorielles (`category`, `gender`, `state`) sont encodées par One-Hot Encoding. Les identifiants et champs personnels ou de forte cardinalité, notamment les numéros de carte et de transaction, les noms, l’adresse, la date de naissance, le commerçant et le métier, ne sont pas fournis au modèle.

## Méthodologie

Le fichier d’entraînement est trié chronologiquement puis séparé en 1 037 340 transactions anciennes pour l’ajustement et 259 335 transactions plus récentes pour la validation. Le fichier `fraudTest.csv` reste le jeu de test final, avec 555 719 transactions. Le code n’effectue aucun mélange du train avec le test. La recherche d’hyperparamètres utilise une validation croisée stratifiée à trois plis, limitée à un sous-échantillon du jeu d’ajustement.

Trois modèles sont comparés : régression logistique, arbre de décision et forêt aléatoire. La pondération des classes compense partiellement le déséquilibre. Le modèle est choisi selon l’Average Precision (PR-AUC) mesurée sur la validation. Une recherche `GridSearchCV` optimise ensuite ses hyperparamètres avec le même critère. Le seuil est choisi en maximisant le F1 sur la validation, puis évalué une seule fois sur le test.

## Résultats

### Comparaison des trois modèles sur le test

Les modèles de base sont comparés au seuil par défaut de 0,5. Les valeurs sont calculées depuis `test_comparison_default_threshold` dans `models/metrics.json`.

| Modèle | Accuracy | Précision | Rappel | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Régression logistique | 91,6951 % | 3,9358 % | 87,6457 % | 7,5333 % | 17,9502 % | 95,9618 % |
| Arbre de décision | 96,7356 % | 10,3038 % | 96,7832 % | 18,6247 % | 41,7879 % | 98,1203 % |
| Forêt aléatoire | 99,7864 % | 68,0618 % | 84,1492 % | 75,2554 % | 85,1814 % | 99,3264 % |

### Optimisation et évaluation finale

Le modèle retenu est la **forêt aléatoire**, avec les hyperparamètres issus de `models/metrics.json` : `max_depth=None`, `min_samples_leaf=2` et `n_estimators=200`. Le seuil final de **0,5782095577** a été déterminé sur la validation, et non sur le test.

| Jeu de test, modèle optimisé | Résultat |
|---|---:|
| Accuracy | 99,8771 % |
| Précision | 90,3867 % |
| Rappel | 76,2704 % |
| F1 | 82,7307 % |
| PR-AUC (Average Precision) | 86,8518 % |
| ROC-AUC | 99,3981 % |

### Matrice de confusion au seuil final

| Réalité / prédiction | Prédit normal | Prédit fraude |
|---|---:|---:|
| Normal | TN = 553 400 | FP = 174 |
| Fraude | FN = 509 | TP = 1 636 |

La visualisation est disponible dans [confusion_matrix.png](./figures/confusion_matrix.png). La courbe Precision-Recall générée lors de l’évaluation est dans [pr_curves.png](./figures/pr_curves.png).

## Discussion

La forêt aléatoire gagne sur le jeu de test au seuil de base, avec une PR-AUC de 85,1814 %, nettement supérieure à celles de l’arbre (41,7879 %) et de la régression logistique (17,9502 %). Après optimisation et choix du seuil sur validation, son F1 final atteint 82,7307 %. La représentation non linéaire et les interactions entre variables peuvent aider la forêt à distinguer les fraudes; le résultat observé est toutefois propre à ce jeu de données et ne garantit pas les mêmes performances en production.

Au seuil final, le modèle détecte 1 636 des 2 145 fraudes du test et en manque 509. Parmi les transactions prédites frauduleuses, 174 sont des fausses alertes. Le compromis retenu favorise une précision de 90,3867 % au prix d’un rappel de 76,2704 % : environ un quart des fraudes du test ne sont pas détectées. Un autre seuil pourrait modifier ce compromis, mais devrait être choisi selon le coût opérationnel des fraudes manquées et des alertes à examiner.

L’accuracy seule est trompeuse avec des classes aussi déséquilibrées. Sur ce test, prédire « normal » pour chaque transaction donnerait déjà une accuracy de 99,6140 % (553 574 transactions normales sur 555 719), tout en détectant zéro fraude. Il faut donc considérer le rappel, la précision, le F1 et la PR-AUC, ainsi que la matrice de confusion.

## Application Streamlit

L’application comprend quatre pages :

1. **Dashboard** — statistiques générales et graphiques; le chargement des CSV utilise le cache Streamlit;
2. **Fraud Detection** — saisie d’une transaction et affichage d’un score et d’une décision au seuil appris;
3. **Transactions** — filtrage du jeu de test et téléchargement des lignes affichées;
4. **Model Performance** — hyperparamètres, métriques, comparaison des modèles et figures.

Les pages ont été exécutées sans exception par le test Streamlit; une transaction d’exemple a également été soumise à la page de prédiction. Le score est une estimation du modèle, pas une certitude ni une décision financière automatique.

## Limites et perspectives

- Le jeu Kaggle est simulé; ses résultats ne représentent pas nécessairement des transactions bancaires réelles.
- Les données ne fournissent pas d’historique fiable par client/carte pour mesurer des séquences ou comportements individuels.
- Le déséquilibre et la prévalence différente entre entraînement et test influencent les métriques et la calibration.
- Le seuil F1 ne modélise pas directement les coûts financiers des faux négatifs et des fausses alertes.
- Une utilisation réelle nécessiterait validation externe, suivi de dérive, contrôle des biais, calibration et décision supervisée par des analystes.

Des pistes d’amélioration sont l’évaluation temporelle sur plusieurs périodes, l’ajustement du seuil en fonction de coûts métier validés, et l’ajout de caractéristiques historiques agrégées respectant la confidentialité.

## Conclusion

Le pipeline complet, de la séparation chronologique à l’évaluation finale, est reproductible. Sur le test officiel, la forêt aléatoire optimisée atteint une précision de 90,3867 %, un rappel de 76,2704 % et une PR-AUC de 86,8518 %, avec 509 fraudes manquées et 174 fausses alertes au seuil sélectionné. Ces résultats illustrent un compromis utile pour le TP, mais doivent être interprétés dans les limites du jeu simulé.
