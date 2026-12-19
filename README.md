# 💳 Credit Card Fraud Detection

Détection de transactions bancaires frauduleuses avec Python, Scikit-learn et Streamlit.
Dataset : Kaggle – [`kartik2112/fraud-detection`](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
(`fraudTrain.csv` : 1 296 675 lignes, `fraudTest.csv` : 555 719 lignes, cible `is_fraud`, 0,58 % de fraudes).

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac : source .venv/bin/activate)
python -m pip install -r requirements.txt
```
Placer `fraudTrain.csv` et `fraudTest.csv` dans `dataset/`.

## Exécution
```bash
python -m src.train --fast      # test rapide sur 10 % des données
python -m src.train             # entraînement complet, tuning et évaluation finale
python -m streamlit run app.py  # application web
python -m reports.generate_report  # générer le document Word à partir du rapport Markdown
```
`python -m src.train` produit `models/fraud_model.pkl` (pipeline + seuil), `models/metrics.json`
et les figures dans `reports/figures/`.

## Exécution des notebooks
Depuis la racine du projet, après activation de `.venv` :
```bash
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/01_Data_Collection.ipynb
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/02_Data_Preprocessing.ipynb
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/03_EDA.ipynb
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_Model_Training.ipynb
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/05_Model_Evaluation.ipynb
python -m jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/06_Model_Tuning.ipynb
```
Les commandes enregistrent les sorties dans chaque notebook. Exécuter `python -m src.train`
avant les notebooks 05 et 06 pour générer les métriques et figures qu'ils affichent.

## Méthodologie
1. **Feature engineering** (`src/features.py`) : heure, jour, mois, jour de semaine, `is_night`, âge (corrigé de l'anniversaire), `distance_km` (Haversine), `log_amt`.
2. **Variables exclues** : `cc_num`, `trans_num`, noms, adresse, `dob`, `merchant`, `job` (identifiants / haute cardinalité).
3. **Split chronologique** : Train (80 % ancien) / Validation (20 % récent) / Test officiel Kaggle. Aucun mélange aléatoire.
4. **Modèles** : Logistic Regression, Decision Tree, Random Forest avec `class_weight` pour le déséquilibre.
5. **Sélection** par PR-AUC (validation) → **GridSearchCV** (`average_precision`) → seuil de décision choisi sur la validation (max F1).
6. **Évaluation finale sur le test, une seule fois** : Precision, Recall, F1, PR-AUC, matrice de confusion.
7. **Sauvegarde** : pipeline de preprocessing + modèle ensemble (Joblib).

## Structure
```
dataset/  notebooks/  models/  pages/  src/  reports/  tests/  app.py  requirements.txt
```
`tests/make_sample_data.py` génère un mini-jeu synthétique pour tester le code sans Kaggle.
