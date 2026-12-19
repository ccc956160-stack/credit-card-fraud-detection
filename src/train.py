"""Entraînement, comparaison, tuning, évaluation finale et sauvegarde.

Usage :  python -m src.train            (complet)
         python -m src.train --fast     (sous-échantillon, pour tester vite)
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .features import FEATURES, TARGET, add_features
from .modeling import (RANDOM_STATE, best_threshold, evaluate, make_models,
                       make_pipeline)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def load(path):
    df = pd.read_csv(path)
    df = add_features(df)
    return df.sort_values("trans_date_trans_time").reset_index(drop=True)


def main(fast=False, train_csv=None, test_csv=None):
    FIG.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    train = load(train_csv or ROOT / "dataset" / "fraudTrain.csv")
    test = load(test_csv or ROOT / "dataset" / "fraudTest.csv")
    if fast:  # sous-échantillon chronologiquement cohérent
        train = train.iloc[::10].reset_index(drop=True)
        test = test.iloc[::10].reset_index(drop=True)

    # Split chronologique : 80 % train / 20 % validation (le plus récent).
    cut = int(len(train) * 0.8)
    fit_df, val_df = train.iloc[:cut], train.iloc[cut:]
    X_fit, y_fit = fit_df[FEATURES], fit_df[TARGET]
    X_val, y_val = val_df[FEATURES], val_df[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"fit={len(fit_df):,}  val={len(val_df):,}  test={len(test):,}")

    # 1) Comparaison des 3 modèles (métriques sur VALIDATION)
    results, fitted = {}, {}
    for name, model in make_models().items():
        t0 = time.time()
        pipe = make_pipeline(model).fit(X_fit, y_fit)
        proba = pipe.predict_proba(X_val)[:, 1]
        results[name] = evaluate(y_val, proba, 0.5)
        results[name]["fit_seconds"] = round(time.time() - t0, 1)
        fitted[name] = pipe
        print(name, {k: round(v, 4) for k, v in results[name].items() if k in ("precision", "recall", "f1", "pr_auc")})

    best_name = max(results, key=lambda n: results[n]["pr_auc"])
    print("Meilleur modèle (PR-AUC validation) :", best_name)

    # 2) Tuning (GridSearchCV, scoring = average_precision) sur le meilleur modèle
    base = make_pipeline(make_models()[best_name])
    grids = {
        "Random Forest": {"model__n_estimators": [100, 200],
                          "model__max_depth": [12, 20, None],
                          "model__min_samples_leaf": [2, 5]},
        "Decision Tree": {"model__max_depth": [6, 10, 14],
                          "model__min_samples_leaf": [10, 20, 50]},
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
    }
    # Tuning sur un sous-échantillon stratifié (temps de calcul raisonnable)
    n_sub = min(len(fit_df), 150_000 if not fast else 20_000)
    if n_sub < len(fit_df):
        _, sub = train_test_split(fit_df, test_size=n_sub, stratify=fit_df[TARGET],
                                  random_state=RANDOM_STATE)
    else:
        sub = fit_df
    gs = GridSearchCV(base, grids[best_name], scoring="average_precision",
                      cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
                      n_jobs=1, verbose=1)
    gs.fit(sub[FEATURES], sub[TARGET])
    print("Meilleurs hyperparamètres :", gs.best_params_)

    # 3) Ré-entraînement final avec ces paramètres sur tout le jeu "fit"
    final = make_pipeline(make_models()[best_name])
    final.set_params(**gs.best_params_).fit(X_fit, y_fit)
    thr = best_threshold(y_val, final.predict_proba(X_val)[:, 1])
    tuned_val = evaluate(y_val, final.predict_proba(X_val)[:, 1], thr)

    # 4) Évaluation FINALE sur le test (une seule fois)
    proba_test = final.predict_proba(X_test)[:, 1]
    test_default = evaluate(y_test, proba_test, 0.5)
    test_final = evaluate(y_test, proba_test, thr)
    # Comparaison des 3 modèles de base sur le test (pour le rapport)
    test_all = {n: evaluate(y_test, p.predict_proba(X_test)[:, 1], 0.5)
                for n, p in fitted.items()}

    # 5) Figures
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = np.array([[test_final["tn"], test_final["fp"]], [test_final["fn"], test_final["tp"]]])
    ConfusionMatrixDisplay(cm, display_labels=["Normale", "Fraude"]).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Matrice de confusion – {best_name} (test)")
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for n, p in fitted.items():
        pr, rc, _ = precision_recall_curve(y_test, p.predict_proba(X_test)[:, 1])
        label_name = {"Logistic Regression": "Régression logistique", "Decision Tree": "Arbre de décision", "Random Forest": "Forêt aléatoire"}[n]
        ax.plot(rc, pr, label=f"{label_name} (AP={test_all[n]['pr_auc']:.3f})")
    ax.set(xlabel="Rappel", ylabel="Précision", title="Courbes précision-rappel (test)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "pr_curves.png", dpi=150); plt.close(fig)

    # 6) Sauvegarde : pipeline complète + seuil + liste de features
    joblib.dump({"pipeline": final, "threshold": thr, "features": FEATURES,
                 "model_name": best_name}, ROOT / "models" / "fraud_model.pkl",
                compress=3)
    metrics = {"best_model": best_name, "best_params": gs.best_params_,
               "validation_comparison": results, "test_comparison_default_threshold": test_all,
               "tuned_validation": tuned_val, "test_default_threshold": test_default,
               "test_final": test_final}
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== TEST FINAL ===")
    print(json.dumps(test_final, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
