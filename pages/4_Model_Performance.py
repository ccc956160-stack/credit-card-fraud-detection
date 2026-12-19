import pandas as pd
import streamlit as st

from src.app_utils import ROOT, load_metrics
from src.ui import card, kpi, page_footer, page_header, setup

setup("Performances du modèle | Détection de fraude")
page_header(
    "fa-gauge-high", "Performances du modèle",
    "Comparaison des modèles et évaluation finale sur le jeu de test officiel.",
)
metrics = load_metrics()
if metrics is None:
    st.error("Les métriques sont absentes. Lancez d’abord python -m src.train.")
    st.stop()

test = metrics["test_final"]
model_names = {
    "Logistic Regression": "Régression logistique",
    "Decision Tree": "Arbre de décision",
    "Random Forest": "Forêt aléatoire",
}
metric_labels = [
    ("Précision", "precision", "fa-bullseye"),
    ("Rappel", "recall", "fa-magnifying-glass"),
    ("F1", "f1", "fa-scale-balanced"),
    ("PR-AUC", "pr_auc", "fa-chart-line"),
    ("ROC-AUC", "roc_auc", "fa-chart-area"),
]
with st.grid("auto", min_column_width=220):
    for label, key, icon in metric_labels:
        kpi(label, f"{test[key]:.3f}", icon, f"performance-{key}")

with card("model-summary"):
    st.markdown(
        f'<div class="section-title">Modèle retenu : '
        f'{model_names.get(metrics["best_model"], metrics["best_model"])}</div>'
        f'<p class="muted-note">Seuil de décision : {test["threshold"]:.3f}, '
        "choisi sur la validation. L’exactitude seule est peu informative avec des classes "
        "déséquilibrées.</p>",
        unsafe_allow_html=True,
    )
    parameter_labels = {
        "model__max_depth": "Profondeur maximale",
        "model__min_samples_leaf": "Exemples minimum par feuille",
        "model__n_estimators": "Nombre d’arbres",
    }
    parameter_values = {
        parameter_labels.get(name, name): (
            "Illimitée" if name == "model__max_depth" and value is None else value
        )
        for name, value in metrics["best_params"].items()
    }
    st.table(
        pd.DataFrame({
            "Paramètre": list(parameter_values),
            "Valeur": [str(value) for value in parameter_values.values()],
        }),
        border="horizontal",
        width="stretch",
        hide_index=True,
    )

st.markdown('<div class="section-title">Comparaison des trois modèles</div>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="chart-caption">Résultats sur le jeu de test, au seuil de décision 0,5.</p>',
    unsafe_allow_html=True,
)
comparison = pd.DataFrame(metrics["test_comparison_default_threshold"]).T[
    ["precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy"]
].rename(index=model_names).rename(columns={
    "precision": "Précision",
    "recall": "Rappel",
    "f1": "F1",
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "accuracy": "Exactitude",
})
best_values = comparison.max()


def emphasize_best(column):
    return [
        "font-weight: 700; color: #143C78" if value == best_values[column.name] else ""
        for value in column
    ]


with card("model-comparison-table"):
    st.dataframe(
        comparison.style.format("{:.3f}").apply(emphasize_best, axis=0),
        width="stretch",
        hide_index=False,
        alt="Comparaison des indicateurs de performance des trois modèles sur le jeu de test.",
    )

st.markdown('<div class="section-title">Évaluation finale au seuil optimisé</div>',
            unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    with card("confusion-matrix"):
        st.markdown(
            '<div class="section-title">Matrice de confusion</div>'
            '<p class="chart-caption">Seuil sélectionné sur le jeu de validation.</p>',
            unsafe_allow_html=True,
        )
        confusion_path = ROOT / "reports" / "figures" / "confusion_matrix.png"
        if confusion_path.is_file():
            st.image(
                str(confusion_path),
                width="stretch",
                alt=f"Matrice de confusion : {test['tn']:,} transactions normales bien classées, "
                    f"{test['tp']:,} fraudes détectées, {test['fp']:,} fausses alertes et "
                    f"{test['fn']:,} fraudes manquées.",
            )
        else:
            st.warning("La matrice de confusion n’a pas été générée.")
        st.table(
            pd.DataFrame({
                "Indicateur": [
                    "Transactions normales bien classées",
                    "Fausses alertes",
                    "Fraudes manquées",
                    "Fraudes détectées",
                ],
                "Nombre": [test["tn"], test["fp"], test["fn"], test["tp"]],
            }),
            hide_index=True,
        )
with right:
    with card("precision-recall"):
        st.markdown(
            '<div class="section-title">Courbes précision-rappel</div>'
            '<p class="chart-caption">Comparaison des trois modèles sur le jeu de test.</p>',
            unsafe_allow_html=True,
        )
        pr_path = ROOT / "reports" / "figures" / "pr_curves.png"
        if pr_path.is_file():
            st.image(
                str(pr_path),
                width="stretch",
                alt="Comparaison des courbes de précision et de rappel sur le jeu de test.",
            )
        else:
            st.warning("Les courbes précision-rappel n’ont pas été générées.")

page_footer()
