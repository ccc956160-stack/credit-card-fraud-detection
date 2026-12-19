import streamlit as st

from src.app_utils import TEST_CSV, load_csv, load_model
from src.features import add_features
from src.ui import page_footer, page_header, setup

setup("Transactions | Détection de fraude")
page_header(
    "fa-table-list", "Transactions",
    "Filtrez le jeu de test, examinez les lignes et exportez votre sélection.",
)
df = load_csv(str(TEST_CSV), nrows=100_000)
if df is None:
    st.error("Le fichier fraudTest.csv est introuvable dans le dossier dataset.")
    st.stop()
st.markdown(
    '<p class="muted-note">Aperçu limité aux 100 000 premières transactions du jeu de test.</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Filtres")
    category_labels = {
        "entertainment": "Loisirs", "food_dining": "Restauration",
        "gas_transport": "Carburant et transport", "grocery_net": "Épicerie en ligne",
        "grocery_pos": "Épicerie en magasin", "health_fitness": "Santé et sport",
        "home": "Maison", "kids_pets": "Enfants et animaux", "misc_net": "Divers en ligne",
        "misc_pos": "Divers en magasin", "personal_care": "Soins personnels",
        "shopping_net": "Achats en ligne", "shopping_pos": "Achats en magasin",
        "travel": "Voyages",
    }
    categories = st.multiselect(
        "Catégorie", sorted(df["category"].unique()),
        format_func=lambda value: category_labels.get(value, value),
    )
    only_fraud = st.checkbox("Afficher uniquement les fraudes réelles")
    minimum, maximum = float(df["amt"].min()), float(df["amt"].max())
    amount_range = st.slider(
        "Montant ($)", minimum, min(maximum, 3000.0),
        (minimum, min(maximum, 3000.0)),
    )
    search = st.text_input("Rechercher un commerçant")

filtered = df[df["amt"].between(*amount_range)]
if categories:
    filtered = filtered[filtered["category"].isin(categories)]
if only_fraud:
    filtered = filtered[filtered["is_fraud"] == 1]
if search:
    filtered = filtered[
        filtered["merchant"].str.contains(search, case=False, na=False)
    ]

visible_rows = filtered.head(2000)
view = visible_rows[
    ["trans_date_trans_time", "merchant", "category", "amt", "state", "is_fraud"]
].copy()
view["category"] = view["category"].map(category_labels).fillna(view["category"])
view["is_fraud"] = view["is_fraud"].map({0: "Normale", 1: "Fraude"})
bundle = load_model()
if bundle is not None and st.checkbox("Ajouter le score du modèle (2 000 premières lignes)"):
    model_input = add_features(visible_rows)[bundle["features"]]
    view["score_fraude"] = bundle["pipeline"].predict_proba(model_input)[:, 1].round(4)
    view["prediction"] = (view["score_fraude"] >= bundle["threshold"]).map(
        {False: "Normale", True: "Suspecte"}
    )

st.markdown(
    f'<div class="section-title">{len(filtered):,} transactions correspondent aux filtres</div>'
    f'<p class="muted-note">{len(view):,} lignes au maximum sont affichées et exportées.</p>',
    unsafe_allow_html=True,
)
st.dataframe(
    view,
    width="stretch",
    column_config={
        "trans_date_trans_time": st.column_config.DatetimeColumn("Date et heure"),
        "merchant": st.column_config.TextColumn("Commerçant"),
        "category": st.column_config.TextColumn("Catégorie"),
        "amt": st.column_config.NumberColumn("Montant ($)", format="%.2f"),
        "state": st.column_config.TextColumn("Code d’État américain"),
        "is_fraud": st.column_config.TextColumn("Statut réel"),
        "score_fraude": st.column_config.NumberColumn("Score de fraude", format="%.4f"),
        "prediction": st.column_config.TextColumn("Résultat du modèle"),
    },
    alt="Transactions correspondant aux critères de recherche.",
)
st.download_button(
    "Exporter les transactions en CSV",
    view.to_csv(index=False).encode(),
    "transactions_filtrees.csv",
    mime="text/csv",
    type="primary",
)
page_footer()
