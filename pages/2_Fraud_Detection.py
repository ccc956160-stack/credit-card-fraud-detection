import datetime as dt

import pandas as pd
import streamlit as st

from src.app_utils import need_model_or_stop
from src.features import add_features
from src.ui import card, page_footer, page_header, setup

CATEGORY_LABELS = {
    "entertainment": "Loisirs", "food_dining": "Restauration",
    "gas_transport": "Carburant et transport", "grocery_net": "Épicerie en ligne",
    "grocery_pos": "Épicerie en magasin", "health_fitness": "Santé et sport",
    "home": "Maison", "kids_pets": "Enfants et animaux", "misc_net": "Achats divers en ligne",
    "misc_pos": "Achats divers en magasin", "personal_care": "Soins personnels",
    "shopping_net": "Achats en ligne", "shopping_pos": "Achats en magasin",
    "travel": "Voyages",
}

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]
STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA",
    "ID", "IL", "IN", "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS",
    "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]

setup("Analyse d’une transaction | Détection de fraude")
page_header(
    "fa-shield-halved", "Analyse d’une transaction",
    "Renseignez les caractéristiques d’une opération pour estimer son niveau de risque.",
)
bundle = need_model_or_stop()
pipe, threshold, features = bundle["pipeline"], bundle["threshold"], bundle["features"]

with card("prediction-form"):
    with st.form("transaction-form"):
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="form-section-title">Transaction</div>', unsafe_allow_html=True)
            amount = st.number_input("Montant ($)", min_value=0.0, value=120.0, step=10.0)
            category = st.selectbox(
                "Catégorie de l’opération", CATEGORIES,
                index=CATEGORIES.index("shopping_net"),
                format_func=lambda value: CATEGORY_LABELS.get(value, value),
            )
            transaction_date = st.date_input("Date de transaction", dt.date(2020, 7, 1))
            transaction_time = st.time_input("Heure de transaction", dt.time(23, 30))
        with right:
            st.markdown('<div class="form-section-title">Client</div>', unsafe_allow_html=True)
            gender = st.selectbox("Genre", ["F", "M"],
                                  format_func=lambda value: "Femme" if value == "F" else "Homme")
            birth_date = st.date_input(
                "Date de naissance", dt.date(1980, 1, 1),
                min_value=dt.date(1920, 1, 1), max_value=dt.date(2010, 12, 31),
            )
            city_population = st.number_input(
                "Population de la ville", min_value=0, value=50000, step=1000
            )

        st.markdown('<div class="form-section-title">Localisation</div>', unsafe_allow_html=True)
        state = st.selectbox("Code de l’État américain", STATES, index=STATES.index("TX"))
        left, right = st.columns(2)
        with left:
            st.caption("Coordonnées du client")
            latitude = st.number_input("Latitude du client", value=32.0, format="%.4f")
            longitude = st.number_input("Longitude du client", value=-97.0, format="%.4f")
        with right:
            st.caption("Coordonnées du commerçant")
            merchant_latitude = st.number_input(
                "Latitude du commerçant", value=32.5, format="%.4f"
            )
            merchant_longitude = st.number_input(
                "Longitude du commerçant", value=-97.5, format="%.4f"
            )
        submitted = st.form_submit_button("Analyser la transaction", type="primary")

if submitted:
    transaction = pd.DataFrame([{
        "trans_date_trans_time": dt.datetime.combine(transaction_date, transaction_time),
        "dob": pd.Timestamp(birth_date), "amt": amount, "category": category,
        "gender": gender, "state": state, "city_pop": city_population,
        "lat": latitude, "long": longitude, "merch_lat": merchant_latitude,
        "merch_long": merchant_longitude,
    }])
    model_input = add_features(transaction)[features]
    score = float(pipe.predict_proba(model_input)[0, 1])
    fraud = score >= threshold
    result_class = "fraud" if fraud else "normal"
    result_title = "Transaction suspecte" if fraud else "Transaction normale"
    result_icon = "fa-triangle-exclamation" if fraud else "fa-circle-check"
    st.markdown(
        f'<div class="result-card {result_class}"><p class="result-title {result_class}">'
        f'<i class="fa-solid {result_icon}"></i>&nbsp; {result_title}</p>'
        f'<p class="result-score">Score estimé : <strong>{score:.1%}</strong>'
        f' &nbsp;·&nbsp; Seuil : {threshold:.1%}</p></div>',
        unsafe_allow_html=True,
    )
    st.progress(min(max(score, 0.0), 1.0))
    st.markdown(
        '<p class="muted-note">Le score est une probabilité estimée par le modèle, '
        'pas une certitude.</p>',
        unsafe_allow_html=True,
    )
    with st.expander("Afficher les variables transmises au modèle"):
        st.dataframe(
            model_input,
            width="stretch",
            alt="Valeurs des variables utilisées par le modèle pour cette estimation.",
        )

page_footer()
