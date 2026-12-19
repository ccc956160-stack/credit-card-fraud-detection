import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app_utils import TRAIN_CSV, load_csv
from src.ui import card, kpi, page_footer, page_header, setup

NAVY = "#143C78"
FRAUD = "#B42318"
NORMAL = "#1E7B4F"
MUTED = "#6B7280"
CATEGORY_LABELS = {
    "entertainment": "Loisirs", "food_dining": "Restauration",
    "gas_transport": "Carburant et transport", "grocery_net": "Épicerie en ligne",
    "grocery_pos": "Épicerie en magasin", "health_fitness": "Santé et sport",
    "home": "Maison", "kids_pets": "Enfants et animaux", "misc_net": "Divers en ligne",
    "misc_pos": "Divers en magasin", "personal_care": "Soins personnels",
    "shopping_net": "Achats en ligne", "shopping_pos": "Achats en magasin",
    "travel": "Voyages",
}

setup("Tableau de bord | Détection de fraude")
page_header(
    "fa-chart-column", "Tableau de bord",
    "Vue d’ensemble des transactions et des principaux indicateurs de fraude.",
)

df = load_csv(str(TRAIN_CSV))
if df is None:
    st.error("Le fichier fraudTrain.csv est introuvable dans le dossier dataset.")
    st.stop()

df = df[["trans_date_trans_time", "category", "amt", "gender", "is_fraud"]].copy()
df["hour"] = pd.to_datetime(df["trans_date_trans_time"]).dt.hour
n_transactions = len(df)
n_fraud = int(df["is_fraud"].sum())
fraud_rate = n_fraud / n_transactions if n_transactions else 0
mean_fraud_amount = float(df.loc[df["is_fraud"] == 1, "amt"].mean())

items = [
    ("Transactions", f"{n_transactions:,}", "fa-credit-card", "transactions"),
    ("Fraudes détectées", f"{n_fraud:,}", "fa-triangle-exclamation", "fraudes"),
    ("Taux de fraude", f"{fraud_rate:.2%}", "fa-percent", "taux"),
    ("Montant moyen des fraudes", f"{mean_fraud_amount:,.2f} $",
     "fa-money-bill-wave", "montant"),
]
with st.grid("auto", min_column_width=230, gap="medium"):
    for label, value, icon, key in items:
        kpi(label, value, icon, key)

left, right = st.columns(2)
with left:
    with card("dashboard-category"):
        st.markdown('<div class="section-title">Fraudes par catégorie</div>'
                    '<p class="chart-caption">Part des transactions frauduleuses dans chaque catégorie.</p>',
                    unsafe_allow_html=True)
        rates = df.groupby("category")["is_fraud"].mean().mul(100).sort_values()
        rates.index = [CATEGORY_LABELS.get(value, value) for value in rates.index]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(rates.index, rates.values, color=FRAUD, height=.68)
        ax.set_xlabel("Taux de fraude (%)", color=MUTED)
        ax.set_ylabel("")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#E3E8F0")
        ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="x", color="#E8EEF7", linewidth=.7)
        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch",
                  alt="Le taux de fraude varie selon la catégorie de transaction.")
        plt.close(fig)

with right:
    with card("dashboard-hour"):
        st.markdown('<div class="section-title">Fraudes par heure</div>'
                    '<p class="chart-caption">Taux observé selon l’heure de la transaction.</p>',
                    unsafe_allow_html=True)
        hourly = df.groupby("hour")["is_fraud"].mean().mul(100).reindex(range(24), fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(hourly.index, hourly.values, color=NAVY, width=.72)
        ax.set_xlabel("Heure de la journée", color=MUTED)
        ax.set_ylabel("Taux de fraude (%)", color=MUTED)
        ax.set_xticks(range(0, 24, 2))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#E3E8F0")
        ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="y", color="#E8EEF7", linewidth=.7)
        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig, width="stretch",
                  alt="Le taux de fraude selon l’heure de la transaction.")
        plt.close(fig)

left, right = st.columns(2)
with left:
    with card("dashboard-amount"):
        st.markdown('<div class="section-title">Montant moyen par type</div>'
                    '<p class="chart-caption">Comparaison des montants moyens des transactions normales et frauduleuses.</p>',
                    unsafe_allow_html=True)
        amounts = df.groupby("is_fraud")["amt"].mean().reindex([0, 1])
        fig, ax = plt.subplots(figsize=(7, 3.2))
        bars = ax.bar(["Normale", "Fraude"], amounts.values, color=[NORMAL, FRAUD], width=.48)
        ax.set_ylabel("Montant moyen ($)", color=MUTED)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#E3E8F0")
        ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
        ax.tick_params(axis="x", colors=MUTED, length=0)
        ax.grid(axis="y", color="#E8EEF7", linewidth=.7)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.2f", padding=4, color=MUTED, fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, width="stretch",
                  alt="Le montant moyen des transactions normales et frauduleuses est comparé.")
        plt.close(fig)

with right:
    with card("dashboard-gender"):
        st.markdown('<div class="section-title">Taux de fraude par genre</div>'
                    '<p class="chart-caption">Part des transactions signalées comme frauduleuses.</p>',
                    unsafe_allow_html=True)
        gender_rates = df.groupby("gender")["is_fraud"].mean().mul(100).rename(
            {"F": "Femmes", "M": "Hommes"}
        )
        fig, ax = plt.subplots(figsize=(7, 3.2))
        bars = ax.bar(gender_rates.index, gender_rates.values, color=FRAUD, width=.48)
        ax.set_ylabel("Taux de fraude (%)", color=MUTED)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#E3E8F0")
        ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
        ax.tick_params(axis="x", colors=MUTED, length=0)
        ax.grid(axis="y", color="#E8EEF7", linewidth=.7)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.2f", padding=4, color=MUTED, fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, width="stretch",
                  alt="Le taux de fraude est comparé entre les genres.")
        plt.close(fig)

page_footer()
