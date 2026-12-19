import streamlit as st

from src.ui import ROOT, card, page_footer, setup


def home():
    setup("Accueil | Détection de fraude")

    logo = ""
    logo_path = ROOT / "assets" / "logo.png"
    if logo_path.is_file():
        st.image(str(logo_path), width=72, alt="Logo de l’application")
    else:
        logo = '<i class="fa-solid fa-building-columns brand-icon"></i>'

    st.markdown(
        '<section class="home-banner">'
        f"{logo}<div><h1>Détection de fraude par carte bancaire</h1>"
        "<p>Plateforme de surveillance et d’analyse des transactions</p></div></section>",
        unsafe_allow_html=True,
    )

    sections = [
        ("fa-chart-column", "Tableau de bord",
         "Consultez les indicateurs clés et les tendances observées dans les transactions.",
         "pages/1_Dashboard.py", "Consulter les indicateurs"),
        ("fa-shield-halved", "Analyse d’une transaction",
         "Évaluez une transaction à partir des informations saisies et du modèle entraîné.",
         "pages/2_Fraud_Detection.py", "Évaluer une transaction"),
        ("fa-table-list", "Transactions",
         "Parcourez, filtrez et exportez un aperçu des transactions du jeu de test.",
         "pages/3_Transactions.py", "Parcourir les transactions"),
        ("fa-gauge-high", "Performances du modèle",
         "Comparez les modèles et consultez les indicateurs et graphiques d’évaluation.",
         "pages/4_Model_Performance.py", "Comparer les modèles"),
    ]
    with st.grid("auto", min_column_width=245, gap="medium"):
        for icon, title, description, page, link_label in sections:
            card_key = {
                "Tableau de bord": "dashboard",
                "Analyse d’une transaction": "fraud",
                "Transactions": "transactions",
                "Performances du modèle": "performances",
            }[title]
            with card(f"home-{card_key}"):
                st.markdown(
                    f'<div class="home-card-icon"><i class="fa-solid {icon}"></i></div>'
                    f'<div class="home-card-title">{title}</div>'
                    f'<p class="home-card-copy">{description}</p>',
                    unsafe_allow_html=True,
                )
                st.page_link(page, label=link_label, icon=":material/arrow_forward:")

    page_footer()


pages = [
    st.Page(home, title="Accueil", icon=":material/home:", default=True,
            help="Accédez aux principaux outils de supervision des transactions."),
    st.Page("pages/1_Dashboard.py", title="Tableau de bord",
            icon=":material/dashboard:",
            help="Indicateurs clés et tendances des transactions."),
    st.Page("pages/2_Fraud_Detection.py", title="Analyse d’une transaction",
            icon=":material/shield:",
            help="Évaluez le risque associé à une transaction à partir du modèle entraîné."),
    st.Page("pages/3_Transactions.py", title="Transactions",
            icon=":material/table_view:",
            help="Filtrez, recherchez et exportez les transactions du jeu de test."),
    st.Page("pages/4_Model_Performance.py", title="Performances du modèle",
            icon=":material/monitoring:",
            help="Comparez les modèles et examinez leur évaluation sur le jeu de test."),
]
navigation = st.navigation(pages, position="sidebar")
navigation.run()
