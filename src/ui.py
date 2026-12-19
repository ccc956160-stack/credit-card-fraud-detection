"""Shared visual system for the Streamlit application."""
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LOGO_PATH = ROOT / "assets" / "logo.png"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css');

:root {
  --navy: #143C78;
  --pale-blue: #E8EEF7;
  --surface: #FFFFFF;
  --ink: #1F2937;
  --muted: #6B7280;
  --border: #E3E8F0;
  --fraud: #B42318;
  --normal: #1E7B4F;
  --shadow: 0 2px 8px rgba(20, 60, 120, .035);
}
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}
.stApp {
  background: #F4F6FA;
  color: var(--ink);
}
[data-testid="stHeader"] {
  background: rgba(244, 246, 250, .96);
}
[data-testid="stSidebar"] {
  background: #E8EEF7;
  border-right: 1px solid #DCE4F0;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #526174;
}
[data-testid="stSidebar"] a {
  border-radius: 7px;
}
[data-testid="stSidebar"] [aria-current="page"] {
  background: #DCE6F4;
  color: #143C78;
  font-weight: 600;
}
.st-key-card-home-dashboard,
.st-key-card-home-fraud,
.st-key-card-home-transactions,
.st-key-card-home-performances,
.st-key-card-dashboard-category,
.st-key-card-dashboard-hour,
.st-key-card-dashboard-amount,
.st-key-card-dashboard-gender,
.st-key-card-prediction-form,
.st-key-card-model-summary,
.st-key-card-model-comparison-table,
.st-key-card-confusion-matrix,
.st-key-card-precision-recall {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.15rem 1.25rem;
  box-shadow: var(--shadow);
}
.st-key-kpi-transactions,
.st-key-kpi-fraudes,
.st-key-kpi-taux,
.st-key-kpi-montant,
.st-key-kpi-performance-precision,
.st-key-kpi-performance-recall,
.st-key-kpi-performance-f1,
.st-key-kpi-performance-pr_auc,
.st-key-kpi-performance-roc_auc {
  min-width: 0;
  min-height: 126px;
  height: 100%;
  box-sizing: border-box;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  box-shadow: var(--shadow);
}
.page-heading {
  margin: 0 0 1.4rem;
}
.page-heading h1 {
  color: var(--navy);
  font-size: 28px;
  line-height: 1.25;
  font-weight: 600;
  margin: 0 0 .3rem;
  letter-spacing: -.025em;
}
.page-heading h1 i {
  font-size: 22px;
  margin-right: .55rem;
}
.page-heading p {
  color: var(--muted);
  font-size: 14px;
  line-height: 1.55;
  margin: 0;
}
.section-title {
  color: var(--navy);
  font-size: 18px;
  line-height: 1.4;
  font-weight: 600;
  margin: .2rem 0 .3rem;
}
.section-note, .muted-note {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
}
.kpi-content {
  display: flex;
  align-items: center;
  gap: .7rem;
  min-width: 0;
}
.kpi-content > div { min-width: 0; }
.kpi-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 38px;
  width: 38px;
  height: 38px;
  color: var(--navy);
  background: var(--pale-blue);
  border-radius: 7px;
  font-size: 16px;
}
.kpi-label {
  color: var(--muted);
  font-size: 12px;
  font-weight: 500;
  line-height: 1.45;
  margin: .05rem 0 .35rem;
}
.kpi-value {
  color: var(--navy);
  font-size: clamp(18px, 1.45vw, 23px);
  line-height: 1.25;
  font-weight: 600;
  letter-spacing: -.02em;
  white-space: nowrap;
}
.home-banner {
  display: flex;
  align-items: center;
  gap: 1.2rem;
  padding: 2rem 2.2rem;
  margin: .25rem 0 1.8rem;
  border-radius: 8px;
  background-color: #143C78;
  color: white;
}
.home-banner .brand-icon {
  font-size: 30px;
  color: #DCE8F8;
}
.home-banner h1 {
  color: #FFFFFF;
  font-size: clamp(24px, 3vw, 32px);
  line-height: 1.25;
  font-weight: 600;
  margin: 0 0 .4rem;
}
.home-banner p {
  color: #DCE6F4;
  font-size: 14px;
  margin: 0;
}
.home-card-icon {
  color: var(--navy);
  background: var(--pale-blue);
  border-radius: 7px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 40px;
  width: 40px;
  margin-bottom: .85rem;
}
.home-card-title {
  color: var(--navy);
  font-weight: 600;
  font-size: 17px;
  margin: 0 0 .45rem;
}
.home-card-copy {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
  min-height: 42px;
  margin: 0 0 1rem;
}
.home-footer {
  color: var(--muted);
  font-size: 12px;
  line-height: 1.7;
  border-top: 1px solid var(--border);
  margin-top: 2rem;
  padding-top: 1rem;
}
.brand-footer {
  color: var(--muted);
  border-top: 1px solid var(--border);
  margin-top: 2rem;
  padding-top: .9rem;
  font-size: 11px;
  text-align: center;
}
.form-section-title {
  color: var(--navy);
  font-size: 15px;
  font-weight: 600;
  margin: .15rem 0 .8rem;
}
.result-card {
  border: 1px solid var(--border);
  border-left: 5px solid var(--navy);
  border-radius: 8px;
  background: #FFFFFF;
  padding: 1.25rem 1.4rem;
  box-shadow: var(--shadow);
  margin: 1.25rem 0 .5rem;
}
.result-card.fraud { border-left-color: var(--fraud); }
.result-card.normal { border-left-color: var(--normal); }
.result-title {
  font-size: 19px;
  font-weight: 600;
  margin: 0 0 .35rem;
}
.result-title.fraud { color: var(--fraud); }
.result-title.normal { color: var(--normal); }
.result-score {
  color: var(--ink);
  font-size: 14px;
  margin: 0;
}
.chart-caption {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
  margin: .25rem 0 .8rem;
}
[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] p {
  color: var(--muted);
  font-size: 12px;
}
[data-testid="stMetricValue"] {
  color: var(--navy);
  font-size: 23px;
  font-weight: 600;
}
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stPageLink"] a {
  border-radius: 6px;
}
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button[kind="primary"] {
  background: var(--navy);
  border-color: var(--navy);
  color: #FFFFFF;
}
[data-testid="stDataFrame"] {
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
}
@media (max-width: 700px) {
  .home-banner { align-items: flex-start; padding: 1.35rem; }
  .page-heading h1 { font-size: 25px; }
  [class^="st-key-card-"] { padding: .9rem; }
  [data-testid="stSidebar"] [style*="position:fixed"] {
    position: static !important;
    margin-top: 1.5rem;
  }
}
</style>
"""


def setup(page_title: str) -> None:
    """Set page metadata and install the shared theme and sidebar branding."""
    st.set_page_config(page_title=page_title, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    if LOGO_PATH.is_file():
        st.sidebar.image(str(LOGO_PATH), width="stretch", alt="Logo de l’application")
    else:
        st.sidebar.markdown(
            '<div style="padding:.9rem 0 1rem;color:#143C78;font-size:17px;font-weight:600">'
            '<i class="fa-solid fa-building-columns"></i>&nbsp; Atlas Bancaire'
            '<div style="font-size:11px;font-weight:400;color:#526174;margin:.3rem 0 0 1.65rem">'
            "Supervision des opérations</div></div>",
            unsafe_allow_html=True,
        )
    st.sidebar.markdown(
        '<div style="position:fixed;bottom:1.2rem;color:#526174;font-size:11px">'
        "Supervision financière · Maroc</div>",
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-heading"><h1><i class="fa-solid {icon}"></i>&nbsp;{title}</h1>'
        f"<p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def page_footer() -> None:
    st.markdown(
        '<div class="brand-footer">Atlas Bancaire · '
        "Démonstrateur académique de surveillance des transactions</div>",
        unsafe_allow_html=True,
    )


@contextmanager
def card(key: str):
    """Render child Streamlit elements inside a consistently styled surface."""
    with st.container(key=f"card-{key}"):
        yield


def kpi(label: str, value: str, icon: str, key: str) -> None:
    with st.container(key=f"kpi-{key}"):
        st.markdown(
            '<div class="kpi-content">'
            f'<span class="kpi-icon"><i class="fa-solid {icon}"></i></span>'
            f'<div><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div></div></div>',
            unsafe_allow_html=True,
        )
