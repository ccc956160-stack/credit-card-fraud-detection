"""Fonctions utilitaires pour l'application Streamlit."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fraud_model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"
TRAIN_CSV = ROOT / "dataset" / "fraudTrain.csv"
TEST_CSV = ROOT / "dataset" / "fraudTest.csv"
SAMPLE_TRAIN_CSV = ROOT / "tests" / "sample" / "fraudTrain.csv"
SAMPLE_TEST_CSV = ROOT / "tests" / "sample" / "fraudTest.csv"
TRAIN_CSV = TRAIN_CSV if TRAIN_CSV.exists() else SAMPLE_TRAIN_CSV
TEST_CSV = TEST_CSV if TEST_CSV.exists() else SAMPLE_TEST_CSV


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text())


@st.cache_data(show_spinner="Chargement des données…")
def load_csv(path_str: str, nrows=None):
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path, nrows=nrows)


def need_model_or_stop():
    bundle = load_model()
    if bundle is None:
        st.error("Modèle introuvable. Lancez d'abord :  `python -m src.train`")
        st.stop()
    return bundle
