"""Génère un MINI jeu de données synthétique (même schéma que Kaggle) pour tester le code
sans télécharger les 1,8 M de lignes.  Usage: python tests/make_sample_data.py"""
import numpy as np, pandas as pd
from pathlib import Path

def make(n, start, seed):
    r = np.random.default_rng(seed)
    t = pd.to_datetime(start) + pd.to_timedelta(r.integers(0, 180*86400, n), unit="s")
    cat = r.choice(["shopping_net","misc_net","grocery_pos","gas_transport","health_fitness","travel"], n)
    fraud_p = 0.004 + 0.02*np.isin(cat, ["shopping_net","misc_net"])
    fraud = r.random(n) < fraud_p
    amt = np.where(fraud, r.lognormal(6, .6, n), r.lognormal(3.5, .9, n)).round(2)
    lat, lon = r.uniform(30, 47, n), r.uniform(-120, -75, n)
    return pd.DataFrame({
        "Unnamed: 0": range(n), "trans_date_trans_time": t.astype(str), "cc_num": r.integers(1e6, 1e7, n),
        "merchant": "m", "category": cat, "amt": amt, "first": "a", "last": "b", "gender": r.choice(["M","F"], n),
        "street": "s", "city": "c", "state": r.choice(["NY","TX","CA","FL"], n), "zip": 1000,
        "lat": lat, "long": lon, "city_pop": r.integers(100, 1e6, n), "job": "j",
        "dob": (pd.Timestamp("1950-01-01") + pd.to_timedelta(r.integers(0, 17000, n), unit="D")).astype(str),
        "trans_num": range(n), "unix_time": 0, "merch_lat": lat + r.normal(0, .5, n),
        "merch_long": lon + r.normal(0, .5, n), "is_fraud": fraud.astype(int)})

if __name__ == "__main__":
    d = Path(__file__).resolve().parent / "sample"; d.mkdir(exist_ok=True)
    make(60000, "2019-01-01", 1).to_csv(d/"fraudTrain.csv", index=False)
    make(20000, "2020-06-01", 2).to_csv(d/"fraudTest.csv", index=False)
