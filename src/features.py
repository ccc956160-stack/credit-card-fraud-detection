"""Feature engineering partagé entre l'entraînement, les notebooks et l'application Streamlit."""
import numpy as np
import pandas as pd

TARGET = "is_fraud"
NUMERIC = ["amt", "log_amt", "city_pop", "hour", "day", "month", "day_of_week",
           "is_night", "age", "distance_km"]
CATEGORICAL = ["category", "gender", "state"]
FEATURES = NUMERIC + CATEGORICAL


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance (km) entre deux points GPS (formule de Haversine)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne une COPIE du DataFrame avec les nouvelles variables."""
    out = df.copy()
    out["trans_date_trans_time"] = pd.to_datetime(out["trans_date_trans_time"])
    out["dob"] = pd.to_datetime(out["dob"])
    t, b = out["trans_date_trans_time"], out["dob"]

    out["hour"] = t.dt.hour
    out["day"] = t.dt.day
    out["month"] = t.dt.month
    out["day_of_week"] = t.dt.dayofweek          # 0 = lundi
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 3)).astype(int)

    # Âge corrigé : on retire 1 an si l'anniversaire n'est pas encore passé
    before_birthday = (t.dt.month < b.dt.month) | (
        (t.dt.month == b.dt.month) & (t.dt.day < b.dt.day))
    out["age"] = t.dt.year - b.dt.year - before_birthday.astype(int)

    out["distance_km"] = haversine_km(out["lat"], out["long"],
                                      out["merch_lat"], out["merch_long"])
    out["log_amt"] = np.log1p(out["amt"])
    return out
