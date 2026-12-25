import sys
import os

# --- PATH FIX ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
# ----------------

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from src.database import AQIDatabase


def fetch_historical_data(days=180):
    params = {
        "latitude": 24.8607,
        "longitude": 67.0011,
        "hourly": "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,us_aqi",
        "past_days": days,
        "forecast_days": 1,
        "timezone": "UTC",
    }
    with requests.Session() as session:
        retries = Retry(total=2, backoff_factor=1, status_forcelist=(502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retries))
        response = session.get("https://air-quality-api.open-meteo.com/v1/air-quality",
                               params=params, timeout=(5, 20))
        response.raise_for_status()
        df = pd.DataFrame(response.json()["hourly"])
    df["date"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


def recent_history(df):
    now = pd.Timestamp.now(tz="UTC")
    history = df.loc[df["date"] <= now].dropna(subset=["us_aqi", "pm10", "pm2_5"])
    if history.empty or now - history["date"].max() > pd.Timedelta(hours=2):
        raise ValueError("Open-Meteo returned no recent usable AQI records")
    return history.sort_values("date")


def update_data():
    stage = "Open-Meteo download"
    try:
        df = fetch_historical_data()
        stage = "AQI freshness check"
        history = recent_history(df)
        stage = "MongoDB connection"
        db = AQIDatabase()
        try:
            stage = "MongoDB write"
            db.insert_data(history.iloc[::-1].copy())
            stage = "MongoDB read-back"
            latest = history.iloc[-1]
            row = db.collection.find_one({"date": latest["date"]})
            if not row or row.get("us_aqi") != latest["us_aqi"]:
                raise RuntimeError("Latest AQI record was not persisted")
        finally:
            db.client.close()
    except Exception as exc:
        if os.getenv("GITHUB_ACTIONS"):
            code = getattr(exc, "code", None)
            if isinstance(exc, requests.HTTPError):
                code = exc.response.status_code
            print(f"::error::{stage} failed ({type(exc).__name__}, code {code})")
        raise
    print(f"Verified {len(history)} hourly inputs. Latest hour: {latest['date']}")


if __name__ == "__main__":
    update_data()
