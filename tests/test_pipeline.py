import json
import os
import pickle
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import data_ingestion, database, modeling


@pytest.fixture
def history():
    hours = pd.date_range(end=pd.Timestamp.now("UTC").floor("h"), periods=168, freq="h")
    aqi = 70 + 15 * np.sin(np.arange(len(hours)) / 4)
    return pd.DataFrame({"date": hours, "us_aqi": aqi, "pm10": aqi / 2, "pm2_5": aqi / 3})


def test_ingestion_rejects_stale_records(history, monkeypatch):
    monkeypatch.setattr(data_ingestion, "fetch_historical_data", lambda: history.iloc[:30])
    with pytest.raises(ValueError, match="recent"):
        data_ingestion.update_data()


def test_ingestion_propagates_storage_failure(history, monkeypatch):
    monkeypatch.setattr(data_ingestion, "fetch_historical_data", lambda: history)
    db = Mock()
    db.insert_data.side_effect = RuntimeError("write failed")
    monkeypatch.setattr(data_ingestion, "AQIDatabase", lambda: db)
    with pytest.raises(RuntimeError, match="write failed"):
        data_ingestion.update_data()


@pytest.mark.skipif(os.getenv("TEST_LOCAL_MONGO") != "1", reason="requires local MongoDB")
def test_hourly_upsert(history, monkeypatch):
    monkeypatch.setenv("MONGO_URI", "mongodb://127.0.0.1:27017")
    monkeypatch.setenv("DB_NAME", "aqi_test_" + uuid4().hex)
    monkeypatch.setattr(data_ingestion, "fetch_historical_data", lambda: history)
    db = database.AQIDatabase()
    try:
        data_ingestion.update_data()
        history.loc[0, "us_aqi"] = 42
        data_ingestion.update_data()
        result = db.fetch_data()
        assert len(result) == len(history)
        assert result.iloc[0].us_aqi == 42
    finally:
        db.client.drop_database(db.db_name)
        db.client.close()


def test_empty_database_fails_training(monkeypatch, tmp_path):
    db = Mock()
    db.fetch_data.return_value = pd.DataFrame()
    monkeypatch.setattr(modeling, "AQIDatabase", lambda: db)
    with pytest.raises(ValueError, match="No training data"):
        modeling.train_and_evaluate(tmp_path)
    assert not list(tmp_path.iterdir())


def test_training_and_reload(history, monkeypatch, tmp_path):
    db = Mock()
    db.fetch_data.return_value = history
    monkeypatch.setattr(modeling, "AQIDatabase", lambda: db)
    modeling.train_and_evaluate(tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(metrics["rmse"]) == 3
    assert min(metrics["rmse"], key=metrics["rmse"].get) == metrics["model"]
    model = pickle.loads((tmp_path / "model.pkl").read_bytes())
    features = pickle.loads((tmp_path / "features.pkl").read_bytes())
    result = modeling.predict_next_72_hours(model, features, history)
    assert len(result) == 72
    assert result.predicted_aqi.between(0, 500).all()
    assert result.date.iloc[-1] == history.date.iloc[-1] + pd.Timedelta(hours=72)


def dashboard(monkeypatch, data):
    st.cache_data.clear()
    db = Mock()
    db.fetch_data.return_value = data
    monkeypatch.setattr(database, "AQIDatabase", lambda: db)
    return AppTest.from_file("../app/dashboard.py", default_timeout=60).run()


def test_dashboard_export(history, monkeypatch):
    app = dashboard(monkeypatch, history)
    assert not app.exception and not app.error
    assert len(app.tabs) == 3
    table = app.dataframe[0].value
    assert len(table) == 72
    assert table.Forecast_AQI.between(0, 500).all()
    assert table.Timestamp.is_monotonic_increasing


def test_future_only_dashboard(history, monkeypatch):
    history["date"] += pd.Timedelta(days=10)
    app = dashboard(monkeypatch, history)
    assert not app.exception and not app.dataframe
    assert any("No usable" in w.value for w in app.warning)


def test_stale_dashboard_uses_recent_feed(history, monkeypatch):
    stale = history.copy()
    stale["date"] -= pd.Timedelta(days=200)
    monkeypatch.setattr(data_ingestion, "fetch_historical_data", lambda days: history)
    app = dashboard(monkeypatch, stale)
    assert not app.exception and not app.error
    assert any("Open-Meteo directly" in item.value for item in app.info)
    assert app.dataframe[0].value.Timestamp.iloc[0] == history.date.iloc[-1] + pd.Timedelta(hours=1)


def test_stale_dashboard_pauses_without_fresh_data(history, monkeypatch):
    history["date"] -= pd.Timedelta(days=200)
    monkeypatch.setattr(data_ingestion, "fetch_historical_data", lambda days: history)
    app = dashboard(monkeypatch, history)
    assert not app.exception and not app.dataframe
    assert any("Forecast paused" in item.value for item in app.error)
