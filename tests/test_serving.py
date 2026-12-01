import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

from lsmp.serving.inference_service import InferenceService
from lsmp.serving.scheduler import InferenceScheduler
from lsmp.common.constants import FEATURE_COLUMNS
from lsmp.feature_engineering.feature_pipeline import FeaturePipeline
from lsmp.models.cascade_model import CascadeModel


@pytest.fixture
def mock_db_client():
    client = MagicMock()
    return client


@pytest.fixture
def mock_result_writer():
    writer = MagicMock()
    writer.write_predictions.return_value = 5
    return writer


@pytest.fixture
def mock_model_registry(tmp_path):
    registry = MagicMock()
    cascade = CascadeModel()
    X = np.random.randn(10, len(FEATURE_COLUMNS))
    fp = FeaturePipeline()
    X_scaled = fp.fit_transform(pd.DataFrame(X, columns=FEATURE_COLUMNS))
    cascade.fit(X_scaled)
    ver = getattr(cascade, "model_version", "cascade-v1.0")
    fp.save(str(tmp_path / ver / "feature_pipeline.joblib"))
    registry.registry_dir = str(tmp_path)
    registry.load_latest.return_value = cascade
    registry.load_version.return_value = cascade
    return registry


@pytest.fixture
def sample_feature_df():
    data = {col: np.random.randn(5) for col in FEATURE_COLUMNS}
    data["src_ip"] = [f"192.168.1.{i+1}" for i in range(5)]
    data["window_start"] = pd.date_range("2026-07-23 10:00:00", periods=5, freq="1min")
    return pd.DataFrame(data)


def test_inference_service_load_and_infer(mock_db_client, mock_result_writer, mock_model_registry, sample_feature_df):
    service = InferenceService(
        db_client=mock_db_client,
        result_writer=mock_result_writer,
        model_registry=mock_model_registry,
    )
    
    # 1. Test infer before model loaded raises RuntimeError
    with pytest.raises(RuntimeError):
        service.infer_on_features(sample_feature_df)
        
    # 2. Test model loading
    service.load_model()
    assert service._model is not None
    mock_model_registry.load_latest.assert_called_once()
    
    # 3. Test infer_on_features
    results_df = service.infer_on_features(sample_feature_df)
    assert len(results_df) == 5
    assert "anomaly_score" in results_df.columns
    assert "risk_score" in results_df.columns
    assert "risk_class" in results_df.columns


def test_inference_service_run_inference(mock_db_client, mock_result_writer, mock_model_registry, sample_feature_df):
    mock_db_client.fetch_feature_vectors.return_value = sample_feature_df
    
    service = InferenceService(
        db_client=mock_db_client,
        result_writer=mock_result_writer,
        model_registry=mock_model_registry,
    )
    service.load_model()
    
    written_count = service.run_inference(limit=50)
    mock_db_client.fetch_feature_vectors.assert_called_with(limit=50)
    mock_result_writer.write_predictions.assert_called_once()
    assert written_count == 5


def test_inference_service_missing_features_raises_error(mock_db_client, mock_result_writer, mock_model_registry):
    service = InferenceService(
        db_client=mock_db_client,
        result_writer=mock_result_writer,
        model_registry=mock_model_registry,
    )
    service.load_model()
    
    bad_df = pd.DataFrame({"src_ip": ["1.1.1.1"]})
    with pytest.raises(ValueError, match="Missing feature columns"):
        service.infer_on_features(bad_df)


def test_inference_scheduler_start_stop():
    mock_service = MagicMock()
    mock_service.run_inference.return_value = 3
    
    scheduler = InferenceScheduler(
        inference_service=mock_service,
        poll_interval_seconds=0.1,
        batch_size=10
    )
    
    with patch("time.sleep", side_effect=InterruptedError("Stop loop")):
        with pytest.raises(InterruptedError):
            scheduler.start()
            
    mock_service.run_inference.assert_called_with(limit=10)


def test_fastapi_writer_service_endpoints(monkeypatch):
    try:
        from fastapi.testclient import TestClient
        from lsmp.serving.lsmp_writer_service import app
    except ImportError:
        pytest.skip("fastapi or httpx is not installed in the environment.")

    monkeypatch.setenv("LSMP_API_KEY", "test-secret-key")
    client = TestClient(app)

    # 1. Health check
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"

    # 2. Process manual trigger endpoint
    payload = {
        "start_time": "2026-07-23T10:00:00",
        "end_time": "2026-07-23T10:05:00"
    }
    with patch("lsmp.serving.lsmp_writer_service.run_serve_pipeline"):
        process_resp = client.post("/process", json=payload, headers={"X-API-Key": "test-secret-key"})
        assert process_resp.status_code == 200
        assert process_resp.json()["status"] == "queued"


def test_apply_decay_does_not_fabricate_fake_ip_when_empty(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from lsmp.pipeline import serve_pipeline

    monkeypatch.setattr(serve_pipeline, "FALLBACK_PREDS_PATH", tmp_path / "missing.csv")
    db_client = MagicMock()
    db_client.is_connected = False

    res = serve_pipeline.apply_decay_to_baseline_risk(db_client, datetime.now(timezone.utc))
    assert res.empty


def test_apply_decay_preserves_critical_within_grace_and_decays_slowly(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from lsmp.pipeline import serve_pipeline

    fallback_csv = tmp_path / "predictions_fallback.csv"
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    pd.DataFrame([{
        "src_ip": "10.0.0.99",
        "asset_id": "srv-01",
        "score": 90.0,
        "risk_class": "Critical",
        "timestamp": t0.isoformat(),
    }]).to_csv(fallback_csv, index=False)

    monkeypatch.setattr(serve_pipeline, "FALLBACK_PREDS_PATH", fallback_csv)
    db_client = MagicMock()
    db_client.is_connected = False

    # 30s later (within 5-minute grace window): Critical 90.0 must be preserved
    res_grace = serve_pipeline.apply_decay_to_baseline_risk(db_client, t0 + timedelta(seconds=30))
    assert len(res_grace) == 1
    assert res_grace.iloc[0]["score"] == 90.0
    assert res_grace.iloc[0]["risk_class"] == "Critical"

    # 35 minutes later (30m after 5m grace = 1 half-life): 90.0 -> ~45.0
    res_decayed = serve_pipeline.apply_decay_to_baseline_risk(db_client, t0 + timedelta(minutes=35))
    assert len(res_decayed) == 1
    assert res_decayed.iloc[0]["score"] == 45.0
