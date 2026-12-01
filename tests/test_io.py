from datetime import datetime

import pandas as pd
import pytest

from lsmp.io.data_loader import DataLoader
from lsmp.io.db_client import DatabaseClient


def test_data_loader_csv(tmp_path):
    df = pd.DataFrame({
        "window_start": ["2026-07-01"],
        "src_ip": ["192.168.1.1"],
        "feature_version": ["v2"],
        "auth_fail_count": [5.0],
        "auth_success_count": [1.0],
        "auth_fail_ratio": [0.83],
        "distinct_username": [2.0],
        "fail_interarrival_mean": [1.5],
        "fail_interarrival_std": [0.2],
        "http_req_rate": [100.0],
        "http_4xx_ratio": [0.5],
        "http_5xx_ratio": [0.0],
        "http_post_ratio": [0.2],
        "distinct_user_agent": [1.0],
        "bytes_sent_mean": [512.0],
        "global_active_ips": [1.0],
        "burst_rate": [5.0],
        "label": ["Normal"],
    })
    path = tmp_path / "test.csv"
    df.to_csv(path, index=False)

    loader = DataLoader()
    loaded = loader.load_from_csv(str(path))
    assert len(loaded) == 1

    X, y = loader.split_features_target(loaded)
    assert X.shape[1] == 14
    assert y is not None
    assert y.iloc[0] == "Normal"
