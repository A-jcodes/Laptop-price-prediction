import pickle

import numpy as np
import pandas as pd
import pytest

from train import FEATURES, build_features, parse_memory, ppi, train


@pytest.mark.parametrize("text, expected", [
    ("128GB SSD", (0, 128)),
    ("1TB HDD", (1000, 0)),
    ("256GB SSD +  1TB HDD", (1000, 256)),
    ("1.0TB Hybrid", (0, 0)),
    ("32GB Flash Storage", (0, 0)),
])
def test_parse_memory(text, expected):
    assert parse_memory(text) == expected


def test_ppi():
    assert ppi(1920, 1080, 15.6) == pytest.approx(141.21, abs=0.01)


def test_features_have_no_missing_values():
    df = build_features(pd.read_csv("laptop_data.csv"))
    assert list(df.columns) == FEATURES + ["Price"]
    assert not df.isnull().any().any()


def test_trained_model_predicts_sensible_price(tmp_path):
    report = train(tmp_path)
    assert report["r2_log_price"] > 0.8

    with open(tmp_path / "pipe.pkl", "rb") as f:
        pipe = pickle.load(f)
    query = pd.DataFrame([{
        "Company": "Dell", "TypeName": "Notebook", "Ram": 8, "OpSys": "Windows",
        "Weight": 2.0, "TouchScreen": 0, "IPS": 0, "PPI": ppi(1920, 1080, 15.6),
        "CPU_name": "Intel Core i5", "HDD": 0, "SSD": 256, "Gpu brand": "Intel",
    }])[FEATURES]
    price = np.exp(pipe.predict(query)[0])
    assert 20_000 < price < 100_000  # INR
