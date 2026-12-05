"""Train the laptop price model and save everything the Streamlit app needs.

Run:  python train.py

Outputs:
    pipe.pkl          fitted sklearn Pipeline (one hot encoding + Random Forest)
    trained_data.csv  cleaned feature table, used by the app for dropdown options
    metrics.json      test set scores and the error band the app shows
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).parent
RAW_DATA = HERE / "laptop_data.csv"

FEATURES = [
    "Company", "TypeName", "Ram", "OpSys", "Weight", "TouchScreen",
    "IPS", "PPI", "CPU_name", "HDD", "SSD", "Gpu brand",
]
CATEGORICAL = ["Company", "TypeName", "OpSys", "CPU_name", "Gpu brand"]


def classify_cpu(text: str) -> str:
    name = " ".join(text.split()[:3])
    if name in ("Intel Core i7", "Intel Core i5", "Intel Core i3"):
        return name
    return "Other Intel Processor" if name.split()[0] == "Intel" else "AMD Processor"


def classify_os(text: str) -> str:
    if text in ("Windows 10", "Windows 7", "Windows 10 S"):
        return "Windows"
    if text in ("Mac OS X", "macOS"):
        return "Mac"
    return "Other"


def parse_memory(memory: str) -> tuple[int, int]:
    """Return (HDD GB, SSD GB) from strings like '128GB SSD +  1TB HDD'."""
    hdd = ssd = 0
    for part in memory.replace(".0", "").split("+"):
        part = part.strip()
        size_txt = part.split()[0]
        size = int(size_txt.replace("TB", "000").replace("GB", ""))
        if "HDD" in part:
            hdd += size
        elif "SSD" in part:
            ssd += size
    return hdd, ssd


def ppi(x_res: int, y_res: int, inches: float) -> float:
    return ((x_res ** 2 + y_res ** 2) ** 0.5) / inches


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the notebook, in one function."""
    df = raw.copy()
    df["Ram"] = df["Ram"].str.replace("GB", "").astype(int)
    df["Weight"] = df["Weight"].str.replace("kg", "").astype(float)
    df["TouchScreen"] = df["ScreenResolution"].str.contains("Touchscreen").astype(int)
    df["IPS"] = df["ScreenResolution"].str.contains("IPS").astype(int)

    res = df["ScreenResolution"].str.extract(r"(\d+)x(\d+)").astype(int)
    df["PPI"] = ppi(res[0], res[1], df["Inches"])

    df["CPU_name"] = df["Cpu"].apply(classify_cpu)
    storage = df["Memory"].apply(parse_memory)
    df["HDD"] = storage.str[0]
    df["SSD"] = storage.str[1]
    df["Gpu brand"] = df["Gpu"].str.split().str[0]
    df["OpSys"] = df["OpSys"].apply(classify_os)

    df = df[df["Gpu brand"] != "ARM"]  # a single laptop, too rare to learn from
    return df[FEATURES + ["Price"]].reset_index(drop=True)


def make_pipeline() -> Pipeline:
    encoder = ColumnTransformer(
        [("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    model = RandomForestRegressor(
        n_estimators=100, random_state=3, max_samples=0.5,
        max_features=0.75, max_depth=15,
    )
    return Pipeline([("encode", encoder), ("model", model)])


def train(out_dir: Path = HERE) -> dict:
    data = build_features(pd.read_csv(RAW_DATA))
    X, y = data[FEATURES], np.log(data["Price"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=2
    )

    pipe = make_pipeline().fit(X_train, y_train)
    pred = pipe.predict(X_test)
    residuals = y_test - pred

    # Band that held 80 out of every 100 test laptops: multiply the point
    # prediction by these factors to get the low and high ends.
    low_q, high_q = np.quantile(residuals, [0.10, 0.90])
    report = {
        "r2_log_price": round(float(metrics.r2_score(y_test, pred)), 3),
        "mae_log_price": round(float(metrics.mean_absolute_error(y_test, pred)), 3),
        "mae_inr": round(float(metrics.mean_absolute_error(np.exp(y_test), np.exp(pred)))),
        "band_low_factor": round(float(np.exp(low_q)), 3),
        "band_high_factor": round(float(np.exp(high_q)), 3),
        "test_rows": int(len(y_test)),
    }

    # Refit on every row for the shipped model.
    pipe = make_pipeline().fit(X, y)
    with open(out_dir / "pipe.pkl", "wb") as f:
        pickle.dump(pipe, f)
    X.to_csv(out_dir / "trained_data.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
