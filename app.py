import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from train import FEATURES, ppi, train

HERE = Path(__file__).parent

# The dataset is priced in Indian rupees. Convert for display.
# Wise mid market rate, December 2026. Update this one number to refresh it.
INR_TO_CAD = 0.0153


@st.cache_resource
def load_model():
    """Load the saved pipeline, or retrain it if it is missing or won't load
    (for example after a scikit-learn upgrade)."""
    try:
        with open(HERE / "pipe.pkl", "rb") as f:
            pipe = pickle.load(f)
    except Exception:
        train(HERE)
        with open(HERE / "pipe.pkl", "rb") as f:
            pipe = pickle.load(f)
    data = pd.read_csv(HERE / "trained_data.csv")
    report = json.loads((HERE / "metrics.json").read_text())
    return pipe, data, report


pipe, data, report = load_model()

st.title("Laptop Price Predictor")
st.caption(
    "Trained on about 1,300 laptops listed in India. Prices are shown in Canadian "
    f"dollars, converted at 1 INR = {INR_TO_CAD} CAD. They are Indian market prices "
    "converted, not Canadian store prices."
)

company = st.selectbox("Brand", sorted(data["Company"].unique()))
laptop_type = st.selectbox("Type", sorted(data["TypeName"].unique()))
ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64], index=3)
os_name = st.selectbox("OS", sorted(data["OpSys"].unique()))
weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
ips = st.selectbox("IPS display", ["No", "Yes"])
screen_size = st.number_input(
    "Screen size (inches)", min_value=10.0, max_value=18.5, value=15.6, step=0.1
)
resolution = st.selectbox(
    "Screen resolution",
    ["1920x1080", "1366x768", "1600x900", "3840x2160", "3200x1800",
     "2880x1800", "2560x1600", "2560x1440", "2304x1440"],
)
cpu = st.selectbox("CPU", sorted(data["CPU_name"].unique()))
hdd = st.selectbox("HDD (GB)", [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox("SSD (GB)", [0, 8, 128, 256, 512, 1024], index=3)
gpu = st.selectbox("GPU brand", sorted(data["Gpu brand"].unique()))

if st.button("Predict price"):
    x_res, y_res = (int(v) for v in resolution.split("x"))
    query = pd.DataFrame([{
        "Company": company,
        "TypeName": laptop_type,
        "Ram": ram,
        "OpSys": os_name,
        "Weight": weight,
        "TouchScreen": int(touchscreen == "Yes"),
        "IPS": int(ips == "Yes"),
        "PPI": ppi(x_res, y_res, screen_size),
        "CPU_name": cpu,
        "HDD": hdd,
        "SSD": ssd,
        "Gpu brand": gpu,
    }])[FEATURES]

    price = float(np.exp(pipe.predict(query)[0]))  # model predicts log price
    low = price * report["band_low_factor"]
    high = price * report["band_high_factor"]

    st.subheader(f"Estimated price: CA${price * INR_TO_CAD:,.0f}")
    st.write(f"Likely range: CA${low * INR_TO_CAD:,.0f} to CA${high * INR_TO_CAD:,.0f}")
    st.caption(
        f"The range is the band that held 80 of every 100 laptops in the "
        f"{report['test_rows']} laptop test set. Average miss on that test set: "
        f"CA${report['mae_inr'] * INR_TO_CAD:,.0f}."
    )
