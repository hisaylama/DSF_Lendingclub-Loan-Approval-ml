"""Streamlit front end for the loan default scoring API."""
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8502")
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_applicants.csv"

st.set_page_config(page_title="Loan Default Scoring", layout="wide")
st.title("Loan Default Scoring")
st.caption("Upload loan applicants, get a probability of default (PD) for each, "
           "and see which features drive the model. XGBoost trained on Lending Club data.")

# 1. Data
st.subheader("1. Data")
use_sample = st.checkbox("Use the bundled sample of 300 loans", value=False)
upload = st.file_uploader("...or upload a CSV", type=["csv"])

if use_sample:
    raw, name = SAMPLE.read_bytes(), "sample_applicants.csv"
elif upload is not None:
    raw, name = upload.getvalue(), upload.name
else:
    st.info("Tick the sample box or upload a CSV to start.")
    st.stop()

df = pd.read_csv(io.BytesIO(raw))
st.write(f"{len(df):,} loans, {df.shape[1]} columns")
st.dataframe(df.head(), use_container_width=True)

# 2. Drivers
st.subheader("2. What drives the model")
try:
    fi = requests.get(f"{API_URL}/feature-importance", timeout=10).json()["feature_importance"]
    s = pd.Series(fi).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    s.plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Importance (XGBoost gain)")
    st.pyplot(fig)
except Exception as e:
    st.error(f"Cannot reach the API at {API_URL}. Is it running? ({e})")
    st.stop()

# 3. Predictions
st.subheader("3. Score the loans")
threshold = st.slider("Flag as likely default when PD is at least", 0.05, 0.60, 0.15, 0.01,
                      help="The overall default rate in this data is about 13%, so 0.5 would flag almost nothing.")
if st.button("Run predictions", type="primary"):
    r = requests.post(f"{API_URL}/upload_predict/", params={"threshold": threshold},
                      files={"file": (name, raw, "text/csv")}, timeout=60)
    if r.status_code != 200:
        st.error(f"API error {r.status_code}: {r.text}")
        st.stop()
    out = pd.read_csv(io.StringIO(r.text))
    c1, c2, c3 = st.columns(3)
    c1.metric("Loans scored", f"{len(out):,}")
    c2.metric("Flagged as likely default", f"{int(out.predicted_default.sum()):,}")
    c3.metric("Average PD", f"{out.default_probability.mean():.1%}")

    left, right = st.columns(2)
    fig, ax = plt.subplots()
    ax.hist(out.default_probability, bins=30, color="#3b6ea5")
    ax.axvline(threshold, color="red", ls="--", label="threshold")
    ax.set_xlabel("Predicted probability of default"); ax.set_ylabel("Loans"); ax.legend()
    left.pyplot(fig)
    bands = out.risk_band.value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    fig, ax = plt.subplots()
    bands.plot.bar(ax=ax, color=["#4c9f70", "#e0a030", "#c0392b"], rot=0)
    ax.set_ylabel("Loans"); ax.set_xlabel("Risk band (Low <15%, Medium 15-30%, High 30%+)")
    right.pyplot(fig)

    st.dataframe(out.sort_values("default_probability", ascending=False).head(20), use_container_width=True)
    st.download_button("Download scored CSV", out.to_csv(index=False), "scored_applicants.csv", "text/csv")
