"""FastAPI backend: scores loan applicants with a trained XGBoost default model."""
import io
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "baseline_model_2.pkl"

REQUIRED_COLUMNS = [
    "pub_rec_bankruptcies", "total_acc", "term_numeric", "loan_income_ratio",
    "high_util_flag", "fico_score_capped", "annual_inc_capped", "dti_capped",
    "loan_term_ratio_capped", "int_rate_numeric_capped", "loan_amnt_capped",
]

app = FastAPI(title="Loan Default Scoring API")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    raise RuntimeError(f"Could not load model at {MODEL_PATH}: {e}")


def risk_band(p: float) -> str:
    return "High" if p >= 0.30 else "Medium" if p >= 0.15 else "Low"


@app.get("/health")
def health():
    return {"status": "ok", "features": REQUIRED_COLUMNS}


@app.get("/feature-importance")
def feature_importance():
    """XGBoost gain-based importance, one value per input feature."""
    try:
        return {"feature_importance": dict(zip(REQUIRED_COLUMNS, map(float, model.feature_importances_)))}
    except Exception as e:
        raise HTTPException(500, f"Could not read feature importance: {e}")


@app.post("/upload_predict/")
async def upload_predict(file: UploadFile = File(...), threshold: float = Query(0.15, ge=0, le=1)):
    """Upload a CSV of applicants; get it back with default probability, flag and risk band."""
    if not (file.filename or "").endswith(".csv"):
        raise HTTPException(400, "The uploaded file must be a CSV.")
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(400, f"Could not read CSV: {e}")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing required columns: {missing}")

    try:
        proba = model.predict_proba(df[REQUIRED_COLUMNS])[:, 1]
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")

    df["default_probability"] = proba.round(5)
    df["predicted_default"] = (proba >= threshold).astype(int)
    df["risk_band"] = [risk_band(p) for p in proba]

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=scored_applicants.csv"},
    )
