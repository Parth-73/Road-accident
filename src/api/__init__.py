"""Local research inference API for the validation-selected model."""
from functools import lru_cache
from pathlib import Path
import os

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.common import CLASSES, ROOT, read_json
from src.feature_engineering import INCLUDED

DISCLAIMER = "Research demonstration only. Unsuitable for emergency triage."
DEFAULT_ARTIFACTS = ROOT / "results/final"

fields = {key: (str | None, Field(default=None, max_length=160)) for key in INCLUDED}
fields["Time"] = (str | None, Field(default=None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$"))
fields["Number_of_vehicles_involved"] = (int | None, Field(default=None, ge=1, le=1000))
AccidentRecord = create_model("AccidentRecord", __config__=ConfigDict(extra="forbid"), **fields)


class Prediction(BaseModel):
    predicted_severity: str
    probabilities: dict[str, float]
    confidence: float
    normalized_entropy: float
    uncertainty_level: str
    missing_inputs: list[str]
    explanations: dict[str, float]
    notice: str = DISCLAIMER


@lru_cache(maxsize=1)
def artifacts():
    directory = Path(os.environ.get("RTA_FINAL_ARTIFACTS", str(DEFAULT_ARTIFACTS)))
    metadata = read_json(directory / "model_metadata.json")
    model = joblib.load(directory / "model.joblib")
    return model, metadata


def resources():
    try:
        return artifacts()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail="Run final-report to generate the frozen model artifacts.") from error


app = FastAPI(title="Road Accident Severity Research API", version="1.0.0", description=DISCLAIMER)


@app.get("/health")
def health():
    _, metadata = resources()
    return {"status": "ready", "model": metadata["key"]}


@app.get("/model")
def metadata():
    _, metadata = resources()
    return {**metadata, "notice": DISCLAIMER}


@app.post("/predict", response_model=Prediction)
def predict(record: AccidentRecord):
    model, meta = resources()
    values = record.model_dump()
    for field, value in values.items():
        if field in meta["categories"] and value is not None:
            if value not in meta["categories"][field]:
                raise HTTPException(422, f"Unrecognized category for {field}. See /model for allowed values.")
    frame = pd.DataFrame([values], columns=INCLUDED).fillna(np.nan)
    p = np.asarray(model.probabilities(frame)[0], dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise HTTPException(status_code=500, detail="The model returned invalid probabilities.")
    pred = int(model.decision(p[None])[0] if hasattr(model, "decision") else np.argmax(p))
    entropy = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(3))
    missing = [key for key, value in values.items() if value is None]
    present = [key for key in INCLUDED if key not in missing]
    explanations = {}
    if present:
        ablated = pd.concat([frame] * len(present), ignore_index=True)
        for row, field in enumerate(present):
            ablated.at[row, field] = np.nan
        delta = p[pred] - model.probabilities(ablated)[:, pred]
        explanations = dict(sorted(zip(present, map(float, delta)), key=lambda kv: -abs(kv[1]))[:5])
    return Prediction(predicted_severity=CLASSES[pred],
                      probabilities=dict(zip(("slight", "serious", "fatal"), map(float, p))),
                      confidence=float(p[pred]), normalized_entropy=entropy,
                      uncertainty_level="High" if entropy >= .75 else "Moderate" if entropy >= .45 else "Low",
                      missing_inputs=missing, explanations=explanations)

