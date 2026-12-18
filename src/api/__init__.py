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
    if (directory / "model_metadata.json").exists():
        metadata = read_json(directory / "model_metadata.json")
        model = joblib.load(directory / "model.joblib")
        return model, metadata

    # Demonstration fallback: use the saved, validation-selected Phase 1 bundle
    # when the optional final-report artifacts have not been generated.
    bundle = joblib.load(ROOT / "models" / "xgboost__class_weighted.joblib")

    class PhaseOneModel:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def probabilities(self, frame):
            features = self.checkpoint["preprocessor"].transform(frame)
            probabilities = self.checkpoint["model"].predict_proba(features)
            return probabilities[:, np.asarray(self.checkpoint["model"].classes_, dtype=int)]

        def decision(self, probabilities):
            return np.argmax(probabilities, axis=1)

    raw = pd.read_csv(ROOT / "data/raw/RTA Dataset.csv", low_memory=False)
    categories = {}
    for field in INCLUDED:
        if field not in ("Time", "Number_of_vehicles_involved"):
            values = sorted({
                str(value) for value in raw[field].dropna().unique()
                if str(value).strip()
            })
            categories[field] = values
    model = PhaseOneModel(bundle)
    metadata = {
        "key": "phase1_weighted_xgboost",
        "phase": 1,
        "model": "xgboost",
        "validation_macro_f1": 0.4723,
        "field_names": INCLUDED,
        "categories": categories,
    }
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

