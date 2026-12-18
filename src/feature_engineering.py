"""Initial-assessment feature audit and deterministic transformations."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.common import CLASSES, TARGET

REVIEW = {
    "Time": ("Recorded crash time", "Dispatch or initial witness estimate"),
    "Day_of_week": ("Day of crash", "Calendar at dispatch"),
    "Age_band_of_driver": ("Driver age band", "Driver identification when available"),
    "Sex_of_driver": ("Recorded driver sex", "Driver identification when available"),
    "Educational_level": ("Driver education band", "Initial driver interview when available"),
    "Vehicle_driver_relation": ("Driver relationship to vehicle", "Driver interview or registration"),
    "Driving_experience": ("Driver experience band", "Interview or license records"),
    "Type_of_vehicle": ("Vehicle category", "Scene observation"),
    "Owner_of_vehicle": ("Ownership category", "Registration or interview"),
    "Service_year_of_vehicle": ("Years in service band", "Registration or interview"),
    "Defect_of_vehicle": ("Mechanical defect", "May require mechanical inspection", "Exclude"),
    "Area_accident_occured": ("Crash location area type", "Scene observation"),
    "Lanes_or_Medians": ("Lane or median layout", "Scene observation"),
    "Road_allignment": ("Road geometry and grade", "Scene observation"),
    "Types_of_Junction": ("Junction layout", "Scene observation"),
    "Road_surface_type": ("Pavement material", "Scene observation"),
    "Road_surface_conditions": ("Pavement condition", "Scene observation"),
    "Light_conditions": ("Ambient lighting", "Scene observation"),
    "Weather_conditions": ("Observed weather", "Scene observation"),
    "Type_of_collision": ("Collision counterpart or collision type", "Scene observation or initial account"),
    "Number_of_vehicles_involved": ("Involved vehicle count", "Scene observation"),
    "Number_of_casualties": ("Casualty count", "Requires victim accounting and can change after triage", "Exclude"),
    "Vehicle_movement": ("Recorded maneuver", "May require witness review or reconstruction", "Exclude"),
    "Casualty_class": ("Casualty role", "Depends on identifying injured parties", "Exclude"),
    "Sex_of_casualty": ("Casualty sex", "Depends on identifying injured parties", "Exclude"),
    "Age_band_of_casualty": ("Casualty age band", "Depends on identifying injured parties", "Exclude"),
    "Casualty_severity": ("Injury severity code", "Directly indicates injury outcome", "Exclude"),
    "Work_of_casuality": ("Casualty occupation", "Casualty interview or later records", "Exclude"),
    "Fitness_of_casuality": ("Casualty fitness", "Later casualty assessment", "Exclude"),
    "Pedestrian_movement": ("Recorded pedestrian action", "May require witness review or reconstruction", "Exclude"),
    "Cause_of_accident": ("Assigned accident cause", "May require post-crash investigation", "Exclude"),
    TARGET: ("Accident injury severity", "Confirmed injury outcome", "Target"),
}
INCLUDED = [name for name, details in REVIEW.items() if len(details) == 2]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMERIC = ["Number_of_vehicles_involved", "hour", "hour_sin", "hour_cos", "weekend"]


def canonical(series: pd.Series) -> pd.Series:
    """Normalize case and whitespace."""
    return series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()


def encode_target(series: pd.Series) -> pd.Series:
    """Map severity labels to the fixed probability order."""
    result = canonical(series).map({name.casefold(): index for index, name in enumerate(CLASSES)})
    if result.isna().any():
        raise ValueError(f"Invalid target labels: {series[result.isna()].unique()}")
    return result.astype("int64")


def clean_category(series: pd.Series, placeholders: list) -> pd.Series:
    """Normalize labels and keep explicit unknown categories."""
    values = canonical(series)
    if series.name == "Service_year_of_vehicle":
        values = values.replace({"2-5yrs": "2-5yr", "5-10yrs": "5-10yr"})
    values = values.mask(values.isin(placeholders))
    return values.astype(object).where(values.notna(), np.nan)


def parse_hour(series: pd.Series) -> pd.Series:
    """Parse HH:MM:SS, treating invalid times as missing."""
    return pd.to_datetime(series, format="%H:%M:%S", errors="coerce").dt.hour.astype(float)


def positive_count(series: pd.Series) -> pd.Series:
    """Accept finite positive integral counts."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(np.isfinite(values) & (values > 0) & (values % 1 == 0))


class AccidentFeatures(TransformerMixin, BaseEstimator):
    """Apply the audited feature selection and derive temporal predictors."""

    def __init__(self, placeholders: list):
        self.placeholders = placeholders

    def fit(self, X: pd.DataFrame, y=None) -> "AccidentFeatures":
        """Validate the raw predictors without learning statistics."""
        missing = set(INCLUDED) - set(X)
        if missing:
            raise ValueError(f"Missing assessment inputs: {sorted(missing)}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return normalized predictors and engineered time features."""
        result = X[INCLUDED].drop(columns="Time").copy()
        for name in result.columns.drop("Number_of_vehicles_involved"):
            result[name] = clean_category(result[name], self.placeholders)
        for name in ("Age_band_of_driver", "Driving_experience", "Service_year_of_vehicle", "Educational_level"):
            special = result[name].where(result[name].isin(["unknown", "no licence"]), "other")
            result[f"{name}_status"] = special.astype(object)
        hour = parse_hour(X["Time"])
        result["Number_of_vehicles_involved"] = positive_count(X["Number_of_vehicles_involved"])
        result["hour"] = hour
        result["daypart"] = pd.cut(hour, [-1, 5, 11, 16, 20, 23],
                                   labels=["night", "morning", "afternoon", "evening", "night"],
                                   ordered=False).astype(object)
        result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        days = result["Day_of_week"]
        result["weekend"] = days.isin(WEEKDAYS[-2:]).astype(float).where(days.isin(WEEKDAYS))
        return result


def feature_audit() -> pd.DataFrame:
    """Return a decision and rationale for every raw column."""
    rows = []
    for feature, (description, availability, *decision) in REVIEW.items():
        status = decision[0] if decision else "Include"
        risk = "Low direct leakage risk"
        if decision:
            risk = "Recorded after initial assessment"
        if feature in {TARGET, "Casualty_severity", "Number_of_casualties"}:
            risk = "Outcome or strong outcome proxy"
        rows.append({"feature": feature, "description": description, "availability": availability,
                     "leakage_risk": risk, "decision": status,
                     "reason": availability if decision else "Observable or collectable at initial assessment"})
    return pd.DataFrame(rows)

