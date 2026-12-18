"""Training-only resampling on the audited input schema."""
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC

from src.common import LABELS
from src.feature_engineering import INCLUDED, clean_category, parse_hour, positive_count

COUNT = "Number_of_vehicles_involved"
MISSING = "<missing>"


@dataclass
class Augmented:
    """Resampled training data with the original rows retained first."""
    frame: pd.DataFrame
    target: np.ndarray
    original_size: int
    kind: str

    @property
    def added(self) -> pd.DataFrame:
        """Return the added rows."""
        return self.frame.iloc[self.original_size:]


def desired_counts(y: np.ndarray, ratio: dict) -> dict[int, int]:
    """Round requested counts up and preserve minority classes already above target."""
    if set(np.unique(y)) != set(LABELS):
        raise ValueError("Resampling requires all three severity classes")
    counts = dict(zip(LABELS, map(int, np.bincount(y, minlength=len(LABELS)))))
    for label, name in ((1, "serious"), (2, "fatal")):
        fraction = ratio[name]
        if not 0 < fraction <= 1:
            raise ValueError(f"Invalid {name} augmentation ratio: {fraction}")
        counts[label] = max(counts[label], ceil(counts[0] * fraction))
    return counts


def primitive_features(frame: pd.DataFrame, placeholders: list) -> pd.DataFrame:
    """Represent the audited input using canonical categories, counts and clock hours."""
    selected = frame[INCLUDED]
    out = pd.DataFrame(index=selected.index)
    for key in INCLUDED:
        if key == "Time":
            out["hour"] = parse_hour(selected[key])
        elif key == COUNT:
            out[key] = positive_count(selected[key])
        else:
            out[key] = clean_category(selected[key], placeholders).fillna(MISSING)
    return out


def generate_smotenc(frame: pd.DataFrame, target: np.ndarray, plan: dict,
                     config: dict, seed: int, neighbors: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Interpolate cyclic time and counts, then project them to the observed domain."""
    primitive = primitive_features(frame, config["placeholders"])
    hour = primitive.pop("hour")
    count = primitive.pop(COUNT)
    support = np.sort(count.dropna().unique())
    if not len(support) or not hour.notna().any():
        raise ValueError("SMOTENC requires observed hours and vehicle counts in the training partition")
    angle = 2 * np.pi * hour.fillna(hour.median()) / 24
    primitive["hour_sin"] = np.sin(angle)
    primitive["hour_cos"] = np.cos(angle)
    primitive[COUNT] = (count.fillna(count.median()) - support[0]) / max(1, support[-1] - support[0])
    primitive["hour_missing"] = hour.isna().map({True: "missing", False: "observed"}).astype(object)
    primitive["count_missing"] = count.isna().map({True: "missing", False: "observed"}).astype(object)
    categories = list(primitive.select_dtypes(include="object"))
    smallest = min(np.count_nonzero(target == label) for label in plan)
    if smallest <= 1:
        raise ValueError("SMOTENC needs at least two real rows in each augmented class")
    sampler = SMOTENC(categorical_features=categories, sampling_strategy=plan, random_state=seed,
                      k_neighbors=min(neighbors, smallest - 1))
    transformed, resampled_y = sampler.fit_resample(primitive, target)
    synthetic = transformed.iloc[len(frame):].copy()
    hours = np.mod(np.rint(np.arctan2(synthetic["hour_sin"], synthetic["hour_cos"]) * 24 / (2 * np.pi)), 24)
    synthetic["Time"] = [f"{int(hour_value):02d}:00:00" for hour_value in hours]
    synthetic.loc[synthetic["hour_missing"] == "missing", "Time"] = np.nan
    values = synthetic[COUNT].to_numpy() * max(1, support[-1] - support[0]) + support[0]
    synthetic[COUNT] = support[np.abs(values[:, None] - support[None, :]).argmin(axis=1)]
    synthetic.loc[synthetic["count_missing"] == "missing", COUNT] = np.nan
    synthetic = synthetic[INCLUDED].replace(MISSING, np.nan)
    return synthetic, resampled_y


def augment(frame: pd.DataFrame, target: np.ndarray, strategy: str, ratio: dict,
            config: dict, seed: int, neighbors: int = 5) -> Augmented:
    """Generate extra training rows only for Serious Injury and Fatal Injury."""
    selected = frame[INCLUDED].reset_index(drop=True)
    if len(selected) != len(target):
        raise ValueError("Training inputs and targets must align")
    counts = desired_counts(target, ratio)
    plan = {label: counts[label] for label in (1, 2) if counts[label] > np.count_nonzero(target == label)}
    if strategy not in {"random_oversampling", "smotenc", "smotenc_weighted"}:
        raise ValueError(f"Unknown augmentation strategy: {strategy}")
    if not plan:
        return Augmented(selected, target.copy(), len(selected), strategy)
    if strategy == "random_oversampling":
        sampler = RandomOverSampler(sampling_strategy=plan, random_state=seed)
        indices, result_y = sampler.fit_resample(np.arange(len(selected)).reshape(-1, 1), target)
        result = selected.iloc[indices.ravel()].reset_index(drop=True)
    else:
        synthetic, result_y = generate_smotenc(selected, target, plan, config, seed, neighbors)
        result = pd.concat([selected, synthetic], ignore_index=True)
    if np.bincount(result_y, minlength=3).tolist() != list(counts.values()):
        raise RuntimeError("Augmentation failed to deliver the target class counts")
    return Augmented(result, result_y, len(selected), strategy)

