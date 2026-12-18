"""Persist shared stratified splits and construct fold-local preprocessing."""
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.common import CLASSES, LABELS, TARGET, Run, read_json, write_json
from src.download_data import DIGEST, read_raw
from src.feature_engineering import AccidentFeatures, NUMERIC, encode_target, feature_audit


def split_rows(target: pd.Series, config: dict) -> dict[str, list[int]]:
    """Stratify two successive splits using stable raw row indices."""
    seed = config["seed"]
    validation = config["validation_fraction"]
    test = config["test_fraction"]
    holdout = validation + test
    if min(config["train_fraction"], validation, test) <= 0 or not np.isclose(config["train_fraction"] + holdout, 1):
        raise ValueError("Split fractions must be positive and sum to one")
    train, remaining = train_test_split(target, test_size=holdout, stratify=target, random_state=seed)
    val, test_set = train_test_split(remaining, test_size=test / holdout, stratify=remaining, random_state=seed)
    return {name: list(map(int, sorted(part.index))) for name, part in
            (("train", train), ("validation", val), ("test", test_set))}


def make_preprocessor(config: dict, scaled: bool = False, native: bool = False) -> Pipeline:
    """Construct a fresh sklearn pipeline for fitting on one training partition."""
    feature_step = AccidentFeatures(config["placeholders"])
    ordered = config["ordered"]
    numeric_steps = [("median", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scaled:
        numeric_steps.append(("scale", StandardScaler()))
    branches = [("numeric", Pipeline(numeric_steps), NUMERIC)]
    missing = SimpleImputer(strategy="constant", fill_value="<missing>", keep_empty_features=True)
    if native:
        branches.append(("categorical", missing, make_column_selector(dtype_include=object)))
    else:
        branches.extend([
            ("ordered", OrdinalEncoder(categories=[[*levels, np.nan] for levels in ordered.values()],
                                       handle_unknown="use_encoded_value", unknown_value=-1,
                                       encoded_missing_value=-2), list(ordered)),
            ("nominal", Pipeline([("missing", missing),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             NominalColumns(ordered)),
        ])
    columns = ColumnTransformer(branches, verbose_feature_names_out=True)
    if native:
        columns.set_output(transform="pandas")
    return Pipeline([("features", feature_step), ("encode", columns)])


class NominalColumns:
    """Select nominal columns by dtype while excluding configured ordinal bands."""

    def __init__(self, ordered: dict):
        self.ordered = tuple(ordered)

    def __call__(self, frame: pd.DataFrame) -> list[str]:
        return [name for name in frame.select_dtypes(include=object) if name not in self.ordered]


def prepare(run: Run) -> dict:
    """Audit, deduplicate and save reproducible splits and clean inspectable data."""
    raw = read_raw(run)
    config = run.config("preprocessing")
    frame = raw.drop_duplicates()
    if run.smoke and len(frame) > config["smoke_rows"]:
        frame, _ = train_test_split(frame, train_size=config["smoke_rows"], random_state=config["seed"],
                                    stratify=encode_target(frame[TARGET]))
    target = encode_target(frame[TARGET])
    rows = split_rows(target, config)
    split_file = run.path("data/splits/indices.json")
    manifest = {"dataset_sha256": DIGEST, "smoke": run.smoke, "config": config, "rows": rows}
    write_json(split_file, manifest)
    split_stats = {}
    for name, indices in rows.items():
        counts = target.loc[indices].value_counts().reindex(LABELS, fill_value=0)
        split_stats[name] = {"rows": len(indices), "class_counts": dict(zip(CLASSES, map(int, counts))),
                             "class_fractions": dict(zip(CLASSES, map(float, counts / len(indices))))}
    write_json(run.path("data/splits/statistics.json"), split_stats)
    audit = feature_audit()
    audit.to_csv(run.path("reports/feature_leakage_audit.csv"), index=False)
    cleaned = AccidentFeatures(config["placeholders"]).fit_transform(frame)
    cleaned.assign(**{TARGET: frame[TARGET].map(lambda value: value.title())}).to_csv(
        run.path("data/processed/assessment_features.csv"), index_label="raw_row_index")

    strategies = []
    for name in audit.query("decision != 'Include'")["feature"]:
        strategies.append({"feature": name, "treatment": "Excluded from model input"})
    for name in cleaned:
        if name in NUMERIC:
            treatment = "Median, then standard scaling for B1/B4/B8"
        elif name in config["ordered"]:
            treatment = "Ordered bands, missing -2, other/unseen -1"
        else:
            treatment = "Dedicated missing token, one-hot with unseen categories ignored"
        strategies.append({"feature": name, "treatment": treatment,
                           "missing_after_cleaning": int(cleaned[name].isna().sum())})
    strategies.append({"feature": "Time", "treatment": "Parsed then replaced by temporal features"})
    report = [
        "# Preprocessing and splits",
        f"Removed {len(raw) - len(raw.drop_duplicates())} exact duplicates before splitting. "
        f"Used seed {config['seed']} and a stratified 70/15/15 protocol.",
        f"Invalid observed timestamps treated as missing (full raw dataset): "
        f"{int((raw['Time'].notna() & pd.to_datetime(raw['Time'], format='%H:%M:%S', errors='coerce').isna()).sum())}. "
        f"Missing or invalid vehicle counts in this run: {int(cleaned['Number_of_vehicles_involved'].isna().sum())}.",
        "Normalized case and whitespace and converted configured placeholders to missing. Explicit unknowns "
        "and No Licence are preserved as nominal categories or status flags. Vehicle service bands use a common year suffix. "
        "CatBoost receives the cleaned categories as native strings with a dedicated missing token.",
        "Numeric medians, scaling and nominal vocabularies are fitted on the training partition or CV fold only. "
        "Hour is expressed as an integer and sine/cosine coordinates. Dayparts are morning 06–11, afternoon 12–16, "
        "evening 17–20 and night 21–05. Saturday and Sunday are weekends.",
        pd.DataFrame(strategies).fillna("").to_markdown(index=False),
        pd.DataFrame({name: value["class_counts"] for name, value in split_stats.items()}).to_markdown(),
    ]
    run.path("reports/preprocessing_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    return split_stats


def load_splits(run: Run) -> tuple[pd.DataFrame, pd.Series, dict, str]:
    """Validate the saved split manifest against the data and active configuration."""
    path = run.path("data/splits/indices.json")
    manifest = read_json(path)
    config = run.config("preprocessing")
    if (manifest["dataset_sha256"], manifest["smoke"], manifest["config"]) != (DIGEST, run.smoke, config):
        raise ValueError("Stale splits. Rerun the preprocess stage.")
    frame = read_raw(run).drop_duplicates()
    row_ids = [index for indices in manifest["rows"].values() for index in indices]
    if len(row_ids) != len(set(row_ids)) or not set(row_ids).issubset(frame.index):
        raise ValueError("Split manifest contains overlapping or invalid rows")
    expected = min(len(frame), config["smoke_rows"]) if run.smoke else len(frame)
    if len(row_ids) != expected:
        raise ValueError("Split manifest does not cover the expected rows")
    return (frame.drop(columns=TARGET), encode_target(frame[TARGET]), manifest["rows"],
            sha256(path.read_bytes()).hexdigest())

