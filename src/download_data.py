"""Acquire and profile the exact original dataset."""
from hashlib import sha256
from io import BytesIO
import logging
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

from src.common import CLASSES, TARGET, Run, atomic_bytes, write_json
from src.feature_engineering import REVIEW, canonical, encode_target

GITHUB = "https://github.com/Picklerick9899/Road-Traffic-Severity-Prediction"
URL = "https://raw.githubusercontent.com/Picklerick9899/Road-Traffic-Severity-Prediction/main/RTA%20Dataset.csv"
DIGEST = "975716a9e7014e5f49eaca3cf7ba282f3fa7a36db3a30fca79d7cb42e06df053"
PUBLICATION = "https://doi.org/10.17632/xytv86278f.2"


def read_raw(run: Run) -> pd.DataFrame:
    """Read verified raw bytes, retaining literal placeholder strings."""
    data = run.raw.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected SHA-256 for {run.raw}; expected {DIGEST}")
    return pd.read_csv(BytesIO(data), keep_default_na=False, na_values=[""])


def acquire(run: Run) -> pd.DataFrame:
    """Download the original and generate a profile and data dictionary."""
    if not run.raw.exists():
        try:
            with urlopen(URL, timeout=60) as response:
                data = response.read()
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Original dataset unavailable at {URL}: {error}") from error
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError(f"Download from {URL} failed SHA-256 validation")
        run.raw.parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(run.raw, data)

    frame = read_raw(run)
    if list(frame) != list(REVIEW) or frame.shape != (12316, 32):
        raise ValueError(f"Unexpected RTA schema: {frame.shape}, columns={list(frame)}")
    counts = encode_target(frame[TARGET]).value_counts().reindex(range(len(CLASSES)), fill_value=0)
    if not counts.gt(0).all():
        raise ValueError("Expected all three target classes")
    config = run.config("preprocessing")
    features = []
    for name, values in frame.items():
        normalized = canonical(values)
        variants = pd.DataFrame({"raw": values.astype(str), "normalized": normalized}).dropna()
        groups = variants.groupby("normalized")["raw"].unique()
        placeholders = normalized[normalized.isin(config["placeholders"])]
        features.append({
            "feature": name, "description": REVIEW[name][0], "dtype": str(values.dtype),
            "unique_count": int(values.nunique()), "missing": int(values.isna().sum()),
            "missing_pct": float(100 * values.isna().mean()), "placeholder_count": int(len(placeholders)),
            "placeholder_values": {key: int(value) for key, value in placeholders.value_counts().items()},
            "explicit_unknown_count": int(normalized.eq("unknown").sum()),
            "case_or_whitespace_variants": {key: sorted(group) for key, group in groups.items() if len(group) > 1},
            "example_values": [str(value) for value in values.value_counts().head(8).index],
        })
    metadata = {
        "source": GITHUB, "csv_url": URL, "sha256": DIGEST, "rows": len(frame), "columns": len(frame.columns),
        "duplicate_records": int(frame.duplicated().sum()),
        "target": TARGET, "raw_target_distribution": {key: int(count) for key, count in frame[TARGET].value_counts().items()},
        "target_distribution": dict(zip(CLASSES, map(int, counts))),
        "majority_to_minority_ratio": float(counts.max() / counts.min()),
        "license": "CC BY 4.0 as listed by the original publication; GitHub mirror has no separate license file",
        "publication": PUBLICATION, "author": "Tarikwa Tesfa Bedane", "features": features,
    }
    write_json(run.path("reports/dataset_metadata.json"), metadata)
    pd.DataFrame(features).to_csv(run.path("reports/data_dictionary.csv"), index=False)
    logging.info("Verified %s rows, %s columns, distribution %s", *frame.shape, metadata["target_distribution"])
    return frame

