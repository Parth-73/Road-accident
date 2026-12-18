"""Fixed shared-feature evaluation on public British STATS19 collisions."""
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.common import ROOT, atomic_bytes, read_json, write_json
from src.external_validation import UK_SEVERITY, harmonize
from src.study.core import Partition, metrics, predictions, serialize
from src.visualization import save


def run(study):
    cfg = study.config(11)
    path = ROOT / "data/external/stats19_collision_2024.csv"
    try:
        if not path.exists():
            with urlopen(cfg["source_url"], timeout=45) as response:
                data = response.read()
            if sha256(data).hexdigest() != cfg["sha256"].lower():
                raise ValueError("STATS19 source checksum changed")
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_bytes(path, data)
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if digest != cfg["sha256"].lower():
            raise ValueError("Stored STATS19 checksum failed")
        raw = pd.read_csv(BytesIO(data), low_memory=False)
        assert raw.collision_index.is_unique and set(raw.collision_year) == {2024}
        target = raw.collision_severity.map(UK_SEVERITY)
        if target.isna().any():
            raise ValueError("Unmapped severity code in official STATS19 file")
    except Exception as error:
        write_json(study.path(11, "failure.json"), {"source": cfg["source_url"], "error": repr(error)})
        raise
    output = study.path(11, "summary.json")
    if output.exists():
        saved = read_json(output)
        if saved.get("config") == cfg and saved.get("split_signature") == study.signature and saved.get("sha256") == digest:
            return saved
    shared_uk = harmonize(raw, uk=True)
    uk_train, uk_test = train_test_split(np.arange(len(raw)), test_size=.20, stratify=target, random_state=cfg["seed"])
    cap = 1200 if study.run.smoke else cfg["uk_training_cap"]
    uk_train, _ = train_test_split(uk_train, train_size=cap, stratify=target.iloc[uk_train], random_state=cfg["seed"])
    if study.run.smoke:
        uk_test, _ = train_test_split(uk_test, train_size=1200, stratify=target.iloc[uk_test], random_state=cfg["seed"])
    uk = Partition(shared_uk.iloc[uk_train], target.iloc[uk_train].to_numpy())
    gb = Partition(shared_uk.iloc[uk_test], target.iloc[uk_test].to_numpy())
    et = Partition(harmonize(study.train.x), study.train.y)
    et_valid = Partition(harmonize(study.validation.x), study.validation.y)
    adapt, _ = train_test_split(np.arange(len(uk.y)), train_size=300 if study.run.smoke else cfg["adaptation_rows"],
                                stratify=uk.y, random_state=cfg["seed"])
    def merge(a, b):
        return Partition(pd.concat((a.x, b.x), ignore_index=True), np.r_[a.y, b.y])
    pooled = merge(et, uk)
    limited = merge(et, uk.take(adapt))
    experiments = [("G1_rta_within", et, "RTA validation", et_valid), ("G2_uk_within", uk, "STATS19 test", gb),
                   ("G3_rta_to_uk", et, "STATS19 test", gb), ("G4_uk_to_rta", uk, "RTA validation", et_valid),
                   ("G5_pooled_uk", pooled, "STATS19 test", gb), ("G5_pooled_rta", pooled, "RTA validation", et_valid),
                   ("G6_limited_target_adaptation", limited, "STATS19 test", gb)]
    write_json(study.path(11, "protocol.json"), {"source_url": cfg["source_url"], "sha256": digest,
               "raw_rows": len(raw), "uk_training_ids": raw.iloc[uk_train].collision_index.tolist(),
               "uk_heldout_ids": raw.iloc[uk_test].collision_index.tolist(),
               "adaptation_ids": raw.iloc[uk_train[adapt]].collision_index.tolist(),
               "planned_runs": [row[0] for row in experiments]})
    def estimator():
        processing = ColumnTransformer([
            ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                          OneHotEncoder(handle_unknown="ignore")), ["light","weather","surface","weekday"]),
            ("numerical", SimpleImputer(strategy="median"), ["hour_sin","hour_cos","vehicles"])])
        return make_pipeline(processing, LGBMClassifier(n_estimators=10 if study.run.smoke else 150,
                                                       random_state=cfg["seed"], verbosity=-1, n_jobs=4))

    domain_cv = []
    for domain, part in (("RTA", et), ("STATS19", uk)):
        for fold, (train_index, val_index) in enumerate(study.split(part, cfg["seed"]), 1):
            fit, validation = part.take(train_index), part.take(val_index)
            model = estimator().fit(fit.x, fit.y, lgbmclassifier__sample_weight=compute_sample_weight("balanced", fit.y))
            outcome = metrics(validation.y, model.predict_proba(validation.x))
            domain_cv.append({"domain": domain, "fold": fold, "macro_f1": outcome["macro_f1"],
                              "balanced_accuracy": outcome["balanced_accuracy"], "fatal_support": outcome["fatal_support"]})
    cv = pd.DataFrame(domain_cv)
    cv.to_csv(study.path(11, "within_domain_cv.csv"), index=False)
    fitted, scores = {}, []
    for key, train, destination, holdout in experiments:
        group = id(train)
        if group not in fitted:
            pipe = estimator()
            weights = compute_sample_weight("balanced", train.y)
            if train is limited:
                weights[len(et.y):] *= len(et.y)/len(adapt)
            started = perf_counter()
            pipe.fit(train.x, train.y, lgbmclassifier__sample_weight=weights)
            fitted[group] = pipe, perf_counter()-started
        pipe, elapsed = fitted[group]
        started = perf_counter()
        p = pipe.predict_proba(holdout.x)
        score = metrics(holdout.y, p)
        scores.append({"key": key, "destination": destination, "train_size": len(train.y),
                       "inference_seconds": perf_counter()-started, "training_seconds": elapsed,
                       "test_size": len(holdout.y), **score})
        serialize(study.path(11, f"checkpoints/{key}.joblib"), pipe)
        output = holdout if destination.startswith("RTA") else Partition(holdout.x.set_axis(raw.iloc[uk_test].collision_index), holdout.y)
        predictions(study.path(11, f"predictions/{key}.csv"), output, p)
    for row in scores:
        domain = {"G1_rta_within":"RTA", "G2_uk_within":"STATS19"}.get(row["key"])
        if domain:
            values = cv.loc[cv.domain == domain, "macro_f1"]
            row["cv_mean"], row["cv_std"] = float(values.mean()), float(values.std())
    table = pd.DataFrame(scores).drop(columns="per_class")
    table.to_csv(study.path(11, "metrics.csv"), index=False)
    pd.DataFrame([{"key": row["key"], **details} for row in scores for details in row["per_class"]]).to_csv(
        study.path(11, "per_class.csv"), index=False)
    ax = table.set_index("key")[["macro_f1", "balanced_accuracy"]].plot.barh(figsize=(8, 5))
    ax.set(xlabel="Score", title="Shared-feature transfer experiments")
    save(ax.figure, study.path(11, "transfer_comparison"))
    distributions = {name: np.bincount(sample.y, minlength=3).tolist() for name, sample in
                     [("rta_train", et), ("rta_validation", et_valid), ("uk_train", uk), ("uk_holdout", gb)]}
    pd.DataFrame({name: sample.x.isna().mean() for name, sample in [("rta", et), ("uk", uk)]}).to_csv(
        study.path(11, "domain_missingness.csv"))
    write_json(study.path(11, "summary.json"), {"rows": scores, "counts": distributions, "sha256": digest, "config": cfg,
                                               "split_signature": study.signature})
    report = "# Phase 11 external validation\n\nGreat Britain STATS19 2024 collision-level open data from the UK " \
             "Department for Transport under the Open Government Licence. " \
             "[Dataset, coding guide and notes](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). " \
             "[Licence listing](https://findtransportdata.dft.gov.uk/dataset/road-safety-data).\n\n" \
             "Harmonized collision-level slight/serious/fatal labels (STATS19 codes 3/2/1). This is a label alignment, " \
             "with unresolved differences in reporting thresholds, injury-based coding and crash ascertainment. " \
             "Adjusted severity, casualties, injury fields and jurisdiction identifiers were excluded. Shared inputs " \
             "are weekday, cyclic clock hour, involved vehicle count, coarse weather, light and road surface. Unknown " \
             "codes become missing. Wind and cloud are collapsed where precipitation is absent, lit/unlit darkness is " \
             "coarsened and ice has no reliable RTA match. Driver, vehicle-type, area, traffic and road geometry labels " \
             "were excluded because their definitions or granularity differ. G6 upweights limited British training " \
             "records. G1/G4/G5-RTA use original RTA validation; British comparisons use a fixed STATS19 holdout. " \
             "These are separately fitted shared-feature models, not external evaluations of the full-schema final model.\n\n"
    report += f"Source SHA-256: `{digest}`. Split class counts (slight/serious/fatal): {distributions}.\n\n"
    report += table[["key","destination","train_size","test_size","macro_f1","balanced_accuracy","fatal_precision",
                     "fatal_recall","fatal_support"]].to_markdown(index=False, floatfmt=".4f")
    atomic_bytes(study.path(11, "report.md"), (report+"\n").encode())

