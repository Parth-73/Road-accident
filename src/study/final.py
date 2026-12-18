"""Freeze one development-selected model, evaluate retrospectively, and build reports."""
from pathlib import Path
import re
from xml.sax.saxutils import escape

import joblib
import numpy as np
import pandas as pd

from src.common import CLASSES, ROOT, atomic_bytes, read_json, write_json
from src.feature_engineering import INCLUDED
from src.statistics import paired_bootstrap
from src.study.core import Tree, metrics, predictions, reorder, serialize


def choose(study):
    """The seed-42 model is selected solely from original validation results."""
    candidates = []
    if not study.run.smoke:
        historical = read_json(ROOT / "results/metrics/all_experiments.json")
        row = next(r for r in historical["results"] if r["split"] == "validation" and
                   r["model"] == "xgboost" and r["experiment"] == "class_weighted")
        candidates.append({**row, "key": "phase1_weighted_xgboost", "phase": 1})
        old2 = read_json(ROOT / "phase2/full/metrics/frozen_selection.json")
        candidates.append({**old2["validation"][0], "phase": 2})
        old3 = read_json(ROOT / "phase3/full/metrics/evaluation.json")
        candidates.append({**old3["results"][0], "phase": 3, "key": "phase3_optuna", "model": "lightgbm"})
    for phase in (4, 5, 6, 7, 9, 10):
        rows = read_json(study.path(phase, "summary.json"))["rows"]
        candidates.extend(row for row in rows if row["seed"] == 42 and
                          (row.get("policy") != "threshold" or row["fatal_precision"] >= study.config(4)["fatal_precision_floor"]))
    return min(candidates, key=reorder), candidates


def load_candidate(study, row):
    phase = row["phase"]
    if phase == 1:
        bundle = joblib.load(ROOT / "models/xgboost__class_weighted.joblib")
    elif phase == 2:
        bundle = joblib.load(ROOT / "phase2/full/checkpoints" / (row["key"] + ".joblib"))
    elif phase == 3:
        bundle = joblib.load(ROOT / "phase3/full/checkpoints/lightgbm_optuna.joblib")
    else:
        return joblib.load(study.path(phase, f'checkpoints/{row["key"]}.joblib'))
    return Tree(row["model"], bundle["preprocessor"], bundle["model"])


def pdf(text, destination):
    """Render headings, paragraphs and small tables from the saved Markdown source."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontSize=8, leading=10))
    content = []
    lines = iter(text.splitlines())
    for line in lines:
        if line.startswith("|"):
            table = [[escape(c.strip()) for c in line.strip("|").split("|")]]
            for item in lines:
                if not item.startswith("|"):
                    break
                if re.match(r"^[| :\-]+$", item):
                    continue
                table.append([escape(c.strip()) for c in item.strip("|").split("|")])
            if all(len(row) == len(table[0]) for row in table):
                width = 480 / len(table[0])
                t = LongTable([[Paragraph(c, styles["TableCell"]) for c in row] for row in table],
                              colWidths=[width] * len(table[0]), repeatRows=1)
                t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E0F2F0")),
                                       ("LINEBELOW",(0,0),(-1,0),.5,colors.grey),
                                       ("VALIGN",(0,0),(-1,-1),"TOP")]))
                content += [t, Spacer(1, 7)]
        elif line.startswith("#"):
            content.append(Paragraph(escape(line.lstrip("# ")), styles["Title" if line.startswith("# ") else "Heading2"]))
        elif line.strip():
            readable = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r"\1 (\2)", line.replace("**", ""))
            content.append(Paragraph(escape(readable), styles["BodyText"]))
        else:
            content.append(Spacer(1, 5))
    SimpleDocTemplate(str(destination), rightMargin=55, leftMargin=55).build(content)


def master(study, final_row, retrospective):
    legacy = pd.read_csv(ROOT / "results/full_experiment_results.csv")
    legacy["experiment_id"] = legacy["model"] + "__" + legacy["configuration"]
    legacy["dataset"] = "RTA"
    if study.run.smoke:
        legacy = legacy.iloc[0:0].copy()
    import json

    p1 = read_json(ROOT / "results/metrics/all_experiments.json")
    p1_fit = {(row["model"], row["experiment"]): row for row in p1["fits"]}
    p1_cv = {(row["model"], row["experiment"]): row for row in p1["cross_validation"]}
    p1_class = {(row["model"], row["experiment"], row["split"]): row["f1"] for row in p1["per_class"]
                if row["severity"] == "Serious Injury"}
    p2_validation = read_json(ROOT / "phase2/full/metrics/screening.json")["rows"]
    p2_selection = read_json(ROOT / "phase2/full/metrics/frozen_selection.json")
    p2_test = read_json(ROOT / "phase2/full/metrics/test.json")["rows"]
    p2_fit = {(row["model"], row["strategy"]+" / "+row["ratio"]): row
              for row in [*p2_validation, *p2_selection["validation"]]}
    p2_outcomes = {(row["model"], row["strategy"]+" / "+row["ratio"]): row for row in p2_test}
    p2_cv = pd.read_csv(ROOT / "phase2/full/metrics/cv_summary.csv").set_index("key")
    p3_tune = read_json(ROOT / "phase3/full/metrics/frozen_selection.json")
    p3_outcomes = read_json(ROOT / "phase3/full/metrics/evaluation.json")
    for idx, record in legacy.iterrows():
        phase, name, config, split = (record[key] for key in ("phase","model","configuration","split"))
        if phase == 1:
            item = p1_fit[name, config]
            cv = p1_cv[name, config]
            for output, source in (("cv_mean","mean_macro_f1"),("cv_std","std_macro_f1")):
                legacy.loc[idx, output] = cv.get(source)
            legacy.loc[idx, "serious_f1"] = p1_class[name, config, split]
            legacy.loc[idx, "train_size"] = 8621
            original = next(row for row in p1["results"] if
                            (row["model"], row["experiment"], row["split"]) == (name,config,split))
            legacy.loc[idx, "training_seconds"] = original.get("training_seconds")
            legacy.loc[idx, "inference_seconds"] = original.get("inference_seconds")
        elif phase == 2:
            item = p2_fit[name,config]
            if item["key"] in p2_cv.index:
                legacy.loc[idx, "cv_mean"] = p2_cv.loc[item["key"], "macro_f1_mean"]
                legacy.loc[idx, "cv_std"] = p2_cv.loc[item["key"], "macro_f1_std"]
            outcome = item if split == "validation" else p2_outcomes[name,config]
            legacy.loc[idx, "serious_f1"] = outcome["per_class"][1]["f1"]
            legacy.loc[idx, "train_size"] = sum(item["train_counts"])
            legacy.loc[idx, "training_seconds"] = item.get("training_seconds")
        else:
            item = p3_tune
            legacy.loc[idx, "cv_mean"] = p3_tune["cv_macro_f1"]
            legacy.loc[idx, "cv_std"] = p3_tune["cv_macro_f1_std"]
            legacy.loc[idx, "train_size"] = sum(p3_outcomes["augmented_class_counts"])
            legacy.loc[idx, "training_seconds"] = p3_outcomes["training_seconds"]
            legacy.loc[idx, "serious_f1"] = next(row["per_class"][1]["f1"] for row in p3_outcomes["results"]
                                                 if row["split"] == split)
        legacy.loc[idx, "hyperparameters"] = json.dumps(item.get("parameters", {}), sort_keys=True)
    for phase in (4,5,6,7,9,10):
        bundle = read_json(study.path(phase, "summary.json"))
        table = pd.DataFrame(bundle["rows"])
        table = table.drop(columns=["per_class","folds","signature"], errors="ignore")
        table["experiment_id"], table["split"], table["dataset"] = table["key"], "validation", "RTA"
        config = study.config(phase)
        table["hyperparameters"] = [json.dumps({"phase_config": config, "variant": {
            key: value for key, value in row.items() if key in
            {"id", "model", "weights", "gamma", "beta", "full", "frac", "projection", "interactions",
             "epochs", "missing", "ensemble", "calibration", "policy"} and value is not None
        }}, default=str, sort_keys=True) for row in bundle["rows"]]
        legacy = pd.concat([legacy, table], ignore_index=True)
    robustness = pd.read_csv(study.path(9, "robustness_metrics.csv"))
    robustness = robustness.assign(phase=9, split="validation_perturbed", dataset="RTA",
                                   experiment_id=robustness["key"]+"__"+robustness["scenario"]+"__"+robustness["rate"].fillna(-1).astype(str))
    calibration_path = study.path(10, "neural_uncertainty.csv")
    if calibration_path.exists():
        calibration = pd.read_csv(calibration_path).drop(columns="per_class", errors="ignore")
        calibration = calibration.assign(phase=10, split="validation_uncertainty", dataset="RTA", experiment_id=calibration["key"])
        legacy = pd.concat([legacy, calibration], ignore_index=True)
    external = pd.read_csv(study.path(11, "metrics.csv"))
    external["experiment_id"], external["phase"], external["split"] = external["key"], 11, external["destination"]
    external["dataset"] = external["destination"].map(lambda s: "STATS19" if s.startswith("STATS19") else "RTA")
    latest = pd.DataFrame([{**retrospective, "model": final_row["model"], "phase": final_row["phase"],
                            "experiment_id": final_row["key"], "dataset":"RTA", "split":"test_retrospective"}])
    results = pd.concat([legacy, robustness, external, latest], ignore_index=True).drop(columns="per_class", errors="ignore")
    results.loc[results.phase == 2, "augmentation_method"] = results.loc[results.phase == 2, "configuration"]
    results.loc[results.phase == 3, "augmentation_method"] = "strong random oversampling"
    results.loc[results.get("loss") == "strong_oversampling", "augmentation_method"] = "strong random oversampling"
    for dest, source in [("validation_macro_f1","macro_f1"),("cv_macro_f1_mean","cv_mean"),
                         ("cv_macro_f1_std","cv_std"),("training_size","train_size"),("loss_function","loss"),
                         ("feature_selection_method","selection"),("calibration_error","ece"),("brier_score","brier"),
                         ("parameter_count","parameters_count"),("model_size_bytes","model_bytes")]:
        results[dest] = results[source] if source in results else np.nan
    results.loc[results["split"] != "validation", "validation_macro_f1"] = np.nan
    results["preprocessing_strategy"] = np.where(results.phase == 11, "harmonized shared inputs", "audited original schema")
    repeats = results.loc[(results["split"] == "validation") & results["seed"].notna() &
                          results.get("policy", pd.Series(index=results.index,dtype=object)).isna()]
    repeats = repeats.groupby(["phase","id"], dropna=True)["macro_f1"].agg(["count","mean","std"]).reset_index()
    repeats.query("count > 1").to_csv(study.run.path("final/seed_variation.csv"), index=False)
    results.to_csv(study.run.path("final/master_results.csv"), index=False)

    tables = []
    previous = read_json(ROOT / "results/metrics/all_experiments.json")["per_class"]
    tables.append(pd.DataFrame(previous).assign(phase=1))
    phase2_records = []
    for split, filename in (("validation", "frozen_selection"), ("test", "test")):
        payload = read_json(ROOT / "phase2/full/metrics" / f"{filename}.json")
        fits = payload["validation" if split == "validation" else "rows"]
        if split == "validation":
            screen_fits = read_json(ROOT / "phase2/full/metrics/screening.json")["rows"]
            fits = list({row["key"]: row for row in [*screen_fits, *fits]}.values())
        phase2_records.extend({"split": split, "key": row["key"], **detail}
                              for row in fits for detail in row["per_class"])
    old2 = pd.DataFrame(phase2_records).assign(phase=2)
    old3 = pd.read_csv(ROOT / "phase3/full/metrics/per_class.csv").assign(phase=3)
    tables.extend([old2, old3])
    if study.run.smoke:
        tables = []
    for phase in (4,5,6,7,9,10,11):
        by_class = pd.read_csv(study.path(phase, "per_class.csv")).assign(phase=phase, split="validation")
        if phase == 11:
            destinations = pd.read_csv(study.path(11, "metrics.csv")).set_index("key")["destination"]
            by_class["split"] = by_class["key"].map(destinations)
        tables.append(by_class)
    for phase, filename, split in ((9,"robustness_per_class.csv","validation_perturbed"),
                                   (10,"neural_per_class.csv","validation_uncertainty")):
        path = study.path(phase, filename)
        if path.exists():
            tables.append(pd.read_csv(path).assign(phase=phase, split=split))
    tables.append(pd.DataFrame(retrospective["per_class"]).assign(phase=final_row["phase"], split="test_retrospective", key=final_row["key"]))
    pd.concat(tables, ignore_index=True).to_csv(study.run.path("final/per_class_results.csv"), index=False)


def run(study):
    for phase in range(4,12):
        if not study.path(phase, "summary.json").exists():
            raise ValueError(f"Phase {phase} is incomplete")
    selected, candidates = choose(study)
    lock = study.run.path("final/frozen_selection.json")
    choice = {"key": selected["key"], "phase": selected["phase"], "model": selected["model"],
              "validation_macro_f1": selected["macro_f1"], "split_signature": study.signature}
    if lock.exists() and read_json(lock) != choice:
        raise ValueError("Final selection differs from the existing freeze record")
    write_json(lock, choice)
    model = load_candidate(study, selected)
    serialize(study.run.path("final/model.joblib"), model)
    fields = {column: sorted(map(str, study.train.x[column].dropna().unique()))
              for column in INCLUDED if column not in {"Number_of_vehicles_involved","Time"}}
    write_json(study.run.path("final/model_metadata.json"), {**choice, "classes": list(CLASSES), "categories": fields,
               "field_names": INCLUDED, "intended_use": "Research demonstration", "validated_device": "CPU or per-phase recorded device"})
    heldout = study.final_test()
    p = model.probabilities(heldout.x)
    hard = model.decision(p) if hasattr(model,"decision") else p.argmax(1)
    result = metrics(heldout.y, p, hard)
    predictions(study.run.path("final/retrospective_predictions.csv"), heldout, p, hard)
    if study.run.smoke:
        reference = joblib.load(study.path(4, "checkpoints/xgboost_reference__s42.joblib"))
        baseline = reference.probabilities(heldout.x).argmax(1)
    else:
        benchmark = pd.read_csv(ROOT / "results/predictions/B5_class_weighted.csv")
        if benchmark["raw_row_index"].tolist() != heldout.x.index.tolist():
            raise ValueError("Benchmark test records do not match frozen split")
        baseline = benchmark["predicted_severity"].map(dict(zip(CLASSES,range(3)))).to_numpy()
    uncertainty = pd.DataFrame(paired_bootstrap(heldout.y, hard, baseline, 100 if study.run.smoke else 1500))
    uncertainty.to_csv(study.run.path("final/paired_bootstrap.csv"), index=False)
    reference = pd.read_csv(study.path(4, "validation/xgboost_reference__s42.csv"))
    if reference["raw_row_index"].tolist() != study.rows["validation"]:
        raise ValueError("Validation reference row IDs differ")
    intervals = []
    for phase in (4,5,6,7,9,10):
        compared = min((row for row in candidates if row["phase"] == phase), key=reorder)
        prediction = pd.read_csv(study.path(phase, f'validation/{compared["key"]}.csv'))
        if prediction["raw_row_index"].tolist() != study.rows["validation"]:
            raise ValueError("Validation candidate row IDs differ")
        intervals.extend({"phase":phase, "configuration":compared["key"], **row}
                         for row in paired_bootstrap(study.validation.y, prediction["predicted"].to_numpy(),
                                                    reference["predicted"].to_numpy(), 100 if study.run.smoke else 800))
    pd.DataFrame(intervals).to_csv(study.run.path("final/shortlist_validation_bootstrap.csv"), index=False)
    write_json(study.run.path("final/retrospective.json"), result)
    master(study, selected, result)
    validation = pd.DataFrame(candidates)
    validation.drop(columns=["per_class","folds"], errors="ignore").to_csv(study.run.path("final/validation_candidates.csv"), index=False)
    boot = uncertainty.query("metric in ['macro_f1','fatal_recall','fatal_precision']")
    sections = [
        "# Road accident severity prediction: final experimental report",
        "## Abstract",
        f"The development-selected configuration was **{choice['key']}**, with validation macro F1 {result_to_string(choice['validation_macro_f1'])} "
        f"and retrospective macro F1 {result_to_string(result['macro_f1'])}. The frozen comparison uses the same original held-out identities.",
        "## Introduction and problem formulation",
        "Predict police-recorded slight, serious or fatal accident severity from fields reasonably available during initial assessment.",
        "## Dataset, EDA, preprocessing and feature leakage prevention",
        "The Ethiopian source has 12,316 rows, including 158 fatal crashes. The existing audited features and saved split "
        "were reused. Raw identifiers and casualty outcomes are excluded. Learned encoding, weighting and resampling occur "
        "inside training partitions. See dataset_summary.md, preprocessing_report.md and feature_leakage_audit.csv.",
        "## Baselines, data augmentation and hyperparameter optimization",
        "The Phase 1 benchmark was weighted XGBoost. Phase 2 compared random oversampling and SMOTENC. Phase 3 tuned "
        "LightGBM with Strong oversampling using 30 Optuna trials. See full_experiment_summary.md for the prior measured results.",
    ]
    from src.study.cli import TITLES

    for phase, title in TITLES.items():
        sections.append(f"## Phase {phase}: {title.replace('_', ' ').title()}")
        report = study.path(phase, "report.md").read_text(encoding="utf-8").split("\n\n", 1)[-1]
        sections.append(report.split("\n\n|", 1)[0])
        data = read_json(study.path(phase, "summary.json"))
        if phase in {4,5,6,7,9,10}:
            row = next(item for item in data["rows"] if item["key"] == data["winner"])
            sections.append(f"Validation winner: {row['key']} (macro F1 {row['macro_f1']:.4f}). "
                            f"Completed scored configurations including repeats and decision policies: {len(data['rows'])}.")
        if phase == 11:
            table = pd.DataFrame(data["rows"])
            sections.append(table[["key","destination","macro_f1","fatal_support"]].to_markdown(index=False,floatfmt=".4f"))
    top = lambda candidates_: min(candidates_, key=reorder)["key"] if candidates_ else "Unavailable"
    strongest = [
        ("Conventional", top([r for r in candidates if r["model"] in ("xgboost","catboost","lightgbm","random_forest")])),
        ("Advanced neural", top([r for r in candidates if r["phase"] == 6])),
        ("Ensemble", top([r for r in candidates if r["phase"] == 7])),
        ("Fatal F1", max(candidates, key=lambda row: (row["fatal_f1"],row["macro_f1"]))["key"]),
        ("Missing-input robustness", read_json(study.path(9,"summary.json"))["extras"]["robustness_winner"]),
        ("Calibration ECE", min(read_json(study.path(10,"summary.json"))["extras"]["calibrated_rows"],
                                 key=lambda row: row["ece"])["key"]),
        ("CPU batch inference within 0.03 validation macro F1 of winner",
         min((row for row in candidates if row.get("inference_seconds") is not None and
              row["macro_f1"] >= choice["validation_macro_f1"]-.03),
             key=lambda row: row["inference_seconds"], default={"key":"Unavailable"})["key"]),
        ("Overall", choice["key"]),
    ]
    fatal = result["per_class"][2]
    sections += [
        "## Experimental results",
        pd.DataFrame(strongest, columns=["Validation comparison", "Configuration"]).to_markdown(index=False),
        f"Retrospective accuracy {result['accuracy']:.4f}, balanced accuracy {result['balanced_accuracy']:.4f}, "
        f"macro AUROC {result['auroc']:.4f}, macro AUPRC {result['macro_auprc']:.4f}, "
        f"fatal precision {fatal['precision']:.4f} and recall {fatal['recall']:.4f} "
        f"({round(fatal['recall']*fatal['support'])} of {fatal['support']} fatal crashes).",
        "## Statistical analysis",
        "The paired bootstrap resamples the same record identities within each true severity class. The intervals "
        "reflect uncertainty conditional on these fitted models. A difference in macro F1 is the reported paired effect size. "
        "A percentile interval spanning zero provides weak evidence for superiority.",
        boot.to_markdown(index=False,floatfmt=".4f"),
        "Seed repeats are retained in each phase and in the master table. The original protocol seed 42 determines the "
        "final rank. CPU inference timings are descriptive, with differences in batching and model adapters.",
        "## Discussion and limitations",
        "The minority class has limited support and small changes represent very few crashes. The reused Ethiopian "
        "test split is retrospective. The independent British evaluation uses a fixed, smaller shared-feature schema "
        "and distinct reporting conventions. Explanation scores describe model behavior and are sensitive to feature dependence.",
        "## Conclusion and future work",
        "The final checkpoint is determined by the frozen validation policy. A future independent cohort with the full "
        "input schema is needed for the deployed research configuration. Evaluate operating thresholds with appropriate reviewers.",
        "The application is a research demonstration and is unsuitable for emergency triage.",
        "## Architecture references",
        "[TabNet](https://arxiv.org/abs/1908.07442), [FT-Transformer and residual tabular networks](https://arxiv.org/abs/2106.11959), "
        "[TabTransformer](https://arxiv.org/abs/2012.06678), [SAINT](https://arxiv.org/abs/2106.01342), and "
        "[Department for Transport road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data).",
    ]
    if not study.run.smoke:
        sections.extend([
            "## Reproduction and deliverables",
            "See [execution commands](../PHASE4-11.md), [master results](../results/final/master_results.csv), "
            "[per-class results](../results/final/per_class_results.csv), [paired bootstrap](../results/final/paired_bootstrap.csv), "
            "[validation shortlist intervals](../results/final/shortlist_validation_bootstrap.csv), "
            "[seed variation](../results/final/seed_variation.csv) and [demo API](../backend/README.md).",
        ])
    text = "\n\n".join(sections) + "\n"
    report_path = study.run.path("final/final_experimental_report.md") if study.run.smoke else ROOT / "reports/final_experimental_report.md"
    atomic_bytes(report_path, text.encode())
    pdf(text, report_path.with_suffix(".pdf"))


def result_to_string(value):
    return f"{value:.4f}"

