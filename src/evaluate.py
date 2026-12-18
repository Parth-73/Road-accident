"""Evaluate fitted baselines on frozen validation and test records."""
from importlib.metadata import version
import logging
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.preprocessing import label_binarize
from threadpoolctl import threadpool_limits

from src.common import CLASSES, LABELS, Run, read_json, write_json
from src.preprocessing import load_splits
from src.train import EXPERIMENTS, model_input, model_path, training_signature
from src.visualization import COLORS, compare, heatmap, plt, save

PROBABILITY_COLUMNS = [f"probability_{name.lower().replace(' ', '_')}" for name in CLASSES]


def align_probabilities(probabilities: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Reorder estimator outputs by the fixed severity IDs and validate the result."""
    order = np.asarray(classes)
    probs = np.asarray(probabilities, dtype=float)
    if (order.ndim != 1 or not np.issubdtype(order.dtype, np.integer)
            or set(order) != set(LABELS) or len(order) != len(LABELS)):
        raise ValueError(f"Invalid probability class order: {classes}")
    if probs.ndim != 2 or probs.shape[1] != len(order):
        raise ValueError("Probability columns do not match estimator classes")
    probs = probs[:, [int(np.flatnonzero(order == label)[0]) for label in LABELS]]
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Invalid probability values or row sums")
    return probs / probs.sum(axis=1, keepdims=True)


def score(y: np.ndarray, pred: np.ndarray, probabilities: np.ndarray) -> tuple[dict, list[dict]]:
    """Compute aggregate and class-level metrics with explicit undefined flags."""
    precision, recall, f1, support = metrics.precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0)
    predicted_counts = np.array([np.count_nonzero(pred == label) for label in LABELS])
    undefined = []
    details = []
    for label, name in enumerate(CLASSES):
        class_undefined = []
        if predicted_counts[label] == 0:
            class_undefined.append("precision")
        if support[label] == 0:
            class_undefined.append("recall")
        if support[label] + predicted_counts[label] == 0:
            class_undefined.append("f1")
        if class_undefined:
            undefined.extend(f"{name} {metric}" for metric in class_undefined)
        details.append({"severity": name, "precision": float(precision[label]),
                        "recall": float(recall[label]), "f1": float(f1[label]),
                        "support": int(support[label]), "predicted_count": int(predicted_counts[label]),
                        "undefined_metrics": ", ".join(class_undefined)})
    complete = (support > 0).all()
    if not complete:
        undefined.extend(["AUROC", "macro_average_precision"])
    if len(np.unique(y)) < 2 or len(np.unique(pred)) < 2:
        undefined.append("MCC (zero denominator)")
    overall = {
        "accuracy": metrics.accuracy_score(y, pred),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, pred),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "mcc": float(metrics.matthews_corrcoef(y, pred)),
        "auroc": float(metrics.roc_auc_score(y, probabilities, multi_class="ovr", average="macro",
                                             labels=LABELS)) if complete else None,
        "macro_average_precision": float(metrics.average_precision_score(label_binarize(y, classes=LABELS),
                                                                         probabilities, average="macro"))
        if complete else None,
        "log_loss": float(metrics.log_loss(y, probabilities, labels=LABELS)),
        "fatal_precision": float(precision[-1]), "fatal_recall": float(recall[-1]), "fatal_f1": float(f1[-1]),
        "undefined_metrics": ", ".join(undefined),
    }
    return overall, details


def plot_predictions(run: Run, key: str, y: np.ndarray, predictions: np.ndarray, probs: np.ndarray) -> None:
    """Draw test confusion matrices and one-vs-rest curves."""
    folder = "results/figures/baselines"
    for norm, suffix in ((None, "confusion"), ("true", "confusion_normalized")):
        cm = metrics.confusion_matrix(y, predictions, labels=LABELS, normalize=norm)
        stem = run.path(f"{folder}/{key}_{suffix}")
        heatmap(pd.DataFrame(cm, columns=CLASSES, index=CLASSES),
                f"{key} · Test confusion matrix",
                stem, 0, 1 if norm else max(1, cm.max()), annotate=True, percent=bool(norm),
                xlabel="Predicted severity", ylabel="True severity")
    for mode in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(6.6, 5), layout="constrained")
        for label, (name, color) in enumerate(zip(CLASSES, COLORS)):
            actual = y == label
            if actual.all() or not actual.any():
                continue
            if mode == "roc":
                x, values, _ = metrics.roc_curve(actual, probs[:, label])
                statistic = f"AUC {metrics.auc(x, values):.3f}"
            else:
                values, x, _ = metrics.precision_recall_curve(actual, probs[:, label])
                statistic = f"AP {metrics.average_precision_score(actual, probs[:, label]):.3f}"
                ax.axhline(actual.mean(), color=color, ls=":", alpha=.5)
            ax.plot(x, values, color=color, label=f"{name} · {statistic}")
        if mode == "roc":
            ax.plot([0, 1], [0, 1], ls=":", color="gray")
        xlabel, ylabel = ("False positive rate", "True positive rate") if mode == "roc" else ("Recall", "Precision")
        ax.set(title=f"{key} · Test {mode.upper()} (one-vs-rest)", xlabel=xlabel, ylabel=ylabel,
               xlim=(0, 1.01), ylim=(0, 1.04))
        ax.legend(frameon=False, loc="best")
        save(fig, run.path(f"{folder}/{key}_{mode}"))


def score_split(run: Run, key: str, name: str, split: str, bundle: dict,
                frame: pd.DataFrame, target: np.ndarray) -> tuple[dict, list]:
    """Measure end-to-end inference and save aligned per-row test probabilities."""
    model = bundle["model"]
    start = perf_counter()
    transformed = model_input(name, bundle["preprocessor"].transform(frame))
    if name == "mlp":
        probabilities = model.predict_proba(transformed)
        predicted = model.classes_[probabilities.argmax(axis=1)]
    else:
        predicted = np.asarray(model.predict(transformed)).ravel()
        probabilities = model.predict_proba(transformed)
    seconds = perf_counter() - start
    probabilities = align_probabilities(probabilities, model.classes_)
    aggregate, details = score(target, predicted, probabilities)
    aggregate["inference_seconds"] = seconds
    if split == "test":
        output = pd.DataFrame(probabilities, columns=PROBABILITY_COLUMNS, index=frame.index)
        output.insert(0, "predicted_severity", [CLASSES[label] for label in predicted])
        output.insert(0, "true_severity", [CLASSES[label] for label in target])
        output.to_csv(run.path(f"results/predictions/{key}.csv"), index_label="raw_row_index")
        plot_predictions(run, key, target, predicted, probabilities)
    return aggregate, details


def plot_history(run: Run, key: str, history: list, best_epoch: int) -> None:
    """Save learning curves and the selected epoch."""
    frame = pd.DataFrame(history).set_index("epoch")
    frame.to_csv(run.path(f"results/metrics/{key}_history.csv"))
    for metric, label in (("loss", "Cross-entropy loss"), ("macro_f1", "Macro F1")):
        columns = [f"train_{metric}", f"validation_{metric}"]
        ax = frame[columns].rename(columns=dict(zip(columns, ("Train", "Validation")))).plot(
            color=COLORS[:2], figsize=(7, 4))
        ax.axvline(best_epoch, color="grey", ls=":", label=f"Selected epoch {best_epoch}")
        ax.set(title=f"{key} · {label}", ylabel=label, xlabel="Epoch")
        ax.legend(frameon=False)
        save(ax.figure, run.path(f"results/figures/baselines/{key}_{metric}"))


def evaluate(run: Run) -> None:
    """Summarize available fits with validation-first ranking and separate test outputs."""
    x, y, rows, signature = load_splits(run)
    config = run.config("baselines")
    aggregates, per_class, fit_details, crossval = [], [], [], []
    missing = []
    with threadpool_limits(limits=config["threads"]):
        for name, spec in config["models"].items():
            for experiment in EXPERIMENTS:
                if name == "dummy" and experiment == "class_weighted":
                    continue
                file = model_path(run, name, experiment)
                key = f"{spec['id']}_{experiment}"
                if not file.exists():
                    missing.append(key)
                    continue
                bundle = joblib.load(file)
                if (bundle["split_signature"], bundle["training_signature"]) != (signature, training_signature(config)):
                    raise ValueError(f"Stale artifact {file.name}. Retrain under the current split and settings.")
                logging.info("Evaluating %s", key)
                metadata = {"id": spec["id"], "model": name, "experiment": experiment}
                for split in ("validation", "test"):
                    indices = rows[split]
                    aggregate, details = score_split(run, key, name, split, bundle,
                                                     x.loc[indices], y.loc[indices].to_numpy())
                    identifiers = {**metadata, "split": split}
                    aggregates.append({**identifiers, **aggregate, "training_seconds": bundle["training_seconds"]})
                    per_class.extend({**identifiers, **row} for row in details)
                cv = bundle["cv"]
                crossval.append({**metadata, **cv})
                model = bundle["model"]
                fit_details.append({**metadata, "parameters": bundle["parameters"], "weights": bundle["weights"],
                                    "device": getattr(model, "training_device", "cpu")})
                if name == "mlp":
                    plot_history(run, key, model.history, model.best_epoch)
    if not aggregates:
        raise ValueError("No trained models found. Run the train stage first.")
    metrics_dir = "results/metrics"
    summary = pd.DataFrame(aggregates)
    classes = pd.DataFrame(per_class)
    for experiment, output in zip(EXPERIMENTS, ("baseline_results", "class_weighted_results")):
        summary.loc[summary["experiment"] == experiment].to_csv(run.path(f"{metrics_dir}/{output}.csv"), index=False)
    classes.to_csv(run.path(f"{metrics_dir}/per_class_metrics.csv"), index=False)
    pd.DataFrame(crossval).drop(columns="fold_scores", errors="ignore").to_csv(
        run.path(f"{metrics_dir}/cross_validation_results.csv"), index=False)
    summary[["id", "model", "experiment", "split", "training_seconds", "inference_seconds"]].to_csv(
        run.path(f"{metrics_dir}/training_time.csv"), index=False)
    validation = summary.query("split == 'validation'")
    for metric, title in (("accuracy", "Validation accuracy"), ("macro_f1", "Validation macro F1"),
                          ("balanced_accuracy", "Validation balanced accuracy"), ("fatal_recall", "Validation fatal injury recall"),
                          ("training_seconds", "Training time (seconds)")):
        compare(validation, metric, title, run)
    paired = validation.pivot(index="id", columns="experiment", values="macro_f1")
    if set(EXPERIMENTS).issubset(paired.columns):
        difference = (paired["class_weighted"] - paired["standard"]).dropna()
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        difference.plot.bar(ax=ax, color=[COLORS[0] if delta >= 0 else COLORS[2] for delta in difference], rot=0)
        ax.axhline(0, linewidth=1, color="grey")
        ax.set(title="Change in validation macro F1 with class weighting",
               xlabel="Model ID", ylabel="Weighted minus standard macro F1")
        save(fig, run.path("results/figures/baselines/weighting_macro_f1_change"))
    for name in CLASSES:
        view = classes.loc[(classes["split"] == "validation") & (classes["severity"] == name)].copy()
        column = f"f1_{name.lower().replace(' ', '_')}"
        compare(view.rename(columns={"f1": column}), column, f"Validation F1 · {name}", run)
    packages = ("scikit-learn", "numpy", "pandas", "torch", "xgboost", "lightgbm", "catboost")
    write_json(run.path(f"{metrics_dir}/all_experiments.json"), {
        "smoke_test": run.smoke, "results": aggregates, "per_class": per_class, "cross_validation": crossval,
        "fits": fit_details, "missing_models": missing,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{package: version(package) for package in packages}},
    })


def report(run: Run) -> None:
    """Generate a report using the measured results and the recorded data audit."""
    payload = read_json(run.path("results/metrics/all_experiments.json"))
    frame = pd.DataFrame(payload["results"])
    details = pd.DataFrame(payload["per_class"])
    metadata = read_json(run.path("reports/dataset_metadata.json"))
    audit = pd.read_csv(run.path("reports/feature_leakage_audit.csv"))
    splits = read_json(run.path("data/splits/statistics.json"))
    validation = frame.query("split == 'validation'").sort_values(
        ["macro_f1", "balanced_accuracy", "fatal_recall", "id", "experiment"],
        ascending=[False, False, False, True, True])
    test = frame.query("split == 'test'").set_index(["id", "experiment"]).loc[
        list(zip(validation["id"], validation["experiment"]))].reset_index()
    winner, heldout = validation.iloc[0], test.iloc[0]
    standard = validation.query("experiment == 'standard'").set_index("id")
    weighted = validation.query("experiment == 'class_weighted'").set_index("id")
    change = weighted[["macro_f1", "balanced_accuracy", "fatal_recall"]].subtract(
        standard.loc[weighted.index, ["macro_f1", "balanced_accuracy", "fatal_recall"]])
    cv = pd.DataFrame(payload["cross_validation"]).drop(columns=["fold_scores"], errors="ignore").fillna("")
    omitted = ", ".join(payload["missing_models"])
    run_description = "Smoke run with reduced fits and two-fold CV." if run.smoke else "Full run with five-fold conventional-model CV."
    dataset_rows = pd.DataFrame({split: values["class_counts"] for split, values in splits.items()})
    lines = [
        "# Phase 1 baseline report",
        run_description,
        "## Problem statement",
        "Predict slight, serious or fatal injury severity using inputs reasonably available at an initial crash assessment.",
        "## Dataset and exploratory analysis",
        f"The verified Addis Ababa RTA dataset has {metadata['rows']:,} records, {metadata['columns']} columns and "
        f"a {metadata['majority_to_minority_ratio']:.2f}:1 majority/minority ratio. "
        "[Dataset summary with EDA, source and license](dataset_summary.md).",
        "## Data quality",
        f"The source contained {metadata['duplicate_records']} exact duplicates. Missing entries, placeholders, "
        "case variants and reported unknowns are profiled in the [data dictionary](data_dictionary.csv).",
        "## Feature availability and leakage",
        audit.query("decision == 'Exclude'")[["feature", "reason"]].to_markdown(index=False),
        "## Preprocessing and feature engineering",
        "Each fit and CV fold learns its own preprocessing from its training partition. "
        "Predictors include hour, daypart, weekend and cyclical clock features. "
        "[Preprocessing decisions and split statistics](preprocessing_report.md).",
        "## Splits and class imbalance",
        dataset_rows.to_markdown(),
        "Class-weighted fits recompute balanced weights on each training partition. "
        "B0 uses the most-frequent strategy as an unweighted reference. "
        "B8 uses weighted cross-entropy for its weighted setting and validation macro F1 for early stopping.",
        "## Model configurations and experimental settings",
        pd.DataFrame(payload["fits"]).to_markdown(index=False),
        "CV uses shuffled stratification within training only. SVM CV uses its class decision function "
        "with probability calibration disabled since fold metrics use class predictions. "
        "Final SVM fits enable probability calibration. MLP uses fixed validation early stopping in place of CV.",
        cv.to_markdown(index=False, floatfmt=".4f"),
        "## Validation comparison and model selection",
        validation.drop(columns="split").fillna("undefined").to_markdown(index=False, floatfmt=".4f"),
        "## Held-out comparison in validation rank order",
        test.drop(columns="split").fillna("undefined").to_markdown(index=False, floatfmt=".4f"),
        "## Test class-wise performance",
        details.query("split == 'test'").drop(columns="split").to_markdown(index=False, floatfmt=".4f"),
        "Undefined class precision, recall and F1 use zero for aggregation and carry explicit flags. "
        "MCC with zero denominator is recorded as zero and flagged. Probability ranking metrics with absent classes are undefined. "
        "Balanced accuracy and macro recall coincide when all classes are observed.",
        "## Key findings",
        f"Validation selected {winner['id']} {winner['model']} ({winner['experiment']}) with macro F1 "
        f"{winner['macro_f1']:.4f}. Its held-out macro F1 was {heldout['macro_f1']:.4f}, balanced accuracy "
        f"{heldout['balanced_accuracy']:.4f}, and fatal injury recall {heldout['fatal_recall']:.4f}. "
        "Ties are resolved by balanced accuracy, then fatal recall, then stable model/experiment order.",
        "Paired validation changes from standard to weighted:",
        change.to_markdown(floatfmt="+.4f") if not change.empty else "No completed weighted pairs.",
        "## Limitations and future evaluation",
        "A single-city retrospective dataset and limited fatal examples constrain transferability and precision. "
        "Availability of driver interview and collision details is assumed at first assessment when obtainable. "
        "Calendar dates and unique incident identifiers are absent, limiting temporal and incident-level validation. "
        "Future work can test geographic and temporal generalization and evaluate probability calibration.",
        "Runtime is hardware-dependent. CUDA training uses seeded PyTorch and requests deterministic algorithms "
        "with warnings for unsupported operations. Saved MLP inference runs on CPU. GPU and CPU results can vary.",
        *([f"Missing fits: {omitted}."] if omitted else []),
        "## Software",
        ", ".join(f"{package} {value}" for package, value in payload["environment"].items()),
    ]
    run.path("reports/baseline_report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")

