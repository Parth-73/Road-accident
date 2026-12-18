"""Write the Phase 2 tables, figures and reproducible comparison report."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.common import CLASSES, LABELS, Run, read_json
from src.evaluate import PROBABILITY_COLUMNS
from src.visualization import COLORS, heatmap, plt, save
from src.phase2.experiment import rank

METRICS = ("macro_f1", "balanced_accuracy", "accuracy", "auroc", "macro_auprc", "macro_average_precision", "mcc")


def table(rows: list[dict]) -> pd.DataFrame:
    """Flatten validation, test or fold results for comparison and export."""
    flat = []
    for row in rows:
        result = {key: value for key, value in row.items() if key not in ("per_class", "weights", "parameters")}
        for details in row["per_class"]:
            slug = details["severity"].split()[0].lower()
            for metric in ("precision", "recall", "f1", "support"):
                result[f"{slug}_{metric}"] = details[metric]
            result[f"{slug}_undefined"] = details["undefined_metrics"]
        flat.append(result)
    return pd.DataFrame(flat)


def baseline_rows(phase) -> tuple[dict, dict] | None:
    """Read exact Phase 1 class-weighted XGBoost metrics for the same split."""
    if phase.run.smoke:
        return None
    previous = read_json(Run().path("results/metrics/all_experiments.json"))
    rows = {row["split"]: row for row in previous["results"]
            if row["model"] == "xgboost" and row["experiment"] == "class_weighted"}
    return rows["validation"], rows["test"]


def plot_comparisons(phase, screen: pd.DataFrame, validation: pd.DataFrame,
                     test: pd.DataFrame, baseline: tuple[dict, dict] | None) -> None:
    """Plot validation performance, the ratio sweep and the fatal trade-off."""
    path = lambda name: phase.run.path(f"figures/performance/{name}")
    performance = validation.set_index("key")[["macro_f1", "balanced_accuracy"]].sort_values("macro_f1")
    ax = performance.plot.barh(figsize=(11, 6), color=COLORS[:2])
    if baseline:
        ax.axvline(baseline[0]["macro_f1"], color=COLORS[2], linestyle="--", label="Phase 1 validation macro F1")
    ax.set(xlabel="Score", ylabel="", title="Finalist performance on validation")
    ax.legend(frameon=False)
    save(ax.figure, path("finalist_performance"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for ax, (model, group) in zip(axes, screen.groupby("model")):
        for strategy, rows in group.groupby("strategy"):
            rows = rows.sort_values("target_fatal")
            ax.plot(rows["target_fatal"] * 100, rows["macro_f1"], marker="o", label=strategy)
        if baseline:
            ax.axhline(baseline[0]["macro_f1"], color="grey", ls=":")
        ax.set(title=model, xlabel="Target fatal count (% of majority)")
    axes[0].set_ylabel("Validation macro F1")
    axes[1].legend(frameon=False)
    save(fig, path("augmentation_ratio_macro_f1"))
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for color, (strategy, group) in zip(COLORS, screen.groupby("strategy")):
        ax.scatter(group["fatal_recall"], group["fatal_precision"], label=strategy, color=color)
    if baseline:
        ax.scatter(baseline[0]["fatal_recall"], baseline[0]["fatal_precision"], color="black", marker="*", s=115,
               label="Phase 1 class-weighted XGBoost")
    ax.set(xlabel="Fatal recall", ylabel="Fatal precision", title="Fatal precision–recall trade-off on validation")
    ax.legend(frameon=False)
    save(fig, path("fatal_precision_recall_tradeoff"))
    class_perf = test.set_index("key")[["slight_f1", "serious_f1", "fatal_f1"]].iloc[::-1]
    if baseline:
        details = [row for row in read_json(Run().path("results/metrics/all_experiments.json"))["per_class"]
                   if row["split"] == "test" and row["model"] == "xgboost" and row["experiment"] == "class_weighted"]
        class_perf.loc["Phase 1 class-weighted XGBoost"] = [
            next(row["f1"] for row in details if row["severity"] == label) for label in CLASSES]
    class_perf.columns = CLASSES
    ax = class_perf.plot.barh(figsize=(11, 7), color=COLORS)
    ax.set(xlabel="F1", ylabel="", title="Held-out per-class performance")
    ax.legend(frameon=False)
    save(ax.figure, path("per_class_test_f1"))
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    fatal_column = PROBABILITY_COLUMNS[-1]
    if baseline:
        baseline_pred = pd.read_csv(Run().path("results/predictions/B5_class_weighted.csv"))
        p, r, _ = precision_recall_curve(baseline_pred["true_severity"] == CLASSES[-1], baseline_pred[fatal_column])
        ax.plot(r, p, "--", color="black", label="Phase 1 class-weighted XGBoost")
    for idx, key in enumerate(test["key"]):
        frame = pd.read_csv(phase.run.path(f"predictions/{key}.csv"))
        true = frame["true_severity"].map({label: code for code, label in enumerate(CLASSES)})
        predicted = frame["predicted_severity"].map({label: code for code, label in enumerate(CLASSES)})
        for normalization in (None, "true"):
            values = confusion_matrix(true, predicted, labels=LABELS, normalize=normalization)
            stem = f"{key}_confusion" + ("_normalized" if normalization else "")
            heatmap(pd.DataFrame(values, index=CLASSES, columns=CLASSES), key.replace("__", " · "),
                    path(stem), 0, 1 if normalization else max(1, values.max()), annotate=True,
                    percent=bool(normalization), xlabel="Predicted severity", ylabel="True severity")
        if idx < 3:
            precision, recall, _ = precision_recall_curve(true == 2, frame[fatal_column])
            ax.plot(recall, precision, label=key, color=COLORS[idx])
    ax.axhline(float(test.iloc[0]["fatal_support"]) / len(frame), color="gray", ls=":")
    ax.set(title="Fatal injury precision–recall on test", xlabel="Recall", ylabel="Precision")
    ax.legend(frameon=False, fontsize=8)
    save(fig, path("fatal_test_pr_curves"))


def report(phase) -> None:
    """Generate the signed analysis using measured validation, CV and test metrics."""
    screened = phase.checked_json("metrics/screening.json")
    chosen = phase.checked_json("metrics/frozen_selection.json")
    tested = phase.checked_json("metrics/test.json")
    folds = phase.checked_json("metrics/cross_validation.json")
    if not all((screened, chosen, tested, folds)):
        raise ValueError("Complete screening and final evaluation before generating the Phase 2 report")
    screen = table(sorted(screened["rows"], key=rank))
    validation = table(chosen["validation"])
    test = table(tested["rows"])
    cv = table(folds["rows"])
    score_columns = [*METRICS, "serious_precision", "serious_recall", "serious_f1",
                     "fatal_precision", "fatal_recall", "fatal_f1"]
    grouped = cv.groupby("key", sort=False)[score_columns].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{aggregate}" for metric, aggregate in grouped.columns]
    for name, frame in (("screening_results", screen), ("finalist_validation", validation),
                        ("finalist_test", test), ("cv_folds", cv), ("cv_summary", grouped.reset_index())):
        frame.to_csv(phase.run.path(f"metrics/{name}.csv"), index=False)
    baseline = baseline_rows(phase)
    plot_comparisons(phase, screen, validation, test, baseline)
    winner, heldout = validation.iloc[0], test.iloc[0]
    count = heldout["fatal_support"]
    columns = ["key", *score_columns]
    integrity = pd.read_csv(phase.run.path("quality/integrity.csv"))
    divergence = pd.read_csv(phase.run.path("quality/feature_distances.csv"))
    quality = integrity.groupby(["strategy", "ratio"], sort=False)[
        ["added_rows", "matches_real_profile", "duplicate_added_profile", "invalid_domain", "novel_joint_rows"]].sum()
    shift = divergence.groupby(["strategy", "ratio"], sort=False)["js_divergence_bits"].agg(["mean", "max"])
    summary = quality.join(shift.rename(columns={"mean": "mean_js_bits", "max": "max_js_bits"}))
    selected_row = grouped.loc[winner["key"]]
    synthetic = integrity.query("strategy == 'smotenc'")
    new_rows = int(synthetic["added_rows"].sum())
    matched = int(synthetic["matches_real_profile"].sum())
    invalid = int(synthetic["invalid_domain"].sum())
    novel = int(synthetic["novel_joint_rows"].sum())
    reference_sections = []
    validation_delta = ""
    test_delta = ""
    if baseline:
        baseline_table = pd.DataFrame([{"split": split, **{name: row[name] for name in
            (*(name for name in METRICS if name != "macro_auprc"), "fatal_recall", "fatal_precision")}} for split, row in zip(("validation", "test"), baseline)])
        reference = pd.DataFrame(read_json(Run().path("results/metrics/all_experiments.json"))["results"])
        same_family = []
        for stage, phase2_rows in (("validation", validation), ("test", test)):
            for _, row in phase2_rows.iterrows():
                comparable = reference.loc[(reference["split"] == stage) & (reference["model"] == row["model"])]
                original = comparable.set_index("experiment")["macro_f1"]
                same_family.append({"split": stage, "phase2_fit": row["key"], "phase2_macro_f1": row["macro_f1"],
                                    "phase1_same_model_standard": original["standard"],
                                    "phase1_same_model_weighted": original["class_weighted"]})
        family_table = pd.DataFrame(same_family)
        family_table.to_csv(phase.run.path("metrics/same_model_phase1_comparison.csv"), index=False)
        reference_sections = [
            "## Phase 1 comparison on the same rows",
            baseline_table.to_markdown(index=False, floatfmt=".4f"),
            "### Same-model comparisons",
            "The headline benchmark is class-weighted XGBoost. These same-family rows compare each finalist with both "
            "Phase 1 fits for its model to help separate the effects of model family and resampling.",
            family_table.to_markdown(index=False, floatfmt=".4f"),
        ]
        validation_delta = f" ({winner['macro_f1'] - baseline[0]['macro_f1']:+.4f} versus Phase 1)"
        test_delta = f" ({heldout['macro_f1'] - baseline[1]['macro_f1']:+.4f} versus Phase 1)"
    else:
        reference_sections = ["The smoke split is drawn solely from the Phase 1 training partition. "
                              "Phase 1 holdout metrics are comparable for the full run."]
    lines = [
        "# Phase 2 minority-class augmentation",
        f"{'Smoke' if phase.run.smoke else 'Full'} run · {len(screen)} screened fits · "
        f"{len(validation)} finalist fits · {phase.folds} folds per finalist.",
        "## Methodology",
        "Phase 2 reuses the Phase 1 split and leakage audit. Phase 1 model hyperparameters are retained in the full run. "
        "Random oversampling samples minority training rows with replacement. SMOTENC uses the audited raw predictors, "
        "canonicalizes categorical inputs, interpolates cyclic hour coordinates and the vehicle count, and restores "
        "observed count support, missingness and integer hours. Synthetic minutes and seconds are zero. "
        "Phase 1 recomputes daypart, cyclical time, weekday/weekend and ordered-category status from the reconstructed inputs. "
        "The Phase 1 imputer, encoder and scaler are fit on real training rows before transforming the augmented data.",
        "Requested counts are rounded up and clipped to at least the original count. Slight Injury stays unchanged. "
        "Class-weighted SMOTENC uses balanced weights computed after augmentation within each training partition. "
        "At full balance those weights are all one, so the combined strategy is equivalent to SMOTENC.",
        "XGBoost and CatBoost screen every configured pair using validation macro F1. The top distinct augmentation "
        "configurations are expanded to all five models, and test predictions are generated after validation rank is frozen. "
        "Every finalist runs independent training-only augmentation and preprocessing within each CV fold. "
        "The MLP uses an inner stratified 15% early-stopping partition inside the fold. Screening fits use one validation "
        "holdout. Macro AUPRC uses trapezoidal one-vs-rest integration. Macro average precision is also reported.",
        "## Synthetic data quality",
        "Diagnostics use real training records and added rows within each minority class. Jensen–Shannon divergence uses "
        "base 2. Wasserstein distances are in hours or vehicles and exclude missing values. "
        "Associations use bias-corrected Cramér’s V, with hour and vehicle count treated as discrete for this comparison. "
        "PCA and UMAP use a fixed sample and are fit on real training only. Duplicate profiles use audited, canonical "
        "categories and clock hour, so collisions can include distinct exact timestamps. A novel checked pair is a "
        "review flag that calls for domain interpretation. SMOTENC and its weighted variant share the same added rows.",
        f"Across the screened ratios, SMOTENC added {new_rows:,} rows. {matched:,} matched a real training "
        f"profile at hour resolution, {invalid:,} violated the observed domains, and {novel:,} had at least "
        "one previously unobserved pairing among the checked features.",
        summary.to_markdown(floatfmt=".4f"),
        "[Detailed feature distances](../quality/feature_distances.csv) · "
        "[Joint associations](../quality/associations.csv) · [Quality figures](../figures/quality/)",
        *reference_sections,
        "## Validation screening",
        screen[columns].to_markdown(index=False, floatfmt=".4f"),
        "## Finalist validation results in selection order",
        validation[columns].to_markdown(index=False, floatfmt=".4f"),
        "## Finalist held-out results in validation order",
        test[columns].to_markdown(index=False, floatfmt=".4f"),
        "## Cross-validation",
        grouped[["macro_f1_mean", "macro_f1_std", "balanced_accuracy_mean", "balanced_accuracy_std",
                 "fatal_f1_mean", "fatal_f1_std"]].to_markdown(floatfmt=".4f"),
        "## Findings and Phase 3 recommendation",
        f"Validation selected **{winner['key']}** with macro F1 **{winner['macro_f1']:.4f}**"
        f"{validation_delta}. Its CV macro F1 was "
        f"{selected_row['macro_f1_mean']:.4f} ± {selected_row['macro_f1_std']:.4f}. "
        f"Held-out macro F1 was **{heldout['macro_f1']:.4f}**"
        f"{test_delta}, "
        f"with {round(count * heldout['fatal_recall'])} of {count} fatal cases detected "
        f"and {heldout['fatal_precision']:.2%} fatal precision.",
        f"Use **{winner['model']} with {winner['strategy']} at the {winner['ratio']} ratio** as the Phase 3 "
        "Optuna starting configuration. Optimize macro F1 using training-only stratified CV, retain the Phase 1 "
        "reference, and track fatal precision and recall together.",
        "## Limitations",
        "The fatal class is small, the source comes from one city, and the Phase 1 test benchmark was already known. "
        "The frozen test results are descriptive comparisons on those same records. Synthetic rows can recreate "
        "observed profiles or alter dependencies between categories. Hour-level quality diagnostics miss minute-level "
        "effects and Wasserstein distance for hour uses a linear clock. UMAP and PCA support inspection of "
        "distribution overlap and require domain review for operational interpretation.",
    ]
    phase.run.path("reports/phase2_report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    phase.save_json("metrics/phase2_summary.json", {"winner": chosen["winner"], "baseline_validation": baseline[0] if baseline else None,
                    "baseline_test": baseline[1] if baseline else None, "finalists": len(validation), "screened": len(screen),
                    "generated_at": datetime.now(timezone.utc).isoformat()})

