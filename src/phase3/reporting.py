"""Summarize training-only optimization and the locked model's performance."""
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.common import CLASSES, Run, read_json
from src.phase2.experiment import Phase2Run
from src.visualization import COLORS, heatmap, plt, save

DISPLAY = {"macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
           "auroc": "Macro AUROC", "macro_auprc": "Macro AUPRC", "macro_average_precision": "Macro average precision",
           "mcc": "MCC", "fatal_precision": "Fatal precision", "fatal_recall": "Fatal recall", "fatal_f1": "Fatal F1"}


def comparisons(settings, current: list[dict]) -> pd.DataFrame:
    """Compare the locked model with prior fits on the same full holdouts."""
    sources = [("Phase 3 selected LightGBM", current)]
    if not settings.run.smoke:
        phase1 = read_json(Run().path("results/metrics/all_experiments.json"))
        baseline = [row for row in phase1["results"] if row["model"] == "xgboost" and row["experiment"] == "class_weighted"]
        phase2 = Phase2Run()
        frozen = read_json(phase2.path("metrics/frozen_selection.json"))
        previous = [dict(row, split=split) for split, rows in (
            ("validation", frozen["validation"]), ("test", read_json(phase2.path("metrics/test.json"))["rows"])
        ) for row in rows if row["key"] == frozen["winner"]]
        sources = [("Phase 1 weighted XGBoost", baseline), ("Phase 2 LightGBM with Strong oversampling", previous), *sources]
    return pd.DataFrame([{"model": name, "split": row["split"],
                          **{metric: row.get(metric) for metric in DISPLAY}}
                         for name, rows in sources for row in rows])


def plots(settings, trials: pd.DataFrame, evaluation: pd.DataFrame, selection: dict) -> None:
    """Write tuning history and holdout diagnostics as PNG and PDF."""
    directory = "figures"
    complete = trials.loc[trials["state"] == "COMPLETE"].sort_values("trial")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.scatter(complete["trial"], complete["macro_f1_mean"], color=COLORS[0], label="Trial CV mean")
    ax.step(complete["trial"], complete["macro_f1_mean"].cummax(), where="post",
            color=COLORS[1], label="Best so far")
    ax.axhline(selection["anchor_cv_macro_f1"], color="grey", ls="--", label="Phase 2 parameters")
    ax.set(xlabel="Optuna trial", ylabel="Mean CV macro F1", title="Training-only optimization history")
    ax.legend(frameon=False)
    save(fig, settings.run.path(f"{directory}/optimization_history"))
    for split in ("validation", "test"):
        frame = pd.read_csv(settings.run.path(f"predictions/{split}.csv"))
        for normalized in (False, True):
            matrix = confusion_matrix(frame["true_severity"], frame["predicted_severity"],
                                      labels=CLASSES, normalize="true" if normalized else None)
            stem = f"{directory}/{split}_confusion" + ("_normalized" if normalized else "")
            heatmap(pd.DataFrame(matrix, index=CLASSES, columns=CLASSES),
                    f"Phase 3 {split} confusion matrix", settings.run.path(stem), 0,
                    1 if normalized else max(1, matrix.max()), annotate=True, percent=normalized,
                    xlabel="Predicted severity", ylabel="True severity")
    test = evaluation.loc[evaluation["split"] == "test"].set_index("model")
    ax = test[["macro_f1", "balanced_accuracy", "fatal_precision", "fatal_recall"]].rename(
        columns=DISPLAY).plot.barh(figsize=(10, 5), color=[*COLORS, "#34486E"])
    ax.set(title="Held-out performance across phases", xlabel="Score", ylabel="")
    ax.legend(frameon=False)
    save(ax.figure, settings.run.path(f"{directory}/test_comparison"))


def report(settings) -> None:
    """Generate the Phase 3 record without changing the frozen trial."""
    locked = settings.load_json("metrics/frozen_selection.json")
    measured = settings.load_json("metrics/evaluation.json")
    if measured["trial"] != locked["trial"]:
        raise ValueError("Evaluation does not match the frozen trial")
    results = measured["results"]
    comparison = comparisons(settings, results)
    comparison.to_csv(settings.run.path("metrics/comparison.csv"), index=False)
    details = pd.DataFrame([{"split": row["split"], **part} for row in results for part in row["per_class"]])
    details.to_csv(settings.run.path("metrics/per_class.csv"), index=False)
    trials = pd.read_csv(settings.run.path("metrics/trials.csv"))
    plots(settings, trials, comparison, locked)

    validation, test = results
    fatal = test["per_class"][-1]
    precision_note = f"{fatal['precision']:.2%} fatal precision"
    if fatal["predicted_count"] == 0:
        precision_note = "zero fatal predictions and undefined fatal precision"
    delta = ""
    recommendation = []
    if not settings.run.smoke:
        old = comparison.loc[(comparison["split"] == "test") &
                             (comparison["model"] == "Phase 1 weighted XGBoost")].iloc[0]
        delta = (f" Compared with Phase 1 weighted XGBoost, test macro F1 changed by "
                 f"{test['macro_f1'] - old['macro_f1']:+.4f} and fatal recall changed by "
                 f"{100 * (test['fatal_recall'] - old['fatal_recall']):+.2f} percentage points.")
        selected_comparison = comparison.loc[comparison["split"] == "test"].sort_values(
            ["macro_f1", "fatal_recall"], ascending=False).iloc[0]
        prior = comparison.loc[(comparison["split"] == "test") &
                               (comparison["model"] == "Phase 2 LightGBM with Strong oversampling")].iloc[0]
        recommendation = [
            "## Benchmark decision",
            f"Relative to the Phase 2 LightGBM on the same test rows, tuning changed macro F1 by "
            f"{test['macro_f1'] - prior['macro_f1']:+.4f} and fatal recall by "
            f"{100 * (test['fatal_recall'] - prior['fatal_recall']):+.2f} percentage points. "
            f"Keep **{selected_comparison['model']}** as the benchmark based on held-out macro F1. "
            "Assess any later threshold changes on development data or a new holdout.",
        ]
    sections = [
        "# Phase 3 LightGBM hyperparameter optimization",
        f"{'Smoke' if settings.run.smoke else 'Full'} run with {locked['completed_trials']} complete trials "
        f"and {settings.folds} stratified folds per trial.",
        "## Protocol",
        "The model and Strong random oversampling come from the Phase 2 validation selection. "
        "The original training rows supply every Optuna objective fold. Each fold fits its own Phase 1 "
        "preprocessor on real training rows and oversamples only those rows. All trials share these "
        "seeded fold assignments, transforms and resampling inputs. Trial zero measures the Phase 2 parameters "
        "on the same folds. Results use mean per-fold macro F1 with trial order breaking ties. "
        "The chosen trial is written before either holdout is scored. The final refit uses the original "
        "training partition and the same augmentation policy. The smoke run draws all partitions from "
        "the original training split and uses shorter LightGBM fits.",
        "## Frozen configuration",
        f"Trial {locked['trial']} achieved mean CV macro F1 **{locked['cv_macro_f1']:.4f}** "
        f"with fold standard deviation **{locked['cv_macro_f1_std']:.4f}**. "
        f"The Phase 2 parameter anchor achieved **{locked['anchor_cv_macro_f1']:.4f}**.",
        pd.Series(locked["parameters"], name="Value").rename_axis("Parameter").to_frame().to_markdown(),
        "## Measured performance",
        comparison.rename(columns=DISPLAY).to_markdown(index=False, floatfmt=".4f"),
        details.to_markdown(index=False, floatfmt=".4f"),
        f"Test macro F1 was **{test['macro_f1']:.4f}**, following validation macro F1 of "
        f"**{validation['macro_f1']:.4f}**. The model detected "
        f"{round(fatal['recall'] * fatal['support'])} of {fatal['support']} fatal cases, with {precision_note}." + delta,
        *recommendation,
        "## Interpretation",
        "The optimized CV mean is a selection score. The held-out comparisons reuse the existing Phase 1 "
        "test set and contain few fatal cases. Geographic or temporal generalization needs separate data. "
        "Probability thresholds and resampling ratios were fixed during this optimization.",
        "[Trials](../metrics/trials.csv) | [Fold metrics](../metrics/trial_folds.json) | "
        "[Frozen selection](../metrics/frozen_selection.json) | [Figures](../figures/)",
    ]
    settings.run.path("reports/phase3_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")

