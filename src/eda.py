"""Descriptive and statistical analysis of the original, unsplit dataset."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif

from src.common import CLASSES, TARGET, Run, read_json
from src.download_data import acquire
from src.feature_engineering import WEEKDAYS, canonical, clean_category, encode_target, parse_hour
from src.visualization import bars, heatmap, missing_heatmap, save, severity_by_category


def cramers_v(table: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V, returning NaN for degenerate tables."""
    n = table.to_numpy().sum()
    rows, columns = table.shape
    if n <= 1 or min(rows, columns) < 2:
        return float("nan")
    statistic = chi2_contingency(table, correction=False).statistic
    corrected = max(0, statistic / n - (rows - 1) * (columns - 1) / (n - 1))
    denominator = min(rows - 1 - (rows - 1)**2 / (n - 1), columns - 1 - (columns - 1)**2 / (n - 1))
    return float(np.sqrt(corrected / denominator)) if denominator > 0 else float("nan")


def statistical_tables(run: Run, numerical: pd.DataFrame, categorical: pd.DataFrame,
                       target: pd.Series, config: dict) -> pd.DataFrame:
    """Write correlations, category association tests and descriptive mutual information."""
    def destination(name: str):
        return run.path(f"results/metrics/eda/{name}.csv")

    def figure(name: str):
        return run.path(f"results/figures/eda/{name}")

    pearson = numerical.corr()
    ordered = pd.DataFrame({key: categorical[key].map({level: index for index, level in enumerate(levels)})
                            for key, levels in config["ordered"].items()})
    spearman = numerical.join(ordered).corr(method="spearman")
    for method, matrix in (("pearson", pearson), ("spearman", spearman)):
        matrix.to_csv(destination(method))
        heatmap(matrix, f"{method.title()} correlation", figure(method), -1, 1, "RdBu_r")
    cats = categorical.assign(**{TARGET: target})
    assoc = pd.DataFrame(np.eye(len(cats.columns)), index=cats.columns, columns=cats.columns)
    for left, right in combinations(cats, 2):
        assoc.loc[left, right] = assoc.loc[right, left] = cramers_v(pd.crosstab(cats[left], cats[right]))
    assoc.to_csv(destination("cramers_v"))
    heatmap(assoc, "Bias-corrected Cramér’s V", figure("cramers_v"), 0, 1)
    tests = []
    for name in categorical:
        table = pd.crosstab(categorical[name], target)
        result = chi2_contingency(table, correction=False)
        tests.append({"feature": name, "chi_square": result.statistic, "p_value": result.pvalue,
                      "degrees_of_freedom": result.dof,
                      "expected_cells_below_5_pct": float(100 * (result.expected_freq < 5).mean())})
    pd.DataFrame(tests).sort_values("p_value").to_csv(destination("chi_square"), index=False)

    discrete = categorical.apply(lambda values: pd.factorize(values)[0]).join(numerical)
    # Source count and clock-hour features are discrete; -1 is a missing sentinel for this EDA only.
    scores = mutual_info_classif(discrete.fillna(-1), target, discrete_features=True, random_state=config["seed"])
    relevance = pd.Series(scores, index=discrete.columns, name="mutual_information_nats").sort_values()
    relevance.to_csv(destination("mutual_information"), index_label="feature")
    bars(relevance, "Mutual information with accident severity", "Mutual information (nats)",
         figure("mutual_information"), horizontal=True)
    return relevance.sort_values(ascending=False)


def analyze(run: Run) -> None:
    """Profile the source dataset and export EDA tables, figures and summary."""
    raw = acquire(run)
    metadata = read_json(run.path("reports/dataset_metadata.json"))
    config = run.config("preprocessing")
    names = encode_target(raw[TARGET]).map(dict(enumerate(CLASSES)))
    hourly = parse_hour(raw["Time"])
    numerical = raw.select_dtypes(include="number").assign(hour=hourly)
    categorical = raw.drop(columns=[TARGET, "Time", *raw.select_dtypes(include="number").columns]).apply(
        lambda column: clean_category(column, config["placeholders"])).fillna("<missing>")
    counts = []
    for name, column in categorical.items():
        for label, count in column.value_counts().items():
            counts.append({"feature": name, "category": label, "count": count, "fraction": count / len(raw)})
    metric_path = lambda name: run.path(f"results/metrics/eda/{name}.csv")
    figure = lambda name: run.path(f"results/figures/eda/{name}")
    pd.DataFrame(counts).to_csv(metric_path("categorical_distributions"), index=False)
    numerical.describe().T.to_csv(metric_path("numerical_summary"))
    target_counts = names.value_counts().reindex(CLASSES)
    target_counts.to_csv(metric_path("target_distribution"), index_label="severity")
    bars(target_counts, "Accident severity distribution", "Accidents", figure("target_distribution"))
    flags = raw.isna() | raw.apply(lambda values: canonical(values).isin(config["placeholders"]))
    bars(flags.mean().mul(100).sort_values(), "Missing values and placeholders", "Percentage of rows",
         figure("missing_pct"), horizontal=True)
    missing_heatmap(flags, figure("missing_heatmap"))
    bars(hourly.value_counts().reindex(range(24), fill_value=0), "Accidents by hour of day", "Accidents", figure("hour"))
    bars(categorical["Day_of_week"].value_counts().reindex(WEEKDAYS, fill_value=0),
         "Accidents by day of week", "Accidents", figure("weekday"))
    for name, values in numerical.items():
        bars(values.value_counts().sort_index(), f"Distribution of {name.replace('_', ' ')}",
             "Accidents", figure(f"numeric_{name}"))
    for name, values in categorical.items():
        bars(values.value_counts().sort_values(), f"Distribution of {name.replace('_', ' ')}",
             "Accidents", figure(f"category_{name}"), horizontal=True)
    for name in ("Weather_conditions", "Light_conditions", "Type_of_vehicle", "Age_band_of_driver",
                 "Road_surface_conditions"):
        severity_by_category(pd.crosstab(categorical[name], names), f"Severity by {name.replace('_', ' ').lower()}",
                             figure(f"severity_{name}"))
    scores = statistical_tables(run, numerical, categorical, names, config)
    report = [
        "# Addis Ababa road accident dataset",
        f"{metadata['rows']:,} records and {metadata['columns']} columns from manually recorded 2017–2020 "
        f"Addis Ababa sub-city police data. {metadata['duplicate_records']} exact duplicate rows.",
        f"Distribution: {', '.join(f'{name} {count:,}' for name, count in metadata['target_distribution'].items())}. "
        f"Majority/minority ratio: {metadata['majority_to_minority_ratio']:.2f}:1. "
        "The raw label ‘Fatal injury’ is standardized to ‘Fatal Injury’.",
        f"SHA-256: `{metadata['sha256']}`. {metadata['license']}. "
        f"[GitHub source]({metadata['source']}) · [Original publication by Tarikwa Tesfa Bedane]({metadata['publication']}).",
        "## Quality and column inventory",
        pd.DataFrame(metadata["features"])[["feature", "dtype", "unique_count", "missing", "missing_pct",
                                             "placeholder_count", "explicit_unknown_count"]].to_markdown(index=False),
        "## Descriptive associations",
        f"Highest full-source mutual information features (nats): "
        f"{', '.join(f'{name} {score:.4f}' for name, score in scores.head(5).items())}. "
        "This analysis includes fields later excluded by the leakage audit. Chi-square output includes the fraction "
        "of expected cells below five because sparse cells limit asymptotic interpretation. "
        "Pearson uses recorded counts and clock hour; Spearman additionally includes ordered bands and omits "
        "unranked categories pairwise. Source-wide statistics are descriptive and never used for model selection.",
        "[Data dictionary](data_dictionary.csv) · [EDA tables](../results/metrics/eda/) · [EDA plots](../results/figures/eda/)",
    ]
    run.path("reports/dataset_summary.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")

