"""Compare added minority rows with the original training minority rows."""
from itertools import combinations
import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA

from src.common import CLASSES
from src.eda import cramers_v
from src.preprocessing import make_preprocessor
from src.visualization import COLORS, heatmap, plt, save
from src.phase2.augmentation import COUNT, MISSING, primitive_features

NUMERICAL = ("hour", COUNT)
JOINT_CHECKS = (
    ("Weather_conditions", "Road_surface_conditions"),
    ("Light_conditions", "hour"),
    ("Age_band_of_driver", "Driving_experience"),
    ("Type_of_vehicle", "Owner_of_vehicle"),
)


def domain_violations(real: pd.DataFrame, generated: pd.DataFrame,
                      observed: pd.DataFrame, added: pd.DataFrame) -> pd.Series:
    """Identify novel categories, invalid raw numerics and unobserved count values."""
    invalid = pd.Series(False, index=generated.index)
    for name in generated:
        if name not in NUMERICAL:
            invalid |= ~generated[name].isin(real[name].unique())
    for name, raw in (("hour", "Time"), (COUNT, COUNT)):
        invalid |= (added[raw].notna() & generated[name].isna())
    invalid |= generated[COUNT].notna() & ~generated[COUNT].isin(observed[COUNT].dropna().unique())
    return invalid


def feature_quality(real: pd.DataFrame, added: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Measure per-feature distribution shift and retain the underlying frequencies."""
    statistics, distributions = [], []
    for name in real:
        a, b = real[name], added[name]
        real_share = a.fillna(MISSING).value_counts(normalize=True)
        new_share = b.fillna(MISSING).value_counts(normalize=True)
        support = real_share.index.union(new_share.index, sort=False)
        p = real_share.reindex(support, fill_value=0)
        q = new_share.reindex(support, fill_value=0)
        numeric = name in NUMERICAL
        distance = float(wasserstein_distance(a.dropna(), b.dropna())) if numeric and a.notna().any() and b.notna().any() else None
        statistics.append({
            "feature": name, "kind": "numeric" if numeric else "categorical",
            "js_divergence_bits": float(jensenshannon(p, q, base=2)**2),
            "wasserstein": distance, "real_missing_share": float(p.get(MISSING, 0)),
            "added_missing_share": float(q.get(MISSING, 0)),
            "real_median": float(a.median()) if numeric and a.notna().any() else None,
            "added_median": float(b.median()) if numeric and b.notna().any() else None,
        })
        distributions.extend({"feature": name, "value": str(value), "real_share": float(p[value]),
                              "added_share": float(q[value])} for value in support)
    return statistics, distributions


def associations(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Measure change in bias-corrected Cramér's V across discrete predictors."""
    a = a.fillna(MISSING)
    b = b.fillna(MISSING)
    pairs = []
    for left, right in combinations(a, 2):
        before = cramers_v(pd.crosstab(a[left], a[right]))
        after = cramers_v(pd.crosstab(b[left], b[right]))
        pairs.append({"left": left, "right": right, "real_cramers_v": before,
                      "added_cramers_v": after, "absolute_change": abs(after - before)})
    return pd.DataFrame(pairs)


def integrity(real_all: pd.DataFrame, real: pd.DataFrame, added: pd.DataFrame,
              domain: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Flag duplicate profiles and previously unseen joint profiles."""
    real_all, real, added = [frame.fillna(MISSING) for frame in (real_all, real, added)]
    actual_profiles = pd.MultiIndex.from_frame(real_all)
    hits = pd.MultiIndex.from_frame(added).isin(actual_profiles)
    output = pd.DataFrame({"matches_real_profile": hits, "duplicate_added_profile": added.duplicated(),
                           "invalid_domain": domain.to_numpy()}, index=added.index)
    for left, right in JOINT_CHECKS:
        source = pd.MultiIndex.from_frame(real[[left, right]])
        output[f"novel_{left}__{right}"] = ~pd.MultiIndex.from_frame(added[[left, right]]).isin(source)
    summary = {name: int(value) for name, value in output.sum().items()}
    summary["novel_joint_rows"] = int(output.filter(like="novel_").any(axis=1).sum())
    return summary, output


def distributions_figure(frame: pd.DataFrame, label: str, path) -> None:
    """Show counts, clock hours and representative category frequencies."""
    features = [*NUMERICAL, "Weather_conditions", "Age_band_of_driver",
                "Type_of_collision", "Light_conditions"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    for ax, name in zip(axes.flat, features):
        values = frame.loc[frame["feature"] == name].copy()
        if name == "hour":
            values = values[values["value"] != MISSING].sort_values("value", key=lambda s: s.astype(float))
            x = values["value"].astype(float)
            ax.plot(x, values["real_share"], label="Real training", color=COLORS[0])
            ax.plot(x, values["added_share"], label="Added", color=COLORS[2], linestyle="--")
            ax.set(xlabel="Hour")
        else:
            values = values.nlargest(7, "real_share").set_index("value")
            values.index = [value if len(value) <= 32 else f"{value[:29]}…" for value in values.index]
            values[["real_share", "added_share"]].plot.barh(ax=ax, color=[COLORS[0], COLORS[2]], legend=False)
        ax.set_title(name.replace("_", " "))
        ax.set_ylabel("Share" if name == "hour" else "")
    axes.flat[0].legend(frameon=False)
    fig.suptitle(label)
    save(fig, path)


def sample_indices(y: np.ndarray, labels: tuple, cap: int, rng) -> np.ndarray:
    """Select a bounded diagnostic sample by class."""
    groups = [np.flatnonzero(y == label) for label in labels]
    return np.concatenate([rng.choice(group, min(cap, len(group)), replace=False) for group in groups])


def embeddings(phase):
    """Fit projection geometry using real training only."""
    from umap import UMAP

    cap = phase.config["diagnostic_rows_per_class"]
    idx = sample_indices(phase.y_train, (0, 1, 2), cap, np.random.default_rng(phase.pre["seed"]))
    processor = make_preprocessor(phase.pre, scaled=True).fit(phase.x_train)
    real = processor.transform(phase.x_train.iloc[idx])
    methods = {"PCA": PCA(n_components=2), "UMAP": UMAP(n_components=2, n_neighbors=15,
                random_state=phase.pre["seed"], transform_seed=phase.pre["seed"], n_jobs=1)}
    return processor, {name: (model, model.fit_transform(real)) for name, model in methods.items()}, phase.y_train[idx]


def projection_figure(phase, key: str, projections: dict, real_y: np.ndarray,
                      added_x: np.ndarray, added_y: np.ndarray) -> None:
    """Overlay added points on the common real-only embedding."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    coordinates = []
    for ax, (name, (model, original)) in zip(axes, projections.items()):
        added = model.transform(np.ascontiguousarray(added_x, dtype=np.float32))
        for source, array, y, marker in (("Real", original, real_y, "o"), ("Added", added, added_y, "x")):
            for label, class_name in enumerate(CLASSES):
                points = array[y == label]
                if not len(points):
                    continue
                coordinates.extend({"method": name, "source": source, "class": class_name,
                                    "axis_1": x, "axis_2": z} for x, z in points)
                ax.scatter(*points.T, s=12, alpha=.42, marker=marker, color=COLORS[label],
                           label=f"{source} · {class_name}")
        ax.set(title=name, xlabel="Component 1", ylabel="Component 2")
    axes[1].legend(fontsize=8, frameon=False)
    save(fig, phase.run.path(f"figures/quality/{key}_embeddings"))
    pd.DataFrame(coordinates).to_csv(phase.run.path(f"quality/{key}_embedding_coordinates.csv"), index=False)


def diagnostics(phase) -> None:
    """Audit each distinct resampling dataset, including equivalent weighted SMOTENC."""
    output = "quality"
    real_all = primitive_features(phase.x_train, phase.pre["placeholders"])
    processor, projections, real_y = embeddings(phase)
    cap = phase.config["diagnostic_rows_per_class"]
    summary, shifts, pairwise, distributions = [], [], [], []
    for kind in ("random_oversampling", "smotenc"):
        for ratio in phase.ratios:
            key = f"{kind}__{ratio}"
            logging.info("Quality diagnostics %s", key)
            data = phase.augment(phase.x_train, phase.y_train, kind, ratio)
            new_y = data.target[data.original_size:]
            original_counts = np.bincount(phase.y_train, minlength=3)
            new_counts = np.bincount(data.target, minlength=3)
            if not len(new_y):
                continue
            added = data.added.reset_index(drop=True)
            new_values = primitive_features(added, phase.pre["placeholders"])
            idx = sample_indices(new_y, (1, 2), cap, np.random.default_rng(phase.pre["seed"]))
            projection_figure(phase, key, projections, real_y, processor.transform(added.iloc[idx]), new_y[idx])
            counts = pd.DataFrame({"Original": original_counts, "Augmented": new_counts}, index=CLASSES)
            ax = counts.plot.bar(rot=0, figsize=(8, 4), color=COLORS[:2])
            ax.set(title=key.replace("__", " · "), ylabel="Training rows")
            save(ax.figure, phase.run.path(f"figures/quality/{key}_class_counts"))
            domain = domain_violations(real_all, new_values, real_all, added)
            diagnostics_file = []
            for label in (1, 2):
                metadata = {"strategy": kind, "ratio": ratio, "severity": CLASSES[label]}
                real = real_all.iloc[np.flatnonzero(phase.y_train == label)].reset_index(drop=True)
                added_class = new_values.loc[new_y == label]
                if added_class.empty:
                    continue
                stat, distribution = feature_quality(real, added_class)
                shifts.extend({**metadata, **row} for row in stat)
                distributions.extend({**metadata, **row} for row in distribution)
                assoc = associations(real, added_class).assign(**metadata)
                pairwise.append(assoc)
                counts, flags = integrity(real_all, real, added_class, domain.loc[added_class.index])
                summary.append({**metadata, "real_rows": len(real), "augmented_rows": int(new_counts[label]),
                                "added_rows": len(added_class), **counts})
                diagnostics_file.append(flags)
                slug = CLASSES[label].lower().split()[0]
                distributions_figure(pd.DataFrame(distribution), f"{key} · {CLASSES[label]}",
                                     phase.run.path(f"figures/quality/{key}_{slug}_distributions"))
                if kind == "smotenc":
                    matrix = assoc.pivot(index="left", columns="right", values="absolute_change")
                    heatmap(matrix, f"{key} · {CLASSES[label]} · absolute Cramér’s V change",
                            phase.run.path(f"figures/quality/{key}_{slug}_association"), 0, 1)
            added.assign(severity=[CLASSES[label] for label in new_y]).join(pd.concat(diagnostics_file)).to_csv(
                phase.run.path(f"{output}/{key}_added.csv.gz"), index=False)
    pd.DataFrame(summary).to_csv(phase.run.path(f"{output}/integrity.csv"), index=False)
    pd.DataFrame(shifts).to_csv(phase.run.path(f"{output}/feature_distances.csv"), index=False)
    pd.DataFrame(distributions).to_csv(phase.run.path(f"{output}/distributions.csv"), index=False)
    pd.concat(pairwise, ignore_index=True).to_csv(phase.run.path(f"{output}/associations.csv"), index=False)

