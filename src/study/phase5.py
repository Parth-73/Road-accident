"""Original-group screening, nested ranking, interactions and ablation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.feature_selection import GroupEncoder, Selected
from src.study.core import SEEDS, fit_tree, phase_report, reorder, run_trials
from src.visualization import save


def group_rank(encoder, part, method, seed, cfg):
    matrix = encoder.transform(part.x)
    y = part.y
    groups = sorted(set(encoder.groups))
    tr, val = train_test_split(np.arange(len(y)), stratify=y, random_state=seed, test_size=.23)

    def forest(z, labels):
        return ExtraTreesClassifier(n_estimators=cfg["ranking_trees"], max_depth=9, n_jobs=2,
                                    class_weight="balanced", random_state=seed).fit(z, labels)

    def aggregate(importance, active=groups):
        masks = [np.isin(encoder.groups, active), *[encoder.groups == group for group in active]]
        columns = np.flatnonzero(masks[0])
        return {group: float(importance[mask[columns]].sum()) for group, mask in zip(active, masks[1:])}

    if method == "mutual_information":
        z = matrix.toarray()
        return aggregate(mutual_info_classif(z, y, discrete_features=encoder.discrete, random_state=seed))
    if method == "chi_square":
        result = np.zeros(matrix.shape[1])
        result[encoder.discrete] = np.nan_to_num(chi2(matrix[:, encoder.discrete], y)[0], nan=0.)
        return aggregate(result)
    if method == "rfe":
        active, eliminated = groups.copy(), []
        while len(active) > 2:
            model = forest(matrix[:, np.isin(encoder.groups, active)], y)
            rank = sorted(aggregate(model.feature_importances_, active), key=lambda group:
                          (aggregate(model.feature_importances_, active)[group], group))
            cut = max(1, len(active)//4)
            eliminated.extend(rank[:cut])
            active = rank[cut:]
        ordered = eliminated + active
        return {group: i for i, group in enumerate(ordered)}
    model = forest(matrix[tr], y[tr]) if method in {"permutation", "shap", "sequential"} else forest(matrix, y)
    if method == "tree":
        return aggregate(model.feature_importances_)
    if method == "shap":
        import shap

        vals = shap.TreeExplainer(model).shap_values(matrix[val[:cfg["shap_rows"]]].toarray(), check_additivity=False)
        array = np.asarray(vals)
        importance = np.abs(array).mean((0, 2)) if array.shape[1] == matrix.shape[1] else np.abs(array).mean((0, 1))
        return aggregate(importance)
    if method == "permutation":
        valid = matrix[val].toarray()
        base = f1_score(y[val], model.predict(valid), average="macro")
        rng = np.random.default_rng(seed)
        values = {}
        for group in groups:
            positions = encoder.groups == group
            scores = []
            for _ in range(2):
                attempt = valid.copy()
                attempt[:, positions] = valid[rng.permutation(len(valid))][:, positions]
                scores.append(base - f1_score(y[val], model.predict(attempt), average="macro"))
            values[group] = float(np.mean(scores))
        return values
    if method == "sequential":
        prelim = aggregate(model.feature_importances_)
        candidates = sorted(groups, key=lambda key: (-prelim[key], key))[:cfg["selection_candidates"]]
        sequence = []
        for _ in range(min(len(candidates), cfg["selection_steps"])):
            choices = {}
            for group in candidates:
                ix = np.isin(encoder.groups, [*sequence, group])
                fitted = forest(matrix[tr][:, ix], y[tr])
                choices[group] = f1_score(y[val], fitted.predict(matrix[val][:, ix]), average="macro")
            best = min(choices, key=lambda group: (-choices[group], group))
            sequence.append(best)
            candidates.remove(best)
        tail = sorted(set(groups) - set(sequence), key=lambda key: (-prelim[key], key))
        return {group: len(groups) - index for index, group in enumerate(sequence + tail)}
    return {group: 0. for group in groups}


def run(study):
    cfg = study.config(5)
    methods = ["tree", "chi_square", "mutual_information", "permutation", "shap", "rfe", "sequential"]
    fractions = [.5] if study.run.smoke else cfg["fractions"]
    specs = [{"id": "all", "model": "lightgbm", "selection": "all", "frac": 1.},
             {"id": "interactions", "model": "lightgbm", "selection": "all", "frac": 1., "interactions": True},
             {"id": "pca", "model": "lightgbm", "selection": "all", "frac": 1., "projection": "pca"},
             {"id": "svd", "model": "lightgbm", "selection": "all", "frac": 1., "projection": "svd"}]
    specs.extend({"id": f"{method}_{frac}", "model": "lightgbm", "selection": method, "frac": frac}
                 for method in methods for frac in fractions)
    specs.append({"id": "automatic_sfs", "model": "lightgbm", "selection": "sequential", "frac": "auto"})
    cache, ranking = {}, []

    def fit(part, spec, seed, fold):
        interactions = spec.get("interactions", False)
        key = (spec["selection"], interactions, seed, fold)
        if key not in cache:
            encoder = GroupEncoder(study.pre, interactions).fit(part.x)
            values = group_rank(encoder, part, spec["selection"], seed, cfg)
            cache[key] = encoder, values
            ranking.extend({"method": spec["selection"], "seed": seed, "fold": fold, "group": name, "score": value}
                           for name, value in values.items())
        encoder, values = cache[key]
        n = cfg["selection_steps"] if spec["frac"] == "auto" else int(np.ceil(len(values)*spec["frac"]))
        groups = sorted(values, key=lambda name: (-values[name], name))[:n]
        return fit_tree(study, part, "lightgbm", seed, weights={i: len(part.y)/(3*np.sum(part.y == i)) for i in range(3)},
                        budget=8 if study.run.smoke else cfg["trees"],
                        processor=Selected(encoder, groups, spec.get("projection"), cfg["projection_components"]))

    rows = run_trials(study, 5, specs, fit)
    if rows and not study.run.smoke:
        trial = min(rows, key=reorder)["id"]
        rows += run_trials(study, 5, [spec for spec in specs if spec["id"] == trial], fit, SEEDS[1:])
    if ranking:
        ranking_frame = pd.DataFrame(ranking)
        output = study.path(5, "feature_rankings.csv")
        if output.exists():
            ranking_frame = pd.concat((pd.read_csv(output), ranking_frame), ignore_index=True).drop_duplicates(
                subset=["method", "seed", "fold", "group"], keep="last")
        ranking_frame.to_csv(output, index=False)
        rank = ranking_frame.query("method == 'tree' and seed == 42").groupby("group").score.mean().sort_values().tail(15)
        if len(rank):
            ax = rank.plot.barh(title="Training-fold grouped tree importance")
            save(ax.figure, study.path(5, "feature_ranking"))
    chart = pd.DataFrame(rows)
    if not chart.empty:
        chart = chart[(chart.seed == 42) & chart.frac.ne("auto") & chart.frac.ne(1.)]
        ax = chart.pivot(index="frac", columns="selection", values="macro_f1").plot(marker="o", figsize=(8, 4))
        ax.set(xlabel="Fraction of feature groups", ylabel="Validation macro F1", title="Feature-group ablation")
        save(ax.figure, study.path(5, "feature_ablation"))
    return phase_report(study, 5, rows, "Selection learned within each outer training fold. Permutation and sequential "
                        "selection use a further inner split. Chi-square scores apply only to nonnegative one-hot "
                        "categorical columns. Junction and lane layout are supported by the data; traffic volume is "
                        "unavailable. PCA uses scaled encodings, while SVD operates on the sparse matrix.")

