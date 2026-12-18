"""Robustness across random, grouped and correlated feature loss."""
import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.advanced_models import fit_neural
from src.common import LABELS, write_json
from src.feature_engineering import AccidentFeatures, INCLUDED
from src.preprocessing import make_preprocessor
from src.robustness import GROUPS, mask
from src.study.core import SEEDS, Partition, fit_tree, metrics, phase_report, run_trials
from src.visualization import heatmap, plt, save


class Native:
    def __init__(self, config):
        self.features = AccidentFeatures(config["placeholders"])

    def fit(self, x, y=None):
        self.features.fit(x)
        return self

    def transform(self, x):
        frame = self.features.transform(x)
        columns = list(frame.select_dtypes(include="object"))
        frame[columns] = frame[columns].fillna("<missing>")
        return frame


class Indicators:
    def __init__(self, cfg):
        self.pipeline = make_preprocessor(cfg)

    def fit(self, x, y=None):
        self.pipeline.fit(x, y)
        return self

    def transform(self, x):
        return np.column_stack((self.pipeline.transform(x), x[INCLUDED].isna().to_numpy(dtype=float)))


def run(study):
    cfg = study.config(9)
    specs = [
        {"id": "R1", "model": "xgboost", "missing": "standard"},
        {"id": "R2", "model": "xgboost", "missing": "indicators"},
        {"id": "R3", "model": "catboost", "missing": "native"},
        {"id": "R4", "model": "xgboost", "missing": "random_training_mask"},
        {"id": "R5", "model": "xgboost", "missing": "group_training_mask"},
        {"id": "R6", "model": "residual_mlp", "missing": "mask_aware"},
    ]

    def fit(part, spec, seed, fold):
        budget = 8 if study.run.smoke else cfg["model_trees"]
        alpha = compute_class_weight("balanced", classes=np.asarray(LABELS), y=part.y)
        name = spec["id"]

        def mask_training(real):
            if name == "R5":
                groups = [list(GROUPS)[i] for i in np.random.default_rng(seed+fold).integers(len(GROUPS), size=len(real.y))]
                hidden = real.x.copy()
                for group, columns in GROUPS.items():
                    hidden.loc[np.asarray(groups) == group, columns] = np.nan
            else:
                hidden = mask(real.x, seed+fold, rate=cfg["training_mask_rate"])
            x = pd.concat((real.x, hidden), ignore_index=True)
            return Partition(x, np.tile(real.y, 2))

        if name == "R6":
            neural = {**study.config(6), "epochs": cfg["neural_epochs"]}
            return fit_neural(study, part, "residual_mlp", seed, neural,
                              weights_fn=lambda y: compute_class_weight("balanced", classes=np.arange(3), y=y),
                              transform_fit=mask_training, mask_aware=True)
        processor = Indicators(study.pre) if name == "R2" else Native(study.pre) if name == "R3" else None
        training = mask_training(part) if name in {"R4", "R5"} else part
        return fit_tree(study, training, spec["model"], seed, dict(enumerate(alpha)), budget, processor)

    rows = run_trials(study, 9, specs, fit)
    if rows and not study.run.smoke:
        # Reproduce standard imputation as the robustness reference at alternate seeds.
        rows += run_trials(study, 9, [specs[0]], fit, SEEDS[1:])
    scenarios = [("clean", 0., study.validation.x)]
    scenarios += [("random", p, mask(study.validation.x, 717, rate=p)) for p in cfg["rates"]]
    scenarios += [(key, None, mask(study.validation.x, 717, groups=(key,))) for key in GROUPS]
    scenarios += [("correlated_driver_vehicle", None, mask(study.validation.x, 717, groups=("driver", "vehicle"), correlated=True)),
                  ("both_environment_road", None, mask(study.validation.x, 717, groups=("environment", "road")))]
    detailed = []
    class_rows = []
    for row in rows:
        model = joblib.load(study.path(9, f'checkpoints/{row["key"]}.joblib'))
        baseline = row["macro_f1"]
        points = []
        for kind, rate, raw in scenarios:
            data = metrics(study.validation.y, model.probabilities(raw))
            item = {"key": row["key"], "scenario": kind, "rate": rate,
                    "relative_macro_f1_loss": (baseline - data["macro_f1"]) / max(baseline, 1e-12),
                    **{field: value for field, value in data.items() if field != "per_class"}}
            detailed.append(item)
            class_rows.extend({"key": row["key"], "scenario": kind, "rate": rate, **detail} for detail in data["per_class"])
            if rate is not None:
                points.append((rate, data["macro_f1"]))
        row["robustness_score"] = float(np.trapezoid([f for _,f in points], [r for r,_ in points])/cfg["rates"][-1])
    pd.DataFrame(class_rows).to_csv(study.path(9, "robustness_per_class.csv"), index=False)
    frame = pd.DataFrame(detailed)
    frame.to_csv(study.path(9, "robustness_metrics.csv"), index=False)
    if not frame.empty:
        random = frame[frame.scenario.isin(["clean", "random"])]
        for name in ("macro_f1", "balanced_accuracy", "fatal_recall"):
            ax = random.pivot(index="rate", columns="key", values=name).plot(marker="o")
            ax.set(xlabel="Random feature masking fraction", ylabel=name.replace("_", " "), title="Validation robustness")
            save(ax.figure, study.path(9, name))
        groups = frame[~frame.scenario.isin(["clean", "random"])].pivot(index="scenario", columns="key", values="relative_macro_f1_loss")
        heatmap(groups, "Relative macro F1 loss across feature groups", study.path(9, "group_degradation"),
                min(-.01, groups.min().min()), max(.01, groups.max().max()), "RdBu_r")
    candidates = [row for row in rows if row["seed"] == 42]
    clean_best = max((row["macro_f1"] for row in candidates), default=0)
    eligible = [row for row in candidates if clean_best - row["macro_f1"] <= cfg["maximum_clean_macro_f1_drop"]]
    best = max(eligible, key=lambda row: row["robustness_score"]) if eligible else None
    return phase_report(study, 9, rows, "Masks are generated without target access. Native CatBoost uses numeric "
                        "NaNs and dedicated missing category tokens. R4-R6 append masked training copies within folds. "
                        "Robustness score is normalized area under macro F1 for 0 to 50% random masking. "
                        f"Best eligible robustness model (clean loss cap {cfg['maximum_clean_macro_f1_drop']:.2f}): "
                        f"{best['key'] if best else 'unavailable'}.",
                        {"robustness_winner": best["key"] if best else None})

