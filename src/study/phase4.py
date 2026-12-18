"""Cost-sensitive tree and neural screening, plus validation of fixed decision policies."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight

from src.advanced_models import fit_neural
from src.common import LABELS, read_json, write_json
from src.evaluate import PROBABILITY_COLUMNS
from src.losses import effective_weights
from src.study.core import SEEDS, fit_tree, metrics, phase_report, predictions, reorder, run_trials, serialize
from src.study.decision import COST, DecisionModel, select_thresholds
from src.visualization import plt, save


def weights(spec, y):
    name = spec["loss"]
    if name == "balanced":
        return compute_class_weight("balanced", classes=np.array(LABELS), y=y)
    if name == "manual":
        return np.asarray(spec["weights"])
    if name in {"effective", "effective_focal"}:
        return effective_weights(y, spec["beta"])
    return None


def run(study):
    config = study.config(4)
    budget = config["smoke_trees" if study.run.smoke else "screen_trees"]
    specs = [{"id": "xgboost_reference", "model": "xgboost", "loss": "balanced", "full": True}]
    specs.extend({"id": f"{name}_balanced", "model": name, "loss": "balanced"} for name in config["trees"])
    specs.extend({"id": f"xgb_weight_{i}", "model": "xgboost", "loss": "manual", "weights": w}
                 for i, w in enumerate(config["weights"], 1))
    specs.extend({"id": f"{name}_manual", "model": name, "loss": "manual", "weights": config["weights"][2]}
                 for name in config["trees"] if name != "xgboost")
    specs.extend({"id": f"xgb_effective_{beta}", "model": "xgboost", "loss": "effective", "beta": beta}
                 for beta in config["betas"])
    specs.extend({"id": f"mlp_focal_{gamma}", "model": "mlp", "loss": "focal", "gamma": gamma}
                 for gamma in config["gammas"])
    specs.extend({"id": f"mlp_effective_focal_{gamma}", "model": "mlp", "loss": "effective_focal",
                  "gamma": gamma, "beta": config["focal_beta"]} for gamma in config["gammas"])
    specs.extend([{"id": "mlp_balanced", "model": "mlp", "loss": "balanced"},
                  {"id": "mlp_effective", "model": "mlp", "loss": "effective", "beta": config["focal_beta"]}])
    if study.run.smoke:
        specs = [spec for spec in specs if spec["id"] in {
            "xgboost_reference", "lightgbm_balanced", "xgb_weight_1", "xgb_effective_0.9", "mlp_focal_1.0",
            "mlp_effective_focal_1.0"}]

    def fit(part, spec, seed, fold):
        if spec["model"] == "mlp":
            neural = dict(study.config(6), epochs=config["epochs"])
            return fit_neural(study, part, "mlp", seed, neural, spec.get("gamma", 0), lambda y: weights(spec, y))
        alpha = weights(spec, part.y)
        return fit_tree(study, part, spec["model"], seed, None if alpha is None else dict(enumerate(alpha)),
                        None if spec.get("full") else budget)

    rows = run_trials(study, 4, specs, fit)
    if not study.run.smoke and rows:
        key = min(rows, key=reorder)["id"]
        rows += run_trials(study, 4, [spec for spec in specs if spec["id"] == key], fit, SEEDS[1:])
    fig, ax = plt.subplots(figsize=(7, 4))
    policies = []
    candidates = [r for r in rows if r["seed"] == 42]
    for row in sorted(candidates, key=reorder)[:3]:
        key = row["key"]
        train = pd.read_csv(study.path(4, f"oof/{key}.csv"))
        val = pd.read_csv(study.path(4, f"validation/{key}.csv"))
        p = val[PROBABILITY_COLUMNS].to_numpy()
        thresholds = select_thresholds(train["true"].to_numpy(), train[PROBABILITY_COLUMNS].to_numpy(),
                                       config["threshold_grid"], config["fatal_precision_floor"])
        base = joblib.load(study.path(4, f"checkpoints/{key}.joblib"))
        summary = {"base": key, "thresholds": thresholds, "argmax": metrics(study.validation.y, p)}
        pr, rc, _ = precision_recall_curve(study.validation.y == 2, p[:, 2])
        ax.plot(rc, pr, label=key)
        for label, policy in [("cost", DecisionModel(base, use_cost=True)),
                              ("threshold", DecisionModel(base, thresholds))]:
            if label == "threshold" and thresholds is None:
                continue
            predicted = policy.decision(p)
            measured = metrics(study.validation.y, p, predicted)
            new = f"{key}__{label}"
            serialize(study.path(4, f"checkpoints/{new}.joblib"), policy)
            predictions(study.path(4, f"validation/{new}.csv"), study.validation, p, predicted)
            policies.append({**row, **measured, "key": new, "policy": label,
                             "cv_mean": np.nan, "cv_std": np.nan, "folds": []})
            summary[label] = measured
        for item in policies:
            if item["key"].startswith(key + "__"):
                item["cv_mean"] = item["cv_std"] = None
        write_json(study.path(4, f"thresholds/{key}.json"), summary)
    ax.set(xlabel="Fatal recall", ylabel="Fatal precision", title="Validation fatal precision-recall")
    ax.legend(fontsize=7)
    save(fig, study.path(4, "fatal_pr"))
    return phase_report(study, 4, rows + policies,
                       f"Cost matrix uses true rows and predicted columns: {COST.tolist()}. Thresholds were fit on "
                       f"training OOF predictions with a fatal precision floor of {config['fatal_precision_floor']:.0%}; "
                       "validation scores are held out from policy fitting. Policy CV scores are omitted because "
                       "the policy was estimated using the same OOF records. Focal gradients use PyTorch autograd. "
                       "Manual weight and beta grids use XGBoost for inexpensive screening; other tree families "
                       "receive balanced weights and a representative manual setting.")

