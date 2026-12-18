"""Fold-held calibration, neural predictive spread and split conformal prediction."""
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.advanced_models import fit_neural
from src.calibration import Calibrated, NeuralUncertainty, conformal_quantile, fit_calibrator, measure_calibration
from src.common import ROOT, write_json
from src.evaluate import PROBABILITY_COLUMNS
from src.robustness import mask
from src.study.core import Tree, fit_tree, metrics, phase_report, predictions, run_trials, serialize
from src.study.phase6 import best_architecture
from src.visualization import plt, save


def run(study):
    cfg = study.config(10)
    keys = ["raw", "temperature", "sigmoid", "isotonic"]
    if study.run.smoke:
        # Smoke's smaller calibration partition has too few fatal examples for isotonic.
        keys.remove("isotonic")
    specs = [{"id": name, "model": "xgboost", "calibration": name} for name in keys]
    cache = {}

    def splitfit(part, seed, fold):
        training, calibration = train_test_split(np.arange(len(part.y)), stratify=part.y, test_size=.25 if study.run.smoke else .55,
                                                 random_state=seed+fold)
        train, calibrate = part.take(training), part.take(calibration)
        assert set(train.x.index).isdisjoint(calibrate.x.index)
        alpha = dict(enumerate(compute_class_weight("balanced", classes=np.arange(3), y=train.y)))
        model = fit_tree(study, train, "xgboost", seed, alpha, 8 if study.run.smoke else None)
        return model, calibrate, model.probabilities(calibrate.x)

    def fit(part, spec, seed, fold):
        if (seed, fold) not in cache:
            if fold == 0:
                phase4 = "xgboost_reference__s42"
                oof = pd.read_csv(study.path(4, f"oof/{phase4}.csv"))
                assert oof["raw_row_index"].tolist() == part.x.index.tolist()
                base = joblib.load(study.path(4, f"checkpoints/{phase4}.joblib"))
                cache[seed, fold] = base, part, oof[PROBABILITY_COLUMNS].to_numpy()
            else:
                cache[seed, fold] = splitfit(part, seed, fold)
        base, calibration, p = cache[seed, fold]
        method = spec["calibration"]
        return Calibrated(base, method, fit_calibrator(method, calibration.y, p, cfg["min_positive_isotonic"]))

    rows = run_trials(study, 10, specs, fit)
    base, cal, p = splitfit(study.train, 42, 0)
    q = conformal_quantile(cal.y, p, cfg["conformal_alpha"])
    valid = base.probabilities(study.validation.x)
    included = valid >= 1 - q
    set_sizes = included.sum(axis=1)
    covered = included[np.arange(len(valid)), study.validation.y]
    write_json(study.path(10, "conformal.json"),
               {"alpha": cfg["conformal_alpha"], "q": q, "calibration_rows": list(map(int, cal.x.index)),
                "coverage": float(covered.mean()), "mean_size": float(set_sizes.mean()),
                "class_counts": np.bincount(study.validation.y, minlength=3).tolist(),
                "class_coverage": [float(covered[study.validation.y == label].mean()) for label in range(3)]})
    serialize(study.path(10, "checkpoints/conformal.joblib"), {"model": base, "quantile": q})
    pd.DataFrame({"raw_row_index": study.validation.x.index, "observed": study.validation.y,
                  "set_size": set_sizes, "covered": covered}).to_csv(study.path(10, "prediction_sets.csv"), index=False)

    uncertain = []
    start = perf_counter()
    try:
        path = study.path(10, "checkpoints/neural_uncertainty.joblib")
        if path.exists():
            nets = joblib.load(path)
        else:
            selected = best_architecture(study)
            cfg6 = {**study.config(6), "epochs": 10}
            # Use an identical conservative training recipe across members so seed variation is identifiable.
            nets = [fit_neural(study, study.train, selected["model"], seed, cfg6)
                    for seed in (cfg["neural_seeds"][:2] if study.run.smoke else cfg["neural_seeds"])]
            serialize(path, nets)
        for name, model in (("deep_ensemble", NeuralUncertainty(nets)),
                            ("mc_dropout", NeuralUncertainty(nets, cfg["dropout_passes"]))):
            draws = model.samples(study.validation.x)
            p_neural = draws.mean(0)
            predictions(study.path(10, f"validation/{name}.csv"), study.validation, p_neural)
            uncertain.append({"key": name, **measure_calibration(study.validation.y, p_neural, cfg["bins"]),
                              "model_seconds_since_neural_start": perf_counter()-start,
                              "mean_predictive_variance": float(draws.var(axis=0).mean()),
                              **metrics(study.validation.y, p_neural)})
        pd.DataFrame([{"key": row["key"], **detail} for row in uncertain for detail in row["per_class"]]).to_csv(
            study.path(10, "neural_per_class.csv"), index=False)
        pd.DataFrame(uncertain).to_csv(study.path(10, "neural_uncertainty.csv"), index=False)
    except Exception as error:
        write_json(study.path(10, "failures/neural_uncertainty.json"), {"error": repr(error)})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    diagnostics = []
    selective = []
    for row in rows:
        frame = pd.read_csv(study.path(10, f'validation/{row["key"]}.csv'))
        prob = frame[PROBABILITY_COLUMNS].to_numpy()
        y = study.validation.y
        measured = measure_calibration(y, prob, cfg["bins"])
        row.update(ece=measured["ece"], brier=measured["brier"])
        diagnostics.append({"key": row["key"], "fatal_support": int(np.sum(y == 2)), **measured})
        conf = prob.max(1)
        hit = prob.argmax(1) == y
        ix = np.minimum((conf*cfg["bins"]).astype(int),cfg["bins"]-1)
        groups = np.unique(ix)
        axes[0].plot([conf[ix == k].mean() for k in groups], [hit[ix == k].mean() for k in groups], "o-", label=row["id"])
        axes[1].hist(conf, bins=10, histtype="step", label=row["id"])
        ordered = hit[np.argsort(-conf)]
        coverage = np.arange(1,len(y)+1)/len(y)
        axes[2].plot(coverage, 1-np.cumsum(ordered)/np.arange(1,len(y)+1), label=row["id"])
        checkpoint = joblib.load(study.path(10, f'checkpoints/{row["key"]}.joblib'))
        incomplete = checkpoint.probabilities(mask(study.validation.x, 717, rate=.30))
        for scenario, values in (("observed", prob), ("30_percent_masked", incomplete)):
            order = np.argsort(-values.max(axis=1), kind="stable")
            hits = values.argmax(axis=1)[order] == y[order]
            for share in (.25,.50,.75,1.):
                count = max(1, int(len(y)*share))
                accepted = order[:count]
                selective.append({"key":row["key"], "scenario":scenario, "coverage":count/len(y),
                                  "risk":1-hits[:count].mean(), "fatal_accepted":int(np.sum(y[accepted] == 2))})
    axes[0].plot([0,1],[0,1], color="gray", ls=":")
    for ax, title in zip(axes, ("Reliability", "Confidence distribution", "Selective risk vs coverage")):
        ax.set_title(title)
    axes[0].set(xlabel="Mean confidence", ylabel="Accuracy")
    axes[2].set(xlabel="Coverage", ylabel="Error among accepted records")
    axes[0].legend(fontsize=8)
    save(fig, study.path(10, "calibration_diagnostics"))
    pd.DataFrame(selective).to_csv(study.path(10, "risk_coverage.csv"), index=False)
    pd.DataFrame(diagnostics + uncertain).to_csv(study.path(10, "calibration_metrics.csv"), index=False)
    return phase_report(study, 10, rows, "The final calibrators fit the Phase 4 training OOF scores and use its "
                        "frozen XGBoost configuration. Outer CV uses a dedicated calibration partition inside "
                        "each training fold. OvR sigmoid and isotonic outputs are renormalized. Isotonic is "
                        "skipped or fails explicitly when training calibration support is below the configured minimum. "
                        "Split conformal reserves a separate calibration sample before fitting its own base model. "
                        "Coverage is marginal under exchangeability. MC Dropout varies dropout masks; deep ensemble "
                        "members vary seed. Fatal calibration remains imprecise given the small number of positives.",
                        {"conformal_coverage": float(covered.mean()), "calibrated_rows": diagnostics})

