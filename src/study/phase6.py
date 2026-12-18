"""Architecture screening and controlled loss/augmentation comparisons."""
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.advanced_models import fit_neural
from src.common import LABELS
from src.losses import effective_weights
from src.phase2.augmentation import augment
from src.study.core import SEEDS, Partition, phase_report, reorder, run_trials
from src.visualization import plt, save


def best_architecture(study):
    from src.common import read_json

    selected = read_json(study.path(6, "summary.json"))
    return next(row for row in selected["rows"] if row["key"] == selected["winner"])


def run(study):
    cfg = study.config(6)
    setting = study.run.config("augmentation")
    beta = cfg["beta"]

    def fit(part, spec, seed, fold):
        loss = spec["loss"]
        weights = None
        gamma = 0.
        transform = None
        if loss == "balanced":
            weights = lambda y: compute_class_weight("balanced", classes=np.asarray(LABELS), y=y)
        if loss == "effective_focal":
            weights = lambda y: effective_weights(y, beta)
        if "focal" in loss:
            gamma = 2.
        if loss == "strong_oversampling":
            def transform(real):
                data = augment(real.x, real.y, "random_oversampling", setting["ratios"]["strong"], study.pre, seed)
                return Partition(data.frame, data.target)
        return fit_neural(study, part, spec["model"], seed, {**cfg, "epochs": spec["epochs"]}, gamma, weights, transform)

    architectures = cfg["architectures"]
    screen = [dict(id=f"{name}_screen", model=name, loss="cross_entropy", epochs=8) for name in architectures]
    rows = run_trials(study, 6, screen, fit)
    finalists = sorted(rows, key=reorder)[:(1 if study.run.smoke else cfg["shortlist"])]
    methods = ("cross_entropy", "balanced", "focal", "effective_focal", "strong_oversampling")
    follow = [dict(id=f'{row["model"]}_{loss}', model=row["model"], loss=loss, epochs=cfg["epochs"])
              for row in finalists for loss in methods]
    final = run_trials(study, 6, follow, fit)
    if final and not study.run.smoke:
        winning = min(final, key=reorder)["id"]
        final += run_trials(study, 6, [s for s in follow if s["id"] == winning], fit, SEEDS[1:])
    # Preserve successful exploratory follow-up fits from earlier resumes.
    from src.common import read_json

    all_rows = list({row["key"]: row for row in [
        *[read_json(path) for path in study.path(6, "records/index.json").parent.glob("*.json")],
        *rows, *final
    ]}.values())
    if all_rows:
        best = min([row for row in all_rows if row["seed"] == 42], key=reorder)
        history = pd.DataFrame(read_json(study.path(6, f'curves/{best["key"]}.json')))
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
        for ax, fields in zip(axes, (["training_loss", "validation_loss"], ["macro_f1"], ["lr"])):
            history.plot(x="epoch", y=fields, ax=ax, marker=".")
        save(fig, study.path(6, "winning_training_curves"))
    return phase_report(study, 6, all_rows, "Architectures were screened at a shorter epoch budget; shortlisted "
                        "architectures received the five training settings. Each fit uses an internal stratified "
                        "early-stopping split before encoding, weighting or augmentation. SAINT uses feature and "
                        "row attention within fixed batches, without self-supervised pretraining. Checkpoints use "
                        "CPU inference, with training on CUDA when available.")

