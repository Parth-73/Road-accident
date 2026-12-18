"""Dispatch the remaining study phases and mirror full reports."""
from importlib import import_module
from filelock import FileLock

from src.common import ROOT, atomic_bytes
from src.study.core import Study

TITLES = {4: "cost_sensitive_learning", 5: "feature_selection", 6: "advanced_models", 7: "ensemble_learning",
          8: "explainability", 9: "robustness", 10: "calibration", 11: "external_validation"}
STAGES = tuple(f"phase{phase}" for phase in TITLES) + ("final-report", "remaining-experiments")


def dispatch(stage, smoke):
    study = Study(smoke)
    phases = list(TITLES) if stage == "remaining-experiments" else [] if stage == "final-report" else [int(stage[5:])]
    for phase in phases:
        with FileLock(study.path(phase, "run.lock"), timeout=0):
            import_module(f"src.study.phase{phase}").run(study)
        if not smoke:
            report = study.path(phase, "report.md")
            atomic_bytes(ROOT / "reports" / f"phase{phase}_{TITLES[phase]}.md", report.read_bytes())
    if stage in {"remaining-experiments", "final-report"}:
        from src.study.final import run

        with FileLock(study.run.path("final/run.lock"), timeout=0):
            run(study)

