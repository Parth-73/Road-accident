"""Command-line entry point for the road accident severity baseline."""
import argparse
import json
import logging
from datetime import datetime, timezone
import os

from src.common import Run


class JsonLog(logging.Formatter):
    """Emit machine-readable event logs."""

    def format(self, record: logging.LogRecord) -> str:
        value = {"time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                 "level": record.levelname, "message": record.getMessage()}
        if record.exc_info:
            value["exception"] = self.formatException(record.exc_info)
        return json.dumps(value)


def execute(stage: str, run: Run, model: str | None = None,
            ratio: str | None = None, jobs: int = 1) -> None:
    """Dispatch the stage and load only its dependencies."""
    if stage in remaining_stages():
        from src.study.cli import dispatch
        dispatch(stage, run.smoke)
    elif stage.startswith("phase3"):
        from src.phase3.search import Phase3Run, execute as execute_phase3

        execute_phase3(stage, Phase3Run(run.smoke))
    elif stage.startswith("phase2"):
        from src.phase2.experiment import Phase2Run, execute as execute_phase2

        execute_phase2(stage, Phase2Run(run.smoke), model, ratio, jobs)
    elif stage == "download":
        from src.download_data import acquire

        acquire(run)
    elif stage == "eda":
        from src.eda import analyze

        analyze(run)
    elif stage == "preprocess":
        from src.preprocessing import prepare

        prepare(run)
    elif stage == "train":
        from src.train import train

        train(run, model)
    elif stage == "evaluate":
        from src.evaluate import evaluate

        evaluate(run)
    elif stage == "report":
        from src.evaluate import report

        report(run)
    else:
        raise ValueError(f"Unknown stage: {stage}")


def remaining_stages():
    return tuple(f"phase{phase}" for phase in range(4, 12)) + ("remaining-experiments", "final-report")


def main() -> int:
    """Parse options, set up structured logs and run the requested stages."""
    stages = ("download", "eda", "preprocess", "train", "evaluate", "report")
    phase2_stages = ("phase2", "phase2-screen", "phase2-final", "phase2-quality", "phase2-report")
    phase3_stages = ("phase3", "phase3-tune", "phase3-evaluate", "phase3-report")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*stages, "all", *phase2_stages, *phase3_stages, *remaining_stages()), required=True)
    parser.add_argument("--model", help="Single model for Phase 1 training or Phase 2 screening")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--ratio", help="Single configured augmentation ratio for Phase 2 screening")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel Phase 2 CV workloads")
    options = parser.parse_args()
    if options.ratio and options.stage != "phase2-screen":
        parser.error("--ratio applies to phase2-screen")
    if not 1 <= options.jobs <= 4 or (options.jobs != 1 and options.stage not in {"phase2", "phase2-final"}):
        parser.error("--jobs must be between 1 and 4 and applies to Phase 2 finalist CV")
    if options.model and options.stage not in {"train", "phase2-screen"}:
        parser.error("--model applies to train or phase2-screen")
    run = Run(options.smoke_test)
    if options.stage in phase2_stages:
        from src.phase2.experiment import Phase2Run

        run = Phase2Run(options.smoke_test)
    if options.stage in phase3_stages:
        from src.phase3.search import Phase3Run

        run = Phase3Run(options.smoke_test)
    if options.stage in remaining_stages():
        from src.study.core import StudyRun
        run = StudyRun(options.smoke_test)
    log_path = "logs/pipeline.jsonl" if options.stage in (*phase2_stages, *phase3_stages, *remaining_stages()) else "results/logs/pipeline.jsonl"
    file_handler = logging.FileHandler(run.path(log_path), encoding="utf-8")
    file_handler.setFormatter(JsonLog())
    logging.basicConfig(level=logging.INFO, handlers=[file_handler, logging.StreamHandler()],
                        format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, str(run.config("baselines")["threads"]))
    try:
        for stage in stages if options.stage == "all" else (options.stage,):
            logging.info("Starting %s (smoke=%s)", stage, run.smoke)
            execute(stage, run, options.model, options.ratio, options.jobs)
            logging.info("Completed %s", stage)
    except Exception:
        logging.exception("Pipeline failed during %s", stage)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

