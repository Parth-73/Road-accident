# Phase 3 Optuna tuning

The study tunes LightGBM with the Phase 2 Strong random oversampling configuration. It keeps the leakage exclusions, preprocessing and dataset assignments fixed. The objective is mean macro F1 across five training-only stratified folds. The first trial uses the Phase 2 hyperparameters, so tuning has a same-fold reference. Validation and test are scored once the winning trial is frozen.

From the project directory and the Phase 1 Python 3.11 environment:

```powershell
python -m pip install -r requirements-phase3.txt
python -m pytest -q
python run_pipeline.py --stage phase3 --smoke-test
python run_pipeline.py --stage phase3
```

Phase 3 requires the saved full Phase 1 data splits and the frozen full Phase 2 selection. Artifacts are stored under `phase3/full` and `phase3/smoke`. The smoke study uses four trials, two folds and a stratified subset drawn entirely from the original training partition. The full study uses 30 complete trials and a serial SQLite-backed Optuna study. Running the same command after an interruption continues from completed trials. The parameter search domains are listed in `configs/optimization.yaml`.

The stages can also be run separately:

```powershell
python run_pipeline.py --stage phase3-tune
python run_pipeline.py --stage phase3-evaluate
python run_pipeline.py --stage phase3-report
```

The full report compares the frozen trial with Phase 1 class-weighted XGBoost and the Phase 2 validation winner on the same held-out records. Reports, prediction probabilities, the fitted preprocessor and classifier, all trial and fold scores, and diagnostic figures are saved with each run.

