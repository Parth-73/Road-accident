# Phase 2 minority-class augmentation

Use the Phase 1 environment and install the additional dependencies.

```powershell
Set-Location 'D:\Projects\SIP-II\road-accident-severity-prediction'
conda activate road-accident-ml
python -m pip install -r requirements-phase2.txt
python -m pytest -q
python run_pipeline.py --stage phase2 --smoke-test
python run_pipeline.py --stage phase2
```

Phase 2 requires the saved Phase 1 split manifests and metrics. Run Phase 1 in full mode first on a fresh checkout. All three Phase 2 smoke partitions are derived from the saved full training partition. Full Phase 1 validation and test records stay outside the smoke run. Phase 2 reads those artifacts and stores its own outputs under `phase2/smoke` and `phase2/full`. The smoke run screens two ratios and validates one configuration across all five models with two-fold CV.

The full workflow can be run in stages.

```powershell
python run_pipeline.py --stage phase2-screen --model xgboost
python run_pipeline.py --stage phase2-screen --model catboost
python run_pipeline.py --stage phase2-quality
python run_pipeline.py --stage phase2-final
python run_pipeline.py --stage phase2-report
```

Screening covers all 15 strategy/ratio pairs with each of the two screening models. The two highest-ranking distinct configurations are expanded to all five models at the Phase 1 hyperparameters. Finalists receive five-fold CV. The test stage runs after the validation ranking has been written and only scores these finalists. CV and screening save results as they finish, so rerunning a command resumes from completed fits or folds. Run different screening models or disjoint screening ratios concurrently if resources permit. Use --ratio with phase2-screen to limit a run to one ratio. Use --jobs 2 with phase2-final to run two independent CV workloads, and use the default of one job on more constrained machines. Use a new output directory or archive the existing run before changing experiment settings.

Each fold fits resampling and the Phase 1 model transforms on its own training partition. MLP folds reserve an inner early-stopping set before resampling. SMOTENC reconstructs raw time and snaps vehicle counts to observed values, then the Phase 1 feature transformer derives dependent features. Class-weighted SMOTENC derives weights from each augmented training partition. PCA and UMAP are fitted on a bounded real training sample for quality inspection. The full run can take several minutes or longer on CPU, with CatBoost accounting for much of the runtime.

The final reports link the metrics, data-quality audit and plots. The validation run records contain the effective hyperparameters, training counts, device and class weights. Checkpoints contain the Phase 1 input transformer and fitted estimator. Results in `phase2/full/metrics/frozen_selection.json` record the selection made before opening the test set.

