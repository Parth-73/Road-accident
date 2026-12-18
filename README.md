# Road Accident Severity Prediction

## Working local demonstration

The preferred saved Phase 1 benchmark is the class-weighted XGBoost checkpoint:
`models/xgboost__class_weighted.joblib`. It has 0.4723 validation macro F1 in the
saved metrics. The FastAPI demo loads this checkpoint directly when
`results/final/` has not been generated.

> The optional `final-report` stage is currently blocked in this checkout by a
> raw dataset SHA-256 mismatch. The mismatch is not silently bypassed or repaired;
> the local API fallback uses the existing checkpoint and dataset for the demo.

From PowerShell, using the prepared Python 3.11 environment:

```powershell
cd D:\Projects\SIP-II\road-accident-severity-prediction
C:\Users\parth\anaconda3\envs\discourse-research\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd D:\Projects\SIP-II\road-accident-severity-prediction
C:\Users\parth\anaconda3\envs\discourse-research\python.exe -m streamlit run frontend/app.py --server.headless true --server.port 8501
```

Open `http://localhost:8501` for Streamlit and `http://127.0.0.1:8000/docs`
for FastAPI. API endpoints are `GET /health`, `GET /model`, and `POST /predict`.

For a normal Python 3.11 environment, install `-r requirements.txt`, activate
the environment, and replace the executable above with `python`.

Phase 1 estimates slight, serious and fatal injury severity at the initial assessment of an Addis Ababa traffic accident. It implements nine independently written baselines, from a most-frequent reference to boosted trees and a PyTorch MLP.

## Run

From this project directory with Conda:

```bash
conda env create -f environment.yml
conda activate road-accident-ml
python -m pytest -q
python run_pipeline.py --stage all --smoke-test
python run_pipeline.py --stage all
```

With Python 3.11 already installed, use `python -m pip install -r requirements.txt` in a virtual environment. PyTorch automatically selects CUDA if the installed wheel and driver support it. The other baselines use CPU execution with four configurable threads. Run commands from the directory containing `run_pipeline.py`.

```bash
python run_pipeline.py --stage download
python run_pipeline.py --stage eda
python run_pipeline.py --stage preprocess
python run_pipeline.py --stage train --model xgboost
python run_pipeline.py --stage train --model catboost
python run_pipeline.py --stage train --model mlp
python run_pipeline.py --stage evaluate
python run_pipeline.py --stage report
```

`--stage train` without a model trains all baselines. Individual training commands write model-specific checkpoints. Evaluation aggregates available checkpoints and the report lists missing fits. Use `--smoke-test` on every stage when running them individually for smoke testing. Smoke mode uses a stratified 1,500-row subset, two-fold CV, and reduced tree and MLP schedules. It saves figures, reports and checkpoints under `smoke/`.

## Data and evaluation

The downloader uses the original `RTA Dataset.csv` from the specified GitHub repository and validates its SHA-256 before reading it. The dataset was published by Tarikwa Tesfa Bedane under CC BY 4.0. [GitHub mirror](https://github.com/Picklerick9899/Road-Traffic-Severity-Prediction/blob/main/RTA%20Dataset.csv) · [Original publication](https://doi.org/10.17632/xytv86278f.2).

Recorded casualty details, casualty count, assigned cause, vehicle defects, and reconstructed vehicle and pedestrian movements are excluded from modeling. The full audit covers all 32 columns. Stable target IDs are 0 for Slight Injury, 1 for Serious Injury and 2 for Fatal Injury. The same stratified 70/15/15 split is shared across models. Validation macro F1 ranks the models, followed by balanced accuracy and fatal recall for ties. Test metrics stay in validation rank order. CV uses training records, and class weights and fitted preprocessing are estimated separately inside each fold.

## Artifacts

- `notebooks/` contains exploratory, preprocessing and baseline walkthroughs.
- `data/splits/` contains zero-based raw row indices, identifying metadata and class counts.
- `reports/` contains the dataset profile, leakage audit, preprocessing details and baseline report.
- `results/metrics/` contains both validation and test metrics. `results/figures/` contains PNG and PDF figures.
- `results/predictions/` contains test predictions and probability columns for each model and experiment.
- `models/` contains trusted local joblib bundles with the fitted preprocessing pipeline and classifier. Each preprocessor accepts a DataFrame of the original assessment columns. The model stores its class order. Load checkpoints only from trusted sources.

For example, to score a DataFrame named `assessment_rows` with the standard LightGBM checkpoint.

```python
import joblib
from src.evaluate import align_probabilities
from src.train import model_input

bundle = joblib.load("models/lightgbm__standard.joblib")
features = model_input("lightgbm", bundle["preprocessor"].transform(assessment_rows))
classifier = bundle["model"]
probabilities = align_probabilities(classifier.predict_proba(features), classifier.classes_)
```

Training times include preprocessing and fit, excluding cross-validation and evaluation. Inference measures a full split batch including preprocessing, class predictions and probabilities. MLP stores CPU-backed weights for portability. The manifest fingerprints the original bytes and split settings, and evaluation checks checkpoint compatibility.


## Phase 2

See [Phase 2 augmentation](PHASE2.md) for the imbalance experiments, execution commands and artifacts.

## Phase 3

See [Phase 3 Optuna tuning](PHASE3.md) for the training-only hyperparameter search and reproduction commands.

## Phases 4-11

See [remaining experiments and inference demo](PHASE4-11.md) for methodology, commands and artifacts.
