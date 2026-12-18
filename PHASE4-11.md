# Phases 4–11 and final study

Use Python 3.11 and install the pinned packages with `pip install -r requirements.txt`. The original RTA checksum and split manifest are validated before each stage. Existing Phase 1–3 artifacts are inputs to the final comparison.

```powershell
python -m pytest -q
python run_pipeline.py --stage remaining-experiments --smoke-test
python run_pipeline.py --stage remaining-experiments
```

Each phase also runs separately with `--stage phase4` through `--stage phase11`. Configuration and budgets are in `configs/phase4.yaml` through `configs/phase11.yaml`. Resume a phase by repeating its command. Compatible completed fitted experiments are reused, and individual failures are logged. The British collision file is downloaded from the official DfT URL and verified by checksum. An offline run can use the same checksum-verified CSV saved as `data/external/stats19_collision_2024.csv`.

The final-report command freezes the seed-42 validation leader and then scores it retrospectively on the saved RTA test set. For model selection it uses macro F1 followed by balanced accuracy, fatal F1 and fatal recall. Repeated seeds estimate variation. All statistical comparisons use the same record identities. Phase 11 transfer settings have their own harmonized schema and fixed British holdout.

Full outputs live in `results/phase4/` through `results/phase11/` and `results/final/`. Smoke outputs are isolated under `results/remaining_smoke/`. See `reports/final_experimental_report.md` and its PDF companion for the final synthesis. The demo runs locally using the frozen checkpoint, FastAPI and Streamlit. See [backend setup and API usage](backend/README.md).

