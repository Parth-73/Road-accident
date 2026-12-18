# Academic Evaluation Summary

## Problem statement

Predict initial accident-severity outcome (Slight Injury, Serious Injury, or
Fatal Injury) from information collectable at initial assessment. The system is
a research demonstration and must not be used for emergency triage.

## Methodology

The project uses the Ethiopian RTA dataset and a leakage-audited initial-
assessment feature set. Saved experiments include baseline and class-weighted
models, augmentation experiments, tuning, and later research phases. The local
demonstration uses the existing validation-selected Phase 1 class-weighted
XGBoost checkpoint and its fitted preprocessing pipeline.

## Verified saved results

- Phase 1 class-weighted XGBoost validation macro F1: **0.4723**.
- Full-study saved test comparison: Phase 1 weighted XGBoost macro F1 **0.4642**
  and 7/23 fatal cases detected.
- Phase 2 strong-overampling LightGBM test macro F1 **0.4587**.
- Phase 3 tuned LightGBM test macro F1 **0.4428**.

These are existing project artifacts, not newly generated or fabricated metrics.

## Demonstration verification

The API and Streamlit application were started locally. Three records from the
saved RTA CSV produced successful predictions, and an invalid vehicle count
(0) was rejected by Pydantic validation. The optional `results/final/`
artifact directory was absent. To avoid retraining or substituting an
unchecked final model, the API falls back to the saved Phase 1 checkpoint.

The optional final-report command is blocked by a raw RTA dataset SHA-256
mismatch in this checkout. This should be resolved by restoring/provisioning
the checksum-matching source data, not by weakening integrity checks.

## Limitations

The prediction is based on historical observational data and cannot establish
causality. Severe-class performance is limited, with substantial uncertainty
and a small fatal-injury test sample. Missing fields, category coding,
dataset/location shift, and changing reporting practices can affect predictions.

## Future scope

Future work could validate on a separately collected current dataset, add
calibrated uncertainty and clearer abstention behavior, improve fatal-injury
recall, and conduct prospective and fairness evaluations before any operational
use.
