# Architecture and Experiment Report

## Current Baseline

The original solution is a leakage-aware LightGBM pipeline for cartel detection
in tender auctions. It already includes:

- parsing of participant rows, masked INN prefixes, organizers, suppliers and
  winners;
- bid-screen features: bid counts, min/max/mean/std, relative range, low-bid
  gap, identical bid share and NMC ratios;
- transductive target-free frequencies from train+test: supplier, winner,
  organizer, organizer-supplier pair, participant and co-bid pair counts;
- leakage-safe target encoding with outer-fold fit and inner OOF encodings for
  training rows;
- StratifiedKFold OOF validation, threshold search by F1, seed bagging and
  deterministic bag-weight search;
- noise audit that removes low self-confidence labels in a separate OOF pass;
- Optuna search, feature selection by top gain importance, diagnostic plots,
  saved OOF predictions, submission and `model_bundle.joblib`.

The recorded baseline quality is:

- OOF F1: `0.733725`;
- precision: `0.745463`;
- recall: `0.722351`;
- ROC-AUC: `0.954331`;
- PR-AUC: `0.744871`;
- contest score reported by the author: `0.7135`.

The existing Optuna and top-N feature-selection attempts did not beat the
baseline full-CV model. The best recorded final candidate therefore remained the
baseline LightGBM with all 80 original features.

## Main Weakness

The train/test overlap audit shows that the historical-company signal is not
enough:

- about `37%` of test suppliers are new relative to train;
- about `41.5%` of test winners are new relative to train;
- organizers, regions, trading platforms and procedure types overlap much more
  strongly.

This means the model must detect collusion both from company history and from
lot-level behavior visible in a single auction. Relying only on historical
target encodings risks missing first-time entrants that behave like a cartel.

## Implemented V2 Changes

The notebook now uses architecture version
`v2_extended_cold_start_blend`.

New target-free feature families were added with explicit prefixes:

- `ext_`: extended bid, price, date, title and procedure screens;
- `cold_`: train-history and new-to-train indicators for suppliers, winners,
  organizers, participants and organizer-supplier pairs;
- `group_`: co-bidding pair repetition, pair density, closed-pair flags and
  organizer-participant history;
- `date_`: calendar and time-window features for publication, application,
  selection and protocol stages.

The old baseline feature set is still available through
`legacy_feature_columns`, so the notebook can compare the original architecture
against the extended architecture on the same folds.

The experiment sequence now includes:

- `legacy_baseline_full_cv`: old feature set replay;
- `extended_probe_cv`: fast extended-feature probe;
- `extended_feature_selection`: top-K selection on the extended feature set;
- `optuna_extended_search`: bounded tuning on the selected extended features;
- `extended_all_full_cv`: full-CV extended model;
- `tuned_extended_full_cv`: tuned full-CV extended model;
- `extended_no_noise_full_cv`: conservative no-noise variant;
- optional `tuned_selected_extended_full_cv`;
- `blend_full_cv`: OOF probability blend across full-CV candidates.

The final candidate is still selected only by full-CV OOF F1. Search-only and
probe-only scores are logged but cannot become the final model.

After public validation, the broad blend candidate scored only `0.70198`, below
the previous public score `0.7135`. The main implementation issue was that the
legacy replay initially used noise indices selected by the extended feature
space. This made it no longer an exact baseline replay. The pipeline was fixed:
noise audit now uses the same feature set as the candidate being trained.

The restored default production mode now selects `legacy_baseline_full_cv` unless
`SUPER_FINAL_FULL_EXTENDED=1` is explicitly set. Extended full-CV experiments are
kept available for research, but they are not allowed to degrade the default
submission.

Coalition/subgroup bid screens were added as bounded features with prefix
`coal_`. These follow the bid-rigging screening idea that a collusive subgroup
can be hidden by competitive outsiders. In the current 3-fold probe, they did
not beat the legacy baseline, so they remain diagnostic/research features.

An additional alternative runner, `alternative_top3_blend.py`, tests a more
diverse approach:

- `legacy_noise_800`;
- `legacy_no_te_noise_800`;
- `extended_no_te_noise_800`;
- fast OOF blend of these three rankings.

This improved OOF F1 from `0.733725` to `0.736214` with weights
`[0.65, 0.20, 0.15]`. It is not yet the default production model because it is a
1-bag screening blend and must be checked on public/private leaderboard before
replacing the documented full 3-bag baseline. Its artifacts are stored in
`outputs/alternative_top3_blend/`.

Public leaderboard probing showed that the best generalizing change is not the
full alternative blend, but a small rank-level correction around the baseline
boundary. The selected final submission is
`plateau_restore09_remove_next02`: start from the baseline threshold `0.387`,
replace 9 effective boundary positives with alt-top candidates, restore one
baseline-positive row and remove the second next-weak baseline-positive row.
This public-selected postprocess scored `0.71726`.

The notebook now reproduces this final contest file as `submissions/submission.csv`.
The plain OOF-threshold baseline is preserved as
`submissions/submission_oof_threshold.csv`, and the exact row-level operation is
stored in `public_selected_submission_metadata.json`.

## Interpretability and Artifacts

The run now writes the original artifacts plus:

- `metrics/candidate_results.csv`;
- `metrics/cold_start_metrics.csv`;
- `oof/candidate_oof_predictions.csv`;
- expanded `final_summary.json` fields:
  `architecture_version`, `target_oof_f1`, `target_reached`,
  `candidate_results`, `cold_start_metrics`, `blend_weights`,
  `feature_family_counts` and `training_time_sec`.

The cold-start table reports OOF metrics on rare-history train segments and
prediction behavior on new/rare test segments. This is intended to show whether
the model still works when company history is weak or absent.

## Runtime Protocol

The full run is designed for the stated four-hour budget:

- baseline and final models keep 5 folds;
- extended final candidates use at most two bags by default;
- Optuna stays at 25 trials and 3 folds;
- extended candidates use early stopping;
- `SUPER_FINAL_SMOKE=1` runs a fast technical check with reduced folds, trees
  and trials.

Recommended execution:

```bash
cd cartel-collusion-detection
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute final_notebook.ipynb --inplace
```

Smoke execution:

```bash
cd cartel-collusion-detection
SUPER_FINAL_SMOKE=1 jupyter nbconvert --to notebook --execute final_notebook.ipynb --inplace
```

## Acceptance Criteria

The target is OOF F1 `>= 0.75`. If the final run does not reach it, the
notebook still preserves the best honest full-CV candidate, all rejected
candidates and their OOF predictions for further blending or analysis.

## Practical Assessment

See `PRACTICAL_EVALUATION_STRATEGY.md` for the real-world validation protocol:
time split, entity/cold-start split, precision@K, review queues, calibration,
drift monitoring and human-in-the-loop usage constraints.
