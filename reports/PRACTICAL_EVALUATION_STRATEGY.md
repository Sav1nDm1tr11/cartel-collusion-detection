# Practical Evaluation Strategy

## Role of the Model

The model should be treated as a risk-screening tool, not as an automatic legal
decision system. A positive prediction means that the tender deserves analyst
review. It is not evidence of guilt on its own.

The practical objective is therefore:

- rank suspicious tenders reliably enough for investigators;
- preserve recall for high-risk cartel behavior;
- keep precision high enough that analysts are not flooded by false alarms;
- explain which bidding, entity-history and procedure signals drove the risk.

## Validation Beyond Contest F1

F1 is useful for the contest because it balances precision and recall at one
threshold. In production, the quality assessment should include:

- PR-AUC: more stable than ROC-AUC for a 4% positive class;
- precision@K for analyst capacity, for example top 100, 250, 500 tenders per
  monitoring period;
- recall at fixed review budgets;
- segment metrics for cold-start suppliers, new winners, repeated co-bidding
  pairs, organizers and regions;
- threshold stability across folds and time periods;
- calibration curves, because probability values may be used for risk bands;
- false-positive audit by procurement experts.

The current run shows:

- OOF F1: `0.733725`;
- precision: `0.745463`;
- recall: `0.722351`;
- PR-AUC: `0.744877`;
- public contest score reported after the bad blend: `0.70198`;
- restored production candidate: `legacy_baseline_full_cv`.

## Realistic Validation Protocol

Use three validation views before claiming practical usefulness:

1. Standard stratified OOF.
   This checks average model quality and preserves comparability with the
   contest metric.

2. Time split.
   Train on earlier tenders and validate on later tenders. This simulates real
   deployment and catches temporal leakage, changing procurement behavior and
   stale company-history features.

3. Entity/cold-start split.
   Evaluate separately on tenders where supplier, winner or participant groups
   are rare or unseen in the training period. This checks whether the model can
   flag first-time entrants and not only memorize historical bad actors.

The model should be accepted for practice only if all three views remain
usable. A high stratified F1 with poor time-split or cold-start recall is not
sufficient.

## Operating Thresholds

Use at least three thresholds in practice:

- High-risk queue: high precision, small analyst workload.
- Review queue: balanced F1 threshold.
- Watchlist queue: lower threshold, used for monitoring repeated behavior over
  time rather than immediate investigation.

The contest submission uses the OOF-F1 threshold `0.387`, producing 506 positive
test predictions. Additional threshold/top-K submissions are stored in
`outputs/submission_candidates/` only for public-score probing; they should not
replace the documented production threshold unless public/private validation
confirms the change.

## Interpretation Requirements

For each flagged tender, provide:

- probability/risk score;
- risk band;
- top model features by SHAP or LightGBM contribution;
- key raw screens: participant count, bid gap, repeated co-bid pairs, winner
  history, organizer-supplier history, cold-start flags;
- nearest historical tenders with similar pattern, if available.

Analysts should be able to answer: "Was this flagged because of company
history, current bid geometry, repeated co-bidding, procedure timing, or a
combination?"

## Deployment Monitoring

Monitor monthly:

- number and share of flagged tenders;
- score distribution drift;
- entity overlap with training data;
- rate of cold-start tenders;
- regional/platform drift;
- analyst confirmation rate by risk band;
- false-positive themes.

Retrain when drift is material or after enough reviewed cases are available.
Do not add analyst labels directly without audit, because investigation labels
can be delayed and biased toward tenders the model already flagged.

## Current Conclusion

The restored legacy baseline is the best validated candidate in this workspace.
The broad extended feature set, including cold-start and coalition screens,
improves interpretability and diagnostics but did not improve full-CV quality.
For the next modelling iteration, prioritize:

- time-split validation;
- entity/cold-start validation as a first-class score;
- calibrated risk bands;
- compact expert-driven features rather than large automatic feature expansion;
- public/private threshold probing using one stable ranking.
