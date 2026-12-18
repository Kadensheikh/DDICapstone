# 0001 — Retrain CatBoost and XGBoost leakage-free

**Date:** 2026-12-16
**Status:** Accepted

## Context

The capstone compares four DDI models in one UI. GraphSAGE and Siamese GIN already
shipped as dense score files. CatBoost and XGBoost existed only as the artifacts in
`Github_repo/models/{catboost,xgboost}_evaluation_edges_clean/`, and the plan was to
convert those to the UI format.

Inspecting the artifacts before writing any code showed they could not be converted,
for two independent reasons.

**They leaked the target.** `*_metrics.json` lists the input features, which include
`interaction_label`, `effect` and `section`, against the target `no_effect`. Those
columns encode the answer. The reported 99.44% accuracy sits on top of a 99.32%
majority-class baseline (49,500 of 49,841 rows), so the models learned almost nothing
beyond "say no_effect", and what they did learn came from the label. This violates
`model_comparison/EVAL_SPEC.md` §2 rules 3, 4 and 6.

**They emit no probability.** The prediction CSVs carry only a 0/1
`predicted_no_effect` column. The UI needs a graded score per class, and the project's
scoring (`shared/evaluate.py`) needs ranked probabilities to compute AUROC and
macro-F1. A hard 0/1 cannot produce either.

Coverage was also 2,914 of 732,655 pairs (0.398%), because the feature rows only exist
for pairs whose answer is already known.

## Decision

Retrain both models from scratch, leakage-free, rather than convert the artifacts.

- **Features:** Morgan/ECFP4 fingerprints (1024 bits) per drug from SMILES, combined
  per pair with bitwise OR, AND and XOR. Those three are symmetric by construction, so
  pair (u,v) and (v,u) give identical features with no floating-point drift. No
  column derived from the label, the effect text, or the section.
- **Negatives:** fake pairs sampled from the complement of the positive set, per
  EVAL_SPEC §2.2, seeded and deduplicated.
- **Heads:** 8 per model — one `int` head (does this pair interact) trained on real
  pairs plus fakes, and seven per-class heads (`c0`–`c6`) trained on real pairs only.
- **Seeds:** 0, 1, 2 for both models, scored through the shared `evaluate.py` like
  every other model.
- **Hyperparameters:** fixed in advance; not tuned, and val was not used to choose
  them. 600 trees, depth 6, learning rate 0.05, no class weighting. These differ from
  the originals, which used depth 8 with balanced class weights (CatBoost) and
  `scale_pos_weight` 165.5 (XGBoost); only tree count, learning rate and
  `tree_method` carried over.
- **Shipped file:** the UI loads seed 0 of the three, not a seed average.

The leaking artifacts stay in `Github_repo/` untouched, as the record of the earlier
attempt.

The UI stores `round(p_int * p_c * 100)` per class — the combined score, not raw `p_c`.
This matches the two already-shipped models: a check of 1.4M class-versus-interaction
comparisons in GraphSAGE and GIN found zero cases of a class value exceeding its pair's
interaction value, which is only possible under the combined form.

## Consequences

Both retrained models beat the popularity baseline by about 0.08 macro-F1 (mean over seeds 0-2),
roughly four times the seed standard deviation, so they are learning real signal from
structure alone:

| model | seeds | macro-F1, mean ± SD over seeds 0-2 | micro-F1 | exact-match | Task A AUROC |
|---|---|---|---|---|---|
| baseline_prior | 3 | 0.2614 ± 0.0033 | 0.2865 | 0.0000 | 0.5000 |
| baseline_popularity | 3 | 0.6699 ± 0.0226 | 0.7488 | 0.6099 | 0.5359 |
| graphsage | **1** | 0.7218 | 0.7688 | 0.6192 | 0.7629 |
| catboost | 3 | 0.7455 ± 0.0267 | 0.7967 | 0.6538 | 0.6061 |
| xgboost | 3 | 0.7518 ± 0.0195 | 0.8008 | 0.6579 | 0.6168 |

**This table is not a ranking, and must not be presented as one.** Three reasons:

1. GraphSAGE has one seed against the boosters' three, so its figure carries no error bar.
2. Siamese GIN has no evaluation run at all — it is in the UI but absent from this table.
3. The boosters lead on the §6 headline but lose badly on Task A AUROC (~0.61 vs 0.763).
   They are better at *typing* an interaction and worse at *detecting* one. Fingerprints
   describe molecules; the graph models see the interaction network.

The gap between catboost and xgboost (0.006) is inside seed noise and means nothing.

Cost: xgboost trains in 32–38s per seed, catboost in 166–174s. Exporting a UI file takes
1–4 minutes. Both depend on `catboost`, `xgboost` and `rdkit`; installing them added
packages only and downgraded nothing in the GNN environment.

## Open

Closing the comparison needs the university GPU server, which this work could not reach:
GraphSAGE seeds 1 and 2, and all three GIN runs, through `shared/evaluate.py`.
