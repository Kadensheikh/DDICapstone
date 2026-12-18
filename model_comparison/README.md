# model_comparison

Shared setup for comparing the 4 DDI models (GraphSAGE, Siamese GIN, CatBoost, XGBoost) on the same data with the same scoring. The rules are in [EVAL_SPEC.md](EVAL_SPEC.md).

| Folder / file | What it is |
|---|---|
| `shared/data/` | Frozen copies of the split, type labels, drug list and class map, plus `CHECKSUMS.txt`. Made by `shared/build_shared_data.py`. |
| `shared/evaluate.py` | The one scoring script. Predictions CSV → `results/<model>_seed<k>.json`. |
| `shared/baselines.py` | Writes the two baseline prediction files (chance and popularity). |
| `shared/tests/` | Tests for the evaluator and baselines (hand-worked answers). |
| `graphsage/predict_graphsage.py` | GraphSAGE predictions from the saved seed-k model (no retraining). |
| `boosted/` | CatBoost and XGBoost: fingerprint features, fake-pair sampling, training, and the UI export. See [boosted/README.md](boosted/README.md). |
| `predictions/` | One CSV per model per seed. |
| `results/` | One JSON per model per seed. |

## Run everything for one seed (from the AICap folder)

```
set PY=ddi-gnn\.venv\Scripts\python.exe
%PY% model_comparison\shared\build_shared_data.py --seed 0
%PY% model_comparison\graphsage\predict_graphsage.py --seed 0
%PY% model_comparison\shared\baselines.py --seed 0
%PY% model_comparison\shared\evaluate.py --model graphsage --seed 0
%PY% model_comparison\shared\evaluate.py --model baseline_popularity --seed 0
%PY% model_comparison\shared\evaluate.py --model baseline_prior --seed 0
%PY% -m pytest model_comparison -q
```

For the boosted models, training writes the predictions CSV itself:

```
%PY% model_comparison\boosted\train.py --algo xgboost --seed 0
%PY% model_comparison\boosted\train.py --algo catboost --seed 0
%PY% model_comparison\shared\evaluate.py --model xgboost --seed 0
%PY% model_comparison\shared\evaluate.py --model catboost --seed 0
```

`boosted\export_ui.py --algo <algo> --seed 0` then writes the dense
`FrontEnd/json_category/<algo>/ddi_<algo>.json` the page reads. It takes 1–4 minutes.

## Verified on seed 0 (2026-11-30)

- The labels in `head_labels.csv` equal labels recomputed from `edges_clean.parquet` + `class_map.csv`: 6,460 pairs, 0 differing cells.
- The evaluator reproduces GraphSAGE's saved results: test AUROC 0.76285 / AUPRC 0.73607 (`config.json`), and all 7 head and system AUPRC/AUROC values in `head_config.json` to 4 decimals.
- `baseline_popularity` reproduces the notebook's degree baseline (0.5375 / 0.5390).

## Verified on seeds 0-2 (2026-12-16)

CatBoost and XGBoost were retrained leakage-free and scored through `evaluate.py`; see
[ADR 0001](../docs/adr/0001-retrain-boosted-models-leakage-free.md) for why, and for the
results table and its caveats. Both beat `baseline_popularity` by ~0.08
macro-F1 (mean over seeds 0-2; ~4x the seed SD) and both lose to GraphSAGE on Task A AUROC.

## Needed for seeds 1 and 2

`UWEC_Cluster/scripts/pairsplit2_seed{1,2}.csv`, plus a saved GraphSAGE encoder and class head per seed, in the same layout as `Artifacts/graphsage_merged_seed0/` and `Artifacts/head_seed0/`.

## Still missing from the comparison

- GraphSAGE seeds 1 and 2 (needs the server).
- **Siamese GIN: all three seeds.** It ships in the UI but has no predictions or results
  file here at all, so it appears in no comparison table.
