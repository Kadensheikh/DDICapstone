# CatBoost and XGBoost, rebuilt leakage-free

The earlier boosted models used the effect label as an input and so leaked the answer (99.44% accuracy against a 99.32% majority-class baseline). These are rebuilt from scratch to follow `../EVAL_SPEC.md`. The old attempt stays in `Github_repo/models/*_evaluation_edges_clean/` as a record.

Run: `python model_comparison/boosted/train.py --algo {catboost,xgboost} --seed {0,1,2}`, then `python model_comparison/shared/evaluate.py --model <algo> --seed <k>`.

## Inputs

Only the molecules. Each drug is a 1024-bit Morgan fingerprint (radius 2, from the SMILES in `drug_index.csv`). A pair (A, B) becomes 3072 features: `fp_A | fp_B`, `fp_A & fp_B`, `fp_A ^ fp_B`. These are exactly symmetric, so score(A, B) == score(B, A). No drug IDs, label sentences, section names or effect labels, and no graph features.

## Heads

Eight separate binary boosters per run:

- `int` (P(interact)): the train real pairs (label 1) plus one fake pair per real train pair (label 0).
- `c0`..`c6` (P(type | interaction)): the train real pairs only, target = `pair_classes.csv` column `ck`. Fakes are left out on purpose, so each head learns the type given an interaction, as EVAL_SPEC section 3 requires.

Each is trained only on `split == "train"` rows of `pairsplit2_seed{k}.csv`. The type heads are scored on every val/test row, fakes included.

## Fake training pairs (EVAL_SPEC section 2.2)

`negatives.sample_fake_train_pairs`: draw random drug pairs (`numpy.random.default_rng(seed)`, uniform over the 1211 drugs, stored with the smaller row first), and discard any pair that is a self-pair, a duplicate, one of the 6,460 real pairs (any split), or one of the val/test fakes. Keep drawing until there are as many fakes as real train pairs (5,168 for seed 0). Drawn once per run, not per epoch. The sampler's seed is the run's seed.

## Hyperparameters

Fixed in advance; not tuned, and val was not used to choose them.

| | CatBoost | XGBoost |
|---|---|---|
| trees | `iterations=600` | `n_estimators=600` |
| depth | `depth=6` | `max_depth=6` |
| learning rate | 0.05 | 0.05 |
| other | `verbose=False` | `tree_method="hist"` |
| seed | `random_seed=k` | `random_state=k` |

No early stopping, no class weights; everything else is the library default. Seeds 0, 1, 2 (split file, fake-pair sampler and booster all use *k*).

## Output

`../predictions/<algo>_seed<k>.csv`: the val+test pairs only, columns `u,v,split,label,p_int,p_c0..p_c6`, written with `%.9g`.
