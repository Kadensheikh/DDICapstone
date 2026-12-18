# Evaluation spec: comparing the 4 DDI models

**For:** Kaden and Alex. **Status:** draft, 2026-11-30. Proposed by Kaden; needs Alex's agreement before anyone looks at test results.

**Models:** GraphSAGE (Kaden), Siamese GIN (Kaden), CatBoost (Alex), XGBoost (Alex).

**The idea:** every model trains on the same pairs, is tested on the same pairs, and hands over predictions in the same file format. One script (`shared/evaluate.py`) then scores every model in exactly the same way. A model's numbers only count if they come from that script.

---

## 1. Data: use these files, never re-split

Everything is in `model_comparison/shared/data/`. Check your copy against `CHECKSUMS.txt`.

| File | What it is |
|---|---|
| `pairsplit2_seed{k}.csv` | **The split.** One row per pair: `u, v` (rows of `drug_index.csv`), `drug_a, drug_b` (drug IDs), `split` (train/val/test), `label` (1 = documented interaction, 0 = fake pair). Seed 0: train 5,168 real; val 646 real + 646 fake; test 646 real + 646 fake. |
| `pair_classes.csv` | The 7 type labels (`c0`–`c6`) of all 6,460 real pairs. The same for every seed. |
| `drug_index.csv` | The 1,211 drugs: `row, drug_id, smiles`. `u`/`v` point into this file. |
| `class_map.csv` | The 20 effects → the 7 classes. |

The 7 classes, in this order: c0 Drug levels, c1 Bleeding, c2 CNS and breathing, c3 Blood pressure, c4 Electrolytes and glucose, c5 Heart rhythm, c6 Organ toxicity.

The data is the **merged** set (`edges_clean.parquet`: 1,211 drugs, 6,460 pairs), not the raw CID set.

**Seeds:** we run seeds 0, 1 and 2. For seed *k*, use `pairsplit2_seed{k}.csv` **and** set your model's own random seed to *k*. We report the mean ± standard deviation over the 3 runs.

## 2. Training rules

1. **Train only on `split == train` pairs.** Use val for early stopping and choosing hyperparameters. Do not touch test until your settings are final, and then run it once.
2. **Fake ("no interaction") training pairs:** the split file has none for train, so each model samples its own. Recipe (GraphSAGE's): draw random drug pairs, and throw out any pair that is a real pair (any of the 6,460, in any split) or a val/test fake pair. Use one fake pair per real training pair; drawing new ones each epoch is fine. Write down what you did.
3. **Never use as inputs:** the label sentences, section names, or effect labels. The type labels come from those sentences, so using them leaks the answer.
4. **Order must not matter:** the score for (A, B) must equal the score for (B, A). Use symmetric features, e.g. `fp_a + fp_b`, `fp_a * fp_b` and `|fp_a − fp_b|`, or score both orders and average them.
5. **Graph features** (degree, common neighbours, etc.) must be computed from **train pairs only**.
6. **Drug IDs as features:** avoid them. If you use them, say so next to your results.
7. **Type labels** for training come from `pair_classes.csv`, for train pairs only.

## 3. What each model hands over: the predictions file

One CSV per model per seed: `model_comparison/predictions/<model>_seed<k>.csv`

```
u,v,split,label,p_int,p_c0,p_c1,p_c2,p_c3,p_c4,p_c5,p_c6
44,182,test,1,0.91,0.88,0.05,0.10,0.02,0.03,0.01,0.00
```

- **Rows:** exactly the val and test pairs of the split file, real and fake (2,584 rows for seed 0). No train rows. Either order of `u, v` is fine.
- **`p_int`:** the model's probability that the two drugs interact (0 to 1).
- **`p_c0` … `p_c6`:** the probability of each type **given that the pair interacts**, P(type | interaction), 0 to 1. Fill them for every row, including fake pairs; the evaluator decides which rows to use. Several types can be high at once (multi-label).
- **Write the numbers at full precision** (at least 9 significant digits, e.g. pandas `float_format="%.9g"`). Rounding to 6 decimals turns near-certain pairs into ties at 1.0 and changes AUPRC: it moved GraphSAGE's test AUPRC from 0.7361 to 0.7350.
- A model that only learns types (trained on real pairs only) still needs `p_int`. Train a separate yes/no interaction classifier for it.
- `evaluate.py` refuses a file with missing, extra or duplicate pairs, empty values, or values outside 0–1.

## 4. How models are scored

**Task A: does the pair interact?** All test pairs (646 real + 646 fake), using `p_int`.
- AUROC and AUPRC (threshold-free).
- F1, precision, recall and accuracy at a threshold **chosen on val** (the one that maximizes val F1).

**Task B: which types, given a real interaction?** The 646 real test pairs, using `p_c0`–`p_c6`.
- **Macro-F1**: F1 for each class, then the plain average, so rare classes count as much as common ones.
- Micro-F1, per-class F1 / precision / recall / AUPRC / AUROC, and macro AUPRC.
- **Exact-match accuracy**: the predicted set of types equals the true set.
- **Hamming accuracy**: the share of the 7 yes/no type decisions that are right.
- Thresholds: **one per class, chosen on val** (the one that maximizes that class's val F1).

**Task C (secondary): the app's combined score.** All test pairs, using `p_int × p_c` per class; fake pairs count as having no type. Per-class AUPRC/AUROC and F1 at a val-chosen threshold.

**Why choose thresholds on val:** the test set is only used once, for the final numbers. Choosing a threshold on test would make every model look a little better than it really is.

## 5. Baselines (rows in the same table)

Both go through the same evaluator (`shared/baselines.py` writes their prediction files):

- **`baseline_prior` (chance):** `p_int` = 0.5 for every pair; each type = how common it is among train pairs. A model has to beat this to have learned anything.
- **`baseline_popularity`:** `p_int` = (number of train partners of A) × (number of train partners of B), scaled to 0–1. Each type = how often that type appears among the two drugs' training interactions (e.g. warfarin's interactions are mostly Bleeding). A model that doesn't beat this has mostly learned "popular drugs interact" and "warfarin means bleeding".

## 6. How the best model is chosen (fixed in advance)

- **Headline:** Task B test **macro-F1**, mean over seeds 0–2.
- **Tie-breaker** (if the means are within one standard deviation of each other): Task A test **AUPRC**.
- Everything else is reported, but doesn't change the choice.

## 7. Running it

From the `AICap` folder, using the project environment:

```
ddi-gnn/.venv/Scripts/python.exe model_comparison/shared/evaluate.py --model <model> --seed <k>
```

It reads `predictions/<model>_seed<k>.csv` and writes `results/<model>_seed<k>.json`.
