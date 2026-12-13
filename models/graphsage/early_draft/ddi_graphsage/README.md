# GraphSAGE draft for drug-pair interaction + effect typing

Rough-draft architecture. Four files, ~550 lines, runs end-to-end on `data/interim`.

```
ddi_graphsage/
  data.py     interim CSVs/parquet -> nodes, features, labelled pairs, hard negatives
  splits.py   train/val/test splitting, disjoint message/supervision edges, negatives
  model.py    relational GraphSAGE encoder + two-head symmetric pair decoder
  train.py    loss, training loop, metrics
```

```bash
pip install torch torch_geometric rdkit pandas pyarrow scikit-learn
python -m ddi_graphsage.train --data-dir /path/to/data/interim --split pair
python -m ddi_graphsage.train --data-dir /path/to/data/interim --split drug
```

## The two tasks

| Task | Head | Loss | Output |
| --- | --- | --- | --- |
| Do they interact? | `exist_head` | BCE over positives vs negatives | 1 logit |
| What kind? | `type_head` | BCE, masked to positives, per-class `pos_weight` | 19 logits |

The second task is **multi-label, not multi-class**. 25% of pairs in `edges_clean.parquet`
carry more than one `effect` value (up to 7), so independent sigmoids are correct and a
softmax would be wrong.

## What each file contributes

| File | Used as | How |
| --- | --- | --- |
| `edges_clean.parquet` | edges + labels | Collapsed to one row per unordered pair, `effect` becomes a 19-dim multi-hot |
| `cid_to_drug.csv` | node set | `drug_id` defines the 1,211 nodes that appear on edges |
| `cid_unqique.csv.csv` | node features | `parent_smiles` (falling back to `cid_smiles`) -> Morgan fingerprint + 10 descriptors |
| `removal_log.csv` | hard negatives | Pairs removed *only* by the `no_effect` rule: the source sentence says they did not affect each other |
| `edges_reduced.csv` | not used | Superseded by the parquet; raw CIDs, pre-cleaning |
| review/summary CSVs | not used | Documentation of the cleaning step, not model input |

Classes with fewer than `--min-pairs-per-class` pairs are dropped. At the default of 10
that removes `anaphylaxis` (6 pairs), leaving 19.

## Architecture

```
x_v  (1024-bit Morgan FP + 10 descriptors + missing-structure flag)
  |  Linear -> LayerNorm -> ReLU -> Dropout
  v
K=2 x RelationalSAGELayer:
    h_v <- h_v + LayerNorm( W_self h_v + sum_r  a_r * SAGEConv_r(h, E_r) )
    r ranges over the 19 effect relations + 1 "any interaction" relation
  v
z_v   drug embedding
  v
symmetric pair features:  [ z_u * z_v , |z_u - z_v| , z_u + z_v ]  -> MLP
  |-> exist_logit (1)
  |-> type_logits (19)
```

Three choices that matter:

**One SAGEConv per interaction type.** A plain homogeneous SAGE flattens the graph to
"interacts / does not", throwing away the labels you spent the cleaning pipeline
producing. Giving each effect its own aggregation weights lets a neighbour reached by a
bleeding-risk edge be read differently from one reached by an exposure edge. The extra
"any interaction" relation keeps the model working for drugs whose edges are all of a
type that happens to be sparse.

**Symmetric pair features.** Pairs are unordered, so the decoder input must satisfy
`f(u,v) == f(v,u)`. Hadamard product, absolute difference and sum all do; plain
concatenation does not, and using it trains the model to give one pair two different
answers.

**Molecular features, not learned embeddings per drug.** A `nn.Embedding` over 1,211
drug IDs would be simpler and would score better on the pair split, but it cannot say
anything about a drug with no training edges. Feature-driven aggregation is the whole
reason to use SAGE here: it keeps the cold-start case (`--split drug`) possible.

## Two evaluation settings

**`--split pair`** (transductive) holds out pairs. Every drug is seen during training.
Answers: "for two drugs already in the dataset, do they interact?"

**`--split drug`** (inductive, cold start) holds out *drugs*; a test pair must touch a
withheld drug, whose embedding comes from its structure alone. Answers: "here is a new
compound, what will it interact with?" Much harder, and the setting that matters if the
model is meant to generalise.

### Leakage controls

Two guards, both load-bearing:

1. **Disjoint message/supervision edges.** 30% of train pairs are supervision-only and
   are removed from the graph the encoder passes messages over. Without this the model
   reads the answer off the very edge it is scoring, and link-prediction numbers come out
   inflated.
2. **Val/test edges are never in the message graph**, in either split mode.

### A sampling trap worth knowing about

Drug degree in this graph is extremely skewed: median 4 edges, max 327. If negatives are
drawn uniformly they are mostly long-tail drugs, and the existence head learns
"low degree -> no interaction" instead of anything chemical. `sample_negatives` therefore
weights by degree.

In the cold-start split this backfires in a way that is easy to miss. Every *positive*
test pair there touches a withheld drug with zero edges in the message graph. If the
negatives are drawn from the whole node set, the two groups differ in connectivity
rather than in whether the drugs interact — and the degree shortcut then ranks every
cold-start pair *low*. Measured on this data, that produced a test AUC of **0.21**: not a
model that learned the inverse, a sampler that built an impossible task. Anchoring one
endpoint of each eval negative on the same withheld drugs fixed it (AUC 0.21 -> 0.59).

Worth re-checking whenever the sampler changes. An existence AUC meaningfully below 0.5
is almost always a split artifact, not a learning failure.

## Measured on this data

CPU, full-batch, 1024-bit fingerprints, defaults otherwise, single seed. Untuned — these
are here to show the thing trains and the metrics behave, not as results.

| | pair split | drug split (cold start) |
| --- | --- | --- |
| existence ROC-AUC | 0.896 | 0.600 |
| existence AP | 0.868 | 0.441 |
| existence AP, stated-no-effect negatives only | 0.998 | 0.977 |
| effect macro-AP | 0.788 | 0.376 |
| effect micro-F1 | 0.790 | 0.548 |
| epochs | 300 (val plateaued ~285) | early stop at 185 |

The gap between the two columns is the honest cost of cold start, and it is large: a new
compound with no interaction history is predicted from structure alone, and 2,048 bits of
Morgan fingerprint carry much less signal than a drug's position in the network. Expect
this gap to be the main thing any improvement has to attack.

Final-epoch train loss is 0.087 against a val existence AP of 0.843 — the model is
fitting the training pairs much harder than it generalises. More dropout, fewer hidden
units, or a larger `--disjoint-frac` are the levers to try first.

The near-perfect score against stated-no-effect negatives is suspicious rather than
good: there are only 109 such pairs and they are drawn from drugs that are heavily
studied (and so heavily connected), which likely makes them separable for the wrong
reason. Treat that row as diagnostic, not as a result.

**Watch macro-AP, not accuracy or micro-F1.** The classes are badly imbalanced:
`drug_exposure` covers 3,491 pairs, `hepatotoxicity` 39. Micro-averaged numbers stay
respectable while every rare class is being predicted as all-zero.

## Known limitations of this draft

- **Full-batch.** 1,211 nodes fits in memory comfortably, so there is no neighbour
  sampling. If the node set grows, switch to `NeighborLoader` — that is the sampling
  GraphSAGE is actually named for.
- **No multi-run variance.** Single seed. Graph link-prediction splits are high-variance;
  report mean ± std over 5 seeds before believing any number.
- **The type head is only trained on positives** and never calibrated. Probabilities are
  not comparable across classes at a fixed 0.5 threshold; tune per-class thresholds on
  validation.
- **Hard negatives are scarce** (109 pairs) and are split 80/10/10 like everything else,
  leaving ~11 in each eval set. Too few to carry much weight.
- **Training negatives are not anchored** the way eval negatives are, so the degree
  shortcut is still available during cold-start training. Masking some train drugs'
  edges each epoch would be the principled fix.
- **35 drugs carry a `flag`** in `cid_to_drug.csv` (combination, mixture, ambiguous
  isomer). They are treated as ordinary nodes here; consider excluding them.
- **No scaffold split.** Even the cold-start split can leak through near-identical
  analogues. A Bemis-Murcko scaffold split would be a stricter test.
