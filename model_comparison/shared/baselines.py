"""Write prediction files for the two baselines in EVAL_SPEC.md section 5.

Usage (from the AICap folder):
    ddi-gnn/.venv/Scripts/python.exe model_comparison/shared/baselines.py --seed 0

baseline_prior       p_int = 0.5 for every pair; type k = share of train pairs with type k.
                     Pure chance: learns nothing about the two drugs.
baseline_popularity  p_int = deg(A) * deg(B) on the train graph, scaled to 0-1.
                     type k = how often type k appears among A's and B's train interactions
                     (smoothed towards the overall share, so drugs with few train pairs
                     fall back to the prior).
Both use train pairs only, so nothing from val or test leaks in.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so evaluate.py is found from any folder
from evaluate import CLASS_COLS, N_CLASSES, ROOT, load_classes, load_split

SMOOTHING = 1.0   # how many "prior" pairs each drug's type counts start with


def train_type_counts(split: pd.DataFrame, classes: pd.DataFrame, n_drugs: int):
    """Per drug: number of train pairs (deg) and number of train pairs with each type."""
    train = split[(split["split"] == "train") & (split["label"] == 1)].merge(classes, on=["u", "v"])
    deg = np.bincount(np.r_[train["u"], train["v"]], minlength=n_drugs).astype(float)
    type_counts = np.zeros((n_drugs, N_CLASSES))
    for k, col in enumerate(CLASS_COLS):
        y = train[col].to_numpy().astype(float)
        type_counts[:, k] = (np.bincount(train["u"], weights=y, minlength=n_drugs)
                             + np.bincount(train["v"], weights=y, minlength=n_drugs))
    prior = train[CLASS_COLS].mean().to_numpy()
    return deg, type_counts, prior


def make_baselines(split: pd.DataFrame, classes: pd.DataFrame, n_drugs: int) -> dict[str, pd.DataFrame]:
    deg, type_counts, prior = train_type_counts(split, classes, n_drugs)
    rows = split[split["split"].isin(["val", "test"])][["u", "v", "split", "label"]].reset_index(drop=True)
    u, v = rows["u"].to_numpy(), rows["v"].to_numpy()

    chance = rows.copy()
    chance["p_int"] = 0.5
    for k in range(N_CLASSES):
        chance[f"p_c{k}"] = prior[k]

    popular = rows.copy()
    popularity = deg[u] * deg[v]
    popular["p_int"] = popularity / popularity.max()
    pair_deg = deg[u] + deg[v]
    for k in range(N_CLASSES):
        popular[f"p_c{k}"] = (type_counts[u, k] + type_counts[v, k] + SMOOTHING * prior[k]) / (pair_deg + SMOOTHING)
    return {"baseline_prior": chance, "baseline_popularity": popular}


def main(seed: int) -> None:
    n_drugs = len(pd.read_csv(ROOT / "shared" / "data" / "drug_index.csv"))
    out_dir = ROOT / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in make_baselines(load_split(seed), load_classes(), n_drugs).items():
        path = out_dir / f"{name}_seed{seed}.csv"
        df.to_csv(path, index=False, float_format="%.9g")
        print(f"wrote {path.relative_to(ROOT.parent)} ({len(df)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write baseline prediction files.")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
