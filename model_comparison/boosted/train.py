import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so features/negatives import when run as a script

from features import drug_fingerprints, pair_features   # noqa: E402
from negatives import sample_fake_train_pairs   # noqa: E402
from evaluate import CLASS_COLS, ROOT, load_classes, load_split   # noqa: E402

HEADS = ["int", *CLASS_COLS]
P_COLS = [f"p_{h}" for h in HEADS]


def fit_models(algo, split, classes, fp, seed, trees=600):
    if algo == "catboost":
        new = lambda: CatBoostClassifier(iterations=trees, depth=6, learning_rate=0.05, random_seed=seed, verbose=False)
    elif algo == "xgboost":
        new = lambda: XGBClassifier(n_estimators=trees, max_depth=6, learning_rate=0.05, tree_method="hist", random_state=seed)
    else:
        raise ValueError(f"unknown algo {algo!r}")   # a typo must not silently train the other booster

    real = split[split["split"] == "train"].merge(classes, on=["u", "v"])
    fake = sample_fake_train_pairs(split, classes, len(real), seed)
    both = pd.concat([real, fake])
    int_label = np.r_[np.ones(len(real)), np.zeros(len(fake))].astype(int)

    models = {"int": new().fit(pair_features(fp, both["u"].to_numpy(), both["v"].to_numpy()), int_label)}
    x_real = pair_features(fp, real["u"].to_numpy(), real["v"].to_numpy())
    for c in CLASS_COLS:   # real pairs only, so each head learns P(type | interaction)
        models[c] = new().fit(x_real, real[c].to_numpy())
    return models


def predict_frame(models, rows, fp):
    x = pair_features(fp, rows["u"].to_numpy(), rows["v"].to_numpy())
    probs = {p: models[h].predict_proba(x)[:, 1] for p, h in zip(P_COLS, HEADS)}
    return rows.assign(**probs)


def write_predictions(df, path):
    df.to_csv(path, index=False, float_format="%.9g")


def main(algo, seed):
    split = load_split(seed)
    fp = drug_fingerprints()
    models = fit_models(algo, split, load_classes(), fp, seed)
    path = ROOT / "predictions" / f"{algo}_seed{seed}.csv"
    write_predictions(predict_frame(models, split[split["split"] != "train"], fp), path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["catboost", "xgboost"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    print(main(args.algo, args.seed))
