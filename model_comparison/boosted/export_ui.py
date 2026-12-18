import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so features/train import when run as a script

from features import N_DRUGS, drug_fingerprints, pair_features   # noqa: E402
from train import HEADS, fit_models, predict_frame   # noqa: E402
from evaluate import CLASS_COLS, CLASS_NAMES, PROB_COLS, ROOT, check_and_align, load_classes, load_split   # noqa: E402

PAIR_ORDER = ("rows i<j of drugs.json, row-major upper triangle; index(i,j) = i*n - i*(i+1)/2 + (j-i-1); "
              "values for the pair start at index*values_per_pair")


def combined_threshold(val):
    y = val[CLASS_COLS].to_numpy().astype(bool)
    s = np.round(val["p_int"].to_numpy()[:, None] * val[PROB_COLS[1:]].to_numpy() * 100)   # what the page stores
    keep = y.any(axis=0)   # an empty class would score F1 0 at every cut-off
    s, y = s[:, keep], y[:, keep]
    f1 = []
    for cut in range(101):
        pred = s >= cut
        f1.append(np.mean(2 * (pred & y).sum(axis=0) / (pred.sum(axis=0) + y.sum(axis=0))))
    return int(np.argmax(f1))


def all_pair_scores(models, fp, chunk=20000):
    u, v = np.triu_indices(len(fp), k=1)   # row-major upper triangle is pair_order
    out = np.full((len(u), 8), 255, np.uint8)   # a skipped chunk stays 255, which the max <= 100 check catches
    for start in range(0, len(u), chunk):   # the full feature matrix would be ~2 GB
        rows = slice(start, start + chunk)
        x = pair_features(fp, u[rows], v[rows])
        p = np.column_stack([models[h].predict_proba(x)[:, 1] for h in HEADS])
        p[:, 1:] *= p[:, [0]]   # the page shows p_int * p_class, not p_class
        out[rows] = np.round(p * 100)
    return out.ravel()


def build_document(algo, seed, scores, threshold):
    results = json.loads((ROOT / "results" / f"{algo}_seed{seed}.json").read_text(encoding="utf-8"))
    name = {"catboost": "CatBoost", "xgboost": "XGBoost"}[algo]
    return {
        "model_id": f"{algo}_v2",
        "model": f"{name} on Morgan fingerprints + multi-label type head (merged data, seed {seed}, pairsplit2)",
        "created": date.today().isoformat(),
        "n_drugs": N_DRUGS,
        "classes": CLASS_NAMES,
        "values_per_pair": 8,
        "value_names": ["interaction", *CLASS_NAMES],
        "scale": 100,
        "threshold": threshold,
        "threshold_source": "chosen on val: the one cut-off on the combined score that maximizes the mean F1 over the 7 types",
        "pair_order": PAIR_ORDER,
        "test_metrics": {"test_auroc": round(results["task_a"]["test"]["auroc"], 3),
                         "head_test_macro_auprc": round(results["task_b"]["macro_auprc"], 3)},
        "scores": scores.tolist(),
    }


def main(algo, seed):
    split, classes = load_split(seed), load_classes()
    fp = drug_fingerprints()
    models = fit_models(algo, split, classes, fp, seed)
    val = check_and_align(predict_frame(models, split[split["split"] != "train"], fp), split, classes).query("split == 'val'")
    threshold = combined_threshold(val)
    assert threshold >= 10, f"threshold {threshold} would flag nearly every pair; the val scores look broken"
    scores = all_pair_scores(models, fp)
    # "frontend" in the GitHub repo, "FrontEnd" in the working tree
    frontend = next(p for p in (ROOT.parent / "frontend", ROOT.parent / "FrontEnd") if p.is_dir())
    path = frontend / "json_category" / algo / f"ddi_{algo}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = build_document(algo, seed, scores, threshold)
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    print(path, "threshold", threshold, "scores", len(scores))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["catboost", "xgboost"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    main(args.algo, args.seed)
