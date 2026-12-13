"""Score one model's predictions file the same way for every model (see EVAL_SPEC.md).

Usage (from the AICap folder):
    ddi-gnn/.venv/Scripts/python.exe model_comparison/shared/evaluate.py --model graphsage --seed 0

Reads   model_comparison/predictions/<model>_seed<k>.csv
Writes  model_comparison/results/<model>_seed<k>.json

The functions below take plain arrays / DataFrames, so the tests in
shared/tests/ can check them on tiny examples whose answers are worked out by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]          # model_comparison/
DATA = ROOT / "shared" / "data"
N_CLASSES = 7
CLASS_COLS = [f"c{k}" for k in range(N_CLASSES)]
PROB_COLS = ["p_int"] + [f"p_c{k}" for k in range(N_CLASSES)]
CLASS_NAMES = ["Drug levels", "Bleeding", "CNS and breathing", "Blood pressure",
               "Electrolytes and glucose", "Heart rhythm", "Organ toxicity"]


# ---------------------------------------------------------------- loading and checking

def load_split(seed: int) -> pd.DataFrame:
    s = pd.read_csv(DATA / f"pairsplit2_seed{seed}.csv", usecols=["u", "v", "split", "label"])
    return _sorted_pairs(s)


def load_classes() -> pd.DataFrame:
    return _sorted_pairs(pd.read_csv(DATA / "pair_classes.csv", usecols=["u", "v"] + CLASS_COLS))


def _sorted_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Put the smaller drug row in u, so (5, 2) and (2, 5) are the same pair."""
    df = df.copy()
    u, v = df["u"].to_numpy(), df["v"].to_numpy()
    df["u"], df["v"] = np.minimum(u, v), np.maximum(u, v)
    return df


def check_and_align(pred: pd.DataFrame, split: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Return one row per val/test pair with the truth (split, label, c0..c6) and the
    model's probabilities. Raise ValueError if the predictions file breaks any rule."""
    missing_cols = [c for c in ["u", "v"] + PROB_COLS if c not in pred.columns]
    if missing_cols:
        raise ValueError(f"predictions file is missing columns: {missing_cols}")
    pred = _sorted_pairs(pred)
    probs = pred[PROB_COLS]
    if probs.isna().any().any():
        raise ValueError("predictions contain empty (NaN) values")
    if ((probs < 0) | (probs > 1)).any().any():
        raise ValueError("predictions must be probabilities between 0 and 1")
    if pred.duplicated(["u", "v"]).any():
        raise ValueError("the same pair appears more than once in the predictions")

    truth = split[split["split"].isin(["val", "test"])]
    merged = truth.merge(pred[["u", "v"] + PROB_COLS + (["label"] if "label" in pred else [])],
                         on=["u", "v"], how="outer", indicator=True, suffixes=("", "_pred"))
    n_missing = int((merged["_merge"] == "left_only").sum())
    n_extra = int((merged["_merge"] == "right_only").sum())
    if n_missing or n_extra:
        raise ValueError(f"predictions must cover exactly the val+test pairs: "
                         f"{n_missing} missing, {n_extra} not in val/test")
    if "label_pred" in merged and (merged["label_pred"] != merged["label"]).any():
        raise ValueError("the 'label' column in the predictions disagrees with the split file")

    merged = merged.drop(columns=["_merge"] + (["label_pred"] if "label_pred" in merged else []))
    merged = merged.merge(classes, on=["u", "v"], how="left")
    merged[CLASS_COLS] = merged[CLASS_COLS].fillna(0).astype(int)   # fake pairs have no type
    return merged


# ---------------------------------------------------------------- metric helpers

def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """The score cut-off that gives the highest F1 on (y, s). Predict 1 when s >= threshold."""
    if y.sum() == 0:
        return float("inf")      # nothing to find: never predict this class
    precision, recall, thresholds = precision_recall_curve(y, s)
    p, r = precision[:-1], recall[:-1]          # the last point has no threshold
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    """Threshold-free (AUROC, AUPRC) and at-threshold (F1, precision, recall, accuracy) scores."""
    pred = s >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both_classes = 0 < y.sum() < len(y)
    return {
        "auroc": float(roc_auc_score(y, s)) if both_classes else None,
        "auprc": float(average_precision_score(y, s)) if y.sum() else None,
        "threshold": float(threshold),
        "f1": f1, "precision": precision, "recall": recall,
        "accuracy": float((pred == (y == 1)).mean()),
        "n": int(len(y)), "n_positive": int(y.sum()),
    }


def multilabel_metrics(Y: np.ndarray, P: np.ndarray) -> dict:
    """Set-level scores for 0/1 matrices Y (truth) and P (predicted), shape (pairs, classes)."""
    tp = int((Y & P).sum())
    fp = int((~Y & P).sum())
    fn = int((Y & ~P).sum())
    micro_p = tp / (tp + fp) if tp + fp else 0.0
    micro_r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "micro_f1": 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0,
        "exact_match_accuracy": float((Y == P).all(axis=1).mean()),
        "hamming_accuracy": float((Y == P).mean()),
    }


# ---------------------------------------------------------------- the three tasks

def task_a(df: pd.DataFrame) -> dict:
    """Interaction yes/no on all val/test pairs, threshold chosen on val."""
    val, test = df[df["split"] == "val"], df[df["split"] == "test"]
    thr = best_f1_threshold(val["label"].to_numpy(), val["p_int"].to_numpy())
    return {"val": binary_metrics(val["label"].to_numpy(), val["p_int"].to_numpy(), thr),
            "test": binary_metrics(test["label"].to_numpy(), test["p_int"].to_numpy(), thr)}


def _per_class(val: pd.DataFrame, test: pd.DataFrame, score) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Per-class metrics with a val-chosen threshold. score(df, k) gives the class-k scores."""
    rows, y_test, p_test = [], [], []
    for k in range(N_CLASSES):
        yv, sv = val[f"c{k}"].to_numpy(), score(val, k)
        yt, st = test[f"c{k}"].to_numpy(), score(test, k)
        thr = best_f1_threshold(yv, sv)
        rows.append({"class": CLASS_NAMES[k], **binary_metrics(yt, st, thr)})
        y_test.append(yt == 1)
        p_test.append(st >= thr)
    return rows, np.column_stack(y_test), np.column_stack(p_test)


def _summary(rows: list[dict]) -> dict:
    """Macro averages over the classes that have at least one test positive (all 7 in the
    real data; the check matters only for tiny test examples)."""
    scored = [r for r in rows if r["n_positive"] > 0 and r["auroc"] is not None]
    return {"macro_f1": float(np.mean([r["f1"] for r in scored])),
            "macro_auprc": float(np.mean([r["auprc"] for r in scored])),
            "macro_auroc": float(np.mean([r["auroc"] for r in scored])),
            "classes_scored": len(scored)}


def task_b(df: pd.DataFrame) -> dict:
    """Types of real interactions: real val/test pairs only, P(type | interaction)."""
    real = df[df["label"] == 1]
    rows, Y, P = _per_class(real[real["split"] == "val"], real[real["split"] == "test"],
                            lambda d, k: d[f"p_c{k}"].to_numpy())
    return {**_summary(rows), **multilabel_metrics(Y, P), "per_class": rows}


def task_c(df: pd.DataFrame) -> dict:
    """The app's combined score p_int * p_c on all val/test pairs (fake pairs have no type)."""
    rows, _, _ = _per_class(df[df["split"] == "val"], df[df["split"] == "test"],
                            lambda d, k: (d["p_int"] * d[f"p_c{k}"]).to_numpy())
    return {**_summary(rows), "per_class": rows}


def evaluate(pred: pd.DataFrame, split: pd.DataFrame, classes: pd.DataFrame) -> dict:
    df = check_and_align(pred, split, classes)
    return {"n_rows": int(len(df)), "task_a": task_a(df), "task_b": task_b(df), "task_c": task_c(df)}


# ---------------------------------------------------------------- command line

def print_summary(name: str, res: dict) -> None:
    a, b, c = res["task_a"]["test"], res["task_b"], res["task_c"]
    print(f"== {name}  ({res['n_rows']} val+test rows)")
    print(f"Task A (interaction, test): AUROC {a['auroc']:.4f}  AUPRC {a['auprc']:.4f}  "
          f"F1 {a['f1']:.4f} @ {a['threshold']:.3f}")
    print(f"Task B (types | interaction, test): macro-F1 {b['macro_f1']:.4f}  micro-F1 {b['micro_f1']:.4f}  "
          f"macro AUPRC {b['macro_auprc']:.4f}  exact-match {b['exact_match_accuracy']:.4f}  "
          f"Hamming {b['hamming_accuracy']:.4f}")
    print(f"Task C (combined, test): macro AUPRC {c['macro_auprc']:.4f}  macro AUROC {c['macro_auroc']:.4f}  "
          f"macro-F1 {c['macro_f1']:.4f}")
    print(f"  {'class':26s} {'F1':>6s} {'AUPRC':>6s} {'AUROC':>6s} {'thr':>6s} {'n':>4s}")
    for r in b["per_class"]:
        print(f"  {r['class']:26s} {r['f1']:6.3f} {r['auprc']:6.3f} {r['auroc']:6.3f} "
              f"{r['threshold']:6.3f} {r['n_positive']:4d}")


def main(model: str, seed: int) -> dict:
    pred_file = ROOT / "predictions" / f"{model}_seed{seed}.csv"
    res = evaluate(pd.read_csv(pred_file), load_split(seed), load_classes())
    res = {"model": model, "seed": seed, "predictions": pred_file.name, **res}
    out = ROOT / "results" / f"{model}_seed{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_summary(f"{model} seed {seed}", res)
    print(f"wrote {out.relative_to(ROOT.parent)}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score a predictions file (see EVAL_SPEC.md).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    main(args.model, args.seed)
