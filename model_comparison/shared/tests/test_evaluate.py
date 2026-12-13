"""Tests for evaluate.py and baselines.py on tiny examples with hand-worked answers.

Run from the AICap folder:
    ddi-gnn/.venv/Scripts/python.exe -m pytest model_comparison -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "import evaluate" finds shared/

from baselines import make_baselines          # noqa: E402
from evaluate import (CLASS_COLS, best_f1_threshold, binary_metrics,   # noqa: E402
                      check_and_align, evaluate, multilabel_metrics)


# ------------------------------------------------------------ a toy world with 8 drugs
#
# Real pairs: train (0,1) (0,2) (1,2) (3,4); val (0,3) (1,4); test (2,3) (0,4)
# Fake pairs: val (5,6) (6,7); test (5,7) (2,6)
# Types: real pairs alternate between "c0 only" and "c1 only", except test (0,4), which has c0 AND c1.

def toy_split() -> pd.DataFrame:
    rows = [(0, 1, "train", 1), (0, 2, "train", 1), (1, 2, "train", 1), (3, 4, "train", 1),
            (0, 3, "val", 1), (1, 4, "val", 1), (5, 6, "val", 0), (6, 7, "val", 0),
            (2, 3, "test", 1), (0, 4, "test", 1), (5, 7, "test", 0), (2, 6, "test", 0)]
    return pd.DataFrame(rows, columns=["u", "v", "split", "label"])


def toy_classes() -> pd.DataFrame:
    types = {(0, 1): [0], (0, 2): [1], (1, 2): [0], (3, 4): [1],
             (0, 3): [0], (1, 4): [1], (2, 3): [0], (0, 4): [0, 1]}
    rows = []
    for (u, v), ks in types.items():
        rows.append({"u": u, "v": v, **{c: int(i in ks) for i, c in enumerate(CLASS_COLS)}})
    return pd.DataFrame(rows)


def perfect_predictions() -> pd.DataFrame:
    """A model that is always right: p_int = label, p_ck = the true type."""
    split, classes = toy_split(), toy_classes()
    df = split[split["split"] != "train"].merge(classes, on=["u", "v"], how="left").fillna(0)
    df["p_int"] = df["label"].astype(float)
    for k, c in enumerate(CLASS_COLS):
        df[f"p_c{k}"] = df[c].astype(float)
    return df.drop(columns=CLASS_COLS)


# ------------------------------------------------------------ metric helpers

def test_best_f1_threshold_hand_example():
    # y = [1, 1, 0, 0], s = [0.9, 0.4, 0.6, 0.1]
    # cut at 0.9: P=1/1 R=1/2 F1=0.667 | 0.6: P=1/2 R=1/2 F1=0.5
    # cut at 0.4: P=2/3 R=2/2 F1=0.8   | 0.1: P=2/4 R=2/2 F1=0.667   -> best is 0.4
    assert best_f1_threshold(np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.6, 0.1])) == pytest.approx(0.4)


def test_binary_metrics_hand_example():
    # cut at 0.5: predicted 1 for s = 0.9 and 0.6 -> TP=1 (0.9), FP=1 (0.6), FN=1 (0.4)
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.4, 0.6, 0.1]), 0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.5)      # right on 0.9 and 0.1
    assert m["auroc"] == pytest.approx(0.75)        # 3 of the 4 (real, fake) pairs ranked right


def test_multilabel_metrics_hand_example():
    Y = np.array([[1, 0, 0], [1, 1, 0]], dtype=bool)
    P = np.array([[1, 0, 0], [1, 0, 1]], dtype=bool)
    m = multilabel_metrics(Y, P)
    assert m["exact_match_accuracy"] == pytest.approx(0.5)     # only row 1 is fully right
    assert m["hamming_accuracy"] == pytest.approx(4 / 6)       # 4 of 6 cells right
    # TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3
    assert m["micro_f1"] == pytest.approx(2 / 3)


# ------------------------------------------------------------ the full evaluator

def test_perfect_model_scores_one():
    res = evaluate(perfect_predictions(), toy_split(), toy_classes())
    a, b = res["task_a"]["test"], res["task_b"]
    assert a["auroc"] == 1 and a["auprc"] == 1 and a["f1"] == 1
    assert b["exact_match_accuracy"] == 1 and b["hamming_accuracy"] == 1
    # classes c2..c6 never occur, so only c0 and c1 have F1/AUPRC; they must be perfect
    for row in b["per_class"][:2]:
        assert row["f1"] == 1 and row["auprc"] == 1
    assert res["n_rows"] == 8


def test_pair_order_does_not_matter():
    pred = perfect_predictions()
    pred[["u", "v"]] = pred[["v", "u"]].to_numpy()                # write every pair as (v, u)
    assert evaluate(pred, toy_split(), toy_classes())["task_a"]["test"]["auroc"] == 1


@pytest.mark.parametrize("breakage, message", [
    (lambda p: p.iloc[1:], "missing"),
    (lambda p: pd.concat([p, p.iloc[:1]]), "more than once"),
    (lambda p: p.assign(p_int=p["p_int"] * 2), "between 0 and 1"),
    (lambda p: p.assign(p_c3=np.nan), "NaN"),
    (lambda p: p.drop(columns=["p_c6"]), "missing columns"),
    (lambda p: p.assign(label=1 - p["label"]), "disagrees"),
    (lambda p: pd.concat([p, p.iloc[:1].assign(u=0, v=1)]), "not in val/test"),   # a train pair
])
def test_bad_files_are_refused(breakage, message):
    with pytest.raises(ValueError, match=message):
        check_and_align(breakage(perfect_predictions()), toy_split(), toy_classes())


def test_fake_pairs_get_no_type():
    df = check_and_align(perfect_predictions(), toy_split(), toy_classes())
    assert (df.loc[df["label"] == 0, CLASS_COLS] == 0).all().all()


# ------------------------------------------------------------ baselines

def test_baselines_use_train_only_and_hand_values():
    preds = make_baselines(toy_split(), toy_classes(), n_drugs=8)
    prior, popular = preds["baseline_prior"], preds["baseline_popularity"]
    # train pairs: types c0, c1, c0, c1 -> prior is 0.5 for c0 and c1, 0 for the rest
    assert prior["p_c0"].eq(0.5).all() and prior["p_c1"].eq(0.5).all() and prior["p_c2"].eq(0).all()
    assert prior["p_int"].eq(0.5).all()
    # train degrees: drug 0:2, 1:2, 2:2, 3:1, 4:1, 5-7:0. Largest product among val/test pairs is
    # (2,3) or (0,4) or (0,3) or (1,4): 2*1 = 2, so those score 1.0 and fake pairs (degree 0) score 0.
    row = popular[(popular.u == 2) & (popular.v == 6)].iloc[0]
    assert row["p_int"] == 0
    # pair (0,4): drug 0 train types c0 (0,1) + c1 (0,2); drug 4 train type c1 (3,4)
    # c1 score = (1 + 1 + 1.0 * 0.5) / (2 + 1 + 1.0) = 2.5 / 4
    row = popular[(popular.u == 0) & (popular.v == 4)].iloc[0]
    assert row["p_c1"] == pytest.approx(2.5 / 4)
    # the chance baseline can't rank pairs: AUROC exactly 0.5
    assert evaluate(prior, toy_split(), toy_classes())["task_a"]["test"]["auroc"] == pytest.approx(0.5)
