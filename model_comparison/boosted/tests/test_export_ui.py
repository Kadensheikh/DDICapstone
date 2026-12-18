import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "import export_ui" finds boosted/

from export_ui import PAIR_ORDER, all_pair_scores, build_document, combined_threshold   # noqa: E402
from features import drug_fingerprints   # noqa: E402
from train import fit_models   # noqa: E402
from evaluate import CLASS_NAMES, check_and_align, load_classes, load_split   # noqa: E402  (features put shared/ on sys.path)

COMPARISON = Path(__file__).resolve().parents[2]
# "frontend" in the GitHub repo, "FrontEnd" in the working tree
FRONTEND = next(p for p in (COMPARISON.parent / "frontend", COMPARISON.parent / "FrontEnd") if p.is_dir())


def _tiny_models(fp):
    split = load_split(0)
    train = split.index[split["split"] == "train"]
    return fit_models("xgboost", split.drop(train[200:]), load_classes(), fp, 0, trees=2)


def _pair_index(i, j, n):   # the page's formula; production code walks np.triu_indices instead
    return i * n - i * (i + 1) // 2 + (j - i - 1)


def _val(p_int, p_c0, c0):
    n = len(p_int)
    return pd.DataFrame({"p_int": p_int, "p_c0": p_c0, "c0": c0,
                         **{f"p_c{k}": [0.0] * n for k in range(1, 7)},
                         **{f"c{k}": [0] * n for k in range(1, 7)}})


def test_threshold_separates_the_classes_on_the_combined_score():
    # combined scores are 90, 80, 20, 10 for labels 1, 1, 0, 0: any cut-off from 21 to 80 is perfect
    thr = combined_threshold(_val([1.0] * 4, [0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]))
    assert isinstance(thr, int)  # np.int64 would fail json.dumps in the export
    assert 21 <= thr <= 80
    # positives now score 45 and 40, negatives 9
    thr = combined_threshold(_val([0.5, 0.5, 0.1, 0.1], [0.9, 0.8, 0.9, 0.9], [1, 1, 0, 0]))
    assert 10 <= thr <= 40


def test_threshold_maximises_the_mean_of_per_class_f1():
    # class 0 is best cut at 61-70, class 1 is poor everywhere; pooling the counts or taking the best class
    # would also give 61, only the mean of the two classes' F1 gives 31
    rows = [(0.70, 0.55, 1, 0)] * 10 + [(0.30, 0.55, 0, 0)] * 10 + [(0.60, 0.35, 0, 1)] * 2
    p0, p1, c0, c1 = zip(*rows)
    val = pd.DataFrame({"p_int": [1.0] * len(rows), "p_c0": p0, "p_c1": p1, "c0": c0, "c1": c1,
                        **{f"p_c{k}": [0.0] * len(rows) for k in range(2, 7)},
                        **{f"c{k}": [0] * len(rows) for k in range(2, 7)}})
    assert combined_threshold(val) == 31


def test_threshold_reaches_100_and_ignores_differences_the_page_cannot_show():
    assert combined_threshold(_val([1.0, 1.0], [1.0, 0.99], [1, 0])) == 100
    # 0.504 and 0.496 both display as 50, so no cut-off can separate them
    assert combined_threshold(_val([1.0, 1.0], [0.504, 0.496], [1, 0])) < 50


def test_all_pair_scores_has_the_contract_length_and_range():
    fp = drug_fingerprints(64)
    scores = all_pair_scores(_tiny_models(fp), fp, chunk=5000)
    assert scores.shape == (5861240,) and scores.dtype == np.uint8
    assert scores.max() <= 100


def test_class_value_never_exceeds_interaction():
    fp = drug_fingerprints(64)
    s = all_pair_scores(_tiny_models(fp), fp, chunk=5000).reshape(-1, 8)
    assert (s[:, 1:].max(axis=1) <= s[:, 0]).all()


def test_each_pair_lands_at_its_index_holding_the_combined_score():
    n = 1211
    fp = np.eye(n, dtype=np.uint8)   # one bit per drug, so a model can read u and v back out of the features

    def decode(score):
        def predict_proba(x):
            u = x[:, :n].argmax(axis=1)
            v = n - 1 - x[:, :n][:, ::-1].argmax(axis=1)
            p = score(u, v)
            return np.column_stack([1 - p, p])
        return SimpleNamespace(predict_proba=predict_proba)

    models = {"int": decode(lambda u, v: np.full(len(u), 0.5)),
              "c0": decode(lambda u, v: (u % 51 + 0.6) / 50), "c1": decode(lambda u, v: (v % 51 + 0.6) / 50),
              **{f"c{k}": decode(lambda u, v: np.zeros(len(u))) for k in range(2, 7)}}
    s = all_pair_scores(models, fp, chunk=7000).reshape(-1, 8)
    for i, j in [(0, 1), (0, 1210), (1, 2), (500, 900), (1209, 1210)]:
        k = _pair_index(i, j, n)
        assert s[k].tolist() == [50, i % 51 + 1, j % 51 + 1, 0, 0, 0, 0, 0]   # x.6 rounds up


def test_pair_order_matches_the_js_index_formula():
    n = 1211
    assert _pair_index(0, 1, n) == 0 and _pair_index(0, n - 1, n) == n - 2
    assert _pair_index(1, 2, n) == n - 1
    assert _pair_index(n - 2, n - 1, n) == n * (n - 1) // 2 - 1


def test_json_document_has_the_contract_fields():
    doc = build_document("xgboost", seed=0, scores=np.zeros(5861240, np.uint8), threshold=50)
    assert doc["model_id"] == "xgboost_v2"
    assert doc["values_per_pair"] == 8 and doc["n_drugs"] == 1211
    assert doc["classes"] == CLASS_NAMES and doc["scale"] == 100
    assert doc["pair_order"] == PAIR_ORDER and len(doc["scores"]) == 5861240
    assert doc["threshold"] == 50 and doc["value_names"] == ["interaction", *CLASS_NAMES]
    assert json.loads(json.dumps(doc))["scores"][:2] == [0, 0]   # the page parses what main() writes


# Only the boosted models: GraphSAGE and GIN thresholds come from notebooks on the university server, so no oracle exists here.
@pytest.mark.parametrize("algo", ["catboost", "xgboost"])
def test_boosted_threshold_is_the_one_its_predictions_give(algo):
    pred = pd.read_csv(COMPARISON / "predictions" / f"{algo}_seed0.csv")
    val = check_and_align(pred, load_split(0), load_classes()).query("split == 'val'")
    shipped = json.loads((FRONTEND / "json_category" / algo / f"ddi_{algo}.json").read_text(encoding="utf-8"))
    assert shipped["threshold"] == combined_threshold(val)
