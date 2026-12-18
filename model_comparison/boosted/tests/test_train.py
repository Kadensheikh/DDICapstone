import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "import train" finds boosted/

from features import drug_fingerprints   # noqa: E402
from train import fit_models, predict_frame, write_predictions   # noqa: E402
from negatives import sample_fake_train_pairs   # noqa: E402
from evaluate import CLASS_COLS, load_classes, load_split   # noqa: E402  (features put shared/ on sys.path)

P_COLS = ["p_int", *[f"p_c{k}" for k in range(7)]]


def _tiny_models(fp, algo="xgboost"):
    split = load_split(0)
    train = split.index[split["split"] == "train"]
    # val/test fakes stay in: the fake-pair sampler needs them to know what is off limits
    return fit_models(algo, split.drop(train[200:]), load_classes(), fp, 0, trees=2)


@pytest.mark.parametrize("algo", ["xgboost", "catboost"])
def test_predict_frame_has_the_eval_spec_columns(algo):
    fp = drug_fingerprints(64)
    rows = load_split(0).query("split != 'train'").head(50)
    out = predict_frame(_tiny_models(fp, algo), rows, fp)
    assert list(out.columns) == ["u", "v", "split", "label", *P_COLS]
    assert len(out) == 50
    assert ((out[P_COLS] >= 0) & (out[P_COLS] <= 1)).all().all()


@pytest.mark.parametrize("algo", ["xgboost", "catboost"])
def test_predictions_are_order_independent(algo):
    fp = drug_fingerprints(64)
    models = _tiny_models(fp, algo)
    ab = predict_frame(models, pd.DataFrame({"u": [10], "v": [700]}), fp)
    ba = predict_frame(models, pd.DataFrame({"u": [700], "v": [10]}), fp)
    assert ab[P_COLS].iloc[0].to_numpy() == pytest.approx(ba[P_COLS].iloc[0].to_numpy())


def test_each_head_feeds_its_own_column():
    class Const:
        def __init__(self, p):
            self.p = p

        def predict_proba(self, x):
            return np.tile([1 - self.p, self.p], (len(x), 1))

    models = {h: Const(i / 10) for i, h in enumerate(["int", *[f"c{k}" for k in range(7)]])}
    out = predict_frame(models, pd.DataFrame({"u": [1], "v": [2]}), drug_fingerprints(64))
    assert out[P_COLS].iloc[0].tolist() == pytest.approx([i / 10 for i in range(8)])


def test_heads_learn_their_own_labels_in_sample():
    fp = drug_fingerprints()
    split, classes = load_split(0), load_classes()
    split = split.drop(split.index[split["split"] == "train"][200:])
    models = fit_models("xgboost", split, classes, fp, 0, trees=30)

    real = split[split["split"] == "train"].merge(classes, on=["u", "v"])
    fake = sample_fake_train_pairs(split, classes, len(real), 0)   # the same draw fit_models made
    out = predict_frame(models, pd.concat([real, fake]), fp)

    assert roc_auc_score([1] * len(real) + [0] * len(fake), out["p_int"]) > 0.9
    for c in CLASS_COLS:
        if real[c].sum() >= 20:   # common classes only; a 3-positive class barely moves in 30 trees
            p, y = out[f"p_{c}"].iloc[:len(real)], real[c].to_numpy()
            assert p[y == 1].mean() > p[y == 0].mean() + 0.1, c


def test_unknown_algo_raises():
    with pytest.raises(ValueError):
        fit_models("catbost", load_split(0), load_classes(), drug_fingerprints(64), 0)


def test_type_heads_train_on_real_pairs_only(monkeypatch):
    sizes, real_fit = [], XGBClassifier.fit

    def spy(self, x, y, **kw):
        sizes.append(len(y))
        return real_fit(self, x, y, **kw)

    monkeypatch.setattr(XGBClassifier, "fit", spy)
    _tiny_models(drug_fingerprints(64))
    assert sizes == [400] + [200] * 7   # int head: 200 real + 200 fake; each type head: the 200 real only


def test_csv_keeps_nine_significant_digits(tmp_path):
    df = pd.DataFrame({"u": [1], "v": [2], "p_int": [0.123456789012]})
    path = tmp_path / "p.csv"
    write_predictions(df, path)
    text = path.read_text()
    assert "0.123456789" in text
    assert "0.1234567890" not in text and "0.123456789012" not in text   # full precision would keep going
