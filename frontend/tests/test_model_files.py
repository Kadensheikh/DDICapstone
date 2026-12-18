import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FRONTEND = Path(__file__).resolve().parents[1]
ROOT = FRONTEND.parent
PAGE = FRONTEND / "DDIcheckerhomepage_v2.html"

CLASS_NAMES = ["Drug levels", "Bleeding", "CNS and breathing", "Blood pressure",
               "Electrolytes and glucose", "Heart rhythm", "Organ toxicity"]


def parse_data_dir(html_text):
    return re.search(r'const DATA_DIR = "([^"]+)"', html_text).group(1)


def parse_models(html_text):
    block = re.search(r"const MODELS = \[(.*?)\n\s*\];", html_text, re.DOTALL).group(1)
    entry = re.compile(r'^\s*\{ id: "([^"]+)", label: "([^"]+)", file: "([^"]+)" \}', re.MULTILINE)
    return [{"id": i, "label": l, "file": f} for i, l, f in entry.findall(block)]


def models_of_page():
    models = parse_models(PAGE.read_text(encoding="utf-8"))
    assert models, "MODELS regex matched nothing"
    return models


def load_drugs():
    data_dir = parse_data_dir(PAGE.read_text(encoding="utf-8"))
    return json.loads((FRONTEND / data_dir / "drugs.json").read_text(encoding="utf-8"))


def test_every_declared_file_exists():
    html = PAGE.read_text(encoding="utf-8")
    assert (FRONTEND / parse_data_dir(html) / "drugs.json").is_file()
    assert (FRONTEND / parse_data_dir(html) / "documented.json").is_file()
    for entry in parse_models(html):
        assert (FRONTEND / entry["file"]).is_file(), entry["id"]


def test_all_four_models_are_in_the_selector():
    ids = [e["id"] for e in models_of_page()]
    assert ids == ["graphsage", "gin", "catboost", "xgboost"]


@pytest.mark.parametrize("entry", models_of_page(), ids=lambda e: e["id"])
def test_model_matches_drugs_json(entry):
    n = len(load_drugs()["drugs"])
    m = json.loads((FRONTEND / entry["file"]).read_text(encoding="utf-8"))
    assert m["n_drugs"] == n == 1211
    assert m["classes"] == CLASS_NAMES
    assert m["values_per_pair"] == 8
    assert len(m["scores"]) == (n * (n - 1) // 2) * 8 == 5861240
    scores = np.array(m["scores"])
    assert scores.dtype.kind == "i"   # one float makes the whole array another dtype
    assert scores.min() >= 0 and scores.max() <= 100
    assert isinstance(m["threshold"], int) and 0 <= m["threshold"] <= 100

    # A zeroed or scrambled array still passes every check above. Real models flag most documented pairs, and far more often than the rest.
    data_dir = FRONTEND / parse_data_dir(PAGE.read_text(encoding="utf-8"))
    pairs = json.loads((data_dir / "documented.json").read_text(encoding="utf-8"))["pairs"]
    i, j = np.array([k.split("-") for k in pairs], dtype=int).T
    is_documented = np.zeros(n * (n - 1) // 2, bool)
    is_documented[i * n - i * (i + 1) // 2 + (j - i - 1)] = True
    flagged = (scores.reshape(-1, 8)[:, 1:] >= m["threshold"]).any(axis=1)
    documented_rate, undocumented_rate = flagged[is_documented].mean(), flagged[~is_documented].mean()
    assert documented_rate >= 0.5   # a raised threshold shrinks both rates, so the ratio below cannot see it
    assert documented_rate >= 2 * undocumented_rate


@pytest.mark.parametrize("entry", models_of_page(), ids=lambda e: e["id"])
def test_class_value_never_exceeds_interaction(entry):
    # The stored class value is p_int * p_c, so it is bounded by the pair's p_int.
    scores = json.loads((FRONTEND / entry["file"]).read_text(encoding="utf-8"))["scores"]
    for start in range(0, len(scores), 8):
        assert max(scores[start + 1:start + 8]) <= scores[start]


def test_drug_row_order_matches_shared_data():
    # Same count in a different order passes the page's format check but mis-scores every pair.
    index = pd.read_csv(ROOT / "model_comparison/shared/data/drug_index.csv")
    assert [d["drug_id"] for d in load_drugs()["drugs"]] == index["drug_id"].tolist()
