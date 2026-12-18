# FrontEnd

`DDIcheckerhomepage_v2.html` is the whole app: one file, vanilla JS, no build step.
It reads precomputed score files, so there is no model code in the browser.

## Running it

The page fetches JSON, so `file://` will not work — Chrome blocks those requests.
Serve the folder:

```
cd FrontEnd
..\ddi-gnn\.venv\Scripts\python.exe -m http.server 8713 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8713/DDIcheckerhomepage_v2.html>.

## Data layout

| Path | What it is |
|---|---|
| `json_category/shared/drugs.json` | `{"drugs": [...]}` — index in that array **is** the model row |
| `json_category/shared/documented.json` | `{"classes": [...], "pairs": {"i-j": [class names]}}` — 6,460 real FDA-label pairs |
| `json_category/<model>/ddi_<model>.json` | One dense score file per model |

`drugs.json` and `documented.json` are shared by every model, which is why `DATA_DIR`
points at `shared/`. A model file that disagrees with `drugs.json` is rejected at load
time by `checkModelFormat`.

## The score file contract

| Field | Value |
|---|---|
| `n_drugs` | 1211 |
| `classes` | the 7 class names, in order |
| `values_per_pair` | 8 — one interaction value then one per class |
| `scores` | 5,861,240 ints in 0–100 (`1211 × 1210 / 2 × 8`) |
| `threshold` | int 0–100; a class at or above it is shown as a possible interaction |

`pair_order` is `rows i<j of drugs.json, row-major upper triangle;
index(i,j) = i*n - i*(i+1)/2 + (j-i-1); values for the pair start at
index*values_per_pair`. The page's `pairIndex()` and the exporter's `np.triu_indices`
must agree on this, and `test_export_ui.py` pins it.

**The per-class value is the combined score** `round(p_int × p_c × 100)`, not the raw
class probability. So a class value can never exceed its pair's interaction value, and
`FrontEnd/tests/test_model_files.py` asserts exactly that across all four files.

The CatBoost and XGBoost files are seed 0 of the three seeds trained, not a seed average.

It also asserts that each model flags at least half of the documented pairs, and at least
twice as often as undocumented ones, which a zeroed or scrambled `scores` array or a
badly raised threshold fails. It would not catch a one-pair shift.

For CatBoost and XGBoost only, it also re-derives the threshold from
`model_comparison/predictions/<algo>_seed0.csv` and requires an exact match, so any wrong
value fails. GraphSAGE and GIN come from notebooks on the university server, so their
thresholds have no such check.

## Adding a model

Add one line to `MODELS` near the top of the script:

```javascript
{ id: "yourmodel", label: "Your Model", file: "json_category/yourmodel/ddi_yourmodel.json" },
```

Then add its id to `test_all_four_models_are_in_the_selector` in
`FrontEnd/tests/test_model_files.py`. Every other test in that file is parametrized over
whatever `MODELS` declares, so they widen automatically.

That exact-list assertion is load-bearing: if the regex that parses `MODELS` ever stops
matching, the parametrized tests would skip on an empty parameter set and only the
exact list would fail, naming the wrong problem while the four JSONs go unchecked.
`models_of_page()` now asserts it found entries, so that fails loudly too, but do not
weaken the exact list to a membership check.

## Thresholds are per-model and not comparable

Each model's threshold was chosen to maximise its own validation F1, independently of
the others. The resulting share of all 732,655 pairs flagged as a possible interaction:

| model | threshold | % of pairs flagged |
|---|---|---|
| GraphSAGE | 65 | 3.96% |
| Siamese GIN | 46 | 22.08% |
| CatBoost | 27 | 25.84% |
| XGBoost | 28 | 23.91% |

A user switching models will see the same pair change verdict — pair 3–1210, for
instance, reads "no interaction" under GraphSAGE, GIN and XGBoost but "possible
interaction" under CatBoost. The page says so above the model selector. That note is the
only mitigation currently in place; see
[ADR 0001](../docs/adr/0001-retrain-boosted-models-leakage-free.md) for why the models
are not directly comparable in the first place.

The note in the page quotes these flag rates as "about 4%" and "about 22-26%". If any
model is retrained or re-exported, recheck it against this table.

## Tests

```
ddi-gnn\.venv\Scripts\python.exe -m pytest FrontEnd/tests -q
```

They read the HTML as text and check it against the data files, and need nothing beyond
numpy and pandas. They do **not** load the page in a browser, so they cannot catch a
rendering fault or a broken event handler.

One guard lives elsewhere: `test_boosted_threshold_is_the_one_its_predictions_give` in
`model_comparison/boosted/tests/test_export_ui.py` re-derives the CatBoost and XGBoost
thresholds from their predictions CSVs and pins the shipped values exactly. It sits there
rather than here because it tests the exporter's output, and because importing the
exporter would make these tests need catboost, xgboost and rdkit. Running only
`FrontEnd/tests` therefore checks a threshold statistically but not exactly.

`tests/page_logic_check.mjs` covers what pytest cannot: it pulls the page's own
`pairIndex`, `getScores`, `checkModelFormat` and `pairStatus` out of the HTML and runs
them in Node against the served JSON, so a change to the page's real code shows up
(the pytest checks are a Python mirror of it). It needs node and a running server, so it
is not part of pytest. With the server from "Running it" up:

```
node FrontEnd/tests/page_logic_check.mjs [baseUrl] [htmlPath]
```

It exits non-zero if a model fails `checkModelFormat` or a class value exactly at the
threshold is not flagged. It also prints the same pairs under every model.

## Not verified

No browser has rendered this page since the four-model change. Unconfirmed: that the
dropdown lists four options, that switching re-renders an on-screen result, that the
note now reads as separate from the line above it, and that a failed or overlapping model
switch leaves the dropdown on the model in use.

`frontPage_old/DDIcheckerhomepage_wSage.html` is archived and broken — it resolves
`json_category/` against its own folder, which has never existed there.
