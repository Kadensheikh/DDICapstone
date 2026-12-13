# Tests

Run them from the repo root: `python -m pytest -q`

- **Unit tests:** one file per module, e.g. `test_merge.py` for `src/ddi/data/merge.py`. They use tiny made-up data, so they run in seconds.
- **Data checks:** properties the real outputs must have. For example, every CID maps to exactly one canonical drug, and every pair appears once.
- **Leakage tests:**
  - no pair is in two splits;
  - no evaluation edge is used for message passing;
  - no negative is a known positive.
