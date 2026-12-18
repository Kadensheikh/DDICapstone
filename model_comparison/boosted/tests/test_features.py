import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "import features" finds boosted/

from features import _fingerprint_of, drug_fingerprints, pair_features   # noqa: E402


def test_fingerprints_have_one_row_per_drug():
    fp = drug_fingerprints(n_bits=1024)
    assert fp.shape == (1211, 1024) and fp.dtype == np.uint8
    assert set(np.unique(fp)) <= {0, 1}
    assert fp.any(axis=1).all()   # every real drug has at least one set bit


def test_fingerprints_are_deterministic():
    assert np.array_equal(drug_fingerprints(256), drug_fingerprints(256))


def test_unparseable_smiles_gives_a_zero_row():
    assert np.array_equal(_fingerprint_of("not a molecule", 64), np.zeros(64, np.uint8))


def test_pair_features_are_symmetric():
    fp = drug_fingerprints(256)
    u, v = np.array([0, 5, 17]), np.array([3, 2, 900])
    assert np.array_equal(pair_features(fp, u, v), pair_features(fp, v, u))


def test_pair_features_shape_and_blocks():
    fp = drug_fingerprints(64)
    x = pair_features(fp, np.array([1]), np.array([2]))
    assert x.shape == (1, 192) and x.dtype == np.uint8
    assert np.array_equal(x[0, :64], fp[1] | fp[2])
    assert np.array_equal(x[0, 64:128], fp[1] & fp[2])
    assert np.array_equal(x[0, 128:], fp[1] ^ fp[2])
