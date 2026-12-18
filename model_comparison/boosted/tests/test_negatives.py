import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "import negatives" finds boosted/

from negatives import sample_fake_train_pairs   # noqa: E402
from evaluate import load_classes, load_split   # noqa: E402  (negatives put shared/ on sys.path)


def pairs(df):
    return set(map(tuple, df[["u", "v"]].to_numpy()))


def test_fakes_avoid_every_real_and_val_test_pair():
    split, classes = load_split(0), load_classes()
    fake = sample_fake_train_pairs(split, classes, n=5168, seed=0)
    assert len(fake) == len(pairs(fake)) == 5168
    assert not pairs(fake) & (pairs(classes) | pairs(split))


def test_fakes_are_ordered_and_distinct_and_not_self_pairs():
    fake = sample_fake_train_pairs(load_split(0), load_classes(), n=1000, seed=0)
    assert (fake["u"] < fake["v"]).all()
    assert not fake.duplicated(["u", "v"]).any()


def test_same_seed_gives_the_same_fakes():
    a = sample_fake_train_pairs(load_split(0), load_classes(), n=100, seed=1)
    b = sample_fake_train_pairs(load_split(0), load_classes(), n=100, seed=1)
    assert a.equals(b)


def test_different_seeds_differ():
    a = sample_fake_train_pairs(load_split(0), load_classes(), n=100, seed=1)
    b = sample_fake_train_pairs(load_split(0), load_classes(), n=100, seed=2)
    assert not a.equals(b)


def test_asking_for_more_pairs_than_remain_raises_instead_of_hanging():
    with pytest.raises(ValueError):
        sample_fake_train_pairs(load_split(0), load_classes(), n=732_655, seed=0)
