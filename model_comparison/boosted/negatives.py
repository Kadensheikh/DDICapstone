import numpy as np
import pandas as pd

from features import N_DRUGS   # also puts shared/ on sys.path


def sample_fake_train_pairs(split: pd.DataFrame, classes: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    # classes holds every real pair; split holds every val/test fake, so together they are all that is off limits
    taken = {(u, v) for df in (classes, split) for u, v in df[["u", "v"]].to_numpy()}
    if n > N_DRUGS * (N_DRUGS - 1) // 2 - len(taken):
        raise ValueError(f"asked for {n} fake pairs but fewer are left")   # else the loop below never ends

    rng = np.random.default_rng(seed)
    fakes = []
    while len(fakes) < n:
        a, b = rng.integers(0, N_DRUGS, size=(2, n))
        for u, v in zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()):
            if u != v and (u, v) not in taken:
                taken.add((u, v))
                fakes.append((u, v))
    return pd.DataFrame(fakes[:n], columns=["u", "v"])
