"""Train / val / test splitting and negative sampling.

Two split modes:

  "pair"  transductive. Pairs are split; every drug can appear in all three sets.
          Answers: "for two drugs I already have data on, do they interact?"

  "drug"  inductive / cold start. Drugs are split; a test pair must touch at least one
          held-out drug. Harder and the honest setting for a new compound.

Within TRAIN the pairs are split again into message edges and supervision edges
("disjoint training"). A pair used as a supervision target is removed from the graph the
encoder passes messages over, otherwise the model can read the answer off the edge it is
being asked about and link prediction scores come out inflated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    message_pairs: np.ndarray    # [M, 2] edges used for message passing (train only)
    train_sup: np.ndarray        # [S, 2] supervision pairs
    train_lab: np.ndarray        # [S, C]
    val_sup: np.ndarray
    val_lab: np.ndarray
    test_sup: np.ndarray
    test_lab: np.ndarray
    val_hard_negs: np.ndarray
    test_hard_negs: np.ndarray
    train_hard_negs: np.ndarray
    # cold-start only: the drugs withheld from the message graph. Eval negatives must be
    # drawn from pairs touching these same drugs -- see the note in sample_negatives.
    held_val_nodes: np.ndarray
    held_test_nodes: np.ndarray


def _split_rows(n: int, val_frac: float, test_frac: float, rng: np.random.Generator):
    perm = rng.permutation(n)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    return perm[n_val + n_test :], perm[:n_val], perm[n_val : n_val + n_test]


def make_split(
    pos_pairs: np.ndarray,
    pos_labels: np.ndarray,
    hard_negs: np.ndarray,
    num_nodes: int,
    mode: str = "pair",
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    disjoint_frac: float = 0.30,
    seed: int = 42,
) -> Split:
    rng = np.random.default_rng(seed)

    held_val: set[int] = set()
    held_test: set[int] = set()

    if mode == "pair":
        tr, va, te = _split_rows(len(pos_pairs), val_frac, test_frac, rng)
    elif mode == "drug":
        held = rng.permutation(num_nodes)
        n_held = int(num_nodes * (val_frac + test_frac))
        held_val = set(int(i) for i in held[: n_held // 2])
        held_test = set(int(i) for i in held[n_held // 2 : n_held])
        tr, va, te = [], [], []
        for i, (a, b) in enumerate(pos_pairs):
            a, b = int(a), int(b)
            if a in held_test or b in held_test:
                te.append(i)
            elif a in held_val or b in held_val:
                va.append(i)
            else:
                tr.append(i)
        tr, va, te = np.array(tr), np.array(va), np.array(te)
    else:
        raise ValueError(f"unknown split mode {mode!r}")

    # disjoint training: part of the train pairs becomes supervision-only
    tr = rng.permutation(tr)
    n_sup = max(1, int(len(tr) * disjoint_frac))
    sup_idx, msg_idx = tr[:n_sup], tr[n_sup:]

    # the graph the encoder sees: train message edges only.
    # val/test pairs are never in it, in either mode.
    message_pairs = pos_pairs[msg_idx]

    # train supervision = the held-out train pairs, plus the message edges themselves
    # (they still carry effect labels, which the type head needs; the existence head
    # sees them as easy positives, which is fine)
    train_sup = np.concatenate([pos_pairs[sup_idx], pos_pairs[msg_idx]])
    train_lab = np.concatenate([pos_labels[sup_idx], pos_labels[msg_idx]])

    hn = rng.permutation(len(hard_negs)) if len(hard_negs) else np.array([], dtype=int)
    h_tr, h_va, h_te = _split_rows(len(hn), val_frac, test_frac, rng) if len(hn) else ([], [], [])

    return Split(
        message_pairs=message_pairs,
        train_sup=train_sup,
        train_lab=train_lab,
        val_sup=pos_pairs[va],
        val_lab=pos_labels[va],
        test_sup=pos_pairs[te],
        test_lab=pos_labels[te],
        train_hard_negs=hard_negs[hn[h_tr]] if len(hn) else hard_negs[:0],
        val_hard_negs=hard_negs[hn[h_va]] if len(hn) else hard_negs[:0],
        test_hard_negs=hard_negs[hn[h_te]] if len(hn) else hard_negs[:0],
        held_val_nodes=np.array(sorted(held_val), dtype=np.int64),
        held_test_nodes=np.array(sorted(held_test), dtype=np.int64),
    )


def to_edge_index(pairs: np.ndarray) -> np.ndarray:
    """Unordered pairs -> both directions, for an undirected message-passing graph."""
    if len(pairs) == 0:
        return np.zeros((2, 0), dtype=np.int64)
    both = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
    return np.ascontiguousarray(both.T)


def sample_negatives(
    n_needed: int,
    num_nodes: int,
    forbidden: set[tuple[int, int]],
    rng: np.random.Generator,
    degree_weights: np.ndarray | None = None,
    anchor_nodes: np.ndarray | None = None,
) -> np.ndarray:
    """Random pairs that are not known positives.

    degree_weights biases sampling toward well-connected drugs. Uniform sampling draws
    mostly from the long tail of 1-2 edge drugs, which makes the existence task easy for
    the wrong reason (the model learns "low degree -> no interaction").

    anchor_nodes forces one endpoint of every negative to come from that node set. This
    matters in the cold-start split: there, every *positive* test pair touches a drug
    that was withheld from the message graph, so if the negatives are drawn from the
    whole node set the two groups differ in graph connectivity, not in whether the drugs
    interact. The model then ranks every cold-start pair low and existence AUC comes out
    *below* 0.5 -- an artifact of the sampler, not a model that learned the inverse.
    Anchoring the negatives on the same withheld drugs removes that shortcut.
    """
    out: list[tuple[int, int]] = []
    p = None
    if degree_weights is not None:
        p = degree_weights / degree_weights.sum()
    guard = 0
    while len(out) < n_needed and guard < 200:
        k = max(16, (n_needed - len(out)) * 2)
        if anchor_nodes is not None and len(anchor_nodes):
            a = rng.choice(anchor_nodes, size=k)          # uniform over withheld drugs
        else:
            a = rng.choice(num_nodes, size=k, p=p)
        b = rng.choice(num_nodes, size=k, p=p)
        for u, v in zip(a, b):
            u, v = int(u), int(v)
            if u == v:
                continue
            key = (min(u, v), max(u, v))
            if key in forbidden:
                continue
            out.append(key)
            if len(out) >= n_needed:
                break
        guard += 1
    return np.array(out, dtype=np.int64).reshape(-1, 2)
