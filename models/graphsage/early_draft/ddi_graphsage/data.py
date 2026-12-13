"""Dataset assembly for the DDI GraphSAGE draft.

Turns the files in data/interim into:
    node_ids      : 1-D array of drug_id, index position = graph node index
    x             : [N, F] float node feature matrix (fingerprint + descriptors)
    pos_pairs     : [P, 2] long, unordered pairs, each with a label row
    pos_labels    : [P, C] float multi-hot over the retained effect classes
    hard_negs     : [H, 2] long, pairs the cleaning step marked as "no effect"
    classes       : list of effect names, column order of pos_labels
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DDIData:
    node_ids: np.ndarray
    x: np.ndarray
    pos_pairs: np.ndarray
    pos_labels: np.ndarray
    hard_negs: np.ndarray
    classes: list[str]

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


def _featurize(smiles_list: list[str | None], n_bits: int = 2048) -> np.ndarray:
    """Morgan fingerprint + a few descriptors. Missing structure -> zero row."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = GetMorganGenerator(radius=2, fpSize=n_bits)
    desc_fns = [
        Descriptors.MolWt,
        Descriptors.MolLogP,
        Descriptors.TPSA,
        Descriptors.NumHDonors,
        Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds,
        Descriptors.RingCount,
        Descriptors.FractionCSP3,
        Descriptors.HeavyAtomCount,
        Descriptors.NumAromaticRings,
    ]
    rows = np.zeros((len(smiles_list), n_bits + len(desc_fns) + 1), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is None:
            rows[i, -1] = 1.0  # "structure missing" indicator
            continue
        rows[i, :n_bits] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        for j, fn in enumerate(desc_fns):
            try:
                rows[i, n_bits + j] = float(fn(mol))
            except Exception:
                rows[i, n_bits + j] = 0.0
    # standardize the dense descriptor block only; fingerprint bits stay binary
    block = rows[:, n_bits : n_bits + len(desc_fns)]
    mu, sd = block.mean(0, keepdims=True), block.std(0, keepdims=True) + 1e-6
    rows[:, n_bits : n_bits + len(desc_fns)] = (block - mu) / sd
    return rows


def load(data_dir: str | Path, fp_bits: int = 2048, min_pairs: int = 10) -> DDIData:
    d = Path(data_dir)
    edges = pd.read_parquet(d / "edges_clean.parquet")
    cid_map = pd.read_csv(d / "cid_to_drug.csv")
    struct = pd.read_csv(d / "cid_unqique.csv.csv")

    # ---- nodes: every drug_id that appears on a retained edge -----------------------
    node_ids = np.unique(np.concatenate([edges.drug_a.values, edges.drug_b.values]))
    index = {int(n): i for i, n in enumerate(node_ids)}

    # ---- node features --------------------------------------------------------------
    # drug_id is itself a representative CID, so look it up in the structure table and
    # prefer the parent structure (salt / counter-ion stripped) when there is one.
    s = struct.set_index("cid")
    smiles = []
    for n in node_ids:
        if n in s.index:
            row = s.loc[n]
            smi = row.parent_smiles if isinstance(row.parent_smiles, str) else row.cid_smiles
        else:
            smi = None
        smiles.append(smi)
    x = _featurize(smiles, n_bits=fp_bits)

    # ---- positive pairs: one row per unordered pair, multi-hot over effects ---------
    e = edges.copy()
    lo = np.minimum(e.drug_a.values, e.drug_b.values)
    hi = np.maximum(e.drug_a.values, e.drug_b.values)
    e["lo"], e["hi"] = lo, hi
    e = e[e.lo != e.hi]

    counts = e.drop_duplicates(["lo", "hi", "effect"]).effect.value_counts()
    classes = sorted(counts[counts >= min_pairs].index.tolist())
    col = {c: i for i, c in enumerate(classes)}
    e = e[e.effect.isin(col)]

    pair_index: dict[tuple[int, int], int] = {}
    labels: list[np.ndarray] = []
    for lo_, hi_, eff in e[["lo", "hi", "effect"]].drop_duplicates().itertuples(index=False):
        k = (int(lo_), int(hi_))
        if k not in pair_index:
            pair_index[k] = len(labels)
            labels.append(np.zeros(len(classes), dtype=np.float32))
        labels[pair_index[k]][col[eff]] = 1.0

    pos_pairs = np.array([[index[a], index[b]] for a, b in pair_index], dtype=np.int64)
    pos_labels = np.stack(labels)

    # ---- hard negatives: pairs the cleaner removed only by the no_effect rule -------
    # The source sentence states the two drugs did not affect each other, so these are
    # better negatives than random pairs. Any pair that also has a positive row is
    # dropped (conflicting evidence).
    log = pd.read_csv(d / "removal_log.csv")
    ne = log[log.rules == "no_effect"]
    ne_lo = np.minimum(ne.drug_a.values, ne.drug_b.values)
    ne_hi = np.maximum(ne.drug_a.values, ne.drug_b.values)
    hard = set()
    for a, b in zip(ne_lo, ne_hi):
        a, b = int(a), int(b)
        if a == b or (a, b) in pair_index:
            continue
        if a in index and b in index:
            hard.add((index[a], index[b]))
    hard_negs = np.array(sorted(hard), dtype=np.int64).reshape(-1, 2)

    return DDIData(node_ids, x, pos_pairs, pos_labels, hard_negs, classes)
