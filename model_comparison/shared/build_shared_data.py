"""Build the frozen, shared input files that every model in the comparison uses.

Run once per seed (from the AICap folder):
    ddi-gnn/.venv/Scripts/python.exe model_comparison/shared/build_shared_data.py --seed 0

What it does:
  1. Copies the split file, drug list and class map into model_comparison/shared/data/.
     The originals are only read, never changed.
  2. Writes pair_classes.csv: the 7 type labels of every real pair (u, v, c0..c6).
     The labels don't depend on the seed, so this file is shared by all seeds.
  3. Checks that everything agrees:
       - the split has the expected sizes and no pair appears twice;
       - val/test fake pairs are never real pairs;
       - the type labels in head_labels.csv match labels recomputed from scratch
         from edges_clean.parquet + class_map.csv (an independent second calculation).
  4. Writes CHECKSUMS.txt (SHA-256 of every file), so anyone can prove they
     trained and tested on byte-identical data.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

AICAP = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"

# Where the originals live (read only). Split files are looked for in these folders, in order:
# seed 0 sits in UWEC_Cluster/scripts/; seeds 1-2 were copied from the cluster into cluster_backup/.
SPLIT_DIRS = [AICAP / "UWEC_Cluster" / "scripts", AICAP / "cluster_backup"]
HEAD_LABELS_SRC = AICAP / "UWEC_Cluster" / "scripts" / "Artifacts" / "head_seed0" / "head_labels.csv"
DRUG_INDEX_SRC = AICAP / "UWEC_Cluster" / "scripts" / "Artifacts" / "graphsage_merged_seed0" / "drug_index.csv"
CLASS_MAP_SRC = AICAP / "class_map.csv"
EDGES_SRC = AICAP / "ddi-gnn" / "data" / "interim" / "edges_clean.parquet"

N_CLASSES = 7
CLASS_COLS = [f"c{k}" for k in range(N_CLASSES)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pair_key(u: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """One integer per unordered pair, so (u, v) and (v, u) get the same key."""
    return np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)


def recompute_classes(drug_index: pd.DataFrame, class_map: pd.DataFrame) -> pd.DataFrame:
    """Type labels of every real pair, rebuilt from the evidence rows.

    A pair has class k if ANY of its evidence rows has an effect that maps to class k.
    Effects with no class (anaphylaxis) give no label.
    """
    edges = pd.read_parquet(EDGES_SRC, columns=["drug_a", "drug_b", "effect"])
    effect_to_class = class_map.dropna(subset=["class_index"]).set_index("effect")["class_index"].astype(int)
    row_of = pd.Series(drug_index["row"].to_numpy(), index=drug_index["drug_id"].to_numpy())

    u = row_of.loc[edges["drug_a"]].to_numpy()
    v = row_of.loc[edges["drug_b"]].to_numpy()
    lab = pd.DataFrame({"u": np.minimum(u, v), "v": np.maximum(u, v)})
    lab = lab[lab["u"] != lab["v"]]
    cls = edges.loc[lab.index, "effect"].map(effect_to_class)
    for k in range(N_CLASSES):
        lab[f"c{k}"] = (cls == k).astype(int)
    return lab.groupby(["u", "v"], as_index=False)[CLASS_COLS].max()


def main(seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    drug_index = pd.read_csv(DRUG_INDEX_SRC)
    class_map = pd.read_csv(CLASS_MAP_SRC)
    n = len(drug_index)

    # 1. Copies (byte-for-byte, so checksums match the originals).
    candidates = [d / f"pairsplit2_seed{seed}.csv" for d in SPLIT_DIRS]
    found = [p for p in candidates if p.exists()]
    if not found:
        raise FileNotFoundError("split file not found in: " + ", ".join(str(p) for p in candidates))
    split_src = found[0]
    print(f"split source: {split_src.relative_to(AICAP)}")
    shutil.copyfile(split_src, OUT / f"pairsplit2_seed{seed}.csv")
    shutil.copyfile(DRUG_INDEX_SRC, OUT / "drug_index.csv")
    shutil.copyfile(CLASS_MAP_SRC, OUT / "class_map.csv")

    # 2. Split checks.
    split = pd.read_csv(OUT / f"pairsplit2_seed{seed}.csv")
    sizes = split.groupby(["split", "label"]).size().to_dict()
    print(f"split seed {seed}: {sizes}")
    keys = pair_key(split["u"].to_numpy(), split["v"].to_numpy(), n)
    assert len(np.unique(keys)) == len(keys), "a pair appears twice in the split file"
    assert (split["u"] != split["v"]).all(), "self-pair in split file"
    assert sizes.get(("train", 0), 0) == 0, "train should hold real pairs only"
    for part in ["val", "test"]:
        assert sizes[(part, 0)] == sizes[(part, 1)], f"{part}: fake and real counts differ"
    pos_keys = set(keys[split["label"] == 1])
    assert not pos_keys & set(keys[split["label"] == 0]), "a fake pair is also a real pair"
    print(f"  {len(pos_keys)} real pairs, no duplicates, no fake pair is real: OK")

    # 3. Type labels: the head's file vs an independent recomputation.
    head = pd.read_csv(HEAD_LABELS_SRC)
    head.columns = ["u", "v"] + list(head.columns[2:])  # first two headers are oddly named but hold u, v
    head["u"], head["v"] = np.minimum(head["u"], head["v"]), np.maximum(head["u"], head["v"])
    fresh = recompute_classes(drug_index, class_map)
    both = head.merge(fresh, on=["u", "v"], how="outer", suffixes=("_head", "_fresh"), indicator=True)
    assert (both["_merge"] == "both").all(), "head_labels.csv and edges_clean.parquet list different pairs"
    mismatch = sum(int((both[f"c{k}_head"] != both[f"c{k}_fresh"]).sum()) for k in range(N_CLASSES))
    assert mismatch == 0, f"{mismatch} label cells differ between head_labels.csv and a fresh recomputation"
    assert set(pair_key(head["u"].to_numpy(), head["v"].to_numpy(), n)) == pos_keys, \
        "head_labels.csv pairs differ from the split's real pairs"
    print(f"  type labels: {len(head)} pairs; head_labels.csv == recomputed from edges_clean.parquet: OK")

    classes = head[["u", "v"] + CLASS_COLS].sort_values(["u", "v"]).reset_index(drop=True)
    drug_id = drug_index["drug_id"].to_numpy()
    classes.insert(2, "drug_a", drug_id[classes["u"]])  # drug_id of row u (u < v)
    classes.insert(3, "drug_b", drug_id[classes["v"]])
    classes.to_csv(OUT / "pair_classes.csv", index=False)

    # 4. Checksums of the shared files (and of the originals they were copied from).
    lines = ["# SHA-256 of the shared input files. Recompute with:",
             "#   python -c \"import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())\" FILE",
             ""]
    for f in sorted(OUT.glob("*.csv")):
        lines.append(f"{sha256(f)}  {f.name}")
    (OUT / "CHECKSUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert sha256(OUT / f"pairsplit2_seed{seed}.csv") == sha256(split_src)
    print(f"  wrote {OUT}")
    print("\n".join(lines[3:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
