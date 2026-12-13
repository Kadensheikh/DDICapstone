"""Write GraphSAGE's predictions file from the SAVED model (no retraining).

Usage (from the AICap folder):
    ddi-gnn/.venv/Scripts/python.exe model_comparison/graphsage/predict_graphsage.py --seed 0

What it does:
  1. Loads the saved drug embeddings made with TRAIN edges only (embeddings_train_graph.npy).
     These are the ones the class head was trained and thresholded on. (The app uses
     embeddings_all_edges.npy, which also saw val/test edges, so it must NOT be used here.)
  2. Check (on by default): rebuilds the encoder from encoder.pt, recomputes the embeddings
     from Morgan fingerprints + train edges, and compares them with the saved file.
  3. For every val/test pair:
        p_int = sigmoid(z_a . z_b)                        the link predictor (dot-product decoder)
        p_c   = sigmoid(head([z_a*z_b, |z_a-z_b|]))       the class head, = P(type | interaction)
     exactly as in export_graphSAGE_classHead.ipynb (cell 5).
  4. Writes model_comparison/predictions/graphsage_seed<k>.csv (format: EVAL_SPEC.md section 3).

The two classes below are copied from the notebooks so this file runs on its own:
SAGEEncoder from graphSAGE_MergedModel_trainingWeights.ipynb (cell 7),
ClassHead from export_graphSAGE_classHead.ipynb (cell 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.nn import SAGEConv

AICAP = Path(__file__).resolve().parents[2]
ROOT = AICAP / "model_comparison"
# Saved models are looked for in these folders, in order (seed 0 is in the first; seeds 1-2 may
# be copied from the cluster into cluster_backup/, with or without its artifacts/ folder).
ARTIFACT_DIRS = [AICAP / "models" / "graphsage" / "artifacts"]


def find_artifact_dir(name: str) -> Path:
    for base in ARTIFACT_DIRS:
        if (base / name).is_dir():
            return base / name
    raise FileNotFoundError(f"folder '{name}' not found in: " + ", ".join(str(b) for b in ARTIFACT_DIRS))


class SAGEEncoder(nn.Module):
    """h_v' = W1 * h_v + W2 * mean(h_u for neighbours u), twice."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden, aggr="mean")
        self.conv2 = SAGEConv(hidden, out_dim, aggr="mean")
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index).relu()
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class ClassHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def morgan_features(smiles: list[str], n_bits: int) -> np.ndarray:
    """Same features as the training notebook: Morgan radius-2 bits + a 'no structure' flag."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = GetMorganGenerator(radius=2, fpSize=n_bits)
    x = np.zeros((len(smiles), n_bits + 1), dtype=np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            x[i, -1] = 1.0
        else:
            x[i, :n_bits] = gen.GetFingerprintAsNumPy(mol)
    return x


def check_encoder(enc_dir: Path, split: pd.DataFrame, z_saved: np.ndarray) -> None:
    cfg = json.loads((enc_dir / "config.json").read_text())
    drugs = pd.read_csv(enc_dir / "drug_index.csv")
    x = torch.as_tensor(morgan_features(drugs["smiles"].tolist(), cfg["fp_bits"]))
    enc = SAGEEncoder(cfg["in_dim"], cfg["hidden"], cfg["out_dim"], cfg["dropout"])
    enc.load_state_dict(torch.load(enc_dir / "encoder.pt", map_location="cpu"))
    enc.eval()
    train = split[(split["split"] == "train") & (split["label"] == 1)][["u", "v"]].to_numpy()
    p = torch.as_tensor(train, dtype=torch.long)
    edge_index = torch.cat([p, p.flip(1)], dim=0).t().contiguous()   # both directions
    with torch.no_grad():
        z = enc(x, edge_index).numpy()
    row_diff = np.abs(z - z_saved).max(axis=1)
    n_diff = int((row_diff > 1e-4).sum())
    test = split[split["split"] == "test"]
    y = test["label"].to_numpy()

    def scores(emb):
        logit = (emb[test["u"].to_numpy()] * emb[test["v"].to_numpy()]).sum(1)
        return roc_auc_score(y, logit), average_precision_score(y, logit)

    print(f"encoder check: {n_diff} of {len(z)} recomputed drug embeddings differ from the saved ones "
          f"(max |diff| {row_diff.max():.3f})")
    print("  test AUROC / AUPRC with saved embeddings:      %.4f / %.4f" % scores(z_saved))
    print("  test AUROC / AUPRC with recomputed embeddings: %.4f / %.4f" % scores(z))
    if n_diff:
        print("  The saved embeddings are used below. Small differences most likely come from the "
              "cluster's RDKit version making slightly different fingerprints (not verified).")


def main(seed: int, skip_check: bool) -> None:
    enc_dir = find_artifact_dir(f"graphsage_merged_seed{seed}")
    head_dir = find_artifact_dir(f"head_seed{seed}")
    print(f"model files: {enc_dir.relative_to(AICAP)}, {head_dir.relative_to(AICAP)}")
    split = pd.read_csv(ROOT / "shared" / "data" / f"pairsplit2_seed{seed}.csv")

    z = np.load(enc_dir / "embeddings_train_graph.npy").astype(np.float32)
    if not skip_check:
        check_encoder(enc_dir, split, z)

    head_cfg = json.loads((head_dir / "head_config.json").read_text())
    head = ClassHead(**head_cfg["head_args"])
    head.load_state_dict(torch.load(head_dir / "head.pt", map_location="cpu"))
    head.eval()
    scaler = np.load(head_dir / "feature_scaler.npz")

    rows = split[split["split"].isin(["val", "test"])][["u", "v", "split", "label"]].reset_index(drop=True)
    za = torch.as_tensor(z[rows["u"].to_numpy()])
    zb = torch.as_tensor(z[rows["v"].to_numpy()])
    with torch.no_grad():
        p_int = torch.sigmoid((za * zb).sum(1)).numpy()
        feats = (torch.cat([za * zb, (za - zb).abs()], 1) - torch.as_tensor(scaler["mu"])) / torch.as_tensor(scaler["sd"])
        p_cls = torch.sigmoid(head(feats.float())).numpy()

    rows["p_int"] = p_int
    for k in range(p_cls.shape[1]):
        rows[f"p_c{k}"] = p_cls[:, k]
    out = ROOT / "predictions" / f"graphsage_seed{seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    # 9 significant digits keep float32 values exact. Rounding harder creates ties among
    # near-certain pairs (sigmoid ~ 1.0), and ties change AUPRC.
    rows.to_csv(out, index=False, float_format="%.9g")
    print(f"wrote {out.relative_to(AICAP)} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GraphSAGE predictions from the saved model.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-check", action="store_true", help="don't recompute the embeddings")
    args = ap.parse_args()
    main(args.seed, args.skip_check)
