import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))   # so evaluate.py is found from any folder
from evaluate import DATA   # noqa: E402

N_DRUGS = 1211


def _fingerprint_of(smiles: str, n_bits: int) -> np.ndarray:
    with rdBase.BlockLogs():   # RDKit prints every parse failure to stderr; an all-zero row is our signal
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, np.uint8)
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits).GetFingerprintAsNumPy(mol)


def drug_fingerprints(n_bits: int = 1024) -> np.ndarray:
    drugs = pd.read_csv(DATA / "drug_index.csv", usecols=["row", "smiles"]).fillna("")
    fp = np.zeros((N_DRUGS, n_bits), np.uint8)
    for row, smiles in zip(drugs["row"], drugs["smiles"]):
        fp[row] = _fingerprint_of(smiles, n_bits)
    return fp


def pair_features(fp: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    # OR / AND / XOR are fp_u+fp_v, fp_u*fp_v, |fp_u-fp_v| on 0/1 vectors, exactly symmetric
    return np.hstack([fp[u] | fp[v], fp[u] & fp[v], fp[u] ^ fp[v]])
