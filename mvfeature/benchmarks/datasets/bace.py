"""BACE-1 inhibitors: active vs inactive compounds (MoleculeNet "BACE", 1 513 molecules).

Subramanian et al., J. Chem. Inf. Model. 2016; distributed with MoleculeNet (Wu et al. 2018).
Rows are compounds, label = Class (1 = active, IC50 <= 100 nM), groups = Bemis-Murcko scaffolds.
Test set = deterministic scaffold split (largest scaffolds go to training until 80 %).
Features are computed here with RDKit: 2D descriptors, Morgan count fingerprint, MACCS keys.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ._base import BenchmarkDataset, default_cache_dir, download, families_by_rules

URLS = [
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",                     # MoleculeNet
    "https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/master/latest/bace.csv",  # mirror
]


def molecule_features(smiles_list, n_bits: int = 1024):
    """(X, names, scaffolds, valid_mask) from SMILES using RDKit."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("The BACE dataset needs RDKit: pip install rdkit") from exc
    RDLogger.DisableLog("rdApp.*")
    desc = [(n, f) for n, f in Descriptors.descList]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    names = ([f"rdkit_{n}" for n, _ in desc] + [f"morgan2_count_{i}" for i in range(n_bits)]
             + [f"maccs_{i}" for i in range(167)])
    rows, scaffolds, valid = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            valid.append(False)
            continue
        valid.append(True)
        d = []
        for _, fn in desc:
            try:
                d.append(float(fn(mol)))
            except Exception:                        # noqa: BLE001 - a failing descriptor becomes NaN
                d.append(np.nan)
        fp = gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        maccs = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
        rows.append(np.concatenate([np.array(d, dtype=np.float32), fp, maccs]))
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
    X = np.vstack(rows)
    X[~np.isfinite(X)] = np.nan
    X[np.abs(X) > 1e15] = np.nan                     # a few descriptors can overflow
    return X, names, np.array(scaffolds), np.array(valid)


def molecule_features_extended(smiles_list, n_bits: int = 2048):
    """High-dimensional, block-structured representation (~8 500 raw columns):
    RDKit 2D descriptors, ECFP4 counts, FCFP4 counts, atom-pair counts, topological
    torsion counts (each ``n_bits``) and MACCS keys. Returns (X, names, scaffolds, valid).
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("The BACE datasets need RDKit: pip install rdkit") from exc
    RDLogger.DisableLog("rdApp.*")
    desc = [(n, f) for n, f in Descriptors.descList]
    gens = {
        "ecfp4": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits),
        "fcfp4": rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=n_bits,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()),
        "atompair": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits),
        "torsion": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=n_bits),
    }
    names = [f"rdkit_{n}" for n, _ in desc]
    for k in gens:
        names += [f"{k}_{i}" for i in range(n_bits)]
    names += [f"maccs_{i}" for i in range(167)]
    rows, scaffolds, valid = [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            valid.append(False)
            continue
        valid.append(True)
        d = []
        for _, fn in desc:
            try:
                d.append(float(fn(mol)))
            except Exception:                        # noqa: BLE001
                d.append(np.nan)
        parts = [np.array(d, dtype=np.float32)]
        parts += [g.GetCountFingerprintAsNumPy(mol).astype(np.float32) for g in gens.values()]
        parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32))
        rows.append(np.concatenate(parts))
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
    X = np.vstack(rows)
    X[~np.isfinite(X)] = np.nan
    X[np.abs(X) > 1e15] = np.nan
    return X, names, np.array(scaffolds), np.array(valid)


CHEM_FAMILY_RULES = [(f, (lambda n, f=f: n.startswith(f + "_"))) for f in
                     ("rdkit", "morgan2_count", "ecfp4", "fcfp4", "atompair", "torsion", "maccs")]


def scaffold_test_mask(scaffolds, train_frac: float = 0.8):
    """MoleculeNet-style scaffold split: big scaffold families train, rare ones test."""
    order = {}
    for i, s in enumerate(scaffolds):
        order.setdefault(s, []).append(i)
    sets = sorted(order.values(), key=lambda idx: (-len(idx), idx[0]))
    n = len(scaffolds)
    is_test = np.zeros(n, dtype=bool)
    n_train = 0
    for idx in sets:
        if n_train + len(idx) <= train_frac * n:
            n_train += len(idx)
        else:
            is_test[idx] = True
    return is_test


def _load(cache_dir, extended: bool):
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "bace"
    npz = out / ("bace_ext_features.npz" if extended else "bace_features.npz")
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        return z["X"], z["y"], z["scaffolds"], z["names"]
    path = download(URLS, out / "bace.csv", min_bytes=100_000)
    df = pd.read_csv(path)
    smi_col = "mol" if "mol" in df.columns else "smiles"
    if smi_col not in df.columns or "Class" not in df.columns:
        raise ValueError("Unexpected BACE file format (need a SMILES column and 'Class').")
    print(f"[mvfeature] computing {'extended ' if extended else ''}RDKit features for BACE ...", flush=True)
    fn = molecule_features_extended if extended else molecule_features
    X, names, scaff, valid = fn(df[smi_col].astype(str).tolist())
    y = df.loc[valid, "Class"].to_numpy(dtype=np.int8)
    names = np.array(names)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, X=X, y=y, scaffolds=scaff, names=names)
    return X, y, scaff, names


def _dataset(name, X, y, scaff, names, description):
    names = [str(n) for n in names]
    return BenchmarkDataset(
        name=name,
        X=X, y=y.astype(int), groups=scaff, is_test=scaffold_test_mask(scaff), feature_names=names,
        description=description,
        split_params=dict(train_group_frac=0.8),
        meta={"unit": "compound", "group": "Murcko scaffold", "source": "MoleculeNet BACE"},
        named_views={"family_views": families_by_rules(names, CHEM_FAMILY_RULES)},
    )


def load_bace(cache_dir=None) -> BenchmarkDataset:
    X, y, scaff, names = _load(cache_dir, extended=False)
    return _dataset("bace", X, y, scaff, names,
                    "BACE-1 active/inactive compounds, scaffold split (RDKit descriptors + ECFP4 1024 + MACCS)")


def load_bace_ext(cache_dir=None) -> BenchmarkDataset:
    """Same molecules and split as ``bace``, high-dimensional representation (~8 500 columns)."""
    X, y, scaff, names = _load(cache_dir, extended=True)
    return _dataset("bace_ext", X, y, scaff, names,
                    "BACE-1, scaffold split, extended representation (descriptors + ECFP4 + FCFP4 + "
                    "atom pairs + torsions 2048 each + MACCS)")
