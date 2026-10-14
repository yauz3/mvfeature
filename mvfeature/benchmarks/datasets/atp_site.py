"""ATP-binding residues: sequence-based ligand binding-site prediction.

Source: GPSite benchmark files (github.com/biomed-AI/GPSite, datasets/ATP_train.txt, ATP_test.txt):
347 training and 79 independent test chains with per-residue binding labels.
Rows are residues, groups are protein chains.

Features are built here from the sequence alone (no structure, no language model):
sliding-window BLOSUM62 profiles, physico-chemical scales (Biopython ProtParamData),
window compositions, CTD-style class compositions and position/global descriptors.
They are deliberately redundant in blocks (e.g. 28 hydrophobicity scales), which is
the situation feature grouping is meant for. Absolute scores are therefore far below
structure/embedding-based predictors such as GPSite; the benchmark compares feature
strategies on one shared table, not against the state of the art.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._base import BenchmarkDataset, default_cache_dir, download, families_by_rules

RAW = "https://raw.githubusercontent.com/biomed-AI/GPSite/main/datasets"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

# Grantham (1974) side-chain polarity and volume; formal charge at pH 7
_POLARITY = dict(A=8.1, R=10.5, N=11.6, D=13.0, C=5.5, Q=10.5, E=12.3, G=9.0, H=10.4, I=5.2,
                 L=4.9, K=11.3, M=5.7, F=5.2, P=8.0, S=9.2, T=8.6, W=5.4, Y=6.2, V=5.9)
_VOLUME = dict(A=31, R=124, N=56, D=54, C=55, Q=85, E=83, G=3, H=96, I=111,
               L=111, K=119, M=105, F=132, P=32.5, S=32, T=61, W=170, Y=136, V=84)
_CHARGE = dict(D=-1.0, E=-1.0, K=1.0, R=1.0, H=0.1)

# CTD three-class groupings (Dubchak et al.), as used by the CTD descriptors in MEF-AlloSite
_CTD = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw_volume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_structure": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_accessibility": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}
CORE = ("kd", "flex", "hw", "em", "ja", "volume", "polarity", "charge")


def _scale_table():
    """(names, 20 x n_scales array) of per-amino-acid scales."""
    from Bio.SeqUtils import IUPACData
    from Bio.SeqUtils import ProtParamData as P

    scales = {"kd": P.kd, "flex": P.Flex, "hw": P.hw, "em": P.em, "ja": P.ja,
              "volume": _VOLUME, "polarity": _POLARITY,
              "charge": {a: _CHARGE.get(a, 0.0) for a in AA},
              "aromatic": {a: float(a in "FWYH") for a in AA},
              "mw": {a: IUPACData.protein_weights[a] for a in AA}}
    for k, v in P.gravy_scales.items():
        scales[f"gravy_{k}"] = v
    names = list(scales)
    T = np.array([[float(scales[s][a]) for s in names] for a in AA], dtype=np.float32)
    return names, T


def _blosum():
    from Bio.Align import substitution_matrices
    m = substitution_matrices.load("BLOSUM62")
    return np.array([[m[a][b] for b in AA] for a in AA], dtype=np.float32)


def _win_sum(M, w):
    """Sum of rows i-w..i+w (truncated at the ends) and the window lengths."""
    L = M.shape[0]
    cs = np.vstack([np.zeros((1, M.shape[1]), M.dtype), np.cumsum(M, axis=0)])
    i = np.arange(L)
    lo, hi = np.maximum(0, i - w), np.minimum(L, i + w + 1)
    return cs[hi] - cs[lo], (hi - lo).astype(np.float32)[:, None]


def _shift(M, d):
    """Row i of the result is row i+d of M; rows outside the chain are zero."""
    out = np.zeros_like(M)
    L = M.shape[0]
    if d == 0:
        out[:] = M
    elif d > 0:
        out[: L - d] = M[d:]
    else:
        out[-d:] = M[: L + d]
    return out


def feature_names(scale_names, pos_w=4, windows=(3, 7, 15)):
    names = []
    for d in range(-pos_w, pos_w + 1):
        names += [f"blosum62_{a}_pos{d:+d}" for a in AA]
    for d in range(-pos_w, pos_w + 1):
        names += [f"{s}_pos{d:+d}" for s in CORE]
    for w in windows:
        names += [f"comp_{a}_w{w}" for a in AA]
    for w in windows:
        names += [f"mean_{s}_w{w}" for s in scale_names]
    for w in windows[1:]:
        names += [f"std_{s}_w{w}" for s in CORE]
    for w in windows[1:]:
        for prop in _CTD:
            names += [f"ctd_{prop}_c{c}_w{w}" for c in (1, 2, 3)]
    names += ["rel_position", "dist_nterm", "dist_cterm", "dist_terminus_rel", "log_length"]
    names += [f"global_comp_{a}" for a in AA]
    names += [f"global_mean_{s}" for s in CORE]
    return names


def sequence_features(seq: str, scale_names, T, B, pos_w=4, windows=(3, 7, 15)) -> np.ndarray:
    """Per-residue feature matrix (L, n_features) for one chain."""
    idx = np.array([AA_IDX[a] for a in seq])
    L = len(idx)
    onehot = np.zeros((L, 20), np.float32)
    onehot[np.arange(L), idx] = 1.0
    S = T[idx]                                      # (L, n_scales)
    core_cols = [scale_names.index(s) for s in CORE]
    core = S[:, core_cols]
    blos = B[idx]
    ctd = np.zeros((L, 21), np.float32)
    for pi, (_, classes) in enumerate(_CTD.items()):
        for ci, members in enumerate(classes):
            ctd[:, pi * 3 + ci] = np.isin(idx, [AA_IDX[a] for a in members])

    parts = [_shift(blos, d) for d in range(-pos_w, pos_w + 1)]
    parts += [_shift(core, d) for d in range(-pos_w, pos_w + 1)]
    for w in windows:
        s, n = _win_sum(onehot, w)
        parts.append(s / n)
    for w in windows:
        s, n = _win_sum(S, w)
        parts.append(s / n)
    for w in windows[1:]:
        s, n = _win_sum(core, w)
        s2, _ = _win_sum(core**2, w)
        parts.append(np.sqrt(np.maximum(s2 / n - (s / n) ** 2, 0.0)))
    for w in windows[1:]:
        s, n = _win_sum(ctd, w)
        parts.append(s / n)
    i = np.arange(L, dtype=np.float32)
    pos = np.stack([i / max(L - 1, 1), i, (L - 1) - i,
                    np.minimum(i, (L - 1) - i) / max(L - 1, 1),
                    np.full(L, np.log(L), np.float32)], axis=1)
    parts.append(pos)
    parts.append(np.repeat(onehot.mean(axis=0, keepdims=True), L, axis=0))
    parts.append(np.repeat(core.mean(axis=0, keepdims=True), L, axis=0))
    return np.hstack(parts).astype(np.float32)


def read_site_file(path):
    """Three-line records: >id / sequence / 0-1 label string."""
    lines = [l.strip() for l in open(path) if l.strip()]
    recs = []
    for i in range(0, len(lines) - 2, 3):
        pid, seq, lab = lines[i].lstrip(">"), lines[i + 1], lines[i + 2]
        if len(seq) != len(lab) or set(lab) - set("01") or set(seq) - set(AA):
            continue
        recs.append((pid, seq, np.frombuffer(lab.encode(), dtype=np.uint8) - ord("0")))
    return recs


def load_atp_site(cache_dir=None, ligand: str = "ATP", max_train_groups: int = 100,
                  neg_pos_ratio: float = 2.0) -> BenchmarkDataset:
    """Download the GPSite split for ``ligand`` and build the residue-level table.

    Other ligands in the same repository work too: DNA, RNA, PEP, PRO, HEM, ZN, CA, MG, MN.
    Each run trains on ``max_train_groups`` randomly drawn training chains with
    negatives undersampled to ``neg_pos_ratio``:1; the test chains are used in full.
    """
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "binding_site"
    f_tr = download(f"{RAW}/{ligand}_train.txt", out / f"{ligand}_train.txt", min_bytes=1000)
    f_te = download(f"{RAW}/{ligand}_test.txt", out / f"{ligand}_test.txt", min_bytes=1000)
    scale_names, T = _scale_table()
    B = _blosum()
    names = feature_names(scale_names)
    Xs, ys, gs, ts = [], [], [], []
    for is_test, path in ((False, f_tr), (True, f_te)):
        for pid, seq, lab in read_site_file(path):
            F = sequence_features(seq, scale_names, T, B)
            Xs.append(F); ys.append(lab.astype(int))
            gs.append(np.full(len(seq), f"{'te' if is_test else 'tr'}:{pid}"))
            ts.append(np.full(len(seq), is_test))
    X = np.vstack(Xs)
    assert X.shape[1] == len(names), (X.shape, len(names))
    return BenchmarkDataset(
        name=f"{ligand.lower()}_site",
        X=X, y=np.concatenate(ys), groups=np.concatenate(gs), is_test=np.concatenate(ts),
        feature_names=names,
        description=f"{ligand}-binding residues from sequence (GPSite train/test split)",
        split_params=dict(train_group_frac=0.8, max_train_groups=max_train_groups,
                          neg_pos_ratio=neg_pos_ratio, undersample_per_group=False),
        meta={"unit": "residue", "group": "protein chain", "source": "github.com/biomed-AI/GPSite"},
        named_views={"family_views": families_by_rules(names, [
            ("blosum_window", lambda n: n.startswith("blosum62_")),
            ("scale_window", lambda n: "_pos" in n),
            ("composition", lambda n: n.startswith("comp_")),
            ("scale_means", lambda n: n.startswith("mean_") or n.startswith("std_")),
            ("ctd", lambda n: n.startswith("ctd_")),
            ("global", lambda n: n.startswith("global_") or n in (
                "rel_position", "dist_nterm", "dist_cterm", "dist_terminus_rel", "log_length")),
        ])},
    )
