"""Allosteric binding-site pockets (MEF-AlloSite, J. Cheminform. 2024, 16:116).

Source: https://github.com/yauz3/MEF-AlloSite  (data/training_one_by_one, data/test_one_by_one/test_1)
Rows are Fpocket pockets; Label = 1 if the pocket contains an allosteric residue.
Train = "Huang" training proteins. External tests (all three by default, as in the
paper): Test 1 = ASBench chain-selected, Test 2 = same proteins with all chains,
Test 3 = 122 further ASD proteins (TM-score filtered against training).
Features = Fpocket descriptors + amino-acid based descriptors, as published.
Only columns that are numeric in every loaded table are used.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from ._base import BenchmarkDataset, default_cache_dir, download_many, families_by_rules

RAW = "https://raw.githubusercontent.com/yauz3/MEF-AlloSite/master/data"

TRAIN = ['1AO0', '1CE8', '1COZ', '1DB1', '1DD7', '1EFA', '1EGY', '1ESM', '1FAP', '1FTA', '1HAK', '1I7S', '1KP8', '1LDN', '1LTH', '1PEQ', '1PFK', '1PJ3', '1QTI', '1QW7', '1RD4', '1RX2', '1S9J', '1SHJ', '1T49', '1TUG', '1V4S', '1W25', '1W96', '1X88', '1XJE', '1XLS', '1XTU', '1Z8D', '1ZDS', '2AL4', '2BND', '2BU2', '2C2B', '2CLH', '2D5Z', '2EWN', '2GS7', '2I80', '2OI2', '2POC', '2PUC', '2Q5O', '2QF7', '2R1R', '2V92', '2VGI', '2X1L', '2XO8', '2YC3', '2ZMF', '3AO1', '3BEO', '3CQD', '3EPS', '3F3V', '3F6G', '3FIG', '3FZY', '3GCP', '3GR4', '3GVU', '3H30', '3HO8', '3HV8', '3I0R', '3IAD', '3IDB', '3IJG', '3IRH', '3IYD', '3MK6', '3MKS', '3NJQ', '3O2M', '3OS8', '3PEE', '3PJG', '3PTZ', '3QEL', '3RZ3', '3UO9', '3ZLK', '4AVB', '4B9Q']
TEST3 = ['1A3W', '1AZX', '1BJ4', '1BM7', '1CKK', '1CSM', '1ECB', '1FCJ', '1HK8', '1I6K', '1I72', '1J07', '1KMP', '1L5G', '1MC0', '1NE7', '1NV7', '1O0S', '1OJ9', '1PZO', '1Q3E', '1S9I', '1T4G', '1TBF', '1UM8', '1UWH', '1VEA', '1WQW', '1XMS', '1XXA', '1YP2', '2BTY', '2C18', '2FSZ', '2H06', '2JJX', '2K31', '2NW8', '2O8B', '2ONB', '2OZ6', '2PA3', '2PTM', '2Q6H', '2QMX', '2QXL', '2RDE', '2VD4', '2VK1', '2VVT', '2Y39', '3ATH', '3AUX', '3AV0', '3BLW', '3BRK', '3CEV', '3CMU', '3D2P', '3DBA', '3E2A', '3F1O', '3FUD', '3HL8', '3HWS', '3I54', '3J41', '3JPY', '3K8S', '3KH5', '3KJN', '3L76', '3LMH', '3NWY', '3OF1', '3P4W', '3PMA', '3PNA', '3QAK', '3QKU', '3RHW', '3RSR', '3THO', '3TUV', '3UT3', '3UVV', '3ZFZ', '3ZM9', '4B6E', '4BXC', '4CFH', '4CLL', '4DLR', '4DQW', '4EAG', '4FXY', '4GQQ', '4H39', '4IP7', '4JKT', '4LEG', '4LZ5', '4M0Y', '4M1P', '4MQT', '4NES', '4NIL', '4OHF', '4OP0', '4OR2', '4PHU', '4PKN', '4PPU', '4Q0A', '4Q9M', '4QPL', '4QSK', '4RQZ', '4TPT', '4TPW', '4U5B', '4UUU']
TEST1 = ['11BG', '1DKU', '1FIY', '1FX2', '1H9G', '1HKB', '1JLR', '1M8P', '1NJJ', '1OF6', '1UXV', '1W0F', '2A69', '2BE9', '2HIM', '2HVW', '2I7N', '2JFN', '2Q8M', '2RD5', '2VPR', '2XJC', '2Y0P', '2YLO', '3E5U', '3F9N', '3GCD', '3HNC', '3HO6', '3KCG', '3KF0', '3KGF', '3LAJ', '3LU6', '3LW0', '3N1V', '3O96', '3PXF', '3PYY', '3QH0', '3QOP', '4AW0', '4B1F', '4BO2', '4BQH', '4BZB', '4C7B', '4EBW', '4EO6', '4ETZ', '4HSG', '4I1R', '4JAF', '4MBS', '4NBN', '4OO9']

LABEL = "Label"

# The 19 Fpocket descriptors used by PASSer2.0, and the four feature sets selected and
# published with MEF-AlloSite (6-train_a_model.py in the repository).
FPOCKET19 = ['Score', 'Druggability Score', 'Number of Alpha Spheres', 'Total SASA', 'Polar SASA',
             'Apolar SASA', 'Volume', 'Mean local hydrophobic density', 'Mean alpha sphere radius',
             'Mean alp. sph. solvent access', 'Apolar alpha sphere proportion', 'Hydrophobicity score',
             'Volume score', 'Polarity score', 'Charge score', 'Proportion of polar atoms',
             'Alpha sphere density', 'Cent. of mass - Alpha Sphere max dist', 'Flexibility']
MEF_VIEWS = {
    "gradient_boruta": ['Druggability Score', 'Number of Alpha Spheres', 'Apolar SASA',
                        'biopython.csvcharge_at_pH', '_SecondaryStrD1100'],
    "random_boruta": ['Score', 'Druggability Score', 'Number of Alpha Spheres', 'Total SASA',
                      'Polar SASA', 'Apolar SASA', 'Volume', 'Mean local hydrophobic density',
                      'Apolar alpha sphere proportion', 'Hydrophobicity score', 'Charge score',
                      'Proportion of polar atoms', 'Alpha sphere density',
                      'Cent. of mass - Alpha Sphere max dist', 'biopython.csvmw',
                      'biopython.csvcharge_at_pH', 'QSOSW35', 'QSOSW37', 'QSOgrant37',
                      '_SecondaryStrC2', '_PolarityC1'],
    "adaboosting": ['Score', 'Number of Alpha Spheres', 'Mean alpha sphere radius',
                    'Druggability Score', 'biopython.csvaromaticty', 'biopython.csvisoelectric_point'],
    "gradient_boosting": ['Number of Alpha Spheres', 'biopython.csvmw', 'Druggability Score',
                          'QSOgrant34', 'Score', 'QSOgrant23', 'Mean local hydrophobic density',
                          'QSOgrant35', 'QSOSW17', 'QSOSW23', 'QSOgrant17', 'Volume', 'QSOSW35',
                          'GG', '_SecondaryStrD1075', 'QR', 'biopython.csvcharge_at_pH', 'Flexibility',
                          'biopython.csvaromaticty', 'Mean alpha sphere radius',
                          'biopython.csvinstability'],
}


def _is_id_like(col: str) -> bool:
    c = col.lower()
    return ("unnamed" in c or c.endswith("label") or "pocket" in c or c in ("protein_id", "nameseq")
            or c.endswith(".pdb") or c.endswith("csvprotein"))


# descriptor sources of the MEF-AlloSite table (for domain "family" views)
_FP = set(FPOCKET19)
ALLOSITE_FAMILY_RULES = [
    ("fpocket", lambda n: n in _FP),
    ("biopython", lambda n: n.startswith("biopython")),
    ("kgap", lambda n: n.startswith("kgap")),
    ("complex_networks", lambda n: n.startswith("complexNetworks")),
    ("mappings", lambda n: n.startswith("mappings")),
    ("entropy", lambda n: n.startswith("tsallis") or n.startswith("shannon")),
    ("quasi_sequence_order", lambda n: n.startswith("QSO")),
    ("ctd", lambda n: n.startswith("_")),
    ("pseudo_aac", lambda n: "PseudoAAC" in n or n.startswith("APAAC") or n.startswith("PAAC")),
]

TEST_SETS = {"test1": "test_1", "test2": "test_2", "test3": "test_3"}
TEST_DESC = {"test1": "ASBench Test 1 (chain-selected, 56 proteins)",
             "test2": "ASBench Test 2 (all chains, same 56 proteins)",
             "test3": "Test 3 (122 further ASD proteins)"}


def _header(path: Path):
    csv.field_size_limit(10**9)
    with open(path, newline="") as fh:
        return next(csv.reader(fh))


def _to_float_block(rows):
    """List of equal-length string rows -> float32 array, NaN for non-numbers / overflow."""
    A = np.array(rows, dtype=object)
    try:
        S = A.astype(str)
        S[S == ""] = "nan"
        out = S.astype(np.float64)
    except ValueError:                               # some non-numeric cell: slow path
        out = np.full(A.shape, np.nan)
        for idx, v in np.ndenumerate(A):
            try:
                out[idx] = float(v)
            except ValueError:
                pass
    out[~np.isfinite(out) | (np.abs(out) >= 1e30)] = np.nan
    return out.astype(np.float32)


def _read_set(folder: Path, ids, columns, prefix=""):
    """Parse the per-protein CSVs of one set, keeping ``columns`` (file by file)."""
    csv.field_size_limit(10**9)
    blocks, groups = [], []
    for pid in ids:
        with open(folder / f"{pid}.csv", newline="") as fh:
            reader = csv.reader(fh)
            h = next(reader)
            pos = {c: i for i, c in enumerate(h)}
            sel = [pos[c] for c in columns]
            body = [[r[i] for i in sel] for r in reader if len(r) == len(h)]
        if not body:                      # three training files are header-only
            continue
        blocks.append(_to_float_block(body))
        groups.extend([f"{prefix}{pid}"] * len(body))
    return np.vstack(blocks), np.array(groups)


def load_allosite(cache_dir=None, local_dir=None, workers: int = 8,
                  tests=("test1", "test2", "test3")) -> BenchmarkDataset:
    """Download (cached) and assemble the pocket-level table.

    tests : external test sets to attach (any of "test1", "test2", "test3").
            Download sizes: training ~110 MB, test1 ~75 MB, test2 ~115 MB, test3 ~285 MB.
            Only columns present (and numeric) in every selected table are used.
    local_dir : path to a local clone's ``data`` folder (or MVFEATURE_ALLOSITE_DIR) to
                skip the download.
    """
    tests = tuple(t for t in TEST_SETS if t in set(tests))
    if not tests:
        raise ValueError("tests must contain at least one of 'test1', 'test2', 'test3'.")
    ids = {"test1": TEST1, "test2": TEST1, "test3": TEST3}
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "allosite"
    npz = out / f"allosite_train_{'_'.join(tests)}.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        X, y, groups, names, set_of_row = z["X"], z["y"], z["groups"], z["names"], z["set_of_row"]
    else:
        local_dir = local_dir or os.environ.get("MVFEATURE_ALLOSITE_DIR")
        root = Path(local_dir) if local_dir else out
        tr_dir = root / "training_one_by_one"
        te_dirs = {t: (root / "test_one_by_one" / TEST_SETS[t]) if local_dir else out / TEST_SETS[t]
                   for t in tests}
        if not local_dir:
            items = [([f"{RAW}/training_one_by_one/{p}.csv"], tr_dir / f"{p}.csv", 1000) for p in TRAIN]
            for t in tests:
                items += [([f"{RAW}/test_one_by_one/{TEST_SETS[t]}/{p}.csv"], te_dirs[t] / f"{p}.csv", 1000)
                          for p in ids[t]]
            download_many(items, workers=workers, label="MEF-AlloSite pocket tables")
        print("[mvfeature] parsing MEF-AlloSite tables ...", flush=True)
        h_tr = _header(tr_dir / f"{TRAIN[0]}.csv")
        shared = set(h_tr)
        for t in tests:
            shared &= set(_header(te_dirs[t] / f"{ids[t][0]}.csv"))
        columns = [c for c in h_tr if c in shared and (c == LABEL or not _is_id_like(c))]
        parts = [_read_set(tr_dir, TRAIN, columns)]
        set_names = ["train"]
        for t in tests:
            parts.append(_read_set(te_dirs[t], ids[t], columns, prefix=f"{t}:"))
            set_names.append(t)
        # keep columns holding at least one number in every table
        ok = np.ones(len(columns), dtype=bool)
        for A, _ in parts:
            ok &= (~np.isnan(A)).any(axis=0)
        li = columns.index(LABEL)
        y = np.concatenate([A[:, li] for A, _ in parts]).astype(np.int8)
        ok[li] = False
        X = np.vstack([A[:, ok] for A, _ in parts])
        names = np.array([c for c, k in zip(columns, ok) if k])
        groups = np.concatenate([g for _, g in parts])
        set_of_row = np.concatenate([np.full(len(g), nm) for (_, g), nm in zip(parts, set_names)])
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, X=X, y=y, groups=groups, names=names, set_of_row=set_of_row)

    test_sets = {t: set_of_row == t for t in tests}
    is_test = set_of_row != "train"
    return BenchmarkDataset(
        name="allosite",
        X=X, y=y.astype(int), groups=groups, is_test=is_test, feature_names=[str(n) for n in names],
        description="Allosteric site pockets: Huang training set -> " + ", ".join(TEST_DESC[t] for t in tests)
                    + " (MEF-AlloSite features)",
        split_params=dict(train_group_frac=0.8, neg_pos_ratio=5, undersample_per_group=True),
        meta={"unit": "pocket", "group": "protein", "source": "github.com/yauz3/MEF-AlloSite"},
        named_views={"mef_views": MEF_VIEWS, "fpocket19": {"fpocket19": FPOCKET19},
                     "family_views": families_by_rules([str(n) for n in names], ALLOSITE_FAMILY_RULES)},
        test_sets=test_sets,
    )
