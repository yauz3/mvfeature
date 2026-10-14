"""Additional benchmark problems for the domain-view study (V0.4 datasets patch).

Each dataset ships descriptor *families* (``named_views["family_views"]``) and a
``meta["family_type"]`` that states a priori what the families are:

  heterogeneous_sources   different measurement / information sources
                          (mfeat: 6 image feature extractors; ROSMAP / BRCA: mRNA,
                          DNA methylation, miRNA)
  sequence_descriptors    different descriptor types computed from the same protein
                          sequence (GPSite ligand-binding residues: DNA, RNA, ZN, CA, ...)
  molecular_encodings     different encodings of the same molecule (RDKit descriptors,
                          ECFP4, FCFP4, atom pairs, torsions, MACCS; MoleculeNet tasks)

The study hypothesis: domain views help most when the families carry different
information (low inter-family error correlation), least when they re-encode the
same information.

Sources
  mfeat   UCI Multiple Features (Duin), https://archive.ics.uci.edu/dataset/72 ;
          OpenML 12/14/16/18/20/22 as fallback. Task: even vs odd digit (binary).
  ROSMAP, BRCA   preprocessed multi-omics of MOGONET (Wang et al., Nat Commun 2021),
          https://github.com/txWang/MOGONET ; fixed train/test split of the repository.
          BRCA (5 PAM50 subtypes) is made binary: most frequent subtype vs the rest.
  MoleculeNet BBBP, ClinTox (CT_TOX), Tox21 (SR-MMP), SIDER (hepatobiliary disorders),
          https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/ ; scaffold split.
  GPSite  binding residues for further ligands, same loader as ``atp_site``.
"""
from __future__ import annotations

import io
import tarfile
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ._base import BenchmarkDataset, default_cache_dir, download, families_by_rules
from .atp_site import load_atp_site
from .bace import CHEM_FAMILY_RULES, molecule_features_extended, scaffold_test_mask


def _stratified_test(y, frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        is_test[rng.choice(idx, size=int(round(frac * len(idx))), replace=False)] = True
    return is_test


# ------------------------------------------------------------------ mfeat
MFEAT = {"fou": "fourier", "fac": "profile_corr", "kar": "karhunen_loeve", "pix": "pixel",
         "zer": "zernike", "mor": "morphology"}
MFEAT_OPENML = {"fou": 14, "fac": 12, "kar": 16, "mor": 18, "pix": 20, "zer": 22}


def _mfeat_blocks(cache):
    out = cache / "mfeat"
    npz = out / "mfeat.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        return {k: z[k] for k in MFEAT}
    blocks = {}
    try:
        zp = download("https://archive.ics.uci.edu/static/public/72/multiple+features.zip",
                      out / "multiple_features.zip", min_bytes=100_000)

        def scan(name, data):
            base = Path(name).name
            for k in MFEAT:
                if base == f"mfeat-{k}":
                    blocks[k] = np.loadtxt(io.StringIO(data.decode()), dtype=np.float32)
            if name.endswith(".tar"):
                with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                    for m in tf.getmembers():
                        if m.isfile():
                            scan(m.name, tf.extractfile(m).read())

        with zipfile.ZipFile(zp) as zf:
            for n in zf.namelist():
                if not n.endswith("/"):
                    scan(n, zf.read(n))
    except Exception as exc:                                   # noqa: BLE001
        print(f"[mvfeature] UCI mfeat failed ({exc}); trying OpenML", flush=True)
    if len(blocks) < len(MFEAT):
        from sklearn.datasets import fetch_openml
        for k, did in MFEAT_OPENML.items():
            if k not in blocks:
                b = fetch_openml(data_id=did, as_frame=True, data_home=str(out / "openml"), parser="auto")
                blocks[k] = b.data.to_numpy(dtype=np.float32)
    n = {v.shape[0] for v in blocks.values()}
    if n != {2000}:
        raise ValueError(f"mfeat: unexpected row counts {n}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **blocks)
    return blocks


def load_mfeat(cache_dir=None, task="even_odd") -> BenchmarkDataset:
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    blocks = _mfeat_blocks(cache)
    digit = np.repeat(np.arange(10), 200)                     # 200 patterns per digit, in order
    if task == "even_odd":
        y = (digit % 2 == 1).astype(int)
    elif str(task).isdigit():
        y = (digit == int(task)).astype(int)
    else:
        raise ValueError("task must be 'even_odd' or a digit '0'-'9'")
    X = np.hstack([blocks[k] for k in MFEAT])
    names = [f"{MFEAT[k]}_{i}" for k in MFEAT for i in range(blocks[k].shape[1])]
    fam = {MFEAT[k]: [f"{MFEAT[k]}_{i}" for i in range(blocks[k].shape[1])] for k in MFEAT}
    return BenchmarkDataset(
        name="mfeat", X=X, y=y, groups=np.array([f"r{i}" for i in range(len(y))]),
        is_test=_stratified_test(y), feature_names=names,
        description=f"UCI Multiple Features (6 extractors, 649 features), handwritten digits, task {task}",
        split_params=dict(train_group_frac=0.8),
        meta={"unit": "digit image", "group": "row", "source": "UCI 72", "family_type": "heterogeneous_sources"},
        named_views={"family_views": fam},
    )


# ------------------------------------------------------------------ MOGONET multi-omics
MOGONET_RAW = "https://raw.githubusercontent.com/txWang/MOGONET/main"
OMICS = {1: "mrna", 2: "meth", 3: "mirna"}


def _mogonet(name, cache_dir):
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "mogonet" / name
    def get(f, mb=50):
        return download(f"{MOGONET_RAW}/{name}/{f}", out / f, min_bytes=mb)
    def num(path):
        try:
            return np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
        except ValueError:                                     # a header line
            return np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2, skiprows=1)
    Xs_tr, Xs_te, names, fam = [], [], [], {}
    for i, om in OMICS.items():
        tr = num(get(f"{i}_tr.csv"))
        te = num(get(f"{i}_te.csv"))
        try:
            fn = pd.read_csv(get(f"{i}_featname.csv", 10), header=None)[0].astype(str).tolist()
        except Exception:                                      # noqa: BLE001
            fn = [str(j) for j in range(tr.shape[1])]
        nm = [f"{om}_{f}" for f in fn][: tr.shape[1]]
        nm += [f"{om}_{j}" for j in range(len(nm), tr.shape[1])]
        Xs_tr.append(tr); Xs_te.append(te); names += nm; fam[om] = nm
    y_tr = num(get("labels_tr.csv", 5)).ravel().astype(int)
    y_te = num(get("labels_te.csv", 5)).ravel().astype(int)
    X = np.vstack([np.hstack(Xs_tr), np.hstack(Xs_te)])
    y = np.r_[y_tr, y_te]
    is_test = np.r_[np.zeros(len(y_tr), bool), np.ones(len(y_te), bool)]
    return X, y, is_test, names, fam


def load_rosmap(cache_dir=None) -> BenchmarkDataset:
    X, y, is_test, names, fam = _mogonet("ROSMAP", cache_dir)
    return BenchmarkDataset(
        name="rosmap", X=X, y=(y > 0).astype(int), groups=np.array([f"r{i}" for i in range(len(y))]),
        is_test=is_test, feature_names=names,
        description="ROSMAP Alzheimer's disease vs normal control: mRNA + methylation + miRNA (MOGONET split)",
        split_params=dict(train_group_frac=0.8),
        meta={"unit": "patient", "group": "row", "source": "MOGONET", "family_type": "heterogeneous_sources"},
        named_views={"family_views": fam},
    )


def load_brca(cache_dir=None) -> BenchmarkDataset:
    X, y, is_test, names, fam = _mogonet("BRCA", cache_dir)
    pos = np.bincount(y[~is_test]).argmax()
    return BenchmarkDataset(
        name="brca", X=X, y=(y == pos).astype(int), groups=np.array([f"r{i}" for i in range(len(y))]),
        is_test=is_test, feature_names=names,
        description=f"TCGA BRCA PAM50 subtype {pos} (most frequent) vs rest: mRNA + methylation + miRNA "
                    "(MOGONET split)",
        split_params=dict(train_group_frac=0.8),
        meta={"unit": "patient", "group": "row", "source": "MOGONET", "family_type": "heterogeneous_sources"},
        named_views={"family_views": fam},
    )


# ------------------------------------------------------------------ MoleculeNet (extended encodings)
DEEPCHEM = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets"
MOLNET = {
    "bbbp": dict(file="BBBP.csv", smiles="smiles", label="p_np", desc="BBBP blood-brain barrier penetration"),
    "clintox": dict(file="clintox.csv.gz", smiles="smiles", label="CT_TOX", desc="ClinTox clinical-trial toxicity"),
    "tox21_srmmp": dict(file="tox21.csv.gz", smiles="smiles", label="SR-MMP",
                        desc="Tox21 SR-MMP (mitochondrial membrane potential)"),
    "sider_hepato": dict(file="sider.csv.gz", smiles="smiles", label="Hepatobiliary disorders",
                         desc="SIDER hepatobiliary disorders"),
}


def load_molnet(name, cache_dir=None) -> BenchmarkDataset:
    spec = MOLNET[name]
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "molnet"
    npz = out / f"{name}_ext.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        X, y, scaff, names = z["X"], z["y"], z["scaffolds"], z["names"]
    else:
        path = download(f"{DEEPCHEM}/{spec['file']}", out / spec["file"], min_bytes=10_000)
        df = pd.read_csv(path)
        df = df[df[spec["label"]].notna()].reset_index(drop=True)
        print(f"[mvfeature] computing extended RDKit features for {name} ({len(df)} molecules) ...", flush=True)
        X, names, scaff, valid = molecule_features_extended(df[spec["smiles"]].astype(str).tolist())
        y = df.loc[valid, spec["label"]].to_numpy().astype(int)
        names = np.array(names)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, X=X, y=y, scaffolds=scaff, names=names)
    names = [str(n) for n in names]
    is_test = scaffold_test_mask(scaff)
    split = "deterministic scaffold split"
    yt = y[is_test].astype(int)
    if len(np.unique(yt)) < 2 or min(np.bincount(yt, minlength=2)) < 10:
        # the deterministic split left (almost) one class in test (BBBP): use a stratified,
        # seeded scaffold split instead (StratifiedGroupKFold, 1 of 5 folds, scaffolds never shared)
        from sklearn.model_selection import StratifiedGroupKFold
        _, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(
            np.zeros(len(y)), y, scaff))
        is_test = np.zeros(len(y), dtype=bool)
        is_test[te] = True
        split = "stratified scaffold split (seed 0)"
    return BenchmarkDataset(
        name=name, X=X, y=y.astype(int), groups=scaff, is_test=is_test,
        feature_names=names, description=f"{spec['desc']}, {split}, extended encodings (~8 600 features)",
        split_params=dict(train_group_frac=0.8),
        meta={"unit": "compound", "group": "Murcko scaffold", "source": "MoleculeNet",
              "family_type": "molecular_encodings"},
        named_views={"family_views": families_by_rules(names, CHEM_FAMILY_RULES)},
    )


# ------------------------------------------------------------------ GPSite ligands
GPSITE_LIGANDS = ("DNA", "RNA", "ZN", "CA", "MG", "HEM", "PEP")


def load_gpsite(ligand, cache_dir=None, max_train_groups=100):
    ds = load_atp_site(cache_dir=cache_dir, ligand=ligand, max_train_groups=max_train_groups)
    ds.meta["family_type"] = "sequence_descriptors"
    return ds


EXTRA_LOADERS = {
    "mfeat": load_mfeat,
    "rosmap": load_rosmap,
    "brca": load_brca,
    **{k: partial(load_molnet, k) for k in MOLNET},
    **{f"{lig.lower()}_site": partial(load_gpsite, lig) for lig in GPSITE_LIGANDS},
}
FAMILY_TYPE = {
    "allosite": "heterogeneous_sources", "mfeat": "heterogeneous_sources", "rosmap": "heterogeneous_sources",
    "brca": "heterogeneous_sources", "atp_site": "sequence_descriptors", "bace": "molecular_encodings",
    "bace_ext": "molecular_encodings", **{k: "molecular_encodings" for k in MOLNET},
    **{f"{lig.lower()}_site": "sequence_descriptors" for lig in GPSITE_LIGANDS},
}
