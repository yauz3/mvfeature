"""Public high-dimensional benchmarks from OpenML (downloaded with scikit-learn).

bioresponse  OpenML 4134: 3 751 molecules x 1 776 molecular descriptors, binary biological
             response (Boehringer Ingelheim / Kaggle 2012).
arcene       OpenML 1458: 200 serum mass spectra x 10 000 features (incl. random probes),
             cancer vs control (NIPS 2003 feature selection challenge). p >> n regime.

There are no natural groups: every row is its own group. A fixed stratified test
set (25 %, seed 0) is held out; runs resample 80 % of the remaining rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._base import BenchmarkDataset, default_cache_dir

OPENML = {
    "bioresponse": dict(data_id=4134, desc="Bioresponse (OpenML 4134): molecular descriptors -> "
                                           "biological response", unit="molecule"),
    "arcene": dict(data_id=1458, desc="ARCENE (OpenML 1458): mass spectra -> cancer vs control, "
                                      "p >> n with random probe features", unit="serum sample"),
}


def _fetch(name, cache_dir):
    try:
        from sklearn.datasets import fetch_openml
    except ImportError as exc:                     # pragma: no cover
        raise ImportError("scikit-learn is required") from exc
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out = cache / "openml"
    npz = out / f"{name}.npz"
    if npz.exists():
        z = np.load(npz, allow_pickle=False)
        return z["X"], z["y"], z["names"]
    print(f"[mvfeature] downloading {name} from OpenML ...", flush=True)
    b = fetch_openml(data_id=OPENML[name]["data_id"], as_frame=True, data_home=str(out), parser="auto")
    Xdf = b.data.apply(lambda c: c.astype("float64") if c.dtype.kind in "biuf" else c)
    Xdf = Xdf.select_dtypes(include=[np.number])
    X = Xdf.to_numpy(dtype=np.float32)
    target = b.target.astype(str).to_numpy()
    classes = sorted(set(target))
    if len(classes) != 2:
        raise ValueError(f"{name}: expected a binary target, got {classes}")
    # positive class = the minority label (or "1")
    pos = "1" if "1" in classes else min(classes, key=lambda c: (target == c).sum())
    y = (target == pos).astype(np.int8)
    names = np.array([str(c) for c in Xdf.columns])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, X=X, y=y, names=names)
    return X, y, names


def _load(name, cache_dir, test_frac=0.25):
    X, y, names = _fetch(name, cache_dir)
    rng = np.random.default_rng(0)
    is_test = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        is_test[rng.choice(idx, size=int(round(test_frac * len(idx))), replace=False)] = True
    return BenchmarkDataset(
        name=name, X=X, y=y.astype(int), groups=np.array([f"r{i}" for i in range(len(y))]),
        is_test=is_test, feature_names=[str(n) for n in names],
        description=OPENML[name]["desc"],
        split_params=dict(train_group_frac=0.8),
        meta={"unit": OPENML[name]["unit"], "group": "row", "source": f"OpenML {OPENML[name]['data_id']}"},
    )


def load_bioresponse(cache_dir=None) -> BenchmarkDataset:
    return _load("bioresponse", cache_dir)


def load_arcene(cache_dir=None) -> BenchmarkDataset:
    return _load("arcene", cache_dir)
