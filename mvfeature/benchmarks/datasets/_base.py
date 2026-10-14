"""Shared dataset container, download helper and the per-run split."""
from __future__ import annotations

import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def default_cache_dir() -> Path:
    root = os.environ.get("MVFEATURE_CACHE")
    p = Path(root) if root else Path.home() / ".cache" / "mvfeature"
    p.mkdir(parents=True, exist_ok=True)
    return p


def download(urls, dest: Path, min_bytes: int = 1, retries: int = 3, timeout: int = 180) -> Path:
    """Fetch the first working URL to ``dest`` (skipped when already cached)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(urls, str):
        urls = [urls]
    last = None
    for url in urls:
        for attempt in range(retries):
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "mvfeature/0.1"})
                with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
                    shutil.copyfileobj(r, fh)
                if tmp.stat().st_size < min_bytes:
                    raise IOError(f"file too small ({tmp.stat().st_size} bytes)")
                tmp.replace(dest)
                return dest
            except Exception as exc:        # noqa: BLE001 - try next attempt / mirror
                last = exc
                if tmp.exists():
                    tmp.unlink()
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {dest.name} from {list(urls)}: {last}")


def download_many(items, workers: int = 8, label: str = "files"):
    """items: list of (urls, dest, min_bytes). Parallel, cached."""
    todo = [it for it in items if not (Path(it[1]).exists() and Path(it[1]).stat().st_size >= it[2])]
    if todo:
        print(f"[mvfeature] downloading {len(todo)} {label} ...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda it: download(*it), todo))
    return [Path(it[1]) for it in items]


@dataclass
class BenchmarkDataset:
    """Feature table with a predefined external test set.

    X             float32 (n_samples, n_features), raw (NaN allowed)
    y             0/1 labels
    groups        protein id / scaffold id: rows of one group never straddle a split
    is_test       True for rows of the fixed external test set
    split_params  per-run training resampling (see ``make_split``)
    """
    name: str
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    is_test: np.ndarray
    feature_names: list
    description: str = ""
    split_params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    named_views: dict = field(default_factory=dict)   # dataset-specific fixed views (reference methods)
    test_sets: dict = field(default_factory=dict)     # name -> boolean row mask (default: one "test")

    def __post_init__(self):
        if not self.test_sets:
            self.test_sets = {"test": np.asarray(self.is_test, dtype=bool)}

    def make_split(self, seed: int):
        """Training rows for one run + the fixed test rows.

        Each run draws a different subset of training groups (default 80 %),
        optionally undersamples negatives, and always evaluates on the same
        external test set - the protocol of the MEF-AlloSite paper.
        """
        sp = dict(train_group_frac=0.8, max_train_groups=None, neg_pos_ratio=None,
                  undersample_per_group=False)
        sp.update(self.split_params)
        rng = np.random.default_rng(seed)
        train_mask = ~self.is_test
        train_groups = np.unique(self.groups[train_mask])
        n_take = int(round(sp["train_group_frac"] * len(train_groups)))
        if sp["max_train_groups"]:
            n_take = min(n_take, int(sp["max_train_groups"]))
        n_take = max(2, min(n_take, len(train_groups)))
        chosen = rng.choice(train_groups, size=n_take, replace=False)
        tr = np.flatnonzero(train_mask & np.isin(self.groups, chosen))

        ratio = sp["neg_pos_ratio"]
        if ratio:
            y_tr = self.y[tr]
            if sp["undersample_per_group"]:
                keep = []
                g_tr = self.groups[tr]
                for g in np.unique(g_tr):
                    rows = tr[g_tr == g]
                    pos = rows[self.y[rows] == 1]
                    neg = rows[self.y[rows] == 0]
                    n_neg = int(min(len(neg), ratio * len(pos)))   # no positives -> group dropped
                    keep.append(pos)
                    if n_neg:
                        keep.append(rng.choice(neg, size=n_neg, replace=False))
                tr = np.sort(np.concatenate(keep))
            else:
                pos = tr[y_tr == 1]
                neg = tr[y_tr == 0]
                n_neg = int(min(len(neg), ratio * len(pos)))
                tr = np.sort(np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)]))
        te = np.flatnonzero(self.is_test)
        return tr, te

    def summary(self) -> dict:
        tr = ~self.is_test
        return {
            "dataset": self.name,
            "n_features": int(self.X.shape[1]),
            "train_rows": int(tr.sum()), "train_pos": int(self.y[tr].sum()),
            "train_groups": int(len(np.unique(self.groups[tr]))),
            "test_rows": int(self.is_test.sum()), "test_pos": int(self.y[self.is_test].sum()),
            "test_groups": int(len(np.unique(self.groups[self.is_test]))),
            "test_sets": ", ".join(f"{k}:{int(m.sum())}" for k, m in self.test_sets.items()),
        }


def families_by_rules(names, rules, min_size: int = 3, other: str = "other"):
    """Group feature names into descriptor families: rules = [(family, predicate), ...].

    The first matching rule wins; unmatched names and families smaller than
    ``min_size`` go to ``other`` (dropped if that is still smaller than min_size).
    Used for domain ("family") views, e.g. fingerprint types or descriptor sources.
    """
    fam = {}
    for n in names:
        key = next((f for f, pred in rules if pred(n)), other)
        fam.setdefault(key, []).append(n)
    out, rest = {}, []
    for k, v in fam.items():
        (out.__setitem__(k, v) if (len(v) >= min_size and k != other) else rest.extend(v))
    if len(rest) >= min_size:
        out[other] = rest
    return out
