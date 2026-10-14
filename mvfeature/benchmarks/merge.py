"""Merge several result folders (e.g. one per dataset or per learner, run in
parallel terminals) into one folder and rebuild the report.

    python -m mvfeature.benchmarks.merge results_allo results_bace results_openml --out results_v03
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .report import write_report
from .run import HIGHER_IS_BETTER, METRICS

TABLES = ["raw_results.csv", "views.csv", "anchors.csv", "selected_features.csv", "datasets.csv"]
KEYS = {"raw_results.csv": ["dataset", "run", "method_id"], "datasets.csv": ["dataset"]}


def merge(folders, out, n_bootstrap=1000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        parts = [pd.read_csv(Path(f) / t) for f in folders if (Path(f) / t).exists()]
        if parts:
            df = pd.concat(parts, ignore_index=True)
            if t in KEYS:
                df = df.drop_duplicates(KEYS[t], keep="last")
            df.to_csv(out / t, index=False)
    pred_out = out / "predictions"
    pred_out.mkdir(exist_ok=True)
    merged = {}
    for f in folders:
        for p in sorted((Path(f) / "predictions").glob("*.npz")):
            with np.load(p, allow_pickle=False) as z:
                merged.setdefault(p.name, {}).update({k: z[k] for k in z.files})
    for name, arrs in merged.items():
        np.savez_compressed(pred_out / name, **arrs)
    cfgs = [json.loads((Path(f) / "run_config.json").read_text()) for f in folders
            if (Path(f) / "run_config.json").exists()]
    if cfgs:
        cfg = dict(cfgs[0])
        cfg["merged_from"] = [str(f) for f in folders]
        cfg["datasets"] = sorted({d for c in cfgs for d in c.get("datasets", [])})
        cfg["estimators"] = sorted({e for c in cfgs for e in c.get("estimators", [c.get("estimator", "rf")])})
        (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    return write_report(out, METRICS, HIGHER_IS_BETTER, n_bootstrap=n_bootstrap)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge MVFeature result folders")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args(argv)
    print(merge(a.folders, a.out, a.bootstrap))


if __name__ == "__main__":
    main()
