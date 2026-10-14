import numpy as np
import pandas as pd
from scipy import stats as sps

from mvfeature.benchmarks.stats import (cohen_d, cohen_dz, holm, paired_comparison,
                                        pairwise_table, rank_table, summarize)
from mvfeature.fusion.late import backward_prune, optimize_weights


def test_effect_sizes_by_hand():
    a = np.array([0.60, 0.62, 0.64])
    b = np.array([0.50, 0.53, 0.50])
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert np.isclose(cohen_d(a, b), (a.mean() - b.mean()) / pooled)
    d = a - b
    assert np.isclose(cohen_dz(d), d.mean() / d.std(ddof=1))
    assert np.isnan(cohen_d(a, a.copy())) or cohen_d(a, a.copy()) == 0


def test_paired_comparison_matches_scipy():
    a = np.array([0.60, 0.62, 0.64, 0.61])
    b = np.array([0.50, 0.53, 0.50, 0.55])
    r = paired_comparison(a, b)
    assert r["n"] == 4 and r["wins"] == 4
    assert np.isclose(r["p_paired"], sps.ttest_rel(a, b).pvalue)
    assert np.isclose(r["p_paired_greater"], sps.ttest_rel(a, b, alternative="greater").pvalue)
    assert np.isclose(r["p_student_greater"], sps.ttest_ind(a, b, alternative="greater").pvalue)
    assert r["ci95_low"] < r["mean_diff"] < r["ci95_high"]
    same = paired_comparison(a, a)
    assert same["mean_diff"] == 0 and np.isnan(same["p_paired"])


def test_holm():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def _raw():
    rows = []
    for ds in ("d1", "d2"):
        for run in range(3):
            for m, base in (("A", 0.70), ("B", 0.60), ("C", 0.65)):
                rows.append({"dataset": ds, "run": run, "method_id": m,
                             "average_precision": base + 0.01 * run,
                             "brier": 1 - base - 0.01 * run})
    return pd.DataFrame(rows)


def test_tables_and_sign_flip():
    raw = _raw()
    s = summarize(raw, ["average_precision", "brier"])
    assert len(s) == 6 and np.isclose(s.loc[0, "average_precision_mean"], 0.71)
    t = pairwise_table(raw, [("A", "B")], ["average_precision", "brier"], "demo",
                       {"average_precision": True, "brier": False})
    assert set(t["dataset"]) == {"d1", "d2", "ALL"}
    ap = t[(t.metric == "average_precision") & (t.dataset == "ALL")].iloc[0]
    br = t[(t.metric == "brier") & (t.dataset == "ALL")].iloc[0]
    assert ap["n"] == 6 and ap["wins"] == 6 and np.isclose(ap["mean_diff"], 0.10)
    assert br["wins"] == 6 and br["mean_diff"] > 0 and br["mean_a"] < br["mean_b"]   # lower Brier = better
    ranks, fried = rank_table(raw, "average_precision")
    assert list(ranks["method_id"]) == ["A", "C", "B"] and fried["blocks"] == 6


def test_fusion_weights_and_pruning():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    good = np.clip(0.5 + (y - 0.5) * 0.6 + 0.1 * rng.normal(size=400), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, size=400)
    oof = np.stack([np.column_stack([1 - p, p]) for p in (good, noise, noise[::-1])])
    w = optimize_weights(oof, y)
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all() and w[0] > 0.8
    keep = backward_prune(oof, y, "average_precision")
    assert keep[0] and keep.sum() < 3
