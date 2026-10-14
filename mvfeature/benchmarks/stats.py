"""Statistics for comparing methods over repeated runs.

Inputs are paired: method A and method B are scored on the same run (same
training subsample, same test set), so differences are computed per run.

What is reported per comparison
    mean_diff, ci95        mean of (A - B) and its t-based 95 % confidence interval
    p_paired               paired t-test, two-sided
    p_paired_greater       paired t-test, one-sided (A > B)
    p_student_greater      independent two-sample Student t-test, one-sided (A > B);
                           this is the test used in the MEF-AlloSite paper
    cohen_d                (mean_A - mean_B) / pooled SD   (the paper's effect size)
    cohen_dz               mean_diff / SD of the differences (paired effect size)
    p_wilcoxon             Wilcoxon signed-rank, two-sided (needs n >= 6 to reach 0.05)
    wins                   runs in which A beat B

With 3 runs a paired t-test has 2 degrees of freedom: p-values are unstable and
only very consistent differences come out below 0.05. Treat them as a
description of these runs; raise ``--repeats`` for inference.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps


def _bool_map(series, fn):
    """Boolean mask from a per-element predicate (robust to pandas string dtypes)."""
    return np.array([bool(fn(x)) for x in series], dtype=bool)


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled == 0:
        d = a.mean() - b.mean()
        return float("nan") if d == 0 else float(np.sign(d) * np.inf)
    return float((a.mean() - b.mean()) / pooled)


def cohen_dz(diff) -> float:
    diff = np.asarray(diff, float)
    if len(diff) < 2:
        return float("nan")
    sd = diff.std(ddof=1)
    if sd == 0:
        return float("nan") if diff.mean() == 0 else float(np.sign(diff.mean()) * np.inf)
    return float(diff.mean() / sd)


def paired_comparison(a, b) -> dict:
    """All statistics for two paired score vectors (higher score = better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    d = a - b
    out = {"n": n, "mean_a": np.nan, "mean_b": np.nan, "mean_diff": np.nan,
           "ci95_low": np.nan, "ci95_high": np.nan, "p_paired": np.nan,
           "p_paired_greater": np.nan, "p_student_greater": np.nan, "cohen_d": np.nan,
           "cohen_dz": np.nan, "p_wilcoxon": np.nan, "wins": np.nan}
    if n == 0:
        return out
    out.update(mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()),
               wins=int((d > 0).sum()))
    if n < 2:
        return out
    out["cohen_d"] = cohen_d(a, b)
    out["cohen_dz"] = cohen_dz(d)
    sd = d.std(ddof=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sd > 0:
            se = sd / np.sqrt(n)
            tcrit = sps.t.ppf(0.975, n - 1)
            out["ci95_low"] = float(d.mean() - tcrit * se)
            out["ci95_high"] = float(d.mean() + tcrit * se)
            out["p_paired"] = float(sps.ttest_rel(a, b).pvalue)
            out["p_paired_greater"] = float(sps.ttest_rel(a, b, alternative="greater").pvalue)
            try:
                out["p_wilcoxon"] = float(sps.wilcoxon(a, b).pvalue)
            except ValueError:
                pass
        if a.std(ddof=1) > 0 or b.std(ddof=1) > 0:
            out["p_student_greater"] = float(
                sps.ttest_ind(a, b, equal_var=True, alternative="greater").pvalue)
    return out


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs are left as NaN)."""
    p = np.asarray(pvals, float)
    adj = np.full(p.shape, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    if idx.size == 0:
        return adj
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def summarize(raw: pd.DataFrame, metrics) -> pd.DataFrame:
    """mean / sd / min / max per dataset and method."""
    rows = []
    for (ds, mid), g in raw.groupby(["dataset", "method_id"], sort=False):
        row = {"dataset": ds, "method_id": mid, "n_runs": len(g)}
        for m in metrics:
            v = g[m].to_numpy(float)
            v = v[np.isfinite(v)]
            row[f"{m}_mean"] = float(v.mean()) if len(v) else float("nan")
            row[f"{m}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            row[f"{m}_min"] = float(v.min()) if len(v) else float("nan")
            row[f"{m}_max"] = float(v.max()) if len(v) else float("nan")
        for extra in ("n_views", "n_features_used", "fit_seconds"):
            if extra in g:
                row[extra] = float(g[extra].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_table(raw: pd.DataFrame, pairs, metrics, comparison: str,
                   higher_is_better=None) -> pd.DataFrame:
    """Statistics for (method_a, method_b) pairs, per dataset and pooled ("ALL").

    Pooled rows stack the paired differences of every dataset x run. Runs that
    share a test set are not independent, so pooled p-values are optimistic.
    For lower-is-better metrics (Brier) the sign is flipped inside the tests, so
    a positive mean_diff / d and "wins" always mean "A is better"; mean_a and
    mean_b stay on the original scale.
    """
    higher_is_better = higher_is_better or {}
    rows = []
    wide = {m: raw.pivot_table(index=["dataset", "run"], columns="method_id", values=m) for m in metrics}
    datasets = list(dict.fromkeys(raw["dataset"]))
    for a, b in pairs:
        for m in metrics:
            W = wide[m]
            if a not in W.columns or b not in W.columns:
                continue
            have = set(W.index.get_level_values(0))
            for ds in datasets + (["ALL"] if len(datasets) > 1 else []):
                if ds != "ALL" and ds not in have:
                    continue
                sub = W if ds == "ALL" else W.loc[ds]
                if ds == "ALL":                    # pooled row only if >1 dataset contributes
                    both = sub[[a, b]].dropna()
                    if both.index.get_level_values(0).nunique() < 2:
                        continue
                sign = 1.0 if higher_is_better.get(m, True) else -1.0
                res = paired_comparison(sign * sub[a].to_numpy(), sign * sub[b].to_numpy())
                res["mean_a"], res["mean_b"] = sign * res["mean_a"], sign * res["mean_b"]
                if res["n"] == 0:
                    continue
                rows.append({"comparison": comparison, "dataset": ds, "metric": m,
                             "method_a": a, "method_b": b, **res})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_paired_holm"] = np.nan
        for _, idx in out.groupby(["dataset", "metric"]).groups.items():
            out.loc[idx, "p_paired_holm"] = holm(out.loc[idx, "p_paired"].to_numpy())
    return out


def rank_table(raw: pd.DataFrame, metric: str):
    """Average rank per method over dataset x run blocks, plus the Friedman test."""
    W = raw.pivot_table(index=["dataset", "run"], columns="method_id", values=metric).dropna(axis=1)
    W = W.dropna(axis=0)
    if W.shape[0] < 2 or W.shape[1] < 3:
        return pd.DataFrame(), {"chi2": np.nan, "p": np.nan, "blocks": int(W.shape[0])}
    ranks = W.rank(axis=1, ascending=False, method="average")
    tab = pd.DataFrame({
        "method_id": ranks.columns,
        "mean_rank": ranks.mean(axis=0).to_numpy(),
        f"{metric}_mean": W.mean(axis=0).to_numpy(),
    }).sort_values("mean_rank").reset_index(drop=True)
    try:
        chi2, p = sps.friedmanchisquare(*[W[c].to_numpy() for c in W.columns])
    except ValueError:
        chi2, p = np.nan, np.nan
    return tab, {"chi2": float(chi2), "p": float(p), "blocks": int(W.shape[0]),
                 "methods": int(W.shape[1])}


# ------------------------------------------------------------ cluster bootstrap
def _load_runs(pred_dir, label):
    """{run: (y, groups, {method_id: p})} from predictions/<label>_run<k>.npz."""
    from pathlib import Path
    runs = {}
    for f in sorted(Path(pred_dir).glob(f"{label}_run*.npz")):
        k = int(f.stem.rsplit("_run", 1)[1])
        with np.load(f, allow_pickle=False) as z:
            runs[k] = (z["y_true"].astype(int), z["groups"].astype(str),
                       {m: z[m] for m in z.files if m not in ("y_true", "groups")})
    return runs


def _sorted_blocks(y, s):
    order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    ss = np.asarray(s, dtype=float)[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    return order, np.asarray(y, dtype=float)[order], last


def _wap(y, s, w=None):
    """Weighted average precision (weights = row multiplicities), sklearn tie handling."""
    order, ys, last = _sorted_blocks(y, s)
    ws = np.ones(len(ys)) if w is None else np.asarray(w, float)[order]
    tp = np.cumsum(ws * ys)[last]
    tot = np.cumsum(ws)[last]
    npos = tp[-1]
    if npos <= 0 or npos >= tot[-1]:
        return float("nan")
    prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    rec = tp / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


_BOOT_CACHE = {}


def _boot_weights(picks, row_unit, n_units):
    """(B, n) float32 row multiplicities of every bootstrap replicate (cached)."""
    key = ("W", id(picks))
    if key not in _BOOT_CACHE:
        C = np.zeros((len(picks), n_units), dtype=np.float32)
        np.add.at(C, (np.repeat(np.arange(len(picks)), picks.shape[1]), picks.ravel()), 1.0)
        _BOOT_CACHE[key] = (picks, C[:, row_unit])
    return _BOOT_CACHE[key][1]


def _wap_boot(y, s, picks, row_unit, n_units, chunk=250):
    """Weighted AP of every bootstrap replicate (rows of ``picks`` = resampled units).
    Cached per prediction vector: a method shared by many comparisons is resampled once."""
    key = ("ap", id(s), id(picks))
    if key in _BOOT_CACHE:
        return _BOOT_CACHE[key][1]
    W_all = _boot_weights(picks, row_unit, n_units)
    order, ys, last = _sorted_blocks(y, s)
    out = np.empty(len(picks))
    for c0 in range(0, len(picks), chunk):
        W = W_all[c0:c0 + chunk][:, order]
        tp = np.cumsum(W * ys[None, :].astype(np.float32), axis=1, dtype=np.float64)[:, last]
        tot = np.cumsum(W, axis=1, dtype=np.float64)[:, last]
        npos = tp[:, -1:]
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
        rec = np.divide(tp, npos, out=np.zeros_like(tp), where=npos > 0)
        ap = np.sum(np.diff(np.concatenate([np.zeros((len(W), 1)), rec], axis=1), axis=1) * prec, axis=1)
        bad = (npos[:, 0] <= 0) | (npos[:, 0] >= tot[:, -1])
        ap[bad] = np.nan
        out[c0:c0 + chunk] = ap
    _BOOT_CACHE[key] = (s, out)          # keep s alive so its id stays unique
    return out


def cluster_bootstrap(runs, a, b, metric, n_boot=1000, seed=0, min_groups=5):
    """Paired bootstrap over test groups (proteins / scaffolds), averaging over runs.

    The resampling unit is the test group, so the interval reflects uncertainty
    about the test population, not only training randomness. For group AP the
    per-group AP difference (mean over runs) is bootstrapped; for pooled AP the
    groups are resampled and pooled AP is recomputed for A and B in every run.
    Returns diff (point estimate), 95 % percentile interval, the share of
    replicates <= 0 (one-sided bootstrap p for A > B) and the number of units.
    """
    from ..metrics import average_precision
    keys = [k for k, (_, _, P) in runs.items() if a in P and b in P]
    nan = {"boot_diff": np.nan, "boot_ci_low": np.nan, "boot_ci_high": np.nan,
           "boot_p_le0": np.nan, "boot_units": 0}
    if not keys:
        return nan
    rng = np.random.default_rng(seed)
    y0, g0, _ = runs[keys[0]]
    units = np.unique(g0)
    rows_of = {u: np.flatnonzero(g0 == u) for u in units}
    if metric == "group_average_precision":
        valid = [u for u in units if 0 < y0[rows_of[u]].sum() < len(rows_of[u])]
        if len(valid) < min_groups:
            return nan
        d = np.zeros(len(valid))
        for k in keys:
            y, _, P = runs[k]
            for i, u in enumerate(valid):
                r = rows_of[u]
                d[i] += average_precision(y[r], P[a][r]) - average_precision(y[r], P[b][r])
        d /= len(keys)
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boot = d[idx].mean(axis=1)
        point = float(d.mean())
        n_units = len(valid)
    elif metric == "average_precision":
        # cluster bootstrap = row weights (group multiplicities); vectorised weighted AP
        # gives exactly the AP of the concatenated resample, ~100x faster than a loop (V0.4.1)
        pkey = ("picks", id(g0), n_boot, seed)
        if pkey not in _BOOT_CACHE:
            _BOOT_CACHE[pkey] = (g0, np.searchsorted(units, g0), rng.integers(0, len(units), size=(n_boot, len(units))))
        _, row_unit, picks = _BOOT_CACHE[pkey]
        boot = np.zeros(n_boot)
        point = 0.0
        for k in keys:
            y, _, P = runs[k]
            point += _wap(y, P[a], None) - _wap(y, P[b], None)
            boot += _wap_boot(y, P[a], picks, row_unit, len(units)) - _wap_boot(y, P[b], picks, row_unit,
                                                                                 len(units))
        point /= len(keys)
        boot /= len(keys)
        n_units = len(units)
    else:
        raise ValueError("bootstrap supports 'average_precision' and 'group_average_precision'.")
    boot = boot[np.isfinite(boot)]
    if not len(boot):
        return nan
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"boot_diff": point, "boot_ci_low": float(lo), "boot_ci_high": float(hi),
            "boot_p_le0": float((boot <= 0).mean()), "boot_units": int(n_units)}


def add_bootstrap(pair: pd.DataFrame, pred_dir, comparisons, n_boot=1000, seed=0,
                  only_primary_fusion=("mean", "anchor"), row_filter=None):
    """Attach cluster-bootstrap columns to selected rows of the pairwise table.
    ``row_filter(method_a, method_b, comparison) -> bool`` can restrict it further (cost)."""
    cols = ["boot_diff", "boot_ci_low", "boot_ci_high", "boot_p_le0", "boot_units"]
    for c in cols:
        pair[c] = np.nan
    if n_boot <= 0 or not len(pair):
        return pair
    cache = {}
    sel = pair["comparison"].isin(comparisons) & pair["dataset"].ne("ALL") & pair["metric"].isin(
        ["average_precision", "group_average_precision"])
    if only_primary_fusion:
        prims = (only_primary_fusion,) if isinstance(only_primary_fusion, str) else tuple(only_primary_fusion)

        def primary(m):
            return "[" not in m or any(m.endswith(f"[{f}]") for f in prims)
        sel &= _bool_map(pair["method_a"], primary) & _bool_map(pair["method_b"], primary)
    # only the primary metric is bootstrapped: group AP where test groups exist, else pooled AP
    grp = set(pair.loc[(pair["metric"] == "group_average_precision") & pair["mean_a"].notna(), "dataset"])
    sel &= ~((pair["metric"] == "average_precision") & pair["dataset"].isin(grp))
    if row_filter is not None:
        sel &= pd.Series([bool(row_filter(a, b, c)) for a, b, c in
                          zip(pair["method_a"], pair["method_b"], pair["comparison"])], index=pair.index)
    _BOOT_CACHE.clear()
    todo = sorted(pair.index[sel], key=lambda i: str(pair.at[i, "dataset"]))   # one dataset at a time
    if todo:
        print(f"[mvfeature] cluster bootstrap: {len(todo)} comparisons x {n_boot} replicates", flush=True)
    for done_i, i in enumerate(todo):
        if done_i and done_i % 100 == 0:
            print(f"[mvfeature]   bootstrap {done_i}/{len(todo)}", flush=True)
        r = pair.loc[i]
        if r.dataset not in cache:
            _BOOT_CACHE.clear()                 # one dataset at a time (memory)
            cache.clear()
            cache[r.dataset] = _load_runs(pred_dir, r.dataset)
        res = cluster_bootstrap(cache[r.dataset], r.method_a, r.method_b, r.metric, n_boot, seed)
        for c in cols:
            pair.at[i, c] = res[c]
    _BOOT_CACHE.clear()
    return pair
