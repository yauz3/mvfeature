"""Dataset-level ("paper") statistics for the domain-view study.

    python -m mvfeature.benchmarks.paper results_v06 --out paper_tables

Each independent problem counts once (allosite Test 1/2/3 are averaged; they share
proteins). Per problem the primary metric (group AP where test groups exist, else AP)
is averaged over repeats; contrasts are then tested ACROSS problems (Demšar 2006):
wins, median / mean difference, Wilcoxon signed-rank, Holm correction within each
learner, rank-biserial effect size, and a TOST equivalence test (paired t, margin
``--margin``, default 0.01 absolute AP) for the comparisons with the strongest single
model (CatBoost). Also: per-learner table of the feature-grouping effect and average
ranks with the Friedman test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GROUPED = ("allosite", "atp_site", "dna_site", "rna_site", "zn_site", "ca_site", "hem_site", "mg_site",
           "pep_site")
DEFAULT_EXCLUDE = ("mfeat",)          # ceiling (AP ~ 0.999 for every method)


def problem_scores(raw: pd.DataFrame, exclude=DEFAULT_EXCLUDE) -> pd.DataFrame:
    """(problem x method_id) mean primary metric."""
    r = raw.copy()
    r["problem"] = r["dataset"].astype(str).str.replace(r"_test\d+$", "", regex=True)
    r = r[~r["problem"].isin(exclude)]
    use_g = r["problem"].isin(GROUPED) & r["group_average_precision"].notna()
    r["pm"] = np.where(use_g, r["group_average_precision"], r["average_precision"])
    per_set = r.groupby(["problem", "dataset", "method_id"])["pm"].mean()
    return per_set.groupby(["problem", "method_id"]).mean().unstack()


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * p[ok][i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def tost(d, margin):
    """Paired TOST on problem-level differences: equivalent if both one-sided p < 0.05."""
    d = np.asarray(d, float)
    n = len(d)
    if n < 3 or np.std(d, ddof=1) == 0:
        return np.nan, (np.nan, np.nan)
    se = np.std(d, ddof=1) / np.sqrt(n)
    t_lo = (d.mean() + margin) / se
    t_hi = (d.mean() - margin) / se
    p_lo = 1 - stats.t.cdf(t_lo, n - 1)
    p_hi = stats.t.cdf(t_hi, n - 1)
    half = stats.t.ppf(0.95, n - 1) * se
    return float(max(p_lo, p_hi)), (float(d.mean() - half), float(d.mean() + half))


def contrast(S, a, b, margin=None):
    if a not in S or b not in S:
        return None
    d = (S[a] - S[b]).dropna()
    if len(d) < 3:
        return None
    nz = d[d != 0]
    try:
        w = stats.wilcoxon(nz) if len(nz) >= 3 else None
    except ValueError:
        w = None
    rb = np.nan
    if len(nz):
        r = stats.rankdata(np.abs(nz))
        rb = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    row = {"A": a, "B": b, "n": int(len(d)), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
           "median_diff": float(d.median()), "mean_diff": float(d.mean()),
           "p_wilcoxon": float(w.pvalue) if w is not None else np.nan, "rank_biserial": rb}
    if margin is not None:
        p_eq, ci = tost(d.to_numpy(), margin)
        row.update({"tost_margin": margin, "p_tost": p_eq, "ci90_low": ci[0], "ci90_high": ci[1]})
    return row


def learners_in(S):
    return sorted({c.split("@", 1)[1].split("[")[0] for c in S.columns if "@" in c})


def build(S, margin=0.01):
    rows = []
    boosts = [b for b in ("cat", "xgb", "lgbm") if f"full_tuned@{b}" in S]
    for L in learners_in(S):
        fam = f"family_views_anchor@{L}[mean]"
        naive = f"family_views@{L}[mean]"
        pairs = [
            # 1) does the DOMAIN structure matter? (same learner, same view sizes, random members)
            (naive, f"family_views_shuffled@{L}[mean]", "domain views vs matched random (naive mean)", None),
            (fam, f"family_views_shuffled_anchor@{L}[mean]", "domain views vs matched random (+anchors)", None),
            (f"family_views_anchor@{L}[select]", f"family_views_shuffled_anchor@{L}[select]",
             "domain views vs matched random (CV select)", None),
            # 2) against generated partitions from the literature and from feature selection
            (naive, f"spfp@{L}[mean]", "domain views vs SPFP (literature FSP)", None),
            (fam, f"rr_views_anchor@{L}[mean]", "domain views vs round-robin FSP (+anchors)", None),
            (naive, f"pool_auto@{L}", "domain views vs relevance-selected pool (feature selection)", None),
            (f"spfp@{L}[mean]", f"family_views_shuffled@{L}[mean]", "SPFP vs matched random", None),
            # 3) against single models of the same learner
            (naive, f"full_tuned@{L}", "domain views (naive mean) vs tuned single model", None),
            (fam, f"full_tuned@{L}", "domain views (+anchors) vs tuned single model", None),
            (f"pool_auto@{L}", f"full@{L}", "feature selection (pool) vs all features", None),
            (f"spfp@{L}[mean]", f"full_tuned@{L}", "SPFP vs tuned single model", None),
            # 4) secondary
            (f"family_views_anchor@{L}[select]", fam, "CV fusion selection vs mean", None),
            (f"rg_consensus_anchor@{L}[select]", f"rg_consensus_shuffled_anchor@{L}[select]",
             "consensus graph vs matched random", None),
        ]
        pairs += [(naive, f"full_tuned@{b}", f"domain views (naive mean) vs tuned {b.upper()}",
                   margin if b == "cat" else None) for b in boosts if b != L]
        pairs += [(fam, f"full_tuned@{b}", f"domain views (+anchors) vs tuned {b.upper()}",
                   margin if b == "cat" else None) for b in boosts if b != L]
        block = []
        for a, b, label, m in pairs:
            r = contrast(S, a, b, m)
            if r:
                r.update({"learner": L, "contrast": label})
                block.append(r)
        if block:
            adj = holm([r["p_wilcoxon"] for r in block])
            for r, h in zip(block, adj):
                r["p_holm"] = h
            rows += block
    return pd.DataFrame(rows)


def grouping_effect_table(S):
    """Per learner: mean score and wins of the grouped variants against the tuned single model."""
    rows = []
    for L in learners_in(S):
        ref = f"full_tuned@{L}"
        for name, mid in (("tuned single model, all features", ref), ("single model, all features", f"full@{L}"),
                          ("single model, relevance-selected pool", f"pool_auto@{L}"),
                          ("domain views (naive mean)", f"family_views@{L}[mean]"),
                          ("domain views (+anchors)", f"family_views_anchor@{L}[mean]"),
                          ("matched random views (naive mean)", f"family_views_shuffled@{L}[mean]"),
                          ("matched random views (+anchors)", f"family_views_shuffled_anchor@{L}[mean]"),
                          ("SPFP (literature FSP)", f"spfp@{L}[mean]"),
                          ("round-robin FSP (+anchors)", f"rr_views_anchor@{L}[mean]")):
            if mid not in S:
                continue
            d = (S[mid] - S[ref]).dropna() if ref in S and mid != ref else pd.Series(dtype=float)
            rows.append({"learner": L, "variant": name, "method_id": mid, "n": int(S[mid].notna().sum()),
                         "mean_score": float(S[mid].mean()),
                         "wins_vs_tuned": f"{int((d > 0).sum())}/{len(d)}" if len(d) else "–",
                         "mean_gain_vs_tuned": float(d.mean()) if len(d) else np.nan})
    return pd.DataFrame(rows)


def ranks(S, ids):
    ids = [i for i in ids if i in S]
    T = S[ids].dropna()
    if T.shape[0] < 3 or T.shape[1] < 3:
        return pd.DataFrame(), np.nan, 0
    R = T.rank(axis=1, ascending=False).mean().sort_values()
    p = stats.friedmanchisquare(*[T[c] for c in T.columns]).pvalue
    return R.rename("mean_rank").to_frame().assign(mean_score=T.mean()[R.index]), p, T.shape[0]


def _md(df, cols, fmt):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(fmt(c, r[c]) for c in cols) + " |\n" for _, r in df.iterrows())
    return head + body


def _f(c, v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "–"
        if c.startswith("p_"):
            return "<0.001" if v < 0.001 else f"{v:.3f}"
        return f"{v:+.4f}" if "diff" in c or "gain" in c or c.startswith("ci") else f"{v:.3f}"
    return f"`{v}`" if c in ("A", "B", "method_id") else str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description="dataset-level statistics for the paper")
    ap.add_argument("results", nargs="+", help="result folder(s); several are concatenated")
    ap.add_argument("--out", default="paper_tables")
    ap.add_argument("--margin", type=float, default=0.01, help="TOST equivalence margin (absolute)")
    ap.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDE))
    a = ap.parse_args(argv)
    raw = pd.concat([pd.read_csv(Path(f) / "raw_results.csv") for f in a.results], ignore_index=True)
    raw = raw.drop_duplicates(["dataset", "run", "method_id"], keep="last")
    S = problem_scores(raw, a.exclude)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "problem_scores.csv")
    C = build(S, a.margin)
    C.to_csv(out / "contrasts.csv", index=False)
    G = grouping_effect_table(S)
    G.to_csv(out / "grouping_effect.csv", index=False)
    key = [c for c in S.columns if c.startswith(("full_tuned@", "family_views_anchor@", "family_views@",
                                                  "family_views_shuffled@", "spfp@", "pool_auto@"))
           and (c.endswith("[mean]") or "[" not in c)]
    R, p_fr, n_fr = ranks(S, key)
    if len(R):
        R.to_csv(out / "ranks.csv")

    L = [f"# Dataset-level statistics ({S.shape[0]} independent problems)\n",
         f"Problems: {', '.join(S.index)}. Excluded: {', '.join(a.exclude) or '–'}. "
         "Allosite Test 1/2/3 averaged. Primary metric: group AP (protein-level sets) else AP. "
         "Tests across problems: Wilcoxon signed-rank (Holm within learner); TOST equivalence vs CatBoost "
         f"with margin ±{a.margin}.\n"]
    if len(C):
        L.append("## Contrasts\n")
        for lrn, g in C.groupby("learner", sort=False):
            L.append(f"### base learner `{lrn}`\n")
            cols = ["contrast", "A", "B", "n", "wins", "losses", "median_diff", "mean_diff", "p_wilcoxon", "p_holm",
                    "rank_biserial"] + (["p_tost", "ci90_low", "ci90_high"] if "p_tost" in g else [])
            L.append(_md(g, cols, _f) + "\n")
    if len(G):
        L.append("## Effect of feature grouping per base learner (vs the tuned single model of that learner)\n")
        L.append(_md(G, ["learner", "variant", "method_id", "n", "mean_score", "wins_vs_tuned",
                         "mean_gain_vs_tuned"], _f) + "\n")
    if len(R):
        L.append(f"## Average ranks ({n_fr} problems with every method; Friedman p = {_f('p_', p_fr)})\n")
        L.append(_md(R.reset_index().rename(columns={"index": "method_id"}), ["method_id", "mean_rank", "mean_score"],
                     _f) + "\n")
    (out / "paper_tables.md").write_text("\n".join(L), encoding="utf-8")
    print(f"written: {out / 'paper_tables.md'}")


if __name__ == "__main__":
    main()
