"""Benchmark runner.

    python -m mvfeature.benchmarks.run --profile v3 --repeats 5 --estimators rf et

For every dataset and every run (seed) each method x base learner is fitted on the same
training subsample and scored on the same fixed external test set(s), so all
comparisons are paired. A dataset with several test sets (allosite: Test 1/2/3)
is fitted once per run and reported as ``allosite_test1`` ... Results are
appended to ``raw_results.csv`` as they arrive; ``--resume`` continues an
interrupted benchmark.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .. import __version__
from .._utils import MEMO
from .datasets import DEFAULT_DATASETS, FAMILY_DATASETS, FAMILY_TYPE, LOADERS, load_dataset
from .methods import (ALL_METHODS, BASELINE_METHODS, DEFAULT_LEARNERS, PROFILES, fit_method, method_id,
                      valid_learner)
from .report import write_report

METRICS = ["roc_auc", "average_precision", "f1_top_n", "brier",
           "group_average_precision", "group_roc_auc", "group_f1_top1"]
HIGHER_IS_BETTER = {m: m != "brier" for m in METRICS}
MIN_EVAL_GROUPS = 5
ANCHOR_COLUMNS = ["oof_local_mean", "oof_anchor_mean", "oof_all_mean", "oof_union", "oof_all",
                  "err_corr_union_vs_local", "err_corr_all_vs_local"]
VIEW_COLUMNS = ["dataset", "run", "method", "learner", "view", "view_learner", "strategy", "level",
                "n_features", "n_estimators",
                "w_mean", "w_anchor", "w_anchor_cv", "w_score_weighted", "w_weighted_logloss",
                "w_regularized_weighted", "w_weighted_rank",
                "w_pruned_mean", "oof_roc_auc", "oof_average_precision",
                "oof_group_average_precision", "mean_error_corr", "mean_disagreement",
                "oof_status", "oof_mean_jaccard", "first_features"]


def group_index(y_true, groups):
    """Row indices of every test group that contains both classes."""
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.r_[True, groups[order][1:] != groups[order][:-1], True])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = order[a:b]
        s = int(y_true[rows].sum())
        if 0 < s < len(rows):
            out.append(rows)
    return out


def score(y_true, p, group_rows=None) -> dict:
    """Test-set metrics.

    Pooled over all test rows: roc_auc, average_precision, brier and f1_top_n (F1 when
    the n highest scores are called positive, n = number of true positives, so
    precision = recall).
    Per group, then averaged (the MEF-AlloSite protocol: rank the pockets of each
    protein): group_average_precision, group_roc_auc and group_f1_top1 (F1 when only
    the top-ranked item of the group is called positive). NaN when fewer than
    MIN_EVAL_GROUPS test groups contain both classes.
    """
    y_true = np.asarray(y_true)
    n_pos = int(y_true.sum())
    top = np.argsort(-p, kind="stable")[:n_pos]
    out = {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "average_precision": float(average_precision_score(y_true, p)),
        "f1_top_n": float(y_true[top].sum()) / max(n_pos, 1),
        "brier": float(brier_score_loss(y_true, p)),
        "group_average_precision": np.nan, "group_roc_auc": np.nan, "group_f1_top1": np.nan,
        "n_eval_groups": 0 if group_rows is None else len(group_rows),
    }
    if group_rows is not None and len(group_rows) >= MIN_EVAL_GROUPS:
        aps, aucs, f1s = [], [], []
        for rows in group_rows:
            yg, pg = y_true[rows], p[rows]
            aps.append(average_precision_score(yg, pg))
            aucs.append(roc_auc_score(yg, pg))
            hit = float(yg[int(np.argmax(pg))])
            f1s.append(2.0 * hit / (yg.sum() + 1.0))      # precision = hit, recall = hit / n_pos
        out.update(group_average_precision=float(np.mean(aps)), group_roc_auc=float(np.mean(aucs)),
                   group_f1_top1=float(np.mean(f1s)))
    return out


FEATURE_COLUMNS = ["dataset", "run", "method", "learner", "n_selected", "features"]
SELECTING = ("pool_", "rg_", "selector_", "sel_")


def _regime(ds, tr):
    """Feature regime of one training sample: raw and effective feature counts, p/n."""
    from ..core.preprocess import TabularPreprocessor
    from ..views.relevance_graph import auto_pool_size
    pp = TabularPreprocessor().fit(ds.X[tr])
    p_eff = len(pp.feature_names_out_)
    n, pos = len(tr), int(ds.y[tr].sum())
    return {"p_raw": int(ds.X.shape[1]), "p_effective": int(p_eff), "n_train_run": int(n),
            "n_pos_run": pos, "p_over_n": round(p_eff / max(n, 1), 2),
            "p_over_pos": round(p_eff / max(pos, 1), 2), "pool_auto": int(auto_pool_size(p_eff)),
            "regime": ("p>>n" if p_eff > 5 * n else "p>n" if p_eff > n else "p<n")}


def run_benchmark(datasets, methods, repeats=3, seed=42, out_dir="results", cache_dir=None,
                  n_jobs=-1, tree_budget=500, cv=3, resume=False, dataset_kwargs=None,
                  n_bootstrap=1000, estimators=("rf", "et"), boost=(), oof=True):
    estimators = list(estimators)
    boost = [b for b in boost if b not in estimators]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_path, views_path = out / "raw_results.csv", out / "views.csv"
    anchors_path, feats_path = out / "anchors.csv", out / "selected_features.csv"
    fusion_path = out / "fusion_scores.csv"
    done = set()
    if resume and raw_path.exists():
        prev = pd.read_csv(raw_path)
        done = set(zip(prev["dataset"], prev["run"], prev["method_key"]))
    else:
        for p in (raw_path, views_path, anchors_path, feats_path, fusion_path):
            if p.exists():
                p.unlink()

    def append(path, rows):
        if not len(rows):
            return
        df = pd.DataFrame(rows)
        df.to_csv(path, mode="a", header=not path.exists(), index=False)

    # matched-random twins need their reference model (same learner) in memory
    keep_refs = {m.split("~", 1)[1] for m in methods if m.startswith("rand~")}
    ds_rows = []
    t_start = time.time()
    for ds_name in datasets:
        try:
            ds = load_dataset(ds_name, cache_dir=cache_dir, **(dataset_kwargs or {}).get(ds_name, {}))
        except Exception as exc:                       # noqa: BLE001 - one failing download must not stop the study
            print(f"\n!!! {ds_name} could not be loaded and is skipped: {exc}", flush=True)
            continue
        print(f"\n=== {ds.name}: {ds.description}\n    {ds.summary()}", flush=True)
        regime = None
        for run in range(repeats):
            run_seed = seed + run
            tr, te = ds.make_split(run_seed)
            if regime is None:
                regime = _regime(ds, tr)
                fv = ds.named_views.get("family_views") or {}
                ds_rows.append({**ds.summary(), **regime, "n_families": len(fv),
                                "description": ds.description, **ds.meta,
                                "family_type": ds.meta.get("family_type", FAMILY_TYPE.get(ds.name, "")),
                                "named_views": ",".join(k for k, v in ds.named_views.items() if v),
                                **{f"split_{k}": v for k, v in ds.split_params.items()}})
                print(f"    feature regime: {regime}", flush=True)
            Xtr, ytr, gtr = ds.X[tr], ds.y[tr], ds.groups[tr]
            Xte, yte = ds.X[te], ds.y[te]
            print(f"--- run {run + 1}/{repeats} (seed {run_seed}): train {len(tr)} rows / "
                  f"{int(ytr.sum())} pos / {len(np.unique(gtr))} groups; test {len(te)} rows / "
                  f"{int(yte.sum())} pos", flush=True)
            MEMO.clear()
            fitted = {}
            multi = len(ds.test_sets) > 1
            blocks = []
            for tname, mask in ds.test_sets.items():
                rows_t = np.flatnonzero(mask[te])          # positions inside te
                label = f"{ds.name}_{tname}" if multi else ds.name
                pred_path = out / "predictions" / f"{label}_run{run}.npz"
                preds = {}
                if resume and pred_path.exists():
                    with np.load(pred_path, allow_pickle=False) as z:
                        preds = {k: z[k] for k in z.files}
                yt = yte[rows_t]
                preds["y_true"] = yt.astype(np.int8)
                preds["groups"] = ds.groups[te][rows_t].astype(str)
                blocks.append(dict(label=label, rows=rows_t, y=yt, preds=preds, path=pred_path,
                                   g_rows=group_index(yt, ds.groups[te][rows_t])))
            for name in methods:
                for learner in estimators + (boost if name in BASELINE_METHODS else []):
                    key = f"{name}@{learner}"
                    if (blocks[0]["label"], run, key) in done:
                        continue
                    ref = name.split("~", 1)[1] if name.startswith("rand~") else None
                    if ref and f"{ref}@{learner}" not in fitted:   # resumed run: rebuild the reference
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            r0 = fit_method(ref, Xtr, ytr, gtr, ds.feature_names, run_seed, n_jobs=n_jobs,
                                            tree_budget=tree_budget, cv=cv, fitted=fitted,
                                            named_views=ds.named_views, estimator=learner, oof=oof)
                        if r0 is not None:
                            fitted[f"{ref}@{learner}"] = r0[0]
                    t0 = time.time()
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = fit_method(
                                name, Xtr, ytr, gtr, ds.feature_names, run_seed, n_jobs=n_jobs,
                                tree_budget=tree_budget, cv=cv, fitted=fitted, named_views=ds.named_views,
                                estimator=learner, oof=oof)
                    except ImportError as exc:          # e.g. lightgbm / xgboost not installed
                        print(f"    {key:34s} skipped: {exc}", flush=True)
                        continue
                    if res is None:                    # method not defined for this dataset
                        continue
                    clf, fusions, info = res
                    fit_s = time.time() - t0
                    if name in keep_refs:
                        fitted[key] = clf
                    P = clf.predict_view_proba(Xte)
                    align = clf.oof_alignment_ or {}
                    anchor_rep = clf.anchor_report_ or {}
                    rows, shown = [], []
                    for blk in blocks:
                        for fz in fusions:
                            w = clf.view_weights_ if fz is None else clf.fusion_weight_vector(fz)
                            p = clf.combine(P, fz)[blk["rows"], 1]
                            mid = method_id(name, learner, fz)
                            blk["preds"][mid] = p.astype(np.float64)
                            used = np.unique(np.concatenate(
                                [v.features for v, wi in zip(clf.views_, w) if wi > 0]))
                            rows.append({
                                "dataset": blk["label"], "run": run, "seed": run_seed, "method": name,
                                "learner": learner, "method_key": key,
                                "fusion": "single" if fz is None else fz, "method_id": mid,
                                **score(blk["y"], p, blk["g_rows"]),
                                "n_views": int(len(clf.views_)),
                                "n_anchor_views": int(sum(v.level in ("anchor_union", "anchor_all")
                                                          for v in clf.views_)),
                                "n_views_used": int((np.asarray(w) > 0).sum()),
                                "n_features_used": int(len(used)), "total_trees": clf.total_trees_,
                                "fit_seconds": round(fit_s, 2), "train_rows": int(len(tr)),
                                "n_features_in": int(len(clf.feature_names_used_)),
                                "oof_status": clf.oof_status_, "oof_scoring": clf.scoring_,
                                "oof_mean_jaccard": align.get("mean_jaccard"),
                                "oof_mean_ari": align.get("mean_ari"),
                                "oof_n_unmatched": align.get("n_unmatched"),
                                "selected_fusion": clf.selected_fusion_ or "",
                                "anchor_cv_weight": clf.fusion_info_.get("anchor_cv", {}).get("anchor_weight"),
                                "meta_cv_score": clf.meta_cv_scores_.get(fz or "", np.nan) if fz != "select"
                                else clf.meta_cv_scores_.get(clf.selected_fusion_ or "", np.nan),
                                "info": json.dumps(info) if info else "",
                            })
                        shown.append(rows[-len(fusions)])
                    append(raw_path, rows)
                    vs = clf.view_summary().rename(columns={"learner": "view_learner"})
                    vs.insert(0, "learner", learner)
                    vs.insert(0, "method", name)
                    vs.insert(0, "run", run)
                    vs.insert(0, "dataset", ds.name)
                    div = clf.diversity_ or {}
                    vs["mean_error_corr"] = div.get("mean_error_corr", np.nan)
                    vs["mean_disagreement"] = div.get("mean_disagreement", np.nan)
                    vs["oof_status"] = clf.oof_status_
                    vs["oof_mean_jaccard"] = align.get("mean_jaccard")
                    append(views_path, vs.reindex(columns=VIEW_COLUMNS).to_dict("records"))
                    if clf.meta_cv_scores_:
                        fs_rows = clf.fusion_summary()
                        append(fusion_path, [{"dataset": ds.name, "run": run, "method": name, "learner": learner,
                                              "fusion": r.fusion, "meta_cv_score": r.meta_cv_score,
                                              "oof_in_sample": r.oof_in_sample, "selected": bool(r.selected),
                                              "oof_ari": align.get("mean_ari"), "oof_nmi": align.get("mean_nmi")}
                                             for r in fs_rows.itertuples()])
                    if anchor_rep:
                        append(anchors_path, [{"dataset": ds.name, "run": run, "method": name,
                                               "learner": learner, **{c: anchor_rep.get(c) for c in
                                                                      ANCHOR_COLUMNS}}])
                    if name.startswith(SELECTING):
                        loc = [v.features for v in clf.views_ if v.level != "anchor_all"]
                        sel = np.unique(np.concatenate(loc)) if loc else np.array([], dtype=int)
                        if len(sel):
                            append(feats_path, [{"dataset": ds.name, "run": run, "method": name,
                                                 "learner": learner, "n_selected": int(len(sel)),
                                                 "features": "|".join(map(str, clf.feature_names_used_[sel]))}])
                    txt = []
                    for r in shown:
                        g = (f"/gAP {r['group_average_precision']:.3f}"
                             if np.isfinite(r["group_average_precision"]) else "")
                        txt.append(f"{r['dataset'].replace(ds.name + '_', '')}: AP {r['average_precision']:.3f}{g}")
                    print(f"    {key:34s} {' | '.join(txt)}  views={len(clf.views_):2d} ({fit_s:5.1f}s)",
                          flush=True)
                    del clf, P
            for blk in blocks:
                blk["path"].parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(blk["path"], **blk["preds"])
            del fitted
        del ds

    ds_path = out / "datasets.csv"
    ds_df = pd.DataFrame(ds_rows)
    if resume and ds_path.exists() and not len(ds_df):
        ds_df = pd.read_csv(ds_path)
    ds_df.to_csv(ds_path, index=False)
    config = {
        "mvfeature_version": __version__, "datasets": list(datasets), "methods": list(methods),
        "estimators": estimators, "boost": boost, "oof": bool(oof),
        "repeats": repeats, "base_seed": seed, "tree_budget": tree_budget, "inner_cv": cv,
        "n_jobs": n_jobs, "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": __import__("sklearn").__version__, "networkx": __import__("networkx").__version__,
        "scipy": __import__("scipy").__version__,
        "wall_seconds": round(time.time() - t_start, 1),
        "resumed": bool(resume),
        "total_fit_seconds": round(float(pd.read_csv(raw_path).drop_duplicates(
            ["dataset", "run", "method_key"])["fit_seconds"].sum()), 1) if raw_path.exists() else 0.0,
        "dataset_kwargs": dataset_kwargs or {}, "n_bootstrap": n_bootstrap,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    write_report(out, METRICS, HIGHER_IS_BETTER, n_bootstrap=n_bootstrap)
    print(f"\nDone in {config['wall_seconds']} s. Report: {out / 'report.md'}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="MVFeature V0.4 benchmark")
    ap.add_argument("--datasets", nargs="+", default=None, choices=list(LOADERS) + ["family"],
                    help="datasets; 'family' = the 15 datasets of the domain-view study (FAMILY_DATASETS). "
                         "Default: the V0.4 set, or the family set with --profile v5")
    ap.add_argument("--profile", choices=list(PROFILES), default="v4",
                    help="method set: quick, v4 (= standard, pre-specified V0.4 core study), v3, full")
    ap.add_argument("--methods", nargs="+", default=None, help="explicit method list (overrides --profile)")
    ap.add_argument("--quick", action="store_true", help="same as --profile quick")
    ap.add_argument("--estimators", nargs="+", default=list(DEFAULT_LEARNERS),
                    help="base learners; every method is run with each. 'rf+et' = one RF and one ET "
                         "model per view. Choices: rf et hgb lgbm xgb lr and '+' combinations "
                         "(default: rf et rf+et)")
    ap.add_argument("--estimator", default=None, help="V0.2 option: a single learner (same as --estimators X)")
    ap.add_argument("--boost", nargs="*", default=[],
                    help="tuned gradient-boosting baselines run only for full / full_tuned, e.g. "
                         "--boost xgb lgbm cat (pip install xgboost lightgbm catboost)")
    ap.add_argument("--no-oof", action="store_true",
                    help="skip the inner CV of multi-view methods: only the mean / anchor fusions "
                         "(much faster, e.g. for gradient-boosting base learners)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results_v04")
    ap.add_argument("--cache", default=None, help="download/cache folder (default ~/.cache/mvfeature)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--tree-budget", type=int, default=500)
    ap.add_argument("--cv", type=int, default=3, help="inner folds for out-of-fold fusion")
    ap.add_argument("--allosite-tests", nargs="+", default=["1", "2", "3"], choices=["1", "2", "3"],
                    help="external allosite test sets to attach (default: 1 2 3)")
    ap.add_argument("--atp-train-proteins", type=int, default=100,
                    help="training chains drawn per run for atp_site")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="cluster-bootstrap replicates over test groups (0 = off)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild statistics from raw_results.csv")
    ap.add_argument("--list-methods", action="store_true")
    a = ap.parse_args(argv)
    if a.list_methods:
        for prof, ms in PROFILES.items():
            print(f"{prof}: {' '.join(ms)}")
        return
    if a.report_only:
        write_report(Path(a.out), METRICS, HIGHER_IS_BETTER, n_bootstrap=a.bootstrap)
        return
    learners = [a.estimator] if a.estimator else a.estimators
    bad = [e for e in learners + a.boost if not valid_learner(e)]
    if bad:
        ap.error(f"unknown learner(s) {bad}; use rf et hgb lgbm xgb lr or combinations like rf+et")
    methods = a.methods or PROFILES["quick" if a.quick else a.profile]
    if a.datasets is None:
        a.datasets = list(FAMILY_DATASETS if a.profile == "v5" else DEFAULT_DATASETS)
    elif "family" in a.datasets:
        a.datasets = [d for d in a.datasets if d != "family"] + [d for d in FAMILY_DATASETS if d not in a.datasets]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        ap.error(f"unknown method(s): {unknown}. Use --list-methods.")
    # a matched-random twin needs its reference in the same run, fitted before it
    ordered = []
    for m in methods:
        if m.startswith("rand~") and m.split("~", 1)[1] not in ordered:
            ordered.append(m.split("~", 1)[1])
        if m not in ordered:
            ordered.append(m)
    kwargs = {"allosite": {"tests": tuple(f"test{t}" for t in a.allosite_tests)},
              **{d: {"max_train_groups": a.atp_train_proteins} for d in LOADERS if d.endswith("_site")}}
    run_benchmark(a.datasets, ordered, repeats=a.repeats, seed=a.seed, out_dir=a.out,
                  cache_dir=a.cache, n_jobs=a.n_jobs, tree_budget=a.tree_budget, cv=a.cv,
                  resume=a.resume, dataset_kwargs=kwargs, n_bootstrap=a.bootstrap,
                  estimators=learners, boost=a.boost, oof=not a.no_oof)


if __name__ == "__main__":
    main()
