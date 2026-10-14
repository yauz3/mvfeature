"""The methods compared in the V0.4 benchmark.

V0.4 additions
    learners      --estimators rf et rf+et   ("rf+et": every view gets an RF and an ET model)
    meta level    every multi-view method is scored with
                    mean | anchor | anchor_cv | score_weighted | regularized_weighted |
                    stacking_lr | stacking_rf | stacking_et | select
                  (select = the fusion with the best meta-level CV score inside training)
    stability     rg_consensus*: communities that survive row resampling (co-assignment)
    controls      rg_consensus_shuffled* and family_views_shuffled*: same pool / same view
                  sizes, random membership (matched-random for every structured method)


Every method is run with every base learner given by ``--estimators`` (default
RF and ExtraTrees). Result ids have the form

    <method>@<learner>              single model, e.g. full@rf, pool_auto@et
    <method>@<learner>[<fusion>]    multi-view model, e.g. rg_balanced_anchor@rf[mean]

Multi-view methods are fitted once with out-of-fold (OOF) predictions; all fusion
variants are scored from the same fitted view models:
    mean, anchor (anchors 0.5 / local views 0.5), weighted_logloss,
    regularized_weighted, weighted_rank, pruned_mean

Anchor ("base") models added to the local views (V0.3)
    *_union    + one model on the union of the selected local views ("selected_union")
    *_all      + one model on ALL features ("global")
    *_anchor   + both of them
All base models share the same total tree budget (equal split).

Experiment layers
    Gate A   same candidate pool: relevance graph vs random partition, with and without anchors
    E1       anchors on/off: does the union / all-feature model add to the local views?
    E3       vs. single models of the same learner (full, tuned full, pool) = Gate B
    E4       ExtraTrees (and others) vs RF for the same method
    Gate D   OOF complementarity of the anchors (anchors.csv)
    family   descriptor-family (domain) views vs graph views
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..core.classifier import MultiViewClassifier
from ..core.preprocess import TabularPreprocessor
from ..fusion.late import Scorer
from ..metrics import group_rows
from ..views.random_matched import RandomMatchedViews
from ..views.relevance_graph import auto_pool_size

LEARNERS = ("rf", "et", "hgb", "lgbm", "xgb", "cat", "lr")
# strong single-model baselines (only for BASELINE_METHODS): tuned gradient boosting
BOOST_LEARNERS = ("xgb", "lgbm", "cat")
BASELINE_METHODS = ("full", "full_tuned")
DEFAULT_LEARNERS = ("rf", "et", "rf+et")


def valid_learner(token):
    return all(part in LEARNERS for part in str(token).split("+"))
SELECTORS = ["rf", "boruta", "anova", "mrmr"]
MULTI_FUSIONS = ["mean", "weighted_logloss", "regularized_weighted", "weighted_rank", "pruned_mean"]
ANCHOR_FUSIONS = ["mean", "anchor", "weighted_logloss", "regularized_weighted", "weighted_rank",
                  "pruned_mean"]
# V0.4: fusions scored for every multi-view method (all fitted from the same base models)
META = "lr+rf+et"
V4_FUSIONS = ["mean", "anchor", "anchor_cv", "score_weighted", "regularized_weighted",
              "weighted_logloss", "stacking_lr", "stacking_rf", "stacking_et", "select"]
PRIMARY_FUSIONS = ("mean", "anchor", "select")   # pre-specified; the others are secondary analyses
META_FUSIONS = ("anchor_cv", "score_weighted", "stacking_lr", "stacking_rf", "stacking_et", "select")
PRIMARY_FUSION = "mean"

# RG-MGFP defaults. V0.3: the candidate pool grows with the number of features
# ("auto" = clip(8*sqrt(p), 128, 1024)); V0.2 used a fixed 256.
RG_BASE = dict(candidate_selection="consensus", candidate_features="auto", graph_weighting="relevance",
               resolutions=(0.5, 1.0, 1.5, 2.0), allocation="balanced_relevance", n_views=5)


def _rg(anchors=False, **kw):
    spec = dict(fs_method="graph_relevance_multires", view_params=dict(RG_BASE, **kw))
    if anchors:
        spec["include_global"] = anchors
    return spec


def _m(kind, **params):
    return dict(kind=kind, params=params)


SPECS = OrderedDict([
    # ---- single models (one base model, fusion = "single")
    ("full", _m("single", fs_method="global")),
    ("full_tuned", _m("tuned", fs_method="global")),
    ("pool_auto", _m("single", **_rg(allocation="single"))),
    ("pool_256", _m("single", **_rg(allocation="single", candidate_features=256))),
    ("selector_ensemble", _m("single", fs_method="selector_ensemble",
                             feature_selection_methods=SELECTORS)),
    # ---- relevance-graph views (Gate A pairs) with and without anchors
    ("rg_balanced", _m("multi", **_rg())),
    ("rg_random", _m("multi", **_rg(allocation="random"))),
    ("rg_balanced_union", _m("multi", **_rg("selected_union"))),
    ("rg_random_union", _m("multi", **_rg("selected_union", allocation="random"))),
    ("rg_balanced_all", _m("multi", **_rg("all"))),
    ("rg_random_all", _m("multi", **_rg("all", allocation="random"))),
    ("rg_balanced_anchor", _m("multi", **_rg("both"))),
    ("rg_random_anchor", _m("multi", **_rg("both", allocation="random"))),
    # anchors get half of the trees instead of an equal share
    ("rg_balanced_anchor50", _m("multi", anchor_tree_share=0.5, **_rg("both"))),
    # V0.2 continuity: fixed 256-feature pool and the other allocations
    ("rg_balanced_256", _m("multi", **_rg(candidate_features=256))),
    ("rg_random_256", _m("multi", **_rg(allocation="random", candidate_features=256))),
    ("rg_within", _m("multi", **_rg(allocation="within"))),
    ("rg_within_anchor", _m("multi", **_rg("both", allocation="within"))),
    # ---- V0.4: stability-guided (consensus) communities and their matched-random control
    ("rg_consensus", _m("multi", **_rg(allocation="within", consensus_resamples=10))),
    ("rg_consensus_shuffled", _m("multi", **_rg(allocation="within", consensus_resamples=10,
                                                 shuffle_parts=True))),
    ("rg_consensus_anchor", _m("multi", **_rg("both", allocation="within", consensus_resamples=10))),
    ("rg_consensus_shuffled_anchor", _m("multi", **_rg("both", allocation="within", consensus_resamples=10,
                                                        shuffle_parts=True))),
    ("rg_balanced_consensus_anchor", _m("multi", **_rg("both", consensus_resamples=10))),
    # ---- literature partitioning baselines (feature-set partitioning for multi-view ensembles)
    ("spfp", _m("multi", fs_method="spfp")),
    # ---- selector views
    ("selector_multimodel", _m("multi", fs_method="selector_multimodel",
                               feature_selection_methods=SELECTORS)),
    ("selector_multimodel_anchor", _m("multi", fs_method="selector_multimodel",
                                      feature_selection_methods=SELECTORS, include_global="both")),
    # ---- random subspaces of all features, same number/size of views as rg_balanced
    # round-robin feature set partitioning (literature FSP baseline) on the same relevance pool
    ("rr_views", _m("multi", **_rg(allocation="round_robin"))),
    ("rr_views_anchor", _m("multi", **_rg("both", allocation="round_robin"))),
    ("random_subspace", _m("subspace")),
    ("random_subspace_anchor", _m("subspace", include_global="all")),
    # ---- V0.1 graph method and its matched-random twin (the one V0.1 positive signal)
    ("graph_multires_within", _m("multi", fs_method="graph_multires", view_params={"allocation": "within"})),
    ("rand~graph_multires_within", _m("twin")),
    # ---- domain views from the dataset (skipped when the dataset has none)
    ("family_views", _m("named", key="family_views")),
    ("family_views_anchor", _m("named", key="family_views", include_global="both")),
    # matched-random control of the domain views: same number and sizes, random members
    ("family_views_shuffled", _m("named", key="family_views", shuffle=True)),
    ("family_views_shuffled_anchor", _m("named", key="family_views", shuffle=True, include_global="both")),
    ("fpocket19", _m("named", key="fpocket19")),
    ("mef_views", _m("named", key="mef_views")),
    ("mef_views_anchor", _m("named", key="mef_views", include_global="both")),
])
ALL_METHODS = list(SPECS)

_CORE_V3 = ["full", "full_tuned", "pool_auto", "pool_256", "selector_ensemble",
            "rg_balanced", "rg_random", "rg_balanced_union", "rg_random_union",
            "rg_balanced_all", "rg_random_all", "rg_balanced_anchor", "rg_random_anchor",
            "selector_multimodel", "selector_multimodel_anchor",
            "family_views", "family_views_anchor", "fpocket19", "mef_views", "mef_views_anchor"]
PROFILES = {
    # first look (~1/3 of v4)
    "quick": ["full", "full_tuned", "pool_auto", "rg_balanced_anchor", "rg_random_anchor",
              "family_views_anchor", "family_views_shuffled_anchor", "mef_views"],
    # the pre-specified V0.4 core study (A1-A3 of the V0.4 plan): 12 methods
    "v4": ["full", "full_tuned", "pool_auto",
           "rg_balanced", "rg_random", "rg_balanced_anchor", "rg_random_anchor",
           "rg_consensus_anchor", "rg_consensus_shuffled_anchor",
           "family_views_anchor", "family_views_shuffled_anchor",
           "fpocket19", "mef_views"],
    # domain-view study (Q1 plan): naive per-family ensemble, domain views + anchors, their matched
    # random control, the graph controls, and the single-model baselines (boosting via --boost)
    "v5": ["full", "full_tuned", "pool_auto",
           "family_views", "family_views_anchor", "family_views_shuffled_anchor",
           "rg_balanced_anchor", "rg_consensus_anchor", "rg_consensus_shuffled_anchor",
           "fpocket19", "mef_views"],
    # final validation (paper), same seeds/splits as v5 so results merge and pair with it:
    #   v6_boost  every grouping with gradient-boosting base learners (--estimators xgb lgbm cat --no-oof)
    #   v6_rfet   what v5 did not yet run with RF / ET: naive matched-random views + literature partitions
    "v6_boost": ["pool_auto", "family_views", "family_views_shuffled", "family_views_anchor",
                 "family_views_shuffled_anchor", "spfp", "rr_views_anchor"],
    "v6_rfet": ["family_views_shuffled", "spfp", "rr_views_anchor"],
    "v3": _CORE_V3 + ["graph_multires_within", "rand~graph_multires_within"],
    "full": ALL_METHODS,
}
PROFILES["standard"] = PROFILES["v4"]


# --------------------------------------------------------------------- ids
def method_id(name, learner, fusion=None):
    base = f"{name}@{learner}"
    return base if fusion is None else f"{base}[{fusion}]"


def parse_id(mid):
    """'rg_balanced@rf[mean]' -> ('rg_balanced', 'rf', 'mean'); fusion None for single models."""
    base, _, fz = mid.partition("[")
    name, _, learner = base.partition("@")
    return name, learner or None, (fz.rstrip("]") or None)


# -------------------------------------------------------------- tuning
MAX_FEATURES_GRID = ["sqrt", "log2", 0.05, 0.2]


def tune_capacity(X, y, groups, seed, n_jobs, cv=3, n_estimators=200, estimator="rf"):
    """Tune the main capacity knob of a single model by grouped inner CV on the
    training rows (task metric): max_features for rf/et, max_leaf_nodes for
    hgb/lgbm, max_depth for xgb, C for lr."""
    Xp = TabularPreprocessor().fit_transform(X)
    splits = list(StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
                  .split(Xp, y, groups))
    if estimator in ("rf", "et"):
        param, grid = "max_features", MAX_FEATURES_GRID
        cls = ExtraTreesClassifier if estimator == "et" else RandomForestClassifier

        def make(v):
            return cls(n_estimators=n_estimators, max_features=v, n_jobs=n_jobs, random_state=seed)
    elif "+" in str(estimator) and set(str(estimator).split("+")) <= {"rf", "et"}:
        from sklearn.ensemble import VotingClassifier
        param, grid = "max_features", MAX_FEATURES_GRID
        parts = str(estimator).split("+")

        def make(v):
            ests = [(f"{e}{i}", (ExtraTreesClassifier if e == "et" else RandomForestClassifier)(
                n_estimators=max(10, n_estimators // len(parts)), max_features=v, n_jobs=n_jobs,
                random_state=seed + i)) for i, e in enumerate(parts)]
            return VotingClassifier(ests, voting="soft")
    elif estimator == "hgb":
        param, grid = "max_leaf_nodes", [7, 15, 31, 63]

        def make(v):
            return HistGradientBoostingClassifier(max_leaf_nodes=v, random_state=seed)
    elif estimator == "lgbm":
        from lightgbm import LGBMClassifier
        param, grid = "num_leaves", [7, 15, 31, 63]

        def make(v):
            return LGBMClassifier(num_leaves=v, random_state=seed, n_jobs=n_jobs, verbose=-1)
    elif estimator == "xgb":
        from xgboost import XGBClassifier
        param, grid = "max_depth", [2, 4, 6, 8]

        def make(v):
            return XGBClassifier(max_depth=v, random_state=seed, n_jobs=n_jobs, eval_metric="logloss")
    elif estimator == "cat":
        from catboost import CatBoostClassifier
        param, grid = "depth", [4, 6, 8]

        def make(v):
            return CatBoostClassifier(depth=v, iterations=300, random_seed=seed, verbose=0,
                                      allow_writing_files=False)
    elif estimator == "lr":
        param, grid = "C", [0.01, 0.1, 1.0]

        def make(v):
            return make_pipeline(StandardScaler(), LogisticRegression(C=v, max_iter=2000, random_state=seed))
    else:
        raise ValueError(f"no tuning grid for estimator '{estimator}'")
    scores = {}
    for v in grid:
        s = []
        for tr, va in splits:
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            m = make(v).fit(Xp[tr], y[tr])
            rows = group_rows(y[va], groups[va])
            scoring = "group_average_precision" if len(rows) >= 5 else "average_precision"
            s.append(Scorer(y[va], scoring, rows)(m.predict_proba(Xp[va])))
        scores[str(v)] = float(np.nanmean(s)) if s else float("nan")
    best = max(grid, key=lambda v: np.nan_to_num(scores[str(v)], nan=-1.0))
    return param, best, scores


tune_max_features = tune_capacity          # V0.2 name


# ------------------------------------------------------------------ fitting
def fit_method(name, X, y, groups, feature_names, seed, n_jobs=None, tree_budget=500, cv=3,
               fitted=None, named_views=None, estimator="rf", oof=True):
    """Fit one benchmark method with one base learner.

    Returns (classifier, fusion keys to score, info dict), or None when the
    method does not apply to this dataset (e.g. no domain views).
    ``fitted`` maps method ids without fusion (``name@learner``) to fitted models
    (needed by the matched-random twin).
    """
    if name not in SPECS:
        raise ValueError(f"Unknown benchmark method '{name}'. Available: {', '.join(ALL_METHODS)}")
    spec = SPECS[name]
    kind, params = spec["kind"], dict(spec["params"])
    common = dict(estimator=estimator, tree_budget=tree_budget, cv=cv, random_state=seed, n_jobs=n_jobs)
    info = {}
    if kind == "single":
        clf = MultiViewClassifier(**params, **common)
        fusions = [None]
    elif kind == "tuned":
        param, best, scores = tune_capacity(X, y, groups, seed, n_jobs, cv=cv, estimator=estimator)
        clf = MultiViewClassifier(**params, estimator_params={param: best}, **common)
        info = {param: str(best), "cv_score": scores}
        fusions = [None]
    elif kind == "multi":
        clf = MultiViewClassifier(**params, compute_oof=True, meta_estimator=META, **common)
        fusions = V4_FUSIONS
    elif kind == "subspace":
        pool = auto_pool_size(len(TabularPreprocessor().fit(X).feature_names_out_))
        clf = MultiViewClassifier(fs_method="random_subspace",
                                  view_params={"n_views": RG_BASE["n_views"],
                                               "features_per_view": int(np.ceil(pool / RG_BASE["n_views"]))},
                                  compute_oof=True, meta_estimator=META, **params, **common)
        fusions = V4_FUSIONS
    elif kind == "named":
        key = params.pop("key")
        shuffle = params.pop("shuffle", False)
        if not named_views or key not in named_views or not named_views[key]:
            return None
        views = named_views[key]
        multi = len(views) > 1
        clf = MultiViewClassifier(fs_method="fixed", view_params={"views": views, "shuffle": shuffle},
                                  compute_oof=multi or "+" in str(estimator), meta_estimator=META,
                                  **params, **common)
        fusions = V4_FUSIONS if (multi or "+" in str(estimator) or params.get("include_global")) else [None]
    elif kind == "twin":
        ref = name.split("~", 1)[1]
        key = f"{ref}@{estimator}"
        if fitted is None or key not in fitted:
            raise ValueError(f"'{name}' needs '{ref}' (same learner) to be fitted first in the same run.")
        template = fitted[key].view_generator_.view_template()
        clf = MultiViewClassifier(fs_method=RandomMatchedViews(template=template, random_state=seed + 99991),
                                  compute_oof=True, meta_estimator=META, **common)
        fusions = V4_FUSIONS
    else:                                                    # pragma: no cover
        raise ValueError(kind)
    if not oof and fusions != [None]:
        # cheap mode: no inner CV, only the fusions that need none (equal weights, anchor share)
        clf.set_params(compute_oof=False)
        fusions = ["mean", "anchor"]
    clf.fit(X, y, groups=groups, feature_names=feature_names)
    if fusions != [None] and len(clf.views_) == 1:
        fusions = [None]
    fusions = [f for f in fusions if f is None or f in clf.combiners_]
    return clf, fusions, info


# -------------------------------------------------------------- comparisons
def _key(m):
    """(name, learner, fusion)"""
    return parse_id(m)


def comparison_pairs(method_ids):
    """Which (A, B) pairs go into the statistics tables. A and B always share the
    base learner (except E4/E6, which compare learners); fusion variants are paired
    with the same fusion of the control (A[anchor*] with B[mean] when B has no anchors)."""
    ids = list(method_ids)
    by = {_key(m): m for m in ids}
    learners = list(dict.fromkeys(_key(m)[1] for m in ids))

    def same_fusion(a, b, fusions=None):
        out = []
        for m in ids:
            n, l, f = _key(m)
            if n != a or (fusions is not None and f not in fusions):
                continue
            twin = by.get((b, l, f))
            if twin is None and f in ("anchor", "anchor_cv"):
                twin = by.get((b, l, "mean"))
            if twin is not None:
                out.append((m, twin))
        return out

    def vs_single(a, b, fusions=PRIMARY_FUSIONS):
        out = []
        for m in ids:
            n, l, f = _key(m)
            if n == a and (f is None or f in fusions) and (b, l, None) in by:
                out.append((m, by[(b, l, None)]))
        return out

    gate_a = []
    for a, b in (("rg_balanced", "rg_random"), ("rg_balanced_union", "rg_random_union"),
                 ("rg_balanced_all", "rg_random_all"), ("rg_balanced_anchor", "rg_random_anchor"),
                 ("rg_balanced_256", "rg_random_256"), ("rg_within", "rg_random"),
                 ("rg_within_anchor", "rg_random_anchor"),
                 ("rg_consensus", "rg_consensus_shuffled"),
                 ("rg_consensus_anchor", "rg_consensus_shuffled_anchor"),
                 ("rg_balanced_consensus_anchor", "rg_random_anchor")):
        gate_a += same_fusion(a, b, fusions=PRIMARY_FUSIONS + ("stacking_lr", "stacking_rf", "stacking_et"))

    domain = []    # domain (family) structure vs random views of the same sizes
    for a, b in (("family_views", "family_views_shuffled"),
                 ("family_views_anchor", "family_views_shuffled_anchor")):
        domain += same_fusion(a, b, fusions=PRIMARY_FUSIONS + ("stacking_lr", "stacking_rf", "stacking_et"))

    e1 = []        # anchors on vs off (same local views)
    for a, b in (("rg_balanced_union", "rg_balanced"), ("rg_balanced_all", "rg_balanced"),
                 ("rg_balanced_anchor", "rg_balanced"), ("rg_balanced_anchor", "rg_balanced_union"),
                 ("rg_balanced_anchor", "rg_balanced_all"), ("rg_balanced_anchor50", "rg_balanced_anchor"),
                 ("rg_random_union", "rg_random"), ("rg_random_all", "rg_random"),
                 ("rg_random_anchor", "rg_random"), ("rg_consensus_anchor", "rg_consensus"),
                 ("selector_multimodel_anchor", "selector_multimodel"),
                 ("family_views_anchor", "family_views"), ("mef_views_anchor", "mef_views"),
                 ("random_subspace_anchor", "random_subspace"), ("rg_within_anchor", "rg_within")):
        e1 += same_fusion(a, b, fusions=PRIMARY_FUSIONS + ("anchor_cv",))

    e3 = []        # Gate B: multi-view vs the single models of the same learner
    for a in ("rg_balanced", "rg_balanced_union", "rg_balanced_all", "rg_balanced_anchor",
              "rg_random_anchor", "rg_consensus_anchor", "rg_balanced_consensus_anchor",
              "selector_multimodel_anchor", "family_views", "family_views_anchor",
              "family_views_shuffled_anchor", "rr_views_anchor", "mef_views", "mef_views_anchor"):
        for b in ("full_tuned", "full", "pool_auto", "pool_256", "selector_ensemble"):
            e3 += vs_single(a, b, fusions=PRIMARY_FUSIONS + ("stacking_lr", "stacking_rf", "stacking_et"))
    e3 += [p for b in ("full", "full_tuned") for p in vs_single("pool_auto", b)]
    e3 += [p for b in ("full", "full_tuned") for p in vs_single("pool_256", b)]

    e4 = []        # single learner vs RF for the same method id
    if "rf" in learners:
        for m in ids:
            n, l, f = _key(m)
            if l not in ("rf",) and "+" not in str(l) and (n, "rf", f) in by and (f is None or f in PRIMARY_FUSIONS):
                e4.append((m, by[(n, "rf", f)]))

    e5 = []        # meta level: fusion / stacking vs equal weights, same base models
    for m in ids:
        n, l, f = _key(m)
        if f in META_FUSIONS + ("anchor",) and (n, l, "mean") in by:
            e5.append((m, by[(n, l, "mean")]))

    e6 = []        # learner diversity: rf+et base models vs the single learners
    for m in ids:
        n, l, f = _key(m)
        if l and "+" in l and (f is None or f in PRIMARY_FUSIONS + ("stacking_lr",)):
            for part in l.split("+"):
                if (n, part, f) in by:
                    e6.append((m, by[(n, part, f)]))

    e7 = []        # vs tuned gradient boosting (different learner on purpose)
    boost_refs = [m for m in ids if _key(m)[0] == "full_tuned" and _key(m)[1] in BOOST_LEARNERS]
    for m in ids:
        n, l, f = _key(m)
        if l in BOOST_LEARNERS:
            continue
        if (n in ("family_views_anchor", "family_views", "rg_consensus_anchor", "mef_views")
                and f in ("mean", "select")) or (n == "full_tuned" and f is None):
            e7 += [(m, b) for b in boost_refs]

    e8 = []        # domain views vs literature partitions (same learner, same fusion)
    for a, b in (("family_views", "spfp"), ("family_views_anchor", "rr_views_anchor"),
                 ("family_views", "family_views_shuffled"), ("spfp", "family_views_shuffled"),
                 ("spfp", "rr_views_anchor")):
        e8 += same_fusion(a, b, fusions=PRIMARY_FUSIONS + ("score_weighted", "stacking_lr"))
    for a in ("spfp", "rr_views_anchor", "family_views", "pool_auto"):
        for b in ("full_tuned",):
            e8 += vs_single(a, b, fusions=("mean", "score_weighted", "select"))

    family = (same_fusion("family_views_anchor", "rr_views_anchor", PRIMARY_FUSIONS)
              + same_fusion("rr_views_anchor", "rg_random_anchor", PRIMARY_FUSIONS)
              + same_fusion("family_views", "rg_balanced", PRIMARY_FUSIONS)
              + same_fusion("family_views_anchor", "rg_balanced_anchor", PRIMARY_FUSIONS)
              + same_fusion("family_views_anchor", "rg_consensus_anchor", PRIMARY_FUSIONS)
              + same_fusion("family_views", "selector_multimodel", PRIMARY_FUSIONS))

    v01 = same_fusion("graph_multires_within", "rand~graph_multires_within")
    paper = []
    for b in ("selector_ensemble",):
        paper += vs_single("selector_multimodel", b) + vs_single("selector_multimodel_anchor", b)
    fpocket = []
    for a in ("mef_views", "mef_views_anchor", "family_views_anchor", "rg_balanced_anchor",
              "full_tuned", "pool_auto"):
        fpocket += vs_single(a, "fpocket19", fusions=PRIMARY_FUSIONS + ("stacking_lr", "stacking_rf", "stacking_et"))

    return OrderedDict([
        ("gate_a_vs_pool_random", gate_a),
        ("domain_vs_shuffled", domain),
        ("e1_anchor_contribution", e1),
        ("e3_vs_single_model", e3),
        ("e7_vs_boosting", e7),
        ("e8_vs_literature_partitions", e8),
        ("e5_meta_level", e5),
        ("e4_learner_vs_rf", e4),
        ("e6_learner_diversity", e6),
        ("family_vs_graph", family),
        ("v01_graph_vs_random", v01),
        ("multimodel_vs_ensemble", paper),
        ("vs_fpocket19", fpocket),
    ])


# comparisons that also get a cluster bootstrap over test groups (cost-limited by BOOTSTRAP_FILTER)
BOOTSTRAP_COMPARISONS = ("gate_a_vs_pool_random", "domain_vs_shuffled", "e1_anchor_contribution",
                         "e3_vs_single_model", "e7_vs_boosting", "e8_vs_literature_partitions",
                         "e5_meta_level", "v01_graph_vs_random")
BOOTSTRAP_E3_REFS = ("full_tuned", "pool_auto")
BOOTSTRAP_FUSIONS = ("mean", "anchor", "select", "stacking_lr", "stacking_rf", "stacking_et")


def bootstrap_filter(a, b, comp):
    """Which pairs get the (expensive) cluster bootstrap."""
    na, _, fa = parse_id(a)
    nb, _, fb = parse_id(b)
    if (fa or "mean") not in BOOTSTRAP_FUSIONS:
        return False
    if comp == "e3_vs_single_model":
        return nb in BOOTSTRAP_E3_REFS and fa in (None, "mean", "select", "stacking_lr", "stacking_et",
                                                  "stacking_rf")
    if comp == "e8_vs_literature_partitions":
        return fa in ("mean", "score_weighted", "select")
    if comp == "e7_vs_boosting":
        return (na == "family_views_anchor" and fa == "select") or na == "full_tuned"
    if comp == "e5_meta_level":
        return fa in ("select", "stacking_lr", "stacking_rf", "stacking_et") and na in (
            "rg_balanced_anchor", "family_views_anchor", "rg_consensus_anchor")
    return True
