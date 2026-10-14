"""MultiViewClassifier: views -> base model(s) per view -> fusion (weights or meta-model).

V0.4
- Base level: ``estimator`` may be one learner ("rf") or several ("rf+et",
  ["rf", "et"]): every view then gets one model per learner (learner diversity),
  the tree budget is shared exactly by all base models.
- Meta level: ``fusion="stacking"`` trains a meta-model (``meta_estimator`` = "lr",
  "rf", "et", "hgb", "lgbm", "xgb", a list of them, or any classifier) on the
  out-of-fold (OOF) view probabilities. ``fusion="score_weighted"`` is the small
  calculation: w_v ∝ (OOF task score of view v − score of a constant predictor)+.
- ``anchor_weight`` (float) or ``fusion="anchor_cv"``: the anchor share is chosen on
  OOF from ``anchor_grid`` (0 switches the anchors off).
- ``fusion="select"``: every fusion is scored by meta-level CV on the OOF matrix
  (no base refits) and the best one is used - a CV-gated choice made inside the
  training data. ``meta_cv_scores_`` holds the honest scores of all fusions.
- ``oof_method="holdout"``: weights / meta-model learnt on one held-out part of the
  training set (``holdout_size``) instead of K-fold OOF; cheaper, noisier.
- Stability of generated views inside folds: optimal (Hungarian) Jaccard plus the
  partition-invariant ARI / NMI of the feature-to-view assignment.

V0.3: anchor views (union of the selected features and/or all features).
V0.2: fold-internal re-learning of imputation and views, exact tree budget.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .._utils import as_seed
from ..diagnostics.diversity import diversity_report
from ..fusion.late import Scorer, fuse
from ..fusion.meta import (FusionFitter, WeightCombiner, expand_select_from, meta_cv_scores,
                           meta_name)
from ..metrics import group_rows
from ..views.base import View
from .preprocess import TabularPreprocessor
from .registry import DEFAULT_FUSION, make_generator

FUSIONS = ("auto", "mean", "weighted_logloss", "weighted_mean", "regularized_weighted",
           "weighted_rank", "pruned_mean", "anchor", "union_anchor", "anchor_cv", "score_weighted",
           "stacking", "select", "early")
FUSION_ALIASES = {"weighted_mean": "weighted_logloss", "weighted_group_rank": "weighted_rank",
                  "union_anchor": "anchor"}
ANCHOR_LEVELS = ("anchor_union", "anchor_all")
TREE_LEARNERS = ("rf", "random_forest", "et", "extra_trees")
MIN_SCORING_GROUPS = 5


def _jaccard(a, b):
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return inter / union if union else 0.0


def align_views(outer, fold, by_name=None):
    """Map every outer view to a fold view.

    Anchor views (and every view when ``by_name`` is True) are matched by name; the
    others by maximum total Jaccard overlap (Hungarian), so exchangeable views with
    positional names are compared by content, not by position.
    Returns (mapping list with fold index or None, mean Jaccard of matched local views).
    """
    on = [v.name for v in outer]
    fn = {v.name: i for i, v in enumerate(fold)}
    if by_name is None:
        by_name = len(set(on)) == len(on) and set(on) <= set(fn)
    mapping = [None] * len(outer)
    loc_o = []
    for i, v in enumerate(outer):
        if v.level in ANCHOR_LEVELS or by_name:
            mapping[i] = fn.get(v.name)
        else:
            loc_o.append(i)
    loc_f = [j for j, v in enumerate(fold) if v.level not in ANCHOR_LEVELS]
    if loc_o and loc_f:
        J = np.array([[_jaccard(outer[i].features, fold[j].features) for j in loc_f] for i in loc_o])
        r, c = linear_sum_assignment(-J)
        for a, b in zip(r, c):
            mapping[loc_o[a]] = loc_f[b]
    jac = [_jaccard(outer[i].features, fold[j].features) for i, j in enumerate(mapping)
           if j is not None and outer[i].level not in ANCHOR_LEVELS]
    return mapping, (float(np.mean(jac)) if jac else float("nan"))


def partition_agreement(outer, fold):
    """Label-permutation-invariant agreement of two feature->view assignments
    (local views only, features present in both): (ARI, NMI, n_shared)."""
    def labels(views):
        lab = {}
        for vi, v in enumerate(x for x in views if x.level not in ANCHOR_LEVELS):
            for f in v.features:
                lab.setdefault(int(f), vi)
        return lab
    a, b = labels(outer), labels(fold)
    shared = sorted(set(a) & set(b))
    if len(shared) < 3:
        return float("nan"), float("nan"), len(shared)
    la, lb = [a[f] for f in shared], [b[f] for f in shared]
    return (float(adjusted_rand_score(la, lb)), float(normalized_mutual_info_score(la, lb)), len(shared))


def parse_learners(estimator):
    """'rf' -> ['rf']; 'rf+et' -> ['rf', 'et']; list -> list; classifier -> [classifier]."""
    if isinstance(estimator, str):
        return [e.strip() for e in estimator.split("+") if e.strip()]
    if isinstance(estimator, (list, tuple)):
        out = []
        for e in estimator:
            out += parse_learners(e)
        return out
    return [estimator]


def _learner_label(e):
    return e.lower() if isinstance(e, str) else type(e).__name__.lower()


class MultiViewClassifier(ClassifierMixin, BaseEstimator):
    """Feature-view ensemble classifier.

    Parameters
    ----------
    fs_method : str or ViewGenerator
        "graph_relevance_multires" (alias "rg_mgfp"), "selector_ensemble" ("ensemble"),
        "selector_multimodel" ("multimodel"), "graph_community" ("networkx"),
        "graph_multires" ("graph_hierarchical"), "random_matched" ("random"),
        "random_subspace", "fixed" (your own feature groups), "global".
    estimator : str, list or sklearn classifier
        Base-level learner(s): "rf", "et", "hgb", "lgbm", "xgb", "cat", "gb", "lr", a classifier,
        or several ("rf+et" / ["rf", "et"]) - then every view gets one model per learner.
    meta_estimator : str, list or classifier
        Meta-level learner(s) for ``fusion="stacking"``: "lr" (default), "rf", "et", "hgb",
        "lgbm", "xgb", a classifier, or a list ("lr+rf+et") - each becomes "stacking_<name>";
        ``fusion="stacking"`` uses the first one. "same" = the (first) base learner.
    meta_params : dict, optional
        Extra parameters for the meta-model(s).
    fusion : {"auto", "mean", "anchor", "anchor_cv", "score_weighted", "weighted_logloss",
              "regularized_weighted", "weighted_rank", "pruned_mean", "stacking",
              "stacking_<name>", "select", "early"}
    select_from : list of fusion names, optional
        Candidates for ``fusion="select"`` (default: mean, anchor, anchor_cv,
        score_weighted, regularized_weighted and every stacking_*). "stacking_*" is a wildcard.
    include_global : False, True / "all", "selected_union" ("union") or "both"
        Anchor base models added to the local views.
    include_union : bool
        Shortcut for the "selected_union" anchor.
    anchor_weight : float in [0, 1]
        Share of the anchors in ``fusion="anchor"`` (default 0.5).
    anchor_grid : tuple
        Candidate anchor shares for ``fusion="anchor_cv"`` (0 = anchors off).
    anchor_tree_share : "equal" or float in (0, 1)
        Tree budget of the anchors (equal split by default).
    oof_method : {"cv", "holdout"}
        How the training data is split to learn fusion weights / the meta-model:
        K-fold OOF (``cv`` folds, default) or a single held-out part (``holdout_size``).
    holdout_size : float
    meta_cv : int
        Folds of the meta-level CV (scores every fusion honestly; needed by "select").
    view_matching : {"auto", "name", "jaccard"}
        How fold views are matched to the outer views (auto: by name for generators
        with meaningful view names, otherwise optimal Jaccard).
    view_pruning, cv, cross_fit_views, tree_budget, tree_budget_mode, min_trees_per_view,
    estimator_params, scoring, fusion_lambda, compute_oof, random_state, n_jobs, verbose
        As in V0.3.
    """

    def __init__(self, fs_method="graph_relevance_multires", estimator="rf",
                 feature_selection_methods=None, view_params=None, fusion="auto",
                 meta_estimator="lr", meta_params=None, select_from=None,
                 include_global=False, include_union=False, anchor_weight=0.5,
                 anchor_grid=(0.0, 0.1, 0.25, 0.5), anchor_tree_share="equal",
                 oof_method="cv", holdout_size=0.3, meta_cv=3, view_matching="auto",
                 view_pruning=False, cv=3, cross_fit_views=True,
                 tree_budget=500, tree_budget_mode="exact", min_trees_per_view=50,
                 estimator_params=None, scoring="auto", fusion_lambda=0.05, compute_oof="auto",
                 random_state=None, n_jobs=None, verbose=0):
        self.fs_method = fs_method
        self.estimator = estimator
        self.feature_selection_methods = feature_selection_methods
        self.view_params = view_params
        self.fusion = fusion
        self.meta_estimator = meta_estimator
        self.meta_params = meta_params
        self.select_from = select_from
        self.include_global = include_global
        self.include_union = include_union
        self.anchor_weight = anchor_weight
        self.anchor_grid = anchor_grid
        self.anchor_tree_share = anchor_tree_share
        self.oof_method = oof_method
        self.holdout_size = holdout_size
        self.meta_cv = meta_cv
        self.view_matching = view_matching
        self.view_pruning = view_pruning
        self.cv = cv
        self.cross_fit_views = cross_fit_views
        self.tree_budget = tree_budget
        self.tree_budget_mode = tree_budget_mode
        self.min_trees_per_view = min_trees_per_view
        self.estimator_params = estimator_params
        self.scoring = scoring
        self.fusion_lambda = fusion_lambda
        self.compute_oof = compute_oof
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    # ------------------------------------------------------------- estimators
    def _tree_plan(self, n_views, anchor_idx=()):
        anchor_idx = list(anchor_idx)
        if self.tree_budget_mode == "min":
            t = max(int(self.min_trees_per_view), int(round(self.tree_budget / max(n_views, 1))))
            return [t] * n_views
        if self.tree_budget_mode != "exact":
            raise ValueError("tree_budget_mode must be 'exact' or 'min'.")
        if self.tree_budget < n_views:
            raise ValueError(f"tree_budget={self.tree_budget} is smaller than the number of "
                             f"base models ({n_views}).")

        def split(total, k):
            base, extra = divmod(int(total), k)
            return [base + (1 if i < extra else 0) for i in range(k)]

        if not anchor_idx or self.anchor_tree_share == "equal" or len(anchor_idx) == n_views:
            return split(self.tree_budget, n_views)
        share = float(self.anchor_tree_share)
        if not 0 < share < 1:
            raise ValueError("anchor_tree_share must be 'equal' or a number in (0, 1).")
        t_anchor = int(round(self.tree_budget * share))
        n_loc = n_views - len(anchor_idx)
        if t_anchor < len(anchor_idx) or self.tree_budget - t_anchor < n_loc:
            raise ValueError("tree_budget too small for this anchor_tree_share.")
        a_plan, l_plan = split(t_anchor, len(anchor_idx)), split(self.tree_budget - t_anchor, n_loc)
        return [a_plan.pop(0) if i in anchor_idx else l_plan.pop(0) for i in range(n_views)]

    def _anchors(self):
        g = self.include_global
        if g in (False, None, "none"):
            out = set()
        elif g is True or g in ("all", "full"):
            out = {"all"}
        elif g in ("selected_union", "union"):
            out = {"union"}
        elif g == "both":
            out = {"union", "all"}
        else:
            raise ValueError("include_global must be False, True, 'all', 'selected_union' or 'both'.")
        if self.include_union:
            out.add("union")
        return out

    def _make_estimator(self, n_trees: int, seed: int, learner=None):
        est = self.estimator if learner is None else learner
        extra = dict(self.estimator_params or {})
        if not isinstance(est, str):
            est = clone(est)
            if extra:
                est.set_params(**extra)
            if "random_state" in est.get_params():
                est.set_params(random_state=seed)
            return est
        key = est.lower()
        if key in TREE_LEARNERS:
            cls = RandomForestClassifier if key in ("rf", "random_forest") else ExtraTreesClassifier
            params = dict(n_estimators=int(n_trees), n_jobs=self.n_jobs, random_state=seed)
            params.update(extra)
            return cls(**params)
        if key in ("hgb", "hist_gradient_boosting"):
            params = dict(random_state=seed)
            params.update(extra)
            return HistGradientBoostingClassifier(**params)
        if key in ("lgbm", "lightgbm"):
            try:
                from lightgbm import LGBMClassifier
            except ImportError as exc:
                raise ImportError("estimator='lgbm' needs: pip install lightgbm") from exc
            params = dict(random_state=seed, n_jobs=self.n_jobs, verbose=-1)
            params.update(extra)
            return LGBMClassifier(**params)
        if key in ("xgb", "xgboost"):
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:
                raise ImportError("estimator='xgb' needs: pip install xgboost") from exc
            params = dict(random_state=seed, n_jobs=self.n_jobs, eval_metric="logloss")
            params.update(extra)
            return XGBClassifier(**params)
        if key in ("cat", "catboost"):
            try:
                from catboost import CatBoostClassifier
            except ImportError as exc:
                raise ImportError("estimator='cat' needs: pip install catboost") from exc
            params = dict(iterations=500, random_seed=seed, verbose=0, allow_writing_files=False,
                          thread_count=-1 if self.n_jobs in (None, -1) else int(self.n_jobs))
            params.update(extra)
            return CatBoostClassifier(**params)
        if key in ("gb", "gradient_boosting"):
            params = dict(random_state=seed)
            params.update(extra)
            return GradientBoostingClassifier(**params)
        if key in ("lr", "logreg", "logistic_regression"):
            params = dict(max_iter=2000, random_state=seed)
            params.update(extra)
            return make_pipeline(StandardScaler(), LogisticRegression(**params))
        raise ValueError(f"Unknown estimator '{est}'. Use 'rf', 'et', 'hgb', 'lgbm', 'xgb', 'cat', 'gb', "
                         "'lr', 'rf+et' or a scikit-learn classifier.")

    def _meta_list(self, learners):
        spec = self.meta_estimator
        items = parse_learners(spec) if isinstance(spec, (str, list, tuple)) else [spec]
        out = []
        for m in items:
            if isinstance(m, str) and m.lower() == "same":
                m = learners[0] if isinstance(learners[0], str) else "rf"
            out.append(m)
        return out

    def _log(self, msg):
        if self.verbose:
            print(f"[mvfeature] {msg}", flush=True)

    # -------------------------------------------------------------------- fit
    def fit(self, X, y, groups=None, feature_names=None):
        fusion_req = self.fusion
        if not (fusion_req in FUSIONS or str(fusion_req).startswith("stacking_")):
            raise ValueError(f"fusion must be one of {FUSIONS} or 'stacking_<name>', got '{fusion_req}'.")
        if self.oof_method not in ("cv", "holdout"):
            raise ValueError("oof_method must be 'cv' or 'holdout'.")
        if self.view_matching not in ("auto", "name", "jaccard"):
            raise ValueError("view_matching must be 'auto', 'name' or 'jaccard'.")
        seed = as_seed(self.random_state)
        self.preprocessor_ = TabularPreprocessor()
        Xp = self.preprocessor_.fit_transform(X, feature_names)
        Xraw = self.preprocessor_.transform_raw(X)
        self.n_features_in_ = self.preprocessor_.n_features_in_
        self.feature_names_in_ = np.array(self.preprocessor_.feature_names_in_, dtype=object)
        self.feature_names_used_ = np.array(self.preprocessor_.feature_names_out_, dtype=object)

        self._le = LabelEncoder().fit(np.asarray(y))
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(np.asarray(y))
        K = len(self.classes_)
        if K < 2:
            raise ValueError("y needs at least two classes.")
        n, p = Xp.shape
        if len(y_idx) != n:
            raise ValueError("X and y have different numbers of rows.")
        g = None if groups is None else np.asarray(groups)
        if g is not None and len(g) != n:
            raise ValueError("groups and X have different numbers of rows.")
        self.scoring_ = self._resolve_scoring(y_idx, g, K)
        learners = parse_learners(self.estimator)
        if not learners:
            raise ValueError("estimator is empty.")
        self.base_learners_ = [_learner_label(e) for e in learners]
        metas = self._meta_list(learners)

        gen, name = make_generator(self.fs_method, self.feature_selection_methods,
                                   self.view_params, random_state=seed, n_jobs=self.n_jobs)
        self.strategy_ = name
        gen = clone(gen)
        if hasattr(gen, "_name_aliases"):      # lets fixed views follow a dropped duplicate to its twin
            gen._name_aliases = dict(self.preprocessor_.duplicate_of_)
        gen.fit(Xp, y_idx, g, feature_names=list(self.feature_names_used_))
        self.view_generator_ = gen
        fusion = FUSION_ALIASES.get(fusion_req, fusion_req)
        if fusion == "auto":
            fusion = DEFAULT_FUSION.get(name, "mean")
        if fusion == "stacking":
            fusion = f"stacking_{meta_name(metas[0])}"

        anchors = self._anchors()

        def build_views(view_list):
            views = list(view_list)
            if fusion != "early":
                if "union" in anchors and len(views) > 1:
                    sel = np.unique(np.concatenate([v.features for v in views]))
                    views.append(View("selected_union", sel, name, level="anchor_union",
                                      meta={"n_source_views": len(views)}))
                if "all" in anchors:
                    views.append(View("global", np.arange(p), "global", level="anchor_all"))
            else:
                if "all" in anchors:
                    views.append(View("global", np.arange(p), "global", level="anchor_all"))
                union = np.unique(np.concatenate([v.features for v in views]))
                views = [View("early_union", union, name, level="early",
                              meta={"n_merged_views": len(views)})]
            return views

        def expand(views):
            """one base model per (view, learner)"""
            if len(learners) == 1:
                return list(views), [learners[0]] * len(views)
            out, lrn = [], []
            for v in views:
                for e in learners:
                    out.append(View(f"{v.name}@{_learner_label(e)}", v.features, v.strategy, level=v.level,
                                    meta={**v.meta, "learner": _learner_label(e), "base_view": v.name}))
                    lrn.append(e)
            return out, lrn

        base_views = build_views(gen.get_views())
        if not base_views:
            raise RuntimeError("The view generator produced no views.")
        views, view_learners = expand(base_views)
        self.views_ = views
        self.view_learners_ = [_learner_label(e) for e in view_learners]
        V = len(views)
        anchor_idx = [i for i, v in enumerate(views) if v.level in ANCHOR_LEVELS]
        local_idx = [i for i in range(V) if i not in anchor_idx]
        if fusion in ("anchor", "anchor_cv") and (not anchor_idx or not local_idx):
            raise ValueError(f"fusion='{fusion}' needs include_global / include_union and local views.")
        tree_idx = [i for i, e in enumerate(view_learners) if isinstance(e, str) and e.lower() in TREE_LEARNERS]
        plan = self._tree_plan(V, anchor_idx if tree_idx else ())
        self._log(f"{name}: {V} base model(s), sizes {[v.size for v in views]}")

        def fit_views(view_list, lrn_list, Xm, rows, base_seed):
            models = []
            for vi, (v, e) in enumerate(zip(view_list, lrn_list)):
                m = self._make_estimator(plan[vi], base_seed + 1000 * (vi + 1), learner=e)
                m.fit(Xm[np.ix_(rows, v.features)], y_idx[rows])
                models.append(m)
            return models

        self.estimators_ = fit_views(views, view_learners, Xp, np.arange(n), seed)
        trees = [getattr(m, "n_estimators", None) for m in self.estimators_]
        self.total_trees_ = (int(sum(t for t in trees if isinstance(t, (int, np.integer))))
                             if any(isinstance(t, (int, np.integer)) for t in trees) else None)

        # ------------------------------------------------ fusion layer
        self.fitter_ = FusionFitter(anchor_idx, local_idx, self.anchor_weight, self.anchor_grid,
                                    self.fusion_lambda, metas, self.meta_params, seed, self.n_jobs)
        self.combiners_ = {"mean": WeightCombiner(np.full(V, 1.0 / V))}
        self.fusion_info_ = {}
        if anchor_idx and local_idx:
            self.combiners_["anchor"], _ = self.fitter_.fit("anchor", np.zeros((V, 1, K)), None, None)
        self.anchor_report_ = None
        self.oof_proba_ = None
        self.oof_rows_ = None
        self.view_scores_ = None
        self.diversity_ = None
        self.oof_scores_ = {}
        self.meta_cv_scores_ = {}
        self.selected_fusion_ = None
        self.oof_status_ = "not_needed"
        self.oof_alignment_ = None
        need_oof = V > 1 and (fusion not in ("mean", "early", "anchor") or self.view_pruning
                              or self.compute_oof is True)
        if need_oof and self.compute_oof is not False:
            res = self._out_of_fold(Xraw, y_idx, g, gen, base_views, build_views, expand, fit_views,
                                    seed, K)
            if res is not None:
                oof, rows = res
                O, yO = oof[:, rows], y_idx[rows]
                gO = None if g is None else g[rows]
                self.oof_proba_, self.oof_rows_ = oof, rows
                grws = group_rows(yO, gO) if (self.scoring_ == "group_average_precision" and gO is not None) else None
                scorer = Scorer(yO, self.scoring_, grws)
                keys = self.fitter_.keys(V)
                for k in keys:
                    try:
                        self.combiners_[k], info = self.fitter_.fit(k, O, yO, scorer)
                    except ImportError as exc:
                        warnings.warn(f"fusion {k} skipped: {exc}")
                        continue
                    if info:
                        self.fusion_info_[k] = info
                keys = [k for k in keys if k in self.combiners_]
                self.view_scores_ = pd.DataFrame({
                    "oof_roc_auc": [Scorer(yO, "roc_auc")(O[v]) for v in range(V)],
                    "oof_average_precision": [Scorer(yO, "average_precision")(O[v]) for v in range(V)],
                    f"oof_{self.scoring_}": [scorer(O[v]) for v in range(V)],
                }, index=[v.name for v in views])
                self.diversity_ = diversity_report(O, yO)
                # in-sample (optimistic for tuned fusions): kept for inspection
                self.oof_scores_ = {k: scorer(self.combiners_[k].predict(O)) for k in keys}
                if self.meta_cv and int(self.meta_cv) >= 2:
                    self.meta_cv_scores_, _ = meta_cv_scores(self.fitter_, keys, O, yO, gO, self.scoring_,
                                                             n_splits=int(self.meta_cv), seed=seed)
                if anchor_idx and local_idx:
                    self.anchor_report_ = self._anchor_report(O, yO, scorer, views, anchor_idx, local_idx)
                cand = expand_select_from(self.select_from, keys)
                ms = {k: self.meta_cv_scores_.get(k, np.nan) for k in cand}
                if any(np.isfinite(v) for v in ms.values()):
                    self.selected_fusion_ = max(ms, key=lambda k: np.nan_to_num(ms[k], nan=-np.inf))
                    self.combiners_["select"] = self.combiners_[self.selected_fusion_]

        if fusion == "early" or V == 1:
            key = "mean"
        elif self.view_pruning and "pruned_mean" in self.combiners_:
            key = "pruned_mean"
        elif fusion in self.combiners_:
            key = fusion
        else:
            if fusion not in ("mean",):
                warnings.warn(f"fusion '{fusion}' unavailable ({self.oof_status_}); using mean fusion.")
            key = "mean"
        self.fusion_ = "early" if fusion == "early" else key
        self.view_weights_ = self.fusion_weight_vector(key)
        return self

    # ------------------------------------------------------------- fusion api
    @property
    def fusion_weights_(self):
        """{fusion: weight vector} for the weight-based fusions (V0.3 compatible)."""
        return {k: c.weights for k, c in getattr(self, "combiners_", {}).items() if c.kind == "weights"}

    def fusion_weight_vector(self, key):
        """Weights of a weight fusion; for a meta-model every view counts (ones / V)."""
        c = self.combiners_[key]
        return c.weights if c.kind == "weights" else np.full(len(self.views_), 1.0 / len(self.views_))

    @property
    def fusions_available_(self):
        return list(self.combiners_)

    def combine(self, P, fusion=None):
        """Fused probabilities from per-view probabilities P (n_views, n, K)."""
        key = self.fusion_ if fusion is None else FUSION_ALIASES.get(fusion, fusion)
        if key == "early":
            key = "mean"
        if key == "stacking":
            key = next((k for k in self.combiners_ if k.startswith("stacking_")), "mean")
        if key not in self.combiners_:
            raise ValueError(f"fusion '{fusion}' not available; have {list(self.combiners_)}")
        return self.combiners_[key].predict(P)

    @staticmethod
    def _anchor_report(oof, y_idx, scorer, views, anchor_idx, local_idx):
        """OOF contribution of the anchors: score of the local views alone, of the
        anchors alone, of everything, and how differently they err."""
        n = oof.shape[1]
        loc = oof[local_idx].mean(axis=0)
        rep = {"oof_local_mean": scorer(loc),
               "oof_all_mean": scorer(oof.mean(axis=0)),
               "oof_anchor_mean": scorer(oof[anchor_idx].mean(axis=0))}
        r_loc = 1.0 - loc[np.arange(n), y_idx]
        for kind in ("union", "all"):
            idx = [i for i in anchor_idx if views[i].level == f"anchor_{kind}"]
            if not idx:
                continue
            pa = oof[idx].mean(axis=0)
            r_a = 1.0 - pa[np.arange(n), y_idx]
            rep[f"oof_{kind}"] = scorer(pa)
            rep[f"err_corr_{kind}_vs_local"] = (float(np.corrcoef(r_a, r_loc)[0, 1])
                                                if r_a.std() > 0 and r_loc.std() > 0 else float("nan"))
        return rep

    def _resolve_scoring(self, y_idx, g, K):
        if self.scoring != "auto":
            return self.scoring
        if K > 2:
            return "roc_auc"
        if g is not None and len(group_rows(y_idx, g)) >= MIN_SCORING_GROUPS:
            return "group_average_precision"
        return "average_precision"

    def _splits(self, Xraw, y_idx, g, seed):
        n = Xraw.shape[0]
        if self.oof_method == "holdout":
            k = int(max(2, round(1.0 / float(self.holdout_size))))
        else:
            k = int(self.cv)
        k = int(min(k, np.bincount(y_idx).min()))
        if g is not None:
            k = int(min(k, len(np.unique(g))))
        if k < 2:
            return None
        if g is not None:
            sp = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(Xraw, y_idx, g))
        else:
            sp = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(Xraw, y_idx))
        return sp[:1] if self.oof_method == "holdout" else sp

    def _out_of_fold(self, Xraw, y_idx, g, gen, base_views, build_views, expand, fit_views, seed, K):
        n = Xraw.shape[0]
        V = len(self.views_)
        splits = self._splits(Xraw, y_idx, g, seed)
        if splits is None:
            self.oof_status_ = "too_few_samples"
            warnings.warn("Too few samples per class (or groups) for inner cross-validation.")
            return None
        refit = bool(self.cross_fit_views and getattr(gen, "refit_in_folds", True))
        self.cross_fitted_ = refit
        by_name = {"name": True, "jaccard": False}.get(self.view_matching,
                                                       bool(getattr(gen, "semantic_view_names", False)))
        oof = np.zeros((V, n, K))
        covered = np.zeros(n, dtype=bool)
        jac, aris, nmis, unmatched = [], [], [], 0
        for fi, (tr, va) in enumerate(splits):
            if len(np.unique(y_idx[tr])) < K:
                self.oof_status_ = "fold_missing_class"
                warnings.warn("An inner fold misses a class; skipping OOF-based fusion.")
                return None
            # fold-internal preprocessing: impute with inner-train medians only
            with np.errstate(all="ignore"):
                med = np.nanmedian(Xraw[tr], axis=0)
            med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
            Xf = np.where(np.isnan(Xraw), med[None, :], Xraw)
            fold_base = base_views
            if refit:
                g_fold = clone(gen)
                if hasattr(gen, "_name_aliases"):
                    g_fold._name_aliases = dict(gen._name_aliases)
                g_fold.fit(Xf[tr], y_idx[tr], None if g is None else g[tr],
                           feature_names=list(self.feature_names_used_))
                cand = build_views(g_fold.get_views())
                mapping, mj = align_views(base_views, cand, by_name=by_name)
                jac.append(mj)
                ari, nmi, _ = partition_agreement(base_views, cand)
                aris.append(ari)
                nmis.append(nmi)
                fold_base = []
                for vi, j in enumerate(mapping):
                    if j is None:
                        unmatched += 1
                        if gen.supervised:     # never reuse a label-informed outer view
                            self.oof_status_ = "invalid_alignment"
                            warnings.warn("A supervised view could not be matched inside an "
                                          "inner fold; OOF-based fusion disabled.")
                            return None
                        fold_base.append(base_views[vi])   # unsupervised: outer view is label-free
                    else:
                        fold_base.append(cand[j])
            fold_views, fold_lrn = expand(fold_base)
            models = fit_views(fold_views, fold_lrn, Xf, tr, seed + 7919 * (fi + 1))
            for vi, (v, m) in enumerate(zip(fold_views, models)):
                pr = m.predict_proba(Xf[np.ix_(va, v.features)])
                oof[vi][np.ix_(va, np.asarray(m.classes_, dtype=int))] = pr
            covered[va] = True

        def _m(x):
            x = [v for v in x if v is not None and np.isfinite(v)]
            return float(np.mean(x)) if x else None
        self.oof_alignment_ = {"refit": refit, "mean_jaccard": _m(jac), "mean_ari": _m(aris),
                               "mean_nmi": _m(nmis), "n_unmatched": unmatched,
                               "oof_method": self.oof_method, "oof_rows": int(covered.sum())}
        # an unmatched UNSUPERVISED view re-uses its (label-free) outer view: valid, reported
        self.oof_status_ = "ok" if unmatched == 0 else "ok_reused_unsupervised_views"
        return oof, np.flatnonzero(covered)

    # ---------------------------------------------------------------- predict
    def predict_view_proba(self, X, only_weighted=None):
        """Per-view probabilities, shape (n_views, n_samples, n_classes)."""
        check_is_fitted(self, "estimators_")
        Xp = self.preprocessor_.transform(X)
        K = len(self.classes_)
        out = np.zeros((len(self.views_), Xp.shape[0], K))
        for vi, (v, m) in enumerate(zip(self.views_, self.estimators_)):
            if only_weighted is not None and only_weighted[vi] <= 0:
                continue
            out[vi][:, np.asarray(m.classes_, dtype=int)] = m.predict_proba(Xp[:, v.features])
        return out

    def predict_proba(self, X, fusion=None):
        """Fused probabilities. ``fusion`` may name any available fusion (``fusions_available_``)."""
        check_is_fitted(self, "estimators_")
        key = self.fusion_ if fusion is None else FUSION_ALIASES.get(fusion, fusion)
        c = self.combiners_.get(key if key != "early" else "mean")
        only = c.weights if (c is not None and c.kind == "weights") else None
        return self.combine(self.predict_view_proba(X, only_weighted=only), fusion)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ------------------------------------------------------------- inspection
    def view_summary(self) -> pd.DataFrame:
        check_is_fitted(self, "estimators_")
        rows = []
        for vi, v in enumerate(self.views_):
            row = {
                "view": v.name, "strategy": v.strategy, "level": v.level, "n_features": v.size,
                "learner": self.view_learners_[vi],
                "weight": float(self.view_weights_[vi]),
                "n_estimators": getattr(self.estimators_[vi], "n_estimators", np.nan),
                "first_features": ", ".join(map(str, self.feature_names_used_[v.features[:5]])),
            }
            for k, w in self.fusion_weights_.items():
                row[f"w_{k}"] = float(w[vi])
            if self.view_scores_ is not None:
                for c in self.view_scores_.columns:
                    row[c] = float(self.view_scores_[c].iloc[vi])
            rows.append(row)
        return pd.DataFrame(rows)

    def fusion_summary(self) -> pd.DataFrame:
        """Every fusion: meta-CV score (honest), in-sample OOF score, selected flag, info."""
        check_is_fitted(self, "estimators_")
        rows = []
        for k in self.combiners_:
            if k == "select":
                continue
            rows.append({"fusion": k, "kind": self.combiners_[k].kind,
                         "meta_cv_score": self.meta_cv_scores_.get(k, np.nan),
                         "oof_in_sample": self.oof_scores_.get(k, np.nan),
                         "selected": k == self.selected_fusion_,
                         "info": self.fusion_info_.get(k, {})})
        return pd.DataFrame(rows)

    @property
    def selected_features_(self):
        """Names of features used by views with non-zero fusion weight."""
        check_is_fitted(self, "estimators_")
        idx = [v.features for v, w in zip(self.views_, self.view_weights_) if w > 0]
        return self.feature_names_used_[np.unique(np.concatenate(idx))]

    @property
    def feature_importances_(self):
        """Fusion-weighted importances mapped back to the input columns (sums to 1)."""
        check_is_fitted(self, "estimators_")
        imp_used = np.zeros(len(self.feature_names_used_))
        for v, m, w in zip(self.views_, self.estimators_, self.view_weights_):
            fi = getattr(m, "feature_importances_", None)
            if fi is None or w <= 0:
                continue
            imp_used[v.features] += w * np.asarray(fi)
        if imp_used.sum() > 0:
            imp_used /= imp_used.sum()
        full = np.zeros(self.n_features_in_)
        full[self.preprocessor_.kept_idx_] = imp_used
        return full

    def feature_provenance(self) -> pd.DataFrame:
        """For every used feature: which views contain it."""
        check_is_fitted(self, "estimators_")
        member = {}
        for v in self.views_:
            for f in v.features:
                member.setdefault(int(f), []).append(v.name)
        return pd.DataFrame({
            "feature": [self.feature_names_used_[f] for f in member],
            "n_views": [len(m) for m in member.values()],
            "views": [";".join(m) for m in member.values()],
        })
