"""V0.4 fusion layer: combiners, stacking meta-learners and meta-level CV.

Every fusion is a *fitter* that learns a combiner from out-of-fold (OOF) view
predictions of the training rows only:

    mean                 equal weights
    anchor               anchors share ``anchor_weight`` (default 0.5), local views the rest
    anchor_cv            anchor weight chosen from ``anchor_grid`` (0 = anchors off) on OOF
    score_weighted       w_v ∝ max(score_v − score_constant, 0): a small, robust calculation
                         from each view's own OOF task score (AP / group AP / AUC)
    weighted_logloss     non-negative weights minimising OOF log-loss
    regularized_weighted the same with shrinkage towards equal weights
    weighted_rank        task-metric search over the simplex, shrunk to equal weights
    pruned_mean          backward view elimination, equal weights
    stacking_<m>         a meta-model (m = lr, rf, et, hgb, lgbm, xgb or any classifier)
                         trained on the OOF view probabilities ("meta level")
    select               the fusion with the best *meta-CV* score (below)

Meta-level CV: the OOF matrix is split again (group-aware); each fusion is fitted
on the meta-train part and scored on the meta-validation part. This gives an
honest comparison of fusions - including the stacking models - without refitting
any base model, and lets ``select`` choose (e.g. turn the anchors off) inside the
training data.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..metrics import group_rows
from .late import Scorer, backward_prune, fuse, optimize_weights, rank_weights

WEIGHT_FUSIONS = ("mean", "anchor", "anchor_cv", "score_weighted", "weighted_logloss",
                  "regularized_weighted", "weighted_rank", "pruned_mean")
META_LEARNERS = ("lr", "rf", "et", "hgb", "lgbm", "xgb", "cat")
DEFAULT_SELECT_FROM = ("mean", "anchor", "anchor_cv", "score_weighted", "regularized_weighted",
                       "stacking_*")


# ------------------------------------------------------------------ combiners
class WeightCombiner:
    kind = "weights"

    def __init__(self, w):
        self.weights = np.asarray(w, dtype=float)

    def predict(self, P):
        return fuse(P, self.weights)


class StackCombiner:
    kind = "stacking"

    def __init__(self, model, K, transform):
        self.model, self.K, self.transform = model, K, transform

    def predict(self, P):
        F = meta_features(P, self.transform)
        out = np.zeros((F.shape[0], self.K))
        out[:, np.asarray(self.model.classes_, dtype=int)] = self.model.predict_proba(F)
        return np.clip(out, 0.0, 1.0)


def meta_features(P, transform="logit"):
    """(V, n, K) view probabilities -> (n, V) (binary: P(class 1)) or (n, V*K)."""
    P = np.asarray(P, dtype=float)
    V, n, K = P.shape
    F = P[:, :, 1].T if K == 2 else P.transpose(1, 0, 2).reshape(n, V * K)
    if transform == "logit":
        F = np.clip(F, 1e-4, 1 - 1e-4)
        F = np.log(F / (1 - F))
    return F


def make_meta_estimator(spec, seed=0, n_jobs=None, params=None):
    """'lr' | 'rf' | 'et' | 'hgb' | 'lgbm' | 'xgb' | sklearn classifier -> (estimator, transform).
    Tree meta-models are kept small (min_samples_leaf=5) because they see few columns
    and OOF rows only."""
    params = dict(params or {})
    if not isinstance(spec, str):
        est = clone(spec)
        if params:
            est.set_params(**params)
        return est, "logit"
    key = spec.lower()
    if key in ("lr", "logreg", "logistic_regression"):
        p = dict(C=1.0, max_iter=2000, random_state=seed)
        p.update(params)
        return make_pipeline(StandardScaler(), LogisticRegression(**p)), "logit"
    if key in ("rf", "et"):
        cls = RandomForestClassifier if key == "rf" else ExtraTreesClassifier
        p = dict(n_estimators=300, min_samples_leaf=5, max_features=None if key == "et" else "sqrt",
                 n_jobs=n_jobs, random_state=seed)
        p.update(params)
        return cls(**p), "proba"
    if key == "hgb":
        p = dict(max_depth=3, learning_rate=0.05, max_iter=200, random_state=seed)
        p.update(params)
        return HistGradientBoostingClassifier(**p), "proba"
    if key == "lgbm":
        from lightgbm import LGBMClassifier
        p = dict(n_estimators=200, num_leaves=7, learning_rate=0.05, random_state=seed, verbose=-1)
        p.update(params)
        return LGBMClassifier(**p), "proba"
    if key == "xgb":
        from xgboost import XGBClassifier
        p = dict(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=seed, eval_metric="logloss")
        p.update(params)
        return XGBClassifier(**p), "proba"
    if key == "cat":
        from catboost import CatBoostClassifier
        p = dict(iterations=300, depth=4, random_seed=seed, verbose=0, allow_writing_files=False)
        p.update(params)
        return CatBoostClassifier(**p), "proba"
    raise ValueError(f"Unknown meta_estimator '{spec}'. Use {META_LEARNERS} or a classifier.")


def meta_name(spec):
    return spec.lower() if isinstance(spec, str) else type(spec).__name__.lower()


# ------------------------------------------------------------------ fitting
def _constant_score(scorer, n, K):
    const = np.full((n, K), 1.0 / K)
    s = scorer(const)
    return s if np.isfinite(s) else (0.5 if scorer.scoring == "roc_auc" else 0.0)


def anchor_weights(V, anchor_idx, local_idx, a):
    w = np.zeros(V)
    if not anchor_idx or a <= 0:
        w[local_idx] = 1.0 / len(local_idx)
        return w
    if not local_idx or a >= 1:
        w[anchor_idx] = 1.0 / len(anchor_idx)
        return w
    w[anchor_idx] = a / len(anchor_idx)
    w[local_idx] = (1 - a) / len(local_idx)
    return w


class FusionFitter:
    """Learns combiners from OOF predictions. ``scorer_for(rows)`` builds the task
    scorer for a subset of OOF rows (group AP needs the groups of those rows)."""

    def __init__(self, anchor_idx=(), local_idx=(), anchor_weight=0.5, anchor_grid=(0.0, 0.1, 0.25, 0.5),
                 fusion_lambda=0.05, meta_estimators=("lr",), meta_params=None, seed=0, n_jobs=None):
        self.anchor_idx, self.local_idx = list(anchor_idx), list(local_idx)
        self.anchor_weight = anchor_weight
        self.anchor_grid = tuple(anchor_grid)
        self.fusion_lambda = fusion_lambda
        self.meta_estimators = list(meta_estimators)
        self.meta_params = meta_params
        self.seed, self.n_jobs = seed, n_jobs

    def keys(self, V):
        has_anchor = bool(self.anchor_idx) and bool(self.local_idx)
        out = ["mean"]
        if has_anchor:
            out += ["anchor", "anchor_cv"]
        out += ["score_weighted", "weighted_logloss", "regularized_weighted", "weighted_rank", "pruned_mean"]
        out += [f"stacking_{meta_name(m)}" for m in self.meta_estimators]
        return out if V > 1 else ["mean"]

    def fit(self, key, oof, y, scorer):
        """-> (combiner, info dict)."""
        V, n, K = oof.shape
        if key == "mean":
            return WeightCombiner(np.full(V, 1.0 / V)), {}
        if key == "anchor":
            return WeightCombiner(anchor_weights(V, self.anchor_idx, self.local_idx, float(self.anchor_weight))), {}
        if key == "anchor_cv":
            best, best_s = None, -np.inf
            for a in self.anchor_grid:
                w = anchor_weights(V, self.anchor_idx, self.local_idx, float(a))
                s = scorer(fuse(oof, w))
                if np.isfinite(s) and s > best_s + 1e-12:
                    best, best_s = (a, w), s
            if best is None:
                best = (0.0, anchor_weights(V, self.anchor_idx, self.local_idx, 0.0))
            return WeightCombiner(best[1]), {"anchor_weight": float(best[0])}
        if key == "score_weighted":
            base = _constant_score(scorer, n, K)
            s = np.array([scorer(oof[v]) for v in range(V)])
            w = np.clip(np.nan_to_num(s - base, nan=0.0), 0.0, None)
            if w.sum() <= 0:
                w = np.ones(V)
            return WeightCombiner(w / w.sum()), {}
        if key == "weighted_logloss":
            return WeightCombiner(optimize_weights(oof, y)), {}
        if key == "regularized_weighted":
            return WeightCombiner(optimize_weights(oof, y, lam=self.fusion_lambda)), {}
        if key == "weighted_rank":
            return WeightCombiner(rank_weights(oof, scorer, seed=self.seed)), {}
        if key == "pruned_mean":
            keep = backward_prune(oof, scorer)
            return WeightCombiner(keep / keep.sum()), {}
        if key.startswith("stacking_"):
            name = key.split("_", 1)[1]
            spec = next((m for m in self.meta_estimators if meta_name(m) == name), name)
            est, transform = make_meta_estimator(spec, self.seed, self.n_jobs, self.meta_params)
            F = meta_features(oof, transform)
            if len(np.unique(y)) < K:
                return WeightCombiner(np.full(V, 1.0 / V)), {"fallback": "missing_class"}
            est.fit(F, y)
            return StackCombiner(est, K, transform), {}
        raise ValueError(f"Unknown fusion '{key}'.")


def meta_cv_scores(fitter, keys, oof, y, groups, scoring, n_splits=3, seed=0):
    """Honest (meta-level cross-validated) score of every fusion key.
    Returns {key: score} and the assembled meta-CV predictions {key: (n, K)}."""
    V, n, K = oof.shape
    n_splits = int(min(n_splits, np.bincount(y).min()))
    if groups is not None:
        n_splits = int(min(n_splits, len(np.unique(groups))))
    if n_splits < 2:
        return {}, {}
    if groups is not None:
        splits = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                           random_state=seed + 17).split(np.zeros(n), y, groups))
    else:
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + 17)
                      .split(np.zeros(n), y))

    def scorer_for(rows):
        g = None if groups is None else groups[rows]
        rws = group_rows(y[rows], g) if (scoring == "group_average_precision" and g is not None) else None
        return Scorer(y[rows], scoring, rws)

    preds = {k: np.zeros((n, K)) for k in keys}
    for tr, va in splits:
        if len(np.unique(y[tr])) < K:
            return {}, {}
        sc = scorer_for(tr)
        for k in keys:
            comb, _ = fitter.fit(k, oof[:, tr], y[tr], sc)
            preds[k][va] = comb.predict(oof[:, va])
    full = scorer_for(np.arange(n))
    return {k: float(full(preds[k])) for k in keys}, preds


def expand_select_from(select_from, keys):
    out = []
    for s in (select_from or DEFAULT_SELECT_FROM):
        if s.endswith("*"):
            out += [k for k in keys if k.startswith(s[:-1])]
        elif s in keys:
            out.append(s)
    return list(dict.fromkeys(out)) or ["mean"]
