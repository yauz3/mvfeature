"""Late fusion of per-view class probabilities.

All tuning here (weights, pruning) uses out-of-fold (OOF) predictions made
inside the training fold. Test data never enters.

Weighting schemes
    mean                  equal weights (baseline)
    weighted_logloss      non-negative weights minimising OOF log-loss (V0.1 "weighted_mean")
    regularized_weighted  log-loss + lambda * sum_k (w_k - 1/K)^2: shrinks towards equal weights
    weighted_rank         directly maximises the task metric (group AP / AP) on OOF over a
                          random search of the simplex, then shrinks halfway to equal weights
    pruned_mean           backward stepwise view elimination on the task metric, equal weights
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score

from ..metrics import average_precision, group_average_precision


def fuse(probas, weights):
    """Weighted average of a list/array of (n_samples, n_classes) probability arrays."""
    P = np.asarray(probas, dtype=float)                 # (n_views, n, n_classes)
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    # the weighted sum can leave [0, 1] by one ulp; keep valid probabilities
    return np.clip(np.tensordot(w, P, axes=(0, 0)), 0.0, 1.0)


class Scorer:
    """Task metric on OOF predictions, higher = better.

    scoring: "group_average_precision" (needs group_rows), "average_precision",
             "roc_auc" or "neg_log_loss". Multiclass falls back to macro one-vs-rest AUC.
    """

    def __init__(self, y_idx, scoring="average_precision", group_rows=None):
        self.y = np.asarray(y_idx)
        self.scoring = scoring
        self.group_rows = group_rows
        self.binary = int(self.y.max()) <= 1
        if scoring == "group_average_precision" and not group_rows:
            self.scoring = "average_precision"

    def __call__(self, proba) -> float:
        proba = np.asarray(proba)
        K = proba.shape[1]
        try:
            if self.scoring == "neg_log_loss":
                return -log_loss(self.y, proba, labels=np.arange(K))
            if not self.binary or K > 2:
                return roc_auc_score(self.y, proba, multi_class="ovr", labels=np.arange(K))
            s = proba[:, 1]
            if self.scoring == "group_average_precision":
                return group_average_precision(self.y, s, self.group_rows)
            if self.scoring == "average_precision":
                return average_precision(self.y, s)
            if self.scoring == "roc_auc":
                return roc_auc_score(self.y, s)
        except ValueError:
            return float("nan")
        raise ValueError(f"Unknown scoring '{self.scoring}'.")


def score_proba(y_idx, proba, scoring="average_precision", group_rows=None):
    return Scorer(y_idx, scoring, group_rows)(proba)


def _p_true(P, y_idx):
    n = P.shape[1]
    return np.clip(P[:, np.arange(n), y_idx], 1e-9, 1.0)       # (V, n)


def optimize_weights(oof, y_idx, lam: float = 0.0):
    """Non-negative weights summing to 1 minimising OOF log-loss + lam * ||w - 1/V||^2.

    Convex in w; SLSQP from the uniform start. Falls back to uniform weights.
    """
    P = np.asarray(oof, dtype=float)
    V = P.shape[0]
    if V == 1:
        return np.ones(1)
    pt = _p_true(P, y_idx)
    u = np.full(V, 1.0 / V)

    def loss(w):
        return -np.mean(np.log(np.clip(w @ pt, 1e-9, None))) + lam * np.sum((w - u) ** 2)

    def grad(w):
        mix = np.clip(w @ pt, 1e-9, None)
        return -(pt / mix).mean(axis=1) + 2 * lam * (w - u)

    try:
        res = minimize(loss, u, jac=grad, method="SLSQP", bounds=[(0.0, 1.0)] * V,
                       constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                     "jac": lambda w: np.ones(V)},),
                       options={"maxiter": 300, "ftol": 1e-10})
        w = np.clip(res.x, 0.0, None)
        if not np.isfinite(w).all() or w.sum() <= 0 or loss(w / w.sum()) > loss(u) + 1e-12:
            return u
        w[w < 1e-4] = 0.0
        return w / w.sum()
    except Exception:          # noqa: BLE001
        return u


def rank_weights(oof, scorer: Scorer, n_candidates: int = 300, shrink: float = 0.5, seed: int = 0):
    """Weights that maximise the task metric of the fused OOF prediction.

    AP is piecewise constant in w, so gradients are useless: we score uniform,
    every one-hot, every leave-one-out-uniform and ``n_candidates`` Dirichlet(1)
    draws, keep the best, and shrink it towards uniform (``shrink`` = weight on
    the best candidate) to limit over-fitting to the OOF rows.
    """
    P = np.asarray(oof, dtype=float)
    V = P.shape[0]
    u = np.full(V, 1.0 / V)
    if V == 1:
        return np.ones(1)
    rng = np.random.default_rng(seed)
    cands = [u] + list(np.eye(V))
    if V > 2:
        for v in range(V):
            w = np.ones(V)
            w[v] = 0
            cands.append(w / w.sum())
    cands += list(rng.dirichlet(np.ones(V), size=n_candidates))
    best_w, best_s = u, scorer(fuse(P, u))
    if not np.isfinite(best_s):
        return u
    for w in cands[1:]:
        s = scorer(fuse(P, w))
        if np.isfinite(s) and s > best_s + 1e-12:
            best_w, best_s = w, s
    w = shrink * np.asarray(best_w) + (1 - shrink) * u
    return w / w.sum()


def backward_prune(oof, y_idx_or_scorer, scoring="average_precision", min_views=1):
    """Backward stepwise view elimination (as in MEF-AlloSite), returns a keep-mask.

    Start with all views at equal weight; repeatedly drop the view whose removal
    improves the OOF task metric the most; stop when no removal helps.
    """
    scorer = (y_idx_or_scorer if isinstance(y_idx_or_scorer, Scorer)
              else Scorer(y_idx_or_scorer, scoring))
    P = np.asarray(oof, dtype=float)
    V = P.shape[0]
    keep = np.ones(V, dtype=bool)
    best = scorer(P[keep].mean(axis=0))
    if not np.isfinite(best):
        return keep
    while keep.sum() > min_views:
        cand = {}
        for v in np.flatnonzero(keep):
            trial = keep.copy()
            trial[v] = False
            s = scorer(P[trial].mean(axis=0))
            if np.isfinite(s):
                cand[v] = s
        if not cand:
            break
        v_best = max(cand, key=cand.get)
        if cand[v_best] > best + 1e-12:
            keep[v_best] = False
            best = cand[v_best]
        else:
            break
    return keep
