"""Literature baselines for generated feature partitions (multi-view ensemble learning).

SPFPViews  — Semantic-Preserving Feature Partitioning (Khorshidi et al., arXiv:2401.06251,
             2024), re-implemented from the paper's description. Views are built one
             after another by greedy forward selection with

                 J(f) = |pearson(f, y)| + I(f; y)
                        - mean_{s in S} I(f; s) + mean_{s in S} I(f; s | y)

             (relevance - redundancy + complementarity). A view stops at ``n_features``
             members; after each view a fraction ``removal`` of its features is removed
             at random from the pool (views may overlap). The paper combines views with
             an AUC-weighted average; in MVFeature that is ``fusion="score_weighted"``.
             Implementation choices the paper leaves open (documented, fixed before use):
             MI/CMI on quantile-discretised features (``n_bins`` = 10, plug-in estimator);
             stopping only by size (the entropy-equality criteria are ill-posed for
             estimated entropies); for scalability the search runs on the consensus-
             relevance candidate pool (``candidate_features="auto"``) and n_features =
             ceil(feature_frac * pool) (paper: 0.1 * |F|).

RoundRobinViews — pattern-based partition: features ranked by consensus relevance are
             dealt cyclically to ``n_views`` views (round robin / zig-zag in the
             feature-set-partitioning literature).
"""
from __future__ import annotations

import numpy as np

from .._utils import as_seed
from .base import View, ViewGenerator
from .relevance_graph import RELEVANCE_METHODS, auto_pool_size, consensus_relevance


def _discretize(X, n_bins):
    """Column-wise quantile bins -> int codes in [0, n_bins)."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    out = np.empty(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        edges = np.unique(np.quantile(X[:, j], qs))
        out[:, j] = np.searchsorted(edges, X[:, j], side="right")
    return out


def _entropy_from_counts(c, axis=-1):
    tot = c.sum(axis=axis, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c, dtype=float), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=axis)
    return h


def _mi_one_vs_all(a, B, b):
    """I(a; B_j) for one discretised column a against every column of B (codes < b)."""
    n, K = B.shape
    codes = (a[:, None] * b + B) + (np.arange(K) * b * b)[None, :]
    joint = np.bincount(codes.ravel(), minlength=K * b * b).reshape(K, b, b).astype(float)
    h_ab = _entropy_from_counts(joint.reshape(K, -1))
    h_a = _entropy_from_counts(joint.sum(axis=2))
    h_b = _entropy_from_counts(joint.sum(axis=1))
    return h_a + h_b - h_ab


def _cmi_one_vs_all(a, B, y, b):
    """I(a; B_j | y) = sum_c p(c) I(a; B_j | y = c)."""
    out = np.zeros(B.shape[1])
    for c in np.unique(y):
        m = y == c
        out += m.mean() * _mi_one_vs_all(a[m], B[m], b)
    return out


class SPFPViews(ViewGenerator):
    supervised = True
    strategy_name = "spfp"

    def __init__(self, n_views=5, feature_frac=0.1, removal=0.6, n_bins=10, candidate_features="auto",
                 candidate_selection="consensus", random_state=None, n_jobs=None):
        self.n_views = n_views
        self.feature_frac = feature_frac
        self.removal = removal
        self.n_bins = n_bins
        self.candidate_features = candidate_features
        self.candidate_selection = candidate_selection
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None, groups=None, feature_names=None):
        if y is None:
            raise ValueError("SPFP needs y.")
        seed = as_seed(self.random_state)
        rng = np.random.default_rng(seed + 5)
        p = X.shape[1]
        methods = RELEVANCE_METHODS if self.candidate_selection == "consensus" else (self.candidate_selection,)
        rel = consensus_relevance(X, y, methods, 0, seed, self.n_jobs)
        K = p if self.candidate_features in (None, "all") else int(min(
            auto_pool_size(p) if self.candidate_features == "auto" else self.candidate_features, p))
        pool = np.sort(np.argsort(-rel, kind="stable")[:K])
        Xp = np.asarray(X[:, pool], dtype=float)
        b = int(self.n_bins)
        D = _discretize(Xp, b)
        yy = np.asarray(y).astype(int)
        yc = yy - yy.mean()
        Z = Xp - Xp.mean(axis=0)
        den = np.sqrt((Z ** 2).sum(axis=0) * (yc ** 2).sum())
        pear = np.abs(np.divide(Z.T @ yc, den, out=np.zeros(K), where=den > 0))
        y_codes = np.clip(yy, 0, None)
        bb = max(b, int(y_codes.max()) + 1)
        relv = _mi_one_vs_all(y_codes, D, bb)
        base = pear + relv
        nf = int(max(2, np.ceil(float(self.feature_frac) * K)))
        U = np.ones(K, dtype=bool)
        views = []
        for g in range(int(self.n_views)):
            avail = U.copy()
            if avail.sum() < 2:
                break
            red_sum = np.zeros(K)
            cmi_sum = np.zeros(K)
            S = []
            while len(S) < nf and avail.any():
                score = base.copy()
                if S:
                    score = score - red_sum / len(S) + cmi_sum / len(S)
                score[~avail] = -np.inf
                j = int(np.argmax(score))
                S.append(j)
                avail[j] = False
                red_sum += _mi_one_vs_all(D[:, j], D, b)
                cmi_sum += _cmi_one_vs_all(D[:, j], D, yy, b)
            views.append(View(f"spfp{g}", pool[np.array(S)], self.strategy_name, level="spfp",
                              meta={"n_selected": len(S)}))
            drop = rng.choice(np.array(S), size=int(round(self.removal * len(S))), replace=False)
            U[drop] = False
        self.relevance_ = rel
        self.candidate_idx_ = pool
        self.views_ = views
        return self


class RoundRobinViews(ViewGenerator):
    supervised = True
    strategy_name = "round_robin"

    def __init__(self, n_views=5, candidate_features="auto", candidate_selection="consensus",
                 random_state=None, n_jobs=None):
        self.n_views = n_views
        self.candidate_features = candidate_features
        self.candidate_selection = candidate_selection
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None, groups=None, feature_names=None):
        seed = as_seed(self.random_state)
        p = X.shape[1]
        methods = RELEVANCE_METHODS if self.candidate_selection == "consensus" else (self.candidate_selection,)
        rel = consensus_relevance(X, y, methods, 0, seed, self.n_jobs)
        K = p if self.candidate_features in (None, "all") else int(min(
            auto_pool_size(p) if self.candidate_features == "auto" else self.candidate_features, p))
        order = np.argsort(-rel, kind="stable")[:K]
        V = int(max(1, min(self.n_views, K)))
        self.views_ = [View(f"rr{v}", order[v::V], self.strategy_name, level="rr") for v in range(V)]
        self.relevance_ = rel
        return self
