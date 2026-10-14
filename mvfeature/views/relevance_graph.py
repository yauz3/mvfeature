"""RG-MGFP: Relevance-Guided Multi-Resolution Graph Feature Partitioning (V0.2 core).

Steps, all on the training fold only:
1. Consensus relevance R_i: percentile ranks of RF importance, mutual information,
   ANOVA F and the mRMR order, averaged (optionally over bootstrap resamples).
2. Candidate pool: the ``candidate_features`` most relevant features.
3. Graph on the pool: W_ij = |rho_ij| * sqrt(R'_i R'_j) ("relevance" weighting, R'
   rescaled inside the pool to [0.1, 1]) or plain |rho_ij| ("similarity"); top-k sparse.
4. Louvain communities at one or several resolutions = redundancy groups.
5. Allocation into ``n_views`` views of at most ``features_per_view`` features:
     balanced_relevance  features in relevance order go to the view that holds the
                         fewest members of their communities (averaged over resolutions),
                         ties broken by the smallest accumulated relevance: every view
                         gets strong features from different redundancy groups
     within              communities (finest resolution, coarsened to n_views) as views
     across              communities dealt round-robin by degree (V0.1 behaviour)
     random              random partition of the same pool with the same view sizes:
                         the matched control for Gate A
     single              one view = the whole pool (pool + single model baseline)
     round_robin         relevance-ranked features dealt to the views in turn (round-robin FSP)
   ``overlap_top`` > 0 adds the m most relevant features to every view.

V0.4
- ``consensus_resamples`` = B > 0: stability-guided communities. The graph and its
  communities are rebuilt on B stratified row subsamples (all resolutions); the
  co-assignment matrix M_ij (share of runs in which i and j share a community) is
  thresholded and clustered once more. Communities that survive resampling are
  used by every allocation ("within" then gives stable communities as views).
- ``shuffle_parts=True``: the matched-random control of ANY allocation. The views
  are computed as usual and then the pool features are reassigned at random to
  views of exactly the same sizes (fixed random key per feature, so stable
  across folds like ``allocation="random"``).

W_ij is still a redundancy graph, not a synergy graph.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

import networkx as nx

from .._utils import MEMO, array_digest, as_seed
from ..selection.selectors import run_selector
from .base import View, ViewGenerator
from .graph import allocate_across, coarsen_communities, detect_communities

RELEVANCE_METHODS = ("rf", "mi", "anova", "mrmr")


def auto_pool_size(p: int) -> int:
    """Candidate pool that grows with the feature count: 8 * sqrt(p), within [128, 1024].

    p = 510 -> 181, p = 1 300 -> 288, p = 4 000 -> 506, p = 10 000 -> 800.
    """
    return int(min(p, np.clip(round(8 * np.sqrt(p)), 128, 1024)))


def _pct(scores):
    s = np.nan_to_num(np.asarray(scores, dtype=float), nan=-np.inf, posinf=np.inf)
    return rankdata(s, method="average") / len(s)


def _relevance_once(X, y, methods, seed, n_jobs):
    parts = []
    for m in methods:
        if m == "rf":
            rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=n_jobs,
                                        random_state=seed).fit(X, y)
            parts.append(_pct(rf.feature_importances_))
        elif m == "mi":
            parts.append(_pct(mutual_info_classif(X, y, random_state=seed)))
        elif m == "anova":
            with np.errstate(all="ignore"):
                F, _ = f_classif(X, y)
            parts.append(_pct(np.nan_to_num(F, nan=0.0, posinf=0.0)))
        elif m == "mrmr":
            res = run_selector("mrmr", X, y, n_select=min(X.shape[1], 512), random_state=seed)
            score = np.zeros(X.shape[1])
            score[res.ranking] = np.arange(len(res.ranking), 0, -1)
            parts.append(_pct(score))
        else:
            raise ValueError(f"Unknown relevance method '{m}'. Use {RELEVANCE_METHODS}.")
    return np.mean(parts, axis=0)


def consensus_relevance(X, y, methods=RELEVANCE_METHODS, n_bootstrap=0, random_state=None,
                        n_jobs=None):
    """Consensus relevance in (0, 1] (mean percentile rank). Memoised on the data.

    With n_bootstrap > 0 the scores are averaged over the full data and
    ``n_bootstrap`` stratified bootstrap resamples (rank stability).
    """
    methods = tuple(methods)
    seed = as_seed(random_state)

    def compute():
        rel = [_relevance_once(X, y, methods, seed, n_jobs)]
        rng = np.random.default_rng(seed)
        for b in range(int(n_bootstrap)):
            idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=int((y == c).sum()))
                                  for c in np.unique(y)])
            rel.append(_relevance_once(X[idx], y[idx], methods, seed + b + 1, n_jobs))
        return np.mean(rel, axis=0)

    key = ("relevance", methods, int(n_bootstrap), seed, array_digest(X, y))
    return MEMO.get(key, compute)


def weighted_similarity_graph(Xp, rel, similarity="spearman", weighting="relevance", top_k=10,
                              min_weight=0.05):
    """Dense |corr| on the (small) pool, optional relevance weighting, top-k sparsified."""
    Z = rankdata(Xp, axis=0) if similarity == "spearman" else np.asarray(Xp, float).copy()
    Z = Z - Z.mean(axis=0)
    norm = np.sqrt((Z**2).sum(axis=0))
    norm[norm == 0] = 1.0
    Z = Z / norm
    C = np.abs(Z.T @ Z)
    np.fill_diagonal(C, 0.0)
    if weighting == "relevance":
        r = np.asarray(rel, float)
        span = r.max() - r.min()
        r = 0.1 + 0.9 * ((r - r.min()) / span if span > 0 else np.ones_like(r))
        C = C * np.sqrt(np.outer(r, r))
    elif weighting != "similarity":
        raise ValueError("graph_weighting must be 'relevance' or 'similarity'.")
    K = C.shape[0]
    k = int(min(top_k, K - 1))
    A = np.zeros_like(C)
    if k > 0:
        idx = np.argpartition(-C, k - 1, axis=1)[:, :k]
        rows = np.repeat(np.arange(K), k)
        vals = C[rows, idx.ravel()]
        keep = vals >= min_weight
        A[rows[keep], idx.ravel()[keep]] = vals[keep]
    A = np.maximum(A, A.T)
    return sparse.csr_matrix(A)


def balanced_relevance_allocation(order, rel, labels, n_views, capacity, redundancy_weight=1.0):
    """Greedy allocation; ``order`` = local indices sorted by relevance (desc).

    labels: list of community-label arrays (one per resolution), local indexing.
    """
    views = [[] for _ in range(n_views)]
    mass = np.zeros(n_views)
    counts = [dict() for _ in range(n_views)]          # (res, label) -> count
    L = max(len(labels), 1)
    for f in order[: n_views * capacity]:
        best, best_key = None, None
        for v in range(n_views):
            if len(views[v]) >= capacity:
                continue
            red = sum(counts[v].get((ri, int(lab[f])), 0) for ri, lab in enumerate(labels)) / L
            key = (round(redundancy_weight * red, 9), mass[v], len(views[v]), v)
            if best_key is None or key < best_key:
                best, best_key = v, key
        views[best].append(f)
        mass[best] += rel[f]
        for ri, lab in enumerate(labels):
            k = (ri, int(lab[f]))
            counts[best][k] = counts[best].get(k, 0) + 1
    return [np.array(sorted(v), dtype=np.int64) for v in views if v]


class RelevanceGraphViews(ViewGenerator):
    """RG-MGFP view generator (see module docstring). Supervised: uses y."""

    supervised = True
    strategy_name = "graph_relevance_multires"

    def __init__(self, candidate_selection="consensus", candidate_features=256, n_bootstrap=0,
                 similarity="spearman", graph_weighting="relevance", top_k=10, min_weight=0.05,
                 community="louvain", resolutions=(0.5, 1.0, 1.5, 2.0),
                 allocation="balanced_relevance", n_views=5, features_per_view="auto",
                 overlap_top=0, redundancy_weight=1.0, consensus_resamples=0, consensus_frac=0.8,
                 consensus_threshold=0.5, shuffle_parts=False, random_state=None, n_jobs=None):
        self.candidate_selection = candidate_selection
        self.candidate_features = candidate_features
        self.n_bootstrap = n_bootstrap
        self.similarity = similarity
        self.graph_weighting = graph_weighting
        self.top_k = top_k
        self.min_weight = min_weight
        self.community = community
        self.resolutions = resolutions
        self.allocation = allocation
        self.n_views = n_views
        self.features_per_view = features_per_view
        self.overlap_top = overlap_top
        self.redundancy_weight = redundancy_weight
        self.consensus_resamples = consensus_resamples
        self.consensus_frac = consensus_frac
        self.consensus_threshold = consensus_threshold
        self.shuffle_parts = shuffle_parts
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None, groups=None, feature_names=None):
        if y is None:
            raise ValueError("RelevanceGraphViews needs y (relevance is supervised).")
        allowed = ("balanced_relevance", "within", "across", "random", "single", "round_robin")
        if self.allocation not in allowed:
            raise ValueError(f"allocation must be one of {allowed}.")
        seed = as_seed(self.random_state)
        p = X.shape[1]
        methods = (RELEVANCE_METHODS if self.candidate_selection == "consensus"
                   else (self.candidate_selection,))
        rel = consensus_relevance(X, y, methods, self.n_bootstrap, seed, self.n_jobs)
        K = p if self.candidate_features in (None, "all") else int(min(
            auto_pool_size(p) if self.candidate_features == "auto" else self.candidate_features, p))
        pool = np.argsort(-rel, kind="stable")[:K]            # pool sorted by relevance
        self.relevance_ = rel
        self.candidate_idx_ = np.sort(pool)
        V = int(max(1, min(self.n_views, K)))
        cap = int(np.ceil(K / V)) if self.features_per_view == "auto" else int(self.features_per_view)
        cap = max(1, cap)
        local_rel = rel[pool]
        self.level_stats_ = []

        if self.allocation == "single":
            parts = [np.arange(K)]
        elif self.allocation == "round_robin":
            # round-robin feature set partitioning: features in relevance order are dealt to
            # the views in turn (classic FSP baseline; no graph)
            order = np.argsort(-local_rel, kind="stable")[: V * cap]
            parts = [np.sort(order[v::V]) for v in range(V)]
        elif self.allocation == "random":
            # fixed random key per feature (stable across folds), then equal-size chunks
            key = np.random.default_rng(seed + 7).random(p)[pool]
            order = np.argsort(key)[: V * cap]
            sizes = self._sizes(min(K, V * cap), V, cap)
            parts, start = [], 0
            for s in sizes:
                parts.append(np.sort(order[start:start + s]))
                start += s
        else:
            A = weighted_similarity_graph(X[:, pool], local_rel, self.similarity,
                                          self.graph_weighting, self.top_k, self.min_weight)
            G = nx.from_scipy_sparse_array(A)
            self.graph_ = G
            resolutions = [float(r) for r in np.atleast_1d(self.resolutions)]
            labels, comm_sets = [], []
            if int(self.consensus_resamples) > 0:
                comms, co, cohesion = self._consensus(X[:, pool], y, local_rel, resolutions, seed)
                self.coassignment_ = co
                self.consensus_cohesion_ = cohesion
                lab = np.empty(K, dtype=np.int64)
                for ci, c in enumerate(comms):
                    lab[c] = ci
                labels, comm_sets, resolutions = [lab], [comms], [1.0]
                self.level_stats_.append({"resolution": "consensus", "n_communities": len(comms),
                                          "cohesion": cohesion})
            for li, res in enumerate(resolutions if not labels else []):
                comms = detect_communities(G, self.community, res, seed + li)
                lab = np.empty(K, dtype=np.int64)
                for ci, c in enumerate(comms):
                    lab[c] = ci
                labels.append(lab)
                comm_sets.append(comms)
                self.level_stats_.append({"resolution": res, "n_communities": len(comms)})
            if self.allocation == "balanced_relevance":
                order = np.argsort(-local_rel, kind="stable")
                parts = balanced_relevance_allocation(order, local_rel, labels, V, cap,
                                                      self.redundancy_weight)
            elif self.allocation == "within":
                finest = comm_sets[int(np.argmax(resolutions))]
                parts = coarsen_communities(finest, A, min_size=3, max_n=V)
            else:
                mid = comm_sets[len(comm_sets) // 2]
                parts = allocate_across(coarsen_communities(mid, A, 3, None), A, V, seed)

        if self.shuffle_parts and self.allocation not in ("random", "single"):
            # matched-random control: same pool, same view sizes, random membership
            key = np.random.default_rng(seed + 7).random(p)[pool]
            order = np.argsort(key)
            new_parts, start = [], 0
            for part in parts:
                new_parts.append(np.sort(order[start:start + len(part)]))
                start += len(part)
            parts = new_parts
        top = np.argsort(-local_rel, kind="stable")[: int(self.overlap_top)]
        views = []
        for vi, part in enumerate(parts):
            local = np.union1d(part, top) if len(top) else part
            views.append(View(f"rg_{self.allocation[:4]}{vi}", pool[local], self.strategy_name,
                              level="rg", meta={"mean_relevance": float(local_rel[local].mean()),
                                                "allocation": self.allocation}))
        self.views_ = views
        return self

    def _consensus(self, Xpool, y, local_rel, resolutions, seed):
        """Co-assignment over row subsamples -> consensus communities (memoised)."""
        key = ("consensus", array_digest(Xpool, y, np.asarray(local_rel)), tuple(resolutions), int(self.consensus_resamples),
               float(self.consensus_frac), float(self.consensus_threshold), self.similarity,
               self.graph_weighting, int(self.top_k), float(self.min_weight), self.community, seed)
        return MEMO.get(key, lambda: self._consensus_compute(Xpool, y, local_rel, resolutions, seed))

    def _consensus_compute(self, Xpool, y, local_rel, resolutions, seed):
        K = Xpool.shape[1]
        rng = np.random.default_rng(seed + 31)
        co = np.zeros((K, K), dtype=np.float32)
        runs = 0
        for b in range(int(self.consensus_resamples)):
            rows = np.concatenate([
                rng.choice(np.flatnonzero(y == c), size=max(2, int(round(self.consensus_frac * (y == c).sum()))),
                           replace=False) for c in np.unique(y)])
            A = weighted_similarity_graph(Xpool[rows], local_rel, self.similarity, self.graph_weighting,
                                          self.top_k, self.min_weight)
            G = nx.from_scipy_sparse_array(A)
            for li, res in enumerate(resolutions):
                lab = np.empty(K, dtype=np.int64)
                for ci, c in enumerate(detect_communities(G, self.community, res, seed + 101 * b + li)):
                    lab[c] = ci
                co += (lab[:, None] == lab[None, :])
                runs += 1
        co /= max(runs, 1)
        np.fill_diagonal(co, 0.0)
        M = np.where(co >= self.consensus_threshold, co, 0.0)
        Gc = nx.from_scipy_sparse_array(sparse.csr_matrix(M))
        comms = detect_communities(Gc, self.community, 1.0, seed + 999)
        coh = [float(co[np.ix_(c, c)].sum() / (len(c) * (len(c) - 1))) for c in comms if len(c) > 1]
        return comms, co, (float(np.mean(coh)) if coh else float("nan"))

    @staticmethod
    def _sizes(total, V, cap):
        base, extra = divmod(total, V)
        return [min(cap, base + (1 if i < extra else 0)) for i in range(V)]


class RandomSubspaceViews(ViewGenerator):
    """Random subspace baseline: n_views independent random feature subsets (Ho, 1998).

    Data-independent, so the same views are reused inside the inner folds.
    """

    supervised = False
    refit_in_folds = False
    strategy_name = "random_subspace"

    def __init__(self, n_views=5, features_per_view="sqrt", random_state=None):
        self.n_views = n_views
        self.features_per_view = features_per_view
        self.random_state = random_state

    def fit(self, X, y=None, groups=None, feature_names=None):
        p = X.shape[1]
        if self.features_per_view == "sqrt":
            m = int(max(2, round(np.sqrt(p) * 2)))
        else:
            m = int(self.features_per_view)
        m = min(m, p)
        rng = np.random.default_rng(as_seed(self.random_state))
        self.views_ = [View(f"rs{v}", rng.choice(p, size=m, replace=False), self.strategy_name,
                            level="rs") for v in range(int(self.n_views))]
        return self
