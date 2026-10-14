"""Topology-aware feature views (the V0.1 / Paper-1 core).

1. Feature graph  G = (features, edges): edge weight = |Spearman| (or |Pearson|)
   computed on the training fold only, sparsified to each feature's top-k
   neighbours above ``min_weight``. The graph uses X only (unsupervised).
2. Louvain communities at one resolution (GraphCommunityViews) or several
   (GraphMultiResViews). Different Louvain resolutions are *not* guaranteed to
   be nested, hence "multi-resolution", not "hierarchical".
3. Allocation
     within  each community is one view (similar features together)
     across  every community is dealt round-robin over the views, so each view
             holds representatives of all communities (similar features apart)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from .._utils import MEMO, array_digest, as_seed
from .base import View, ViewGenerator


# ------------------------------------------------------------------ the graph
def feature_similarity_topk(X, similarity="spearman", top_k=10, min_weight=0.1, block=1024):
    """Sparse symmetric |correlation| matrix keeping each feature's top-k neighbours.

    Works block-wise, so memory stays O(block * p) instead of O(p^2).
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    if similarity == "spearman":
        Z = rankdata(X, axis=0)
    elif similarity == "pearson":
        Z = X.copy()
    else:
        raise ValueError("similarity must be 'spearman' or 'pearson'.")
    Z -= Z.mean(axis=0)
    norm = np.sqrt((Z**2).sum(axis=0))
    norm[norm == 0] = 1.0
    Z /= norm
    Z = Z.astype(np.float32)

    k = int(min(top_k, p - 1))
    rows, cols, vals = [], [], []
    if k > 0:
        for start in range(0, p, block):
            stop = min(start + block, p)
            C = np.abs(Z[:, start:stop].T @ Z)                 # (b, p)
            C[np.arange(stop - start), np.arange(start, stop)] = 0.0
            idx = np.argpartition(-C, k - 1, axis=1)[:, :k]
            w = np.take_along_axis(C, idx, axis=1)
            keep = w >= min_weight
            r = np.repeat(np.arange(start, stop), k).reshape(-1, k)
            rows.append(r[keep]); cols.append(idx[keep]); vals.append(w[keep])
    if rows:
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
    else:
        rows = cols = np.array([], dtype=int); vals = np.array([], dtype=np.float32)
    A = sparse.coo_matrix((vals, (rows, cols)), shape=(p, p)).tocsr()
    A = A.maximum(A.T)                                          # undirected, max of both directions
    A.eliminate_zeros()
    return A


def build_feature_graph(X, similarity="spearman", top_k=10, min_weight=0.1):
    """(networkx.Graph, scipy adjacency). Memoised on the training data content."""
    def compute():
        A = feature_similarity_topk(X, similarity, top_k, min_weight)
        G = nx.Graph()
        G.add_nodes_from(range(A.shape[0]))
        coo = sparse.triu(A, k=1).tocoo()
        G.add_weighted_edges_from(zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()))
        return G, A

    key = ("graph", similarity, int(top_k), float(min_weight), array_digest(X))
    return MEMO.get(key, compute)


# ---------------------------------------------------------------- communities
def detect_communities(G, method="louvain", resolution=1.0, seed=0):
    if method == "louvain":
        comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    elif method == "greedy_modularity":
        comms = nx.community.greedy_modularity_communities(G, weight="weight", resolution=resolution)
    else:
        raise ValueError("community must be 'louvain' or 'greedy_modularity'.")
    return [np.array(sorted(c), dtype=np.int64) for c in comms]


def coarsen_communities(communities, A, min_size=3, max_n=None):
    """Merge communities until all have >= min_size features and there are <= max_n.

    The smallest community is merged into the one it is most strongly connected
    to (average-linkage on edge weights). Unconnected leftovers (isolated
    features) join the currently smallest other community.
    """
    comms = [np.asarray(c) for c in communities]
    if len(comms) <= 1:
        return comms
    p = A.shape[0]
    label = np.empty(p, dtype=np.int64)
    for i, c in enumerate(comms):
        label[c] = i
    k = len(comms)
    M = sparse.csr_matrix((np.ones(p), (np.arange(p), label)), shape=(p, k))
    W = np.asarray((M.T @ A @ M).todense(), dtype=float)
    np.fill_diagonal(W, 0.0)
    size = np.array([c.size for c in comms], dtype=float)
    alive = np.ones(k, dtype=bool)
    members = [list(c) for c in comms]

    def n_alive():
        return int(alive.sum())

    while n_alive() > 1:
        idx = np.flatnonzero(alive)
        smallest = idx[np.argmin(size[idx])]
        too_small = size[smallest] < min_size
        too_many = max_n is not None and n_alive() > max_n
        if not (too_small or too_many):
            break
        others = idx[idx != smallest]
        link = W[smallest, others] / (size[smallest] * size[others])
        if link.max() > 0:
            target = others[np.argmax(link)]
        else:
            target = others[np.argmin(size[others])]
        W[target, :] += W[smallest, :]
        W[:, target] += W[:, smallest]
        W[target, target] = 0.0
        W[smallest, :] = 0.0
        W[:, smallest] = 0.0
        size[target] += size[smallest]
        members[target].extend(members[smallest])
        members[smallest] = []
        alive[smallest] = False
    out = [np.array(sorted(members[i]), dtype=np.int64) for i in np.flatnonzero(alive)]
    out.sort(key=lambda c: (-c.size, int(c[0])))
    return out


def allocate_across(communities, A, n_views, seed=0):
    """Deal every community round-robin over n_views (hubs first), keeping sizes balanced."""
    rng = np.random.default_rng(seed)
    degree = np.asarray(A.sum(axis=1)).ravel()
    views = [[] for _ in range(n_views)]
    pointer = int(rng.integers(0, n_views))
    for c in communities:
        order = c[np.argsort(-degree[c], kind="stable")]
        for f in order:
            views[pointer % n_views].append(int(f))
            pointer += 1
    return [np.array(sorted(v), dtype=np.int64) for v in views if v]


def _level_caps(resolutions, max_views, min_per_level=2):
    """Split the total view budget over levels, proportional to resolution."""
    r = np.asarray(resolutions, dtype=float)
    L = len(r)
    if max_views is None:
        return [None] * L
    budget = max(max_views, min_per_level * L)
    raw = budget * r / r.sum()
    caps = np.maximum(np.floor(raw).astype(int), min_per_level)
    while caps.sum() > budget and (caps > min_per_level).any():
        j = int(np.argmax(np.where(caps > min_per_level, caps - raw, -np.inf)))
        caps[j] -= 1
    frac_order = np.argsort(-(raw - np.floor(raw)))
    i = 0
    while caps.sum() < budget:
        caps[frac_order[i % L]] += 1
        i += 1
    return caps.tolist()


# ------------------------------------------------------------------ generators
class GraphMultiResViews(ViewGenerator):
    """Multi-resolution graph views; one resolution gives plain community views."""

    supervised = False
    strategy_name = "graph_multires"

    def __init__(self, similarity="spearman", top_k=10, min_weight=0.1, community="louvain",
                 resolutions=(0.5, 1.0, 1.5, 2.0), allocation="within", min_view_features=3,
                 max_views=12, random_state=None):
        self.similarity = similarity
        self.top_k = top_k
        self.min_weight = min_weight
        self.community = community
        self.resolutions = resolutions
        self.allocation = allocation
        self.min_view_features = min_view_features
        self.max_views = max_views
        self.random_state = random_state

    def fit(self, X, y=None, groups=None, feature_names=None):
        if self.allocation not in ("within", "across"):
            raise ValueError("allocation must be 'within' or 'across'.")
        resolutions = [float(r) for r in np.atleast_1d(self.resolutions)]
        if not resolutions or min(resolutions) <= 0:
            raise ValueError("resolutions must be positive numbers.")
        seed = as_seed(self.random_state)
        G, A = build_feature_graph(X, self.similarity, self.top_k, self.min_weight)
        self.graph_ = G
        self.adjacency_ = A
        self.n_edges_ = G.number_of_edges()
        caps = _level_caps(resolutions, self.max_views)

        self.communities_ = {}
        self.level_stats_ = []
        views, seen = [], set()
        for li, (res, cap) in enumerate(zip(resolutions, caps)):
            raw = detect_communities(G, self.community, res, seed + li)
            comms = coarsen_communities(raw, A, self.min_view_features, cap)
            self.communities_[res] = comms
            try:
                mod = float(nx.community.modularity(G, [set(c.tolist()) for c in comms], weight="weight"))
            except Exception:
                mod = float("nan")
            self.level_stats_.append({
                "resolution": res, "n_louvain": len(raw), "n_views": len(comms),
                "modularity": mod, "cap": cap})
            if self.allocation == "within":
                parts = comms
            else:
                parts = allocate_across(comms, A, n_views=len(comms), seed=seed + li)
            for vi, feats in enumerate(parts):
                key = feats.tobytes()
                if key in seen:           # identical view already produced at another level
                    continue
                seen.add(key)
                views.append(View(
                    f"r{res:g}_{self.allocation[0]}{vi}", feats, self.strategy_name_full,
                    level=f"r{res:g}", meta={"resolution": res, "allocation": self.allocation}))
        self.views_ = views
        return self

    @property
    def strategy_name_full(self):
        base = "graph_multires" if len(np.atleast_1d(self.resolutions)) > 1 else "graph_community"
        return f"{base}_{self.allocation}"


class GraphCommunityViews(GraphMultiResViews):
    """Single-resolution community views."""

    strategy_name = "graph_community"

    def __init__(self, similarity="spearman", top_k=10, min_weight=0.1, community="louvain",
                 resolution=1.0, allocation="within", min_view_features=3, max_views=8,
                 random_state=None):
        self.resolution = resolution
        super().__init__(similarity=similarity, top_k=top_k, min_weight=min_weight,
                         community=community, resolutions=(resolution,), allocation=allocation,
                         min_view_features=min_view_features, max_views=max_views,
                         random_state=random_state)

    def fit(self, X, y=None, groups=None, feature_names=None):
        self.resolutions = (self.resolution,)
        return super().fit(X, y, groups, feature_names)
