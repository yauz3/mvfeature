import numpy as np
from sklearn.metrics import adjusted_rand_score

from mvfeature import GraphCommunityViews, GraphMultiResViews, RandomMatchedViews, build_feature_graph
from mvfeature.views.graph import _level_caps, coarsen_communities


def test_graph_recovers_planted_blocks(blocks):
    X, _, truth = blocks
    gen = GraphCommunityViews(top_k=6, min_weight=0.3, max_views=8, random_state=0).fit(X)
    label = np.full(X.shape[1], -1)
    for i, v in enumerate(gen.views_):
        label[v.features] = i
    assert (label >= 0).all()                                   # every feature is in a view
    assert adjusted_rand_score(truth, label[:40]) > 0.95        # the 4 correlated blocks are found


def test_within_is_partition_and_across_is_balanced(blocks):
    X, _, truth = blocks
    p = X.shape[1]
    within = GraphMultiResViews(resolutions=(0.5, 1.0, 2.0), allocation="within", random_state=0).fit(X)
    across = GraphMultiResViews(resolutions=(0.5, 1.0, 2.0), allocation="across", random_state=0).fit(X)
    for gen in (within, across):
        for level in {v.level for v in gen.views_}:
            feats = np.concatenate([v.features for v in gen.views_ if v.level == level])
            assert len(feats) == len(set(feats)) <= p           # disjoint inside a level
    assert len(within.views_) <= 12 and len(within.level_stats_) == 3
    for level in {v.level for v in across.views_}:
        sizes = [v.size for v in across.views_ if v.level == level]
        assert max(sizes) - min(sizes) <= 1                     # round-robin keeps sizes equal
    # across spreads a correlated block over the views instead of keeping it together
    lvl = across.views_[0].level
    spread = [len(set(truth[np.intersect1d(v.features, np.arange(40))]))
              for v in across.views_ if v.level == lvl and v.size >= 4]
    assert np.mean(spread) >= 3


def test_matched_random_copies_structure(blocks):
    X, *_ = blocks
    ref = GraphMultiResViews(random_state=0).fit(X)
    rnd = RandomMatchedViews(template=ref.view_template(), random_state=0).fit(X)
    assert sorted(ref.view_template()) == sorted(rnd.view_template())
    same = sum(np.array_equal(a.features, b.features) for a, b in zip(ref.views_, rnd.views_))
    assert same < len(ref.views_)
    by_ref = RandomMatchedViews(reference=GraphMultiResViews(random_state=0), random_state=1).fit(X)
    assert sorted(by_ref.view_template()) == sorted(ref.view_template())


def test_graph_is_sparse_and_symmetric(blocks):
    X, *_ = blocks
    G, A = build_feature_graph(X, top_k=5, min_weight=0.2)
    assert G.number_of_nodes() == X.shape[1]
    assert (abs(A - A.T)).max() < 1e-6 and A.diagonal().sum() == 0
    assert A.nnz <= 2 * 5 * X.shape[1]
    assert A.max() <= 1.0 + 1e-5


def test_coarsening_and_caps(blocks):
    X, *_ = blocks
    _, A = build_feature_graph(X, top_k=6, min_weight=0.3)
    singles = [np.array([j]) for j in range(X.shape[1])]
    merged = coarsen_communities(singles, A, min_size=3, max_n=5)
    assert len(merged) <= 5 and min(len(c) for c in merged) >= 3
    assert sorted(np.concatenate(merged)) == list(range(X.shape[1]))
    caps = _level_caps([0.5, 1.0, 1.5, 2.0], 12)
    assert sum(caps) == 12 and min(caps) >= 2 and caps == sorted(caps)
