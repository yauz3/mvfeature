"""V0.2: RG-MGFP, fold-internal OOF, view alignment, exact budget, fusion, bootstrap."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from mvfeature import MultiViewClassifier, RelevanceGraphViews, consensus_relevance
from mvfeature.core.classifier import align_views
from mvfeature.fusion.late import Scorer, fuse, optimize_weights, rank_weights
from mvfeature.metrics import average_precision, group_average_precision, group_rows
from mvfeature.views.base import View, ViewGenerator


@pytest.fixture(scope="module")
def signal_blocks():
    """6 correlated blocks of 8 features; blocks 0-2 carry signal; plus 40 noise features."""
    rng = np.random.default_rng(3)
    n = 400
    lat = rng.normal(size=(n, 6))
    X = np.hstack([lat[:, [b]] + 0.4 * rng.normal(size=(n, 8)) for b in range(6)]
                  + [rng.normal(size=(n, 40))])
    y = (lat[:, 0] + lat[:, 1] + lat[:, 2] + 0.7 * rng.normal(size=n) > 0).astype(int)
    block = np.r_[np.repeat(np.arange(6), 8), np.full(40, -1)]
    groups = np.repeat(np.arange(80), 5)
    return X, y, block, groups


def test_relevance_ranks_signal_blocks_first(signal_blocks):
    X, y, block, _ = signal_blocks
    rel = consensus_relevance(X, y, random_state=0)
    top = np.argsort(-rel)[:24]
    assert np.mean(np.isin(block[top], [0, 1, 2])) > 0.8
    assert rel.min() > 0 and rel.max() <= 1


def test_rg_pool_sizes_and_controls(signal_blocks):
    X, y, block, _ = signal_blocks
    kw = dict(candidate_features=30, n_views=3, top_k=5, random_state=0)
    bal = RelevanceGraphViews(allocation="balanced_relevance", **kw).fit(X, y)
    rnd = RelevanceGraphViews(allocation="random", **kw).fit(X, y)
    single = RelevanceGraphViews(allocation="single", **kw).fit(X, y)
    assert sorted(v.size for v in bal.views_) == sorted(v.size for v in rnd.views_) == [10, 10, 10]
    pool = set(bal.candidate_idx_)
    for gen in (bal, rnd):
        feats = np.concatenate([v.features for v in gen.views_])
        assert len(feats) == len(set(feats)) == 30 and set(feats) == pool   # same pool, partition
    assert set(single.views_[0].features) == pool
    # balanced: every view gets features from every signal block present in the pool
    for v in bal.views_:
        assert len(set(block[v.features]) & {0, 1, 2}) == 3


def test_rg_within_and_overlap(signal_blocks):
    X, y, block, _ = signal_blocks
    within = RelevanceGraphViews(allocation="within", candidate_features=24, n_views=3, top_k=5,
                                 random_state=0).fit(X, y)
    purity = [np.bincount(block[v.features] + 1).max() / v.size for v in within.views_]
    assert np.mean(purity) > 0.8                      # within keeps a block together
    ov = RelevanceGraphViews(allocation="balanced_relevance", candidate_features=24, n_views=3,
                             overlap_top=2, random_state=0).fit(X, y)
    top2 = set(np.argsort(-ov.relevance_)[:2])
    assert all(top2 <= set(v.features) for v in ov.views_)


def test_exact_tree_budget(signal_blocks):
    X, y, *_ = signal_blocks
    for kw in (dict(fs_method="graph_multires"), dict(fs_method="rg_mgfp")):
        clf = MultiViewClassifier(tree_budget=101, random_state=0, **kw).fit(X, y)
        assert clf.total_trees_ == 101
    old = MultiViewClassifier(fs_method="graph_multires", tree_budget=100, tree_budget_mode="min",
                              min_trees_per_view=50, random_state=0).fit(X, y)
    assert old.total_trees_ == 50 * len(old.views_)
    with pytest.raises(ValueError, match="tree_budget"):
        MultiViewClassifier(fs_method="graph_multires", tree_budget=2, random_state=0).fit(X, y)


def test_unsupervised_views_are_refit_inside_folds(signal_blocks):
    X, y, _, groups = signal_blocks
    clf = MultiViewClassifier(fs_method="graph_multires", compute_oof=True, tree_budget=60,
                              random_state=0).fit(X, y, groups=groups)
    assert clf.cross_fitted_ and clf.oof_status_ == "ok"
    assert 0 < clf.oof_alignment_["mean_jaccard"] <= 1
    assert clf.scoring_ == "group_average_precision"


class Flaky(ViewGenerator):
    """Supervised generator whose view count depends on the number of rows."""
    supervised = True

    def __init__(self, big=200):
        self.big = big

    def fit(self, X, y=None, groups=None, feature_names=None):
        k = 3 if X.shape[0] >= self.big else 2
        self.views_ = [View(f"v{i}", np.arange(i * 5, i * 5 + 5), "flaky") for i in range(k)]
        return self


def test_supervised_view_mismatch_disables_oof(signal_blocks):
    X, y, *_ = signal_blocks
    with pytest.warns(UserWarning, match="could not be matched"):
        clf = MultiViewClassifier(fs_method=Flaky(big=300), fusion="weighted_logloss",
                                  tree_budget=30, random_state=0).fit(X, y)
    assert clf.oof_status_ == "invalid_alignment" and clf.fusion_ == "mean"


def test_align_views():
    a = [View("x", [0, 1, 2], "s"), View("y", [3, 4, 5], "s")]
    b = [View("p", [3, 4, 6], "s"), View("q", [0, 1, 2], "s")]
    mapping, jac = align_views(a, b)
    assert mapping == [1, 0] and 0.5 < jac < 1
    same_names = [View("y", [9], "s"), View("x", [8], "s")]
    assert align_views(a, same_names)[0] == [1, 0]


def test_fast_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        s = np.round(rng.random(200), 1)                   # many ties
        assert np.isclose(average_precision(y, s), average_precision_score(y, s))
    g = np.repeat(np.arange(20), 10)
    rows = group_rows(y, g)
    ref = np.mean([average_precision_score(y[r], s[r]) for r in rows])
    assert np.isclose(group_average_precision(y, s, rows), ref)


def test_fusion_schemes():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    good = np.clip(0.5 + (y - 0.5) * 0.5 + 0.15 * rng.normal(size=500), 0.01, 0.99)
    ok = np.clip(0.5 + (y - 0.5) * 0.2 + 0.2 * rng.normal(size=500), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, 500)
    oof = np.stack([np.column_stack([1 - p, p]) for p in (good, ok, noise)])
    u = np.full(3, 1 / 3)
    w0 = optimize_weights(oof, y)
    w_reg = optimize_weights(oof, y, lam=5.0)
    assert np.sum((w_reg - u) ** 2) < np.sum((w0 - u) ** 2)   # shrinkage towards equal weights
    scorer = Scorer(y, "average_precision")
    wr = rank_weights(oof, scorer, seed=0)
    assert np.isclose(wr.sum(), 1) and wr[0] > wr[2]
    assert scorer(fuse(oof, wr)) >= scorer(fuse(oof, u)) - 1e-12


def test_cluster_bootstrap_detects_a_real_difference(tmp_path):
    from mvfeature.benchmarks.stats import _load_runs, cluster_bootstrap
    rng = np.random.default_rng(0)
    g = np.repeat([f"p{i}" for i in range(30)], 20)
    y = np.zeros(600, int)
    y[::10] = 1
    for run in range(3):
        noise = rng.normal(size=600)
        np.savez(tmp_path / f"toy_run{run}.npz", y_true=y, groups=g,
                 A=y * 1.5 + noise, B=y * 0.3 + noise)
    runs = _load_runs(tmp_path, "toy")
    for metric in ("group_average_precision", "average_precision"):
        r = cluster_bootstrap(runs, "A", "B", metric, n_boot=300, seed=0)
        assert r["boot_ci_low"] > 0 and r["boot_units"] == 30 and r["boot_p_le0"] < 0.01
