"""Known leakage traps (roadmap Gate A)."""
import numpy as np
from sklearn.metrics import roc_auc_score

from mvfeature import MultiViewClassifier
from mvfeature.benchmarks.datasets import BenchmarkDataset


def _noise(n=160, p=400, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, p)), rng.integers(0, 2, size=n)


def test_cross_fitting_removes_selection_bias_from_oof():
    """Pure noise: selecting features on all rows and then cross-validating looks predictive.
    Re-selecting inside each inner fold (the default) does not."""
    X, y = _noise()
    kw = dict(fs_method="selector_multimodel", feature_selection_methods=["anova", "rf"],
              fusion="weighted_mean", tree_budget=100, min_trees_per_view=25, random_state=0)
    leaky = MultiViewClassifier(cross_fit_views=False, **kw).fit(X, y)
    clean = MultiViewClassifier(cross_fit_views=True, **kw).fit(X, y)
    auc_leaky = roc_auc_score(y, leaky.oof_proba_.mean(axis=0)[:, 1])
    auc_clean = roc_auc_score(y, clean.oof_proba_.mean(axis=0)[:, 1])
    assert clean.cross_fitted_ and not leaky.cross_fitted_
    assert auc_leaky > 0.70          # optimistic: the selector already saw the held-out rows
    assert auc_clean < 0.62          # honest: chance level
    assert auc_leaky - auc_clean > 0.12


def test_unsupervised_views_do_not_depend_on_labels():
    X, y = _noise(seed=1)
    a = MultiViewClassifier(fs_method="graph_multires", tree_budget=60, min_trees_per_view=5,
                            random_state=0).fit(X, y)
    b = MultiViewClassifier(fs_method="graph_multires", tree_budget=60, min_trees_per_view=5,
                            random_state=0).fit(X, 1 - y)
    assert all(np.array_equal(u.features, v.features) for u, v in zip(a.views_, b.views_))


def test_preprocessing_statistics_come_from_training_rows_only():
    X, y = _noise(seed=2)
    X[:5, 0] = np.nan
    clf = MultiViewClassifier(fs_method="global", tree_budget=20, random_state=0).fit(X, y)
    median_train = np.nanmedian(X[:, 0])
    Xnew = X.copy() + 100.0                              # shifted "test" data
    Xnew[0, 0] = np.nan
    filled = clf.preprocessor_.transform(Xnew)
    assert np.isclose(filled[0, 0], median_train, atol=1e-5)


def test_split_keeps_groups_apart_and_test_fixed():
    rng = np.random.default_rng(0)
    n = 300
    groups = np.repeat(np.arange(60), 5).astype(str)
    is_test = np.repeat(np.arange(60) >= 45, 5)
    y = rng.integers(0, 2, size=n)
    ds = BenchmarkDataset("toy", rng.normal(size=(n, 4)).astype(np.float32), y, groups, is_test,
                          ["a", "b", "c", "d"],
                          split_params=dict(train_group_frac=0.8, neg_pos_ratio=1,
                                            undersample_per_group=True))
    tr0, te0 = ds.make_split(0)
    tr1, te1 = ds.make_split(1)
    assert np.array_equal(te0, te1) and np.array_equal(te0, np.flatnonzero(is_test))
    assert not set(groups[tr0]) & set(groups[te0])
    assert not np.array_equal(tr0, tr1)
    assert np.array_equal(tr0, ds.make_split(0)[0])
    for g in np.unique(groups[tr0]):                     # per-group 1:1 undersampling
        rows = tr0[groups[tr0] == g]
        assert (y[rows] == 0).sum() <= (y[rows] == 1).sum()
