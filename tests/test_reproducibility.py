import numpy as np
import pytest

from mvfeature import MultiViewClassifier


@pytest.mark.parametrize("kw", [
    dict(fs_method="graph_multires", fusion="weighted_mean"),
    dict(fs_method="selector_multimodel", feature_selection_methods=["rf", "boruta", "mrmr"]),
    dict(fs_method="random_matched"),
], ids=["graph", "selectors", "random"])
def test_same_seed_same_result(toy, kw):
    Xtr, ytr, gtr, Xte, _ = toy
    args = dict(tree_budget=100, min_trees_per_view=10, **kw)
    a = MultiViewClassifier(random_state=7, **args).fit(Xtr, ytr, groups=gtr)
    b = MultiViewClassifier(random_state=7, **args).fit(Xtr, ytr, groups=gtr)
    c = MultiViewClassifier(random_state=8, **args).fit(Xtr, ytr, groups=gtr)
    assert all(np.array_equal(u.features, v.features) for u, v in zip(a.views_, b.views_))
    assert np.allclose(a.predict_proba(Xte), b.predict_proba(Xte))
    assert not np.allclose(a.predict_proba(Xte), c.predict_proba(Xte))


def test_memo_does_not_change_results(toy):
    from mvfeature._utils import MEMO
    Xtr, ytr, gtr, Xte, _ = toy
    args = dict(fs_method="graph_multires", tree_budget=100, min_trees_per_view=10, random_state=1)
    MEMO.clear()
    warm = MultiViewClassifier(**args).fit(Xtr, ytr).predict_proba(Xte)
    again = MultiViewClassifier(**args).fit(Xtr, ytr).predict_proba(Xte)      # served from memo
    MEMO.enabled = False
    try:
        cold = MultiViewClassifier(**args).fit(Xtr, ytr).predict_proba(Xte)
    finally:
        MEMO.enabled = True
    assert np.allclose(warm, again) and np.allclose(warm, cold)
