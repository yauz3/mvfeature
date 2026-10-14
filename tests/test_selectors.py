import numpy as np
import pytest

from mvfeature import SelectorViews, boruta_select, run_selector


@pytest.fixture(scope="module")
def easy():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 40))
    y = (X[:, 0] + X[:, 1] - X[:, 2] + 0.3 * rng.normal(size=n) > 0).astype(int)
    X[:, 3] = X[:, 0] + 0.01 * rng.normal(size=n)       # near-duplicate of an informative feature
    return X, y


def test_boruta_confirms_signal_and_rejects_noise(easy):
    X, y = easy
    res = boruta_select(X, y, random_state=0)
    assert {0, 1, 2} <= set(res.selected)
    assert len(res.selected) <= 8                        # the 36 noise columns are not confirmed
    assert res.info["n_rejected"] >= 25


@pytest.mark.parametrize("name", ["rf", "et", "anova", "mrmr", "mutual_info"])
def test_selectors_rank_signal_first(easy, name):
    X, y = easy
    res = run_selector(name, X, y, n_select=6, random_state=0)
    assert len(res.selected) == 6 and len(res.ranking) == X.shape[1]
    assert len({0, 1, 2} & set(res.selected)) >= 2


def test_mrmr_penalises_redundancy(easy):
    X, y = easy
    res = run_selector("mrmr", X, y, n_select=3, random_state=0)
    assert not {0, 3} <= set(res.selected)               # the duplicate pair is not taken together
    anova = run_selector("anova", X, y, n_select=3, random_state=0)
    assert {0, 3} <= set(anova.selected)                 # a pure relevance filter takes both


def test_selector_views_modes(easy):
    X, y = easy
    multi = SelectorViews(selectors=("rf", "anova", "mrmr"), mode="multimodel", n_select=5,
                          random_state=0).fit(X, y)
    assert [v.name for v in multi.views_] == ["rf", "anova", "mrmr"]
    union = SelectorViews(selectors=("rf", "anova", "mrmr"), mode="ensemble", n_select=5,
                          random_state=0).fit(X, y)
    inter = SelectorViews(selectors=("rf", "anova", "mrmr"), mode="ensemble", n_select=5,
                          selection_rule="intersection", random_state=0).fit(X, y)
    assert len(union.views_) == 1 and union.views_[0].size >= inter.views_[0].size >= 1
    assert set(inter.views_[0].features) <= set(union.views_[0].features)
