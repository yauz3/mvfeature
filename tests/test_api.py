import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mvfeature import IMPLEMENTED, MultiViewClassifier, resolve_fs_method

CASES = [
    dict(fs_method="global"),
    dict(fs_method="selector_ensemble", feature_selection_methods=["rf", "anova", "mrmr"]),
    dict(fs_method="selector_multimodel", feature_selection_methods=["rf", "anova"],
         fusion="weighted_mean"),
    dict(fs_method="graph_community"),
    dict(fs_method="graph_multires", fusion="weighted_mean", view_pruning=True),
    dict(fs_method="graph_multires", view_params={"allocation": "across"}, include_global=True),
    dict(fs_method="random_matched"),
]


@pytest.mark.parametrize("kw", CASES, ids=lambda k: f"{k['fs_method']}-{k.get('fusion', 'auto')}")
def test_fit_predict(toy, kw):
    Xtr, ytr, gtr, Xte, yte = toy
    clf = MultiViewClassifier(tree_budget=120, min_trees_per_view=20, random_state=0, **kw)
    clf.fit(Xtr, ytr, groups=gtr)
    proba = clf.predict_proba(Xte)
    assert proba.shape == (len(Xte), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert roc_auc_score(yte, proba[:, 1]) > 0.7
    assert set(clf.predict(Xte)) <= {0, 1}
    assert np.isclose(clf.view_weights_.sum(), 1.0) and (clf.view_weights_ >= 0).all()
    summary = clf.view_summary()
    assert len(summary) == len(clf.views_) and {"view", "n_features", "weight"} <= set(summary)
    imp = clf.feature_importances_
    assert imp.shape == (Xtr.shape[1],) and np.isclose(imp.sum(), 1.0)
    assert len(clf.feature_provenance()) <= Xtr.shape[1]


def test_aliases_and_errors(toy):
    Xtr, ytr, *_ = toy
    assert resolve_fs_method("ensemble") == "selector_ensemble"
    assert resolve_fs_method("multimodel") == "selector_multimodel"
    assert resolve_fs_method("networkx") == "graph_community"
    assert resolve_fs_method("graph_hierarchical") == "graph_multires"
    assert set(IMPLEMENTED) >= {"graph_multires", "random_matched"}
    with pytest.raises(ValueError, match="anova"):
        MultiViewClassifier(fs_method="ensemble", feature_selection_methods=["rf", "anovo"]).fit(Xtr, ytr)
    with pytest.raises(NotImplementedError, match="V0.5"):
        MultiViewClassifier(fs_method="radviz").fit(Xtr, ytr)
    with pytest.raises(NotImplementedError):
        MultiViewClassifier(fs_method="pca").fit(Xtr, ytr)
    with pytest.raises(ValueError, match="graph_multires"):
        MultiViewClassifier(fs_method="grahp_multires").fit(Xtr, ytr)
    with pytest.raises(ValueError, match="view_params"):
        MultiViewClassifier(fs_method="graph_multires", view_params={"nope": 1}).fit(Xtr, ytr)
    with pytest.raises(ValueError, match="feature_selection_methods"):
        MultiViewClassifier(fs_method="graph_multires", feature_selection_methods=["rf"]).fit(Xtr, ytr)
    with pytest.raises(ValueError, match="fusion"):
        MultiViewClassifier(fusion="voting").fit(Xtr, ytr)


def test_sklearn_contract(toy):
    Xtr, ytr, *_ = toy
    clf = MultiViewClassifier(fs_method="graph_community", tree_budget=80, min_trees_per_view=10)
    c2 = clone(clf).set_params(random_state=3)
    assert c2.get_params()["fs_method"] == "graph_community" and c2.random_state == 3
    est = MultiViewClassifier(fs_method="graph_community", estimator=LogisticRegression(max_iter=500),
                              random_state=0).fit(Xtr, ytr)
    assert est.total_trees_ is None and est.predict_proba(Xtr).shape == (len(Xtr), 2)


def test_dataframe_input_and_dirty_columns(toy):
    Xtr, ytr, _, Xte, _ = toy
    cols = [f"f{j}" for j in range(Xtr.shape[1])]
    df = pd.DataFrame(Xtr, columns=cols)
    df.iloc[:7, 2] = np.nan
    df.iloc[3, 5] = np.inf
    df["constant"] = 1.0
    df["dup"] = df["f0"]
    df["name"] = "x"                                   # non-numeric: ignored
    clf = MultiViewClassifier(fs_method="graph_community", tree_budget=80, min_trees_per_view=10,
                              random_state=0).fit(df, ytr)
    used = set(clf.feature_names_used_)
    assert "constant" not in used and "dup" not in used and "name" not in used and "f2" in used
    te = pd.DataFrame(Xte, columns=cols).assign(constant=1.0, dup=0.0, name="y")
    assert clf.predict_proba(te).shape == (len(Xte), 2)
    with pytest.raises(ValueError, match="missing"):
        clf.predict_proba(te.drop(columns=["f1"]))
    names = clf.selected_features_
    assert len(names) and all(isinstance(n, str) for n in names)


def test_multiclass(toy):
    Xtr, ytr, *_ = toy
    y3 = (ytr + (Xtr[:, 0] > 0)).astype(int)            # 3 classes
    clf = MultiViewClassifier(fs_method="graph_community", fusion="weighted_mean", tree_budget=80,
                              min_trees_per_view=10, random_state=0).fit(Xtr, y3)
    p = clf.predict_proba(Xtr)
    assert p.shape[1] == 3 and np.allclose(p.sum(axis=1), 1.0)


def test_tree_budget_is_matched(toy):
    Xtr, ytr, *_ = toy
    one = MultiViewClassifier(fs_method="global", tree_budget=400, random_state=0).fit(Xtr, ytr)
    many = MultiViewClassifier(fs_method="graph_community", tree_budget=400, min_trees_per_view=10,
                               random_state=0).fit(Xtr, ytr)
    assert one.total_trees_ == 400
    assert abs(many.total_trees_ - 400) <= len(many.views_)
