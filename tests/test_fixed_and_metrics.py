import numpy as np
import pandas as pd
import pytest

from mvfeature import MultiViewClassifier
from mvfeature.benchmarks.run import group_index, score


def test_fixed_views_by_name_with_duplicate_alias(toy):
    Xtr, ytr, _, Xte, _ = toy
    cols = [f"f{j}" for j in range(Xtr.shape[1])]
    df = pd.DataFrame(Xtr, columns=cols)
    df["twin_of_f0"] = df["f0"]                     # exact duplicate: dropped in preprocessing
    views = {"a": ["f0", "f1", "f2"], "b": ["twin_of_f0", "f3"], "c": cols[10:30]}
    clf = MultiViewClassifier(fs_method="fixed", view_params={"views": views}, tree_budget=90,
                              min_trees_per_view=10, random_state=0).fit(df, ytr)
    assert [v.name for v in clf.views_] == ["a", "b", "c"]
    used = {v.name: set(clf.feature_names_used_[v.features]) for v in clf.views_}
    assert used["a"] == {"f0", "f1", "f2"}
    assert used["b"] == {"f0", "f3"}                 # the duplicate resolves to its kept twin
    assert clf.views_[1].meta["n_missing"] == 0
    te = pd.DataFrame(Xte, columns=cols).assign(twin_of_f0=0.0)
    assert clf.predict_proba(te).shape == (len(Xte), 2)
    with pytest.raises(ValueError, match="no usable feature"):
        MultiViewClassifier(fs_method="fixed", view_params={"views": {"x": ["nope"]}}).fit(df, ytr)


def test_group_metrics_by_hand():
    #        group g1 (2 pos of 4)        group g2 (1 pos of 3)    g3: one class only -> ignored
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0])
    p = np.array([.9, .8, .7, .1, .6, .5, .4, .3, .2])
    g = np.array(["g1"] * 4 + ["g2"] * 3 + ["g3"] * 2)
    rows = group_index(y, g)
    assert len(rows) == 2
    import mvfeature.benchmarks.run as run
    old = run.MIN_EVAL_GROUPS
    run.MIN_EVAL_GROUPS = 2
    try:
        s = score(y, p, rows)
    finally:
        run.MIN_EVAL_GROUPS = old
    ap_g1 = (1 / 1 + 2 / 3) / 2                      # hits at ranks 1 and 3
    ap_g2 = 1 / 2                                    # hit at rank 2
    assert np.isclose(s["group_average_precision"], (ap_g1 + ap_g2) / 2)
    # top-1 of g1 is a positive: precision 1, recall 1/2 -> F1 = 2/3 ; g2 top-1 is negative -> 0
    assert np.isclose(s["group_f1_top1"], (2 / 3 + 0) / 2)
    assert np.isclose(s["group_roc_auc"], (0.75 + 0.5) / 2)
    assert s["n_eval_groups"] == 2 and 0 <= s["roc_auc"] <= 1
    few = score(y, p, rows)                           # default threshold: too few groups -> NaN
    assert np.isnan(few["group_average_precision"])
