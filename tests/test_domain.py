import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score

from mvfeature import DomainViewClassifier, families_by_prefix, families_by_regex


def _data():
    X, y = make_classification(300, 30, n_informative=8, random_state=0)
    cols = [f"pocket_{i}" for i in range(10)] + [f"seq_{i}" for i in range(10)] + [f"net_{i}" for i in range(10)]
    return pd.DataFrame(X, columns=cols), y


def test_domain_view_classifier():
    X, y = _data()
    fam = families_by_prefix(X.columns, {"pocket": "pocket_", "seq": "seq_", "net": "net_"})
    assert set(fam) == {"pocket", "seq", "net"} and len(fam["seq"]) == 10
    clf = DomainViewClassifier(fam, estimator="rf", tree_budget=100, random_state=0).fit(X, y)
    assert [v.name for v in clf.views_] == ["pocket", "seq", "net", "selected_union", "global"]
    assert clf.predict_proba(X).shape == (300, 2)
    c2 = clone(clf).set_params(anchors=False)
    assert len(c2.fit(X, y).views_) == 3
    s = cross_val_score(DomainViewClassifier(fam, estimator="rf", tree_budget=60, random_state=0), X, y, cv=3)
    assert len(s) == 3
    sh = DomainViewClassifier(fam, estimator="rf", shuffle=True, tree_budget=60, random_state=0).fit(X, y)
    assert sh.views_[0].name == "pocket_shuf"


def test_families_by_regex():
    fam = families_by_regex(["ecfp4_1", "maccs_2", "x"], {"ecfp": r"^ecfp", "maccs": r"^maccs"}, other="other")
    assert fam == {"ecfp": ["ecfp4_1"], "maccs": ["maccs_2"], "other": ["x"]}
