"""0.4.3: SPFP / round-robin baselines and the dataset-level (paper) tables."""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from mvfeature import MultiViewClassifier
from mvfeature.benchmarks.paper import build, contrast, grouping_effect_table, problem_scores
from mvfeature.views.spfp import RoundRobinViews, SPFPViews


def test_spfp_and_round_robin():
    X, y = make_classification(300, 80, n_informative=8, random_state=0)
    s = SPFPViews(n_views=4, candidate_features=40, random_state=0).fit(X, y)
    assert len(s.views_) == 4 and all(v.size == 4 for v in s.views_)
    r = RoundRobinViews(n_views=4, candidate_features=40, random_state=0).fit(X, y)
    assert sorted(np.concatenate([v.features for v in r.views_]).tolist()) == sorted(np.argsort(-r.relevance_)[:40].tolist())
    c = MultiViewClassifier(fs_method="spfp", view_params={"candidate_features": 40}, fusion="score_weighted",
                            tree_budget=60, random_state=0, n_jobs=1).fit(X, y)
    assert c.predict_proba(X).shape == (300, 2)


def test_paper_tables():
    rows = []
    rng = np.random.default_rng(0)
    ids = (("family_views@rf[mean]", 0.62), ("family_views_shuffled@rf[mean]", 0.55), ("full_tuned@rf", 0.58),
           ("full_tuned@cat", 0.615), ("spfp@rf[mean]", 0.56), ("pool_auto@rf", 0.57), ("full@rf", 0.56))
    for p in ["a", "b", "c", "d", "e", "f", "allosite_test1", "allosite_test2", "mfeat"]:
        for run in range(2):
            for m, mu in ids:
                rows.append({"dataset": p, "run": run, "method_id": m, "average_precision": mu + rng.normal(0, .01),
                             "group_average_precision": np.nan})
    S = problem_scores(pd.DataFrame(rows))
    assert "allosite" in S.index and "mfeat" not in S.index and len(S) == 7
    r = contrast(S, "family_views@rf[mean]", "family_views_shuffled@rf[mean]")
    assert r["wins"] == 7
    C = build(S)
    assert {"domain views vs matched random (naive mean)", "domain views vs SPFP (literature FSP)",
            "domain views (naive mean) vs tuned CAT"} <= set(C["contrast"])
    assert "p_tost" in C and len(grouping_effect_table(S))
