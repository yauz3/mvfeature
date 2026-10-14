"""V0.4: meta level (stacking / score weights / anchor_cv / select), base-learner lists,
holdout weights, consensus communities, shuffled controls, partition stability."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from mvfeature import MultiViewClassifier
from mvfeature.benchmarks.methods import PROFILES, comparison_pairs, fit_method, valid_learner
from mvfeature.core.classifier import parse_learners, partition_agreement
from mvfeature.fusion.meta import meta_features
from mvfeature.views.base import View
from mvfeature.views.fixed import FixedViews
from mvfeature.views.relevance_graph import RelevanceGraphViews

RG = {"candidate_features": 40, "n_views": 4, "candidate_selection": "anova"}


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=400, n_features=100, n_informative=12, n_redundant=10,
                               weights=[0.7, 0.3], random_state=2)
    return X, y, np.repeat(np.arange(80), 5)


@pytest.mark.parametrize("meta", ["lr", "rf", "et", "hgb"])
def test_stacking_meta_learners(data, meta):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, include_global="both", fusion="stacking",
                              meta_estimator=meta, tree_budget=120, random_state=0, n_jobs=1).fit(X, y, groups=g)
    assert clf.fusion_ == f"stacking_{meta}"
    p = clf.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert np.isfinite(clf.meta_cv_scores_[f"stacking_{meta}"])


def test_all_fusions_and_select(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, include_global="both", fusion="select",
                              meta_estimator="lr+rf+et", tree_budget=120, random_state=0, n_jobs=1
                              ).fit(X, y, groups=g)
    for k in ("mean", "anchor", "anchor_cv", "score_weighted", "regularized_weighted", "weighted_logloss",
              "weighted_rank", "pruned_mean", "stacking_lr", "stacking_rf", "stacking_et", "select"):
        assert k in clf.fusions_available_
    assert clf.selected_fusion_ in clf.meta_cv_scores_
    best = max((k for k in clf.meta_cv_scores_ if k in ("mean", "anchor", "anchor_cv", "score_weighted",
                                                          "regularized_weighted") or k.startswith("stacking_")),
               key=lambda k: clf.meta_cv_scores_[k])
    assert clf.selected_fusion_ == best
    assert np.allclose(clf.predict_proba(X), clf.predict_proba(X, fusion=clf.selected_fusion_))
    fs = clf.fusion_summary()
    assert fs["selected"].sum() == 1 and fs["meta_cv_score"].notna().all()
    a = clf.fusion_info_["anchor_cv"]["anchor_weight"]
    assert a in (0.0, 0.1, 0.25, 0.5)
    # score weights: non-negative, sum to one
    w = clf.fusion_weights_["score_weighted"]
    assert np.all(w >= 0) and np.isclose(w.sum(), 1)


def test_anchor_weight_param(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, include_global="both", fusion="anchor",
                              anchor_weight=0.2, tree_budget=60, random_state=0, n_jobs=1).fit(X, y)
    w = clf.view_weights_
    assert np.isclose(w[-2:].sum(), 0.2) and np.isclose(w.sum(), 1)


def test_learner_list_rf_et(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, include_global="selected_union",
                              estimator="rf+et", fusion="stacking", meta_estimator="same",
                              tree_budget=200, random_state=0, n_jobs=1).fit(X, y, groups=g)
    assert len(clf.views_) == 2 * 5 and clf.view_learners_[:2] == ["rf", "et"]
    assert clf.total_trees_ == 200 and clf.fusion_ == "stacking_rf"
    assert clf.views_[0].name.endswith("@rf") and clf.views_[1].name.endswith("@et")
    assert parse_learners("rf+et") == ["rf", "et"] and parse_learners(["rf", "et+hgb"]) == ["rf", "et", "hgb"]
    lr = LogisticRegression(max_iter=500)
    c2 = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, estimator=["rf", lr], tree_budget=40,
                             random_state=0, n_jobs=1).fit(X, y)
    assert c2.view_learners_[1] == "logisticregression"


def test_holdout_weights(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, include_global="both", fusion="stacking",
                              oof_method="holdout", holdout_size=0.3, tree_budget=80, random_state=0,
                              n_jobs=1).fit(X, y, groups=g)
    n_oof = clf.oof_alignment_["oof_rows"]
    assert 0.2 * len(X) < n_oof < 0.45 * len(X) and len(clf.oof_rows_) == n_oof
    assert clf.predict_proba(X).shape == (len(X), 2)


def test_partition_agreement_and_stability_metrics(data):
    def V(n, f):
        return View(n, np.array(f), "x")
    a = [V("a", [0, 1, 2]), V("b", [3, 4, 5])]
    b = [V("x", [3, 4, 5]), V("y", [0, 1, 2])]                 # same partition, swapped labels
    ari, nmi, n = partition_agreement(a, b)
    assert np.isclose(ari, 1) and np.isclose(nmi, 1) and n == 6
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params=RG, compute_oof=True, tree_budget=60,
                              random_state=0, n_jobs=1).fit(X, y, groups=g)
    assert clf.oof_alignment_["mean_ari"] is not None


def test_consensus_and_shuffled_controls(data):
    X, y, _ = data
    kw = dict(candidate_features=40, candidate_selection="anova", allocation="within", n_views=4,
              consensus_resamples=5, random_state=0)
    cons = RelevanceGraphViews(**kw).fit(X, y)
    shuf = RelevanceGraphViews(shuffle_parts=True, **kw).fit(X, y)
    assert cons.coassignment_.shape == (40, 40) and 0 <= cons.consensus_cohesion_ <= 1
    assert sorted(v.size for v in cons.views_) == sorted(v.size for v in shuf.views_)
    pool = set(cons.candidate_idx_)
    assert set(np.concatenate([v.features for v in shuf.views_])) <= pool
    fx = FixedViews(views={"a": [0, 1, 2, 3], "b": [4, 5, 6]}, shuffle=True, random_state=1).fit(X)
    assert [v.size for v in fx.views_] == [4, 3] and fx.views_[0].name == "a_shuf"


def test_meta_features_shapes():
    P = np.random.default_rng(0).dirichlet([1, 1], size=(3, 7))      # (V=3, n=7, K=2)
    assert meta_features(P).shape == (7, 3)
    P3 = np.random.default_rng(0).dirichlet([1, 1, 1], size=(3, 7))
    assert meta_features(P3, "proba").shape == (7, 9)


def test_benchmark_v04_registry(data):
    X, y, g = data
    assert valid_learner("rf+et") and valid_learner("rf+cat") and not valid_learner("rf+svm")
    assert "rg_consensus_anchor" in PROFILES["v4"] and "family_views_shuffled_anchor" in PROFILES["v4"]
    names = [f"f{i}" for i in range(100)]
    nv = {"family_views": {"a": names[:50], "b": names[50:]}}
    clf, fusions, _ = fit_method("family_views_shuffled_anchor", X, y, g, names, 0, n_jobs=1, tree_budget=60,
                                 named_views=nv, estimator="rf+et")
    assert "select" in fusions and "stacking_et" in fusions
    clf, fusions, info = fit_method("full_tuned", X, y, g, names, 0, n_jobs=1, tree_budget=40, estimator="rf+et")
    assert fusions == [None] and "max_features" in info
    ids = ["rg_balanced_anchor@rf[mean]", "rg_balanced_anchor@rf[select]", "rg_balanced_anchor@rf[stacking_et]",
           "rg_balanced_anchor@rf+et[mean]", "rg_consensus_anchor@rf[mean]", "rg_consensus_shuffled_anchor@rf[mean]",
           "family_views_anchor@rf[select]", "family_views_shuffled_anchor@rf[select]", "full_tuned@rf"]
    P = comparison_pairs(ids)
    assert ("rg_balanced_anchor@rf[stacking_et]", "rg_balanced_anchor@rf[mean]") in P["e5_meta_level"]
    assert ("rg_balanced_anchor@rf+et[mean]", "rg_balanced_anchor@rf[mean]") in P["e6_learner_diversity"]
    assert ("rg_consensus_anchor@rf[mean]", "rg_consensus_shuffled_anchor@rf[mean]") in P["gate_a_vs_pool_random"]
    assert ("family_views_anchor@rf[select]", "family_views_shuffled_anchor@rf[select]") in P["domain_vs_shuffled"]
    assert ("family_views_anchor@rf[select]", "full_tuned@rf") in P["e3_vs_single_model"]


def test_runner_smoke_v04(tmp_path, monkeypatch):
    from mvfeature.benchmarks import run as runmod
    from mvfeature.benchmarks.datasets import BenchmarkDataset
    X, y = make_classification(n_samples=300, n_features=60, n_informative=8, weights=[0.75, 0.25],
                               random_state=3)
    groups = np.repeat(np.arange(60), 5).astype(str)
    is_test = np.isin(np.arange(300) // 5, np.arange(40, 60))
    names = [f"a_{i}" for i in range(30)] + [f"b_{i}" for i in range(30)]
    ds = BenchmarkDataset(name="synth", X=X.astype(np.float32), y=y, groups=groups, is_test=is_test,
                          feature_names=names, named_views={"family_views": {"a": names[:30], "b": names[30:]}})
    monkeypatch.setattr(runmod, "load_dataset", lambda name, cache_dir=None, **kw: ds)
    out = runmod.run_benchmark(["synth"], ["full", "full_tuned", "rg_balanced_anchor", "rg_consensus_anchor",
                                           "rg_consensus_shuffled_anchor", "family_views_anchor",
                                           "family_views_shuffled_anchor"],
                               repeats=2, out_dir=tmp_path, n_jobs=1, tree_budget=60, n_bootstrap=20,
                               estimators=("rf", "rf+et"))
    raw = pd.read_csv(out / "raw_results.csv")
    assert {"rf", "rf+et"} == set(raw["learner"])
    assert "rg_consensus_anchor@rf+et[select]" in set(raw["method_id"])
    assert raw["oof_mean_ari"].notna().any()
    rep = (out / "report.md").read_text()
    for s in ("E5", "E6", "Füzyon seçimi", "Alan yapısı", "fold ARI"):
        assert s in rep
    assert (out / "fusion_selection.csv").exists()


def test_runner_boost_and_conditions(tmp_path, monkeypatch):
    """v5 path: boosting baselines only for full / full_tuned, E7 and the conditions table."""
    pytest.importorskip("lightgbm")
    from mvfeature.benchmarks import run as runmod
    from mvfeature.benchmarks.datasets import BenchmarkDataset
    X, y = make_classification(n_samples=300, n_features=60, n_informative=8, weights=[0.7, 0.3],
                               random_state=5)
    groups = np.repeat(np.arange(60), 5).astype(str)
    is_test = np.isin(np.arange(300) // 5, np.arange(40, 60))
    names = [f"a_{i}" for i in range(20)] + [f"b_{i}" for i in range(20)] + [f"c_{i}" for i in range(20)]
    fam = {"a": names[:20], "b": names[20:40], "c": names[40:]}

    def mk(name, ft):
        return BenchmarkDataset(name=name, X=X.astype(np.float32), y=y, groups=groups, is_test=is_test,
                                feature_names=names, named_views={"family_views": fam},
                                meta={"family_type": ft})
    sets = {f"s{i}": mk(f"s{i}", "heterogeneous_sources" if i % 2 else "molecular_encodings") for i in range(5)}
    monkeypatch.setattr(runmod, "load_dataset", lambda name, cache_dir=None, **kw: sets[name])
    out = runmod.run_benchmark(list(sets), ["full_tuned", "family_views_anchor", "family_views_shuffled_anchor"],
                               repeats=1, out_dir=tmp_path, n_jobs=1, tree_budget=40, n_bootstrap=10,
                               estimators=("rf",), boost=("lgbm",))
    raw = pd.read_csv(out / "raw_results.csv")
    assert "full_tuned@lgbm" in set(raw["method_id"]) and "family_views_anchor@lgbm[mean]" not in set(raw["method_id"])
    rep = (out / "report.md").read_text()
    assert "E7" in rep and "ne zaman işe yarıyor" in rep
    assert (out / "domain_view_conditions.csv").exists()


def test_round_robin_and_no_oof(data):
    X, y, g = data
    rr = RelevanceGraphViews(allocation="round_robin", candidate_features=40, candidate_selection="anova",
                             n_views=4, random_state=0).fit(X, y)
    sizes = [v.size for v in rr.views_]
    assert sizes == [10, 10, 10, 10] and len(set(np.concatenate([v.features for v in rr.views_]))) == 40
    order = np.argsort(-rr.relevance_)[:4]                  # the 4 best features land in 4 different views
    assert len({next(i for i, v in enumerate(rr.views_) if f in v.features) for f in order}) == 4
    names = [f"f{i}" for i in range(100)]
    nv = {"family_views": {"a": names[:50], "b": names[50:]}}
    pytest.importorskip("xgboost")
    clf, fusions, _ = fit_method("family_views_anchor", X, y, g, names, 0, n_jobs=1, tree_budget=40,
                                 named_views=nv, estimator="xgb", oof=False)
    assert fusions == ["mean", "anchor"] and clf.oof_status_ == "not_needed"
    assert "rr_views_anchor" in PROFILES["v6_boost"] and "spfp" in PROFILES["v6_rfet"]
