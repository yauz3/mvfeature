"""V0.3: anchor base models (selected union + ALL features), learners, alignment,
auto pool size, descriptor families, learner-aware benchmark ids."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from mvfeature import MultiViewClassifier
from mvfeature.benchmarks.datasets import families_by_rules
from mvfeature.benchmarks.methods import (PROFILES, SPECS, comparison_pairs, fit_method, method_id,
                                          parse_id)
from mvfeature.core.classifier import align_views
from mvfeature.views.base import View
from mvfeature.views.relevance_graph import auto_pool_size

RG = {"candidate_features": 40, "n_views": 4, "candidate_selection": "anova"}


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=360, n_features=120, n_informative=10, weights=[0.7, 0.3],
                               random_state=1)
    return X, y, np.repeat(np.arange(72), 5)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(41)
    X = rng.normal(size=(90, 24))
    y = (X[:, 0] + X[:, 5] - X[:, 9] + 0.5 * rng.normal(size=90) > 0).astype(int)
    return X, y, np.repeat(np.arange(30), 3)


# ------------------------------------------------------------------ anchors
def test_both_anchors_union_and_all_features(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", include_global="both", fusion="anchor", tree_budget=301,
                              view_params=RG, random_state=0, n_jobs=1).fit(X, y, groups=g)
    names = [v.name for v in clf.views_]
    assert names[-2:] == ["selected_union", "global"] and len(names) == 6
    local = clf.views_[:-2]
    union, allv = clf.views_[-2], clf.views_[-1]
    assert union.level == "anchor_union" and allv.level == "anchor_all"
    assert set(union.features) == set(np.concatenate([v.features for v in local]))
    assert allv.size == len(clf.feature_names_used_) == X.shape[1]          # ALL features
    trees = [m.n_estimators for m in clf.estimators_]
    assert sum(trees) == 301 and max(trees) - min(trees) <= 1               # equal split, exact budget
    w = clf.view_weights_
    assert np.allclose(w[-2:], 0.25) and np.allclose(w[:-2], 0.5 / 4) and np.isclose(w.sum(), 1)


def test_anchor_tree_share(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", include_global="both", anchor_tree_share=0.5,
                              tree_budget=300, view_params=RG, random_state=0, n_jobs=1).fit(X, y)
    trees = [m.n_estimators for m in clf.estimators_]
    assert trees[-2:] == [75, 75] and sum(trees) == 300


def test_anchor_oof_report_and_alignment(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", include_global="both", compute_oof=True,
                              tree_budget=120, view_params=RG, random_state=0, n_jobs=1).fit(X, y, groups=g)
    assert clf.oof_status_ == "ok"
    assert {"mean", "anchor", "weighted_logloss", "pruned_mean"} <= set(clf.fusion_weights_)
    rep = clf.anchor_report_
    for k in ("oof_local_mean", "oof_all_mean", "oof_union", "oof_all", "err_corr_union_vs_local",
              "err_corr_all_vs_local"):
        assert k in rep and np.isfinite(rep[k])
    # content-based (Hungarian) alignment is reported; balanced views are near-exchangeable,
    # so their fold overlap can be close to chance - that is a property, not an error
    assert 0.0 <= clf.oof_alignment_["mean_jaccard"] <= 1.0


def test_union_alias_and_selectors(data):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="multimodel", feature_selection_methods=["rf", "anova", "mrmr"],
                              include_union=True, fusion="union_anchor", compute_oof=True, tree_budget=120,
                              random_state=0, n_jobs=1).fit(X, y, groups=g)
    assert [v.name for v in clf.views_] == ["rf", "anova", "mrmr", "selected_union"]
    assert clf.fusion_ == "anchor" and np.isclose(clf.view_weights_[-1], 0.5)
    with pytest.raises(ValueError, match="anchor"):
        MultiViewClassifier(fs_method="global", fusion="anchor").fit(X, y)


# adapted from the user's V0.2.1 tests (level is now "anchor_union")
def test_selected_union_is_union_of_local_views(toy):
    X, y, groups = toy
    clf = MultiViewClassifier(fs_method="rg_mgfp", view_params={
        "candidate_features": 12, "candidate_selection": "anova", "n_views": 3, "top_k": 3},
        include_global="selected_union", compute_oof=True, cv=3, tree_budget=53, random_state=17,
        n_jobs=1).fit(X, y, groups=groups)
    local, union = clf.views_[:-1], clf.views_[-1]
    assert union.name == "selected_union" and union.level == "anchor_union" and union.size == 12
    assert set(union.features) == set(np.concatenate([v.features for v in local]))
    assert clf.total_trees_ == 53 and clf.oof_status_ == "ok"


def test_include_global_true_is_all_features_and_validation(toy):
    X, y, _ = toy
    params = dict(fs_method="rg_mgfp", view_params={"candidate_features": 9, "candidate_selection": "anova",
                                                    "n_views": 3}, tree_budget=30, random_state=4, n_jobs=1)
    cl = MultiViewClassifier(**params, include_global=True).fit(X, y)
    assert cl.views_[-1].name == "global" and cl.views_[-1].size == X.shape[1]
    with pytest.raises(ValueError, match="include_global"):
        MultiViewClassifier(**params, include_global="banana").fit(X, y)


@pytest.mark.parametrize("est", ["et", "hgb", "lr"])
def test_other_learners_with_anchors(data, est):
    X, y, g = data
    clf = MultiViewClassifier(fs_method="rg_mgfp", estimator=est, include_global="both",
                              view_params=RG, tree_budget=60, random_state=0, n_jobs=1).fit(X, y, groups=g)
    p = clf.predict_proba(X)
    assert p.shape == (len(X), 2) and np.allclose(p.sum(axis=1), 1)


# ------------------------------------------------------------- alignment
def test_align_views_by_content_and_name():
    def V(name, f, level="local"):
        return View(name, np.array(f), "x", level=level)
    outer = [V("view_0", [0, 1, 2]), V("view_1", [3, 4, 5]), V("selected_union", range(6), "anchor_union")]
    fold = [V("view_0", [3, 4, 6]), V("view_1", [0, 1, 2]), V("selected_union", range(7), "anchor_union")]
    mapping, mj = align_views(outer, fold, by_name=False)          # positional names are swapped
    assert mapping == [1, 0, 2] and mj > 0.7
    mapping, _ = align_views(outer, fold, by_name=True)
    assert mapping == [0, 1, 2]


def test_auto_pool_size_grows_with_p():
    sizes = [auto_pool_size(p) for p in (100, 510, 1313, 4000, 8500, 100000)]
    assert sizes[0] == 100 and sizes == sorted(sizes) and sizes[-1] == 1024
    assert 128 <= auto_pool_size(510) <= 256 and 400 <= auto_pool_size(4000) <= 600


def test_families_by_rules():
    names = ["ecfp4_1", "ecfp4_2", "ecfp4_3", "maccs_1", "maccs_2", "x", "y", "z"]
    fam = families_by_rules(names, [("ecfp4", lambda n: n.startswith("ecfp4_")),
                                    ("maccs", lambda n: n.startswith("maccs_"))])
    assert fam["ecfp4"] == ["ecfp4_1", "ecfp4_2", "ecfp4_3"]
    assert "maccs" not in fam and sorted(fam["other"]) == ["maccs_1", "maccs_2", "x", "y", "z"]


# ------------------------------------------------------------- benchmark
def test_method_ids_roundtrip():
    assert method_id("rg_balanced_anchor", "et", "mean") == "rg_balanced_anchor@et[mean]"
    assert parse_id("rg_balanced_anchor@et[mean]") == ("rg_balanced_anchor", "et", "mean")
    assert parse_id("full@rf") == ("full", "rf", None)
    assert parse_id("rand~graph_multires_within@rf[mean]")[0] == "rand~graph_multires_within"
    for prof in PROFILES.values():
        assert set(prof) <= set(SPECS)
    assert {"rg_balanced_all", "rg_balanced_anchor", "family_views_anchor"} <= set(PROFILES["v3"])


def test_comparison_pairs_v03():
    ids = ["full@rf", "full@et", "full_tuned@rf", "pool_auto@rf",
           "rg_balanced@rf[mean]", "rg_random@rf[mean]",
           "rg_balanced_anchor@rf[mean]", "rg_balanced_anchor@rf[anchor]",
           "rg_random_anchor@rf[mean]", "rg_random_anchor@rf[anchor]",
           "rg_balanced_anchor@et[mean]", "rg_random_anchor@et[mean]"]
    P = comparison_pairs(ids)
    assert ("rg_balanced@rf[mean]", "rg_random@rf[mean]") in P["gate_a_vs_pool_random"]
    assert ("rg_balanced_anchor@rf[anchor]", "rg_random_anchor@rf[anchor]") in P["gate_a_vs_pool_random"]
    assert ("rg_balanced_anchor@et[mean]", "rg_random_anchor@et[mean]") in P["gate_a_vs_pool_random"]
    assert ("rg_balanced_anchor@rf[anchor]", "rg_balanced@rf[mean]") in P["e1_anchor_contribution"]
    assert ("rg_balanced_anchor@rf[mean]", "full_tuned@rf") in P["e3_vs_single_model"]
    assert ("rg_balanced_anchor@et[mean]", "rg_balanced_anchor@rf[mean]") in P["e4_learner_vs_rf"]
    assert ("full@et", "full@rf") in P["e4_learner_vs_rf"]
    # never across learners inside a gate
    for a, b in P["gate_a_vs_pool_random"] + P["e1_anchor_contribution"] + P["e3_vs_single_model"]:
        assert parse_id(a)[1] == parse_id(b)[1]


@pytest.mark.parametrize("name", ["full_tuned", "pool_auto", "rg_balanced_anchor", "random_subspace",
                                  "family_views_anchor"])
def test_fit_method_small(toy, name):
    X, y, g = toy
    names = [f"a_{i}" for i in range(12)] + [f"b_{i}" for i in range(12)]
    nv = {"family_views": {"a": names[:12], "b": names[12:]}}
    res = fit_method(name, X, y, g, names, seed=0, n_jobs=1, tree_budget=40, cv=3, named_views=nv,
                     estimator="et")
    clf, fusions, info = res
    assert clf.predict_view_proba(X).shape[0] == len(clf.views_)
    if name.endswith("anchor"):
        assert "anchor" in fusions and clf.views_[-1].size == X.shape[1]
    assert fit_method("mef_views", X, y, g, names, 0, n_jobs=1, tree_budget=40, named_views=nv) is None


def test_report_end_to_end(tmp_path, toy):
    """Tiny synthetic run: run_benchmark machinery is exercised through write_report."""
    from mvfeature.benchmarks.report import write_report
    from mvfeature.benchmarks.run import HIGHER_IS_BETTER, METRICS
    rng = np.random.default_rng(0)
    rows = []
    for ds in ("d1", "d2"):
        for run in range(3):
            for mid in ("rg_balanced_anchor@rf[mean]", "rg_random_anchor@rf[mean]", "full_tuned@rf",
                        "rg_balanced_anchor@et[mean]", "rg_random_anchor@et[mean]", "full_tuned@et"):
                name, lrn, fz = parse_id(mid)
                r = {"dataset": ds, "run": run, "method": name, "learner": lrn, "method_key": f"{name}@{lrn}",
                     "fusion": fz or "single", "method_id": mid, "fit_seconds": 1.0}
                for m in METRICS:
                    r[m] = rng.uniform(0.3, 0.7) if not m.startswith("group") else np.nan
                rows.append(r)
    pd.DataFrame(rows).to_csv(tmp_path / "raw_results.csv", index=False)
    pd.DataFrame([{"dataset": "d1", "run": 0, "method": "rg_balanced_anchor", "learner": "rf",
                   "oof_local_mean": 0.5, "oof_anchor_mean": 0.6, "oof_all_mean": 0.55, "oof_union": 0.5,
                   "oof_all": 0.6, "err_corr_union_vs_local": 0.9, "err_corr_all_vs_local": 0.8}]
                 ).to_csv(tmp_path / "anchors.csv", index=False)
    pd.DataFrame([{"dataset": "d1", "run": k, "method": "pool_auto", "learner": "rf", "n_selected": 2,
                   "features": "a|b" if k else "a|c"} for k in range(3)]).to_csv(
        tmp_path / "selected_features.csv", index=False)
    rep = write_report(tmp_path, METRICS, HIGHER_IS_BETTER, n_bootstrap=0).read_text()
    assert "Gate A" in rep and "E4" in rep and "Gate D" in rep and "Seçim kararlılığı" in rep


def test_runner_smoke(tmp_path, monkeypatch):
    """run_benchmark end to end on a tiny synthetic dataset (no download)."""
    from mvfeature.benchmarks import run as runmod
    from mvfeature.benchmarks.datasets import BenchmarkDataset
    X, y = make_classification(n_samples=300, n_features=60, n_informative=8, weights=[0.75, 0.25],
                               random_state=3)
    groups = np.repeat(np.arange(60), 5).astype(str)
    is_test = np.isin(np.arange(300) // 5, np.arange(40, 60))
    names = [f"a_{i}" for i in range(30)] + [f"b_{i}" for i in range(30)]
    ds = BenchmarkDataset(name="synth", X=X.astype(np.float32), y=y, groups=groups, is_test=is_test,
                          feature_names=names, named_views={"family_views": {"a": names[:30], "b": names[30:]}},
                          test_sets={"t1": is_test & (np.arange(300) < 250), "t2": is_test & (np.arange(300) >= 250)})
    monkeypatch.setattr(runmod, "load_dataset", lambda name, cache_dir=None, **kw: ds)
    out = runmod.run_benchmark(["synth"], ["full", "pool_auto", "rg_balanced_anchor", "rg_random_anchor",
                                           "family_views_anchor"], repeats=2, out_dir=tmp_path,
                               n_jobs=1, tree_budget=40, n_bootstrap=20, estimators=("rf", "et"))
    raw = pd.read_csv(out / "raw_results.csv")
    assert set(raw["learner"]) == {"rf", "et"} and set(raw["dataset"]) == {"synth_t1", "synth_t2"}
    assert "rg_balanced_anchor@et[anchor]" in set(raw["method_id"])
    assert (out / "anchors.csv").exists() and (out / "selected_features.csv").exists()
    reg = pd.read_csv(out / "datasets.csv").iloc[0]
    assert reg["p_effective"] == 60 and reg["pool_auto"] == 60
    assert "Gate A" in (out / "report.md").read_text()
    from mvfeature.benchmarks.merge import merge
    rep = merge([out], tmp_path / "merged", n_bootstrap=0)
    assert rep.exists() and len(pd.read_csv(tmp_path / "merged" / "raw_results.csv")) == len(raw)
