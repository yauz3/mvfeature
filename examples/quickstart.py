"""MVFeature quick start on synthetic data (no downloads).

    python examples/quickstart.py
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, roc_auc_score

from mvfeature import MultiViewClassifier

X, y = make_classification(n_samples=900, n_features=200, n_informative=12, n_redundant=80,
                           weights=[0.8, 0.2], random_state=0)
X_train, y_train, X_test, y_test = X[:600], y[:600], X[600:], y[600:]

configs = {
    # relevance-guided multi-resolution graph partitioning on a 64-feature pool
    "RG-MGFP balanced": dict(fs_method="rg_mgfp", view_params={"candidate_features": 64, "n_views": 4}),
    # its control: same pool, same view sizes, random partition
    "RG pool random": dict(fs_method="rg_mgfp", view_params={"candidate_features": 64, "n_views": 4,
                                                             "allocation": "random"}),
    # the pool with one model
    "RG pool single RF": dict(fs_method="rg_mgfp", view_params={"candidate_features": 64,
                                                                "allocation": "single"}),
    # all features, one random forest
    "full RF": dict(fs_method="global"),
    # the paper's ensemble feature selection: merge selector outputs, one model
    "ensemble FS": dict(fs_method="ensemble",
                        feature_selection_methods=["rf", "boruta", "anova", "mrmr"]),
    # the paper's multimodel feature selection: one model per selector, late fusion
    "multimodel FS": dict(fs_method="multimodel",
                          feature_selection_methods=["rf", "boruta", "anova", "mrmr"],
                          fusion="weighted_rank", view_pruning=True),
    # graph communities of features (networkx), one model per community
    "graph (networkx)": dict(fs_method="networkx"),
    # several Louvain resolutions = "kinship levels"
    "graph multi-resolution": dict(fs_method="graph_multires", fusion="regularized_weighted",
                                   view_params={"resolutions": [0.5, 1.0, 1.5, 2.0],
                                                "allocation": "within", "max_views": 12}),
    # control: same number and sizes of views, random membership
    "matched random": dict(fs_method="random_matched",
                           view_params={"reference": "graph_multires"}),
}

for name, kw in configs.items():
    clf = MultiViewClassifier(estimator="rf", random_state=42, n_jobs=-1, **kw).fit(X_train, y_train)
    p = clf.predict_proba(X_test)[:, 1]
    print(f"{name:24s} views={len(clf.views_):2d}  fusion={clf.fusion_:15s} "
          f"AP={average_precision_score(y_test, p):.3f}  AUC={roc_auc_score(y_test, p):.3f}")

print("\nViews of an RG-MGFP model:")
clf = MultiViewClassifier(fs_method="rg_mgfp", fusion="regularized_weighted", random_state=42,
                          n_jobs=-1, view_params={"candidate_features": 64, "n_views": 4}).fit(X_train, y_train)
print(clf.view_summary()[["view", "n_features", "weight", "oof_roc_auc"]].round(3))
print("OOF:", clf.oof_status_, clf.oof_alignment_)
print("diversity:", {k: round(v, 3) for k, v in clf.diversity_.items()})
top = np.argsort(-clf.feature_importances_)[:5]
print("top features:", [str(clf.feature_names_in_[i]) for i in top])
