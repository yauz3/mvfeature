"""Domain views in five lines (synthetic data, no downloads).

    python examples/domain_views_quickstart.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score

from mvfeature import DomainViewClassifier, MultiViewClassifier, families_by_prefix

# three "sources" of features, e.g. pocket geometry, sequence, network descriptors.
# Synthetic columns have no real domain structure, so do not expect domain views to win here;
# the point is the API. On real data compare against the matched-random control (shuffle=True).
X, y = make_classification(n_samples=1500, n_features=90, n_informative=15, n_redundant=30,
                           weights=[0.8, 0.2], random_state=0)
cols = [f"pocket_{i}" for i in range(30)] + [f"seq_{i}" for i in range(30)] + [f"net_{i}" for i in range(30)]
X = pd.DataFrame(X, columns=cols)
tr, te = np.arange(1000), np.arange(1000, 1500)

families = families_by_prefix(X.columns, {"pocket": "pocket_", "sequence": "seq_", "network": "net_"})

models = {
    "single RF, all features": MultiViewClassifier(fs_method="global", estimator="rf", random_state=0),
    "domain views (RF)": DomainViewClassifier(families, estimator="rf", random_state=0),
    "matched-random views (RF)": DomainViewClassifier(families, estimator="rf", shuffle=True, random_state=0),
}
try:                                       # CatBoost was the best base learner in the paper
    import catboost  # noqa: F401
    models["domain views (CatBoost)"] = DomainViewClassifier(families, estimator="cat", random_state=0)
except ImportError:
    pass

for name, m in models.items():
    p = m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    print(f"{name:28s} AP = {average_precision_score(y[te], p):.3f}")

clf = models["domain views (RF)"]
print(clf.view_summary()[["view", "n_features", "n_estimators", "weight"]])
