"""Domain-structured feature views — the recommended MVFeature method.

One base model per *feature family* (descriptor source, fingerprint type, omics layer,
...), plus two anchor models (the union of the families and all features), combined
by averaging their predicted probabilities. In the 14-problem benchmark of the paper
this beat tuned single models of the same learner for RF, XGBoost, LightGBM and
CatBoost, and beat matched-random feature groups and generated partitions (SPFP,
round-robin FSP).

    from mvfeature import DomainViewClassifier, families_by_prefix

    families = families_by_prefix(X.columns, {"pocket": "fpocket_", "seq": "aa_", "net": "net_"})
    clf = DomainViewClassifier(families, estimator="cat").fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
"""
from __future__ import annotations

import re

from .core.classifier import MultiViewClassifier


class DomainViewClassifier(MultiViewClassifier):
    """Domain-view ensemble with sensible defaults (scikit-learn compatible).

    Parameters
    ----------
    families : dict {family name: list of column names (or indices)}
        The feature families. Columns not listed are only used by the "all features" anchor.
    estimator : str or classifier
        Base learner of every view: "cat" (CatBoost, best in the paper), "rf", "et",
        "xgb", "lgbm", "hgb", "lr", "rf+et" or any scikit-learn classifier.
    anchors : {"both", "union", "all", False}
        Anchor models added to the family views (default "both").
    fusion : str
        "mean" (default; equal weights), "anchor" (anchors share ``anchor_weight``),
        "stacking" (meta-model on out-of-fold predictions) or "select" (best fusion chosen
        by inner cross-validation). The paper found "mean" as good as the alternatives.
    shuffle : bool
        Matched-random control: replace every family by random features of the same
        size (for your own ablations).
    **kwargs
        Any other ``MultiViewClassifier`` parameter (tree_budget, cv, random_state, n_jobs, ...).
    """

    def __init__(self, families=None, estimator="cat", anchors="both", fusion="mean", shuffle=False,
                 tree_budget=500, random_state=None, n_jobs=None, **kwargs):
        self.families = families
        self.anchors = anchors
        self.shuffle = shuffle
        super().__init__(fs_method="fixed", estimator=estimator, fusion=fusion,
                         include_global=anchors if anchors else False,
                         view_params={"views": families, "shuffle": shuffle},
                         tree_budget=tree_budget, random_state=random_state, n_jobs=n_jobs, **kwargs)

    def get_params(self, deep=True):
        p = super().get_params(deep)
        for k in ("fs_method", "include_global", "view_params"):
            p.pop(k, None)
        p.update(families=self.families, anchors=self.anchors, shuffle=self.shuffle)
        return p

    def set_params(self, **params):
        for k in ("families", "anchors", "shuffle"):
            if k in params:
                setattr(self, k, params.pop(k))
        super().set_params(**params)
        return self

    def fit(self, X, y, groups=None, feature_names=None):
        if not self.families:
            raise ValueError("DomainViewClassifier needs families={name: [columns]}.")
        self.fs_method = "fixed"
        self.include_global = self.anchors if self.anchors else False
        self.view_params = {"views": self.families, "shuffle": self.shuffle}
        return super().fit(X, y, groups=groups, feature_names=feature_names)


def families_by_prefix(columns, prefixes, min_size=1, other=None):
    """Group column names by prefix: prefixes = {family: "prefix_" or (prefix1, prefix2)}.
    Unmatched columns go to ``other`` (a family name) or are left out (None)."""
    cols = [str(c) for c in columns]
    out = {}
    for c in cols:
        fam = next((f for f, p in prefixes.items()
                    if c.startswith(tuple(p) if isinstance(p, (list, tuple)) else p)), other)
        if fam is not None:
            out.setdefault(fam, []).append(c)
    return {k: v for k, v in out.items() if len(v) >= min_size}


def families_by_regex(columns, patterns, min_size=1, other=None):
    """Group column names by regular expression: patterns = {family: r"regex"} (first match wins)."""
    comp = {f: re.compile(p) for f, p in patterns.items()}
    out = {}
    for c in map(str, columns):
        fam = next((f for f, rx in comp.items() if rx.search(c)), other)
        if fam is not None:
            out.setdefault(fam, []).append(c)
    return {k: v for k, v in out.items() if len(v) >= min_size}
