"""Selector-based views: the two approaches of the MEF-AlloSite paper.

mode="multimodel"  one view per selector, one model per view, late fusion
mode="ensemble"    selector outputs merged into one feature set, one model
"""
from __future__ import annotations

import numpy as np

from ..selection.selectors import normalize_selector_name, run_selector
from .._utils import as_seed
from .base import View, ViewGenerator

DEFAULT_SELECTORS = ("rf", "boruta", "anova", "mrmr")


class SelectorViews(ViewGenerator):
    supervised = True
    semantic_view_names = True      # one view per selector: "rf", "boruta", ...

    def __init__(self, selectors=DEFAULT_SELECTORS, mode="multimodel", n_select="auto",
                 selection_rule="union", consensus_threshold=0.5, random_state=None, n_jobs=None):
        self.selectors = selectors
        self.mode = mode
        self.n_select = n_select
        self.selection_rule = selection_rule
        self.consensus_threshold = consensus_threshold
        self.random_state = random_state
        self.n_jobs = n_jobs

    @property
    def strategy_name(self):
        return f"selector_{self.mode}"

    def fit(self, X, y=None, groups=None, feature_names=None):
        if y is None:
            raise ValueError("Selector-based views are supervised and need y.")
        if self.mode not in ("multimodel", "ensemble"):
            raise ValueError("mode must be 'multimodel' or 'ensemble'.")
        if self.selection_rule not in ("union", "consensus", "intersection"):
            raise ValueError("selection_rule must be 'union', 'consensus' or 'intersection'.")
        names = [normalize_selector_name(s) for s in self.selectors]
        if not names:
            raise ValueError("feature_selection_methods is empty.")
        seed = as_seed(self.random_state)
        self.selector_results_ = {}
        for nm in names:
            self.selector_results_[nm] = run_selector(
                nm, X, y, n_select=self.n_select, random_state=seed, n_jobs=self.n_jobs)

        p = X.shape[1]
        votes = np.zeros(p, dtype=int)
        for res in self.selector_results_.values():
            votes[res.selected] += 1
        self.votes_ = votes

        if self.mode == "multimodel":
            self.views_ = [
                View(nm, res.selected, self.strategy_name, level=nm, meta=dict(res.info))
                for nm, res in self.selector_results_.items()
            ]
            return self

        if self.selection_rule == "union":
            feats = np.flatnonzero(votes >= 1)
        elif self.selection_rule == "intersection":
            feats = np.flatnonzero(votes == len(names))
        else:
            need = int(np.ceil(self.consensus_threshold * len(names)))
            feats = np.flatnonzero(votes >= max(need, 1))
        if feats.size == 0:      # an empty consensus falls back to the most-voted features
            feats = np.flatnonzero(votes == votes.max())
        self.views_ = [View("merged", feats, self.strategy_name, level=self.selection_rule,
                            meta={"selectors": names})]
        return self
