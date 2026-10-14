"""Matched-random control views.

For a structured strategy to mean anything it has to beat random views with the
same number of views, the same view sizes and the same coverage/overlap
structure. This generator copies that structure from a reference and shuffles
which features go where.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from sklearn.base import clone

from .._utils import as_seed
from .base import View, ViewGenerator


class RandomMatchedViews(ViewGenerator):
    """Random views matching a template.

    Parameters
    ----------
    template : list of (level, size), optional
        Structure to copy, e.g. ``fitted_generator.view_template()``.
    reference : ViewGenerator, optional
        Alternative to ``template``: fitted on the same training fold to read its structure.
    Views sharing a level are drawn as one random partition when their sizes fit
    into the feature count (as community views do); otherwise independently.
    """

    supervised = False
    strategy_name = "random_matched"

    def __init__(self, template=None, reference=None, random_state=None):
        self.template = template
        self.reference = reference
        self.random_state = random_state

    @property
    def refit_in_folds(self):
        # a fixed template is data-independent: keep the same random views in inner folds
        return self.template is None

    def fit(self, X, y=None, groups=None, feature_names=None):
        p = X.shape[1]
        if self.template is not None:
            tpl = [(str(l), int(s)) for l, s in self.template]
        elif self.reference is not None:
            ref = clone(self.reference).fit(X, y, groups, feature_names)
            tpl = ref.view_template()
        else:
            raise ValueError("RandomMatchedViews needs a template or a reference generator.")
        if not tpl:
            raise ValueError("Empty template.")
        rng = np.random.default_rng(as_seed(self.random_state))

        by_level = OrderedDict()
        for level, size in tpl:
            by_level.setdefault(level, []).append(min(size, p))
        views = []
        for level, sizes in by_level.items():
            if sum(sizes) <= p:                       # disjoint within the level
                perm = rng.permutation(p)
                start = 0
                for i, s in enumerate(sizes):
                    views.append(View(f"{level}_rand{i}", perm[start:start + s],
                                      self.strategy_name, level=level, meta={"matched_size": s}))
                    start += s
            else:
                for i, s in enumerate(sizes):
                    views.append(View(f"{level}_rand{i}", rng.choice(p, size=s, replace=False),
                                      self.strategy_name, level=level, meta={"matched_size": s}))
        self.views_ = views
        return self
