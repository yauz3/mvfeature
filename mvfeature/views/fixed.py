"""User-defined views: feature groups you already know (e.g. descriptor families)."""
from __future__ import annotations

import numpy as np

from .base import View, ViewGenerator


class FixedViews(ViewGenerator):
    """Views given explicitly as {view_name: [feature names or column indices]}.

    Names refer to the input columns. A feature dropped in preprocessing as an
    exact duplicate is replaced by the identical column that was kept. Features
    that are constant in the training fold (or unknown) are skipped and counted
    in ``View.meta["n_missing"]``; a view left without features is an error.
    """

    supervised = False
    refit_in_folds = False          # the groups are given, not learned
    semantic_view_names = True
    strategy_name = "fixed"
    _name_aliases: dict = {}

    def __init__(self, views=None, shuffle=False, random_state=None):
        self.views = views
        self.shuffle = shuffle            # matched-random control: same sizes, random members
        self.random_state = random_state

    def fit(self, X, y=None, groups=None, feature_names=None):
        if not self.views:
            raise ValueError("FixedViews needs a non-empty dict of views.")
        lookup = {str(n): j for j, n in enumerate(feature_names)} if feature_names is not None else {}
        out = []
        for name, members in dict(self.views).items():
            idx, missing = [], 0
            for m in members:
                if isinstance(m, (int, np.integer)) and not lookup:
                    idx.append(int(m))
                elif str(m) in lookup:
                    idx.append(lookup[str(m)])
                elif self._name_aliases.get(str(m)) in lookup:
                    idx.append(lookup[self._name_aliases[str(m)]])
                else:
                    missing += 1
            if not idx:
                raise ValueError(f"Fixed view '{name}' has no usable feature "
                                 f"({missing} requested name(s) not found after preprocessing).")
            out.append(View(str(name), np.array(idx), self.strategy_name, level=str(name),
                            meta={"n_missing": missing}))
        if self.shuffle:
            p = X.shape[1]
            rng = np.random.default_rng(0 if self.random_state is None else int(self.random_state) + 13)
            perm = rng.permutation(p)
            disjoint = sum(v.size for v in out) <= p
            start, shuffled = 0, []
            for v in out:
                if disjoint:
                    idx = perm[start:start + v.size]
                    start += v.size
                else:
                    idx = rng.choice(p, size=v.size, replace=False)
                shuffled.append(View(f"{v.name}_shuf", idx, "fixed_shuffled", level=v.level,
                                     meta={"matched_size": v.size}))
            out = shuffled
        self.views_ = out
        return self
