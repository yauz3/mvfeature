"""View contract shared by every strategy.

A *view* is a subset of the original (preprocessed) feature columns.
A ViewGenerator learns views from the training fold only and never looks at
validation or test rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator


@dataclass
class View:
    name: str
    features: np.ndarray            # column indices in the preprocessed matrix
    strategy: str
    level: str = "0"                # resolution / selector / "global"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.features = np.unique(np.asarray(self.features, dtype=np.int64))

    @property
    def size(self) -> int:
        return int(self.features.size)


class ViewGenerator(BaseEstimator):
    """Base class. Subclasses set ``supervised`` and implement ``fit``."""

    supervised: bool = False        # True -> uses y, must be cross-fitted for OOF
    refit_in_folds: bool = True     # False -> views do not depend on the data (reused in inner folds)
    semantic_view_names: bool = False  # True -> a view keeps its identity (name) across refits
    strategy_name: str = "base"

    def fit(self, X, y=None, groups=None, feature_names=None):  # pragma: no cover
        raise NotImplementedError

    def get_views(self) -> list[View]:
        if not hasattr(self, "views_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted.")
        return self.views_

    def view_template(self) -> list[tuple[str, int]]:
        """(level, size) of every view: what a matched-random control must copy."""
        return [(v.level, v.size) for v in self.get_views()]


class GlobalView(ViewGenerator):
    """One view containing every feature (the plain single-model baseline)."""

    strategy_name = "global"

    def fit(self, X, y=None, groups=None, feature_names=None):
        self.views_ = [View("global", np.arange(X.shape[1]), "global", level="global")]
        return self
