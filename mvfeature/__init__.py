"""MVFeature: domain-structured multi-view learning for tabular data.

Recommended: ``DomainViewClassifier`` — one model per feature family (descriptor
source, fingerprint type, omics layer, ...) plus "union" and "all features" anchor
models, averaged. Also available: generated views (selector ensembles, relevance
graphs, SPFP, round-robin FSP, random subspaces), matched-random controls, several
fusion schemes (mean, anchor, score-weighted, stacking, CV selection) and the
benchmark suite of the accompanying paper (``mvfeature.benchmarks``).
"""
from .core.classifier import MultiViewClassifier
from .domain import DomainViewClassifier, families_by_prefix, families_by_regex
from .core.preprocess import TabularPreprocessor
from .core.registry import IMPLEMENTED, PLANNED, make_generator, resolve_fs_method
from .selection.selectors import SELECTOR_NAMES, boruta_select, run_selector
from .views.base import GlobalView, View, ViewGenerator
from .views.fixed import FixedViews
from .views.graph import GraphCommunityViews, GraphMultiResViews, build_feature_graph
from .views.random_matched import RandomMatchedViews
from .views.relevance_graph import (RandomSubspaceViews, RelevanceGraphViews,
                                   consensus_relevance)
from .views.selector_views import SelectorViews
from .views.spfp import RoundRobinViews, SPFPViews

__version__ = "0.5.0"

__all__ = [
    "DomainViewClassifier", "families_by_prefix", "families_by_regex",
    "MultiViewClassifier", "TabularPreprocessor", "SPFPViews", "RoundRobinViews", "View", "ViewGenerator", "GlobalView",
    "SelectorViews", "FixedViews", "GraphCommunityViews", "GraphMultiResViews", "RandomMatchedViews", "RelevanceGraphViews", "RandomSubspaceViews",
    "consensus_relevance",
    "build_feature_graph", "run_selector", "boruta_select", "make_generator",
    "resolve_fs_method", "IMPLEMENTED", "PLANNED", "SELECTOR_NAMES", "__version__",
]
