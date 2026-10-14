"""fs_method names -> view generators, with aliases and clear errors."""
from __future__ import annotations

import difflib

from ..views.base import GlobalView, ViewGenerator
from ..views.fixed import FixedViews
from ..views.graph import GraphCommunityViews, GraphMultiResViews
from ..views.random_matched import RandomMatchedViews
from ..views.relevance_graph import RandomSubspaceViews, RelevanceGraphViews
from ..views.selector_views import DEFAULT_SELECTORS, SelectorViews
from ..views.spfp import RoundRobinViews, SPFPViews

ALIASES = {
    "rg_mgfp": "graph_relevance_multires",
    "relevance_graph": "graph_relevance_multires",
    "graph_relevance": "graph_relevance_multires",
    "subspace": "random_subspace",
    "ensemble": "selector_ensemble",
    "ensemble_fs": "selector_ensemble",
    "multimodel": "selector_multimodel",
    "multi_model": "selector_multimodel",
    "networkx": "graph_community",
    "graph": "graph_community",
    "graph_hierarchical": "graph_multires",
    "graph_multiresolution": "graph_multires",
    "random": "random_matched",
    "user": "fixed",
    "predefined": "fixed",
    "full": "global",
    "all": "global",
    "none": "global",
}

IMPLEMENTED = (
    "graph_relevance_multires", "selector_ensemble", "selector_multimodel", "graph_community",
    "graph_multires", "random_matched", "random_subspace", "fixed", "global", "spfp", "round_robin",
)

# Named in the roadmap (V0.2 plan), deliberately not implemented yet.
PLANNED = {
    "graph_synergy": "V0.3 (Paper 2)", "graph_bridge": "V0.3 (Paper 2)",
    "stability_views": "V0.4 (Paper 3)", "stability": "V0.4 (Paper 3)",
    "shadow_views": "V0.4 (Paper 3)", "adaptive": "V0.4 (Paper 3)",
    "pca": "V0.5 (Paper 4)", "pca_loadings": "V0.5 (Paper 4)",
    "radviz": "V0.5 (Paper 4)", "radviz_circular": "V0.5 (Paper 4)",
    "spectral": "V0.5 (Paper 4)", "hclust": "V0.5 (Paper 4)", "hierarchical": "V0.5 (Paper 4)",
    "hybrid": "V1.0",
}

DEFAULT_FUSION = {"selector_ensemble": "early", "global": "early"}


def resolve_fs_method(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_")
    key = ALIASES.get(key, key)
    if key in IMPLEMENTED:
        return key
    if key in PLANNED:
        raise NotImplementedError(
            f"fs_method='{name}' is planned for {PLANNED[key]} and is not implemented in this version. "
            f"Available now: {', '.join(IMPLEMENTED)}")
    hint = difflib.get_close_matches(key, list(IMPLEMENTED) + list(ALIASES), n=1, cutoff=0.6)
    extra = f" Did you mean '{hint[0]}'?" if hint else ""
    raise ValueError(f"Unknown fs_method '{name}'.{extra} Available: {', '.join(IMPLEMENTED)}")


def make_generator(fs_method, feature_selection_methods=None, view_params=None,
                   random_state=None, n_jobs=None) -> tuple[ViewGenerator, str]:
    """Return (generator, canonical strategy name)."""
    if isinstance(fs_method, ViewGenerator):
        return fs_method, getattr(fs_method, "strategy_name", type(fs_method).__name__)
    name = resolve_fs_method(fs_method)
    params = dict(view_params or {})
    if feature_selection_methods is not None and not name.startswith("selector"):
        raise ValueError(
            f"feature_selection_methods is only used by selector_ensemble / selector_multimodel, "
            f"not by fs_method='{name}'.")
    try:
        if name in ("selector_ensemble", "selector_multimodel"):
            gen = SelectorViews(
                selectors=tuple(feature_selection_methods or DEFAULT_SELECTORS),
                mode=name.split("_", 1)[1], random_state=random_state, n_jobs=n_jobs, **params)
        elif name == "graph_community":
            gen = GraphCommunityViews(random_state=random_state, **params)
        elif name == "graph_multires":
            gen = GraphMultiResViews(random_state=random_state, **params)
        elif name == "random_matched":
            if "template" not in params and "reference" not in params:
                params["reference"] = GraphMultiResViews(random_state=random_state)
            elif isinstance(params.get("reference"), str):
                params["reference"], _ = make_generator(params["reference"], random_state=random_state)
            gen = RandomMatchedViews(random_state=random_state, **params)
        elif name == "fixed":
            gen = FixedViews(random_state=random_state, **params)
        elif name == "graph_relevance_multires":
            gen = RelevanceGraphViews(random_state=random_state, n_jobs=n_jobs, **params)
        elif name == "spfp":
            gen = SPFPViews(random_state=random_state, n_jobs=n_jobs, **params)
        elif name == "round_robin":
            gen = RoundRobinViews(random_state=random_state, n_jobs=n_jobs, **params)
        elif name == "random_subspace":
            gen = RandomSubspaceViews(random_state=random_state, **params)
        else:
            if params:
                raise TypeError("fs_method='global' takes no view_params")
            gen = GlobalView()
    except TypeError as exc:
        raise ValueError(f"Invalid view_params for fs_method='{name}': {exc}") from None
    return gen, name
