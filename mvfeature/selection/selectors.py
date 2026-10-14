"""Feature selectors used as baselines and as selector-based view generators.

Every selector is a pure function of the training fold:
    run_selector(spec, X, y, n_select, random_state) -> SelectorResult

Available specs
    "rf", "et", "gb", "ada"       model-based: top-k by impurity importance
    "boruta" (= "boruta_rf"), "boruta_et", "boruta_gb", "boruta_ada"
                                  all-relevant selection against shadow features
    "anova"                       top-k by one-way ANOVA F
    "mrmr"                        greedy F-test / correlation quotient (FCQ)
    "mutual_info"                 top-k by estimated mutual information
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import f_classif, mutual_info_classif

from .._utils import MEMO, array_digest, as_seed

MODEL_SELECTORS = ("rf", "et", "gb", "ada")
SELECTOR_NAMES = (
    *MODEL_SELECTORS,
    "boruta", "boruta_rf", "boruta_et", "boruta_gb", "boruta_ada",
    "anova", "mrmr", "mutual_info",
)


@dataclass
class SelectorResult:
    name: str
    selected: np.ndarray                 # chosen column indices (sorted)
    ranking: np.ndarray                  # all columns, best first
    scores: np.ndarray                   # per-column score (higher = better)
    info: dict = field(default_factory=dict)


def normalize_selector_name(spec: str) -> str:
    if not isinstance(spec, str):
        raise ValueError(f"Selector must be a string, got {type(spec).__name__}.")
    s = spec.strip().lower().replace("-", "_")
    alias = {
        "random_forest": "rf", "randomforest": "rf", "extra_trees": "et", "extratrees": "et",
        "gradient_boosting": "gb", "adaboost": "ada", "f_classif": "anova", "ftest": "anova",
        "top_k": "anova", "topk": "anova", "mi": "mutual_info",
    }
    s = alias.get(s, s)
    if s not in SELECTOR_NAMES:
        hint = difflib.get_close_matches(s, SELECTOR_NAMES, n=1, cutoff=0.6)
        extra = f" Did you mean '{hint[0]}'?" if hint else ""
        raise ValueError(
            f"Unknown feature selection method '{spec}'.{extra} Available: {', '.join(SELECTOR_NAMES)}"
        )
    return "boruta_rf" if s == "boruta" else s


def auto_n_select(n_features: int) -> int:
    """Default subset size: 2*sqrt(p), kept between 10 and 200 (and <= p)."""
    return int(min(n_features, np.clip(round(2 * np.sqrt(n_features)), 10, 200)))


# --------------------------------------------------------------------- models
def _importance_model(kind: str, seed: int, n_jobs, for_boruta: bool = False):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, max_depth=5 if for_boruta else None,
            class_weight="balanced" if for_boruta else None, n_jobs=n_jobs, random_state=seed)
    if kind == "et":
        return ExtraTreesClassifier(
            n_estimators=200, max_depth=5 if for_boruta else None,
            class_weight="balanced" if for_boruta else None, n_jobs=n_jobs, random_state=seed)
    if kind == "gb":
        return GradientBoostingClassifier(
            n_estimators=100, max_depth=3, subsample=0.8, max_features="sqrt", random_state=seed)
    if kind == "ada":
        return AdaBoostClassifier(n_estimators=100, random_state=seed)
    raise ValueError(kind)


def _rank_from_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(scores, nan=-np.inf)
    return np.argsort(-scores, kind="stable")


# ------------------------------------------------------------- model / filter
def _select_model_based(kind, X, y, n_select, seed, n_jobs) -> SelectorResult:
    est = _importance_model(kind, seed, n_jobs).fit(X, y)
    imp = np.asarray(est.feature_importances_, dtype=float)
    rank = _rank_from_scores(imp)
    return SelectorResult(kind, np.sort(rank[:n_select]), rank, imp)


def _select_anova(X, y, n_select) -> SelectorResult:
    with np.errstate(all="ignore"):
        F, _ = f_classif(X, y)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0)
    rank = _rank_from_scores(F)
    return SelectorResult("anova", np.sort(rank[:n_select]), rank, F)


def _select_mutual_info(X, y, n_select, seed) -> SelectorResult:
    mi = mutual_info_classif(X, y, random_state=seed)
    rank = _rank_from_scores(mi)
    return SelectorResult("mutual_info", np.sort(rank[:n_select]), rank, mi)


def _select_mrmr(X, y, n_select, prescreen: int = 1000) -> SelectorResult:
    """Greedy mRMR, FCQ variant: maximise F(relevance) / mean |Pearson| with chosen set."""
    with np.errstate(all="ignore"):
        F, _ = f_classif(X, y)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0)
    cand = _rank_from_scores(F)[: min(prescreen, X.shape[1])]
    Z = X[:, cand].astype(np.float64)
    Z -= Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z /= sd
    n = Z.shape[0]
    k = min(n_select, cand.size)
    rel = F[cand]
    chosen = [0]                                   # cand is sorted, so 0 = most relevant
    red_sum = np.zeros(cand.size)
    in_set = np.zeros(cand.size, dtype=bool)
    in_set[0] = True
    order_score = np.full(cand.size, np.nan)
    order_score[0] = rel[0]
    for _ in range(1, k):
        red_sum += np.abs(Z.T @ Z[:, chosen[-1]]) / n
        q = rel / (red_sum / len(chosen) + 1e-3)
        q[in_set] = -np.inf
        j = int(np.argmax(q))
        chosen.append(j)
        in_set[j] = True
        order_score[j] = q[j]
    sel = cand[np.array(chosen)]
    rest = np.setdiff1d(_rank_from_scores(F), sel, assume_unique=False)
    rest = rest[np.argsort(-F[rest], kind="stable")]
    ranking = np.concatenate([sel, rest])
    scores = np.zeros(X.shape[1])
    scores[ranking] = np.linspace(1.0, 0.0, ranking.size)   # rank-based score
    return SelectorResult("mrmr", np.sort(sel), ranking, scores, {"prescreen": int(cand.size)})


# ---------------------------------------------------------------------- boruta
def boruta_select(
    X, y, estimator=None, max_iter: int = 30, alpha: float = 0.05, perc: float = 100.0,
    min_features: int = 3, include_tentative: bool = False, random_state=None, n_jobs=None,
) -> SelectorResult:
    """Boruta (Kursa & Rudnicki, 2010), implemented here to avoid an extra dependency.

    Each iteration appends a column-wise permuted copy ("shadow") of every
    still-undecided or confirmed feature, fits a tree ensemble and gives a hit to
    each real feature whose importance beats the ``perc``-th percentile of the
    shadow importances. Hits are tested with a Bonferroni-corrected binomial
    test (p0 = 0.5): significantly many hits -> confirmed, significantly few ->
    rejected. Rejected features leave the pool.

    Note: the permutation null assumes exchangeable columns; with strongly
    correlated features it is a heuristic, not a calibrated error guarantee.
    """
    seed = as_seed(random_state)
    rng = np.random.default_rng(seed)
    n, p = X.shape
    if estimator is None:
        estimator = _importance_model("rf", seed, n_jobs, for_boruta=True)

    status = np.zeros(p, dtype=int)          # 0 tentative, 1 confirmed, -1 rejected
    hits = np.zeros(p, dtype=int)
    imp_sum = np.zeros(p)
    imp_cnt = np.zeros(p)
    n_iter = 0
    for it in range(1, max_iter + 1):
        if not (status == 0).any():
            break
        n_iter = it
        active = np.flatnonzero(status >= 0)
        Xa = X[:, active]
        Xs = rng.permuted(Xa, axis=0)
        est = clone(estimator)
        if "random_state" in est.get_params():
            est.set_params(random_state=int(rng.integers(0, 2**31 - 1)))
        est.fit(np.hstack([Xa, Xs]), y)
        imp = np.asarray(est.feature_importances_, dtype=float)
        real, shadow = imp[: active.size], imp[active.size:]
        thr = np.percentile(shadow, perc)
        hits[active[real > thr]] += 1
        imp_sum[active] += real
        imp_cnt[active] += 1

        tent = np.flatnonzero(status == 0)
        p_hi = binom.sf(hits[tent] - 1, it, 0.5)       # P(hits >= observed)
        p_lo = binom.cdf(hits[tent], it, 0.5)          # P(hits <= observed)
        status[tent[p_hi < alpha / p]] = 1
        status[tent[p_lo < alpha / p]] = -1

    mean_imp = np.divide(imp_sum, np.maximum(imp_cnt, 1))
    # ranking: confirmed, then tentative, then rejected; ties by hit rate then importance
    key = status * 1e6 + hits / max(n_iter, 1) * 1e3 + mean_imp
    ranking = _rank_from_scores(key)
    chosen = np.flatnonzero(status == 1)
    if include_tentative:
        chosen = np.flatnonzero(status >= 0)
    if chosen.size < min_features:
        chosen = ranking[: min(min_features, p)]
    return SelectorResult(
        "boruta", np.sort(chosen), ranking, key,
        {"n_iter": n_iter, "n_confirmed": int((status == 1).sum()),
         "n_tentative": int((status == 0).sum()), "n_rejected": int((status == -1).sum())},
    )


# ------------------------------------------------------------------ dispatcher
def run_selector(spec: str, X, y, n_select="auto", random_state=None, n_jobs=None) -> SelectorResult:
    """Run one selector on (X, y). Results are memoised on the data content."""
    name = normalize_selector_name(spec)
    X = np.asarray(X)
    y = np.asarray(y)
    k = auto_n_select(X.shape[1]) if n_select in (None, "auto") else int(min(n_select, X.shape[1]))
    seed = as_seed(random_state)

    def compute():
        if name in MODEL_SELECTORS:
            res = _select_model_based(name, X, y, k, seed, n_jobs)
        elif name == "anova":
            res = _select_anova(X, y, k)
        elif name == "mutual_info":
            res = _select_mutual_info(X, y, k, seed)
        elif name == "mrmr":
            res = _select_mrmr(X, y, k)
        elif name.startswith("boruta_"):
            kind = name.split("_", 1)[1]
            res = boruta_select(
                X, y, estimator=_importance_model(kind, seed, n_jobs, for_boruta=True),
                random_state=seed, n_jobs=n_jobs)
        else:  # pragma: no cover
            raise ValueError(name)
        res.name = name
        return res

    key = ("selector", name, k, seed, array_digest(X, y))
    return MEMO.get(key, compute)
