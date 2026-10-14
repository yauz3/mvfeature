"""Ranking metrics used inside the package (fusion, pruning, bootstrap).

``average_precision`` reproduces sklearn.metrics.average_precision_score exactly
(ties are handled per distinct score threshold) but is vectorised and cheap, so
it can be called thousands of times in weight searches and bootstraps.
"""
from __future__ import annotations

import numpy as np


def average_precision(y, s) -> float:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # last index of every distinct score = threshold boundaries
    last = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def roc_auc(y, s) -> float:
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def group_rows(y, groups, min_size: int = 2):
    """Row-index arrays of the groups that contain both classes."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    bounds = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1], True])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = order[a:b]
        s = int(y[rows].sum())
        if len(rows) >= min_size and 0 < s < len(rows):
            out.append(rows)
    return out


def group_average_precision(y, s, rows_list) -> float:
    """Mean of per-group AP over pre-computed groups (see ``group_rows``)."""
    if not rows_list:
        return float("nan")
    y = np.asarray(y)
    s = np.asarray(s)
    return float(np.mean([average_precision(y[r], s[r]) for r in rows_list]))
