"""Ensemble diversity measured on out-of-fold predictions."""
from __future__ import annotations

import numpy as np


def diversity_report(oof, y_idx) -> dict:
    """Pairwise diversity of view models (binary or multiclass).

    mean_error_corr   mean pairwise Pearson correlation of residuals (1[y] - p_true);
                      lower = views make more different mistakes
    mean_disagreement mean pairwise rate of different argmax predictions
    """
    P = np.asarray(oof, dtype=float)                 # (V, n, K)
    V, n, _ = P.shape
    if V < 2:
        return {"n_views": int(V), "mean_error_corr": float("nan"), "mean_disagreement": float("nan")}
    resid = 1.0 - P[:, np.arange(n), y_idx]          # (V, n)
    pred = P.argmax(axis=2)
    cors, dis = [], []
    for i in range(V):
        for j in range(i + 1, V):
            a, b = resid[i], resid[j]
            if a.std() > 0 and b.std() > 0:
                cors.append(float(np.corrcoef(a, b)[0, 1]))
            dis.append(float(np.mean(pred[i] != pred[j])))
    return {
        "n_views": int(V),
        "mean_error_corr": float(np.mean(cors)) if cors else float("nan"),
        "mean_disagreement": float(np.mean(dis)),
    }
