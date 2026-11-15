"""Rank genes one at a time against survival, fast enough to redo inside every fold.

Decision D21. A penalized Cox cannot take forty thousand genes -- measured at
roughly the cube of the feature count, which puts the full matrix at about a
fortnight per fit. So the Cox arm is handed a declared number of genes, and
because choosing them is learning, the choice is remade inside each training
fold and never once over the whole cohort.

The ranking statistic is the Cox score test for a single covariate, which has a
closed form and vectorises across genes: one pass over the sorted times gives
the risk-set sums every gene needs. `tests/test_screening.py` checks it against
lifelines fitting the same genes one at a time.
"""

from __future__ import annotations

import numpy as np

#: Genes kept per fold. Declared, not tuned: tuning it would make the screen a
#: second place to search, which is what the pre-registration forbids.
SCREEN_SIZE = 300


def cox_score_statistic(
    x: np.ndarray, times: np.ndarray, events: np.ndarray
) -> np.ndarray:
    """Univariate Cox score statistic for every column of `x`.

    For one covariate the score at the null is

        U = sum over events of (x_i - mean of x over the risk set at t_i)
        V = sum over events of (variance of x over that risk set)

    and U^2 / V is the score test. Larger means more strongly associated,
    in either direction. Ties use the Breslow convention: every event sees the
    risk set of everyone still at risk at its own time.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(bool)

    order = np.argsort(-times, kind="stable")          # latest first
    x_sorted = x[order]
    t_sorted = times[order]
    e_sorted = events[order]

    # Walking from the latest time backwards, the risk set only grows, so a
    # running sum gives every risk set in one pass.
    n_at_risk = np.arange(1, len(t_sorted) + 1, dtype=np.float64)
    sum_x = np.cumsum(x_sorted, axis=0)
    sum_x2 = np.cumsum(x_sorted ** 2, axis=0)

    # Ties: everyone sharing a time must see the same risk set, which is the
    # one at the LAST position with that time in this ordering.
    last = np.zeros(len(t_sorted), dtype=int)
    start = 0
    for i in range(1, len(t_sorted) + 1):
        if i == len(t_sorted) or t_sorted[i] != t_sorted[start]:
            last[start:i] = i - 1
            start = i

    idx = last[e_sorted]
    if idx.size == 0:
        raise ValueError("no events; nothing to screen on")

    n = n_at_risk[idx][:, None]
    mean = sum_x[idx] / n
    var = sum_x2[idx] / n - mean ** 2

    u = np.sum(x_sorted[e_sorted] - mean, axis=0)
    v = np.sum(var, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(v > 0, u ** 2 / v, 0.0)
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def screen(
    x: np.ndarray, times: np.ndarray, events: np.ndarray, keep: int = SCREEN_SIZE
) -> np.ndarray:
    """Indices of the `keep` best-scoring columns, computed on these rows only.

    Ties are broken by column index so the result does not depend on sort
    implementation, which matters for a run that must reproduce byte for byte.
    """
    if keep < 1:
        raise ValueError(f"keep must be at least 1, got {keep}")
    scores = cox_score_statistic(x, times, events)
    keep = min(keep, x.shape[1])
    order = np.lexsort((np.arange(len(scores)), -scores))
    return np.sort(order[:keep])
