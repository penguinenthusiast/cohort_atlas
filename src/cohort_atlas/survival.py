"""Censoring-aware evaluation metrics, implemented here rather than imported.

Not by preference. The pre-registration names Uno's C and the time-dependent
Brier score, which `scikit-survival` supplies; every version of that package
depends on `ecos`, which publishes no usable wheel for this platform, and
building it fails on this machine's SDK. The metrics are therefore implemented
below and validated in `tests/test_survival.py` against lifelines and against
hand-computed cases. The pre-registered metrics are unchanged; only where the
code came from changed, and that is a disclosed deviation.

Both metrics reweight by the inverse probability of remaining uncensored, so
that patients who were observed for longer do not quietly dominate. The
censoring distribution is estimated on the TRAINING fold, never on the data
being scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepFunction:
    """A right-continuous step function, with its left limit available.

    Kaplan-Meier curves are right-continuous: the drop happens AT the event
    time. Inverse-probability weights for an event at time T need the value
    just BEFORE T, so both readings are offered explicitly rather than left to
    an off-by-one.
    """

    x: np.ndarray
    y: np.ndarray

    def __call__(self, t: np.ndarray | float) -> np.ndarray | float:
        """Value at t, counting a step exactly at t as already taken."""
        idx = np.searchsorted(self.x, t, side="right") - 1
        return np.where(idx < 0, 1.0, self.y[np.clip(idx, 0, len(self.y) - 1)])

    def before(self, t: np.ndarray | float) -> np.ndarray | float:
        """Value just before t, i.e. the left limit."""
        idx = np.searchsorted(self.x, t, side="left") - 1
        return np.where(idx < 0, 1.0, self.y[np.clip(idx, 0, len(self.y) - 1)])


def kaplan_meier(times: np.ndarray, events: np.ndarray) -> StepFunction:
    """Kaplan-Meier estimate of the survival function of `events`."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(bool)
    order = np.argsort(times, kind="stable")
    times, events = times[order], events[order]
    unique = np.unique(times[events])
    survival, running = [], 1.0
    for t in unique:
        at_risk = int(np.sum(times >= t))
        died = int(np.sum((times == t) & events))
        if at_risk > 0:
            running *= 1.0 - died / at_risk
        survival.append(running)
    if len(unique) == 0:
        return StepFunction(np.array([0.0]), np.array([1.0]))
    return StepFunction(unique, np.asarray(survival))


def censoring_distribution(times: np.ndarray, events: np.ndarray) -> StepFunction:
    """Kaplan-Meier of the CENSORING process: the event indicator is flipped."""
    return kaplan_meier(times, ~np.asarray(events).astype(bool))


def unos_c(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    risk: np.ndarray,
    tau: float | None = None,
) -> float:
    """Uno's concordance: the chance the model ranks the earlier death as higher risk.

    Comparable pairs are those where one patient's event is known to have come
    first. Each is weighted by 1 / G(T_i)^2, with G estimated on the training
    fold, which corrects the ordinary concordance for the fact that long
    follow-up is itself informative. Ties in risk score count a half.
    """
    test_times = np.asarray(test_times, dtype=float)
    test_events = np.asarray(test_events).astype(bool)
    risk = np.asarray(risk, dtype=float)
    g = censoring_distribution(train_times, train_events)

    index = np.flatnonzero(test_events)
    if tau is not None:
        index = index[test_times[index] <= tau]
    if index.size == 0:
        raise ValueError("no comparable pairs; concordance is undefined here")

    gi = np.asarray(g.before(test_times[index]), dtype=float)
    usable = gi > 0.0
    index, gi = index[usable], gi[usable]
    if index.size == 0:
        raise ValueError("no comparable pairs; concordance is undefined here")

    # One (events x patients) comparison matrix instead of a Python loop over
    # events. The loop version cost about a second per call, which a 2000-sample
    # bootstrap turns into half an hour.
    weight = (1.0 / (gi * gi))[:, None]
    ti = test_times[index][:, None]
    ri = risk[index][:, None]
    later = test_times[None, :] > ti
    ordered = np.where(risk[None, :] < ri, 1.0, np.where(risk[None, :] == ri, 0.5, 0.0))

    denominator = float(np.sum(weight * later))
    if denominator == 0.0:
        raise ValueError("no comparable pairs; concordance is undefined here")
    numerator = float(np.sum(weight * later * ordered))
    return numerator / denominator


def brier(
    train_times: np.ndarray,
    train_events: np.ndarray,
    test_times: np.ndarray,
    test_events: np.ndarray,
    survival_at_t: np.ndarray,
    t: float,
) -> float:
    """Time-dependent Brier score at one horizon, censoring-aware.

    Squared error between predicted survival probability and what happened,
    with each patient reweighted by their probability of still being under
    observation. Patients censored before `t` contribute nothing: they carry no
    information about whether they survived to `t`.
    """
    test_times = np.asarray(test_times, dtype=float)
    test_events = np.asarray(test_events).astype(bool)
    predicted = np.asarray(survival_at_t, dtype=float)
    g = censoring_distribution(train_times, train_events)

    g_at_t = float(np.asarray(g(t)))
    died_before = (test_times <= t) & test_events
    survived_past = test_times > t

    total = 0.0
    g_before = np.asarray(g.before(test_times), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        early = np.where(g_before > 0, (predicted ** 2) / g_before, 0.0)
    total += float(np.sum(early[died_before]))
    if g_at_t > 0:
        total += float(np.sum((1.0 - predicted[survived_past]) ** 2) / g_at_t)
    return total / len(test_times)
