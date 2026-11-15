"""Are the predicted probabilities right, not just in the right order?

Decision D30. Concordance asks whether patients are ranked correctly. A model
can rank perfectly and still say everyone has a 50% chance, and concordance
would call that excellent. Calibration is the check that catches it.

Measured by sorting patients on predicted risk, cutting into deciles, and
comparing each decile's mean prediction with what actually happened in it --
estimated with a Kaplan-Meier curve so censored patients count for as long as
they were observed.

Nothing is corrected. Recalibrating on the held-out site would use the outcomes
being predicted, which is the whole thing a transport test exists to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import UnsupportedHorizonError
from .survival import kaplan_meier

#: Below this many patients a decile gets no point on the curve. A calibration
#: plot with a handful of patients per point is a suggestion, not a measurement.
MIN_PER_DECILE = 10
DECILES = 10


@dataclass(frozen=True)
class Bin:
    index: int
    n: int
    predicted: float
    observed: float | None
    reason: str | None = None


def deciles(
    times: np.ndarray,
    events: np.ndarray,
    predicted_survival: np.ndarray,
    horizon: float,
    n_bins: int = DECILES,
    min_per_bin: int = MIN_PER_DECILE,
) -> list[Bin]:
    """Predicted against observed survival at the horizon, by predicted-risk bin."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events).astype(bool)
    predicted = np.asarray(predicted_survival, dtype=float)
    if len(times) != len(predicted):
        raise ValueError(f"{len(times)} patients against {len(predicted)} predictions")
    if n_bins < 2:
        raise ValueError(f"need at least two bins, got {n_bins}")

    order = np.argsort(predicted, kind="stable")
    groups = np.array_split(order, n_bins)
    bins: list[Bin] = []
    for i, group in enumerate(groups):
        if len(group) < min_per_bin:
            bins.append(Bin(i, len(group), float(predicted[group].mean()) if len(group) else float("nan"),
                            None, f"only {len(group)} patients, below the declared minimum "
                                  f"of {min_per_bin}"))
            continue
        curve = kaplan_meier(times[group], events[group])
        observed = float(np.asarray(curve(horizon)))
        bins.append(Bin(i, len(group), float(predicted[group].mean()), observed))
    return bins


def calibration_error(bins: list[Bin]) -> float:
    """Mean absolute gap between predicted and observed, over scorable bins.

    A single summary of the curve, reported beside it rather than instead of it:
    one number cannot show which end of the risk range the model gets wrong.
    """
    usable = [b for b in bins if b.observed is not None]
    if not usable:
        raise UnsupportedHorizonError("no decile had enough patients to score")
    return float(np.mean([abs(b.predicted - b.observed) for b in usable]))


def render(bins: list[Bin], title: str) -> list[str]:
    """Markdown for one calibration table, with the bin sizes shown."""
    out = [f"**{title}**", "", "| Bin | Patients | Mean predicted | Observed | Gap |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for b in bins:
        if b.observed is None:
            out.append(f"| {b.index + 1} | {b.n} | — | — | {b.reason} |")
        else:
            out.append(f"| {b.index + 1} | {b.n} | {b.predicted:.3f} | {b.observed:.3f} "
                       f"| {b.predicted - b.observed:+.3f} |")
    usable = [b for b in bins if b.observed is not None]
    if usable:
        out += ["", f"Mean absolute gap over {len(usable)} scorable bins: "
                    f"{calibration_error(bins):.3f}. Bin sizes are shown because a curve "
                    "drawn from a handful of patients per point looks smoother than it is."]
    out.append("")
    return out
