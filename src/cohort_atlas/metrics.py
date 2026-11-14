"""Estimates that cannot be stated without their uncertainty.

The pre-registration's headline rule says a metric is never published as a bare
point. This module makes that structural rather than a matter of remembering:
an :class:`Estimate` cannot be constructed without an interval, so there is no
value a report writer could accidentally print on its own.

The bootstrap here is deliberately generic over the scoring function. The
survival metrics themselves arrive with the M2 libraries; the resampling,
the pairing and the interval are plain Python and are tested without them.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Callable, Sequence

#: Declared once, recorded in the report, and not varied to see what happens.
BOOTSTRAP_SEED = 20261114
BOOTSTRAP_RESAMPLES = 2000
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Estimate:
    """A number and the interval it came with. There is no constructor without one."""

    point: float
    low: float
    high: float
    label: str = ""
    resamples: int = 0

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"interval is inverted: {self.low} to {self.high}")
        if not self.low <= self.point <= self.high:
            raise ValueError(
                f"point estimate {self.point} lies outside its interval "
                f"{self.low} to {self.high}"
            )

    @property
    def spans_zero(self) -> bool:
        """True when the interval admits no difference. Published as readily as not."""
        return self.low <= 0.0 <= self.high

    def format(self, places: int = 3) -> str:
        return (
            f"{self.point:.{places}f} "
            f"({int(CONFIDENCE * 100)}% CI {self.low:.{places}f} to {self.high:.{places}f})"
        )

    def __str__(self) -> str:
        return self.format()


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, so the interval does not depend on numpy."""
    if not values:
        raise ValueError("no values to take a percentile of")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def bootstrap(
    score: Callable[[list[str]], float | None],
    patient_ids: Sequence[str],
    *,
    label: str = "",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> Estimate:
    """Resample patients with replacement and recompute `score` on each resample.

    For a paired comparison, `score` returns the DIFFERENCE between two models on
    the given patients. Resampling the patients rather than the two scores is what
    makes the interval an interval for the difference, which is the only quantity
    the headline rule allows to be published.

    A resample on which the score is undefined (too few events, say) is skipped
    and counted, rather than being silently treated as zero.
    """
    ids = list(patient_ids)
    if len(ids) < 2:
        raise ValueError(f"cannot bootstrap {len(ids)} patients")
    point = score(ids)
    if point is None:
        raise ValueError("the score is undefined on the full cohort")

    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(resamples):
        sampled = [ids[rng.randrange(len(ids))] for _ in range(len(ids))]
        value = score(sampled)
        if value is not None:
            values.append(value)
    if len(values) < resamples // 2:
        raise ValueError(
            f"the score was undefined on {resamples - len(values)} of {resamples} "
            "resamples; the interval would not mean anything"
        )
    tail = (1.0 - confidence) / 2.0
    low = percentile(values, tail)
    high = percentile(values, 1.0 - tail)
    # A resample distribution can sit entirely to one side of the observed value;
    # widening to include it is honest, and keeps Estimate's invariant true.
    return Estimate(
        point=point,
        low=min(low, point),
        high=max(high, point),
        label=label,
        resamples=len(values),
    )


def median_and_spread(values: Sequence[float]) -> tuple[float, float, float]:
    """Median with its quartiles, for describing a distribution rather than an estimate."""
    ordered = sorted(values)
    quartiles = statistics.quantiles(ordered, n=4) if len(ordered) >= 4 else [ordered[0]] * 3
    return statistics.median(ordered), quartiles[0], quartiles[2]
