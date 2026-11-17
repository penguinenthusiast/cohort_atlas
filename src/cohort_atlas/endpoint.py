"""The endpoints this project is allowed to score, as objects rather than flags.

Decision D41. The pre-registration declared two endpoints in milestone 1:
overall survival as the primary, and disease-specific survival as a secondary
whose job is to quantify how much the other-cause deaths dilute the primary.
Milestone 5 is the first thing to fit a model on the second one.

An endpoint is a small named object and not a boolean, on purpose. The event
definition is consumed in five places -- the model fit, the metric, the
bootstrap, the per-fold support check and the report -- and a boolean has to
be threaded correctly to all five. M3's most expensive defect was one array
reaching a calculation meant for another, and this is the same class of
mistake prevented structurally: the five places receive the same object or
none of them do.

What this module does NOT do is decide how the other deaths are handled
downstream. Under :data:`DISEASE_SPECIFIC` a death from another cause is a
censoring at its own time, which is decision D42's straightforward reading and
is explicitly NOT a competing-risks analysis -- the pre-registration
acknowledges competing risks and declines to model them. The assumption that
reading carries is stated wherever the figure is reported, including that it
sits inside the metric weights: Uno's C and the Brier score are weighted by
the inverse probability of remaining uncensored, and under this endpoint that
distribution contains every other-cause death rather than administrative
follow-up alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .cohort import OS_VOCABULARY, VITAL_VOCABULARY, Record, present
from .errors import InconsistentOutcomeError, ProtocolError

#: The cause strings that mean a death, as opposed to "Living". Derived from the
#: declared vocabulary rather than written out again, so a vocabulary change
#: cannot leave a stale copy here.
DEATH_CAUSES: frozenset[str] = frozenset(VITAL_VOCABULARY) - {"Living"}

#: What `VITAL_STATUS` says for a patient who was alive at last contact.
LIVING = "Living"

#: Decision D43. A death whose cause is unrecorded can be neither an event nor a
#: plain censoring without inventing something, so it is censored at its own
#: time AND guarded: if one ever falls on or before a horizon being scored, the
#: run stops rather than inheriting a choice that happened to be free.
UNRECORDED = "unrecorded"


def cause(record: Record) -> str:
    """The recorded cause of death, or ``unrecorded``. Never guessed."""
    value = record.get("VITAL_STATUS")
    return value if present(value) else UNRECORDED


@dataclass(frozen=True)
class Endpoint:
    """One event definition over the cohort's single time scale.

    ``time`` is always ``OS_MONTHS`` from diagnosis. Only what counts as an
    event changes, and everything that is not an event is a censoring at the
    patient's own last observed time.
    """

    key: str
    label: str
    #: Prose for the report: what a patient who is not an event is censored at.
    censoring: str
    #: True when this patient's row is an event for this endpoint.
    is_event: Callable[[Record], bool]
    #: False for an endpoint that exists only as a control (D48).
    reportable: bool = True

    def event(self, record: Record) -> int:
        return int(bool(self.is_event(record)))

    def events(self, records: list[Record]) -> list[int]:
        return [self.event(r) for r in records]

    def count(self, records: list[Record], horizon: float | None = None) -> int:
        """Events, optionally only those observed on or before a horizon."""
        return sum(
            1
            for r in records
            if self.event(r) and (horizon is None or (r.os_months or 0.0) <= horizon)
        )


def _died_of(wanted: str) -> Callable[[Record], bool]:
    def predicate(record: Record) -> bool:
        return cause(record) == wanted
    return predicate


#: The primary (D2). Fully observed, hides no modelling choice, and diluted.
OVERALL = Endpoint(
    key="os",
    label="overall survival",
    censoring="last contact",
    is_event=lambda record: bool(record.died),
)

#: The declared secondary (D2). The endpoint this milestone exists to run.
DISEASE_SPECIFIC = Endpoint(
    key="dss",
    label="disease-specific survival",
    censoring="last contact, or death from another cause",
    is_event=_died_of("Died of Disease"),
)

#: Decision D48. A control, never a result: a signature of tumour biology has no
#: reason to predict death from other causes, so an increment here should sit
#: near the noise floor. If it does not, what the pipeline adds is not tumour
#: biology, and the dilution account this project has given since M1 fails.
OTHER_CAUSE = Endpoint(
    key="other",
    label="other-cause mortality",
    censoring="last contact, or death from the disease",
    is_event=_died_of("Died of Other Causes"),
    reportable=False,
)

ENDPOINTS: dict[str, Endpoint] = {e.key: e for e in (OVERALL, DISEASE_SPECIFIC, OTHER_CAUSE)}

#: The default everywhere. Every existing command and committed report has to
#: reproduce unchanged, so the new work can only ever be additive.
PRIMARY = OVERALL


def get(key: str) -> Endpoint:
    try:
        return ENDPOINTS[key]
    except KeyError:
        raise ProtocolError(
            f"{key!r} is not a declared endpoint. The pre-registration declares "
            f"{sorted(ENDPOINTS)}; adding another is a disclosed deviation, not a flag."
        ) from None


def check_consistent(records: list[Record]) -> None:
    """Decision D41. Refuse any patient whose two outcome fields contradict.

    `OS_STATUS` and `VITAL_STATUS` are entered from different sources and can
    disagree. Where they do, neither can define an event, and an analysis built
    on one of them silently picks a side. Measured at zero disagreements across
    all 1,793 model-cohort patients on 16 November 2026 -- which is why this
    check exists: a future snapshot could introduce one, and nothing else in the
    pipeline would notice.
    """
    for record in records:
        status = record.get("OS_STATUS")
        if not present(status) or status not in OS_VOCABULARY:
            continue
        died = OS_VOCABULARY[status]
        recorded = cause(record)
        if recorded == UNRECORDED:
            continue
        if died and recorded == LIVING:
            raise InconsistentOutcomeError(
                f"{record.patient_id}: OS_STATUS is {status!r} but VITAL_STATUS is "
                f"{LIVING!r}. One of the two fields is wrong and nothing downstream "
                "could tell which, so the endpoint cannot be derived."
            )
        if not died and recorded in DEATH_CAUSES:
            raise InconsistentOutcomeError(
                f"{record.patient_id}: OS_STATUS is {status!r} but VITAL_STATUS is "
                f"{recorded!r}. A patient cannot be both alive at last contact and "
                "dead of a recorded cause."
            )


def check_unrecorded_causes(records: list[Record], horizons) -> list[str]:
    """Decision D43. A death with no cause, inside a scoring window, stops the run.

    `MB-5130` is the only such death in this snapshot and it sits at 255.0
    months, past every horizon this project scores, so censoring it changes no
    reported figure -- the patient is at risk throughout both windows whichever
    way the row is read. That is a fact about this snapshot and not a licence to
    ignore the row type, so the case that WOULD matter is refused here.

    Returns the patient ids that were censored this way, for the report.
    """
    horizons = [horizons] if isinstance(horizons, (int, float)) else list(horizons)
    latest = max(horizons)
    censored, inside = [], []
    for record in records:
        if cause(record) != UNRECORDED:
            continue
        if not record.died:
            continue
        censored.append(record.patient_id)
        if (record.os_months or 0.0) <= latest:
            inside.append(f"{record.patient_id} at {record.os_months:.1f} months")
    if inside:
        raise InconsistentOutcomeError(
            f"{len(inside)} death(s) with no recorded cause fall on or before the "
            f"{latest:.0f}-month horizon: {', '.join(sorted(inside)[:5])}. Each has to "
            "be called an event or a censoring, and either choice invents something. "
            "D43 censored the one death in the original snapshot because it sat past "
            "every horizon and the choice was free. It is not free here. Decide it "
            "deliberately and record it as a disclosed deviation."
        )
    return sorted(censored)


def support(
    records: list[Record],
    assignment=None,
    horizons: tuple[int, ...] = (60, 120),
) -> dict:
    """Everything the secondary's report needs about this cohort, and nothing fitted.

    The dilution table, the per-fold event counts that justify reusing a split
    stratified on a different event (D44), and the per-site cause coding that
    justifies refusing a transport test on this endpoint (D49). Computed, never
    typed: the report states these figures and `tests/test_plan06_figures.py`
    recomputes them from the snapshot.
    """
    disease = [r for r in records if cause(r) == "Died of Disease"]
    other = [r for r in records if cause(r) == "Died of Other Causes"]
    deaths = [r for r in records if r.died]

    def by(window, rows):
        return sum(1 for r in rows if (r.os_months or 0.0) <= window)

    windows = [{
        "label": "All follow-up",
        "deaths": len(deaths),
        "disease": len(disease),
        "other": len(other),
        "share": 100 * len(other) / (len(disease) + len(other)),
    }]
    for horizon in horizons:
        d, o = by(horizon, disease), by(horizon, other)
        windows.append({
            "label": f"By {horizon} months",
            "deaths": by(horizon, deaths),
            "disease": d,
            "other": o,
            "share": 100 * o / (d + o) if (d + o) else float("nan"),
        })

    sites: dict[str, dict] = {}
    for record in records:
        entry = sites.setdefault(
            record.acquisition_cohort,
            {"n": 0, "disease": 0, "other": 0, "disease_at_horizon": 0},
        )
        entry["n"] += 1
        if cause(record) == "Died of Disease":
            entry["disease"] += 1
            if (record.os_months or 0.0) <= horizons[0]:
                entry["disease_at_horizon"] += 1
        elif cause(record) == "Died of Other Causes":
            entry["other"] += 1
    for entry in sites.values():
        classified = entry["disease"] + entry["other"]
        entry["share"] = 100 * entry["other"] / classified if classified else float("nan")

    per_fold: dict[int, dict] = {}
    if assignment is not None:
        for record in records:
            fold = assignment.folds[record.patient_id]
            entry = per_fold.setdefault(fold, {"n": 0, "events": 0, "at_horizon": 0})
            entry["n"] += 1
            if cause(record) == "Died of Disease":
                entry["events"] += 1
                if (record.os_months or 0.0) <= horizons[0]:
                    entry["at_horizon"] += 1

    return {
        "n": len(records),
        "windows": windows,
        "sites": dict(sorted(sites.items())),
        "per_fold": dict(sorted(per_fold.items())),
        "censored_before": {
            horizon: {
                "overall": sum(
                    1 for r in records
                    if not r.died and (r.os_months or 0.0) <= horizon
                ),
                "disease_specific": sum(
                    1 for r in records
                    if cause(r) != "Died of Disease" and (r.os_months or 0.0) <= horizon
                ),
            }
            for horizon in horizons
        },
        "unrecorded": check_unrecorded_causes(records, horizons),
    }
