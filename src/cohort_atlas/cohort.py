"""Join the snapshot at patient level and apply the declared eligibility rules.

Two properties matter more than the counts this produces.

One row per patient. A patient with two expression samples would have their
death counted twice, and nothing downstream could detect it, so the join stops
rather than aggregating.

Rules are evaluated independently of gate order. Plan 01 recorded a real
instance of why: the follow-up rule appears to drop nobody, but only because
the one patient with zero follow-up (MB-0284) is removed first by the covariate
gate. Run the gates in the other order and the audit tells a different story
about identical data. So every rule is also evaluated against the full
snapshot, and the audit reports which rules WOULD have fired.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from .errors import DuplicateSampleError, InconsistentOutcomeError

#: The declared vocabulary for the survival status. Anything else stops the
#: audit instead of defaulting to censored, which would turn deaths into
#: survivors silently.
OS_VOCABULARY: dict[str, bool] = {"0:LIVING": False, "1:DECEASED": True}

#: Cause of death, used only for the declared secondary endpoint (D2).
VITAL_VOCABULARY: frozenset[str] = frozenset(
    {"Living", "Died of Disease", "Died of Other Causes"}
)

SURVIVAL_FIELDS: tuple[str, ...] = ("OS_STATUS", "OS_MONTHS")

#: The covariates the agreed clinical baseline uses (D4). With the two survival
#: fields these are the nine fields a patient needs to be eligible.
#:
#: The supplied ``NPI`` column is deliberately absent (decision D12). M1 found it
#: does not follow the published definition, so the baseline rebuilds the index
#: from its inputs instead; gating on a column nothing uses would be incoherent.
#: It is missing for no patient in the pool, so dropping it changes no count.
BASELINE_COVARIATES: tuple[str, ...] = (
    "AGE_AT_DIAGNOSIS",
    "LYMPH_NODES_EXAMINED_POSITIVE",
    "ER_IHC",
    "HER2_SNP6",
    "CHEMOTHERAPY",
    "HORMONE_THERAPY",
    "RADIO_THERAPY",
)

REQUIRED_FIELDS: tuple[str, ...] = SURVIVAL_FIELDS + BASELINE_COVARIATES

#: Sample-level attributes carried through for the NPI rebuild (D5).
SAMPLE_FIELDS: tuple[str, ...] = ("GRADE", "TUMOR_SIZE")

#: What the published clinical index is computed from. A patient needs all three,
#: present and in range, before a baseline can score them (D12).
INDEX_INPUTS: tuple[str, ...] = (
    "GRADE",
    "TUMOR_SIZE",
    "LYMPH_NODES_EXAMINED_POSITIVE",
)

_MISSING = (None, "", "NA", "NaN")


def present(value: object) -> bool:
    return value not in _MISSING


def _number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass
class Record:
    """One patient, with their clinical attributes and expression membership."""

    patient_id: str
    attributes: dict[str, str]
    has_expression: bool

    def get(self, key: str) -> str | None:
        return self.attributes.get(key)

    @property
    def os_months(self) -> float | None:
        return _number(self.attributes.get("OS_MONTHS"))

    @property
    def died(self) -> bool | None:
        return OS_VOCABULARY.get(self.attributes.get("OS_STATUS", ""))

    @property
    def acquisition_cohort(self) -> str:
        return self.attributes.get("COHORT") or "unrecorded"


@dataclass(frozen=True)
class Rule:
    """One eligibility rule, evaluable on its own."""

    name: str
    label: str
    passes: Callable[[Record], bool]


RULES: tuple[Rule, ...] = (
    Rule(
        "has_survival_record",
        "With an overall-survival record",
        lambda r: all(present(r.get(f)) for f in SURVIVAL_FIELDS),
    ),
    Rule(
        "has_expression",
        "And expression on the same patient",
        lambda r: r.has_expression,
    ),
    Rule(
        "has_required_fields",
        "And all nine required fields",
        lambda r: all(present(r.get(f)) for f in REQUIRED_FIELDS),
    ),
    # A missing follow-up time is the survival-record rule's business, not this
    # one's. Folding the two together would let this rule claim 529 patients and
    # hide the single row it actually exists to catch.
    Rule(
        "positive_follow_up",
        "And strictly positive follow-up",
        lambda r: r.os_months is None or r.os_months > 0.0,
    ),
)


@dataclass
class CohortBuild:
    """Everything the audit needs, and nothing it has to recompute."""

    records: list[Record]
    eligible: list[Record]
    flow: list[dict] = field(default_factory=list)
    dispositions: dict[str, list[str]] = field(default_factory=dict)
    independent: dict[str, list[str]] = field(default_factory=dict)

    @property
    def n_total(self) -> int:
        return len(self.records)

    @property
    def n_eligible(self) -> int:
        return len(self.eligible)


def _validate(records: list[Record]) -> None:
    """Hard checks. These raise, because the alternative is a plausible wrong report."""
    for record in records:
        status = record.attributes.get("OS_STATUS")
        if present(status):
            if status not in OS_VOCABULARY:
                raise InconsistentOutcomeError(
                    f"{record.patient_id}: OS_STATUS {status!r} is outside the declared "
                    f"vocabulary {sorted(OS_VOCABULARY)}. Refusing to guess."
                )
            if not present(record.attributes.get("OS_MONTHS")):
                raise InconsistentOutcomeError(
                    f"{record.patient_id}: OS_STATUS is {status!r} but OS_MONTHS is missing. "
                    "A death with no time cannot be censored silently."
                )
            if record.os_months is None:
                raise InconsistentOutcomeError(
                    f"{record.patient_id}: OS_MONTHS "
                    f"{record.attributes.get('OS_MONTHS')!r} is not a number."
                )
        vital = record.attributes.get("VITAL_STATUS")
        if present(vital) and vital not in VITAL_VOCABULARY:
            raise InconsistentOutcomeError(
                f"{record.patient_id}: VITAL_STATUS {vital!r} is outside the declared "
                f"vocabulary {sorted(VITAL_VOCABULARY)}."
            )


def join(
    patient_clinical: list[dict],
    sample_clinical: list[dict],
    samples: list[dict],
    mrna_sample_ids: list[str],
) -> list[Record]:
    """Join clinical attributes to expression membership, one row per patient."""
    patient_attributes: dict[str, dict[str, str]] = defaultdict(dict)
    for row in patient_clinical:
        patient_attributes[row["patientId"]][row["clinicalAttributeId"]] = row["value"]

    sample_attributes: dict[str, dict[str, str]] = defaultdict(dict)
    for row in sample_clinical:
        sample_attributes[row["sampleId"]][row["clinicalAttributeId"]] = row["value"]

    sample_to_patient = {s["sampleId"]: s["patientId"] for s in samples}

    # Expression membership, and the uniqueness assertion that protects the join.
    expression_samples: dict[str, list[str]] = defaultdict(list)
    for sample_id in mrna_sample_ids:
        patient_id = sample_to_patient.get(sample_id)
        if patient_id is None:
            raise DuplicateSampleError(
                f"expression sample {sample_id!r} maps to no patient in the snapshot"
            )
        expression_samples[patient_id].append(sample_id)

    duplicated = {p: s for p, s in expression_samples.items() if len(s) > 1}
    if duplicated:
        shown = ", ".join(f"{p} ({', '.join(sorted(s))})" for p, s in sorted(duplicated.items())[:5])
        raise DuplicateSampleError(
            f"{len(duplicated)} patient(s) carry more than one expression sample: {shown}. "
            "Aggregating would count one death twice, so the join stops here."
        )

    samples_of_patient: dict[str, list[str]] = defaultdict(list)
    for sample_id, owner in sample_to_patient.items():
        samples_of_patient[owner].append(sample_id)

    records: list[Record] = []
    for patient_id in sorted(patient_attributes):
        attributes = dict(patient_attributes[patient_id])
        # Sample-level fields the NPI rebuild needs. Sorted so that a patient
        # with several samples resolves the same way on every run.
        for sample_id in sorted(samples_of_patient.get(patient_id, ())):
            for key in SAMPLE_FIELDS:
                value = sample_attributes.get(sample_id, {}).get(key)
                if present(value):
                    attributes.setdefault(key, value)
        records.append(
            Record(
                patient_id=patient_id,
                attributes=attributes,
                has_expression=bool(expression_samples.get(patient_id)),
            )
        )
    _validate(records)
    return records


def index_inputs_usable(record: Record) -> bool:
    """Can the published clinical index be rebuilt for this patient? (D12)

    Presence is not enough: a grade outside 1-3 or a non-positive tumour size
    cannot go into the index, and silently coercing either would invent a value.
    """
    grade = _number(record.get("GRADE"))
    size = _number(record.get("TUMOR_SIZE"))
    nodes = _number(record.get("LYMPH_NODES_EXAMINED_POSITIVE"))
    if None in (grade, size, nodes):
        return False
    return size > 0 and 1 <= grade <= 3 and nodes >= 0


def model_cohort(build: CohortBuild) -> list[Record]:
    """The patients a clinical baseline can actually score (decision D12).

    Deliberately a separate step from :func:`build`. The analysis cohort answers
    "who is eligible for this study"; this answers "who can this particular model
    score". Keeping them apart means M1's reported flow stays true as written,
    and the cost of the index requirement is visible as its own number rather
    than folded into an earlier gate.
    """
    return [record for record in build.eligible if index_inputs_usable(record)]


def build(
    patient_clinical: list[dict],
    sample_clinical: list[dict],
    samples: list[dict],
    mrna_sample_ids: list[str],
) -> CohortBuild:
    """Join, gate, and record both the ordered flow and the independent rule results."""
    records = join(patient_clinical, sample_clinical, samples, mrna_sample_ids)

    surviving = list(records)
    flow = [{"rule": None, "label": "All METABRIC patients in cBioPortal",
             "remaining": len(surviving), "dropped": 0}]
    dispositions: dict[str, list[str]] = {}
    for rule in RULES:
        kept, dropped = [], []
        for record in surviving:
            (kept if rule.passes(record) else dropped).append(record)
        for record in dropped:
            dispositions.setdefault(record.patient_id, []).append(rule.name)
        flow.append(
            {"rule": rule.name, "label": rule.label,
             "remaining": len(kept), "dropped": len(dropped)}
        )
        surviving = kept

    # The same rules against the FULL snapshot, so gate order cannot hide one.
    independent = {
        rule.name: sorted(r.patient_id for r in records if not rule.passes(r))
        for rule in RULES
    }

    return CohortBuild(
        records=records,
        eligible=surviving,
        flow=flow,
        dispositions=dispositions,
        independent=independent,
    )
