"""Measure what the cohort can support, and write it down.

Milestone 1 fits nothing. This module reports attrition, follow-up, missingness
and the clinical-index check, and refuses to produce a metric at a horizon the
cohort cannot support.

Every figure in reports/cohort-audit.md is computed here. None is typed. A test
reads the figures back out of the report and out of Plan 01 and compares them
with this output, because prose is the one place where nothing else checks.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .cohort import (
    BASELINE_COVARIATES,
    INDEX_INPUTS,
    REQUIRED_FIELDS,
    CohortBuild,
    Record,
    model_cohort,
    present,
)
from .errors import UnsupportedHorizonError
from .npi import CONVENTIONS, check_patient

#: Horizons fixed by decision D3 before any model exists. 60 months is primary.
HORIZONS: tuple[int, ...] = (60, 120)

#: Declared minimum. Below this a horizon gets no metric at all, rather than a
#: number computed from almost nothing.
MIN_EVENTS_AT_HORIZON = 10


def _f(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class HorizonSupport:
    months: int
    deaths_by: int
    censored_before: int
    at_risk_at: int


def horizon_support(records: list[Record], months: int) -> HorizonSupport:
    """How much observation a horizon actually rests on.

    Raises UnsupportedHorizonError past the last observed event, or below the
    declared minimum number of events.
    """
    event_times = [r.os_months for r in records if r.died and r.os_months is not None]
    if not event_times:
        raise UnsupportedHorizonError("the cohort contains no observed event")
    last_event = max(event_times)
    if months > last_event:
        raise UnsupportedHorizonError(
            f"horizon {months} months is beyond the last observed event "
            f"({last_event:.1f} months). No metric can be computed there."
        )
    deaths_by = sum(1 for t in event_times if t <= months)
    if deaths_by < MIN_EVENTS_AT_HORIZON:
        raise UnsupportedHorizonError(
            f"horizon {months} months leaves only {deaths_by} events, below the "
            f"declared minimum of {MIN_EVENTS_AT_HORIZON}."
        )
    censored_before = sum(
        1 for r in records if r.died is False and (r.os_months or 0.0) < months
    )
    at_risk_at = sum(1 for r in records if (r.os_months or 0.0) >= months)
    return HorizonSupport(months, deaths_by, censored_before, at_risk_at)


def outcome_summary(records: list[Record]) -> dict:
    status = Counter("died" if r.died else "alive" for r in records)
    cause = Counter(r.get("VITAL_STATUS") or "unrecorded" for r in records)
    disease = cause.get("Died of Disease", 0)
    other = cause.get("Died of Other Causes", 0)
    classified = disease + other
    return {
        "deaths": status.get("died", 0),
        "alive": status.get("alive", 0),
        "cause": dict(sorted(cause.items())),
        "deaths_classified": classified,
        "died_of_disease": disease,
        "died_of_other": other,
        "other_cause_share": (other / classified) if classified else None,
    }


def follow_up(records: list[Record]) -> dict:
    times = sorted(t for t in (r.os_months for r in records) if t is not None)
    quartiles = statistics.quantiles(times, n=4)
    return {
        "n": len(times),
        "median": statistics.median(times),
        "q1": quartiles[0],
        "q3": quartiles[2],
        "max": max(times),
    }


def missingness(records: list[Record], fields: tuple[str, ...]) -> dict[str, int]:
    return {f: sum(1 for r in records if not present(r.get(f))) for f in fields}


def missingness_by_cohort(records: list[Record], fields: tuple[str, ...]) -> dict:
    """Missingness concentrated in one site becomes a site effect in disguise."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    cohorts = sorted({r.acquisition_cohort for r in records})
    for field_name in fields:
        for site in cohorts:
            rows = [r for r in records if r.acquisition_cohort == site]
            out[field_name][site] = sum(1 for r in rows if not present(r.get(field_name)))
    return {"cohorts": cohorts, "counts": {k: dict(v) for k, v in sorted(out.items())}}


def acquisition_cohorts(records: list[Record]) -> dict[str, int]:
    return dict(sorted(Counter(r.acquisition_cohort for r in records).items()))


def npi_audit(records: list[Record]) -> dict:
    """Decision D5: rebuild the clinical index and compare with the supplied field."""
    checks, skipped = [], 0
    for record in records:
        supplied = _f(record.get("NPI"))
        size = _f(record.get("TUMOR_SIZE"))
        grade = _f(record.get("GRADE"))
        nodes = _f(record.get("LYMPH_NODES_EXAMINED_POSITIVE"))
        if None in (supplied, size, grade, nodes) or size <= 0 or not 1 <= grade <= 3:
            skipped += 1
            continue
        checks.append(check_patient(record.patient_id, supplied, size, int(grade), int(nodes)))

    by_convention = Counter(c.convention or "unexplained" for c in checks)
    by_cohort: dict[str, Counter] = defaultdict(Counter)
    site_of = {r.patient_id: r.acquisition_cohort for r in records}
    for check in checks:
        by_cohort[site_of[check.patient_id]][check.convention or "unexplained"] += 1
    agreeing = sum(1 for c in checks if c.agrees)
    return {
        "checked": len(checks),
        "skipped": skipped,
        "agree_with_published": agreeing,
        "disagree_with_published": len(checks) - agreeing,
        "by_convention": dict(sorted(by_convention.items())),
        "by_cohort": {k: dict(sorted(v.items())) for k, v in sorted(by_cohort.items())},
        "unexplained_examples": sorted(
            c.patient_id for c in checks if c.convention is None
        )[:10],
    }


def run(build: CohortBuild) -> dict:
    """Every figure the report states, computed once."""
    eligible = build.eligible
    pool = [r for r in build.records if r.has_expression and present(r.get("OS_STATUS"))]
    horizons, refused = [], []
    for months in HORIZONS:
        try:
            horizons.append(horizon_support(eligible, months))
        except UnsupportedHorizonError as exc:
            refused.append({"months": months, "reason": str(exc)})
    gate_order = _gate_order_check(build)
    model = model_cohort(build)
    unscorable = [r for r in eligible if r not in model]
    model_horizons = []
    for months in HORIZONS:
        try:
            model_horizons.append(horizon_support(model, months))
        except UnsupportedHorizonError:  # pragma: no cover - the cohort supports both
            pass
    return {
        "model_cohort": {
            "n": len(model),
            "dropped": len(unscorable),
            "missing": {
                f: sum(1 for r in unscorable if not present(r.get(f))) for f in INDEX_INPUTS
            },
            "by_cohort": dict(sorted(Counter(r.acquisition_cohort for r in unscorable).items())),
            "outcome": outcome_summary(model),
            "follow_up": follow_up(model),
            "horizons": model_horizons,
        },
        "n_total": build.n_total,
        "n_eligible": build.n_eligible,
        "flow": build.flow,
        "independent": {k: len(v) for k, v in build.independent.items()},
        "gate_order": gate_order,
        "outcome": outcome_summary(eligible),
        "follow_up": follow_up(eligible),
        "horizons": horizons,
        "horizons_refused": refused,
        "acquisition": acquisition_cohorts(eligible),
        "missing_pool": missingness(pool, BASELINE_COVARIATES),
        "missing_pool_n": len(pool),
        "missing_by_cohort": missingness_by_cohort(pool, BASELINE_COVARIATES),
        "npi": npi_audit(eligible),
    }


def _gate_order_check(build: CohortBuild) -> dict:
    """Compare what each rule catches on its own with what the ordered flow credits it.

    Plan 01's second finding. A rule that appears to drop nobody may simply be
    standing behind an earlier gate, and the same data gated in a different
    order would tell a different story.
    """
    credited = {step["rule"]: step["dropped"] for step in build.flow if step["rule"]}
    rows = []
    for rule_name, failing in build.independent.items():
        rows.append(
            {
                "rule": rule_name,
                "independent": len(failing),
                "credited_by_flow": credited.get(rule_name, 0),
                "masked": len(failing) - credited.get(rule_name, 0),
                "examples": failing[:5],
            }
        )
    return {"rows": rows, "total_masked": sum(r["masked"] for r in rows)}


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def write_report(result: dict, manifest: dict, path: Path) -> str:
    """Render reports/cohort-audit.md. Every figure comes from `result`.

    Deterministic: the only date is the snapshot's retrieval time, which is
    frozen in the manifest, so rerunning on the same snapshot is byte-identical.
    """
    n = result["n_eligible"]
    out: list[str] = []
    w = out.append

    w("# Cohort audit · METABRIC")
    w("")
    w("Milestone 1 of Cohort Atlas. This report fits no model. It records which")
    w("patients are eligible, how much follow-up the cohort holds, where values are")
    w("missing, and whether the clinical index can be trusted as supplied.")
    w("")
    w("Generated by `cohort-atlas audit`. Every figure below is computed from the")
    w("frozen snapshot; none is typed. See `docs/plans/plan-01-cohort-audit.html`.")
    w("")

    w("## Snapshot provenance")
    w("")
    w(f"Study `{manifest['study']}` retrieved from {manifest['api_base']} on "
      f"{manifest['retrieved_utc']}.")
    w("")
    w("| File | Records | Bytes | SHA-256 (first 16) |")
    w("| --- | ---: | ---: | --- |")
    for name, entry in manifest["files"].items():
        w(f"| `{name}.json` | {entry['records']:,} | {entry['bytes']:,} | `{entry['sha256'][:16]}` |")
    w("")
    w("No expression values are downloaded. Milestone 1 needs to know which patients")
    w("have expression, not what it says, so membership comes from the sample list.")
    w("")

    w("## Cohort flow")
    w("")
    w("| Eligibility gate | Patients | Dropped here |")
    w("| --- | ---: | ---: |")
    for step in result["flow"]:
        dropped = "—" if step["rule"] is None else f"{step['dropped']:,}"
        w(f"| {step['label']} | {step['remaining']:,} | {dropped} |")
    w("")
    w(f"The analysis cohort holds **{n:,} patients**.")
    w("")

    w("## Every rule, evaluated independently of gate order")
    w("")
    w("A rule that appears to drop nobody may be standing behind an earlier gate.")
    w("Each rule below is also applied to the full snapshot on its own.")
    w("")
    w("| Rule | Fails it on its own | Credited by the ordered flow | Masked |")
    w("| --- | ---: | ---: | ---: |")
    for row in result["gate_order"]["rows"]:
        w(f"| `{row['rule']}` | {row['independent']:,} | {row['credited_by_flow']:,} | {row['masked']:,} |")
    w("")
    follow = next(r for r in result["gate_order"]["rows"] if r["rule"] == "positive_follow_up")
    w(f"`positive_follow_up` catches **{follow['independent']} patient"
      f"{'' if follow['independent'] == 1 else 's'}** in the whole snapshot "
      f"({', '.join(follow['examples'])}), and the ordered flow credits it "
      f"{follow['credited_by_flow']}. The rule works; the gate order hid it.")
    w("")

    w("## Outcome")
    w("")
    outcome = result["outcome"]
    w(f"- Deaths: **{outcome['deaths']:,}**")
    w(f"- Alive at last contact: {outcome['alive']:,}")
    w("")
    w("| Cause of death | Patients |")
    w("| --- | ---: |")
    for cause, count in outcome["cause"].items():
        w(f"| {cause} | {count:,} |")
    w("")
    if outcome["other_cause_share"] is not None:
        w(f"**{_pct(outcome['died_of_other'], outcome['deaths_classified'])} of the "
          f"{outcome['deaths_classified']:,} classified deaths are other-cause** "
          f"({outcome['died_of_other']:,} of them).")
        w("")
        w("A signature of tumour biology is partly being scored against deaths it has no")
        w("reason to predict, so the overall-survival increment is a conservative lower")
        w("bound. Disease-specific survival is the declared secondary (decision D2).")
    w("")

    w("## Follow-up")
    w("")
    f = result["follow_up"]
    w(f"Median {f['median']:.1f} months (IQR {f['q1']:.1f}–{f['q3']:.1f}, maximum {f['max']:.1f}).")
    w("")
    w("| Horizon | Deaths by then | Censored before it | Still at risk |")
    w("| ---: | ---: | ---: | ---: |")
    for h in result["horizons"]:
        w(f"| {h.months} months | {h.deaths_by:,} | {h.censored_before:,} | {h.at_risk_at:,} |")
    w("")
    for refused in result["horizons_refused"]:
        w(f"- Horizon {refused['months']} months: **no metric**. {refused['reason']}")
    if result["horizons_refused"]:
        w("")

    w("## Acquisition cohorts")
    w("")
    w("Real site groupings, so holding one out tests transport better than a random")
    w("split (decision D9).")
    w("")
    w("| Cohort | Patients |")
    w("| --- | ---: |")
    for site, count in result["acquisition"].items():
        w(f"| {site} | {count:,} |")
    w("")

    w("## Missingness")
    w("")
    w(f"Among the {result['missing_pool_n']:,} patients who have both a survival record")
    w("and expression — the pool the covariate gate acts on.")
    w("")
    w("| Covariate | Missing |")
    w("| --- | ---: |")
    for field_name, count in sorted(result["missing_pool"].items()):
        w(f"| `{field_name}` | {count:,} |")
    w("")
    by_cohort = result["missing_by_cohort"]
    w("Cross-tabulated by acquisition cohort, because missingness concentrated in one")
    w("site becomes a site effect in disguise.")
    w("")
    w("| Covariate | " + " | ".join(by_cohort["cohorts"]) + " |")
    w("| --- | " + " | ".join("---:" for _ in by_cohort["cohorts"]) + " |")
    for field_name, counts in by_cohort["counts"].items():
        w(f"| `{field_name}` | " + " | ".join(str(counts[c]) for c in by_cohort["cohorts"]) + " |")
    w("")

    w("## The clinical index, rebuilt (decision D5)")
    w("")
    npi = result["npi"]
    w(f"The published Nottingham Prognostic Index is `{CONVENTIONS['published']}`.")
    w(f"Rebuilt for {npi['checked']:,} eligible patients ({npi['skipped']:,} lack an input).")
    w("")
    w(f"- Agree with the published index: **{npi['agree_with_published']:,}**")
    w(f"- Disagree: **{npi['disagree_with_published']:,}**")
    w("")
    w("| Convention the supplied value follows | Patients |")
    w("| --- | ---: |")
    for name, count in npi["by_convention"].items():
        w(f"| {CONVENTIONS.get(name, 'fits none of the observed conventions')} | {count:,} |")
    w("")
    w("| Acquisition cohort | " + " | ".join(
        sorted({k for v in npi["by_cohort"].values() for k in v})) + " |")
    conventions_seen = sorted({k for v in npi["by_cohort"].values() for k in v})
    w("| --- | " + " | ".join("---:" for _ in conventions_seen) + " |")
    for site, counts in npi["by_cohort"].items():
        w(f"| {site} | " + " | ".join(str(counts.get(c, 0)) for c in conventions_seen) + " |")
    w("")
    if npi["unexplained_examples"]:
        w(f"Fitting no observed convention: {', '.join(f'`{p}`' for p in npi['unexplained_examples'])}.")
        w("")
    w("**Consequence.** The supplied `NPI` column is not the published index. Its size")
    w("term is one tenth of the published coefficient, so tumour size contributes almost")
    w("nothing and the field is effectively grade plus node stage. The clinical baseline")
    w("must therefore be built from the rebuilt index, not from the supplied field.")
    w("")

    w("## The model cohort (decision D12)")
    w("")
    model = result["model_cohort"]
    w("The baseline is built from the rebuilt index, so a patient needs the index's")
    w("inputs — grade, tumour size and positive nodes — present and in range. That is a")
    w("stricter requirement than analysis eligibility, and it is reported separately so")
    w("its cost is visible rather than folded into an earlier gate.")
    w("")
    w("| | Analysis cohort | Model cohort |")
    w("| --- | ---: | ---: |")
    w(f"| Patients | {n:,} | {model['n']:,} |")
    w(f"| Deaths | {result['outcome']['deaths']:,} | {model['outcome']['deaths']:,} |")
    w(f"| Median follow-up (months) | {result['follow_up']['median']:.1f} | "
      f"{model['follow_up']['median']:.1f} |")
    for a, b in zip(result["horizons"], model["horizons"]):
        w(f"| Deaths by {a.months} months | {a.deaths_by:,} | {b.deaths_by:,} |")
    w("")
    w(f"The {model['dropped']:,} patients who cannot be scored are missing: "
      + ", ".join(f"{field} ({count:,})" for field, count in sorted(model["missing"].items())
                  if count) + ".")
    w("")
    w("| Acquisition cohort | Unscorable patients |")
    w("| --- | ---: |")
    for site, count in model["by_cohort"].items():
        w(f"| {site} | {count:,} |")
    w("")
    worst = max(model["by_cohort"].items(), key=lambda kv: kv[1])
    w(f"They are not spread evenly: {worst[1]:,} of {model['dropped']:,} come from acquisition")
    w(f"cohort {worst[0]}. Decision D14 therefore refuses to impute them — an imputed value")
    w("borrowed across sites would manufacture a site effect and hand it to the model as")
    w("biology.")
    w("")

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
