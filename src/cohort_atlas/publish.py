"""Build the explorer's payload by reading the committed reports.

Decision D34: the explorer has no backend, because nothing it shows can be
computed on demand -- the models take about an hour and are finished. So one
build step gathers what the page needs into a single file.

Every figure here is PARSED out of a committed report, never typed. This
project's one recurring failure has been a number that was right when written
and wrong three commits later, and the explorer is the most-read surface it
has. If a report changes and this file is not rebuilt, the test fails.

The patient rows come from the frozen snapshot: clinical fields only, no
expression values (D37).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .baseline import PRIMARY_HORIZON
from .cohort import Record, present
from .transport import MIN_EVENTS

ESTIMATE = r"(-?\d+\.\d+) \(95% CI (-?\d+\.\d+) to (-?\d+\.\d+)\)"


class ReportError(Exception):
    """A figure the explorer needs is not in the report it should come from."""


def _find(text: str, pattern: str, what: str) -> re.Match:
    match = re.search(pattern, text)
    if not match:
        raise ReportError(
            f"could not read {what} out of the report. The explorer's figures are "
            "parsed, never typed, so a changed report means rebuilding rather than "
            "editing the page."
        )
    return match


def _estimate(match: re.Match, offset: int = 0) -> dict:
    point, low, high = (float(match.group(i + offset)) for i in (1, 2, 3))
    return {
        "point": point,
        "low": low,
        "high": high,
        "text": f"{point:.3f} (95% CI {low:.3f} to {high:.3f})",
        "spans_zero": low <= 0.0 <= high,
    }


def read_figures(reports: Path) -> dict:
    """Pull every number the explorer shows out of the committed reports."""
    increment_text = (reports / "molecular-increment.md").read_text()
    transport_text = (reports / "transport.md").read_text()

    primary = _find(
        increment_text,
        r"\| Arm 1 · screened Cox \| 60 months \| Uno's C \| ([\d.]+) \(Baseline (\w)\) "
        r"\| ([\d.]+) \| " + ESTIMATE,
        "the primary increment",
    )
    floor = _find(
        increment_text, r"Increment on noise: \*\*" + ESTIMATE, "the noise floor"
    )

    site_points = [
        float(m.group(1))
        for m in re.finditer(
            r"\| \d+ \| \d+ \| 60 months \| Uno's C \| [\d.]+ \(B\w\) \| [\d.]+ \| "
            r"(-?\d+\.\d+) \(95% CI",
            transport_text.split("## Arm 2")[0],
        )
    ]
    if len(site_points) < 2:
        raise ReportError("could not read the per-site transport results")

    return {
        "horizon": PRIMARY_HORIZON,
        "min_events": MIN_EVENTS,
        "baseline": {
            "score": float(primary.group(1)),
            "which": primary.group(2),
            "arm_score": float(primary.group(3)),
        },
        "increment": _estimate(primary, offset=3),
        "noise_floor": abs(_estimate(floor)["point"]),
        "transport": {
            "sites": len(site_points),
            "low": min(site_points),
            "high": max(site_points),
        },
    }


def patient_rows(records: list[Record]) -> list[dict]:
    """Clinical fields only. No expression value ever reaches the browser."""
    def value(record, key, fallback="unknown"):
        v = record.get(key)
        return v if present(v) else fallback

    rows = []
    for record in records:
        nodes = value(record, "LYMPH_NODES_EXAMINED_POSITIVE", "0")
        rows.append({
            "id": record.patient_id,
            "t": round(float(record.os_months), 1),
            "e": 1 if record.died else 0,
            "g": value(record, "GRADE"),
            "n": "neg" if float(nodes or 0) == 0 else "pos",
            "er": value(record, "ER_IHC"),
            "c": value(record, "CHEMOTHERAPY"),
            "s": record.acquisition_cohort,
        })
    return sorted(rows, key=lambda r: r["id"])


def build(records: list[Record], reports: Path) -> dict:
    sources = {}
    for name in ("cohort-audit", "clinical-baseline", "molecular-increment", "transport"):
        path = reports / f"{name}.md"
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return {
        "note": "Built by `cohort-atlas publish`. Every figure is parsed from a "
                "committed report; the patient rows carry no expression values.",
        "sources": sources,
        **read_figures(reports),
        "patients": patient_rows(records),
    }


def write(bundle: dict, path: Path) -> int:
    """Write the payload twice: as JSON, and as a script that assigns it.

    The JSON is the data anyone would want. The script exists because a browser
    refuses `fetch` from `file://`, and Plan 05 says the explorer opens from
    disk with no server. A `<script src>` is not blocked the same way, so the
    page reads the global when it is there and falls back to fetching.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(bundle, separators=(",", ":"), sort_keys=True)
    path.write_text(text + "\n")
    script = path.with_name(path.stem + "-data.js")
    script.write_text(
        "/* Generated by `cohort-atlas publish`. Do not edit: every figure here is\n"
        "   parsed from a committed report, and editing it would break the test\n"
        "   that compares the two. */\n"
        "window.COHORT_ATLAS = " + text + ";\n"
    )
    return len(text)


# --- the case study -----------------------------------------------------------
#
# The case study is prose, so unlike the explorer it does state figures. The
# guard is the other one this project already runs: a test reads the numbers
# back out of the page and compares them with a fresh parse of the reports.
# Everything the page is allowed to claim is parsed here, so the test compares
# the page against the reports rather than against a second set of typed
# numbers.

_N = r"([\d,]+)"
_F = r"([\d.]+)"


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def _cell(match: re.Match, offset: int) -> dict:
    return _estimate(match, offset=offset - 1)


def secondary_figures(reports: Path) -> dict | None:
    """The declared secondary, parsed out of its own report (D50).

    Returns None before `cohort-atlas increment --endpoint dss` has been run, so
    a fresh checkout can still build the explorer. Once the report exists every
    page that states the secondary is bound to these values, and the pairing
    test refuses any page that states one endpoint without the other.
    """
    report = reports / "disease-specific-survival.md"
    if not report.exists():
        return None
    raw = report.read_text()
    flat = re.sub(r"\s+", " ", raw)

    secondary = _find(
        flat, rf"Disease-specific survival, this secondary: \*\*{ESTIMATE}\*\*",
        "the secondary increment",
    )
    primary = _find(
        flat, rf"Overall survival, the primary: \*\*{ESTIMATE}\*\*",
        "the primary increment, quoted beside the secondary",
    )
    floor = _find(
        flat,
        r"Negative control, re-measured on this endpoint.*?Increment on noise: \*\*"
        + ESTIMATE + r"\*\*",
        "this endpoint's noise floor",
    )
    dilution = {}
    for label in ("All follow-up", f"By {PRIMARY_HORIZON} months", "By 120 months"):
        match = _find(
            raw,
            rf"\| {re.escape(label)} \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d.]+)% \|",
            f"the dilution row for {label!r}",
        )
        dilution[label] = {
            "deaths": _int(match.group(1)),
            "disease": _int(match.group(2)),
            "other": _int(match.group(3)),
            "share": float(match.group(4)),
        }
    events = _find(flat, rf"- ([\d,]+) patients, ([\d,]+) disease deaths", "the event count")
    bar = _find(
        raw,
        rf"\| Disease-specific \| Arm 1 · screened Cox \| {PRIMARY_HORIZON} months \| "
        rf"Uno's C \| ([\d.]+) \(Baseline (\w)\) \| ([\d.]+) \|",
        "the secondary's baseline and arm scores",
    )
    # The control is reported against the predictor the arm carries (D48), in a
    # table with both readings. The pinned 120-month row is the cell Plan 06
    # named in advance as the one with enough events to mean anything.
    control = re.search(
        r"\| 120 months \| the predictor the arm carries \([^)]*\) \| [\d.]+ \| [\d.]+ \| "
        + ESTIMATE,
        raw,
    )
    return {
        "increment": _estimate(secondary),
        "primary_increment": _estimate(primary),
        "noise_floor": abs(_estimate(floor)["point"]),
        "dilution": dilution,
        "events": _int(events.group(2)),
        "baseline": {
            "score": float(bar.group(1)),
            "which": bar.group(2),
            "arm_score": float(bar.group(3)),
        },
        "control": _estimate(control) if control else None,
    }


def case_figures(reports: Path, brief: Path) -> dict:
    """Every figure the case study is allowed to state, read out of the reports."""
    audit_raw = (reports / "cohort-audit.md").read_text()
    baseline_raw = (reports / "clinical-baseline.md").read_text()
    increment_raw = (reports / "molecular-increment.md").read_text()
    first_run_raw = (reports / "molecular-increment-v1.md").read_text()
    transport_raw = (reports / "transport.md").read_text()
    profile_raw = (reports / "expression-profile.md").read_text()
    brief_raw = brief.read_text()

    # Prose in these reports is wrapped, so sentences are matched against a
    # whitespace-collapsed copy while tables are matched line by line.
    flat = {
        "audit": re.sub(r"\s+", " ", audit_raw),
        "increment": re.sub(r"\s+", " ", increment_raw),
        "transport": re.sub(r"\s+", " ", transport_raw),
        "profile": re.sub(r"\s+", " ", profile_raw),
    }

    cohort_flow = _find(audit_raw, rf"\| All METABRIC patients in cBioPortal \| {_N} \|", "the snapshot total")
    eligible = _find(flat["audit"], rf"The analysis cohort holds \*\*{_N} patients\*\*", "the analysis cohort")
    cause = _find(
        flat["audit"],
        rf"\*\*{_F}% of the {_N} classified deaths are other-cause\*\* \({_N} of them\)",
        "the other-cause share",
    )
    rebuilt = _find(flat["audit"], rf"Rebuilt for {_N} eligible patients \({_N} lack an input\)", "the index check")
    agree = _find(flat["audit"], rf"Agree with the published index: \*\*{_N}\*\*", "the index agreement")
    tenth = _find(audit_raw, rf"\| 0\.002 x size_mm \+ grade \+ node_stage \([^|]*\) \| {_N} \|", "the size-tenth count")
    unexplained = _find(audit_raw, rf"\| fits none of the observed conventions \| {_N} \|", "the unexplained count")
    patients = _find(audit_raw, rf"\| Patients \| {_N} \| {_N} \|", "the model cohort size")
    deaths = _find(audit_raw, rf"\| Deaths \| {_N} \| {_N} \|", "the model cohort deaths")
    median = _find(audit_raw, rf"\| Median follow-up \(months\) \| {_F} \| {_F} \|", "the model cohort follow-up")
    by_horizon = _find(audit_raw, rf"\| Deaths by 60 months \| {_N} \| {_N} \|", "the deaths by horizon")
    unscorable = _find(flat["audit"], rf"The {_N} patients who cannot be scored", "the unscorable count")
    concentrated = _find(
        flat["audit"], rf"{_N} of {_N} come from acquisition cohort {_N}", "where the unscorable sit"
    )

    bars = {}
    for horizon in (60, 120):
        for metric in ("Uno's C", "Brier"):
            match = _find(
                baseline_raw,
                rf"\| {horizon} months \| {re.escape(metric)} \| {ESTIMATE} \| {ESTIMATE} \| (\w) \|",
                f"the {horizon}-month {metric} bar",
            )
            bars[f"{horizon}-{metric}"] = {
                "A": _cell(match, 1),
                "B": _cell(match, 4),
                "harder": match.group(7),
            }

    genes = _find(increment_raw, rf"- {_N} genes, every one the profile reports", "the gene count")
    jaccard = _find(
        increment_raw, rf"\| Arm 1 · screened Cox \| (?:300, ){{4}}300 \| {_F} \|", "Arm 1's fold overlap"
    )
    always = _find(
        flat["increment"],
        rf"\*\*Arm 1 · screened Cox\*\*: {_N} genes were chosen in 100% of folds",
        "the always-chosen gene count",
    )
    floor = _find(flat["increment"], rf"Increment on noise: \*\*{ESTIMATE}\*\*", "the noise floor")
    first_floor = _find(
        re.sub(r"\s+", " ", first_run_raw),
        rf"Increment on noise: \*\*{ESTIMATE}\*\*",
        "the first run's noise floor",
    )

    sites = [
        {
            "site": m.group(1),
            "held_out": _int(m.group(2)),
            "baseline": float(m.group(3)),
            "arm": float(m.group(4)),
            **_estimate(m, offset=4),
        }
        for m in re.finditer(
            rf"\| (\d+) \| {_N} \| 60 months \| Uno's C \| {_F} \(B\w\) \| {_F} \| {ESTIMATE}",
            transport_raw.split("## Arm 2")[0],
        )
    ]
    if len(sites) < 2:
        raise ReportError("could not read the per-site transport results")
    spread = _find(
        flat["transport"],
        rf"death rates run from {_N}% to {_N}% and median follow-up from {_N} to {_N} months",
        "the spread between sites",
    )
    degenerate = _find(transport_raw, r"\| (-?[\d.]+) \| \*\*selected nothing", "the degenerate split")

    pc3 = _find(flat["profile"], rf"PC3 is the most site-linked at {_F}%", "the most site-linked component")
    overlap = _find(flat["profile"], rf"explain \*\*{_F}%\*\* of the variation", "the index overlap")

    def pair(pattern, what, cast=_int):
        m = _find(brief_raw, pattern, what)
        return {"metabric": cast(m.group(1)), "luad": cast(m.group(2))}

    return {
        "cohort": {
            "snapshot": _int(cohort_flow.group(1)),
            "eligible": _int(eligible.group(1)),
            "patients": _int(patients.group(2)),
            "deaths": _int(deaths.group(2)),
            "median_follow_up": float(median.group(2)),
            "deaths_by_horizon": _int(by_horizon.group(2)),
            "unscorable": _int(unscorable.group(1)),
            "unscorable_worst_site": _int(concentrated.group(1)),
            "unscorable_worst_site_id": concentrated.group(3),
        },
        "other_cause": {
            "share": float(cause.group(1)),
            "classified": _int(cause.group(2)),
            "n": _int(cause.group(3)),
        },
        "index": {
            "checked": _int(rebuilt.group(1)),
            "missing_inputs": _int(rebuilt.group(2)),
            "agree": _int(agree.group(1)),
            "size_tenth": _int(tenth.group(1)),
            "unexplained": _int(unexplained.group(1)),
        },
        "bars": bars,
        "molecular": {
            "genes": _int(genes.group(1)),
            "kept_per_fold": 300,
            "jaccard": float(jaccard.group(1)),
            "always_chosen": _int(always.group(1)),
            "noise_floor": abs(_estimate(floor)["point"]),
            "first_run_noise_floor": abs(_estimate(first_floor)["point"]),
        },
        # `read_figures` already carries a "transport" key with the range the
        # explorer shows, so the per-site detail gets its own name rather than
        # silently replacing it.
        "per_site": {
            "sites": sites,
            "low": min(s["point"] for s in sites),
            "high": max(s["point"] for s in sites),
            "death_rate_low": _int(spread.group(1)),
            "death_rate_high": _int(spread.group(2)),
            "follow_up_low": _int(spread.group(3)),
            "follow_up_high": _int(spread.group(4)),
            "degenerate_weight": float(degenerate.group(1).replace("−", "-")),
        },
        "expression": {
            "most_site_linked": float(pc3.group(1)),
            "index_overlap": float(overlap.group(1)),
        },
        "candidates": {
            "with_expression": pair(rf"\| Patients with expression \| {_N} \| {_N} \|", "the candidate cohort sizes"),
            "deaths": pair(rf"\| Deaths \| {_N} \| {_N} \|", "the candidate death counts"),
            "median_follow_up": pair(
                rf"\| Median follow-up \| {_F} mo \| {_F} mo \|", "the candidate follow-up", float
            ),
        },
        "secondary": secondary_figures(reports),
        **read_figures(reports),
    }
