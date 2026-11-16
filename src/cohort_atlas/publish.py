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
