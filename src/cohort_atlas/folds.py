"""Assign cross-validation folds once, write them down, and never choose again.

Decision D16. The folds are assigned in M2, before the molecular models that
will be scored on them exist. A split chosen after the models exist is a split
that can be chosen to flatter them, and nobody reading the result afterwards
could tell the difference.

Stratified by event status so that no fold ends up short of deaths. Deliberately
NOT stratified by acquisition site: the site split is a separate transport test
in M4 (D9), and mixing it into the main folds would quietly turn the headline
comparison into a transport comparison.
"""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from .cohort import Record
from .errors import FoldError

#: Declared once, recorded in the fold file, and never varied to see what happens.
SEED = 20261114
N_FOLDS = 5

_HEADER = ("patient_id", "fold", "acquisition_cohort", "event")


def cohort_digest(records: list[Record]) -> str:
    """A fingerprint of exactly which patients are in the cohort."""
    joined = "\n".join(sorted(r.patient_id for r in records))
    return hashlib.sha256(joined.encode()).hexdigest()


@dataclass(frozen=True)
class FoldAssignment:
    folds: dict[str, int]
    seed: int
    n_folds: int
    digest: str

    def patients(self) -> set[str]:
        return set(self.folds)

    def sizes(self) -> dict[int, int]:
        return {f: sum(1 for v in self.folds.values() if v == f) for f in range(self.n_folds)}


def assign(records: list[Record], n_folds: int = N_FOLDS, seed: int = SEED) -> FoldAssignment:
    """Deterministically assign every patient to a fold, stratified by event status.

    The same records and seed always give the same assignment, whatever order the
    records arrive in: patients are sorted before anything random happens.
    """
    if n_folds < 2:
        raise FoldError(f"need at least 2 folds, got {n_folds}")
    if len(records) < n_folds:
        raise FoldError(f"{len(records)} patients cannot fill {n_folds} folds")

    folds: dict[str, int] = {}
    for died in (True, False):
        stratum = sorted(r.patient_id for r in records if bool(r.died) is died)
        rng = random.Random(f"{seed}:{died}")
        rng.shuffle(stratum)
        for position, patient_id in enumerate(stratum):
            folds[patient_id] = position % n_folds

    missing = {r.patient_id for r in records} - set(folds)
    if missing:  # pragma: no cover - only reachable if `died` is neither True nor False
        raise FoldError(f"{len(missing)} patients were not assigned a fold")
    return FoldAssignment(folds, seed, n_folds, cohort_digest(records))


def write(assignment: FoldAssignment, records: list[Record], path: Path) -> None:
    """Write the assignment with its provenance in the file itself."""
    by_id = {r.patient_id: r for r in records}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        handle.write(f"# seed={assignment.seed}\n")
        handle.write(f"# n_folds={assignment.n_folds}\n")
        handle.write("# stratified_by=event_status\n")
        handle.write("# not_stratified_by=acquisition_cohort (the M4 transport test uses it)\n")
        handle.write(f"# cohort_sha256={assignment.digest}\n")
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        for patient_id in sorted(assignment.folds):
            record = by_id[patient_id]
            writer.writerow([
                patient_id,
                assignment.folds[patient_id],
                record.acquisition_cohort,
                int(bool(record.died)),
            ])


def read(path: Path) -> FoldAssignment:
    if not path.exists():
        raise FoldError(f"no fold assignment at {path}. Run `cohort-atlas baseline` to create one.")
    meta: dict[str, str] = {}
    rows: list[list[str]] = []
    with path.open(newline="") as handle:
        for line in handle:
            if line.startswith("#"):
                key, _, value = line[1:].strip().partition("=")
                meta[key.strip()] = value.strip()
            else:
                rows.append(next(csv.reader([line])))
    if not rows or rows[0] != list(_HEADER):
        raise FoldError(f"{path} does not have the expected header {_HEADER}")
    folds = {row[0]: int(row[1]) for row in rows[1:] if row}
    return FoldAssignment(
        folds=folds,
        seed=int(meta["seed"]),
        n_folds=int(meta["n_folds"]),
        digest=meta["cohort_sha256"],
    )


def validate(assignment: FoldAssignment, records: list[Record]) -> None:
    """Refuse to proceed if the file and the cohort describe different patients."""
    expected = {r.patient_id for r in records}
    found = assignment.patients()
    if found != expected:
        extra, missing = sorted(found - expected), sorted(expected - found)
        raise FoldError(
            f"the fold assignment does not match the cohort: "
            f"{len(missing)} patient(s) missing from the file, {len(extra)} not in the cohort. "
            f"missing e.g. {missing[:3]}, extra e.g. {extra[:3]}. "
            "Reassign deliberately rather than reconciling silently."
        )
    digest = cohort_digest(records)
    if assignment.digest != digest:  # pragma: no cover - unreachable while sets match
        raise FoldError(f"cohort digest changed: file {assignment.digest}, cohort {digest}")
    if any(f not in range(assignment.n_folds) for f in assignment.folds.values()):
        raise FoldError(f"a fold number is outside 0..{assignment.n_folds - 1}")


def split(assignment: FoldAssignment, fold: int) -> tuple[set[str], set[str]]:
    """(training ids, held-out ids) for one fold."""
    if fold not in range(assignment.n_folds):
        raise FoldError(f"fold {fold} is outside 0..{assignment.n_folds - 1}")
    held = {p for p, f in assignment.folds.items() if f == fold}
    return assignment.patients() - held, held
