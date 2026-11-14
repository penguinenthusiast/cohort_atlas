"""The Nottingham Prognostic Index, rebuilt from its published inputs.

Decision D5: the baseline is the thing everything else is measured against, so
it is the last thing to take on faith. This module recomputes NPI from tumour
grade, tumour size and positive node count, and compares the result with the
value the database supplies.

Published definition (Haybittle et al. 1982; Galea et al. 1992):

    NPI = 0.2 x size_in_cm + grade + node_stage

with grade in 1..3 and node stage 1 for no positive nodes, 2 for one to three,
3 for four or more. METABRIC records tumour size in millimetres, so the size
term is 0.02 x size_in_mm.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Tolerance for calling a rebuilt NPI equal to the supplied one. The supplied
#: values carry three decimals, so anything under half of the last place is a
#: rounding difference rather than a disagreement.
NPI_TOLERANCE = 0.0005

#: Conventions observed in the supplied NPI column. "published" is the real
#: index; the others are named so the audit can report which rows follow what,
#: rather than only reporting that they disagree.
CONVENTIONS: dict[str, str] = {
    "published": "0.02 x size_mm + grade + node_stage",
    "size_tenth": "0.002 x size_mm + grade + node_stage (size term one tenth of published)",
    "no_grade": "0.02 x size_mm + node_stage (grade term omitted)",
}


def node_stage(positive_nodes: int) -> int:
    """Nottingham node stage: 1 for none, 2 for one to three, 3 for four or more."""
    if positive_nodes < 0:
        raise ValueError(f"positive node count cannot be negative: {positive_nodes}")
    if positive_nodes == 0:
        return 1
    if positive_nodes <= 3:
        return 2
    return 3


def npi(size_mm: float, grade: int, positive_nodes: int) -> float:
    """The published Nottingham Prognostic Index, from size in millimetres."""
    if not 1 <= grade <= 3:
        raise ValueError(f"tumour grade must be 1, 2 or 3: {grade!r}")
    if size_mm <= 0:
        raise ValueError(f"tumour size must be positive: {size_mm!r}")
    return 0.02 * size_mm + grade + node_stage(positive_nodes)


def _by_convention(name: str, size_mm: float, grade: int, positive_nodes: int) -> float:
    stage = node_stage(positive_nodes)
    if name == "published":
        return 0.02 * size_mm + grade + stage
    if name == "size_tenth":
        return 0.002 * size_mm + grade + stage
    if name == "no_grade":
        return 0.02 * size_mm + stage
    raise ValueError(f"unknown convention: {name!r}")


@dataclass(frozen=True)
class NpiCheck:
    """The result of comparing one supplied NPI with the rebuilt index."""

    patient_id: str
    supplied: float
    rebuilt: float
    convention: str | None  # which convention reproduces `supplied`, if any

    @property
    def agrees(self) -> bool:
        return abs(self.supplied - self.rebuilt) < NPI_TOLERANCE


def check_patient(
    patient_id: str, supplied: float, size_mm: float, grade: int, positive_nodes: int
) -> NpiCheck:
    """Rebuild NPI for one patient and identify which convention the supplied value follows."""
    rebuilt = npi(size_mm, grade, positive_nodes)
    convention = None
    for name in CONVENTIONS:
        if abs(_by_convention(name, size_mm, grade, positive_nodes) - supplied) < NPI_TOLERANCE:
            convention = name
            break
    return NpiCheck(patient_id, supplied, rebuilt, convention)
