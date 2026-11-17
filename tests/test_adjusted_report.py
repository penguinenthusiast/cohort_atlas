"""Bind the adjusted increment's report to its figures, and the prose to the outcome.

M6 is the milestone with the strongest motive to drift. It was run with three
results already visible, its arm is scored against a bar that is weaker than
D23's in exactly the cell this project reports, and the sentence it changes is
the one M5 used to qualify its own finding. So the rules Plan 07 fixed before
anything was fitted are asserted here rather than trusted.

The unusual one is `test_the_three_pages_carry_the_outcome_the_figures_decided`.
It reads the two deciding cells out of the report, works out which of D56's four
branches the measurement landed in, and then checks that the English on three
hand-written pages describes *that* branch. The failure it exists to catch is
not a wrong number: it is a correct number sitting beside a sentence written
when a different answer was expected.
"""

from __future__ import annotations

import html
import json
import re
import unittest
from pathlib import Path

from cohort_atlas import adjusted

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORT = REPORTS / adjusted.REPORT_NAME
PRIMARY_REPORT = REPORTS / "molecular-increment.md"
DSS_REPORT = REPORTS / "disease-specific-survival.md"

PAGES = {
    "the README": ROOT / "README.md",
    "the case study": ROOT / "docs" / "case-study.html",
}

_ESTIMATE = re.compile(r"(-?\d+\.\d+) \(95% CI (-?\d+\.\d+) to (-?\d+\.\d+)\)")
_ESTIMATE_TEXT = re.compile(r"-?\d+\.\d+ \(95% CI -?\d+\.\d+ to -?\d+\.\d+\)")


def prose(path: Path) -> str:
    raw = path.read_text()
    if path.suffix == ".html":
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", raw.replace("−", "-"))


def figures() -> dict:
    found = {}
    for key in ("os", "dss", "other"):
        path = REPORTS / f"age-adjusted-figures-{key}.json"
        if path.exists():
            found[key] = adjusted.load_figures(path)
    return found


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas adjusted` first")
class TestTheAdjustedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()
        cls.figures = figures()

    def _grid_rows(self):
        """The eight-column grid: endpoint, horizon, metric, base, arm, delta, zero, floor."""
        for line in self.text.splitlines():
            if not line.startswith("|") or " months |" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 8 and cells[0] in ("Overall", "Disease-specific", "Other-cause"):
                yield cells

    def test_every_difference_carries_an_interval(self):
        rows = list(self._grid_rows())
        self.assertGreaterEqual(rows and len(rows) or 0, 4, "the grid is missing")
        for cells in rows:
            self.assertRegex(
                cells[5], _ESTIMATE, f"a difference is stated without an interval: {cells}"
            )

    def test_contains_zero_agrees_with_the_interval_beside_it(self):
        """Checked against the printed interval, except where printing is lossy.

        Three decimal places cannot distinguish an interval that ends just below
        zero from one that ends at it: an endpoint of -0.0004 prints as
        "-0.000", which reads as zero. On the other-cause endpoint the Brier
        differences are of that size, so for those rows the printed text is
        genuinely undecidable and the figures are the source of truth. Every
        unambiguous row is still checked against what the page shows, which is
        what a reader can verify.
        """
        checked = 0
        for cells in self._grid_rows():
            match = _ESTIMATE.search(cells[5])
            low, high = match.group(2), match.group(3)
            if float(low) == 0.0 or float(high) == 0.0:
                continue  # rounding has eaten the sign; see the figures instead
            self.assertEqual(
                cells[6], "yes" if float(low) <= 0.0 <= float(high) else "no",
                f"the 'contains zero' column disagrees with its own interval: {cells}",
            )
            checked += 1
        self.assertGreater(checked, 4, "almost every row is unreadable at 3 places")

    def test_the_contains_zero_column_matches_the_figures_exactly(self):
        """The rows the test above has to skip, checked where rounding cannot reach."""
        labels = {"os": "Overall", "dss": "Disease-specific", "other": "Other-cause"}
        printed = {
            (c[0], int(c[1].split()[0]), c[2]): c[6] for c in self._grid_rows()
        }
        checked = 0
        for key, figure in self.figures.items():
            for c in figure["pinned"]:
                metric = "Uno's C" if c["metric"] == "concordance" else "Brier"
                row = printed.get((labels[key], c["horizon"], metric))
                self.assertIsNotNone(row, f"{key} {c['horizon']} {metric} is not printed")
                self.assertEqual(
                    row, "yes" if c["delta"].spans_zero else "no",
                    f"the page disagrees with the figures for {key} {c['horizon']} {metric}",
                )
                checked += 1
        self.assertGreaterEqual(checked, 4)

    def test_every_concordance_row_carries_a_floor_measured_the_same_way(self):
        """D55, and the mistake M5 nearly made on the control endpoint.

        A difference read against a floor measured against a different
        comparator compares two baseline gaps and nothing about expression.
        """
        checked = 0
        for cells in self._grid_rows():
            if cells[2] != "Uno's C":
                continue
            self.assertRegex(
                cells[7], _ESTIMATE,
                f"an Arm 3 row has no floor measured the same way: {cells}",
            )
            checked += 1
        self.assertGreaterEqual(checked, 2, "the grid has no concordance rows")

    def test_the_arm_is_scored_against_the_baseline_it_carries(self):
        """D53. Every pinned row names Baseline B, the predictor Arm 3 carries."""
        for cells in self._grid_rows():
            self.assertIn(
                f"Baseline {adjusted.CARRIED}", cells[3],
                f"a row is scored against a bar the arm does not carry: {cells}",
            )

    def test_it_names_the_frozen_prediction_file_it_read_per_endpoint(self):
        """D46. A silent fallback to the primary's bar is how this goes wrong."""
        for key, figure in self.figures.items():
            self.assertIn(
                figure["baseline_predictions"], self.text,
                f"the report does not say which frozen bar the {key} arm read",
            )
        names = {f["baseline_predictions"] for f in self.figures.values()}
        self.assertEqual(
            len(names), len(self.figures),
            "two endpoints read the same frozen prediction file, so at least one "
            "is measured against a bar fitted to a different event definition",
        )

    def test_it_says_the_adjustment_is_not_for_frailty(self):
        """The snapshot has no frailty field, and the report never implies one."""
        flat = re.sub(r"\s+", " ", self.text)
        self.assertIn("not for frailty", flat)
        self.assertIn("no comorbidity", flat)

    def test_it_states_the_nesting_property_the_reading_depends_on(self):
        flat = re.sub(r"\s+", " ", self.text)
        self.assertIn("nests Baseline B", flat)
        self.assertIn("cost of estimating one extra coefficient", flat)


@unittest.skipUnless(REPORT.exists() and PRIMARY_REPORT.exists(), "needs both reports")
class TestTheHeadlineStillDidNotMove(unittest.TestCase):
    """D54, inheriting D51 — and sharper here, because the pin is the weaker bar."""

    @staticmethod
    def primary_increment() -> str:
        for line in PRIMARY_REPORT.read_text().splitlines():
            if line.startswith("| Arm 1 · screened Cox | 60 months | Uno's C |"):
                return _ESTIMATE_TEXT.search(line).group(0)
        raise AssertionError("the primary report no longer states its headline cell")

    def test_the_report_opens_with_the_primarys_unchanged_answer(self):
        head = REPORT.read_text().split("## What this arm is")[0]
        self.assertIn(self.primary_increment(), head)
        self.assertIn("still the primary", head)

    def test_the_primary_cell_is_reported_both_ways(self):
        """D53. The two bars are 0.030 apart here, so one number is unreadable."""
        text = REPORT.read_text()
        if "os" not in figures():
            self.skipTest("the primary endpoint has not been run yet")
        section = text.split("## The pre-registered primary cell")[1]
        rows = [l for l in section.splitlines()
                if l.startswith("| ") and "Baseline" in l and "---" not in l
                and not l.startswith("| Against |")]
        self.assertGreaterEqual(len(rows), 2, "the primary cell is not reported both ways")
        self.assertTrue(any("the predictor the arm carries" in r for r in rows))
        self.assertTrue(any("the harder bar" in r for r in rows))
        for row in rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            self.assertRegex(
                cells[-1], _ESTIMATE,
                f"a both-ways row has no floor measured the same way: {cells}",
            )

    def test_d23_is_unchanged_for_the_arms_it_governs(self):
        """Pinning is scoped to Arm 3. The committed grids must be untouched."""
        for path in (PRIMARY_REPORT, DSS_REPORT):
            if not path.exists():
                continue
            rows = [l for l in path.read_text().splitlines()
                    if l.startswith("|") and " months |" in l and "Baseline" in l]
            self.assertTrue(rows, f"{path.name} lost its grid")
            for row in rows:
                self.assertRegex(row, r"Baseline [AB]")


@unittest.skipUnless(REPORT.exists(), "needs the adjusted report")
class TestD56WasAppliedAsWritten(unittest.TestCase):
    """The attribution sentence matches the outcome the figures decided."""

    @classmethod
    def setUpClass(cls):
        cls.figures = figures()
        cls.text = REPORT.read_text()
        cls.outcome = adjusted.outcome(cls.figures)

    def test_the_two_deciding_cells_are_both_measured(self):
        missing = {"dss", "other"} - set(self.figures)
        self.assertFalse(
            missing, f"D56 cannot be decided: {sorted(missing)} has not been run"
        )

    def test_the_report_names_which_outcome_it_landed_in(self):
        if self.outcome is None:
            self.skipTest("both deciding cells are needed")
        self.assertIn(f"outcome {self.outcome}", self.text)

    def test_the_report_carries_that_outcomes_wording_and_no_other(self):
        if self.outcome is None:
            self.skipTest("both deciding cells are needed")
        flat = re.sub(r"\s+", " ", self.text)
        self.assertIn(adjusted.MARKER[self.outcome], flat)
        for branch, phrase in adjusted.MARKER.items():
            if branch != self.outcome:
                self.assertNotIn(
                    phrase, flat,
                    f"the report carries outcome {branch}'s wording as well as "
                    f"outcome {self.outcome}'s",
                )

    def test_the_three_pages_carry_the_outcome_the_figures_decided(self):
        """D56 as an assertion rather than an intention.

        A page left carrying the sentence somebody expected, while the numbers
        say otherwise, fails here. This is the whole reason the four sentences
        were written before anything was fitted.
        """
        if self.outcome is None:
            self.skipTest("both deciding cells are needed")
        expected = adjusted.MARKER[self.outcome]
        pages = dict(PAGES, **{"the secondary's report": DSS_REPORT})
        for name, path in pages.items():
            if not path.exists():
                continue
            text = prose(path)
            self.assertIn(
                expected, text,
                f"{name} does not state what the adjusted measurement supports "
                f"(outcome {self.outcome}).",
            )
            for branch, phrase in adjusted.MARKER.items():
                if branch != self.outcome:
                    self.assertNotIn(
                        phrase, text,
                        f"{name} still carries outcome {branch}'s wording",
                    )

    def test_no_page_claims_the_measurement_is_still_to_come(self):
        """The committed asymmetry paragraphs said M6 would measure this. It has."""
        for name, path in PAGES.items():
            if not path.exists():
                continue
            text = prose(path)
            for stale in ("which is what the next milestone measures",
                          "measuring that is the next milestone"):
                self.assertNotIn(
                    stale, text,
                    f"{name} still says the age test is a future milestone",
                )

    def test_the_predictions_are_scored_not_quietly_dropped(self):
        flat = re.sub(r"\s+", " ", self.text)
        section = flat.split("## The two predictions Plan 07 recorded")[1]
        self.assertIn("Prediction 1, clause (a)", section)
        self.assertIn("Prediction 1, clause (b)", section)
        self.assertIn("**Prediction 2**", section)
        self.assertRegex(section, r"\*\*(held|did not hold|Held|Did not hold)")

    def test_the_score_against_age_is_described_and_not_used(self):
        flat = re.sub(r"\s+", " ", self.text)
        self.assertIn("informs no model and selects nothing", flat)


if __name__ == "__main__":
    unittest.main()
