"""Bind the baseline report to the data, and to itself.

Refitting inside a test would cost minutes, so this checks the things that can
be checked without it: that the report describes the cohort and fold file that
actually exist, that no metric is stated without an interval, and that the
"harder bar" column agrees with the numbers in its own row. The last one is the
check that would have caught a hand-picked winner.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from cohort_atlas import cohort, folds, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORT = ROOT / "reports" / "clinical-baseline.md"
PLAN2 = ROOT / "docs" / "plans" / "plan-02-clinical-baseline.html"
README = ROOT / "README.md"
PLAN3 = ROOT / "docs" / "plans" / "plan-03-molecular-increment.html"
FOLDS = ROOT / "data" / "folds.csv"

_ESTIMATE = re.compile(r"(\d+\.\d+) \(95% CI (\d+\.\d+) to (\d+\.\d+)\)")


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas baseline` first")
class TestBaselineReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.model = cohort.model_cohort(build)

    def test_it_describes_the_cohort_that_exists(self):
        deaths = sum(1 for r in self.model if r.died)
        self.assertIn(f"**{len(self.model):,} patients**", self.text)
        self.assertIn(f"{deaths:,} deaths", self.text)

    def test_it_describes_the_fold_file_that_exists(self):
        assignment = folds.read(FOLDS)
        folds.validate(assignment, self.model)
        self.assertIn(f"Folds: {assignment.n_folds}, seed {assignment.seed}", self.text)

    def test_it_names_the_snapshot_it_was_built_from(self):
        manifest = snapshot.read_manifest(DATA)
        self.assertIn(manifest["retrieved_utc"], self.text)

    def test_every_metric_carries_an_interval(self):
        """A bare point estimate anywhere in the report is a failure."""
        for line in self.text.splitlines():
            if not line.startswith("|") or "CI" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            for cell in cells:
                if re.fullmatch(r"\d+\.\d+", cell):
                    self.fail(f"bare point estimate in the report: {line}")

    def test_the_harder_bar_column_agrees_with_its_own_row(self):
        """The winner is whichever number is actually better, not whichever reads well."""
        rows = 0
        for line in self.text.splitlines():
            if not line.startswith("|") or " months |" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 5:
                continue
            _, metric, a_cell, b_cell, winner = cells
            a_match, b_match = _ESTIMATE.search(a_cell), _ESTIMATE.search(b_cell)
            if not (a_match and b_match):
                continue
            a, b = float(a_match.group(1)), float(b_match.group(1))
            if "Uno" in metric:        # higher is better
                expected = "A" if a >= b else "B"
            elif "Brier" in metric:    # lower is better
                expected = "A" if a <= b else "B"
            else:
                continue
            self.assertEqual(
                winner, expected,
                f"the report calls {winner} the harder bar, but the row says {expected}: {line}",
            )
            rows += 1
        self.assertGreaterEqual(rows, 4, "found no comparison rows to check")

    def test_the_assumption_failure_is_reported_not_buried(self):
        self.assertIn("violated", self.text)
        self.assertIn("D15", self.text)

    def test_the_treatment_coefficient_is_not_read_as_a_treatment_effect(self):
        self.assertIn("confounding by indication", self.text)

    def test_the_metrics_deviation_is_disclosed_in_the_report_itself(self):
        self.assertIn("scikit-survival", self.text)
        self.assertIn("pre-registration", self.text)

    def test_plan_02_states_the_same_scores_as_the_report(self):
        """The plan's M2 section is a hand-written page; the report is generated.

        Binding one to the other closes the loop: the report is already bound to
        the cohort, so a figure that drifts in the plan now fails here.
        """
        plan = PLAN2.read_text()
        checked = 0
        for line in self.text.splitlines():
            if not line.startswith("|") or " months |" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 5:
                continue
            for estimate in (cells[2], cells[3]):
                match = _ESTIMATE.search(estimate)
                if not match:
                    continue
                point, low, high = match.groups()
                self.assertIn(
                    f"{point} (95% CI {low} to {high})", plan,
                    f"Plan 02 no longer states {estimate!r}; the data moved and the "
                    "plan did not",
                )
                checked += 1
        self.assertGreaterEqual(checked, 8, "found too few figures to check")

    def test_the_readme_states_the_same_concordances_as_the_report(self):
        """The README is the entry point, so it drifts first and is read most."""
        readme = README.read_text()
        for horizon in (60, 120):
            for column in (2, 3):
                for line in self.text.splitlines():
                    if line.startswith(f"| {horizon} months | Uno's C |"):
                        cells = [c.strip() for c in line.strip("|").split("|")]
                        self.assertIn(
                            cells[column], readme,
                            f"the README no longer states {cells[column]!r}",
                        )

    def test_plan_03_states_the_cohort_and_bar_it_inherits(self):
        """Plan 03 quotes M1's and M2's figures. They must still be the real ones."""
        plan = PLAN3.read_text()
        deaths = sum(1 for r in self.model if r.died)
        self.assertIn(f"{len(self.model):,} patients", plan)
        self.assertIn(f"{deaths:,} deaths", plan)
        for line in self.text.splitlines():
            if line.startswith("| 60 months | Uno's C |"):
                point = _ESTIMATE.search(
                    [c.strip() for c in line.strip("|").split("|")][2]
                ).group(1)
                self.assertIn(
                    f"{point} at five years", plan,
                    "Plan 03 quotes a baseline figure the report no longer states",
                )
                self.assertIn(f"the index alone scored {point}", plan)

    def test_plan_02_names_the_same_harder_bar_as_the_report(self):
        plan = PLAN2.read_text()
        self.assertIn("Baseline A is the harder bar", plan)
        self.assertIn("**Baseline A** is the harder bar", self.text)


if __name__ == "__main__":
    unittest.main()
