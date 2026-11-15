"""Bind the transport report to the data, to M2's harder-bar choice, and to Plan 04."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from cohort_atlas import cohort, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORT = ROOT / "reports" / "transport.md"
PLAN4 = ROOT / "docs" / "plans" / "plan-04-transport.html"

_ESTIMATE = re.compile(r"(-?\d+\.\d+) \(95% CI (-?\d+\.\d+) to (-?\d+\.\d+)\)")


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas transport` first")
class TestTransportReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.records = cohort.model_cohort(build)

    def _rows(self, arm: str | None = None):
        """Rows of the per-site tables, optionally only one arm's."""
        current = None
        for line in self.text.splitlines():
            if line.startswith("## Arm"):
                current = line[3:].strip()
            if line.startswith("|") and " months |" in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 7 and (arm is None or (current or "").startswith(arm)):
                    yield cells

    def test_every_site_is_held_out_and_its_size_is_right(self):
        sizes = {}
        for r in self.records:
            sizes[r.acquisition_cohort] = sizes.get(r.acquisition_cohort, 0) + 1
        seen = {cells[0]: int(cells[1]) for cells in self._rows("Arm 1")}
        self.assertEqual(seen, sizes, "the report holds out different sites than exist")

    def test_every_difference_carries_an_interval(self):
        rows = [c for c in self._rows() if "no score" not in c[6]]
        self.assertGreaterEqual(len(rows), 20)
        for cells in rows:
            self.assertRegex(cells[6], _ESTIMATE, f"no interval: {cells}")

    def test_each_cell_names_which_baseline_it_used(self):
        """D23 compares against the harder bar; which one must be stated, not assumed."""
        for cells in self._rows():
            if "no score" in cells[6]:
                continue
            self.assertRegex(cells[4], r"\(B[AB]\)", f"no baseline named: {cells}")

    def test_no_pooled_average_is_reported(self):
        """D29. Checked structurally, not by matching a sentence I happened to write.

        "Mean predicted" is a legitimate column in the calibration tables, so a
        blanket ban on the word would be wrong. What must not exist is a ROW
        that averages the five sites into one figure.
        """
        banned = ("mean", "average", "pooled", "all sites", "overall", "combined")
        for line in self.text.splitlines():
            if not line.startswith("|"):
                continue
            first = line.strip("|").split("|")[0].strip().lower()
            self.assertNotIn(
                first, banned,
                f"a row pools the sites into one figure, which D29 forbids: {line}",
            )
        # And the reason is stated rather than left implicit.
        self.assertIn("Why there is no average here", self.text)
        self.assertIn("Five numbers, never one", self.text)

    def test_a_degenerate_split_is_labelled_not_hidden(self):
        if "| 0 |" in self.text:
            self.assertIn("selected nothing", self.text)
            self.assertIn("fell back to the clinical model", self.text)

    def test_it_does_not_claim_external_validation(self):
        self.assertIn("weaker evidence than an independent", self.text)
        self.assertIn("does not claim external validation", self.text)

    @unittest.skipUnless(PLAN4.exists(), "needs Plan 04")
    def test_plan_04_quotes_the_same_primary_differences(self):
        plan = PLAN4.read_text()
        checked = 0
        for cells in self._rows("Arm 1"):
            if not cells[2].startswith("60") or "Uno" not in cells[3]:
                continue
            self.assertIn(cells[6], plan, f"Plan 04 no longer states {cells[6]!r}")
            checked += 1
        self.assertGreaterEqual(checked, 5, "expected one row per site")


if __name__ == "__main__":
    unittest.main()
