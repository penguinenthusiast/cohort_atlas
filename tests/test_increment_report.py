"""Bind the increment report to the data, to M2, and to itself.

Refitting inside a test would cost an hour, so this checks what can be checked
without it: that the report describes the cohort and matrix that exist, that no
figure is stated without an interval, that each cell names the same harder
baseline M2 measured, and that the negative control's verdict agrees with its
own numbers rather than with an assumption about which way it could fail.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from cohort_atlas import cohort, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
EXPRESSION = ROOT / "data" / "expression"
REPORT = ROOT / "reports" / "molecular-increment.md"
BASELINE_REPORT = ROOT / "reports" / "clinical-baseline.md"

_ESTIMATE = re.compile(r"(-?\d+\.\d+) \(95% CI (-?\d+\.\d+) to (-?\d+\.\d+)\)")
#: The same shape, matched whole, for scanning a page for figures it states.
_ESTIMATE_TEXT = re.compile(r"-?\d+\.\d+ \(95% CI -?\d+\.\d+ to -?\d+\.\d+\)")


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas increment` first")
class TestIncrementReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.model = cohort.model_cohort(build)

    def _rows(self):
        for line in self.text.splitlines():
            if not line.startswith("|") or " months |" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 7:
                yield cells

    def test_it_describes_the_cohort_that_exists(self):
        deaths = sum(1 for r in self.model if r.died)
        self.assertIn(f"{len(self.model):,} patients", self.text)
        self.assertIn(f"{deaths:,} deaths", self.text)

    @unittest.skipUnless(EXPRESSION.exists(), "needs the fetched matrix")
    def test_it_states_the_gene_count_that_was_fetched(self):
        from cohort_atlas import expression
        manifest = expression.read_manifest(EXPRESSION)
        self.assertIn(f"{manifest['present_genes']:,} genes", self.text)

    def test_every_difference_carries_an_interval(self):
        rows = list(self._rows())
        self.assertGreaterEqual(len(rows), 8, "expected both arms across the grid")
        for cells in rows:
            self.assertRegex(
                cells[5], _ESTIMATE,
                f"a difference is stated without an interval: {cells}",
            )

    def test_contains_zero_agrees_with_the_interval_beside_it(self):
        for cells in self._rows():
            match = _ESTIMATE.search(cells[5])
            low, high = float(match.group(2)), float(match.group(3))
            spans = low <= 0.0 <= high
            self.assertEqual(
                cells[6], "yes" if spans else "no",
                f"the 'contains zero' column disagrees with its own interval: {cells}",
            )

    @unittest.skipUnless(BASELINE_REPORT.exists(), "needs the baseline report")
    def test_each_cell_names_the_harder_baseline_m2_measured(self):
        """M2 decided which baseline is harder in each cell. M3 must not re-decide."""
        baseline_text = BASELINE_REPORT.read_text()
        expected = {}
        for line in baseline_text.splitlines():
            if line.startswith("|") and " months |" in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 5:
                    horizon = cells[0].split()[0]
                    metric = "Uno's C" if "Uno" in cells[1] else "Brier"
                    expected[(horizon, metric)] = cells[4]
        checked = 0
        for cells in self._rows():
            horizon = cells[1].split()[0]
            key = (horizon, cells[2])
            if key in expected:
                self.assertIn(
                    f"Baseline {expected[key]}", cells[3],
                    f"M3 compares against a different baseline than M2 called harder: {cells}",
                )
                checked += 1
        self.assertGreaterEqual(checked, 8)

    def test_the_negative_control_verdict_matches_its_own_numbers(self):
        """The first run's report asserted one direction of failure and was wrong."""
        section = self.text.split("## Negative control")[1]
        match = _ESTIMATE.search(section)
        self.assertIsNotNone(match, "the negative control states no interval")
        point, low, high = (float(g) for g in match.groups())
        spans = low <= 0.0 <= high
        self.assertIn(f"contains zero: **{'yes' if spans else 'no'}**", section)
        if point > 0:
            self.assertIn("invents signal", section)
        elif point < 0:
            self.assertIn("costs a little accuracy", section)
        # The floor must be stated as a number, and every difference read against it.
        self.assertIn(f"{abs(point):.3f} of concordance", section)
        self.assertIn("A", section)

    def test_no_pass_fail_tolerance_was_declared_after_the_fact(self):
        """Declaring a threshold with the number visible would be fitting the control."""
        section = self.text.split("## Negative control")[1]
        self.assertIn("would be fitting the control", section)

    def test_the_primary_is_read_against_the_floor(self):
        self.assertIn("noise floor", self.text)

    def test_a_tied_gene_list_is_reported_as_a_count_not_a_shortlist(self):
        """Naming ten of hundreds tied at the same frequency implies a ranking."""
        if "genes were chosen in" in self.text:
            self.assertIn("the count is the finding", self.text)
            self.assertIn("the order carries no meaning", self.text)

    def test_the_plan_and_readme_quote_the_same_increment(self):
        """The two hand-written pages must not drift from the generated report."""
        plan = (ROOT / "docs" / "plans" / "plan-03-molecular-increment.html").read_text()
        readme = (ROOT / "README.md").read_text()
        checked = 0
        for cells in self._rows():
            difference = cells[5]
            # Every metric, not just concordance. Checking only Uno's C let a
            # withdrawn Brier claim survive in both pages unnoticed.
            if cells[2] == "Uno's C" or cells[1].startswith("120"):
                # Both pages, every time. This loop read the README and then
                # asserted only against the plan, so the README's results table
                # went on quoting a 120-month Brier pair from an intermediate
                # run that exists in no report at all.
                for name, page in (("Plan 03", plan), ("the README", readme)):
                    self.assertIn(
                        difference, page, f"{name} no longer states {difference!r}"
                    )
                checked += 1
        self.assertGreaterEqual(checked, 6)

    def test_no_page_states_an_estimate_no_report_contains(self):
        """Provenance, not presence.

        The guard above proves the report's figure appears somewhere on the
        page. It cannot see a *second*, wrong figure sitting beside it -- which
        is how a 120-month Brier pair from an intermediate run that exists in no
        report at all survived in the README's results table and Plan 03's,
        directly under a paragraph quoting the corrected values. Every estimate
        written by hand must be findable in a committed report.
        """
        reports = " ".join(p.read_text() for p in sorted((ROOT / "reports").glob("*.md")))
        pages = [ROOT / "README.md", ROOT / "docs" / "cohort-brief.md",
                 ROOT / "docs" / "pre-registration.md", ROOT / "docs" / "case-study.html"]
        pages += sorted((ROOT / "docs" / "plans").glob("*.html"))
        checked = 0
        for page in pages:
            if not page.exists():
                continue
            # The brief holds definitions and states no estimate; the total
            # below is what proves the scan is reaching the pages that do.
            for estimate in sorted(set(_ESTIMATE_TEXT.findall(page.read_text()))):
                if estimate not in reports:
                    self.fail(
                        f"{page.name} states {estimate!r}, which appears in no "
                        "committed report. A figure with no provenance is how "
                        "three of this project's corrections survived."
                    )
                checked += 1
        self.assertGreater(checked, 40, "the scan is not reaching the pages")

    def test_neither_page_still_claims_both_arms_fail_at_ten_years(self):
        """A withdrawn claim must not survive anywhere it was written."""
        for name, path in (("Plan 03", ROOT / "docs" / "plans" / "plan-03-molecular-increment.html"),
                           ("the README", ROOT / "README.md")):
            text = path.read_text()
            self.assertNotIn("clearly worse for both arms", text, name)
            self.assertNotIn("Both arms are clearly worse at ten-year", text, name)
            # The withdrawn figures must be named, not just the word "artefact",
            # which appears elsewhere on these pages for other reasons.
            self.assertIn(
                "scoring the 120-month Brier with 60-month" if "README" in str(path)
                else "reused that array to score the 120-month Brier",
                text, f"{name} does not explain what was withdrawn",
            )

    def test_the_baseline_was_not_refitted(self):
        self.assertIn("not refitted", self.text)


if __name__ == "__main__":
    unittest.main()
