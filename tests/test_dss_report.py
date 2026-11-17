"""Bind the secondary's report to the data, to the primary, and to D42 and D51.

The secondary is the one result in this project with a motive to drift. Its
endpoint is closer to the biological question, its baseline is stronger, and it
was run with the primary's disappointing answer already visible. So the rules
that were written before it was fitted are asserted here rather than trusted:
the headline does not move (D51), neither endpoint ever appears without the
other (D50), and the assumption the endpoint rests on travels with its figure
including into the metric weights (D42, as amended at approval).
"""

from __future__ import annotations

import html
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORT = REPORTS / "disease-specific-survival.md"
PRIMARY_REPORT = REPORTS / "molecular-increment.md"
BASELINE_REPORT = REPORTS / "clinical-baseline-dss.md"
PREDICTIONS = REPORTS / "baseline-predictions-dss.csv"
PRIMARY_PREDICTIONS = REPORTS / "baseline-predictions.csv"

_ESTIMATE = re.compile(r"(-?\d+\.\d+) \(95% CI (-?\d+\.\d+) to (-?\d+\.\d+)\)")
_ESTIMATE_TEXT = re.compile(r"-?\d+\.\d+ \(95% CI -?\d+\.\d+ to -?\d+\.\d+\)")

#: Every page a reader might meet either increment on.
PAGES = [
    ROOT / "README.md",
    ROOT / "docs" / "case-study.html",
    ROOT / "docs" / "cohort-brief.md",
    ROOT / "docs" / "pre-registration.md",
] + sorted((ROOT / "docs" / "plans").glob("*.html"))


def page_text(path: Path) -> str:
    raw = path.read_text()
    if path.suffix == ".html":
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", raw.replace("−", "-"))


def primary_increment() -> str:
    """The published primary, parsed out of its own report rather than typed."""
    for line in PRIMARY_REPORT.read_text().splitlines():
        if line.startswith("| Arm 1 · screened Cox | 60 months | Uno's C |"):
            return _ESTIMATE_TEXT.search(line).group(0)
    raise AssertionError("the primary report no longer states its headline cell")


def secondary_increment() -> str:
    section = REPORT.read_text().split("## At the pre-registered primary cell")[1]
    for line in section.splitlines():
        if line.startswith("- Disease-specific survival"):
            return _ESTIMATE_TEXT.search(line).group(0)
    raise AssertionError("the secondary report no longer states its headline cell")


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas increment --endpoint dss` first")
class TestTheSecondaryReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()

    def _rows(self):
        for line in self.text.splitlines():
            if not line.startswith("|") or " months |" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 8:
                yield cells

    def test_it_states_the_endpoint_and_what_a_non_event_is_censored_at(self):
        self.assertIn("disease-specific survival", self.text)
        self.assertIn("last contact, or death from another cause", self.text)

    def test_every_difference_carries_an_interval(self):
        rows = list(self._rows())
        self.assertGreaterEqual(len(rows), 16, "expected both endpoints across the grid")
        for cells in rows:
            self.assertRegex(
                cells[6], _ESTIMATE,
                f"a difference is stated without an interval: {cells}",
            )

    def test_contains_zero_agrees_with_the_interval_beside_it(self):
        for cells in self._rows():
            match = _ESTIMATE.search(cells[6])
            low, high = float(match.group(2)), float(match.group(3))
            self.assertEqual(
                cells[7], "yes" if low <= 0.0 <= high else "no",
                f"the 'contains zero' column disagrees with its own interval: {cells}",
            )

    def test_both_endpoints_appear_in_the_grid(self):
        """D50. Every secondary row is printed beside its primary twin."""
        endpoints = {cells[0] for cells in self._rows()}
        self.assertEqual(endpoints, {"Disease-specific", "Overall (primary)"})
        counts = [sum(1 for c in self._rows() if c[0] == e) for e in sorted(endpoints)]
        self.assertEqual(counts[0], counts[1], "the two grids are not the same shape")

    @unittest.skipUnless(BASELINE_REPORT.exists(), "needs the refit baseline report")
    def test_each_cell_names_the_harder_baseline_this_endpoint_measured(self):
        """M5 must not re-decide which bar is harder, exactly as M3 must not."""
        expected = {}
        for line in BASELINE_REPORT.read_text().splitlines():
            if line.startswith("|") and " months |" in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 5:
                    metric = "Uno's C" if "Uno" in cells[1] else "Brier"
                    expected[(cells[0].split()[0], metric)] = cells[4]
        checked = 0
        for cells in self._rows():
            if cells[0] != "Disease-specific":
                continue
            key = (cells[2].split()[0], cells[3])
            if key in expected:
                self.assertIn(
                    f"Baseline {expected[key]}", cells[4],
                    f"the secondary compares against a different baseline than its own "
                    f"refit measured as harder: {cells}",
                )
                checked += 1
        self.assertGreaterEqual(checked, 8)


@unittest.skipUnless(REPORT.exists(), "needs the secondary report")
class TestD42TravelsWithTheFigure(unittest.TestCase):
    """The amendment made at approval: the assumption is in the weights too."""

    @classmethod
    def setUpClass(cls):
        # The report wraps its prose, so sentences are matched against a
        # whitespace-collapsed copy rather than the raw line breaks.
        cls.text = re.sub(r"\s+", " ", REPORT.read_text())

    def test_it_states_the_censoring_assumption(self):
        self.assertIn("cannot be tested in this", self.text)
        self.assertIn("same risk of dying from the disease", self.text)

    def test_it_states_the_age_gap_that_makes_the_assumption_doubtful(self):
        self.assertIn("70.5", self.text)
        self.assertIn("61.1", self.text)

    def test_it_refuses_to_compare_brier_scores_across_endpoints(self):
        self.assertIn("not comparable with the primary", self.text)
        self.assertIn("not better calibration", self.text)

    def test_it_says_the_assumption_is_inside_the_metric_weights(self):
        """Without this sentence the limitation reads as cosmetic. It is not."""
        self.assertIn("inside the metric weights", self.text)
        self.assertIn("inverse probability of remaining uncensored", self.text)

    def test_it_denies_being_a_competing_risks_analysis(self):
        self.assertIn("not a competing-risks analysis", self.text)
        for forbidden in ("Fine–Gray model of", "cumulative incidence of death"):
            self.assertNotIn(forbidden, self.text)


@unittest.skipUnless(REPORT.exists(), "needs the secondary report")
class TestTheSecondaryDidNotBorrowThePrimarysBar(unittest.TestCase):
    """D46. The most plausible way this analysis goes quietly wrong."""

    def test_the_report_names_the_prediction_file_it_used(self):
        self.assertIn(PREDICTIONS.name, REPORT.read_text())

    def test_the_two_prediction_files_are_not_the_same_file(self):
        self.assertTrue(PREDICTIONS.exists(), "the refit predictions are not committed")
        self.assertNotEqual(
            PREDICTIONS.read_bytes(), PRIMARY_PREDICTIONS.read_bytes(),
            "the secondary is reading a bar fitted to the primary's event definition",
        )

    def test_the_folds_were_read_and_not_reassigned(self):
        from cohort_atlas import folds

        assignment = folds.read(ROOT / "data" / "folds.csv")
        self.assertEqual(assignment.seed, 20261114)
        self.assertIn("never reassigned", REPORT.read_text())


@unittest.skipUnless(REPORT.exists() and PRIMARY_REPORT.exists(), "needs both reports")
class TestTheHeadlineDidNotMove(unittest.TestCase):
    """D51, fixed in writing before either number existed."""

    def test_the_report_leads_with_the_primary(self):
        text = REPORT.read_text()
        head = text.split("## What was fitted on")[0]
        self.assertIn(primary_increment(), head,
                      "the secondary's report does not open with the primary's answer")
        self.assertIn("still the primary", head)

    def test_it_quotes_the_pre_registration_next_to_the_figure(self):
        self.assertIn(
            "cannot be quietly replaced by a better-looking secondary", REPORT.read_text()
        )

    def test_the_case_study_headline_is_still_the_primary(self):
        page = ROOT / "docs" / "case-study.html"
        if not page.exists():
            self.skipTest("no case study")
        text = page_text(page)
        point = primary_increment().split()[0]
        self.assertIn(
            f"changes concordance by {point}, and the interval contains zero", text,
            "the case study's headline no longer states the primary increment",
        )

    def test_neither_increment_ever_appears_on_a_page_without_the_other(self):
        """D50 as an assertion. A promise in prose is how three figures went stale."""
        primary, secondary = primary_increment(), secondary_increment()
        if primary == secondary:
            self.skipTest("the two endpoints produced the same interval")
        checked = 0
        for page in PAGES:
            if not page.exists():
                continue
            text = page_text(page)
            has_primary, has_secondary = primary in text, secondary in text
            if has_secondary:
                self.assertTrue(
                    has_primary,
                    f"{page.name} states the secondary increment {secondary!r} without "
                    f"the primary's {primary!r}. The pre-registration declared the "
                    "secondary so the two would travel together.",
                )
                checked += 1
        self.assertGreater(
            checked, 0, "no page states the secondary; the pairing guard is not reaching"
        )


@unittest.skipUnless(REPORT.exists(), "needs the secondary report")
class TestWhatWasRefusedIsRecorded(unittest.TestCase):
    """D49. A refusal that is not written down is indistinguishable from an oversight."""

    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()

    _rows = TestTheSecondaryReport._rows

    def test_the_transport_refusal_is_stated_with_its_evidence(self):
        self.assertIn("No leave-one-site-out transport test on this endpoint", self.text)
        self.assertIn("could not be separated", self.text)

    def test_the_per_site_table_is_the_evidence_for_the_refusal(self):
        section = self.text.split("What was not run")[1]
        rows = [l for l in section.splitlines() if l.startswith("| ") and "%" in l]
        self.assertGreaterEqual(len(rows), 5, "a site is missing from the refusal's table")

    def test_the_noise_floor_was_re_measured_rather_than_borrowed(self):
        """D47. The floor depends on the event structure, which changed."""
        self.assertIn("Negative control, re-measured on this endpoint", self.text)
        self.assertIn("would be fitting the control", self.text)
        section = self.text.split("## Negative control, re-measured")[1]
        self.assertRegex(section, _ESTIMATE)

    def test_the_control_is_read_against_a_floor_measured_the_same_way(self):
        """The mistake this nearly made, and the one M3 already paid for once.

        The control's two clinical baselines are 0.233 apart on this endpoint, so
        comparing the arm against the harder bar while the floor is measured the
        same way gives -0.159 against -0.340 -- both dominated by the baseline
        gap, and neither about expression. Every row of the control's table must
        therefore carry a floor measured against the same comparator.
        """
        section = self.text.split("## The other-cause control")[1]
        rows = [l for l in section.splitlines()
                if l.startswith("| ") and "months |" in l and "Horizon" not in l]
        self.assertGreaterEqual(len(rows), 4, "the control is no longer reported both ways")
        pinned = [r for r in rows if "the predictor the arm carries" in r]
        harder = [r for r in rows if "the harder bar" in r]
        self.assertTrue(pinned, "the control is not reported against the predictor it carries")
        self.assertTrue(harder, "the control no longer reports D23's harder-bar reading")
        for row in pinned:
            cells = [c.strip() for c in row.strip("|").split("|")]
            self.assertRegex(
                cells[-1], _ESTIMATE,
                f"a pinned control row has no floor measured the same way: {cells}",
            )

    def test_the_harder_bar_rule_is_unchanged_for_the_reported_endpoints(self):
        """Pinning the comparator is scoped to the control (D48). D23 still holds."""
        self.assertIn("D23's harder-bar rule for the primary is unchanged", self.text)
        for cells in TestTheSecondaryReport._rows(self):
            if cells[0] == "Disease-specific":
                self.assertIn("Baseline", cells[4])

    def test_the_two_predictions_are_scored_not_quietly_dropped(self):
        flat = re.sub(r"\s+", " ", self.text)
        section = flat.split("## The two predictions Plan 06 recorded")[1]
        blocks = section.split("**Prediction ")[1:]
        self.assertEqual(len(blocks), 2, "Plan 06 recorded two predictions")
        for block in blocks:
            self.assertRegex(
                block, r"\*\*(held|did not hold|Held|Did not hold)",
                "a prediction was recorded and never scored",
            )


if __name__ == "__main__":
    unittest.main()
