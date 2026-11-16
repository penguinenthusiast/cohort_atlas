"""The explorer's payload: parsed from the reports, and stale the moment they move.

The explorer is the most-read surface this project has, and the one recurring
failure here has been a figure that was right when written and wrong three
commits later. So the page states no number of its own: every figure comes
from the bundle, the bundle is parsed from the committed reports, and the
bundle records which reports it was built from.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from cohort_atlas import cohort, publish, snapshot
from cohort_atlas.transport import MIN_EVENTS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORTS = ROOT / "reports"
EXPLORER = ROOT / "docs" / "explorer"
BUNDLE = EXPLORER / "cohort.json"
PAGE = EXPLORER / "index.html"


@unittest.skipUnless(BUNDLE.exists(), "run `cohort-atlas publish` first")
class TestTheBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = json.loads(BUNDLE.read_text())

    def test_it_was_built_from_the_reports_as_they_are_now(self):
        """The staleness guard. A report moving without a rebuild fails here."""
        for name, recorded in self.bundle["sources"].items():
            actual = hashlib.sha256((REPORTS / f"{name}.md").read_bytes()).hexdigest()[:16]
            self.assertEqual(
                actual, recorded,
                f"reports/{name}.md changed since the explorer was built. "
                "Run `cohort-atlas publish` rather than editing the page.",
            )

    def test_every_figure_matches_a_fresh_parse_of_the_reports(self):
        fresh = publish.read_figures(REPORTS)
        for key in ("horizon", "min_events", "noise_floor"):
            self.assertEqual(self.bundle[key], fresh[key], key)
        self.assertEqual(self.bundle["increment"], fresh["increment"])
        self.assertEqual(self.bundle["baseline"], fresh["baseline"])
        self.assertEqual(self.bundle["transport"], fresh["transport"])

    def test_the_minimum_is_the_project_wide_one(self):
        self.assertEqual(self.bundle["min_events"], MIN_EVENTS)

    def test_there_is_exactly_one_increment(self):
        """D35, made structural: no filter path can produce a second one."""
        text = BUNDLE.read_text()
        self.assertEqual(text.count('"increment"'), 1)
        self.assertIsInstance(self.bundle["increment"]["point"], float)

    def test_no_expression_value_reaches_the_browser(self):
        """D37 ships clinical rows only. Checked by shape, not by intention."""
        allowed = {"id", "t", "e", "g", "n", "er", "c", "s"}
        for row in self.bundle["patients"]:
            self.assertEqual(set(row), allowed, f"unexpected field in {row}")
        # Every row value is a short label or a number, never a float vector.
        for row in self.bundle["patients"]:
            for key, value in row.items():
                self.assertIsInstance(value, (str, int, float), key)
                if isinstance(value, str):
                    self.assertLess(len(value), 24, f"{key} looks like payload, not a label")
        # And the matrix itself is nowhere near this file.
        self.assertLess(
            BUNDLE.stat().st_size, 1_000_000,
            "the bundle is large enough to be carrying expression values",
        )

    def test_the_rows_are_the_model_cohort(self):
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        records = cohort.model_cohort(build)
        self.assertEqual(len(self.bundle["patients"]), len(records))
        self.assertEqual(
            sorted(r["id"] for r in self.bundle["patients"]),
            sorted(r.patient_id for r in records),
        )

    def test_the_script_payload_matches_the_json(self):
        script = (EXPLORER / "cohort-data.js").read_text()
        start = script.index("window.COHORT_ATLAS = ") + len("window.COHORT_ATLAS = ")
        self.assertEqual(json.loads(script[start:].rstrip().rstrip(";")), self.bundle)


@unittest.skipUnless(PAGE.exists(), "needs the explorer page")
class TestThePageStatesNothing(unittest.TestCase):
    """The page must not contain a figure of its own to disagree with."""

    @classmethod
    def setUpClass(cls):
        cls.page = PAGE.read_text()
        cls.bundle = json.loads(BUNDLE.read_text())

    def test_the_increment_is_not_written_into_the_page(self):
        for value in (
            f"{self.bundle['increment']['point']:.3f}",
            f"{self.bundle['baseline']['score']:.3f}",
            f"{self.bundle['noise_floor']:.3f}",
        ):
            self.assertNotIn(
                value, self.page,
                f"{value} is typed into the page; it must come from the bundle",
            )

    def test_the_cohort_size_is_not_written_into_the_page(self):
        self.assertNotIn("1,793", self.page)
        self.assertNotIn("1793", self.page)

    def test_it_loads_the_payload_without_a_server(self):
        """Plan 05 says it opens from disk; fetch is blocked over file://."""
        self.assertIn('<script src="cohort-data.js">', self.page)
        self.assertIn("window.COHORT_ATLAS", self.page)

    def test_it_honours_reduced_motion(self):
        self.assertIn("prefers-reduced-motion", self.page)

    def test_the_increment_carries_no_transition(self):
        """The one number that must never animate."""
        claim = self.page[self.page.index(".claim {"):self.page.index(".claim dl")]
        self.assertNotIn("transition", claim)


@unittest.skipUnless(REPORTS.exists(), "needs the reports")
class TestParsingMustFail(unittest.TestCase):
    def test_a_report_without_the_increment_row_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            (fake / "molecular-increment.md").write_text("# nothing useful here\n")
            (fake / "transport.md").write_text("# nor here\n")
            with self.assertRaises(publish.ReportError) as caught:
                publish.read_figures(fake)
            self.assertIn("parsed, never typed", str(caught.exception))

    def test_a_report_without_the_transport_rows_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            (fake / "molecular-increment.md").write_text(
                (REPORTS / "molecular-increment.md").read_text()
            )
            (fake / "transport.md").write_text("# no per-site rows\n")
            with self.assertRaises(publish.ReportError):
                publish.read_figures(fake)


if __name__ == "__main__":
    unittest.main()
