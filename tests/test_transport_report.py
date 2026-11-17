"""Bind the transport report to the data, to M2's harder-bar choice, and to Plan 04."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from cohort_atlas import cohort, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORT = ROOT / "reports" / "transport.md"
README = ROOT / "README.md"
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

    # --- the README's M4 section ------------------------------------------------
    #
    # The README went five milestones without an M4 section at all: it reported
    # M1, M2, the answer and then the secondary, and the transport result existed
    # only in its own report and the case study. These bind the section that fills
    # that gap, in the same direction as the Plan 04 test above. Provenance in the
    # other direction — a figure on the page that no report contains — is already
    # covered for every page by test_no_page_states_an_estimate_no_report_contains.

    def _readme(self):
        """Whitespace-collapsed, with the typographic minus folded to ASCII.

        The prose wraps, so a figure and its range routinely straddle a newline;
        and prose uses \u2212 where the generated tables use a hyphen.
        """
        raw = README.read_text().replace("\u2212", "-")
        return re.sub(r"\s+", " ", raw)

    def _calibration(self, arm: str):
        """site -> {"gaps": {bin: gap}, "mean_gap": float} for one arm."""
        head = re.compile(r"\*\*(Arm \d).*?site (\d) held out")
        mean = re.compile(r"Mean absolute gap over \d+ scorable bins: (\d+\.\d+)")
        out, site = {}, None
        for line in self.text.splitlines():
            m = head.search(line)
            if m:
                site = m.group(2) if m.group(1) == arm else None
                if site:
                    out[site] = {"gaps": {}, "mean_gap": None}
                continue
            if site is None:
                continue
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) == 5 and cells[0].isdigit():
                    out[site]["gaps"][int(cells[0])] = float(cells[4])
                continue
            m = mean.search(line)
            if m:
                out[site]["mean_gap"] = float(m.group(1))
                site = None
        return out

    def test_the_readme_has_an_m4_section_at_all(self):
        self.assertIn("## Does it travel?", README.read_text())

    def test_the_readme_quotes_the_same_per_site_differences(self):
        readme, checked = self._readme(), 0
        for cells in self._rows("Arm 1"):
            if not cells[2].startswith("60") or "Uno" not in cells[3]:
                continue
            self.assertIn(
                cells[6], readme,
                f"the README no longer states site {cells[0]}'s increment {cells[6]!r}",
            )
            checked += 1
        self.assertEqual(checked, 5, "expected one row per site")

    def test_the_readme_states_the_same_ranges(self):
        """The range, not a mean — and both arms' ranges, read out of the report."""
        readme, found = self._readme(), {}
        for line in self.text.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 3 and cells[0].startswith("Arm ") and " to " in cells[2]:
                found[cells[0][:5]] = cells[2]
        self.assertEqual(sorted(found), ["Arm 1", "Arm 2"], f"parsed {found}")
        for arm, rng in found.items():
            self.assertIn(rng, readme, f"the README no longer states {arm}'s range {rng!r}")

    def test_the_readme_states_the_same_calibration_spread(self):
        gaps = [v["mean_gap"] for v in self._calibration("Arm 1").values()]
        self.assertEqual(len(gaps), 5, f"parsed {gaps}")
        self.assertNotIn(None, gaps)
        phrase = f"from {min(gaps):.3f} to {max(gaps):.3f}"
        self.assertIn(
            phrase, self._readme(),
            f"the README no longer states the calibration spread as {phrase!r}",
        )

    def test_the_readme_describes_the_top_risk_bin_correctly(self):
        """The claim is a measurement, so it is asserted rather than trusted.

        An earlier draft of this section said the top-risk bin was the
        worst-calibrated one at every site. It is not: at site 3 a middle bin is
        further out. What does hold at all five is the direction — the model is
        optimistic about its own highest-risk patients — so that is what the
        README says and this is the check that made it say so.
        """
        sites = self._calibration("Arm 1")
        self.assertEqual(len(sites), 5, f"parsed {sorted(sites)}")
        top = {}
        for site, data in sites.items():
            worst_bin = min(data["gaps"])
            gap = data["gaps"][worst_bin]
            self.assertGreater(
                gap, 0,
                f"site {site}'s highest-risk bin is no longer over-predicted ({gap}); "
                "the README says it is, at every site",
            )
            top[site] = gap
        phrase = f"+{min(top.values()):.3f} to +{max(top.values()):.3f}"
        self.assertIn(
            phrase, self._readme(),
            f"the README no longer states the top-bin spread as {phrase!r}",
        )


if __name__ == "__main__":
    unittest.main()
