"""Plan 07 quotes figures. This reads every one of them back out of `reports/`.

`test_plan02_figures.py` has worked this way since M2, and Plan 06 followed it:
a plan is a page, and a page that quotes the data has to be bound to it or it
drifts. Plan 07 is the page that justified building an age-adjusted arm, and
almost every figure on it is a committed result rather than a count from the
snapshot -- the two clinical baselines on three endpoints, the four asymmetry
pairs, the coefficients that make age the first suspect, and the floors the new
arm may not borrow. So this parses the reports rather than recomputing from the
cohort, which is the right source for a claim about what was already measured.

The plan's whole argument rests on three of these in particular: that Baseline B
is the harder bar in eleven of twelve cells, that the twelfth is the
pre-registered primary cell, and that the gap there is larger than the primary
increment. If a rerun moves any of them, the plan's reasoning changes and this
fails rather than the page quietly going stale.
"""

from __future__ import annotations

import html
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PLAN = ROOT / "docs" / "plans" / "plan-07-age-adjustment.html"

BASELINE_REPORTS = {
    "os": REPORTS / "clinical-baseline.md",
    "dss": REPORTS / "clinical-baseline-dss.md",
    "other": REPORTS / "clinical-baseline-other.md",
}
DSS_REPORT = REPORTS / "disease-specific-survival.md"


def page_text(path: Path) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", path.read_text(), flags=re.S)
    raw = html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("−", "-")
    raw = re.sub(r"\s+", " ", raw)
    return re.sub(r"\s+([,.;:%)])", r"\1", raw)


def harder_bar_table(path: Path) -> dict:
    """The five-column grid every baseline report ends with: A, B and which is harder."""
    cells = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|") or " months |" not in line:
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) != 5:
            continue
        metric = "concordance" if "Uno" in c[1] else "brier"
        cells[(int(c[0].split()[0]), metric)] = {
            "A": float(c[2].split()[0]), "B": float(c[3].split()[0]), "harder": c[4],
        }
    return cells


def coefficient(path: Path, baseline: str, term: str) -> dict:
    """One row of a baseline's coefficient table."""
    section = path.read_text().split(f"## Baseline {baseline} ·")[1].split("## ")[0]
    for line in section.splitlines():
        if line.startswith(f"| `{term}` |"):
            c = [x.strip() for x in line.strip("|").split("|")]
            return {"coef": float(c[1]), "p": c[3]}
    raise AssertionError(f"Baseline {baseline} no longer has a {term!r} coefficient")


@unittest.skipUnless(PLAN.exists() and DSS_REPORT.exists(), "needs the plan and M5")
class TestPlan07Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = page_text(PLAN)
        cls.bars = {k: harder_bar_table(v) for k, v in BASELINE_REPORTS.items()}

    def assertStated(self, phrase: str, what: str):
        if re.sub(r"\s+", " ", phrase) not in self.page:
            self.fail(
                f"Plan 07 no longer states {what}: {phrase!r}. "
                "The data moved and the page did not."
            )

    # -- the argument for pinning the comparator (D53) -----------------------

    def test_the_twelve_cell_table_matches_the_three_baseline_reports(self):
        """Every A and B value on the plan's grid comes from a committed report."""
        checked = 0
        for endpoint, cells in self.bars.items():
            for (horizon, metric), values in cells.items():
                self.assertStated(
                    f"{values['A']:.3f}", f"Baseline A on {endpoint} at {horizon} ({metric})"
                )
                self.assertStated(
                    f"{values['B']:.3f}", f"Baseline B on {endpoint} at {horizon} ({metric})"
                )
                checked += 1
        self.assertEqual(checked, 12, "the three baseline reports no longer give 12 cells")

    def test_baseline_b_is_the_harder_bar_in_eleven_of_the_twelve(self):
        harder = [v["harder"] for cells in self.bars.values() for v in cells.values()]
        self.assertEqual(harder.count("B"), 11, f"the harder bars moved: {harder}")
        self.assertEqual(harder.count("A"), 1)
        self.assertStated("eleven of the twelve", "the count the pin rests on")

    def test_the_one_exception_is_the_pre_registered_primary_cell(self):
        exception = [
            (endpoint, horizon, metric)
            for endpoint, cells in self.bars.items()
            for (horizon, metric), v in cells.items()
            if v["harder"] == "A"
        ]
        self.assertEqual(exception, [("os", 60, "concordance")],
                         "the cell where the pin disagrees with D23 has moved")
        self.assertStated("pre-registered primary cell", "which cell the exception is")

    def test_the_gap_in_that_cell_is_stated_and_is_larger_than_the_increment(self):
        cell = self.bars["os"][(60, "concordance")]
        gap = cell["A"] - cell["B"]
        self.assertStated(f"{gap:.3f}", "the gap between the two bars in the primary cell")
        increment = self._dss_estimate("| Overall (primary) | Arm 1 · screened Cox | 60 months | Uno's C |")
        self.assertGreater(
            gap, increment,
            "the plan says the gap is larger than the primary increment, and it is not",
        )

    # -- the reading already in the tables -----------------------------------

    def _dss_rows(self):
        for line in DSS_REPORT.read_text().splitlines():
            if line.startswith("|") and " months |" in line:
                yield [x.strip() for x in line.strip("|").split("|")]

    def _dss_estimate(self, prefix: str) -> float:
        for line in DSS_REPORT.read_text().splitlines():
            if line.startswith(prefix):
                return float(re.search(r"(-?\d+\.\d+) \(95% CI", line).group(1))
        raise AssertionError(f"the secondary's report no longer has a row {prefix!r}")

    def test_the_four_asymmetry_pairs_are_the_ones_the_report_holds(self):
        """The same four pairs `test_age_reading` binds to the README, on the plan."""
        pairs = []
        for c in self._dss_rows():
            if (len(c) == 8 and c[0] == "Disease-specific" and c[1].startswith("Arm 1")
                    and "Uno" in c[3] and "Baseline B" in c[4]):
                pairs.append((float(c[4].split()[0]), float(c[5])))
            elif len(c) == 6 and "harder bar" in c[1]:
                pairs.append((float(c[2]), float(c[3])))
        self.assertEqual(len(pairs), 4, f"expected four pairs, got {pairs}")
        for baseline, arm in pairs:
            self.assertStated(f"{baseline:.3f}", "a baseline value in the asymmetry table")
            self.assertStated(f"{arm:.3f}", "an arm value in the asymmetry table")

    def test_the_control_figures_the_gap_section_quotes(self):
        for prefix, what in (
            ("| 120 months | the predictor the arm carries", "the control at ten years"),
            ("| Disease-specific | Arm 1 · screened Cox | 120 months | Uno's C |",
             "disease death at the same horizon"),
        ):
            for line in DSS_REPORT.read_text().splitlines():
                if line.startswith(prefix):
                    estimate = re.search(
                        r"-?\d+\.\d+ \(95% CI -?\d+\.\d+ to -?\d+\.\d+\)", line
                    ).group(0)
                    self.assertStated(estimate, what)
                    break
            else:
                self.fail(f"the secondary's report no longer has a row {prefix!r}")

    def test_the_two_baselines_on_the_control_endpoint_and_their_distance(self):
        cell = self.bars["other"][(60, "concordance")]
        self.assertStated(f"{cell['A']:.3f}", "Baseline A on the control endpoint")
        self.assertStated(f"{cell['B']:.3f}", "Baseline B on the control endpoint")
        self.assertStated(f"{cell['B'] - cell['A']:.3f}", "the distance M5 pinned away from")

    # -- why Baseline B is the right thing to adjust against -----------------

    def test_the_three_age_coefficients_are_the_fitted_ones(self):
        for endpoint, path in BASELINE_REPORTS.items():
            row = coefficient(path, "B", "age")
            self.assertStated(f"{row['coef']:.4f}", f"Baseline B's age coefficient on {endpoint}")

    def test_the_index_is_near_null_on_the_control_endpoint(self):
        row = coefficient(BASELINE_REPORTS["other"], "B", "npi")
        self.assertStated(f"{row['coef']:.4f}", "the index coefficient on the control endpoint")
        self.assertStated(row["p"], "the index p-value on the control endpoint")
        self.assertGreater(
            float(row["p"]), 0.05,
            "the plan calls the index near-null on this endpoint, and it is no longer",
        )

    # -- the floors the new arm may not borrow (D55) -------------------------

    def test_the_committed_floors_are_the_ones_the_plan_says_cannot_transfer(self):
        import json
        for name, what in (("increment-figures.json", "the primary's floor"),
                           ("dss-figures.json", "the secondary's floor")):
            floor = json.loads((REPORTS / name).read_text())["negative_control"]["floor"]
            self.assertStated(f"{floor:.3f}", what)

    # -- the cohort the arm is fitted on -------------------------------------

    def test_the_cohort_and_matrix_the_plan_describes(self):
        import json
        figures = json.loads((REPORTS / "increment-figures.json").read_text())
        self.assertStated(f"{figures['n']:,} patients", "the model cohort")
        self.assertStated(f"{figures['genes']:,} genes", "the matrix")
        self.assertStated(f"{figures['folds']} frozen folds", "the committed folds")


if __name__ == "__main__":
    unittest.main()
