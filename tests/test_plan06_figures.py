"""Plan 06 states counts. This recomputes every one of them from the snapshot.

`test_plan02_figures.py` has worked this way since M2: the plan is a page, and a
page that quotes the data has to be bound to it or it drifts. Plan 06 is the
page that justified running the declared secondary, so its feasibility figures
are the ones a reader would check first.

The computation lives in the test, not in the package, so the plan and the
package cannot agree with each other while both being wrong about the data.
"""

from __future__ import annotations

import html
import re
import statistics
import unittest
from pathlib import Path

from cohort_atlas import cohort, endpoint, folds, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
FOLDS = ROOT / "data" / "folds.csv"
PLAN = ROOT / "docs" / "plans" / "plan-06-declared-secondary.html"
HORIZON, LATE = 60, 120


def page_text(path: Path) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", path.read_text(), flags=re.S)
    raw = html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("−", "-")
    raw = re.sub(r"\s+", " ", raw)
    return re.sub(r"\s+([,.;:%)])", r"\1", raw)


@unittest.skipUnless(PLAN.exists() and DATA.exists(), "needs the plan and the snapshot")
class TestPlan06Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = page_text(PLAN)
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.model = cohort.model_cohort(build)
        cls.assignment = folds.read(FOLDS)
        folds.validate(cls.assignment, cls.model)
        cls.support = endpoint.support(cls.model, cls.assignment, (HORIZON, LATE))

    def assertStated(self, phrase: str, what: str):
        if re.sub(r"\s+", " ", phrase) not in self.page:
            self.fail(
                f"Plan 06 no longer states {what}: {phrase!r}. "
                "The data moved and the page did not."
            )

    # -- the three feasibility checks the plan turned on ---------------------

    def test_the_cross_tabulation_is_the_one_the_plan_reports(self):
        counts = {}
        for record in self.model:
            key = ("DECEASED" if record.died else "LIVING", endpoint.cause(record))
            counts[key] = counts.get(key, 0) + 1
        self.assertStated(
            f"{counts[('LIVING', 'Living')]} living in both", "the agreeing living rows"
        )
        self.assertStated(
            f"{counts[('DECEASED', 'Died of Disease')]} DECEASED with "
            "“Died of Disease”",
            "the disease deaths in the cross-tabulation",
        )
        self.assertStated(
            f"{counts[('DECEASED', 'Died of Other Causes')]} DECEASED with "
            "“Died of Other Causes”",
            "the other-cause deaths in the cross-tabulation",
        )
        # The claim the whole endpoint rests on: no row can be read both ways.
        contradictions = [
            k for k in counts
            if (k[0] == "DECEASED" and k[1] == "Living")
            or (k[0] == "LIVING" and k[1] in endpoint.DEATH_CAUSES)
        ]
        self.assertEqual(contradictions, [], "the plan says there are no contradictions")
        self.assertStated("Zero rows where one field says alive and the other says dead",
                          "that there are no contradictions")

    def test_the_one_unrecorded_cause_is_named_with_its_time(self):
        unrecorded = [
            r for r in self.model
            if r.died and endpoint.cause(r) == endpoint.UNRECORDED
        ]
        self.assertEqual(len(unrecorded), 1)
        self.assertStated(unrecorded[0].patient_id, "the unrecorded-cause patient")
        self.assertStated(f"at {unrecorded[0].os_months:.1f} months",
                          "when that death occurred")
        self.assertGreater(
            unrecorded[0].os_months, LATE,
            "the plan's argument is that this death sits past every horizon",
        )

    def test_the_event_counts_at_both_horizons(self):
        dss = endpoint.DISEASE_SPECIFIC
        self.assertStated(
            f"{dss.count(self.model, HORIZON)} disease deaths by {HORIZON} months, "
            f"{dss.count(self.model, LATE)} by {LATE}",
            "the disease-death counts at both horizons",
        )

    # -- the dilution table --------------------------------------------------

    def test_every_row_of_the_dilution_table(self):
        for window in self.support["windows"]:
            row = (f"{window['deaths']:,} {window['disease']:,} "
                   f"{window['other']:,} {window['share']:.1f}%")
            self.assertStated(row, f"the dilution row for {window['label']!r}")

    def test_the_like_for_like_share_is_the_one_compared_against(self):
        """The amendment: 20.9% is a model-cohort share and 43.2% is not.

        Setting the two against each other is the defect family this project has
        caught four times, so the page must compare the horizon shares with the
        model cohort's own all-follow-up share instead.
        """
        all_follow_up = self.support["windows"][0]["share"]
        at_horizon = self.support["windows"][1]["share"]
        self.assertAlmostEqual(all_follow_up, 41.9, places=1)
        self.assertStated(
            f"{at_horizon:.1f}% of the events against {all_follow_up:.1f}% over all "
            "follow-up in these same 1,793 patients",
            "the like-for-like comparison",
        )
        self.assertStated(
            "the 43.2% quoted since M1 belongs to the larger eligible cohort",
            "that the M1 figure's population is named where it is used",
        )

    def test_the_timing_and_age_gap_behind_the_dilution(self):
        def median_of(wanted, field=None):
            rows = [r for r in self.model if endpoint.cause(r) == wanted]
            values = ([float(r.get("AGE_AT_DIAGNOSIS")) for r in rows] if field == "age"
                      else [r.os_months for r in rows])
            return statistics.median(values)

        self.assertStated(
            f"median is {median_of('Died of Other Causes'):.1f} months against "
            f"{median_of('Died of Disease'):.1f} months for disease deaths",
            "when the two kinds of death arrive",
        )
        self.assertStated(
            f"median {median_of('Died of Other Causes', 'age'):.1f} years old at "
            f"diagnosis against {median_of('Died of Disease', 'age'):.1f}",
            "the age gap that makes the censoring assumption doubtful",
        )

    # -- the decisions that rest on a count ----------------------------------

    def test_the_per_fold_counts_that_justify_reusing_the_split(self):
        """D44. The folds were stratified on a different event."""
        per_fold = self.support["per_fold"]
        self.assertStated(
            ", ".join(str(per_fold[f]["events"]) for f in sorted(per_fold)[:4])
            + f" and {per_fold[max(per_fold)]['events']} disease deaths per fold",
            "the per-fold disease-death counts",
        )
        self.assertStated(
            ", ".join(str(per_fold[f]["at_horizon"]) for f in sorted(per_fold)[:4])
            + f" and {per_fold[max(per_fold)]['at_horizon']} by {HORIZON} months",
            "the per-fold counts at the horizon",
        )

    def test_the_censoring_cost_at_the_primary_horizon(self):
        censored = self.support["censored_before"][HORIZON]
        self.assertStated(
            f"go from {censored['overall']} to {censored['disease_specific']}",
            "the censoring cost of the secondary",
        )

    def test_the_per_site_counts_that_justify_refusing_a_transport_test(self):
        """D49. A held-out site would rest on very few events."""
        sites = self.support["sites"]
        order = sorted(sites)
        self.assertStated(
            ", ".join(str(sites[s]["disease"]) for s in order[:4])
            + f" and {sites[order[-1]]['disease']}",
            "disease deaths per acquisition cohort",
        )
        self.assertStated(
            ", ".join(str(sites[s]["disease_at_horizon"]) for s in order[:4])
            + f" and {sites[order[-1]]['disease_at_horizon']}",
            "disease deaths per site at the horizon",
        )
        shares = [sites[s]["share"] for s in order]
        self.assertStated(f"{min(shares):.1f}%", "the lowest other-cause share by site")
        self.assertStated(f"{max(shares):.1f}%", "the highest other-cause share by site")

    def test_the_other_cause_control_declares_its_support_in_advance(self):
        """D48 states the control's event counts before it is run, not after."""
        other = endpoint.OTHER_CAUSE
        self.assertStated(
            f"{other.count(self.model, HORIZON)} events by {HORIZON} months and "
            f"{other.count(self.model, LATE)} by {LATE}",
            "the other-cause control's support",
        )

    def test_the_endpoint_table_carries_all_three_event_counts(self):
        for declared in endpoint.ENDPOINTS.values():
            for horizon in (HORIZON, LATE):
                self.assertStated(
                    str(declared.count(self.model, horizon)),
                    f"{declared.key} events by {horizon} months",
                )


@unittest.skipUnless(PLAN.exists(), "needs the plan")
class TestPlan06Status(unittest.TestCase):
    """The approval record has to stay honest, including what was amended."""

    @classmethod
    def setUpClass(cls):
        cls.raw = PLAN.read_text()

    def test_it_is_marked_approved_and_not_still_waiting(self):
        self.assertIn('class="pill approved"', self.raw)
        self.assertNotIn("Awaiting your approval", self.raw)

    def test_every_decision_is_settled(self):
        """Eleven decisions, D41 to D51, none left open once the build started."""
        keys = re.findall(r'<span class="k">(D\d+)</span>', self.raw)
        self.assertEqual(keys, [f"D{n}" for n in range(41, 52)])
        self.assertEqual(self.raw.count('class="decision settled"'), len(keys))
        self.assertNotIn("<b>Recommendation", self.raw)

    def test_the_amendments_are_recorded_rather_than_edited_away(self):
        """D42 was taken with a change; the page says so instead of smoothing it."""
        self.assertIn("Taken with one amendment:", self.raw)
        self.assertIn("approved with two amendments", self.raw)

    def test_d42_requires_the_assumption_to_cover_the_metric_weights(self):
        """The second amendment. The IPCW weights carry it too."""
        after = self.raw.split('<span class="k">D42</span>')[1]
        decision = after.split('<span class="k">')[0]
        self.assertIn("four sentences", decision)
        self.assertIn("inside the metric weights", decision)


if __name__ == "__main__":
    unittest.main()
