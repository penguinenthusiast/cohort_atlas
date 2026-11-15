"""Bind Plan 04's site table to the data.

Plan 04 proposes the transport test; none of it is built yet. What can be
checked now is that the five-site table it argues from is the cohort that
actually exists, so the plan cannot be approved on stale numbers.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from cohort_atlas import cohort, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
PLAN4 = ROOT / "docs" / "plans" / "plan-04-transport.html"


@unittest.skipUnless(DATA.exists() and PLAN4.exists(), "needs the snapshot and Plan 04")
class TestPlan04Sites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.records = cohort.model_cohort(build)
        cls.plan = PLAN4.read_text()

    def test_the_site_table_matches_the_model_cohort(self):
        sites = sorted({r.acquisition_cohort for r in self.records})
        self.assertEqual(len(sites), 5, "Plan 04 argues from five sites")
        for site in sites:
            rows = [r for r in self.records if r.acquisition_cohort == site]
            deaths = sum(1 for r in rows if r.died)
            by_60 = sum(1 for r in rows if r.died and r.os_months <= 60)
            follow = np.median([r.os_months for r in rows])
            cells = (
                f'<th scope="row">{site}</th>'
                f'<td class="num">{len(rows)}</td>'
                f'<td class="num">{deaths}</td>'
                f'<td class="num">{by_60}</td>'
                f'<td class="num">{follow:.1f}</td>'
            )
            self.assertIn(
                cells, self.plan,
                f"Plan 04's row for site {site} no longer matches the cohort",
            )

    def test_the_smallest_held_out_event_count_is_stated(self):
        """The plan rests on every site being scorable; that depends on this number."""
        smallest = min(
            sum(1 for r in self.records if r.acquisition_cohort == s
                and r.died and r.os_months <= 60)
            for s in {r.acquisition_cohort for r in self.records}
        )
        self.assertIn(f"carries {smallest} events", self.plan)

    def test_the_total_adds_up_to_the_model_cohort(self):
        sites = {r.acquisition_cohort for r in self.records}
        counted = sum(
            sum(1 for r in self.records if r.acquisition_cohort == s) for s in sites
        )
        self.assertEqual(counted, len(self.records))

    def test_the_plan_does_not_claim_an_external_cohort(self):
        """Holding out a site is weaker than independent validation, and must say so."""
        self.assertIn("No external cohort", self.plan)
        self.assertIn("weaker than a genuinely independent cohort", self.plan)


if __name__ == "__main__":
    unittest.main()
