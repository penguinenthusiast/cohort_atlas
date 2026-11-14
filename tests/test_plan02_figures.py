"""Bind Plan 02's figures to the data.

Decision D12 was approved on 14 November 2026 and is implemented as
`cohort.model_cohort`. This module checks that what Plan 02 states about the
cohort it produces is what the data says.

Before approval this module carried its own copy of the rule, and asserted that
the package did NOT have one, so the two could not drift apart unnoticed. That
assertion has done its job and is now inverted: the rule lives in the package and
the test compares against it.
"""

from __future__ import annotations

import collections
import unittest
from pathlib import Path

from cohort_atlas import audit, cohort, snapshot
from cohort_atlas.cohort import present

from test_prose_matches_data import _text  # same tag-stripping and spacing rules

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
PLAN2 = ROOT / "docs" / "plans" / "plan-02-clinical-baseline.html"

REBUILD_INPUTS = cohort.INDEX_INPUTS


@unittest.skipUnless(DATA.exists(), "no frozen snapshot; run `cohort-atlas snapshot`")
class TestPlan02MatchesData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.m1 = build.eligible
        cls.m2 = cohort.model_cohort(build)
        scorable = {r.patient_id for r in cls.m2}
        cls.dropped = [r for r in cls.m1 if r.patient_id not in scorable]
        cls.plan = _text(PLAN2)

    def assertStated(self, phrase: str, where: str = "Plan 02"):
        self.assertIn(phrase, self.plan, f"{where} no longer states: {phrase!r}")

    def test_the_before_and_after_table_matches(self):
        m1_out, m2_out = audit.outcome_summary(self.m1), audit.outcome_summary(self.m2)
        m1_fu, m2_fu = audit.follow_up(self.m1), audit.follow_up(self.m2)
        rows = [
            ("Patients", f"{len(self.m1):,}", f"{len(self.m2):,}"),
            ("Deaths", f"{m1_out['deaths']:,}", f"{m2_out['deaths']:,}"),
            ("Alive at last contact", f"{m1_out['alive']:,}", f"{m2_out['alive']:,}"),
            ("Median follow-up (months)", f"{m1_fu['median']:.1f}", f"{m2_fu['median']:.1f}"),
        ]
        for label, before, after in rows:
            self.assertStated(f"{label} {before} {after}")

    def test_the_horizon_row_matches(self):
        before = audit.horizon_support(self.m1, 60)
        after = audit.horizon_support(self.m2, 60)
        self.assertStated(f"Deaths by 60 months {before.deaths_by:,} {after.deaths_by:,}")
        self.assertStated(
            f"Censored before 60 months {before.censored_before:,} {after.censored_before:,}"
        )

    def test_the_other_cause_row_matches(self):
        before = 100 * audit.outcome_summary(self.m1)["other_cause_share"]
        after = 100 * audit.outcome_summary(self.m2)["other_cause_share"]
        self.assertStated(f"Other-cause share of deaths {before:.1f}% {after:.1f}%")

    def test_the_account_of_the_dropped_patients_matches(self):
        missing = collections.Counter()
        for record in self.dropped:
            for field_name in REBUILD_INPUTS:
                if not present(record.get(field_name)):
                    missing[field_name] += 1
        self.assertStated(
            f"{missing['GRADE']} lack a tumour grade and {missing['TUMOR_SIZE']} lack a tumour size"
        )
        by_site = collections.Counter(r.acquisition_cohort for r in self.dropped)
        worst, worst_n = by_site.most_common(1)[0]
        others = [by_site[s] for s in sorted(by_site) if s != worst]
        self.assertStated(
            f"{worst_n} of the {len(self.dropped)} come from acquisition cohort {worst}"
        )
        self.assertStated(
            ", ".join(str(n) for n in others[:-1]) + f" and {others[-1]} from cohorts"
        )

    def test_the_events_per_term_figures_match(self):
        """Events per term, rounded to the nearest whole event as the plan states it."""
        deaths = audit.outcome_summary(self.m2)["deaths"]
        self.assertStated(f"{deaths:,}")                 # baseline A, one term
        self.assertStated(f"{round(deaths / 5):,}")      # baseline B, five terms

    def test_the_index_finding_carried_over_from_m1_matches(self):
        npi = audit.npi_audit(self.m1)
        self.assertStated(f"Of {npi['checked']:,} checkable patients")
        self.assertStated(f"{npi['agree_with_published']} match")
        self.assertStated(f"{npi['by_convention']['size_tenth']:,} follow a convention")

    def test_d12_is_implemented_in_the_package(self):
        """The rule Plan 02 describes is the rule the code runs.

        Both halves of D12: the supplied column is no longer a gate, and the
        index's inputs are what the model cohort requires.
        """
        self.assertNotIn("NPI", cohort.REQUIRED_FIELDS)
        self.assertEqual(
            set(cohort.INDEX_INPUTS),
            {"GRADE", "TUMOR_SIZE", "LYMPH_NODES_EXAMINED_POSITIVE"},
        )
        self.assertLess(len(self.m2), len(self.m1))


if __name__ == "__main__":
    unittest.main()
