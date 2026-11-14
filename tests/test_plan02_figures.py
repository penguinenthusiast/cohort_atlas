"""Bind Plan 02's figures to the data.

Plan 02 proposes decision D12: re-gate eligibility on the clinical index's
inputs rather than on the supplied column. D12 is not approved, so the re-gating
is NOT implemented in `cohort.py`. This module computes the projection here, from
the same frozen snapshot and the same rebuild rules, and checks that what Plan 02
states is what the data says.

If D12 is approved, this projection moves into the package and this module
shrinks to a comparison against it.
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

REBUILD_INPUTS = ("GRADE", "TUMOR_SIZE", "LYMPH_NODES_EXAMINED_POSITIVE")


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def has_rebuild_inputs(record) -> bool:
    """D12's proposed rule: the index's inputs, present and in range."""
    grade = _number(record.get("GRADE"))
    size = _number(record.get("TUMOR_SIZE"))
    nodes = _number(record.get("LYMPH_NODES_EXAMINED_POSITIVE"))
    return (
        None not in (grade, size, nodes) and size > 0 and 1 <= grade <= 3
    )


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
        cls.m2 = [r for r in cls.m1 if has_rebuild_inputs(r)]
        cls.dropped = [r for r in cls.m1 if not has_rebuild_inputs(r)]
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

    def test_d12_is_still_only_a_proposal(self):
        """This module's projection is the reason D12 can be stated with real numbers.

        If someone implements D12 in the package without updating this test, the
        rule here and the rule there can drift apart silently.
        """
        self.assertNotIn(
            "GRADE", str(cohort.REQUIRED_FIELDS),
            "D12 looks implemented in cohort.REQUIRED_FIELDS; move this projection "
            "into the package and compare against it instead.",
        )


if __name__ == "__main__":
    unittest.main()
