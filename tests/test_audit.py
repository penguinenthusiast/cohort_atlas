"""Horizon support, and the refusal when a cohort cannot carry a metric."""

import unittest

import fixtures

from cohort_atlas import audit, cohort
from cohort_atlas.errors import UnsupportedHorizonError


def records(spec):
    """spec: list of (months, died)."""
    patients = {}
    for i, (months, died) in enumerate(spec):
        attrs = dict(fixtures.FULL_ATTRS)
        attrs["OS_MONTHS"] = str(months)
        attrs["OS_STATUS"] = "1:DECEASED" if died else "0:LIVING"
        attrs["VITAL_STATUS"] = "Died of Disease" if died else "Living"
        patients[f"P{i:03d}"] = attrs
    snapshot = fixtures.make(patients)
    return cohort.build(
        snapshot["patient-clinical"], snapshot["sample-clinical"],
        snapshot["samples"], snapshot["mrna-sample-ids"],
    ).eligible


class TestHorizonSupport(unittest.TestCase):
    def test_a_supported_horizon_reports_its_observation(self):
        rows = records([(10 + i, True) for i in range(20)] + [(200, False)] * 5)
        support = audit.horizon_support(rows, 20)
        self.assertEqual(support.months, 20)
        self.assertEqual(support.deaths_by, 11)  # months 10..20 inclusive
        self.assertEqual(support.censored_before, 0)

    def test_a_horizon_past_the_last_event_is_refused(self):
        rows = records([(10 + i, True) for i in range(20)])
        with self.assertRaises(UnsupportedHorizonError) as caught:
            audit.horizon_support(rows, 500)
        self.assertIn("beyond the last observed event", str(caught.exception))

    def test_a_horizon_with_too_few_events_is_refused(self):
        rows = records([(100 + i, True) for i in range(20)])
        with self.assertRaises(UnsupportedHorizonError) as caught:
            audit.horizon_support(rows, 102)
        self.assertIn("below the declared minimum", str(caught.exception))

    def test_a_cohort_with_no_events_is_refused(self):
        rows = records([(50, False)] * 10)
        with self.assertRaises(UnsupportedHorizonError):
            audit.horizon_support(rows, 20)

    def test_the_minimum_is_declared_not_improvised(self):
        self.assertGreaterEqual(audit.MIN_EVENTS_AT_HORIZON, 1)
        self.assertEqual(audit.HORIZONS[0], 60)  # D3: 60 months primary


class TestOutcomeSummary(unittest.TestCase):
    def test_other_cause_share_is_computed_from_classified_deaths_only(self):
        rows = records([(10, True), (20, True), (30, False)])
        rows[0].attributes["VITAL_STATUS"] = "Died of Other Causes"
        summary = audit.outcome_summary(rows)
        self.assertEqual(summary["deaths"], 2)
        self.assertEqual(summary["deaths_classified"], 2)
        self.assertAlmostEqual(summary["other_cause_share"], 0.5)


if __name__ == "__main__":
    unittest.main()
