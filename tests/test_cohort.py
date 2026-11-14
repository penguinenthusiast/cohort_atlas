"""The join and the eligibility rules, including the inputs that must be refused."""

import unittest

import fixtures

from cohort_atlas import cohort
from cohort_atlas.errors import DuplicateSampleError, InconsistentOutcomeError


def build(snapshot):
    return cohort.build(
        snapshot["patient-clinical"],
        snapshot["sample-clinical"],
        snapshot["samples"],
        snapshot["mrna-sample-ids"],
    )


class TestEligibility(unittest.TestCase):
    def test_a_complete_patient_is_eligible(self):
        result = build(fixtures.make(fixtures.eligible()))
        self.assertEqual(result.n_eligible, 1)

    def test_a_missing_covariate_excludes_with_a_reason(self):
        patients = fixtures.eligible()
        patients["P1"]["ER_IHC"] = ""
        result = build(fixtures.make(patients))
        self.assertEqual(result.n_eligible, 0)
        self.assertIn("has_required_fields", result.dispositions["P1"])

    def test_a_patient_without_expression_is_excluded(self):
        result = build(fixtures.make(fixtures.eligible(), expression=[]))
        self.assertEqual(result.n_eligible, 0)
        self.assertIn("has_expression", result.dispositions["P1"])


class TestMustFail(unittest.TestCase):
    """Inputs that must be refused. A plausible wrong report is worse than a crash."""

    def test_a_patient_with_two_expression_samples_stops_the_join(self):
        snapshot = fixtures.make(fixtures.eligible())
        snapshot["samples"].append({"sampleId": "P1-b", "patientId": "P1"})
        snapshot["mrna-sample-ids"].append("P1-b")
        with self.assertRaises(DuplicateSampleError) as caught:
            build(snapshot)
        self.assertIn("P1", str(caught.exception))
        self.assertIn("count one death twice", str(caught.exception))

    def test_a_status_outside_the_vocabulary_raises(self):
        patients = fixtures.eligible(OS_STATUS="2:UNKNOWN")
        with self.assertRaises(InconsistentOutcomeError) as caught:
            build(fixtures.make(patients))
        self.assertIn("outside the declared", str(caught.exception))

    def test_a_death_with_no_time_raises_rather_than_censoring_silently(self):
        patients = fixtures.eligible(OS_MONTHS="")
        with self.assertRaises(InconsistentOutcomeError) as caught:
            build(fixtures.make(patients))
        self.assertIn("OS_MONTHS is missing", str(caught.exception))

    def test_an_unparseable_time_raises(self):
        patients = fixtures.eligible(OS_MONTHS="about four years")
        with self.assertRaises(InconsistentOutcomeError):
            build(fixtures.make(patients))


class TestGateOrderCannotHideARule(unittest.TestCase):
    """Plan 01's second finding, as a test.

    A patient who fails the follow-up rule AND a covariate rule must be reported
    against the follow-up rule by the independent evaluation, whichever gate the
    ordered flow happens to credit.
    """

    def test_a_zero_follow_up_patient_is_caught_by_the_follow_up_rule(self):
        patients = fixtures.eligible(OS_MONTHS="0", OS_STATUS="0:LIVING", ER_IHC="")
        result = build(fixtures.make(patients))
        # The ordered flow credits the covariate gate, which runs first.
        self.assertEqual(result.dispositions["P1"], ["has_required_fields"])
        # The independent evaluation still names the follow-up rule.
        self.assertIn("P1", result.independent["positive_follow_up"])

    def test_a_missing_time_is_not_charged_to_the_follow_up_rule(self):
        patients = fixtures.eligible("P1")
        patients["P1"]["OS_STATUS"] = ""
        patients["P1"]["OS_MONTHS"] = ""
        result = build(fixtures.make(patients))
        self.assertIn("P1", result.independent["has_survival_record"])
        self.assertNotIn("P1", result.independent["positive_follow_up"])


if __name__ == "__main__":
    unittest.main()
