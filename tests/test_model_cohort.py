"""Decision D12: who the clinical baseline can actually score."""

import unittest

import fixtures

from cohort_atlas import cohort


def build(patients):
    snapshot = fixtures.make(patients)
    return cohort.build(
        snapshot["patient-clinical"], snapshot["sample-clinical"],
        snapshot["samples"], snapshot["mrna-sample-ids"],
    )


def with_index(pid="P1", **overrides):
    patients = fixtures.eligible(pid)
    patients[pid].update({"GRADE": "2", "TUMOR_SIZE": "20"})
    patients[pid].update(overrides)
    return patients


class TestD12(unittest.TestCase):
    def test_the_supplied_index_column_is_no_longer_a_gate(self):
        self.assertNotIn("NPI", cohort.REQUIRED_FIELDS)
        self.assertEqual(len(cohort.REQUIRED_FIELDS), 9)

    def test_a_patient_missing_the_supplied_column_is_still_eligible(self):
        """M1 gated on a column the baseline has decided not to use."""
        patients = with_index(NPI="")
        self.assertEqual(build(patients).n_eligible, 1)

    def test_a_patient_with_all_three_inputs_can_be_scored(self):
        self.assertEqual(len(cohort.model_cohort(build(with_index()))), 1)

    def test_a_missing_grade_leaves_the_patient_unscorable(self):
        self.assertEqual(len(cohort.model_cohort(build(with_index(GRADE="")))), 0)

    def test_a_missing_size_leaves_the_patient_unscorable(self):
        self.assertEqual(len(cohort.model_cohort(build(with_index(TUMOR_SIZE="")))), 0)

    def test_an_out_of_range_grade_is_not_coerced(self):
        """Presence is not enough. Grade 4 does not exist in the index."""
        self.assertEqual(len(cohort.model_cohort(build(with_index(GRADE="4")))), 0)

    def test_a_non_positive_size_is_not_coerced(self):
        self.assertEqual(len(cohort.model_cohort(build(with_index(TUMOR_SIZE="0")))), 0)

    def test_the_model_cohort_is_a_subset_of_the_analysis_cohort(self):
        result = build(with_index())
        self.assertTrue(
            set(r.patient_id for r in cohort.model_cohort(result))
            <= set(r.patient_id for r in result.eligible)
        )


if __name__ == "__main__":
    unittest.main()
