"""The clinical index, and the check that it is not taken on faith (decision D5)."""

import unittest

from cohort_atlas.npi import NPI_TOLERANCE, check_patient, node_stage, npi


class TestNpi(unittest.TestCase):
    def test_node_stage_boundaries(self):
        self.assertEqual([node_stage(n) for n in (0, 1, 3, 4, 40)], [1, 2, 2, 3, 3])

    def test_published_formula(self):
        # 22 mm, grade 3, 10 positive nodes: 0.44 + 3 + 3
        self.assertAlmostEqual(npi(22, 3, 10), 6.44, places=6)

    def test_a_grade_outside_one_to_three_raises(self):
        with self.assertRaises(ValueError):
            npi(22, 4, 0)

    def test_a_non_positive_size_raises(self):
        with self.assertRaises(ValueError):
            npi(0, 2, 0)

    def test_a_negative_node_count_raises(self):
        with self.assertRaises(ValueError):
            node_stage(-1)


class TestSuppliedValuesAreChecked(unittest.TestCase):
    def test_a_matching_value_agrees(self):
        check = check_patient("P1", 6.44, 22, 3, 10)
        self.assertTrue(check.agrees)
        self.assertEqual(check.convention, "published")

    def test_the_metabric_convention_is_identified_and_does_not_agree(self):
        # The real MB-0000: supplied 6.044 against a published 6.44.
        check = check_patient("MB-0000", 6.044, 22, 3, 10)
        self.assertFalse(check.agrees)
        self.assertEqual(check.convention, "size_tenth")

    def test_a_grade_omitted_value_is_identified(self):
        # The real MTS-T0059: 0.02 * 24 + node stage 1, with no grade term.
        check = check_patient("MTS-T0059", 1.480, 24, 2, 0)
        self.assertEqual(check.convention, "no_grade")

    def test_a_value_fitting_nothing_is_reported_as_unexplained(self):
        check = check_patient("P1", 99.0, 22, 3, 10)
        self.assertIsNone(check.convention)
        self.assertFalse(check.agrees)

    def test_tolerance_is_tighter_than_the_supplied_precision(self):
        self.assertLess(NPI_TOLERANCE, 0.001)


if __name__ == "__main__":
    unittest.main()
