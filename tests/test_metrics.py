"""Intervals, and the fact that an estimate cannot exist without one."""

import unittest

from cohort_atlas.metrics import (
    BOOTSTRAP_SEED,
    Estimate,
    bootstrap,
    percentile,
)


class TestEstimateCannotBeBare(unittest.TestCase):
    def test_an_estimate_requires_an_interval(self):
        """There is no constructor that takes a point alone."""
        with self.assertRaises(TypeError):
            Estimate(0.61)  # type: ignore[call-arg]

    def test_an_inverted_interval_raises(self):
        with self.assertRaises(ValueError):
            Estimate(0.5, 0.9, 0.1)

    def test_a_point_outside_its_interval_raises(self):
        with self.assertRaises(ValueError):
            Estimate(0.99, 0.1, 0.2)

    def test_formatting_always_carries_the_interval(self):
        text = Estimate(0.612, 0.588, 0.637).format()
        self.assertIn("0.612", text)
        self.assertIn("95% CI", text)
        self.assertIn("0.588", text)
        self.assertIn("0.637", text)

    def test_an_interval_containing_zero_is_flagged_not_hidden(self):
        self.assertTrue(Estimate(0.004, -0.012, 0.021).spans_zero)
        self.assertFalse(Estimate(0.040, 0.012, 0.070).spans_zero)


class TestPercentile(unittest.TestCase):
    def test_known_values(self):
        values = [1, 2, 3, 4, 5]
        self.assertEqual(percentile(values, 0.0), 1)
        self.assertEqual(percentile(values, 1.0), 5)
        self.assertEqual(percentile(values, 0.5), 3)

    def test_interpolates_between_neighbours(self):
        self.assertAlmostEqual(percentile([0.0, 1.0], 0.25), 0.25)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 0.5)


class TestBootstrap(unittest.TestCase):
    """Driven with a deterministic scoring function, so no survival library is needed."""

    def setUp(self):
        # Score = the proportion of sampled ids that start with "A".
        self.ids = [f"A{i}" for i in range(60)] + [f"B{i}" for i in range(40)]
        self.score = lambda sample: sum(1 for s in sample if s.startswith("A")) / len(sample)

    def test_the_point_estimate_is_the_score_on_the_real_cohort(self):
        estimate = bootstrap(self.score, self.ids, resamples=200)
        self.assertAlmostEqual(estimate.point, 0.60)

    def test_the_interval_brackets_the_point(self):
        estimate = bootstrap(self.score, self.ids, resamples=400)
        self.assertLessEqual(estimate.low, estimate.point)
        self.assertGreaterEqual(estimate.high, estimate.point)
        self.assertLess(estimate.low, estimate.high)

    def test_it_is_deterministic_for_a_given_seed(self):
        a = bootstrap(self.score, self.ids, resamples=200, seed=BOOTSTRAP_SEED)
        b = bootstrap(self.score, self.ids, resamples=200, seed=BOOTSTRAP_SEED)
        self.assertEqual((a.point, a.low, a.high), (b.point, b.low, b.high))

    def test_a_different_seed_moves_the_interval_but_not_the_point(self):
        a = bootstrap(self.score, self.ids, resamples=200, seed=1)
        b = bootstrap(self.score, self.ids, resamples=200, seed=2)
        self.assertAlmostEqual(a.point, b.point)
        self.assertNotEqual((a.low, a.high), (b.low, b.high))

    def test_more_resamples_narrow_nothing_but_stabilise_the_interval(self):
        wide = bootstrap(self.score, self.ids, resamples=100)
        many = bootstrap(self.score, self.ids, resamples=2000)
        self.assertAlmostEqual(wide.point, many.point)
        self.assertLess(many.high - many.low, 0.25)

    def test_a_paired_difference_of_identical_models_centres_on_zero(self):
        """The shape the headline rule requires: resample patients, not scores."""
        same = lambda sample: 0.0
        estimate = bootstrap(same, self.ids, resamples=200)
        self.assertEqual((estimate.point, estimate.low, estimate.high), (0.0, 0.0, 0.0))
        self.assertTrue(estimate.spans_zero)

    def test_a_score_undefined_on_the_cohort_raises(self):
        with self.assertRaises(ValueError):
            bootstrap(lambda sample: None, self.ids, resamples=50)

    def test_a_score_undefined_on_most_resamples_raises(self):
        calls = {"n": 0}
        def flaky(sample):
            calls["n"] += 1
            return 1.0 if calls["n"] <= 1 else None
        with self.assertRaises(ValueError) as caught:
            bootstrap(flaky, self.ids, resamples=50)
        self.assertIn("would not mean anything", str(caught.exception))

    def test_too_few_patients_raises(self):
        with self.assertRaises(ValueError):
            bootstrap(self.score, ["A1"], resamples=10)


if __name__ == "__main__":
    unittest.main()
