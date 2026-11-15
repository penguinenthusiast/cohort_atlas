"""Calibration: do the stated probabilities match what happened?"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas import calibration
    from cohort_atlas.errors import UnsupportedHorizonError


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestDeciles(unittest.TestCase):
    def test_a_perfectly_calibrated_prediction_has_a_tiny_gap(self):
        """Everyone survives past the horizon and the model says so."""
        n = 200
        times = np.full(n, 200.0)
        events = np.zeros(n, dtype=int)
        predicted = np.full(n, 1.0)
        bins = calibration.deciles(times, events, predicted, horizon=60, min_per_bin=5)
        self.assertAlmostEqual(calibration.calibration_error(bins), 0.0, places=6)

    def test_a_confidently_wrong_prediction_has_a_gap_near_one(self):
        """Everyone dies early and the model promises survival."""
        n = 200
        times = np.full(n, 10.0)
        events = np.ones(n, dtype=int)
        predicted = np.full(n, 1.0)
        bins = calibration.deciles(times, events, predicted, horizon=60, min_per_bin=5)
        self.assertAlmostEqual(calibration.calibration_error(bins), 1.0, places=6)

    def test_bins_are_ordered_by_predicted_risk(self):
        n = 100
        rng = np.random.default_rng(0)
        predicted = rng.uniform(size=n)
        bins = calibration.deciles(
            np.full(n, 100.0), np.zeros(n, dtype=int), predicted, horizon=60, min_per_bin=5
        )
        means = [b.predicted for b in bins]
        self.assertEqual(means, sorted(means))

    def test_every_patient_lands_in_exactly_one_bin(self):
        n = 97
        bins = calibration.deciles(
            np.full(n, 100.0), np.zeros(n, dtype=int), np.arange(n, dtype=float),
            horizon=60, min_per_bin=1,
        )
        self.assertEqual(sum(b.n for b in bins), n)

    def test_censored_patients_are_used_not_discarded(self):
        """A patient censored after the horizon still counts as surviving to it."""
        times = np.array([200.0] * 20)
        events = np.zeros(20, dtype=int)
        bins = calibration.deciles(times, events, np.full(20, 1.0), horizon=60, n_bins=2,
                                   min_per_bin=5)
        for b in bins:
            self.assertAlmostEqual(b.observed, 1.0)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestMustFail(unittest.TestCase):
    def test_a_bin_with_too_few_patients_gets_no_point(self):
        """A curve drawn from a handful of patients per point is not a measurement."""
        n = 20
        bins = calibration.deciles(
            np.full(n, 100.0), np.zeros(n, dtype=int), np.arange(n, dtype=float),
            horizon=60, n_bins=10, min_per_bin=5,
        )
        self.assertTrue(all(b.observed is None for b in bins))
        self.assertIn("below the declared minimum", bins[0].reason)

    def test_no_scorable_bin_at_all_raises(self):
        n = 10
        bins = calibration.deciles(
            np.full(n, 100.0), np.zeros(n, dtype=int), np.arange(n, dtype=float),
            horizon=60, n_bins=10, min_per_bin=5,
        )
        with self.assertRaises(UnsupportedHorizonError):
            calibration.calibration_error(bins)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            calibration.deciles(np.zeros(10), np.zeros(10), np.zeros(9), horizon=60)

    def test_fewer_than_two_bins_raises(self):
        with self.assertRaises(ValueError):
            calibration.deciles(np.zeros(10), np.zeros(10), np.zeros(10), horizon=60, n_bins=1)

    def test_the_minimum_is_declared(self):
        self.assertGreaterEqual(calibration.MIN_PER_DECILE, 1)
        self.assertEqual(calibration.DECILES, 10)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestRender(unittest.TestCase):
    def test_bin_sizes_are_always_shown(self):
        n = 100
        bins = calibration.deciles(
            np.full(n, 100.0), np.zeros(n, dtype=int), np.arange(n, dtype=float),
            horizon=60, min_per_bin=5,
        )
        text = "\n".join(calibration.render(bins, "test"))
        self.assertIn("| Patients |", text)
        self.assertIn("looks smoother than it is", text)


if __name__ == "__main__":
    unittest.main()
