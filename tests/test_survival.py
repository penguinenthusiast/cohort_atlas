"""Validate the metrics this project implements itself.

These are the numbers the headline rests on, written here rather than imported
because scikit-survival cannot be installed on this machine. That makes
validating them the whole job, not a formality. Three kinds of check:

1. Against lifelines, on the no-censoring case where Uno's C must equal
   Harrell's C exactly, because the weights are all 1.
2. Against values computed by hand on cases small enough to check on paper.
3. Against properties that must hold whatever the data: a perfect ranker scores
   1.0, a reversed one 0.0, a constant one 0.5.

Skipped when lifelines is absent, so the M1 suite still runs with no dependencies.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    from lifelines.utils import concordance_index
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas.survival import (
        StepFunction,
        brier,
        censoring_distribution,
        kaplan_meier,
        unos_c,
    )


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestStepFunction(unittest.TestCase):
    def test_value_before_the_first_step_is_one(self):
        f = StepFunction(np.array([2.0, 4.0]), np.array([0.5, 0.25]))
        self.assertEqual(float(np.asarray(f(1.0))), 1.0)

    def test_the_step_is_taken_at_the_step_time(self):
        f = StepFunction(np.array([2.0, 4.0]), np.array([0.5, 0.25]))
        self.assertEqual(float(np.asarray(f(2.0))), 0.5)

    def test_the_left_limit_is_the_value_just_before(self):
        f = StepFunction(np.array([2.0, 4.0]), np.array([0.5, 0.25]))
        self.assertEqual(float(np.asarray(f.before(2.0))), 1.0)
        self.assertEqual(float(np.asarray(f.before(4.0))), 0.5)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestKaplanMeierByHand(unittest.TestCase):
    def test_a_textbook_curve(self):
        """Four patients, events at 1 and 3, censored at 2 and 4.

        At t=1: 4 at risk, 1 dies -> 3/4 = 0.75
        At t=3: 2 at risk, 1 dies -> 0.75 * 1/2 = 0.375
        """
        km = kaplan_meier(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 0, 1, 0]))
        self.assertAlmostEqual(float(np.asarray(km(1.0))), 0.75)
        self.assertAlmostEqual(float(np.asarray(km(2.0))), 0.75)
        self.assertAlmostEqual(float(np.asarray(km(3.0))), 0.375)

    def test_no_events_leaves_the_curve_at_one(self):
        km = kaplan_meier(np.array([1.0, 2.0]), np.array([0, 0]))
        self.assertEqual(float(np.asarray(km(5.0))), 1.0)

    def test_the_censoring_distribution_flips_the_indicator(self):
        times = np.array([1.0, 2.0, 3.0, 4.0])
        events = np.array([1, 0, 1, 0])
        g = censoring_distribution(times, events)
        km_of_censoring = kaplan_meier(times, 1 - events)
        for t in (1.0, 2.5, 4.0):
            self.assertAlmostEqual(
                float(np.asarray(g(t))), float(np.asarray(km_of_censoring(t)))
            )


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestUnosCAgainstLifelines(unittest.TestCase):
    """With nobody censored every weight is 1, so Uno's C must equal Harrell's C."""

    def _compare(self, seed: int, n: int = 150):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        times = rng.exponential(scale=np.exp(-0.7 * x))
        events = np.ones(n, dtype=int)
        mine = unos_c(times, events, times, events, risk=x)
        theirs = concordance_index(times, -x, events)
        self.assertAlmostEqual(mine, theirs, places=10)

    def test_agrees_on_several_uncensored_datasets(self):
        for seed in (0, 1, 2, 7):
            with self.subTest(seed=seed):
                self._compare(seed)

    def test_agrees_with_ties_in_the_risk_score(self):
        times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        events = np.ones(5, dtype=int)
        risk = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
        self.assertAlmostEqual(
            unos_c(times, events, times, events, risk),
            concordance_index(times, -risk, events),
            places=10,
        )


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestUnosCProperties(unittest.TestCase):
    def setUp(self):
        self.times = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.events = np.array([1, 1, 1, 1, 0])

    def test_a_perfect_ranker_scores_one(self):
        risk = -self.times  # earlier death, higher risk
        self.assertAlmostEqual(unos_c(self.times, self.events, self.times, self.events, risk), 1.0)

    def test_a_reversed_ranker_scores_zero(self):
        self.assertAlmostEqual(
            unos_c(self.times, self.events, self.times, self.events, self.times), 0.0
        )

    def test_a_constant_ranker_scores_a_half(self):
        risk = np.zeros(5)
        self.assertAlmostEqual(unos_c(self.times, self.events, self.times, self.events, risk), 0.5)

    def test_tau_excludes_events_after_the_horizon(self):
        """Truncating at 2 leaves only the events at 1 and 2 as index cases."""
        risk = -self.times
        self.assertAlmostEqual(
            unos_c(self.times, self.events, self.times, self.events, risk, tau=2.0), 1.0
        )

    def test_no_comparable_pairs_raises_rather_than_returning_a_number(self):
        times = np.array([5.0, 5.0])
        events = np.array([0, 0])
        with self.assertRaises(ValueError):
            unos_c(times, events, times, events, np.array([1.0, 2.0]))


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestBrierByHand(unittest.TestCase):
    def test_a_perfect_prediction_scores_zero(self):
        times = np.array([1.0, 10.0, 10.0])
        events = np.array([1, 0, 0])
        predicted = np.array([0.0, 1.0, 1.0])
        self.assertAlmostEqual(brier(times, events, times, events, predicted, t=5.0), 0.0)

    def test_a_constant_half_with_no_censoring_scores_a_quarter(self):
        times = np.array([1.0, 2.0, 20.0, 30.0])
        events = np.array([1, 1, 1, 1])
        predicted = np.full(4, 0.5)
        self.assertAlmostEqual(brier(times, events, times, events, predicted, t=5.0), 0.25)

    def test_a_patient_censored_before_the_horizon_contributes_nothing(self):
        """They carry no information about surviving to t, so they must not be scored."""
        times = np.array([1.0, 20.0])
        events = np.array([0, 1])          # first is censored at 1, horizon is 5
        predicted = np.array([0.0, 1.0])   # the censored one is predicted terribly
        scored = brier(times, events, times, events, predicted, t=5.0)
        self.assertAlmostEqual(scored, 0.0)

    def test_worst_possible_prediction_scores_one(self):
        times = np.array([1.0, 2.0])
        events = np.array([1, 1])
        predicted = np.array([1.0, 1.0])  # predicted certain survival; both died
        self.assertAlmostEqual(brier(times, events, times, events, predicted, t=5.0), 1.0)

    def test_the_score_lies_between_zero_and_one(self):
        rng = np.random.default_rng(3)
        n = 200
        times = rng.exponential(size=n)
        events = rng.integers(0, 2, size=n)
        predicted = rng.uniform(size=n)
        value = brier(times, events, times, events, predicted, t=float(np.median(times)))
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
