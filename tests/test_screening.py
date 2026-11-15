"""Validate the univariate screen against lifelines fitting genes one at a time.

The screen decides which genes Arm 1 ever sees, so a wrong ranking quietly
changes the result and nothing downstream would notice. The check is direct:
fit a univariate Cox per gene with lifelines and compare the ordering.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    import pandas as pd
    from lifelines import CoxPHFitter
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas.screening import SCREEN_SIZE, cox_score_statistic, screen


def synthetic(n=300, p=40, seed=0, signal=(0, 1, 2)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    beta = np.zeros(p)
    for i, s in enumerate(signal):
        beta[s] = 0.8 - 0.2 * i
    t = rng.exponential(scale=np.exp(-(x @ beta)))
    c = rng.exponential(scale=1.2, size=n)
    return x, np.minimum(t, c), (t <= c).astype(int)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestAgainstLifelines(unittest.TestCase):
    def test_the_ranking_matches_univariate_cox(self):
        x, times, events = synthetic()
        mine = cox_score_statistic(x, times, events)

        theirs = []
        for j in range(x.shape[1]):
            frame = pd.DataFrame({"g": x[:, j], "duration": times, "event": events})
            model = CoxPHFitter().fit(frame, "duration", "event")
            theirs.append(float(model.summary.loc["g", "z"]) ** 2)
        theirs = np.array(theirs)

        # The score test and the Wald test are different statistics, so the
        # values differ; what matters for a screen is that the ORDER agrees.
        self.assertEqual(
            list(np.argsort(-mine)[:10]), list(np.argsort(-theirs)[:10]),
            "the screen would hand Arm 1 a different ten genes than lifelines would",
        )

    def test_it_finds_the_genes_that_carry_the_signal(self):
        x, times, events = synthetic(signal=(5, 11, 23))
        kept = set(screen(x, times, events, keep=5).tolist())
        self.assertTrue({5, 11, 23} <= kept, f"signal genes missing from {sorted(kept)}")

    def test_a_gene_with_no_association_scores_near_zero(self):
        rng = np.random.default_rng(1)
        n = 400
        times = rng.exponential(size=n)
        events = (rng.random(n) < 0.6).astype(int)
        constant = np.ones((n, 1))
        self.assertAlmostEqual(float(cox_score_statistic(constant, times, events)[0]), 0.0)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestScreenBehaviour(unittest.TestCase):
    def test_it_keeps_exactly_what_was_asked_for(self):
        x, times, events = synthetic(p=50)
        self.assertEqual(len(screen(x, times, events, keep=17)), 17)

    def test_asking_for_more_genes_than_exist_keeps_them_all(self):
        x, times, events = synthetic(p=12)
        self.assertEqual(len(screen(x, times, events, keep=99)), 12)

    def test_it_is_deterministic(self):
        x, times, events = synthetic()
        a = screen(x, times, events, keep=20)
        b = screen(x, times, events, keep=20)
        self.assertEqual(list(a), list(b))

    def test_different_rows_select_different_genes(self):
        """The whole point of screening per fold: the choice depends on the data."""
        x, times, events = synthetic(n=400, p=60, seed=3, signal=(1,))
        half = len(times) // 2
        first = set(screen(x[:half], times[:half], events[:half], keep=10).tolist())
        second = set(screen(x[half:], times[half:], events[half:], keep=10).tolist())
        self.assertNotEqual(first, second)

    def test_keeping_nothing_is_refused(self):
        x, times, events = synthetic()
        with self.assertRaises(ValueError):
            screen(x, times, events, keep=0)

    def test_no_events_is_refused(self):
        x, times, events = synthetic()
        with self.assertRaises(ValueError):
            cox_score_statistic(x, times, np.zeros_like(events))

    def test_the_screen_size_is_declared(self):
        self.assertEqual(SCREEN_SIZE, 300)

    def test_it_is_fast_enough_to_run_inside_every_fold(self):
        import time
        rng = np.random.default_rng(0)
        n, p = 1434, 40000          # a training fold against the real gene count
        x = rng.normal(size=(n, p)).astype(np.float32)
        times = rng.exponential(scale=100, size=n)
        events = (rng.random(n) < 0.57).astype(int)
        start = time.perf_counter()
        screen(x, times, events, keep=300)
        self.assertLess(time.perf_counter() - start, 60.0)


if __name__ == "__main__":
    unittest.main()
