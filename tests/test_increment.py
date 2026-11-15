"""The comparison itself: which baseline each cell is measured against, and which
direction counts as better.

The sign convention is worth testing because it is silently reversible: a Brier
score improves by going DOWN, so a difference computed the same way as
concordance would report every improvement as a loss.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import lifelines  # noqa: F401
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas import increment, molecular
    from cohort_atlas.errors import ProtocolError


def toy(n=200, seed=0):
    """A cohort where risk is known, so a better predictor is identifiable."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=n)
    times = np.clip(120 - 30 * truth + rng.normal(0, 10, n), 1, None)
    events = (rng.random(n) < 0.7).astype(int)
    ids = [f"P{i:04d}" for i in range(n)]
    clinical = pd.DataFrame(
        {"duration": times, "event": events, "npi": truth}, index=pd.Index(ids)
    )
    # Baseline A is a noisy view of the truth; B is noisier still.
    baseline = pd.DataFrame(index=pd.Index(ids))
    baseline["risk_A"] = truth + rng.normal(0, 0.5, n)
    baseline["risk_B"] = truth + rng.normal(0, 1.5, n)
    for horizon in (60, 120):
        baseline[f"surv_A_{horizon}"] = 1 / (1 + np.exp(truth + rng.normal(0, 0.5, n)))
        baseline[f"surv_B_{horizon}"] = 1 / (1 + np.exp(truth + rng.normal(0, 1.5, n)))
    return clinical, baseline, truth


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestFrozenPredictionsAreRequired(unittest.TestCase):
    def test_a_missing_prediction_file_says_not_to_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ProtocolError) as caught:
                increment.load_baseline_predictions(Path(tmp) / "nope.csv")
            self.assertIn("must not refit the baseline", str(caught.exception))


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestTheGrid(unittest.TestCase):
    def setUp(self):
        self.clinical, self.baseline, self.truth = toy()

    def _arm(self, risk, survival=None):
        index = self.clinical.index
        values = survival if survival is not None else np.full(len(index), 0.5)
        return molecular.ArmResult(
            "test arm",
            pd.Series(risk, index=index),
            {h: pd.Series(values, index=index) for h in (60, 120)},
            {0: [1, 2], 1: [2, 3]},
        )

    def test_every_cell_of_the_grid_is_reported(self):
        cells = increment.compare(self._arm(self.truth), self.baseline, self.clinical)
        self.assertEqual(len(cells), 4)
        self.assertEqual(
            {(c["horizon"], c["metric"]) for c in cells},
            {(60, "concordance"), (60, "brier"), (120, "concordance"), (120, "brier")},
        )

    def test_the_harder_baseline_is_chosen_for_concordance(self):
        """A is the less noisy view, so it should be the harder bar to clear."""
        cells = increment.compare(self._arm(self.truth), self.baseline, self.clinical)
        concordance = [c for c in cells if c["metric"] == "concordance"]
        for cell in concordance:
            self.assertEqual(cell["baseline_label"], "Baseline A")

    def test_a_better_arm_gives_a_positive_concordance_delta(self):
        """The arm sees the truth exactly; it must beat a noisy view of it."""
        cells = increment.compare(self._arm(self.truth), self.baseline, self.clinical)
        cell = next(c for c in cells if c["metric"] == "concordance" and c["horizon"] == 60)
        self.assertGreater(cell["delta"].point, 0)

    def test_a_worse_arm_gives_a_negative_concordance_delta(self):
        rng = np.random.default_rng(7)
        noise = rng.normal(size=len(self.clinical))
        cells = increment.compare(self._arm(noise), self.baseline, self.clinical)
        cell = next(c for c in cells if c["metric"] == "concordance" and c["horizon"] == 60)
        self.assertLess(cell["delta"].point, 0)

    def test_brier_improvement_counts_as_positive_despite_being_lower(self):
        """The sign flip that would otherwise report every gain as a loss."""
        index = self.clinical.index
        perfect = pd.Series(
            (self.clinical["duration"] > 60).astype(float).values, index=index
        )
        arm = molecular.ArmResult(
            "perfect", pd.Series(self.truth, index=index),
            {h: perfect for h in (60, 120)}, {0: [1]}
        )
        cells = increment.compare(arm, self.baseline, self.clinical)
        cell = next(c for c in cells if c["metric"] == "brier" and c["horizon"] == 60)
        self.assertLess(cell["arm_score"], cell["baseline_score"])
        self.assertGreater(cell["delta"].point, 0, "a lower Brier must read as an improvement")

    def test_every_delta_carries_an_interval(self):
        cells = increment.compare(self._arm(self.truth), self.baseline, self.clinical)
        for cell in cells:
            self.assertLess(cell["delta"].low, cell["delta"].high)

    def test_an_arm_identical_to_the_baseline_centres_on_zero(self):
        arm = self._arm(self.baseline["risk_A"].to_numpy())
        cells = increment.compare(arm, self.baseline, self.clinical)
        cell = next(c for c in cells if c["metric"] == "concordance" and c["horizon"] == 60)
        self.assertAlmostEqual(cell["delta"].point, 0.0, places=10)
        self.assertTrue(cell["delta"].spans_zero)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestProtocolConstants(unittest.TestCase):
    def test_the_horizons_are_the_pre_registered_ones(self):
        self.assertEqual(increment.HORIZONS, (60, 120))

    def test_the_negative_control_uses_a_declared_seed(self):
        self.assertIsInstance(increment.NEGATIVE_CONTROL_SEED, int)


if __name__ == "__main__":
    unittest.main()
