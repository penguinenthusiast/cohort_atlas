"""Arm 3's construction: what it carries, what it nests, and how D56 is decided.

The arm this milestone adds is the first in the project to contain age and
expression together, and it gets there by carrying Baseline B's frozen linear
predictor rather than the covariates themselves. Two things follow that have to
be asserted rather than assumed.

First, the predictor really is B's. Silently carrying A would make Arm 3 a rerun
of Arm 1 that nobody could tell apart from the outside, and every figure in the
report would be a figure about the wrong model.

Second, the arm nests its own comparator. The whole reading of a negative
increment depends on it: if Arm 3 with a flat molecular score is Baseline B
rescaled, then any difference between them is the molecular term and nothing
else, and a shortfall is the cost of one extra coefficient -- which is what the
noise floor measures. If the nesting is ever broken, that reading silently stops
being true, so it is proved here instead of being argued for in prose.

Decision D59: this file holds the mirror of `test_age_reading`'s guard. That one
says Arms 1 and 2 carry no age, scoped to `molecular.py`. This one says Arm 3
does carry it. Neither is true project-wide on its own, and the pair is.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from cohort_atlas import adjusted, molecular
from cohort_atlas.errors import ProtocolError
from cohort_atlas.increment import carried_predictor, clinical_predictor
from cohort_atlas.survival import unos_c


def frozen_predictions(index: list[str], seed: int = 7) -> pd.DataFrame:
    """A stand-in for a committed baseline-predictions file, A and B differing."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(index=pd.Index(index, name="patient_id"))
    frame["risk_A"] = np.exp(rng.normal(size=len(index)))
    frame["risk_B"] = np.exp(rng.normal(size=len(index)))
    return frame


class TestTheArmCarriesBaselineB(unittest.TestCase):
    """D52 and D59. The arm's clinical term is B's predictor, and not A's."""

    def setUp(self):
        self.index = [f"MB-{i:04d}" for i in range(40)]
        self.baseline = frozen_predictions(self.index)

    def test_it_carries_the_log_of_baseline_bs_partial_hazard(self):
        carried = carried_predictor(self.baseline, self.index, adjusted.CARRIED)
        expected = np.log(self.baseline["risk_B"].to_numpy())
        np.testing.assert_allclose(carried, expected, rtol=0, atol=1e-12)

    def test_the_arm_does_not_carry_baseline_a(self):
        """The mirror of `test_age_reading`'s guard (D59).

        That one asserts no covariate name reaches `molecular.py`, which stays
        true here because age arrives through a frozen linear predictor. So the
        positive statement -- Arm 3 DOES carry the age-aware baseline -- needs
        its own assertion, or "which arms carry age" is enforced in one
        direction only and the pair of guards reads as a promise it cannot keep.
        """
        carried = carried_predictor(self.baseline, self.index, adjusted.CARRIED)
        a = carried_predictor(self.baseline, self.index, "A")
        self.assertFalse(
            np.allclose(carried, a),
            "Arm 3 is carrying Baseline A, so it contains no age and this whole "
            "milestone measures nothing it claims to measure",
        )
        self.assertEqual(adjusted.CARRIED, "B")

    def test_arms_one_and_two_still_carry_baseline_a(self):
        """Generalising the helper must not move the existing arms' predictor."""
        np.testing.assert_allclose(
            clinical_predictor(self.baseline, self.index),
            carried_predictor(self.baseline, self.index, "A"),
        )

    def test_a_missing_baseline_column_refuses_rather_than_defaulting(self):
        without = self.baseline.drop(columns=["risk_B"])
        with self.assertRaises(ProtocolError) as caught:
            carried_predictor(without, self.index, "B")
        self.assertIn("risk_B", str(caught.exception))


class TestTheArmNestsItsOwnBaseline(unittest.TestCase):
    """The property every reading of a negative increment depends on."""

    def setUp(self):
        rng = np.random.default_rng(11)
        self.n = 200
        self.lp = rng.normal(size=self.n)
        self.times = rng.uniform(5, 150, size=self.n)
        self.events = rng.integers(0, 2, size=self.n).astype(bool)

    def test_a_flat_molecular_score_reproduces_the_baselines_ranking(self):
        """Set the molecular term to nothing and the arm IS its baseline.

        Uno's C depends only on the ordering of risk, and the combiner is
        monotone in the clinical predictor, so the two concordances must agree
        exactly rather than approximately.
        """
        flat = np.zeros(self.n)
        model = molecular.combine(self.lp, flat, self.times, self.events.astype(int))
        risk, _ = molecular._apply_combiner(model, self.lp, flat, [60])
        arm = unos_c(self.times, self.events, self.times, self.events, risk, tau=60.0)
        base = unos_c(
            self.times, self.events, self.times, self.events,
            np.exp(self.lp), tau=60.0,
        )
        self.assertAlmostEqual(arm, base, places=10,
                               msg="Arm 3 no longer nests its comparator, so a "
                                   "negative increment can no longer be read as "
                                   "the cost of one extra coefficient")

    def test_the_combiner_never_penalises_the_clinical_term(self):
        """A shrunk clinical term is the defect that made M3's first run fail."""
        rng = np.random.default_rng(3)
        score = rng.normal(size=self.n)
        model = molecular.combine(self.lp, score, self.times, self.events.astype(int))
        self.assertIn("clinical", model.params_.index)
        self.assertEqual(getattr(model, "penalizer", 0.0), 0.0)


class TestD56IsDecidedByTheRuleWrittenBeforeTheFit(unittest.TestCase):
    """The definitions Plan 07 fixed while none of the numbers existed."""

    @staticmethod
    def figures(point, low, high, floor):
        from cohort_atlas.metrics import Estimate
        return {
            "pinned": [{"horizon": 60, "metric": "concordance",
                        "delta": Estimate(point, low, high)},
                       {"horizon": 120, "metric": "concordance",
                        "delta": Estimate(point, low, high)}],
            "floors": {"pinned": {60: {"floor": floor}, 120: {"floor": floor}}},
        }

    def test_survives_needs_both_halves(self):
        self.assertTrue(adjusted.survives(self.figures(0.030, 0.010, 0.050, 0.008), 60))
        # Excludes zero, but does not clear its own floor.
        self.assertFalse(adjusted.survives(self.figures(0.006, 0.002, 0.010, 0.008), 60))
        # Clears the floor, but the interval admits no difference.
        self.assertFalse(adjusted.survives(self.figures(0.030, -0.004, 0.060, 0.008), 60))

    def test_the_four_outcomes_map_as_the_plan_wrote_them(self):
        lives = self.figures(0.030, 0.010, 0.050, 0.008)
        dies = self.figures(0.002, -0.010, 0.020, 0.008)
        for secondary, control, expected in (
            (lives, dies, "A"),
            (dies, dies, "B"),
            (lives, lives, "C"),
            (dies, lives, "D"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    adjusted.outcome({"dss": secondary, "other": control}), expected
                )

    def test_the_outcome_is_undecidable_without_both_cells(self):
        lives = self.figures(0.030, 0.010, 0.050, 0.008)
        self.assertIsNone(adjusted.outcome({"dss": lives}))
        self.assertIsNone(adjusted.outcome({"os": lives, "other": lives}))

    def test_every_outcome_has_a_sentence_fixed_in_advance(self):
        self.assertEqual(sorted(adjusted.VERDICT), ["A", "B", "C", "D"])
        for branch, text in adjusted.VERDICT.items():
            self.assertGreater(len(text), 200, f"outcome {branch} has no sentence")
        # The two unflattering branches must say what they say, not soften it.
        for branch in ("B", "D"):
            self.assertIn("withdrawn as evidence about tumour biology",
                          adjusted.VERDICT[branch])

    def test_the_frailty_limit_travels_with_every_figure(self):
        self.assertIn("not for frailty", adjusted.NOT_FRAILTY)
        self.assertIn("no comorbidity", adjusted.NOT_FRAILTY)


if __name__ == "__main__":
    unittest.main()
