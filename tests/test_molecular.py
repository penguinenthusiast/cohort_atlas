"""The two arms, and the leakage guards that must stop a run.

Plan 01 drew a ladder of ways a preprocessing step can see the data it will be
scored on. Until M3 there was no model to guard; now there is, so each rung
becomes a test that climbs it the wrong way and requires a refusal.
"""

from __future__ import annotations

import unittest

import fixtures

try:
    import numpy as np
    import pandas as pd
    import lifelines  # noqa: F401
    import sklearn  # noqa: F401
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

from cohort_atlas import cohort, folds

if HAVE_DEPS:
    from lifelines import CoxPHFitter

    from cohort_atlas import baseline, molecular
    from cohort_atlas.errors import LeakageError


def make(n=150, p=60, seed=0):
    rng = np.random.default_rng(seed)
    patients = {}
    for i in range(n):
        grade = int(rng.integers(1, 4))
        size = float(rng.integers(8, 46))
        nodes = int(rng.integers(0, 10))
        index = 0.02 * size + grade + (1 if nodes == 0 else 2 if nodes <= 3 else 3)
        months = max(1.0, 160.0 - 18.0 * index + rng.normal(0, 12))
        died = rng.random() < 0.6
        attrs = dict(fixtures.FULL_ATTRS)
        attrs.update({
            "GRADE": str(grade), "TUMOR_SIZE": str(size),
            "LYMPH_NODES_EXAMINED_POSITIVE": str(nodes),
            "OS_MONTHS": f"{months:.1f}",
            "OS_STATUS": "1:DECEASED" if died else "0:LIVING",
            "VITAL_STATUS": "Died of Disease" if died else "Living",
            "COHORT": str(1 + i % 3),
        })
        patients[f"P{i:04d}"] = attrs
    snapshot = fixtures.make(patients)
    build = cohort.build(
        snapshot["patient-clinical"], snapshot["sample-clinical"],
        snapshot["samples"], snapshot["mrna-sample-ids"],
    )
    records = cohort.model_cohort(build)
    clinical = baseline.frame(records)
    expression = rng.normal(size=(len(records), p)).astype(np.float32)
    assignment = folds.assign(records, n_folds=3)
    return records, clinical, expression, list(range(p)), assignment


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestLeakageGuard(unittest.TestCase):
    """The ladder, climbed the wrong way on purpose."""

    def test_a_step_fitted_on_the_whole_cohort_is_refused(self):
        with self.assertRaises(LeakageError) as caught:
            molecular.check_fold_contained("the scaler", 1793, 1434)
        self.assertIn("Fit it inside the fold", str(caught.exception))

    def test_a_step_fitted_on_the_training_fold_passes(self):
        molecular.check_fold_contained("the scaler", 1434, 1434)

    def test_the_message_names_both_row_counts(self):
        with self.assertRaises(LeakageError) as caught:
            molecular.check_fold_contained("the screen", 500, 400)
        self.assertIn("500", str(caught.exception))
        self.assertIn("400", str(caught.exception))

    def test_the_standardiser_records_what_it_saw(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=(40, 5))
        self.assertEqual(molecular._Standardiser(values[:30]).n_fitted, 30)

    def test_the_standardiser_drops_constant_genes(self):
        values = np.column_stack([np.ones(40), np.arange(40, dtype=float)])
        scaler = molecular._Standardiser(values)
        self.assertEqual(list(scaler.usable), [False, True])
        self.assertEqual(scaler.apply(values).shape[1], 1)

    def test_the_standardiser_uses_training_statistics_on_held_out_rows(self):
        """Scaling test rows by their own mean would be the quietest leak of all."""
        train = np.array([[0.0], [2.0]])
        held = np.array([[10.0]])
        scaler = molecular._Standardiser(train)
        self.assertAlmostEqual(float(scaler.apply(held)[0, 0]), 9.0)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.clinical, cls.expression, cls.genes, cls.assignment = make()

    def test_arm1_predicts_every_patient_out_of_fold(self):
        arm = molecular.fit_arm1(
            self.clinical, self.expression, self.assignment, self.genes, 60,
            keep=10, log=lambda *_: None,
        )
        self.assertEqual(len(arm.risk.dropna()), len(self.clinical))
        for horizon, series in arm.survival.items():
            self.assertEqual(len(series.dropna()), len(self.clinical), horizon)

    def test_arm1_chooses_genes_separately_in_each_fold(self):
        arm = molecular.fit_arm1(
            self.clinical, self.expression, self.assignment, self.genes, 60,
            keep=10, log=lambda *_: None,
        )
        self.assertEqual(len(arm.genes_by_fold), self.assignment.n_folds)
        for chosen in arm.genes_by_fold.values():
            self.assertEqual(len(chosen), 10)

    def test_selection_frequency_and_overlap_are_reported(self):
        arm = molecular.fit_arm1(
            self.clinical, self.expression, self.assignment, self.genes, 60,
            keep=10, log=lambda *_: None,
        )
        frequency = arm.selection_frequency(self.genes)
        self.assertTrue(all(0 < f <= 1 for f in frequency.values()))
        self.assertGreaterEqual(arm.jaccard(), 0.0)
        self.assertLessEqual(arm.jaccard(), 1.0)

    def test_pure_noise_gives_a_low_fold_overlap(self):
        """Random genes should not be re-chosen; a high overlap here would be alarming."""
        arm = molecular.fit_arm1(
            self.clinical, self.expression, self.assignment, self.genes, 60,
            keep=5, log=lambda *_: None,
        )
        self.assertLess(arm.jaccard(), 0.6)

    def test_survival_predictions_are_probabilities(self):
        arm = molecular.fit_arm1(
            self.clinical, self.expression, self.assignment, self.genes, 60,
            keep=10, log=lambda *_: None,
        )
        for series in arm.survival.values():
            self.assertTrue(((series >= 0) & (series <= 1)).all())


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestProtocolConstants(unittest.TestCase):
    def test_the_grids_are_declared(self):
        self.assertEqual(len(molecular.COX_PENALTIES), 4)
        self.assertEqual(len(molecular.LOGISTIC_C), 3)
        self.assertEqual(molecular.INNER_FOLDS, 3)

    def test_the_screen_size_is_a_constant_not_a_search(self):
        from cohort_atlas.screening import SCREEN_SIZE
        self.assertIsInstance(SCREEN_SIZE, int)
        self.assertEqual(SCREEN_SIZE, 300)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestTheCombiner(unittest.TestCase):
    """The fix the first run's negative control forced.

    Putting the clinical index among the genes under one shared penalty shrank
    it, so the combined model scored below the index alone and the pipeline lost
    about 0.058 of concordance on pure noise. The clinical predictor now enters
    an unpenalised two-term model and cannot be shrunk.
    """

    def _cohort(self, n=400, seed=0):
        rng = np.random.default_rng(seed)
        clinical_lp = rng.normal(size=n)
        times = np.clip(120 - 30 * clinical_lp + rng.normal(0, 10, n), 1, None)
        events = (rng.random(n) < 0.7).astype(int)
        return clinical_lp, times, events

    def test_a_worthless_molecular_score_gets_almost_no_weight(self):
        clinical_lp, times, events = self._cohort()
        noise = np.random.default_rng(1).normal(size=len(times))
        model = molecular.combine(clinical_lp, noise, times, events)
        self.assertLess(abs(float(model.params_["molecular"])), 0.1)
        self.assertGreater(float(model.params_["clinical"]), 0.3)

    def test_the_clinical_term_is_not_shrunk(self):
        """An unpenalised fit must recover the clinical coefficient, not a shrunken one."""
        clinical_lp, times, events = self._cohort()
        zero = np.zeros(len(times))
        combined = molecular.combine(clinical_lp, zero, times, events)
        alone = CoxPHFitter().fit(
            pd.DataFrame({"clinical": clinical_lp, "duration": times, "event": events}),
            "duration", "event",
        )
        self.assertAlmostEqual(
            float(combined.params_["clinical"]), float(alone.params_["clinical"]), places=4
        )

    def test_a_useful_molecular_score_earns_a_real_weight(self):
        clinical_lp, times, events = self._cohort()
        extra = np.random.default_rng(2).normal(size=len(times))
        times = np.clip(times - 20 * extra, 1, None)
        model = molecular.combine(clinical_lp, extra, times, events)
        self.assertGreater(abs(float(model.params_["molecular"])), 0.2)

    def test_a_constant_molecular_score_is_dropped_rather_than_crashing(self):
        clinical_lp, times, events = self._cohort()
        model = molecular.combine(clinical_lp, np.full(len(times), 3.0), times, events)
        self.assertNotIn("molecular", model.params_.index)

    def test_the_penalty_grid_for_arm_2_was_moved_to_a_converging_range(self):
        """The first run chose the weakest value on every fold and never converged."""
        self.assertLess(max(molecular.LOGISTIC_C), 0.01)
        self.assertGreaterEqual(molecular.MAX_ITER, 400)
