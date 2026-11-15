"""The clinical baseline: encoding, out-of-fold discipline, and the guards."""

from __future__ import annotations

import unittest

import fixtures

try:
    import numpy as np
    import lifelines  # noqa: F401
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

from cohort_atlas import cohort, folds
from cohort_atlas.metrics import Estimate
from cohort_atlas.npi import npi as published_npi

if HAVE_DEPS:
    from cohort_atlas import baseline
    from cohort_atlas.errors import ProtocolError


def make_cohort(n: int = 200, seed: int = 0):
    """A synthetic cohort with a real signal, big enough for five folds."""
    rng = __import__("random").Random(seed)
    patients = {}
    for i in range(n):
        grade = rng.choice([1, 2, 3])
        size = rng.choice([8, 15, 22, 30, 45])
        nodes = rng.choice([0, 1, 2, 5, 9])
        # worse index -> shorter survival, so the direction guard should pass
        index = 0.02 * size + grade + (1 if nodes == 0 else 2 if nodes <= 3 else 3)
        months = max(1.0, 160.0 - 18.0 * index + rng.gauss(0, 12))
        died = rng.random() < 0.6
        attrs = dict(fixtures.FULL_ATTRS)
        attrs.update({
            "GRADE": str(grade), "TUMOR_SIZE": str(size),
            "LYMPH_NODES_EXAMINED_POSITIVE": str(nodes),
            "OS_MONTHS": f"{months:.1f}",
            "OS_STATUS": "1:DECEASED" if died else "0:LIVING",
            "VITAL_STATUS": "Died of Disease" if died else "Living",
            "AGE_AT_DIAGNOSIS": str(40 + rng.randrange(45)),
            "CHEMOTHERAPY": rng.choice(["YES", "NO"]),
            "HORMONE_THERAPY": rng.choice(["YES", "NO"]),
            "RADIO_THERAPY": rng.choice(["YES", "NO"]),
            "COHORT": str(1 + i % 3),
        })
        patients[f"P{i:04d}"] = attrs
    snapshot = fixtures.make(patients)
    build = cohort.build(
        snapshot["patient-clinical"], snapshot["sample-clinical"],
        snapshot["samples"], snapshot["mrna-sample-ids"],
    )
    return cohort.model_cohort(build)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestFrame(unittest.TestCase):
    def setUp(self):
        self.records = make_cohort(40)
        self.data = baseline.frame(self.records)

    def test_one_row_per_patient_sorted(self):
        self.assertEqual(len(self.data), len(self.records))
        self.assertEqual(list(self.data.index), sorted(self.data.index))

    def test_treatment_flags_are_encoded_as_zero_and_one(self):
        for column in ("chemotherapy", "hormone_therapy", "radiotherapy"):
            self.assertEqual(set(self.data[column].unique()) - {0, 1}, set())

    def test_the_index_is_the_rebuilt_one_not_the_supplied_column(self):
        record = self.records[0]
        expected = published_npi(
            float(record.get("TUMOR_SIZE")),
            int(float(record.get("GRADE"))),
            int(float(record.get("LYMPH_NODES_EXAMINED_POSITIVE"))),
        )
        self.assertAlmostEqual(self.data.loc[record.patient_id, "npi"], expected)
        # and it is NOT the supplied value, which M1 found follows another convention
        self.assertNotAlmostEqual(
            self.data.loc[record.patient_id, "npi"], float(record.get("NPI")), places=3
        )


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestOutOfFold(unittest.TestCase):
    def setUp(self):
        self.records = make_cohort(200)
        self.data = baseline.frame(self.records)
        self.assignment = folds.assign(self.records)

    def test_every_patient_gets_a_prediction_from_a_model_that_never_saw_them(self):
        prediction = baseline.fit_out_of_fold(
            self.data, self.assignment, baseline.BASELINE_A, "A"
        )
        self.assertEqual(len(prediction.risk.dropna()), len(self.records))
        for horizon, series in prediction.survival.items():
            self.assertEqual(len(series.dropna()), len(self.records), horizon)

    def test_training_and_held_out_patients_never_overlap(self):
        for fold in range(self.assignment.n_folds):
            train, held = folds.split(self.assignment, fold)
            self.assertEqual(train & held, set())

    def test_survival_probabilities_are_probabilities(self):
        prediction = baseline.fit_out_of_fold(
            self.data, self.assignment, baseline.BASELINE_A, "A"
        )
        for series in prediction.survival.values():
            self.assertTrue(((series >= 0) & (series <= 1)).all())

    def test_scores_come_back_as_estimates_with_intervals(self):
        prediction = baseline.fit_out_of_fold(
            self.data, self.assignment, baseline.BASELINE_A, "A"
        )
        scored = baseline.score(self.data, prediction, horizon=60)
        for key in ("concordance", "brier"):
            self.assertIsInstance(scored[key], Estimate)
            self.assertLess(scored[key].low, scored[key].high)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestGuards(unittest.TestCase):
    """The checks that must stop a run rather than let it report."""

    def test_a_degenerate_concordance_stops_the_run(self):
        with self.assertRaises(ProtocolError) as caught:
            baseline.check_not_degenerate("Baseline A", Estimate(0.48, 0.44, 0.52))
        self.assertIn("cannot be worthless", str(caught.exception))

    def test_exactly_one_half_also_stops_the_run(self):
        with self.assertRaises(ProtocolError):
            baseline.check_not_degenerate("Baseline A", Estimate(0.5, 0.45, 0.55))

    def test_a_useful_concordance_passes(self):
        baseline.check_not_degenerate("Baseline A", Estimate(0.62, 0.59, 0.65))

    def test_a_sign_error_on_the_index_stops_the_run(self):
        """A higher index predicting better survival is a bug, not a finding."""
        import pandas as pd
        backwards = baseline.OutOfFold(
            name="Baseline A", terms=("npi",),
            risk=pd.Series(dtype=float), survival={},
            coefficients=pd.DataFrame({"coef": [-0.31]}, index=["npi"]),
        )
        with self.assertRaises(ProtocolError) as caught:
            baseline.check_direction(backwards)
        self.assertIn("sign error", str(caught.exception))

    def test_the_right_direction_passes(self):
        import pandas as pd
        forwards = baseline.OutOfFold(
            name="Baseline A", terms=("npi",),
            risk=pd.Series(dtype=float), survival={},
            coefficients=pd.DataFrame({"coef": [0.31]}, index=["npi"]),
        )
        baseline.check_direction(forwards)

    def test_the_horizons_are_the_pre_registered_ones(self):
        self.assertEqual(baseline.PRIMARY_HORIZON, 60)
        self.assertEqual(baseline.SECONDARY_HORIZON, 120)
        self.assertEqual(baseline.DEGENERACY_FLOOR, 0.5)


if __name__ == "__main__":
    unittest.main()
