"""The fold assignment, frozen before the models it will score exist (D16)."""

import tempfile
import unittest
from pathlib import Path

import fixtures

from cohort_atlas import cohort, folds
from cohort_atlas.errors import FoldError


def make_records(n_dead: int, n_alive: int):
    patients = {}
    for i in range(n_dead + n_alive):
        attrs = dict(fixtures.FULL_ATTRS)
        died = i < n_dead
        attrs["OS_STATUS"] = "1:DECEASED" if died else "0:LIVING"
        attrs["VITAL_STATUS"] = "Died of Disease" if died else "Living"
        attrs["OS_MONTHS"] = str(20 + i)
        attrs["COHORT"] = str(1 + i % 3)
        patients[f"P{i:04d}"] = attrs
    snapshot = fixtures.make(patients)
    return cohort.build(
        snapshot["patient-clinical"], snapshot["sample-clinical"],
        snapshot["samples"], snapshot["mrna-sample-ids"],
    ).eligible


class TestAssignment(unittest.TestCase):
    def setUp(self):
        self.records = make_records(60, 40)

    def test_the_same_cohort_and_seed_give_the_same_folds(self):
        self.assertEqual(folds.assign(self.records).folds, folds.assign(self.records).folds)

    def test_the_order_records_arrive_in_does_not_matter(self):
        import random
        shuffled = self.records[:]
        random.Random(1).shuffle(shuffled)
        self.assertEqual(folds.assign(shuffled).folds, folds.assign(self.records).folds)

    def test_every_patient_gets_exactly_one_fold(self):
        assignment = folds.assign(self.records)
        self.assertEqual(assignment.patients(), {r.patient_id for r in self.records})

    def test_folds_are_stratified_so_none_is_short_of_deaths(self):
        assignment = folds.assign(self.records)
        rates = []
        for fold in range(assignment.n_folds):
            held = [r for r in self.records if assignment.folds[r.patient_id] == fold]
            rates.append(sum(1 for r in held if r.died) / len(held))
        self.assertLess(max(rates) - min(rates), 0.05)

    def test_fold_sizes_differ_by_at_most_one_per_stratum(self):
        sizes = list(folds.assign(self.records).sizes().values())
        self.assertLessEqual(max(sizes) - min(sizes), 2)

    def test_a_different_seed_gives_a_different_split(self):
        self.assertNotEqual(
            folds.assign(self.records, seed=1).folds,
            folds.assign(self.records, seed=2).folds,
        )


class TestMustFail(unittest.TestCase):
    def setUp(self):
        self.records = make_records(30, 20)

    def test_fewer_than_two_folds_raises(self):
        with self.assertRaises(FoldError):
            folds.assign(self.records, n_folds=1)

    def test_more_folds_than_patients_raises(self):
        with self.assertRaises(FoldError):
            folds.assign(make_records(1, 1), n_folds=5)

    def test_a_fold_file_with_an_extra_patient_is_refused(self):
        assignment = folds.assign(self.records)
        broken = folds.FoldAssignment(
            folds={**assignment.folds, "GHOST": 0},
            seed=assignment.seed, n_folds=assignment.n_folds, digest=assignment.digest,
        )
        with self.assertRaises(FoldError) as caught:
            folds.validate(broken, self.records)
        self.assertIn("not in the cohort", str(caught.exception))

    def test_a_fold_file_missing_a_patient_is_refused(self):
        assignment = folds.assign(self.records)
        dropped = dict(assignment.folds)
        dropped.pop(sorted(dropped)[0])
        broken = folds.FoldAssignment(
            folds=dropped, seed=assignment.seed,
            n_folds=assignment.n_folds, digest=assignment.digest,
        )
        with self.assertRaises(FoldError) as caught:
            folds.validate(broken, self.records)
        self.assertIn("missing from the file", str(caught.exception))

    def test_a_missing_fold_file_says_what_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FoldError) as caught:
                folds.read(Path(tmp) / "folds.csv")
            self.assertIn("cohort-atlas baseline", str(caught.exception))

    def test_a_fold_outside_the_range_is_refused(self):
        assignment = folds.assign(self.records)
        broken = folds.FoldAssignment(
            folds={**assignment.folds, sorted(assignment.folds)[0]: 99},
            seed=assignment.seed, n_folds=assignment.n_folds, digest=assignment.digest,
        )
        with self.assertRaises(FoldError):
            folds.validate(broken, self.records)


class TestRoundTripAndSplit(unittest.TestCase):
    def setUp(self):
        self.records = make_records(30, 20)

    def test_writing_and_reading_preserves_the_assignment_and_its_provenance(self):
        assignment = folds.assign(self.records)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "folds.csv"
            folds.write(assignment, self.records, path)
            text = path.read_text()
            self.assertIn(f"# seed={folds.SEED}", text)
            self.assertIn("# stratified_by=event_status", text)
            self.assertIn("not_stratified_by=acquisition_cohort", text)
            back = folds.read(path)
            self.assertEqual(back.folds, assignment.folds)
            self.assertEqual(back.digest, assignment.digest)
            folds.validate(back, self.records)

    def test_a_split_covers_the_cohort_without_overlap(self):
        assignment = folds.assign(self.records)
        for fold in range(assignment.n_folds):
            train, held = folds.split(assignment, fold)
            self.assertEqual(train & held, set())
            self.assertEqual(train | held, assignment.patients())
            self.assertTrue(held)

    def test_an_unknown_fold_is_refused(self):
        with self.assertRaises(FoldError):
            folds.split(folds.assign(self.records), 99)


if __name__ == "__main__":
    unittest.main()
