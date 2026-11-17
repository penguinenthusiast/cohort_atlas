"""The endpoint derivation, and the four guards that must refuse bad coding.

Three of the guards below describe data that does not exist in this snapshot:
a contradictory outcome pair, a cause string outside the vocabulary, and an
unrecorded cause inside a scoring window. Writing an assertion for a case that
never occurs looks like waste, and the reason it is not is that each of them
would be invisible if it ever appeared -- the analysis would run, produce a
plausible number and say nothing. So each ships with a fixture that triggers it.
A test nobody has seen fail is a guess.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import fixtures

from cohort_atlas import cohort, endpoint, folds, snapshot
from cohort_atlas.errors import InconsistentOutcomeError, ProtocolError

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
FOLDS = ROOT / "data" / "folds.csv"

#: Measured against the frozen snapshot on 16 November 2026, before Plan 06 was
#: written. Stated here so a change in the data fails a test rather than quietly
#: moving a published figure.
EXPECTED = {
    "os": {"total": 1029, 60: 393, 120: 697},
    "dss": {"total": 597, 60: 311, 120: 480},
    "other": {"total": 431, 60: 82, 120: 217},
}


def records(**overrides) -> list[cohort.Record]:
    files = fixtures.make(fixtures.eligible("P1", **overrides))
    return cohort.join(
        files["patient-clinical"], files["sample-clinical"],
        files["samples"], files["mrna-sample-ids"],
    )


class TestTheEndpointsAreDerivedNotTyped(unittest.TestCase):
    def test_the_death_causes_come_from_the_declared_vocabulary(self):
        """A second hand-written copy of the vocabulary could go stale on its own."""
        self.assertEqual(
            endpoint.DEATH_CAUSES, frozenset(cohort.VITAL_VOCABULARY) - {"Living"}
        )
        self.assertIn("Died of Disease", endpoint.DEATH_CAUSES)
        self.assertIn("Died of Other Causes", endpoint.DEATH_CAUSES)

    def test_a_disease_death_is_an_event_only_on_the_right_endpoint(self):
        row = records(VITAL_STATUS="Died of Disease")[0]
        self.assertEqual(endpoint.OVERALL.event(row), 1)
        self.assertEqual(endpoint.DISEASE_SPECIFIC.event(row), 1)
        self.assertEqual(endpoint.OTHER_CAUSE.event(row), 0)

    def test_an_other_cause_death_is_censored_on_the_secondary(self):
        """D42: it is a censoring at its own time, not an event and not dropped."""
        row = records(VITAL_STATUS="Died of Other Causes")[0]
        self.assertEqual(endpoint.OVERALL.event(row), 1)
        self.assertEqual(endpoint.DISEASE_SPECIFIC.event(row), 0)
        self.assertEqual(endpoint.OTHER_CAUSE.event(row), 1)

    def test_a_living_patient_is_an_event_on_nothing(self):
        row = records(OS_STATUS="0:LIVING", VITAL_STATUS="Living")[0]
        for declared in endpoint.ENDPOINTS.values():
            self.assertEqual(declared.event(row), 0, declared.key)

    def test_the_control_is_marked_as_one(self):
        """D48: the other-cause arm is never a result, and says so in the object."""
        self.assertFalse(endpoint.OTHER_CAUSE.reportable)
        self.assertTrue(endpoint.DISEASE_SPECIFIC.reportable)
        self.assertTrue(endpoint.OVERALL.reportable)

    def test_the_primary_is_the_default_everywhere(self):
        """Every committed report has to reproduce unchanged, so os stays default."""
        self.assertIs(endpoint.PRIMARY, endpoint.OVERALL)
        self.assertEqual(endpoint.PRIMARY.key, "os")

    def test_an_undeclared_endpoint_is_refused(self):
        with self.assertRaises(ProtocolError) as caught:
            endpoint.get("progression_free")
        self.assertIn("disclosed deviation", str(caught.exception))


class TestTheGuardsFire(unittest.TestCase):
    """Each of these describes data the real snapshot does not contain."""

    def test_a_cause_outside_the_vocabulary_stops_the_join(self):
        with self.assertRaises(InconsistentOutcomeError) as caught:
            records(VITAL_STATUS="Died")
        self.assertIn("outside the declared", str(caught.exception))

    def test_a_patient_dead_in_one_field_and_living_in_the_other_is_refused(self):
        rows = records(OS_STATUS="1:DECEASED", VITAL_STATUS="Living")
        with self.assertRaises(InconsistentOutcomeError) as caught:
            endpoint.check_consistent(rows)
        self.assertIn("nothing downstream", str(caught.exception))

    def test_a_patient_living_in_one_field_and_dead_in_the_other_is_refused(self):
        rows = records(OS_STATUS="0:LIVING", VITAL_STATUS="Died of Disease")
        with self.assertRaises(InconsistentOutcomeError) as caught:
            endpoint.check_consistent(rows)
        self.assertIn("cannot be both", str(caught.exception))

    def test_an_unrecorded_cause_inside_a_horizon_stops_the_run(self):
        """D43's choice was free because the one real case sits past every horizon."""
        rows = records(OS_STATUS="1:DECEASED", OS_MONTHS="40", VITAL_STATUS="NA")
        with self.assertRaises(InconsistentOutcomeError) as caught:
            endpoint.check_unrecorded_causes(rows, (60, 120))
        self.assertIn("It is not free here", str(caught.exception))

    def test_an_unrecorded_cause_past_every_horizon_is_censored_and_named(self):
        rows = records(OS_STATUS="1:DECEASED", OS_MONTHS="255", VITAL_STATUS="NA")
        self.assertEqual(endpoint.check_unrecorded_causes(rows, (60, 120)), ["P1"])
        self.assertEqual(endpoint.DISEASE_SPECIFIC.event(rows[0]), 0)

    def test_a_living_patient_with_no_cause_is_not_an_unrecorded_death(self):
        rows = records(OS_STATUS="0:LIVING", OS_MONTHS="40", VITAL_STATUS="NA")
        self.assertEqual(endpoint.check_unrecorded_causes(rows, (60, 120)), [])


@unittest.skipUnless(DATA.exists(), "needs the frozen snapshot")
class TestTheRealCohortSupportsTheSecondary(unittest.TestCase):
    """The three feasibility checks Plan 06 ran before recommending the build."""

    @classmethod
    def setUpClass(cls):
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.model = cohort.model_cohort(build)

    def test_the_two_outcome_fields_never_contradict_each_other(self):
        """Check 1. If this ever fails, the endpoint cannot be derived at all."""
        endpoint.check_consistent(self.model)

    def test_only_one_death_has_no_recorded_cause_and_it_is_past_every_horizon(self):
        """Check 2. The guard returns it rather than raising, which is the point."""
        self.assertEqual(endpoint.check_unrecorded_causes(self.model, (60, 120)),
                         ["MB-5130"])

    def test_every_endpoint_has_the_events_plan_06_measured(self):
        """Check 3, and the figures the secondary's report states."""
        for key, expected in EXPECTED.items():
            declared = endpoint.get(key)
            self.assertEqual(declared.count(self.model), expected["total"], key)
            for horizon in (60, 120):
                self.assertEqual(
                    declared.count(self.model, horizon), expected[horizon],
                    f"{key} at {horizon} months",
                )

    def test_the_three_endpoints_partition_the_deaths(self):
        """Disease + other + unrecorded must equal every death, or one is lost."""
        deaths = sum(1 for r in self.model if r.died)
        counted = (
            endpoint.DISEASE_SPECIFIC.count(self.model)
            + endpoint.OTHER_CAUSE.count(self.model)
            + len(endpoint.check_unrecorded_causes(self.model, (60, 120)))
        )
        self.assertEqual(counted, deaths)

    @unittest.skipUnless(FOLDS.exists(), "needs the committed folds")
    def test_every_fold_clears_the_declared_minimum_on_the_new_endpoint(self):
        """D44. The split was stratified on a different event; this is the evidence."""
        from cohort_atlas.audit import MIN_EVENTS_AT_HORIZON

        assignment = folds.read(FOLDS)
        folds.validate(assignment, self.model)
        support = endpoint.support(self.model, assignment)
        self.assertEqual(len(support["per_fold"]), assignment.n_folds)
        for fold, entry in support["per_fold"].items():
            self.assertGreater(
                entry["at_horizon"], MIN_EVENTS_AT_HORIZON,
                f"fold {fold} carries {entry['at_horizon']} disease deaths by the horizon",
            )

    def test_the_secondary_costs_censoring_and_the_report_has_to_say_so(self):
        """Every other-cause death becomes a censoring, which the weights feel."""
        support = endpoint.support(self.model, None)
        at_60 = support["censored_before"][60]
        self.assertEqual(at_60["overall"], 56)
        self.assertEqual(at_60["disease_specific"], 138)
        self.assertGreater(at_60["disease_specific"], 2 * at_60["overall"])


class TestTheFilesEachEndpointWritesAreSeparate(unittest.TestCase):
    """D46: the secondary must never read a bar fitted to a different event."""

    def test_each_endpoint_has_its_own_prediction_file(self):
        from cohort_atlas import baseline

        names = {
            key: baseline.predictions_name(endpoint.get(key))
            for key in endpoint.ENDPOINTS
        }
        self.assertEqual(names["os"], baseline.PREDICTIONS_NAME)
        self.assertEqual(len(set(names.values())), len(names))
        self.assertIn("dss", names["dss"])

    def test_each_endpoint_has_its_own_figures_and_report(self):
        from cohort_atlas import increment

        figures = {k: increment.figures_name(endpoint.get(k)) for k in endpoint.ENDPOINTS}
        reports = {k: increment.report_name(endpoint.get(k)) for k in endpoint.ENDPOINTS}
        self.assertEqual(figures["os"], increment.FIGURES_NAME)
        self.assertEqual(reports["os"], "molecular-increment.md")
        self.assertEqual(reports["dss"], "disease-specific-survival.md")
        self.assertEqual(len(set(figures.values())), len(figures))
        self.assertEqual(len(set(reports.values())), len(reports))


if __name__ == "__main__":
    unittest.main()
