"""The site splits, and the three errors that would produce flattering numbers.

A transport test can be wrong in a way that makes results look BETTER, by
leaving part of the held-out site in the training data. That failure raises
nothing and looks like nothing — just a nicer number. The split assertions are
the only thing standing between that and a published result.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    import pandas as pd
    import lifelines  # noqa: F401
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas import transport
    from cohort_atlas.errors import ProtocolError


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestSiteSplits(unittest.TestCase):
    def setUp(self):
        self.site = np.array(["1"] * 10 + ["2"] * 8 + ["3"] * 6)

    def test_one_split_per_site(self):
        splits = transport.site_splits(self.site)
        self.assertEqual([s.site for s in splits], ["1", "2", "3"])

    def test_each_site_is_held_out_whole(self):
        for split in transport.site_splits(self.site):
            self.assertTrue(all(self.site[i] == split.site for i in split.held))
            self.assertTrue(all(self.site[i] != split.site for i in split.train))

    def test_the_two_halves_never_overlap(self):
        for split in transport.site_splits(self.site):
            self.assertEqual(set(split.train.tolist()) & set(split.held.tolist()), set())

    def test_the_held_out_sets_partition_the_cohort(self):
        splits = transport.site_splits(self.site)
        covered = sorted(i for s in splits for i in s.held)
        self.assertEqual(covered, list(range(len(self.site))))

    def test_training_always_has_the_other_sites(self):
        for split in transport.site_splits(self.site):
            self.assertEqual(len(split.train) + len(split.held), len(self.site))

    def test_a_single_site_is_refused(self):
        with self.assertRaises(ProtocolError) as caught:
            transport.site_splits(np.array(["1"] * 5))
        self.assertIn("at least two sites", str(caught.exception))

    def test_an_empty_site_label_still_partitions(self):
        site = np.array(["1", "1", "", ""])
        splits = transport.site_splits(site)
        self.assertEqual(sorted(i for s in splits for i in s.held), [0, 1, 2, 3])


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestTheMinimumEventRule(unittest.TestCase):
    def _clinical(self, n, deaths_by_60):
        times, events = [], []
        for i in range(n):
            if i < deaths_by_60:
                times.append(30.0); events.append(1)
            else:
                times.append(200.0); events.append(0)
        return pd.DataFrame(
            {"duration": times, "event": events, "npi": np.linspace(3, 7, n)},
            index=[f"P{i:03d}" for i in range(n)],
        )

    def test_a_site_with_too_few_events_gets_no_score(self):
        clinical = self._clinical(40, deaths_by_60=3)
        split = transport.SiteSplit("1", np.arange(0), np.arange(40))
        flat = np.linspace(0.1, 0.9, 40)
        cells = transport.compare_on_site(
            clinical, split, flat, {60: flat, 120: flat},
            {"A": {"risk": flat, "survival": {60: flat, 120: flat}}},
        )
        primary = [c for c in cells if c["horizon"] == 60]
        self.assertTrue(all(c["refused"] for c in primary))
        self.assertTrue(all(c["events"] == 3 for c in primary))

    def test_a_site_with_enough_events_is_scored(self):
        clinical = self._clinical(80, deaths_by_60=40)
        split = transport.SiteSplit("1", np.arange(0), np.arange(80))
        risk = clinical["npi"].to_numpy()
        surv = np.linspace(0.1, 0.9, 80)
        cells = transport.compare_on_site(
            clinical, split, risk, {60: surv, 120: surv},
            {"A": {"risk": risk, "survival": {60: surv, 120: surv}}},
        )
        scored = [c for c in cells if c["horizon"] == 60 and not c["refused"]]
        self.assertTrue(scored)
        for cell in scored:
            self.assertIn("delta", cell)

    def test_the_minimum_is_declared(self):
        self.assertGreaterEqual(transport.MIN_EVENTS, 1)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestIdenticalArmsGiveZero(unittest.TestCase):
    def test_an_arm_identical_to_the_baseline_centres_on_zero(self):
        n = 120
        clinical = pd.DataFrame(
            {"duration": np.linspace(10, 200, n),
             "event": ([1] * 80 + [0] * 40),
             "npi": np.linspace(3, 7, n)},
            index=[f"P{i:03d}" for i in range(n)],
        )
        split = transport.SiteSplit("1", np.arange(0), np.arange(n))
        same = np.linspace(0.05, 0.95, n)
        cells = transport.compare_on_site(
            clinical, split, same, {60: same, 120: same},
            {"A": {"risk": same, "survival": {60: same, 120: same}}},
        )
        for cell in cells:
            if not cell["refused"]:
                self.assertAlmostEqual(cell["delta"].point, 0.0, places=10)
                self.assertTrue(cell["delta"].spans_zero)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestTheHarderBaselineIsChosenPerCell(unittest.TestCase):
    """D23: compare against the harder bar in each cell, measured on this site.

    Refitting only one baseline quietly compared the arm against a weaker bar
    at 120 months and flattered it. The choice is now made per cell.
    """

    def test_the_better_ranking_baseline_is_used_for_concordance(self):
        n = 120
        truth = np.linspace(-2, 2, n)
        clinical = pd.DataFrame(
            {"duration": np.clip(150 - 30 * truth, 1, None),
             "event": [1] * 90 + [0] * 30,
             "npi": truth},
            index=[f"P{i:03d}" for i in range(n)],
        )
        split = transport.SiteSplit("1", np.arange(0), np.arange(n))
        good, bad = truth, np.random.default_rng(0).normal(size=n)
        surv = np.linspace(0.1, 0.9, n)
        cells = transport.compare_on_site(
            clinical, split, good, {60: surv, 120: surv},
            {"A": {"risk": bad, "survival": {60: surv, 120: surv}},
             "B": {"risk": good, "survival": {60: surv, 120: surv}}},
        )
        for cell in cells:
            if cell["metric"] == "concordance" and not cell["refused"]:
                self.assertEqual(cell["baseline"], "B", "the weaker baseline was used")
