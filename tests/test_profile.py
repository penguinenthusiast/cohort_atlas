"""The exploratory profile: descriptive, feeds nothing, and must still be right."""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    import numpy as np
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

if HAVE_DEPS:
    from cohort_atlas import profile

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "expression-profile.md"


def synthetic(n=120, p=60, seed=0, site_shift=0.0):
    rng = np.random.default_rng(seed)
    site = np.array([str(1 + i % 3) for i in range(n)])
    values = rng.normal(size=(n, p))
    if site_shift:
        for i, s in enumerate(site):
            values[i] += site_shift * int(s)
    times = rng.uniform(10, 200, n)
    events = (rng.random(n) < 0.6)
    index = rng.uniform(3, 7, n)
    return values.astype(np.float32), site, index, times, events


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestSiteShare(unittest.TestCase):
    def test_no_site_structure_gives_a_share_near_zero(self):
        values, site, index, times, events = synthetic(site_shift=0.0)
        described = profile.build(values, site, index, times, events)
        self.assertLess(max(described.pc_site_share), 0.35)

    def test_a_strong_site_shift_is_detected(self):
        """If every site is offset, the leading component must be nearly all site."""
        values, site, index, times, events = synthetic(site_shift=6.0)
        described = profile.build(values, site, index, times, events)
        self.assertGreater(max(described.pc_site_share), 0.8)

    def test_shares_are_fractions(self):
        values, site, index, times, events = synthetic()
        described = profile.build(values, site, index, times, events)
        for share in described.pc_site_share:
            self.assertGreaterEqual(share, 0.0)
            self.assertLessEqual(share, 1.0)


@unittest.skipUnless(HAVE_DEPS, "needs the `baseline` extra")
class TestCoverage(unittest.TestCase):
    def test_constant_genes_are_counted(self):
        values, site, index, times, events = synthetic(p=10)
        values[:, 3] = 1.0
        described = profile.build(values, site, index, times, events)
        self.assertEqual(described.constant_genes, 1)

    def test_missing_values_are_counted_not_silently_filled(self):
        values, site, index, times, events = synthetic(p=10)
        values[0, 0] = np.nan
        values[5, 2] = np.nan
        described = profile.build(values, site, index, times, events)
        self.assertEqual(described.missing_values, 2)
        self.assertEqual(described.genes_with_missing, 2)

    def test_the_site_table_covers_every_patient(self):
        values, site, index, times, events = synthetic()
        described = profile.build(values, site, index, times, events)
        self.assertEqual(sum(r["patients"] for r in described.by_site), len(site))


@unittest.skipUnless(HAVE_DEPS and REPORT.exists(), "needs the generated profile")
class TestTheRealProfile(unittest.TestCase):
    def test_it_reports_the_batch_structure_that_shapes_plan_04(self):
        text = REPORT.read_text()
        self.assertIn("Between-site share", text)
        self.assertIn("holding out a whole site removes", text)

    def test_it_says_the_checks_were_owed(self):
        """The omission is recorded, not quietly backfilled."""
        text = REPORT.read_text()
        self.assertIn("Plan 03 specified and M3 did not build", text)

    def test_it_states_the_overlap_with_the_clinical_index(self):
        self.assertIn("of the variation in the", REPORT.read_text())


if __name__ == "__main__":
    unittest.main()
