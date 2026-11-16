"""Bind Plan 05's refusal rates to the cohort.

Plan 05 argues from one measurement: how often a cohort filter leaves too few
deaths to draw a curve. Nothing in it is built yet, but that measurement can
be recomputed, so the plan cannot be approved on a stale number.
"""

from __future__ import annotations

import itertools
import unittest
from pathlib import Path

import numpy as np

from cohort_atlas import baseline, cohort, snapshot

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
PLAN5 = ROOT / "docs" / "plans" / "plan-05-explorer.html"

MIN_EVENTS = 10
HORIZON = 60


def _filters(records):
    def value(record, key):
        v = record.get(key)
        return v if v not in (None, "", "NA") else "unknown"

    return {
        "grade": [value(r, "GRADE") for r in records],
        "nodes": ["neg" if float(value(r, "LYMPH_NODES_EXAMINED_POSITIVE") or 0) == 0
                  else "pos" for r in records],
        "er": [value(r, "ER_IHC") for r in records],
        "chemo": [value(r, "CHEMOTHERAPY") for r in records],
        "site": [r.acquisition_cohort for r in records],
    }


@unittest.skipUnless(DATA.exists() and PLAN5.exists(), "needs the snapshot and Plan 05")
class TestPlan05RefusalRates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = snapshot.load_all(DATA)
        build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.records = cohort.model_cohort(build)
        frame = baseline.frame(cls.records)
        cls.times = frame["duration"].to_numpy()
        cls.events = frame["event"].to_numpy().astype(bool)
        cls.filters = _filters(cls.records)
        cls.plan = PLAN5.read_text()

    def _counts(self, depth):
        total = usable = 0
        for keys in itertools.combinations(self.filters, depth):
            options = [sorted(set(self.filters[k])) for k in keys]
            for combo in itertools.product(*options):
                mask = np.ones(len(self.records), dtype=bool)
                for key, want in zip(keys, combo):
                    mask &= np.array([x == want for x in self.filters[key]])
                total += 1
                if int(((self.times <= HORIZON) & self.events & mask).sum()) >= MIN_EVENTS:
                    usable += 1
        return total, usable

    def test_the_refusal_table_matches_the_cohort(self):
        for depth, label in ((1, "One"), (2, "Two"), (3, "Three")):
            total, usable = self._counts(depth)
            declined = total - usable
            share = round(100 * declined / total)
            row = (f'<th scope="row">{label}</th>'
                   f'<td class="num">{total}</td>'
                   f'<td class="num">{usable}</td>'
                   f'<td class="num">{declined}</td>'
                   f'<td class="num">{share}%</td>')
            self.assertIn(row, self.plan,
                          f"Plan 05's row for {label.lower()} filter(s) is stale")

    def test_the_headline_refusal_share_is_stated_in_prose(self):
        total, usable = self._counts(3)
        share = round(100 * (total - usable) / total)
        self.assertIn(f"{share}% of three-filter combinations", self.plan)

    def test_one_filter_never_refuses(self):
        """The plan's claim that a single filter always leaves enough."""
        total, usable = self._counts(1)
        self.assertEqual(total, usable)

    def test_the_minimum_matches_the_rest_of_the_project(self):
        from cohort_atlas import audit, transport
        self.assertEqual(MIN_EVENTS, audit.MIN_EVENTS_AT_HORIZON)
        self.assertEqual(MIN_EVENTS, transport.MIN_EVENTS)

    def test_the_plan_promises_no_per_filter_increment(self):
        self.assertIn("never recomputes for a filter", self.plan)
        self.assertIn("exactly one increment in the bundle", self.plan)


if __name__ == "__main__":
    unittest.main()
