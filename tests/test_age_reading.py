"""The reading the committed tables already support about age.

M5's control concluded that the secondary's gain "cannot be attributed to tumour
biology alone" and named age as a live explanation. The arm it measured carries
the clinical index and the expression score and nothing else, so that conclusion
was never a test of the age explanation -- and the same tables hold an asymmetry
that argues against the simplest version of it: without age, the arm beats the
age-aware baseline on disease death and loses badly to it on other-cause death.

The README and the case study now state that asymmetry. These bind it: the four
baseline/arm pairs are parsed out of the report rather than typed, the direction
of each pair is asserted so that a future run which flips one fails instead of
leaving the prose standing, and the claim that the arm carries no age is bound to
the module that builds it.

Since M6 that last guard is scoped rather than project-wide, and its name says so.
Arm 3 carries age through a frozen linear predictor and lives in `adjusted.py`,
where a covariate-name check would pass without ever seeing it. See D59, and the
mirror in `test_adjusted.py` that asserts Arm 3 does carry the age-aware bar.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from cohort_atlas import cohort

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "disease-specific-survival.md"
PAGES = {"the README": ROOT / "README.md",
         "the case study": ROOT / "docs" / "case-study.html"}
MOLECULAR = ROOT / "src" / "cohort_atlas" / "molecular.py"


def _prose(path: Path) -> str:
    """Tags stripped and whitespace collapsed: the figures straddle line breaks."""
    raw = path.read_text()
    if path.suffix == ".html":
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
        raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", raw)


@unittest.skipUnless(REPORT.exists(), "run `cohort-atlas increment --endpoint dss`")
class TestAgeReading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = REPORT.read_text()
        cls.pages = {name: _prose(p) for name, p in PAGES.items()}

    def pairs(self):
        """(label, horizon, baseline, arm) for the four cells the prose reads.

        Both are against Baseline B -- the index plus age plus the treatment
        flags -- which is the whole point: the arm has none of those.
        """
        found = []
        for line in self.text.splitlines():
            if not line.startswith("|"):
                continue
            c = [x.strip() for x in line.strip("|").split("|")]
            if (len(c) == 8 and c[0] == "Disease-specific"
                    and c[1].startswith("Arm 1") and "Uno" in c[3]
                    and "Baseline B" in c[4]):
                found.append(("disease-specific", c[2],
                              float(c[4].split()[0]), float(c[5])))
            elif len(c) == 6 and "harder bar" in c[1]:
                found.append(("other-cause", c[0], float(c[2]), float(c[3])))
        return found

    def test_the_report_still_has_the_four_cells_the_prose_reads(self):
        found = self.pairs()
        self.assertEqual(
            len(found), 4,
            f"expected two disease-specific and two other-cause cells, got {found}",
        )
        self.assertEqual(
            sorted({label for label, *_ in found}),
            ["disease-specific", "other-cause"],
        )

    def test_both_pages_state_the_four_pairs(self):
        for label, horizon, baseline, arm in self.pairs():
            phrase = f"{arm:.3f} against {baseline:.3f}"
            for name, page in self.pages.items():
                self.assertIn(
                    phrase, page,
                    f"{name} no longer states the {label} pair at {horizon} "
                    f"as {phrase!r}. The report moved and the prose did not.",
                )

    def test_the_direction_of_every_pair_still_holds(self):
        """The claim is about direction, so the direction is what is asserted.

        Without age the arm beats the age-aware baseline on disease death and
        loses to it on other-cause death. If a rerun ever reverses either, the
        sentence those pages carry becomes false and this fails first.
        """
        for label, horizon, baseline, arm in self.pairs():
            if label == "disease-specific":
                self.assertGreater(
                    arm, baseline,
                    f"at {horizon} the age-free arm no longer beats the age-aware "
                    "baseline on disease death; both pages say it does",
                )
            else:
                self.assertLess(
                    arm, baseline,
                    f"at {horizon} the age-free arm no longer loses to the age-aware "
                    "baseline on other-cause death; both pages say it does",
                )

    def test_the_two_term_arms_carry_no_age(self):
        """Both pages say Arm 1 carries the index and the score "and nothing
        else". That is a fact about `molecular.py`, so it is checked there rather
        than trusted: the two-term arms' design is a two-column frame, and none
        of the baseline's covariates reaches it. Add age to one of those arms and
        this fails, which is the point -- the sentence would then be wrong.

        **Scope, and why the name now says it (D59).** This watches
        `molecular.py`, and therefore Arms 1 and 2. It is NOT a project-wide
        claim that no arm carries age, and since M6 it would be false as one:
        Arm 3 carries age, through Baseline B's frozen linear predictor, and
        lives in `adjusted.py`. The covariate check could never see that -- a
        linear predictor is a column of numbers with no covariate name in it --
        so pointing this same check at the new module would produce a guard that
        passes while the thing it appears to forbid is happening. The honest
        split is two narrower guards: this one, and
        `test_adjusted.TestTheArmCarriesBaselineB`, which asserts that Arm 3
        does carry B's predictor and not A's.
        """
        src = MOLECULAR.read_text()
        self.assertIn('columns = {"clinical": clinical_lp}', src,
                      "the arm's design frame has moved; recheck what it carries")
        for covariate in cohort.BASELINE_COVARIATES:
            self.assertNotIn(
                covariate, src,
                f"{covariate} now reaches the molecular arm, so the pages' claim "
                "that it carries no age or treatment flags is no longer true",
            )
        for name, page in self.pages.items():
            self.assertIn(
                "and the expression score and nothing else", page,
                f"{name} no longer makes the claim this test exists to check",
            )


if __name__ == "__main__":
    unittest.main()
