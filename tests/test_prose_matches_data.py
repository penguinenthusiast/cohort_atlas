"""Read the figures back out of the prose and compare them with the data.

Ligand's only real defect was a correct number, computed correctly, retyped into
prose, and left behind when the data moved. Prose was the one place where
nothing checked. This is that check, for both the generated report and the
hand-written plan.

Skipped when the frozen snapshot is absent, so the suite still runs on a fresh
clone before `cohort-atlas snapshot`.
"""

from __future__ import annotations

import html
import re
import unittest
from pathlib import Path

from cohort_atlas import audit, cohort, snapshot
from cohort_atlas.cohort import present

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORT = ROOT / "reports" / "cohort-audit.md"
README = ROOT / "README.md"
BRIEF = ROOT / "docs" / "cohort-brief.md"
PLAN = ROOT / "docs" / "plans" / "plan-01-cohort-audit.html"
PLAN2 = ROOT / "docs" / "plans" / "plan-02-clinical-baseline.html"


def _text(path: Path) -> str:
    raw = path.read_text()
    if path.suffix == ".html":
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
        raw = re.sub(r"<[^>]+>", " ", raw)
        raw = html.unescape(raw)
    raw = re.sub(r"\s+", " ", raw)
    # Stripping tags leaves a space before punctuation that the reader never sees.
    return re.sub(r"\s+([,.;:)])", r"\1", raw)


@unittest.skipUnless(DATA.exists(), "no frozen snapshot; run `cohort-atlas snapshot`")
class TestProseMatchesData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = snapshot.load_all(DATA)
        cls.build = cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        )
        cls.result = audit.run(cls.build)
        cls.report = _text(REPORT) if REPORT.exists() else ""
        cls.plan = _text(PLAN)
        cls.readme = _text(README)
        cls.brief = _text(BRIEF)

    def assertStated(self, document: str, phrase: str, where: str):
        self.assertIn(
            re.sub(r"\s+", " ", phrase), document,
            f"{where} no longer states: {phrase!r}. "
            "The data moved and the prose did not.",
        )

    # --- the generated report -------------------------------------------------

    def test_report_exists_and_is_current(self):
        self.assertTrue(REPORT.exists(), "run `cohort-atlas audit`")
        manifest = snapshot.read_manifest(DATA)
        self.assertStated(self.report, manifest["retrieved_utc"], "the report")

    def test_report_states_the_cohort_flow(self):
        for step in self.result["flow"]:
            self.assertStated(
                self.report, f"| {step['label']} | {step['remaining']:,} |", "the report"
            )

    def test_report_states_the_outcome_and_follow_up(self):
        outcome, follow = self.result["outcome"], self.result["follow_up"]
        self.assertStated(self.report, f"Deaths: **{outcome['deaths']:,}**", "the report")
        self.assertStated(
            self.report, f"Median {follow['median']:.1f} months", "the report"
        )

    def test_report_states_every_horizon_it_computed(self):
        for h in self.result["horizons"]:
            self.assertStated(
                self.report,
                f"| {h.months} months | {h.deaths_by:,} | {h.censored_before:,} |",
                "the report",
            )

    def test_report_states_the_clinical_index_disagreement(self):
        npi = self.result["npi"]
        self.assertStated(
            self.report, f"Disagree: **{npi['disagree_with_published']:,}**", "the report"
        )

    # --- the hand-written plan ------------------------------------------------

    def test_plan_cohort_flow_matches_the_data(self):
        for step in self.result["flow"]:
            self.assertStated(self.plan, f"{step['remaining']:,}", "Plan 01")

    def test_plan_states_the_right_cohort_size_and_deaths(self):
        outcome = self.result["outcome"]
        self.assertStated(
            self.plan,
            f"{self.result['n_eligible']:,} patients, of whom {outcome['deaths']:,} died "
            f"and {outcome['alive']} were alive at last contact",
            "Plan 01",
        )

    def test_plan_states_the_right_follow_up(self):
        f = self.result["follow_up"]
        self.assertStated(
            self.plan,
            f"Median follow-up {f['median']:.1f} months "
            f"(IQR {f['q1']:.1f}\u2013{f['q3']:.1f}, maximum {f['max']:.1f})",
            "Plan 01",
        )

    def test_plan_states_the_right_horizon_support(self):
        sixty = next(h for h in self.result["horizons"] if h.months == 60)
        hundred = next(h for h in self.result["horizons"] if h.months == 120)
        self.assertStated(
            self.plan,
            f"At a 60-month horizon: {sixty.deaths_by} deaths by then, with only "
            f"{sixty.censored_before} patients censored before it",
            "Plan 01",
        )
        self.assertStated(
            self.plan,
            f"At a 120-month horizon: {hundred.deaths_by} deaths, with "
            f"{hundred.censored_before} censored before it",
            "Plan 01",
        )

    def test_plan_states_the_right_other_cause_share(self):
        outcome = self.result["outcome"]
        share = 100 * outcome["other_cause_share"]
        self.assertStated(
            self.plan, f"{share:.1f}% of deaths are not from the disease", "Plan 01"
        )
        self.assertStated(
            self.plan,
            f"Of {outcome['deaths_classified']:,} deaths with a recorded cause, "
            f"{outcome['died_of_disease']} are",
            "Plan 01",
        )
        self.assertStated(self.plan, f"and {outcome['died_of_other']} ", "Plan 01")

    def test_plan_states_the_right_acquisition_cohorts(self):
        sizes = list(self.result["acquisition"].values())
        phrase = "of " + ", ".join(str(s) for s in sizes[:-1]) + f" and {sizes[-1]} patients"
        self.assertStated(self.plan, phrase, "Plan 01")

    def test_plan_states_the_right_clinical_index_input_counts(self):
        """The counts that justify D5 are over the whole snapshot, not the cohort."""
        def n(field_name):
            return sum(1 for r in self.build.records if present(r.get(field_name)))

        self.assertStated(self.plan, f"supplied for {n('NPI'):,} patients", "Plan 01")
        self.assertStated(
            self.plan,
            f"tumour grade ({n('GRADE'):,}), tumour size ({n('TUMOR_SIZE'):,}) and "
            f"positive nodes ({n('LYMPH_NODES_EXAMINED_POSITIVE'):,})",
            "Plan 01",
        )

    def test_plan_m1_section_states_the_right_index_result(self):
        npi = self.result["npi"]
        self.assertStated(
            self.plan,
            f"Of {npi['checked']:,} checkable patients in the cohort, "
            f"{npi['agree_with_published']} match the published definition",
            "Plan 01 (M1 results)",
        )
        for convention, count in npi["by_convention"].items():
            self.assertStated(self.plan, f"{count:,}", f"Plan 01 ({convention})")

    def test_plan_m1_section_states_the_right_gate_order_result(self):
        follow = next(
            r for r in self.result["gate_order"]["rows"] if r["rule"] == "positive_follow_up"
        )
        self.assertStated(
            self.plan,
            f"catches {follow['independent']} patient in the whole snapshot, and the "
            f"ordered flow credits it {follow['credited_by_flow']}",
            "Plan 01 (gate order)",
        )

    # --- the README and the cohort brief ---------------------------------------

    def test_readme_states_the_right_cohort_and_outcome(self):
        outcome, follow = self.result["outcome"], self.result["follow_up"]
        self.assertStated(
            self.readme,
            f"{self.result['n_total']:,} METABRIC patients reduce to "
            f"{self.result['n_eligible']:,} eligible, with {outcome['deaths']:,} deaths "
            f"and a median follow-up of {follow['median']:.1f} months",
            "the README",
        )

    def test_readme_states_the_right_horizon_support(self):
        sixty = next(h for h in self.result["horizons"] if h.months == 60)
        self.assertStated(
            self.readme,
            f"that is {sixty.deaths_by} deaths with only {sixty.censored_before} "
            "patients censored beforehand",
            "the README",
        )

    def test_readme_states_the_right_other_cause_share(self):
        share = 100 * self.result["outcome"]["other_cause_share"]
        self.assertStated(
            self.readme, f"{share:.1f}% of classified deaths", "the README"
        )

    def test_readme_states_the_right_clinical_index_result(self):
        npi = self.result["npi"]
        self.assertStated(
            self.readme,
            f"Of {npi['checked']:,} checkable patients in the cohort, "
            f"**0 match the published definition**",
            "the README",
        )
        self.assertStated(
            self.readme, f"{npi['by_convention']['size_tenth']:,} follow a convention",
            "the README",
        )
        self.assertEqual(
            npi["agree_with_published"], 0,
            "the README says 0 match the published definition; the data now disagrees",
        )

    def test_every_page_states_the_right_number_of_required_fields(self):
        """The gate stopped requiring the supplied NPI column in M2 (D12), and two
        hand-written pages went on saying ten for five more milestones. Nothing
        bound that count to the code, so nothing caught it."""
        words = {7: "seven", 9: "nine", 10: "ten", 11: "eleven"}
        fields = len(cohort.REQUIRED_FIELDS)
        covariates = len(cohort.BASELINE_COVARIATES)
        self.assertIn(fields, words, "add the word for this count")
        for name, text in (("the brief", self.brief), ("Plan 01", self.plan),
                           ("Plan 02", _text(PLAN2)), ("the report", self.report)):
            for stale, word in words.items():
                if stale == fields:
                    continue
                self.assertNotIn(
                    f"{word} required fields", text,
                    f"{name} says {word} required fields; the code uses {fields}",
                )
        self.assertStated(
            self.brief,
            f"{words[fields]} required fields (two survival, {words[covariates]} covariates)",
            "the brief",
        )
        self.assertStated(self.plan, f"all {words[fields]} required fields", "Plan 01")
        self.assertStated(self.report, f"And all {words[fields]} required fields", "the report")

    def test_brief_states_the_right_metabric_figures(self):
        outcome, follow = self.result["outcome"], self.result["follow_up"]
        expression = sum(1 for r in self.build.records if r.has_expression)
        self.assertStated(self.brief, f"| Patients with expression | {expression:,} |", "the brief")
        self.assertStated(self.brief, f"| Deaths | {outcome['deaths']:,} |", "the brief")
        self.assertStated(
            self.brief, f"| Median follow-up | {follow['median']:.1f} mo |", "the brief"
        )

    def test_the_zero_follow_up_patient_named_in_the_plan_is_real(self):
        named = set(re.findall(r"MB-\d{4}", self.plan))
        failing = set(self.build.independent["positive_follow_up"])
        self.assertTrue(named, "Plan 01 names no patient")
        self.assertEqual(
            named, failing,
            "Plan 01 names a zero-follow-up patient the data does not agree with",
        )


if __name__ == "__main__":
    unittest.main()
