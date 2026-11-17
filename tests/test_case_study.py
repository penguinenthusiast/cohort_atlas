"""The case study is prose, so every figure in it is read back and checked.

The explorer solved this by stating no number of its own. A written case study
cannot: it is an argument, and an argument needs its numbers in the sentences.
So the other guard applies, the one this project has run since M1 -- the figures
are parsed out of the committed reports and compared with what the page says.
A report that moves and a page that does not fails here.

Three of this project's numbers changed after they were first published, and one
claim was withdrawn entirely. The deliverable is the last place that could still
be carrying any of them.
"""

from __future__ import annotations

import html
import itertools
import re
import unittest
from pathlib import Path

from cohort_atlas import publish

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "metabric"
REPORTS = ROOT / "reports"
BRIEF = ROOT / "docs" / "cohort-brief.md"
PAGE = ROOT / "docs" / "case-study.html"

#: A sentence that mentions validation outside this cohort has to carry one of
#: these, or the page is making a claim the data cannot support.
NEGATIONS = ("no ", "not ", "never", "cannot", "weaker", "within one study")

#: The commands that run on the standard library alone. The README says so and
#: the page prints them without `--extra baseline`, so it is checked.
STDLIB_ONLY = frozenset({"snapshot", "verify", "audit"})


def page_text(path: Path) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", path.read_text(), flags=re.S)
    raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    # Charts are set with a typographic minus; the reports use a hyphen.
    raw = raw.replace("−", "-")
    raw = re.sub(r"\s+", " ", raw)
    return re.sub(r"\s+([,.;:)])", r"\1", raw)


def unqualified_external_claims(text: str) -> list[str]:
    """Sentences claiming validation beyond this cohort without denying it."""
    claims = []
    for sentence in re.split(r"(?<=[.!?]) ", text):
        low = sentence.lower()
        if not any(phrase in low for phrase in
                   ("external validation", "externally validated", "independent cohort")):
            continue
        if not any(negation in low for negation in NEGATIONS):
            claims.append(sentence.strip())
    return claims


@unittest.skipUnless(PAGE.exists(), "the case study has not been written")
class TestCaseStudyFigures(unittest.TestCase):
    """Every figure the page states, against a fresh parse of the reports."""

    @classmethod
    def setUpClass(cls):
        cls.page = page_text(PAGE)
        cls.figures = publish.case_figures(REPORTS, BRIEF)

    def assertStated(self, phrase: str, what: str):
        if re.sub(r"\s+", " ", phrase) not in self.page:
            self.fail(
                f"the case study no longer states {what}: {phrase!r}. "
                "The reports moved and the page did not."
            )

    def test_the_candidate_cohorts_are_the_ones_the_brief_compared(self):
        c = self.figures["candidates"]
        self.assertStated(
            f"It has {c['with_expression']['luad']:,} patients with expression and "
            f"{c['deaths']['luad']:,} deaths, at a median follow-up of "
            f"{c['median_follow_up']['luad']} months.",
            "TCGA LUAD's figures",
        )
        self.assertStated(
            f"METABRIC has {c['with_expression']['metabric']:,} with expression, "
            f"{c['deaths']['metabric']:,} deaths and a median follow-up of "
            f"{c['median_follow_up']['metabric']} months.",
            "METABRIC's figures",
        )
        for value in (c["with_expression"]["metabric"], c["deaths"]["metabric"],
                      c["with_expression"]["luad"], c["deaths"]["luad"]):
            self.assertStated(f"{value:,}", "a bar label in the candidates chart")

    def test_the_cohort_flow_is_the_audited_one(self):
        c = self.figures["cohort"]
        self.assertStated(
            f"take {c['snapshot']:,} METABRIC patients down to the {c['eligible']:,} "
            "of the analysis cohort",
            "the eligibility flow",
        )
        self.assertStated(
            f"A further {c['unscorable']} of those cannot be scored", "the unscorable count"
        )
        self.assertStated(
            f"the model cohort of {c['patients']:,} patients and {c['deaths']:,} deaths",
            "the model cohort",
        )
        self.assertStated(
            f"a median follow-up of {c['median_follow_up']} months and "
            f"{c['deaths_by_horizon']} deaths by the {self.figures['horizon']}-month horizon",
            "follow-up and support at the horizon",
        )
        self.assertStated(
            f"{c['unscorable_worst_site']} of them come from acquisition cohort "
            f"{c['unscorable_worst_site_id']}",
            "where the unscorable patients sit",
        )

    def test_the_other_cause_share_is_the_audited_one(self):
        o = self.figures["other_cause"]
        self.assertStated(
            f"{o['share']}% of the {o['classified']:,} classified deaths in the analysis cohort "
            f"are from other causes — {o['n']} of them",
            "the other-cause share",
        )

    def test_the_index_disagreement_is_the_audited_one(self):
        i = self.figures["index"]
        self.assertStated(
            f"Of {i['checked']:,} checkable patients, {i['agree']} match the published "
            f"definition. {i['size_tenth']:,} follow a convention whose size coefficient is "
            f"one tenth of the published one, and {i['unexplained']} fit no convention tested.",
            "the index check",
        )
        self.assertEqual(
            i["agree"], 0,
            "the case study says none match the published index; the data now disagrees",
        )

    def test_every_baseline_cell_is_stated_with_its_interval(self):
        """All four cells, so an increment clearing one bar cannot be read as all."""
        for key, cell in self.figures["bars"].items():
            for which in ("A", "B"):
                self.assertStated(cell[which]["text"], f"the {key} bar for Baseline {which}")
        primary = self.figures["bars"]["60-Uno's C"]
        self.assertStated(
            f"the index alone is the harder bar at {primary['A']['text']}, against "
            f"{primary['B']['text']} for the fuller model",
            "which baseline is harder at the primary cell",
        )
        self.assertEqual(primary["harder"], self.figures["baseline"]["which"])

    def test_the_increment_is_stated_once_with_its_interval(self):
        increment = self.figures["increment"]
        baseline = self.figures["baseline"]
        self.assertStated(
            f"changes Uno's C by {increment['text']} at {self.figures['horizon']} months: "
            f"{baseline['arm_score']} against the index's {baseline['score']}",
            "the increment",
        )
        self.assertTrue(increment["spans_zero"])
        self.assertStated("The interval contains zero.", "that the interval contains zero")
        # The headline sentence is the most-read figure on the page, so it is
        # bound too -- and in the pre-registered wording, which says "changes"
        # rather than "adds" because the interval contains zero.
        self.assertStated(
            f"changes concordance by {increment['point']}, and the interval contains zero",
            "the headline",
        )
        self.assertNotIn(
            f"adds {increment['point']} of concordance", self.page,
            "the headline reads as a finding; the pre-registration says 'changes'",
        )

    def test_the_declared_secondary_is_stated_with_the_primary_beside_it(self):
        """D50. The secondary was declared in M1 so the two would travel together."""
        secondary = self.figures["secondary"]
        self.assertIsNotNone(
            secondary, "the secondary has been run; the case study must state it"
        )
        self.assertStated(secondary["increment"]["text"], "the secondary's increment")
        self.assertStated(
            self.figures["increment"]["text"],
            "the primary's increment, which must appear wherever the secondary does",
        )
        self.assertFalse(
            secondary["increment"]["spans_zero"],
            "this test's wording assumes the secondary excluded zero; it no longer does",
        )

    def test_the_secondary_is_not_presented_as_the_answer(self):
        """D51, fixed before either number existed. The headline does not move."""
        secondary = self.figures["secondary"]
        point = secondary["increment"]["point"]
        self.assertNotIn(
            f"changes concordance by {point}", self.page,
            "the headline sentence now quotes the secondary endpoint",
        )
        self.assertStated(
            "The headline does not become the better number. That was decided before "
            "anyone knew which number was better.",
            "that the headline did not move",
        )

    def test_the_censoring_assumption_travels_with_the_secondary(self):
        """D42 as amended: including that it sits inside the metric weights."""
        self.assertStated("cannot be tested in this data",
                          "that the secondary's assumption is untestable")
        self.assertStated("inverse probability of remaining uncensored",
                          "that the assumption is inside the metric weights")

    def test_the_other_cause_control_is_not_quietly_omitted(self):
        """The control is the unflattering half of M5 and the page states it."""
        secondary = self.figures["secondary"]
        self.assertIsNotNone(secondary["control"], "the control has been run")
        self.assertStated(secondary["control"]["text"], "the other-cause control")

    def test_the_dilution_is_stated_at_the_horizon_not_only_over_all_follow_up(self):
        """M5 measured that the 43.2% figure is not the share at the horizon."""
        dilution = self.figures["secondary"]["dilution"]
        at_horizon = dilution["By 60 months"]["share"]
        all_follow_up = dilution["All follow-up"]["share"]
        self.assertStated(f"{at_horizon}%", "the other-cause share at the horizon")
        self.assertStated(f"{all_follow_up}%", "the model cohort's share over all follow-up")

    def test_the_noise_floor_is_stated_and_the_first_run_is_not_hidden(self):
        m = self.figures["molecular"]
        self.assertStated(f"{m['noise_floor']} of concordance is the floor", "the noise floor")
        self.assertStated(f"-{m['first_run_noise_floor']}", "the first run's floor")
        self.assertStated("would be fitting the control", "why no tolerance was declared")

    def test_the_gene_list_is_never_stated_without_its_stability(self):
        m = self.figures["molecular"]
        self.assertStated(
            f"Arm 1 keeps {m['kept_per_fold']} genes per fold, the fold-level lists overlap "
            f"at a Jaccard of {m['jaccard']}, and {m['always_chosen']} genes were chosen "
            "in every fold",
            "selection stability",
        )
        self.assertStated(f"{m['genes']:,} genes", "the gene count")

    def test_every_held_out_site_is_stated_with_its_interval(self):
        per_site = self.figures["per_site"]
        for site in per_site["sites"]:
            point = f"+{site['point']:.3f}" if site["point"] >= 0 else f"{site['point']:.3f}"
            self.assertStated(
                f"site {site['site']} · {site['held_out']}", f"site {site['site']}'s size"
            )
            self.assertStated(
                f"{point} ({site['low']:.3f} to {site['high']:.3f})",
                f"site {site['site']}'s increment",
            )
        self.assertStated(
            f"+{per_site['low']:.3f} to +{per_site['high']:.3f}", "the range across sites"
        )

    def test_no_pooled_average_of_the_sites_is_offered(self):
        """A mean would let the site where the method fails hide behind four."""
        self.assertStated("Five numbers, never one.", "the refusal to pool")
        self.assertNotIn("mean increment across sites", self.page)
        self.assertNotIn("average increment", self.page)

    def test_the_degenerate_split_is_named_not_quietly_dropped(self):
        self.assertStated(
            str(self.figures["per_site"]["degenerate_weight"]), "the degenerate split's weight"
        )
        self.assertStated("no genes at all", "that one split selected nothing")

    def test_the_site_spread_and_the_batch_structure_are_stated(self):
        per_site = self.figures["per_site"]
        self.assertStated(
            f"death rates run from {per_site['death_rate_low']}% to "
            f"{per_site['death_rate_high']}% and median follow-up from "
            f"{per_site['follow_up_low']} to {per_site['follow_up_high']} months",
            "how far the sites differ",
        )
        e = self.figures["expression"]
        self.assertStated(f"{e['most_site_linked']}% of its variance between sites",
                          "the most site-linked component")
        self.assertStated(f"{e['index_overlap']}% of the variation in the rebuilt clinical index",
                          "the overlap with the index")


@unittest.skipUnless(PAGE.exists(), "the case study has not been written")
class TestCaseStudyClaims(unittest.TestCase):
    """What the page is not allowed to say, however well the figures check out."""

    @classmethod
    def setUpClass(cls):
        cls.page = page_text(PAGE)
        cls.raw = PAGE.read_text()

    def test_it_does_not_claim_external_validation(self):
        self.assertEqual(
            unqualified_external_claims(self.page), [],
            "the case study claims validation beyond this cohort",
        )
        self.assertIn("does not claim external validation", self.page)

    def test_a_case_study_claiming_external_validation_fails(self):
        """The guard above, shown to fire. A check nobody has seen fail is a guess."""
        for claim in (
            "This increment is externally validated in an independent cohort.",
            "External validation confirms the result.",
            "The finding was reproduced in an independent cohort of 900 patients.",
        ):
            self.assertTrue(
                unqualified_external_claims(claim),
                f"the external-validation guard let this through: {claim!r}",
            )

    def test_it_claims_no_risk_score_for_an_individual(self):
        self.assertIn("No individual risk score", self.page)
        self.assertIn("not a validated prognostic tool", self.page)
        for forbidden in ("risk score for a patient", "predicts your", "personalised risk"):
            self.assertNotIn(forbidden, self.page.lower())

    def test_the_withdrawn_finding_is_named_and_explained(self):
        """The existing guard, extended to the deliverable."""
        self.assertNotIn("Both arms are clearly worse at ten-year", self.page)
        self.assertNotIn("clearly worse for both arms", self.page)
        self.assertIn("reused that same array to score the 120-month Brier", self.page)
        self.assertIn("is withdrawn", self.page)

    def _ledger(self) -> str:
        """The list itself. The first </ol> in the document belongs to the nav."""
        start = self.raw.index('<ol class="ledger')
        return self.raw[start:self.raw.index("</ol>", start)]

    def test_where_i_was_wrong_is_not_trimmed(self):
        """D39: all six, including the guard that let a withdrawn claim survive."""
        ledger = self._ledger()
        self.assertEqual(
            len(re.findall(r"<li[ >]", ledger)), 6, "the ledger has been shortened"
        )
        for subject in (
            "failed",                       # the negative control
            "outside the inner loop",       # the leak that cost accuracy
            "120-month Brier",              # the withdrawn finding
            "bound to concordance figures only",  # the half-bound prose guard
            "required the supplied",        # the incoherent eligibility gate
            "never built",                  # the unbuilt exploratory checks
        ):
            self.assertIn(subject, ledger, f"the ledger no longer covers {subject!r}")

    def test_it_says_which_check_caught_each_mistake(self):
        ledger = self._ledger()
        self.assertEqual(ledger.count('class="caught"'), 6)

    def test_the_summary_of_what_caught_them_matches_the_list(self):
        """It first claimed all six were caught by a committed check. Two were.
        Each item now declares which, and the sentence is counted against them."""
        words = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5, "Six": 6}
        ledger = self._ledger()
        found = re.findall(r'data-caught="([a-z-]+)"', ledger)
        self.assertEqual(len(found), 6, "every item declares what caught it")
        self.assertEqual(set(found), {"check", "later-step", "reading"})

        page, claimed = page_text(PAGE), {}
        for kind, pattern in (
            ("check", r"(\w+) of the six were caught by a check"),
            ("later-step", r"(\w+) were caught by a later step"),
            ("reading", r"(\w+) were caught by reading"),
        ):
            match = re.search(pattern, page)
            self.assertIsNotNone(match, f"the page no longer counts the {kind} ones")
            claimed[kind] = words[match.group(1)]

        for kind, count in claimed.items():
            self.assertEqual(
                found.count(kind), count,
                f"the page says {count} were caught by {kind}; the list has "
                f"{found.count(kind)}",
            )
        self.assertEqual(sum(claimed.values()), 6)

    def test_it_does_not_claim_every_mistake_was_caught_by_a_check(self):
        claim = "Each one was found by a check this project had already committed to running"
        if claim in page_text(PAGE):
            self.fail("three of the six were not, and the page used to say otherwise")


@unittest.skipUnless(PAGE.exists() and DATA.exists(), "needs the page and the snapshot")
class TestTheRefusalRateIsRecomputed(unittest.TestCase):
    """The page quotes how often the explorer declines. It is measured, not quoted."""

    def test_the_stated_refusal_share_matches_the_cohort(self):
        import numpy as np

        from cohort_atlas import baseline, cohort, snapshot
        from cohort_atlas.transport import MIN_EVENTS

        files = snapshot.load_all(DATA)
        records = cohort.model_cohort(cohort.build(
            files["patient-clinical"], files["sample-clinical"],
            files["samples"], files["mrna-sample-ids"],
        ))
        frame = baseline.frame(records)
        times = frame["duration"].to_numpy()
        events = frame["event"].to_numpy().astype(bool)

        def value(record, key):
            v = record.get(key)
            return v if v not in (None, "", "NA") else "unknown"

        filters = {
            "grade": [value(r, "GRADE") for r in records],
            "nodes": ["neg" if float(value(r, "LYMPH_NODES_EXAMINED_POSITIVE") or 0) == 0
                      else "pos" for r in records],
            "er": [value(r, "ER_IHC") for r in records],
            "chemo": [value(r, "CHEMOTHERAPY") for r in records],
            "site": [r.acquisition_cohort for r in records],
        }
        total = declined = 0
        for keys in itertools.combinations(filters, 3):
            for combo in itertools.product(*[sorted(set(filters[k])) for k in keys]):
                mask = np.ones(len(records), dtype=bool)
                for key, want in zip(keys, combo):
                    mask &= np.array([x == want for x in filters[key]])
                total += 1
                if int(((times <= 60) & events & mask).sum()) < MIN_EVENTS:
                    declined += 1

        share = round(100 * declined / total)
        page = page_text(PAGE)
        self.assertIn(
            f"fewer than {MIN_EVENTS} deaths by the horizon, which is {share}% of the "
            "three-filter combinations",
            page,
            "the case study's refusal rate is stale",
        )


@unittest.skipUnless(PAGE.exists(), "the case study has not been written")
class TestTheCaseStudyIsAStaticPage(unittest.TestCase):
    """It opens from disk, it degrades without JavaScript, and nothing animates
    the measurement it reports."""

    @classmethod
    def setUpClass(cls):
        cls.raw = PAGE.read_text()

    def test_it_reads_the_explorer_payload_rather_than_typing_the_scene(self):
        self.assertIn('<script src="explorer/cohort-data.js">', self.raw)
        self.assertIn("window.COHORT_ATLAS", self.raw)
        for cap in ("cap0", "cap1", "cap2"):
            self.assertRegex(
                self.raw, rf'id="{cap}"></p>',
                f"{cap} carries text of its own; the scene's counts come from the bundle",
            )

    def test_no_reveal_can_hide_content_when_javascript_does_not_run(self):
        self.assertIn(".js .rise {", self.raw)
        self.assertNotRegex(self.raw, r"(?<!\.js )\.rise \{ opacity: 0")

    def test_the_increment_plate_carries_no_transition(self):
        plate = self.raw[self.raw.index(".plate {"):self.raw.index(".ledger {")]
        self.assertNotIn("transition", plate)
        self.assertNotIn("animation", plate)

    def test_reduced_motion_is_honoured(self):
        self.assertIn("prefers-reduced-motion", self.raw)

    def test_it_links_to_the_explorer(self):
        self.assertIn('href="explorer/index.html"', self.raw)

    def test_every_command_it_prints_can_actually_run(self):
        """`publish` imports the baseline, which imports lifelines, so the command
        as first printed here could not have run. And the block skipped `profile`,
        whose report two of this page's figures come from."""
        from cohort_atlas import cli

        block = self.raw[self.raw.index("<pre><code>"):self.raw.index("</code></pre>")]
        lines = [line.strip() for line in block.splitlines() if "cohort_atlas.cli" in line]
        self.assertGreaterEqual(len(lines), 7)

        known = set(re.findall(r'sub\.add_parser\("(\w+)"', Path(cli.__file__).read_text()))
        for line in lines:
            command = line.rsplit(" ", 1)[1]
            self.assertIn(command, known, f"{command!r} is not a cohort-atlas command")
            if command in STDLIB_ONLY:
                self.assertNotIn("--extra", line, f"{command} needs no extras")
            else:
                self.assertIn("--extra baseline", line,
                              f"{command} cannot run without the baseline extras")

        named = [line.rsplit(" ", 1)[1] for line in lines]
        self.assertIn("profile", named, "the page cites reports/expression-profile.md")
        self.assertEqual(named[-1], "publish", "the payload is built last")

    def test_the_commands_that_claim_no_dependencies_really_have_none(self):
        """Checked through the import graph, not by the comment above them."""
        package = Path(publish.__file__).parent
        third_party = re.compile(
            r"^\s*(?:import|from) (numpy|pandas|lifelines|sklearn|scipy)", re.M
        )
        for command in STDLIB_ONLY:
            seen, queue = set(), [command]
            while queue:
                name = queue.pop()
                if name in seen or not (package / f"{name}.py").exists():
                    continue
                seen.add(name)
                source = (package / f"{name}.py").read_text()
                self.assertIsNone(
                    third_party.search(source),
                    f"`cohort-atlas {command}` reaches {name}.py, which needs the stack",
                )
                queue += re.findall(r"^from \.(\w+) import", source, re.M)

    def test_it_needs_no_framework_and_no_build_step(self):
        """D40. One page, plain HTML, and only the generated payload beside it."""
        sources = re.findall(r'<script src="([^"]+)"', self.raw)
        self.assertEqual(sources, ["explorer/cohort-data.js"])
        self.assertNotIn("cdn.", self.raw)


if __name__ == "__main__":
    unittest.main()
