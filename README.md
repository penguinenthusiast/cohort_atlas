# Cohort Atlas

Cohort Atlas asks one question about one cohort: **does gene expression add
prognostic information beyond a published clinical index?**

> **What Cohort Atlas will promise.** It reports whether expression adds
> prognostic information beyond a published clinical index, for one cohort, one
> endpoint and one horizon fixed before fitting. It reports the increment as a
> difference with an interval, never as two scores side by side. It reports how
> often a selected gene list reappears under resampling. It does not score an
> individual patient, and it declines any cohort filter that leaves too few
> events to estimate the difference.

**Start here: [the case study](docs/case-study.html)** covers the whole project in
about ten minutes, including where the work went wrong. Then
[the cohort explorer](docs/explorer/index.html) lets you define a cohort and read
its outcomes; it is one static page that opens from disk, and it declines any
cohort with too few deaths to answer.

Each build step has an HTML plan approved before any code was written:
[01 cohort brief and outcome audit](docs/plans/plan-01-cohort-audit.html),
[02 the clinical baseline](docs/plans/plan-02-clinical-baseline.html),
[03 the molecular increment](docs/plans/plan-03-molecular-increment.html),
[04 does it travel?](docs/plans/plan-04-transport.html),
[05 the explorer and the case study](docs/plans/plan-05-explorer.html). The
scope is in the [cohort brief](docs/cohort-brief.md) and what the modelling
milestones were allowed to do is fixed in the
[pre-registration](docs/pre-registration.md), committed before any model
existed, with every later deviation dated in it rather than edited away.

The cohort is METABRIC, chosen over TCGA LUAD on the quantity that bounds this
project — observed deaths. There is no language model and no agent anywhere in
Cohort Atlas; the learning is statistical, and milestone 1 fits nothing at all.

## Run it

From the Cohort Atlas folder, with Python 3.12. There are no dependencies: the
audit is standard library only, and nothing here needs an account, an API key or
any spending.

```sh
uv run --python 3.12 python -m cohort_atlas.cli snapshot
```

```sh
uv run --python 3.12 python -m cohort_atlas.cli audit
```

```sh
uv run --python 3.12 --extra baseline python -m cohort_atlas.cli baseline
```

```sh
uv run --python 3.12 --extra baseline python -m cohort_atlas.cli expression
```

```sh
uv run --python 3.12 --extra baseline python -m cohort_atlas.cli increment
```

```sh
uv run --python 3.12 --extra baseline python -m unittest discover -s tests
```

The first command freezes the cBioPortal responses into `data/metabric/` with a
manifest and a SHA-256 per file. It downloads about 14 MB and **no expression
values at all**: milestone 1 needs to know which patients have expression, not
what it says, so membership comes from a sample list instead of a matrix.

The second applies the eligibility rules and writes
[the cohort audit](reports/cohort-audit.md). The third fits the clinical
baselines and writes [the baseline report](reports/clinical-baseline.md); it is
the only command that needs dependencies, and `lifelines` is the only one.
Rerunning any of them on the same snapshot produces byte-identical output.
`cohort-atlas verify` recomputes every checksum; a changed byte upstream stops
the audit instead of quietly changing a result.

## What milestone 1 found

**The cohort.** 2,509 METABRIC patients reduce to 1,874 eligible, with 1,089
deaths and a median follow-up of 114.8 months. At the pre-registered 60-month
horizon that is 407 deaths with only 58 patients censored beforehand, so the
primary estimate rests on observation rather than extrapolation.

**Most deaths are not from the disease.** 43.2% of classified deaths in the
cohort are other-cause. A signature of tumour biology is partly being scored
against deaths it has no reason to predict, so the overall-survival increment
will be a conservative lower bound. Disease-specific survival is declared as the
secondary endpoint now, before any result exists.

(Both halves of that paragraph needed qualifying later. The share is the eligible
cohort over all follow-up; at the horizon the primary is actually scored at it is
**20.9%**, against 41.9% over all follow-up in the model cohort, because
other-cause deaths arrive late. And "conservative lower bound" assumes those deaths
are only noise for a tumour signature — which milestone 5's control contradicts.
Both are below, under the declared secondary.)

**The supplied clinical index is not the index it is named after.** Decision D5
rebuilt the Nottingham Prognostic Index from tumour grade, size and positive
nodes, and compared it with the `NPI` column. Of 1,793 checkable patients in the
cohort, **0 match the published definition**. 1,790 follow a convention whose
size coefficient is one tenth of the published one, which leaves tumour size
contributing a span of about 0.36 against the 2-to-6 span of grade and node
stage — so the column is effectively grade plus node stage. Across the full
snapshot the column mixes in two further conventions, including one that omits
grade entirely. The baseline is therefore built from the rebuilt index.

**A gate order hid a rule.** The follow-up rule appears to drop nobody. It drops
nobody because the one patient in the snapshot with zero follow-up is removed
first by the covariate gate. Run the gates in the other order and the same data
tells a different story, so every rule is also evaluated against the full
snapshot on its own, and the audit reports both numbers.

## What milestone 2 found

**There is no single stronger baseline.** The plan said to report the molecular
increment against whichever clinical baseline is stronger. Which one that is
depends on the horizon and the metric:

| | Index alone | Index + age + treatment |
| --- | --- | --- |
| Uno's C at 60 months | **0.699 (95% CI 0.676 to 0.723)** | 0.669 (95% CI 0.643 to 0.696) |
| Uno's C at 120 months | 0.645 (95% CI 0.626 to 0.665) | **0.662 (95% CI 0.643 to 0.683)** |

The index alone wins at five years; adding age and treatment wins at ten, and
also gives the lower Brier score at both. Naming one winner would have been a
presentational choice, so the report gives the bar per horizon and per metric,
with the harder one named in each row. The index alone at 0.699 is
the number M3 has to beat at the pre-registered primary.

The pattern reads against the other-cause finding above. Age predicts death from
anything, which matters more as follow-up lengthens; the index predicts death
from this disease, which dominates early.

**Proportional hazards is violated** for the index in both baselines. The
response was fixed in [the pre-registration](docs/pre-registration.md) before any
of it was computed: report it, keep the pre-registered fixed-horizon analysis, do
not switch metric. A question about survival at a named time point does not need
a constant hazard ratio. The value of deciding in advance is exactly that the
decision was not made while looking at the p-values.

**One coefficient is a trap.** Chemotherapy carries a *higher* hazard. That is
confounding by indication — sicker patients receive it — not evidence that
chemotherapy shortens life. The treatment flags are covariates for adjustment and
are not interpretable as treatment effects, and the report says so where the
number appears.

## The answer

**Adding expression to the clinical index changes Uno's C by
0.013 (95% CI -0.002 to 0.027) at the pre-registered 60-month horizon.
The interval contains zero.**

That is larger than the pipeline's own noise floor of 0.004, so it is not purely
machinery — but on this cohort, at this horizon, expression cannot be told apart
from adding nothing. The pre-registration committed to publishing that as readily
as a positive result, which is the only reason the commitment was worth making.

| Horizon and metric | Screened Cox (300 genes/fold) | All 19,850 genes |
| --- | --- | --- |
| 60 months · Uno's C | **0.013 (95% CI -0.002 to 0.027)** | -0.003 (95% CI -0.006 to 0.000) |
| 120 months · Uno's C | 0.008 (95% CI -0.011 to 0.029) | -0.019 (95% CI -0.040 to 0.002) |
| 120 months · Brier | -0.006 (95% CI -0.013 to 0.001) | -0.016 (95% CI -0.022 to -0.009) |

Three things sharpen it. **Using every gene adds nothing**, so the screen was not
discarding signal — the objection that would otherwise have had no answer.
**At ten years the two arms differ**: Arm 2's Brier score is worse by -0.016 (95% CI -0.022 to -0.009),
an interval excluding zero, while Arm 1 at -0.006 (95% CI -0.013 to 0.001) is not distinguishable from the
baseline. (An earlier version of this README said both arms were clearly worse
there. That was an artefact of scoring the 120-month Brier with 60-month
probabilities, found while building M4 and recorded in
[the pre-registration](docs/pre-registration.md).) And the
**gene lists are middling** — 92 of 300 genes common to all five folds in one arm,
4 in the other — so where dozens tie, the count is reported rather than an invented
top ten.

## Does it travel?

Milestone 4 asks whether the increment survives being moved. Each of the five
collection sites is held out whole, and every learned step — the scaling, the
screen, the penalty, the combiner and the clinical baseline — is refitted on the
other four. A result that only holds where it was fitted is not a finding.

**It travels, in sign and in size.** At the pre-registered cell, Arm 1's
increment is positive on every held-out site:

| Held-out site | Patients | Increment, Uno's C at 60 months |
| --- | ---: | --- |
| 1 | 461 | 0.020 (95% CI -0.007 to 0.049) |
| 2 | 282 | 0.020 (95% CI -0.016 to 0.056) |
| 3 | 674 | 0.016 (95% CI -0.009 to 0.042) |
| 4 | 220 | 0.026 (95% CI -0.031 to 0.088) |
| 5 | 156 | 0.010 (95% CI -0.041 to 0.064) |

The range is **+0.010 to +0.026**, with the random-fold estimate of
0.013 (95% CI -0.002 to 0.027) sitting inside it. **Every one of those five
intervals contains zero**, so this is agreement in sign across sites rather than
five significant results: the same small difference, neither confirmed nor
refuted by moving it.

**There is no average here, by design.** A pooled mean would let a site where
the method fails hide behind four where it does not, and that site is the most
useful thing this test can find. A test refuses any row that pools the five, so
a tidier headline cannot be added later.

**Arm 2 does not travel**: −0.012 to +0.007 across the same five splits. At one
of them the all-genes model selected no genes at all and fell back to the
clinical term alone. That row is kept and labelled rather than dropped, because
a method that sometimes selects nothing is a finding about the method.

**Ranking is not probability, and the probabilities are worse.** Nothing is
recalibrated — adjusting on the held-out site would use the outcomes being
predicted — and for the screened-Cox arm the mean absolute gap between predicted
and observed survival runs from 0.042 to 0.102 across the five sites. The error
is structured rather than random: at every site the model is optimistic about
its own highest-risk patients — more of them died than it predicted, by +0.074
to +0.261 in the top-risk bin. (It is not the worst-calibrated bin everywhere;
at one site a middle bin is further out. The direction at the top is what holds
across all five.) It ranks better than it quantifies.

**One thing this constrains in the control below.** Milestone 5's control says
the secondary's gain cannot be attributed to tumour biology alone, and leaves
age, frailty and site structure as live explanations. Site structure is the one
this milestone bears on: a model trained on four sites and scored on a fifth it
never saw cannot be reading a batch signature peculiar to that fifth site, and
it still comes out positive at all five. That weakens the site-artefact
explanation without touching age or frailty — weakly, since every interval here
contains zero, and not at all for a handling signature shared by all five sites,
which would pass this test untouched.

**This is not external validation, and the project never claims it.** Holding
out a site within one study is weaker evidence than an independent cohort, and
these sites differ in case mix as well as in handling — death rates run from 43%
to 69% and median follow-up from 93 to 184 months — so a gap between sites
cannot be attributed to the laboratory rather than to the patients.
[The report](reports/transport.md) gives all five numbers and never one.

## The declared secondary, and the control that complicates it

Milestone 1 declared disease-specific survival as a secondary endpoint **so that a
disappointing primary could not later be replaced by a better-looking secondary**.
The primary disappointed. Milestone 5 ran the secondary anyway, on the same
patients, the same committed folds and the same horizon, with the rule for what
happens if it wins written down before it was fitted.

**It wins.** Counting only deaths from the disease, and censoring the rest, adding
expression changes Uno's C by **0.032 (95% CI 0.017 to 0.048)** at 60 months —
an interval that excludes zero, against this endpoint's own re-measured noise
floor of 0.008.

**The headline does not move.** It is still the overall-survival result above.
That was decided in writing before either number existed, and the reason is that
the primary is fully observed and hides no modelling choice, while the secondary
rests on an assumption that cannot be tested here: that a patient censored at
their death from another cause carried the same risk of dying from the disease as
comparable patients who stayed under observation. The patients it removes were a
median 70.5 years old at diagnosis against 61.1 for those who died of the disease,
so that assumption is doubtful rather than safe — and it sits inside the metric
weights as well as beside them, because Uno's C and the Brier score are weighted by
the inverse probability of remaining uncensored and that distribution now contains
every other-cause death.

**And a control declared in advance says the gain is not only tumour biology.**
The same pipeline was run with the event set to death from *another* cause. A
tumour signature has no reason to predict those, so the increment should have sat
near the floor. Measured against the clinical predictor the arm actually carries,
it is **0.119 (95% CI 0.064 to 0.171)** of concordance at ten years, against a
floor of -0.016 (95% CI -0.080 to 0.048) measured the same way — and against
**0.024 (95% CI 0.010 to 0.037)** for death from the disease at the same horizon.
Expression predicts the deaths it has no business predicting, and by more.

That does not erase the secondary, and the comparison is not symmetric: the
clinical index is close to chance for other-cause death, so expression has far
more room to improve on it there. What it does mean is that the increment on the
secondary **cannot be attributed to tumour biology alone** — age, frailty and the
site structure the expression profile already measured are all live explanations,
and this cohort cannot separate them. The dilution account this project told from
M1 onward does not survive in the form it was told.

**What the same tables already say about age.** The molecular arm carries the
clinical index and the expression score and nothing else — no age, no treatment
flags. On disease-specific survival it still beats the age-aware baseline at both
horizons: **0.761 against 0.729** at five years and **0.712 against 0.689** at
ten, where that baseline is the index *plus* age *plus* the treatment flags. On
other-cause death the same arm falls far behind the same baseline: **0.631
against 0.790**, and **0.623 against 0.773** at ten years. So expression without
age outperforms the index with age at predicting death from this disease, and
loses heavily to it at predicting death from anything else. That is evidence
against the simplest reading of the control — that what expression carries is
just age. It is not a test of it — the arm and the baseline differ in more than
age, and on the other-cause endpoint the arm is read against a bar it does not
carry.

**Milestone 6 ran the test, and age was the control's explanation.** A third arm
puts the same molecular score on top of Baseline B — the index *plus* age *plus*
the treatment flags — so that one model finally contains age and expression
together. It is scored against Baseline B, which it nests: set its molecular
coefficient to zero and it is that baseline rescaled, so any difference can only
be the expression term.

On disease-specific survival the increment **survives adjustment for age and the
recorded treatment flags**: **0.034 (95% CI 0.022 to 0.045)** at 60 months,
against a floor of 0.002 measured the same way. On other-cause death the same arm
adds **-0.002 (95% CI -0.005 to 0.002)** — its floor exactly. **The control's
signal does not survive the adjustment; the secondary's does.**

So what M5's control was reading was age. A second measurement shows the
mechanism: the score fitted on other-cause death tracks age at Spearman **+0.476**,
and the one fitted on disease death tracks it at **-0.094**. The gene screen ranks
genes one at a time against whatever endpoint it is given, so pointed at a cause of
death that age predicts, it builds an age proxy — and Baseline B already contained
age.

**The attribution narrows rather than widening.** What expression adds on disease
death is not explained by age or by recorded treatment. Frailty beyond age and a
handling signature shared across all five sites remain live, and this cohort still
cannot separate them: the snapshot has no comorbidity or frailty field at all, and
a signature common to every site passes M4's held-out-site test untouched. **The
adjustment is for age and treatment, not for frailty.** The wording of this
paragraph was fixed for all four possible outcomes in
[Plan 07](docs/plans/plan-07-age-adjustment.html) before the arm was fitted, and a
test reads the two deciding cells and fails if the page states the wrong one.

On the primary endpoint the two readings disagree and the cell is left unresolved,
which the plan also decided in advance: against Baseline B the arm adds 0.014
(95% CI 0.007 to 0.021), but Baseline B is 0.030 *weaker* than Baseline A in
exactly that cell, and against Baseline A the same arm gives -0.016
(95% CI -0.043 to 0.011). A difference that appears against the weaker bar and
vanishes against the harder one cannot be separated from the gap between the bars.
**The headline does not move**, and [the report](reports/age-adjusted-increment.md)
gives both readings with a floor measured each way.

The prediction that surfaced it was recorded before the fit: if the gap between
the two endpoints were simply the other-cause deaths being removed, it should widen
as those deaths accumulate. It does not — +0.019 at five years, +0.016 at ten.
Reporting that half-failed prediction as a success would have cost the finding.
Both endpoints and the control are in
[the secondary's report](reports/disease-specific-survival.md), which never states
one of them without the other.

## The first run failed its own negative control

The pre-registered run reported −0.013 and looked publishable. Its control —
expression replaced by random numbers, where the increment should be about zero —
came back at **−0.058**: the pipeline scored far *below* the clinical baseline on
noise. It was losing signal, not inventing it, and the report's own prose had
anticipated only the inventing case.

Three causes, chased from −0.058 to −0.036 to −0.004. The clinical index sat among
the genes under one shared penalty and was shrunk with them. The univariate screen
ran outside the inner loop, so the molecular score the combiner trained on was
optimistic and the combiner over-weighted it. Arm 2's penalty grid never converged
and kept 85% of the genes.

The second cause is the one worth dwelling on: **it passed every leakage test,
correctly.** Nothing reached the outer test fold, so the headline was never
inflated — the damage was to a score used *inside* training. A leak that makes the
result worse sets off none of the usual alarms, and nothing but the control would
have found it.

No pass/fail tolerance is declared for the control. The floor is stated as a number
and every difference read against it, because declaring a threshold with the value
already visible would be fitting the control rather than reading it. The original
run is kept verbatim in [molecular-increment-v1.md](reports/molecular-increment-v1.md)
and the iteration is recorded in [the pre-registration](docs/pre-registration.md).

## A disclosed deviation

Uno's C and the time-dependent Brier score are implemented in
[`survival.py`](src/cohort_atlas/survival.py) rather than imported from
`scikit-survival`, which cannot be installed here: every version of it depends on
`ecos`, which publishes no usable wheel for this platform, and building from
source fails against the installed SDK. **The pre-registered metrics are
unchanged; only their source is**, and it is recorded as a dated deviation.

Because writing your own statistics is where silent errors live, the validation
is the point: Uno's C must equal Harrell's C exactly when nobody is censored,
since every weight is then 1, and it does — checked against lifelines across
several datasets and a ties case, alongside hand-computed Kaplan–Meier and Brier
cases.

## Tests

```sh
uv run --python 3.12 python -m unittest discover -s tests
```

The ones worth reading are the tests that must **fail**. A patient with two
expression samples stops the join; a status outside the declared vocabulary and
a death with no time both raise rather than defaulting to censored; a horizon
past the last observed event or below the declared minimum number of events gets
no metric; a single changed byte fails the manifest.

`tests/test_prose_matches_data.py` reads the figures back out of this README, the
cohort audit and Plan 01, and compares them with the computed cohort. Ligand's
only real defect was a correct number retyped into prose and left behind when the
data moved, because prose was the one place where nothing checked.

The leakage guards and the interval rule, listed in
[Plan 01](docs/plans/plan-01-cohort-audit.html#tests) before there was a model to
guard, are written: every learned step raises if it was fitted on more rows than
the fold trains on, and no two concordance figures are published without their
difference.

`tests/test_case_study.py` extends the prose guard to the deliverable. Every
figure [the case study](docs/case-study.html) states is parsed back out of the
page and compared with a fresh parse of the committed reports, and a case study
claiming external validation fails. The explorer goes further and states no
number of its own: `cohort-atlas publish` builds its payload out of those same
reports, and a report that changes without a rebuild fails on a recorded hash.
