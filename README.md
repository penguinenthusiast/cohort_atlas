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
| 120 months · Brier | -0.046 (95% CI -0.057 to -0.036) | -0.055 (95% CI -0.065 to -0.043) |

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
