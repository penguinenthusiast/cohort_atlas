# Pre-registration

Decision D10. This file is committed **before any model is fitted**. Its purpose
is to make a disappointing result reportable instead of negotiable.

Nothing in Cohort Atlas fits a model as of milestone 1. This document fixes what
milestones 2 and 3 are allowed to do, written while no result exists to flatter.

## The question

Does gene expression add prognostic information beyond a published clinical
index, on one cohort, at one horizon fixed in advance?

## Cohort

METABRIC (`brca_metabric` on cBioPortal), frozen at the snapshot in
`data/metabric/` with a manifest and a SHA-256 per file. The analysis cohort is
whatever the eligibility rules in `src/cohort_atlas/cohort.py` admit from that
snapshot; `reports/cohort-audit.md` records the resulting flow.

## Endpoint (D2)

- **Primary:** overall survival. Time zero is diagnosis; the event is death from
  any cause; a patient alive at last contact is censored at that time.
- **Secondary, declared now:** disease-specific survival.

Overall survival is primary because it hides no modelling choice and is fully
observed. It is also *diluted*: the audit measures that a large share of deaths
in this cohort are other-cause, so the overall-survival increment is a
conservative lower bound. The secondary exists to quantify that dilution, and is
declared here so that a disappointing primary cannot be quietly replaced by a
better-looking secondary later.

Competing risks are acknowledged, not modelled. This project does not claim a
competing-risks analysis.

## Horizon (D3)

- **Primary:** 60 months.
- **Secondary:** 120 months.

A horizon beyond the last observed event, or one leaving fewer than
`audit.MIN_EVENTS_AT_HORIZON` events, gets no metric at all.

## Baseline (D4, D5)

Two clinical baselines are fitted, and the increment is reported against
**whichever is stronger**:

1. The Nottingham Prognostic Index alone.
2. NPI plus age and the treatment flags.

The index is **rebuilt** from tumour grade, tumour size and positive node count
rather than read from the supplied `NPI` column. The milestone-1 audit found
that the supplied column does not follow the published definition; see
`reports/cohort-audit.md`. Using it would mean reporting an increment over
something that is not the index it is named after.

## Molecular arm (D6)

All available genes, with regularization fitted inside each training fold.
Regularized Cox and a survival forest. A published signature's gene list is not
an input; it may be evaluated later as a declared comparator.

## Folds (D9)

- Nested cross-validation for model selection. The inner loop chooses settings;
  the outer loop scores.
- A **separate** leave-one-acquisition-cohort-out run as the transport test. It
  never informs model selection, and is reported apart from the main result.

Every learned step — scaling, gene filtering, selection, imputation,
hyperparameter choice — is fitted inside the training fold only.

## Metrics

| Metric | Reported as |
| --- | --- |
| Uno's C | per arm, and as a paired difference with a 95% bootstrap interval |
| Time-dependent Brier score | per arm, with an index of prediction accuracy |
| Calibration | a curve at the horizon, by predicted-risk decile, censoring-aware |
| Selection stability | per-gene selection frequency, plus Jaccard between fold-level lists |

## The headline rule

The result is one sentence:

> Adding expression to the clinical index changes Uno's C by **Δ** (95% CI **a**
> to **b**) at the pre-registered horizon, and the gene list behind it has a
> selection frequency of **f**.

Three consequences, binding:

1. A Δ whose interval contains zero is published exactly as readily as one that
   does not.
2. Two concordance figures are never published without their difference.
3. A gene list is never published without its stability.

## Acceptance

**"The clinical index is as good" is a legitimate outcome**, declared here in
advance. It is not a failed experiment and does not justify another model,
another horizon or another metric.

A degeneracy guard: if a clinical baseline's concordance is at or below 0.5 on
its own cohort, the run exits non-zero. A published index cannot be worthless
here, so that outcome means the join or the event coding is wrong.

## Deviations

Any change to the above after fitting begins is recorded here, dated, with the
reason — not edited away.

| Date | Change | Reason |
| --- | --- | --- |
| 2026-11-16 | **The declared secondary was run, four milestones after the primary was published, and a control declared with it says the result is not what the project expected.** Disease-specific survival was declared in D2 before any model was fitted, and no milestone ran it. Running it now means running it with the primary's disappointing answer already visible, which is the hard case D2 existed for, so Plan 06 fixed every choice that could flatter it before anything was fitted: the folds M2 committed are reused unchanged (D44, with the per-fold disease-death counts reported as the evidence), the horizon and the full grid are unchanged (D45), both clinical baselines are refit on the new endpoint rather than borrowed from the primary (D46), and D51 fixed the headline rule while neither number existed. **The secondary excludes zero where the primary does not** — 0.032 (95% CI 0.017 to 0.048) against 0.013 (95% CI -0.002 to 0.027) at 60 months, read against this endpoint's own re-measured floor of 0.008 (D47). Under D51 the headline does not move, and every page that states one endpoint states the other. **But the other-cause control fires.** D48 declared, before it was run, that if the same pipeline predicted death from other causes as well as it predicts death from the disease, then what it adds is not tumour biology. Measured against the clinical predictor the arm carries, it adds 0.119 (95% CI 0.064 to 0.171) of concordance for other-cause death at ten years against 0.024 (95% CI 0.010 to 0.037) for disease death. It is larger. **So the increment on the secondary cannot be attributed to tumour biology alone, and the dilution account this project has given since M1 does not hold in the form it was given.** The comparison is not symmetric — the index is near chance for other-cause death, so expression has more room there — and the secondary still clears its own floor; neither of those rescues the attribution. Three additions and one scoping, recorded rather than folded in silently: (a) the other-cause control itself, which the pre-registration did not declare, exploratory and Arm 1 only; (b) D49's refusal to repeat the leave-one-site-out transport test on this endpoint, with the per-site counts that justify it (a held-out site 5 would rest on 25 events, and the other-cause share of classified deaths runs 33.7% to 59.0% across sites, so transport and cause-ascertainment could not be separated); (c) on the control endpoint only, the comparator and its noise floor are pinned to Baseline A, the predictor the arm carries, because the two clinical baselines are 0.233 apart there and D23's harder-bar rule would otherwise measure that gap instead of what expression adds — **D23 is unchanged for the primary and the secondary**; (d) the D18 degeneracy guard and the index-direction guard record rather than halt on a control endpoint, since an index of tumour burden failing to predict other-cause death is the hypothesis under test; neither fired. Also measured and corrected in passing: the 43.2% other-cause share quoted since M1 is the eligible cohort over all follow-up, and at the primary horizon the model cohort's share is 20.9% against 41.9% over all follow-up. Both figures stand for what they describe; the pages now name the population where either is used. | Plan 06 (`docs/plans/plan-06-declared-secondary.html`), approved with two amendments. The first prediction it recorded before the fit is what surfaced the control's importance: the gap between the endpoints should have widened with the horizon if it were simply other-cause deaths being removed, and it narrows (+0.019 at five years, +0.016 at ten). Reporting that half-failed prediction as a success would have cost the finding. |
| 2026-11-15 | **M3 was re-run again, and M4's first run discarded, after three defects found while building the transport test.** (1) The arms produced survival probabilities at the 60-month horizon only, and the comparison used that same array to score the 120-month Brier — systematically optimistic, because survival at five years exceeds survival at ten. **M3's reported finding that "both arms are clearly worse at ten-year calibration" was an artefact of this and is withdrawn**; the corrected figures replace it. (2) The transport test refit only Baseline A per site, while D23 requires comparing against the harder bar in each cell and M2 measured B harder at 120 months — so the arm was being compared against a weaker bar and flattered. Both baselines are now refit per site and the harder one chosen per cell, measured on that site. (3) A split where the molecular model selects no genes left the combiner applying a coefficient to a flat column (one site produced a weight of −44.247 on zero genes); such a split now falls back to the clinical term alone and is labelled in the report rather than presented as a measurement. All three are plumbing, not choices made by looking at a result. |
| 2026-11-14 | **The M3 run was repeated after its pre-registered negative control failed.** The control replaces expression with random numbers, where the increment should be about zero; it came back at -0.058 (95% CI -0.082 to -0.036), significantly negative. Diagnosis: both arms carried the clinical index as a feature alongside the genes under one shared penalty, so the index was shrunk and the combined model scored below the index alone — a handicap built into the machinery before any gene contributes. Arm 2 additionally failed to converge and kept about 85% of genes, so its penalty grid was too weak to produce a usable model. **The fixes are to the machinery the control tested, not to anything chosen by looking at the primary result**, which is the distinction that makes this an iteration rather than a search: the clinical predictor is now combined with the molecular score by an unpenalised two-term model so it can never be shrunk, the molecular score entering that combination is itself produced out of fold within the training data, and Arm 2's penalty grid was moved to a range that converges, and the univariate screen was moved INSIDE the inner loop — it had been run once on the whole training fold and its genes reused, which let the inner held-out rows influence which genes they were scored on; that does not inflate the outer result, which is why the leakage tests passed, but it inflates the molecular score the combiner trains on, so the combiner over-weights it and the pipeline loses accuracy out of fold. The three fixes took the noise floor from -0.058 to -0.036 to -0.004. **No pass/fail tolerance is declared for the control**, because declaring one with the number already visible would be fitting the control rather than reading it; the report states the floor and every difference is read against it. The original run is kept verbatim in `../reports/molecular-increment-v1.md`. |
| 2026-11-14 | Uno's C and the time-dependent Brier score are implemented in `src/cohort_atlas/survival.py` instead of being imported from `scikit-survival`. | Every version of `scikit-survival` depends on `ecos`, which publishes no usable wheel for this platform, so it can only be installed by compiling — and compiling fails on this machine's Command Line Tools SDK (`libSystem.B.tbd: unknown architecture arm64e.x1-macos`). **The pre-registered metrics are unchanged**; only their source changed. `tests/test_survival.py` validates the implementation against lifelines (Uno's C must equal Harrell's C exactly when nobody is censored), against hand-computed Kaplan–Meier and Brier cases, and against properties that must hold regardless of the data. If the toolchain is repaired later, swapping to the library is a one-file change and the tests become a cross-check. |
