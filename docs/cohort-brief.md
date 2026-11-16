# Cohort brief

The scope of Cohort Atlas, settled 14 November 2026 and approved in
`plans/plan-01-cohort-audit.html`. Figures live in `../reports/cohort-audit.md`,
which is generated; this file holds the definitions.

## The question

Does gene expression add prognostic information beyond a published clinical
index? One cohort, one endpoint, one horizon fixed before fitting, and the
increment reported as a difference with an interval.

## Why METABRIC, and what it costs

Candidate cohorts were compared on the quantity that bounds this project: the
number of observed deaths.

| | METABRIC | TCGA LUAD |
| --- | ---: | ---: |
| Patients with expression | 1,980 | 566 |
| Deaths | 1,089 | 186 |
| Median follow-up | 114.8 mo | 21.5 mo |

TCGA LUAD would have kept the whole portfolio inside non-small-cell lung cancer,
alongside Variant and Ligand. It was declined because 186 deaths and under two
years of median follow-up can only produce an underpowered null — a statement
about the sample size rather than about the biology. That cost is accepted
deliberately and stated wherever this project is described.

## Definitions, frozen

- **Time zero.** Diagnosis, as the source cohort records it. One origin for
  every patient; nobody enters on a later landmark.
- **Event.** Death from any cause (overall survival). Disease-specific survival
  is a declared secondary.
- **Censoring.** A patient alive at last contact is censored at that time.
  Follow-up must be strictly positive.
- **Repeated samples.** One row per patient. More than one expression sample
  stops the join rather than contributing twice.
- **Eligibility.** A survival record, expression on the same patient, and all
  nine required fields (two survival, seven covariates). Every exclusion carries
  a reason code.

## Rules are evaluated independently of gate order

A rule standing behind an earlier gate can appear to drop nobody. The audit
applies every rule to the full snapshot on its own and reports what each would
have caught, beside what the ordered flow credited it.

## The clinical index is rebuilt, not trusted

The Nottingham Prognostic Index is `0.02 × size_mm + grade + node_stage`. It is
recomputed from those three inputs and compared with the supplied column. The
milestone-1 audit found the supplied column follows a different convention; the
rebuilt index is what the baseline uses.

## What this project does not claim

- No risk score for an individual patient. This is a cohort-level comparison and
  not a validated prognostic model.
- No mechanism from association.
- No language model and no agent anywhere in the project.
- No causal or treatment-effect claims; treatment flags are covariates.
- No external cohort. The transport test uses METABRIC's own acquisition sites,
  which is weaker than independent validation and is stated as a limit.
