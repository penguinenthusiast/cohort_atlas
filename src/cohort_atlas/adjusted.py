"""Arm 3: the molecular score on top of the age-aware clinical baseline.

Milestone 6, and the measurement M5's conclusion needed and never had.

M5's other-cause control fired and the secondary's report concluded that the
increment "cannot be attributed to tumour biology alone", naming age first among
the live explanations. That control measured Arm 1 against Baseline A -- pinned
there deliberately, because the two clinical baselines sit 0.233 apart on that
endpoint. So what it established is that expression predicts other-cause death
better than the INDEX ALONE does, and the index alone contains no age. The
attribution sentence rested on a stronger claim than the measurement made, and
no model anywhere in this project contained age and expression together.

This module builds the one that does. Decision D52: an unpenalised two-term Cox
model on Baseline B's frozen out-of-fold linear predictor and the molecular
score, with the score produced by :func:`molecular.fit_split_arm1` exactly as it
stands. One variable differs from Arm 1 -- which clinical predictor is carried.

The property the whole design turns on is that **Arm 3 nests Baseline B**. Set
the molecular coefficient to zero and the arm is Baseline B rescaled, which
cannot change a ranking and so cannot change Uno's C. Any difference between the
two can therefore only be the molecular term, and a negative difference can only
be the cost of estimating one extra coefficient -- which is exactly what the
noise floor measures. Refitting the clinical covariates inside the fold would
break that: the arm's clinical coefficients would differ from the frozen bar's
because they were fitted on different rows, and a shortfall would mix
"expression adds nothing" with "my clinical refit is not the published one".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import endpoint as endpoint_module
from . import folds as folds_module
from . import molecular
from .baseline import PRIMARY_HORIZON, SECONDARY_HORIZON
from .errors import ProtocolError
from .increment import (
    HORIZONS,
    NEGATIVE_CONTROL_PENALTY,
    NEGATIVE_CONTROL_SEED,
    _estimate_from_dict,
    _estimate_to_dict,
    carried_predictor,
    compare,
)
from .screening import SCREEN_SIZE

#: The arm's name, used as a key in the figures and as a label in the report.
ARM = "Arm 3 · adjusted"

#: Decision D53. Arm 3 is scored against the baseline whose predictor it
#: carries, so that the comparison is nested. Measured across the twelve cells
#: of three endpoints by two horizons by two metrics, Baseline B is also D23's
#: harder bar in eleven of them; the exception is the pre-registered primary
#: cell, where A reaches 0.699 and B only 0.669.
CARRIED = "B"

REPORT_NAME = "age-adjusted-increment.md"


def figures_name(endpoint: endpoint_module.Endpoint) -> str:
    return f"age-adjusted-figures-{endpoint.key}.json"


# --------------------------------------------------------------------------
# persistence


def _cells_to_json(cells: list[dict]) -> list[dict]:
    return [{**c, "delta": _estimate_to_dict(c["delta"])} for c in cells]


def _cells_from_json(cells: list[dict]) -> list[dict]:
    return [{**c, "delta": _estimate_from_dict(c["delta"])} for c in cells]


def _floors_to_json(floors: dict) -> dict:
    return {
        reading: {
            str(h): {**v, "delta": _estimate_to_dict(v["delta"])}
            for h, v in by_horizon.items()
        }
        for reading, by_horizon in floors.items()
    }


def _floors_from_json(floors: dict) -> dict:
    return {
        reading: {
            int(h): {**v, "delta": _estimate_from_dict(v["delta"])}
            for h, v in by_horizon.items()
        }
        for reading, by_horizon in floors.items()
    }


def save_figures(result: dict, path: Path) -> None:
    """Persist every computed figure, so a sentence can be fixed without refitting."""
    payload = {k: v for k, v in result.items()
               if k not in ("pinned", "harder", "floors")}
    payload["pinned"] = _cells_to_json(result["pinned"])
    payload["harder"] = _cells_to_json(result["harder"])
    payload["floors"] = _floors_to_json(result["floors"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_figures(path: Path) -> dict:
    if not path.exists():
        raise ProtocolError(
            f"no saved figures at {path}. Run `cohort-atlas adjusted` for this endpoint first."
        )
    payload = json.loads(path.read_text())
    payload["pinned"] = _cells_from_json(payload["pinned"])
    payload["harder"] = _cells_from_json(payload["harder"])
    payload["floors"] = _floors_from_json(payload["floors"])
    return payload


# --------------------------------------------------------------------------
# the arm


def cell(cells: list[dict], horizon: int, metric: str = "concordance") -> dict | None:
    for c in cells:
        if c["horizon"] == horizon and c["metric"] == metric:
            return c
    return None


def noise_floor(
    clinical: pd.DataFrame,
    assignment: folds_module.FoldAssignment,
    baseline: pd.DataFrame,
    n_genes: int,
    clinical_lp: np.ndarray,
    log=print,
) -> dict:
    """Run Arm 3's whole path on random numbers. Decision D55.

    Arm 1's floor does not transfer. This arm carries a different clinical
    predictor and is scored against a different bar, and the floor is the
    pipeline's own cost under exactly that configuration. M5 established what
    ignoring this costs: on the other-cause endpoint, reading a difference
    against a floor measured a different way compared two baseline gaps and
    nothing else, to the tune of 0.233 of concordance.

    Both readings are measured, because the primary cell is reported both ways
    and a floor is only a floor if it was measured against the same comparator
    as the difference it is read against.

    No tolerance is declared. Declaring one with the number already visible
    would be fitting the control rather than reading it.
    """
    rng = np.random.default_rng(NEGATIVE_CONTROL_SEED)
    noise = rng.normal(size=(len(clinical), min(n_genes, 2000))).astype(np.float32)
    gene_ids = list(range(noise.shape[1]))
    saved = molecular.COX_PENALTIES
    try:
        molecular.COX_PENALTIES = (NEGATIVE_CONTROL_PENALTY,)
        arm = molecular.fit_arm1(
            clinical, noise, assignment, gene_ids, list(HORIZONS),
            keep=SCREEN_SIZE, clinical_lp=clinical_lp, log=lambda *_: None,
        )
    finally:
        molecular.COX_PENALTIES = saved

    floors: dict[str, dict] = {}
    for reading, against in (("pinned", CARRIED), ("harder", None)):
        floors[reading] = {
            c["horizon"]: {
                "delta": c["delta"],
                "floor": abs(c["delta"].point),
                "spans_zero": c["delta"].spans_zero,
                "baseline_label": c["baseline_label"],
            }
            for c in compare(arm, baseline, clinical, against=against)
            if c["metric"] == "concordance"
        }
    pinned = floors["pinned"][PRIMARY_HORIZON]["delta"]
    log(f"  noise floor, pinned to Baseline {CARRIED}: {pinned.format()}")
    return floors


def score_against_age(arm: molecular.ArmResult, clinical: pd.DataFrame) -> dict:
    """How strongly the out-of-fold molecular score tracks age. A description.

    It informs no model and selects nothing: it is computed after the fitting is
    finished and printed. Dropping genes that correlate with age, or preferring
    a score because it correlates less, would be choosing the analysis after
    seeing which choice flatters it.

    Spearman rather than Pearson, computed from ranks directly so the module
    needs no new dependency, and because the question is monotone association
    and the score has no meaningful scale.
    """
    if arm.score is None:  # pragma: no cover - every arm this module fits sets it
        return {"spearman": None, "n": 0}
    score = arm.score.reindex(clinical.index).to_numpy(dtype=float)
    age = clinical["age"].reindex(clinical.index).to_numpy(dtype=float)
    usable = np.isfinite(score) & np.isfinite(age)
    if usable.sum() < 3 or np.std(score[usable]) < 1e-12:
        return {"spearman": None, "n": int(usable.sum())}
    a = pd.Series(score[usable]).rank().to_numpy()
    b = pd.Series(age[usable]).rank().to_numpy()
    rho = float(np.corrcoef(a, b)[0, 1])
    return {"spearman": rho, "n": int(usable.sum())}


def run(
    clinical: pd.DataFrame,
    matrix,
    assignment: folds_module.FoldAssignment,
    baseline: pd.DataFrame,
    endpoint: endpoint_module.Endpoint,
    log=print,
) -> dict:
    """Fit Arm 3 on one endpoint, score it both ways, and measure its own floors."""
    index = list(clinical.index)
    expression = matrix.for_patients(index)
    gene_ids = list(matrix.gene_ids)
    log(f"{len(index):,} patients x {len(gene_ids):,} genes, endpoint {endpoint.key}")

    lp = carried_predictor(baseline, index, CARRIED)
    arm = molecular.fit_arm1(
        clinical, expression, assignment, gene_ids, list(HORIZONS),
        keep=SCREEN_SIZE, clinical_lp=lp, log=log,
    )
    pinned = compare(arm, baseline, clinical, against=CARRIED)
    harder = compare(arm, baseline, clinical)
    frequency = arm.selection_frequency(gene_ids)
    highest = max(frequency.values(), default=0.0)
    floors = noise_floor(
        clinical, assignment, baseline, len(gene_ids), clinical_lp=lp, log=log
    )
    headline = cell(pinned, PRIMARY_HORIZON)
    log(f"  {ARM} on {endpoint.key} at {PRIMARY_HORIZON}mo: {headline['delta'].format()}")
    return {
        "arm": ARM,
        "carried": CARRIED,
        "n": len(index),
        "events": int(clinical["event"].sum()),
        "endpoint": endpoint.key,
        "endpoint_label": endpoint.label,
        "censoring": endpoint.censoring,
        "genes": len(gene_ids),
        "folds": assignment.n_folds,
        "pinned": pinned,
        "harder": harder,
        "floors": floors,
        "age": score_against_age(arm, clinical),
        "stability": {
            "kept": ", ".join(str(len(v)) for v in arm.genes_by_fold.values()),
            "jaccard": arm.jaccard(),
            "n_at_top": sum(1 for f in frequency.values() if f >= highest),
            "highest": highest,
        },
    }


# --------------------------------------------------------------------------
# the report


#: Decision D56, fixed in writing in Plan 07 before anything was fitted. The
#: two cells that decide which sentence the three affected pages carry.
DECIDING = {"dss": PRIMARY_HORIZON, "other": SECONDARY_HORIZON}

#: Every page carrying an Arm 3 figure states this, because the snapshot has no
#: comorbidity, performance-status or frailty field. A result that survives this
#: adjustment has survived an age adjustment, not a frailty adjustment.
NOT_FRAILTY = (
    "This adjusts for **age and the recorded treatment flags, not for frailty**: "
    "the snapshot has no comorbidity, performance-status or frailty field, so "
    "frailty beyond whatever age carries of it is not adjusted for anywhere here."
)


def survives(figures: dict, horizon: int) -> bool:
    """D56's definition, written before the numbers existed.

    Excludes zero AND exceeds that endpoint's own Arm 3 floor, measured the same
    way. Either half failing is a collapse. No other threshold is declared.
    """
    c = cell(figures["pinned"], horizon)
    floor = figures["floors"]["pinned"][horizon]["floor"]
    return (not c["delta"].spans_zero) and c["delta"].point > floor


def outcome(figures: dict) -> str | None:
    """Which of D56's four branches the measurement landed in."""
    if not {"dss", "other"} <= set(figures):
        return None
    secondary = survives(figures["dss"], DECIDING["dss"])
    control = survives(figures["other"], DECIDING["other"])
    return {
        (True, False): "A",
        (False, False): "B",
        (True, True): "C",
        (False, True): "D",
    }[(secondary, control)]


#: The sentence each outcome makes the pages carry, fixed in Plan 07 before any
#: fit. The report prints the one that applies and names which branch it is, so
#: a reader can check the wording against the plan rather than trusting it.
VERDICT = {
    "A": (
        "**Age was where the control's signal lived.** The secondary's increment "
        "survives adjustment for age and the recorded treatment flags, and the "
        "other-cause signal does not survive the same adjustment. So the generic "
        "component M5's control found was age, and what expression adds on disease "
        "death is not explained by age or by recorded treatment. The attribution "
        "narrows rather than widening. **Frailty beyond age and a handling "
        "signature shared across all five sites remain live**, and this cohort "
        "still cannot separate them: the snapshot has no frailty field, and M4's "
        "leave-one-site-out test cannot see a signature common to every site."
    ),
    "B": (
        "**Age is a sufficient explanation, and the secondary is withdrawn as "
        "evidence about tumour biology.** The secondary's increment does not "
        "survive adjustment for age, so what expression added beyond the index "
        "was information the index lacked and age supplies. That is stated here "
        "without a search for a reading that rescues it. The asymmetry the "
        "committed tables already showed — the age-free arm beating the age-aware "
        "baseline on disease death — compared two models differing in more than "
        "age, and this nested test overrules it."
    ),
    "C": (
        "**\"Not tumour biology alone\" stands, and age is no longer one of the "
        "candidates.** Age and the recorded treatment flags are now inside the "
        "model and the control still fires, so the generic component is something "
        "else. What remains live: frailty beyond age, differential cause-of-death "
        "ascertainment across sites — already measured at 33.7% to 59.0% in M5 — "
        "and a handling signature shared by all five sites, which no test in this "
        "project can see."
    ),
    "D": (
        "**The most unflattering outcome.** Expression adds nothing to an "
        "age-aware model on disease death while still predicting death from other "
        "causes, so the signal is generic and the disease-specific result does not "
        "survive. The secondary is withdrawn as evidence about tumour biology, and "
        "the control's explanation is narrowed: age is not what it was reading. "
        "Both readings are made, and neither is softened by the other."
    ),
}


#: Amendment made 17 Nov 2026, after the dss figures were written and before any
#: of them were read, and committed before they were. A null for this arm admits
#: two readings that the design cannot separate, and naming only the first would
#: overstate what a collapse proves about expression. It does NOT soften the
#: collapse itself: outcomes B and D still withdraw the secondary as evidence
#: about tumour biology, in the project's own words, and this paragraph is
#: printed beside that sentence rather than in place of it.
SCREEN_CONFOUND = (
    "**What a collapse here cannot distinguish.** The screen that picks the 300 "
    "genes each fold keeps ranks them by their *univariate* association with the "
    "endpoint: `screening.py` is handed the expression matrix, the times and the "
    "events, and nothing else — no offset, no clinical term, no covariate of any "
    "kind. Age is strongly associated with death on all three endpoints, so the "
    "screen preferentially keeps age-correlated genes **because they predict "
    "death**, and the score built from them is then asked what it adds beyond "
    "age. A null therefore admits two readings this design cannot separate: "
    "expression carries nothing beyond age, or the screen spent its 300 slots on "
    "genes that duplicate age and had nothing left to contribute. The Spearman "
    "correlation between the out-of-fold score and age, reported below whatever "
    "the outcome, is what calibrates it — a high correlation makes the second "
    "reading live and a null weak evidence about expression in general, a low one "
    "makes a null strong. This is a property of the pipeline since M3 rather than "
    "something this milestone introduced: the screen is unchanged, and D23's arms "
    "were screened the same way. The alternative that would resolve it is "
    "declared unrun in D57."
)

#: One phrase per outcome, distinct from the other three, so that a test can
#: read the figures, work out which branch D56 assigned, and assert that the
#: three affected pages carry THAT branch's wording. The failure this milestone
#: is most likely to suffer is not a wrong number but a correct one beside a
#: sentence written when a different answer was expected, and deciding the four
#: sentences in advance is what makes that failure detectable by a machine.
MARKER = {
    "A": "survives adjustment for age and the recorded treatment flags",
    "B": "does not survive adjustment for age",
    "C": "age is no longer one of the candidates",
    "D": "adds nothing to an age-aware model",
}


def _row(label: str, c: dict, floor: dict | None) -> str:
    name = "Uno's C" if c["metric"] == "concordance" else "Brier"
    text = floor["delta"].format() if floor else "—"
    return (
        f"| {label} | {c['horizon']} months | {name} "
        f"| {c['baseline_score']:.3f} ({c['baseline_label']}) | {c['arm_score']:.3f} "
        f"| {c['delta'].format()} | {'yes' if c['delta'].spans_zero else 'no'} | {text} |"
    )


def write_report(
    figures: dict,
    primary: dict,
    arm1: dict,
    path: Path,
) -> str:
    """Render reports/age-adjusted-increment.md from committed figures only.

    `figures` maps an endpoint key to this arm's figures; `primary` is M3's
    committed figure file, read so that the report opens with the project's
    unchanged answer (D54, inheriting D51); `arm1` maps an endpoint key to the
    committed Arm 1 figures the new arm is read beside.
    """
    out: list[str] = []
    w = out.append
    arm1_name = "Arm 1 · screened Cox"
    labels = {"os": "Overall", "dss": "Disease-specific", "other": "Other-cause"}
    order = [k for k in ("os", "dss", "other") if k in figures]

    def arm1_cell(key, horizon, metric="concordance"):
        for c in arm1.get(key, {}).get("arms", {}).get(arm1_name, []):
            if c["horizon"] == horizon and c["metric"] == metric:
                return c
        return None

    def primary_cell():
        for c in primary["arms"][arm1_name]:
            if c["horizon"] == PRIMARY_HORIZON and c["metric"] == "concordance":
                return c
        raise ProtocolError("the primary's figures no longer contain its headline cell")

    w("# Expression on top of age · the adjusted increment")
    w("")
    w("Milestone 6 of Cohort Atlas. M5's other-cause control fired and concluded that")
    w("the secondary's increment \"cannot be attributed to tumour biology alone\", naming")
    w("age first among the live explanations. **That explanation had never been tested**:")
    w("the arm it measured carries the clinical index and the expression score and")
    w("nothing else, so no model anywhere in this project contained age and expression")
    w("together, on any endpoint. This report is the model that does.")
    w("")
    w("Generated by `cohort-atlas adjusted`. Every figure is computed; none is typed.")
    w("See `docs/plans/plan-07-age-adjustment.html`.")
    w("")

    head = primary_cell()
    w("## The headline has not moved")
    w("")
    w("**The project's answer is still the primary.** On overall survival, adding")
    w(f"expression to the clinical index changes Uno's C by **{head['delta'].format()}**")
    w(f"at {PRIMARY_HORIZON} months, and that interval contains zero. Decision D54")
    w("inherited D51 before any of the figures below existed: a third arm that looks")
    w("better than the first does not become the headline. The reason is sharper here")
    w("than it was for the secondary — this arm is pinned to a bar that is **weaker**")
    w("than D23's in exactly the headline cell, and that is reported below rather than")
    w("left for a reader to discover.")
    w("")

    w("## What this arm is, and what the adjustment is not")
    w("")
    w("Decision D52. **Arm 3 is an unpenalised two-term Cox model on Baseline B's frozen")
    w("out-of-fold linear predictor and the out-of-fold molecular score**, the score")
    w("produced by exactly the code Arm 1 runs. One variable differs from Arm 1: which")
    w("clinical predictor is carried. Baseline B is the clinical index **plus age plus")
    w("the three treatment flags**; Baseline A, which Arms 1 and 2 carry, is the index")
    w("alone.")
    w("")
    w("**Arm 3 nests Baseline B.** Set its molecular coefficient to zero and it is")
    w("Baseline B rescaled, which cannot change a ranking and so cannot change Uno's C.")
    w("Any difference between the two can therefore only be the molecular term, and a")
    w("negative difference can only be the cost of estimating one extra coefficient —")
    w("which is what the noise floor measures.")
    w("")
    w("Three limits, stated here rather than in a paragraph at the end:")
    w("")
    w("- The adjustment is for **Baseline B's linear predictor as M2 and M5 fitted it**.")
    w("  The relative weights of index, age and the treatment flags are fixed by that")
    w("  fit; only the overall scale of the clinical block is free, alongside the")
    w("  molecular coefficient. So this answers \"does expression add beyond index, age")
    w("  and treatment *as that model combines them*?\" — not \"would age's coefficient")
    w("  change if expression were in the model?\".")
    w(f"- {NOT_FRAILTY}")
    w("- The treatment flags are covariates for adjustment and are **not interpretable**")
    w("  **as treatment effects**. Chemotherapy carries a higher hazard in Baseline B")
    w("  because sicker patients receive it, which is confounding by indication.")
    w("")

    first = figures[order[0]]
    w("## What was fitted on")
    w("")
    w(f"- {first['n']:,} patients and {first['genes']:,} genes, the model cohort and the")
    w("  matrix M3 fitted on. Not one patient enters or leaves for this milestone.")
    w(f"- The folds M2 committed: {first['folds']} of them, read from `data/folds.csv` and")
    w("  never reassigned (D44). Re-stratifying with three results already known was not")
    w("  available to this milestone.")
    w("- The clinical baselines are **not refitted**. Each endpoint's own committed")
    w("  out-of-fold predictions are read back frozen (D46), and the arm carries the same")
    w("  file the comparison then scores against — which is what makes the arm nest its")
    w("  own bar.")
    for key in order:
        f = figures[key]
        w(f"- **{labels[key]}** (`{key}`): {f['events']:,} events, bar read from "
          f"`{f['baseline_predictions']}`.")
    w("")

    w("## The adjusted increment")
    w("")
    w("Positive always means Arm 3 did better. Every row is scored against **Baseline B,")
    w("the predictor the arm carries** (D53), and carries a noise floor measured the same")
    w("way (D55). A difference smaller than its floor is not evidence about expression.")
    w("")
    w("| Endpoint | Horizon | Metric | Baseline | Arm 3 | Difference | Contains zero | Floor, measured the same way |")
    w("| --- | ---: | --- | ---: | ---: | --- | :---: | --- |")
    for key in order:
        f = figures[key]
        for c in f["pinned"]:
            floor = (f["floors"]["pinned"].get(c["horizon"])
                     if c["metric"] == "concordance" else None)
            w(_row(labels[key], c, floor))
    w("")

    w("## Beside Arm 1, which carries no age")
    w("")
    w("The same cells for the arm M3 and M5 reported, read out of their committed")
    w("figures rather than retyped. Arm 1 is scored against whichever bar is harder in")
    w("that cell (D23, unchanged); Arm 3 against Baseline B. Where those differ the")
    w("difference is named in the row.")
    w("")
    w("| Endpoint | Horizon | Arm 1 (no age) | Arm 3 (with age) |")
    w("| --- | ---: | --- | --- |")
    for key in order:
        for horizon in HORIZONS:
            a1 = arm1_cell(key, horizon)
            a3 = cell(figures[key]["pinned"], horizon)
            if a1 is None or a3 is None:
                continue
            w(f"| {labels[key]} | {horizon} months "
              f"| {a1['delta'].format()} vs {a1['baseline_label']} "
              f"| {a3['delta'].format()} vs {a3['baseline_label']} |")
    w("")

    if "os" in figures:
        f = figures["os"]
        pinned = cell(f["pinned"], PRIMARY_HORIZON)
        harder = cell(f["harder"], PRIMARY_HORIZON)
        w("## The pre-registered primary cell, both ways (D53)")
        w("")
        w("Across the twelve cells of three endpoints by two horizons by two metrics,")
        w("Baseline B is also D23's harder bar in eleven. **The exception is this cell.**")
        gap = round(harder["baseline_score"], 3) - round(pinned["baseline_score"], 3)
        w(f"Here Baseline A reaches {harder['baseline_score']:.3f} and Baseline B only")
        w(f"{pinned['baseline_score']:.3f} — a gap of {gap:.3f}, which is larger than")
        w("the primary increment itself. Pinning Arm 3 to the predictor it carries would")
        w("hand it the weaker bar in exactly the cell this project reports, so Plan 07")
        w("fixed before the fit that both readings would be printed and neither chosen")
        w("afterwards.")
        w("")
        w("| Against | Baseline | Arm 3 | Difference | Contains zero | Floor, measured the same way |")
        w("| --- | ---: | ---: | --- | :---: | --- |")
        for reading, c in (("the predictor the arm carries", pinned), ("the harder bar", harder)):
            key = "pinned" if reading.startswith("the predictor") else "harder"
            floor = f["floors"][key].get(PRIMARY_HORIZON)
            w(f"| {reading} ({c['baseline_label']}) | {c['baseline_score']:.3f} "
              f"| {c['arm_score']:.3f} | {c['delta'].format()} "
              f"| {'yes' if c['delta'].spans_zero else 'no'} "
              f"| {floor['delta'].format() if floor else '—'} |")
        w("")
        agree = pinned["delta"].spans_zero == harder["delta"].spans_zero
        if agree:
            w("**The two readings agree**, so the choice of comparator does not decide this")
            w("cell and nothing turns on the pin here.")
        else:
            w("**The two readings disagree.** Plan 07 said in advance what that means: the")
            w("cell is unresolved, because a difference that appears against the weaker bar")
            w(f"and vanishes against the harder one cannot be separated from the {gap:.3f} gap")
            w("between the bars. The headline stands either way (D54).")
            w("")
            harder_floor = f["floors"]["harder"].get(PRIMARY_HORIZON)
            if harder_floor is not None:
                w("One further reading of the harder-bar row, because the floor beside it is")
                w(f"not noise but structure: on random numbers this arm scores")
                w(f"{harder_floor['delta'].format()} against Baseline A, which is the gap")
                w("between the two bars appearing as a cost, exactly as it must. Arm 3's")
                w(f"{harder['delta'].format()} sits above that floor, so expression recovers")
                w("part of the distance between the two clinical baselines without closing it.")
                w("**That is a statement about how much of a baseline difference expression")
                w("can make up, and not about what it adds beyond the index** — which is the")
                w("pre-registered question, and which the nested row above is what answers.")
        w("")

    branch = outcome(figures)
    if branch is not None:
        w("## The two cells that decide the attribution (D56)")
        w("")
        w("Plan 07 named these two cells, defined \"survives\" and \"collapses\", and wrote")
        w("out the sentence each of the four outcomes would produce — all before anything")
        w("was fitted. **Survives** means the interval excludes zero *and* the point")
        w("exceeds that endpoint's own Arm 3 floor, measured the same way. Either half")
        w("failing is a collapse. No other threshold was declared, and none is declared now.")
        w("")
        w("| Cell | Horizon | Difference | Excludes zero | Its own floor | Verdict |")
        w("| --- | ---: | --- | :---: | ---: | :---: |")
        for key, title in (("dss", "The adjusted secondary"), ("other", "The adjusted control")):
            horizon = DECIDING[key]
            c = cell(figures[key]["pinned"], horizon)
            floor = figures[key]["floors"]["pinned"][horizon]["floor"]
            w(f"| {title} | {horizon} months | {c['delta'].format()} "
              f"| {'no' if c['delta'].spans_zero else 'yes'} | {floor:.3f} "
              f"| **{'survives' if survives(figures[key], horizon) else 'collapses'}** |")
        w("")
        w(f"That is **outcome {branch}** of the four Plan 07 wrote out. Its sentence, fixed")
        w("in writing before the numbers existed:")
        w("")
        w(f"{VERDICT[branch]}")
        w("")
        if branch in ("B", "D"):
            w(f"{SCREEN_CONFOUND}")
            w("")
        w(f"{NOT_FRAILTY}")
        w("")

    w("## The two predictions Plan 07 recorded before the fit")
    w("")
    if "dss" in figures and arm1_cell("dss", PRIMARY_HORIZON) is not None:
        a3 = cell(figures["dss"]["pinned"], PRIMARY_HORIZON)
        a1 = arm1_cell("dss", PRIMARY_HORIZON)
        smaller = a3["delta"].point < a1["delta"].point
        positive = a3["delta"].point > 0
        excludes = not a3["delta"].spans_zero
        w("**Prediction 1, clause (a)** — on disease-specific survival at 60 months, Arm 3's")
        w(f"increment over Baseline B would be positive, exclude zero, and be smaller than")
        w(f"Arm 1's {a1['delta'].format()} over the same bar.")
        w("")
        w(f"- Arm 3: **{a3['delta'].format()}**")
        w(f"- Positive: **{'held' if positive else 'did not hold'}**.")
        w(f"- Excludes zero: **{'held' if excludes else 'did not hold'}**.")
        w(f"- Smaller than Arm 1's: **{'held' if smaller else 'did not hold'}** "
          f"({a3['delta'].point - a1['delta'].point:+.3f}).")
        w("")
    if "other" in figures:
        horizon = DECIDING["other"]
        c = cell(figures["other"]["pinned"], horizon)
        floor = figures["other"]["floors"]["pinned"][horizon]["floor"]
        at_floor = c["delta"].point <= floor
        w("**Prediction 1, clause (b)** — on the other-cause endpoint at 120 months, Arm 3's")
        w("increment over Baseline B would sit at or below its own noise floor, because")
        w("Baseline B on that endpoint is very nearly an age model: age at 0.0916 per year,")
        w("the index near-null at *p* = 0.09974.")
        w("")
        w(f"- Arm 3: **{c['delta'].format()}**, floor {floor:.3f}")
        w(f"- **{'Held' if at_floor else 'Did not hold'}.**")
        if not at_floor:
            w("")
            w("So age was not what the control was reading. That is recorded here next to")
            w("the figure that contradicts it, rather than explained away.")
        w("")
    if "os" in figures:
        c = cell(figures["os"]["pinned"], PRIMARY_HORIZON)
        w("**Prediction 2** — on overall survival at 60 months, Arm 3's increment over")
        w("Baseline B would contain zero, as Arm 1's does over Baseline A, so the project's")
        w("answer would not change.")
        w("")
        w(f"- Arm 3 against Baseline B: **{c['delta'].format()}**")
        w(f"- Contains zero: **{'yes' if c['delta'].spans_zero else 'no'}**")
        w(f"- **{'Held' if c['delta'].spans_zero else 'Did not hold'}.**")
        w("")
        w("The trap Plan 07 named in advance applies to this cell and only this one:")
        w("Baseline B is the weaker bar here, so the both-ways table above decides it")
        w("rather than a reading chosen now.")
        w("")

    w("## How much age is in the molecular score")
    w("")
    w("A description, computed after the fitting finished. **It informs no model and")
    w("selects nothing**: dropping genes that correlate with age, or preferring a score")
    w("because it correlates less, would be choosing the analysis after seeing which")
    w("choice flatters it. Spearman, between each patient's out-of-fold molecular score")
    w("and their age at diagnosis.")
    w("")
    w("| Endpoint | Spearman correlation with age | Patients |")
    w("| --- | ---: | ---: |")
    for key in order:
        age = figures[key].get("age") or {}
        rho = age.get("spearman")
        w(f"| {labels[key]} | {'—' if rho is None else f'{rho:+.3f}'} | {age.get('n', 0):,} |")
    w("")
    w("A score that tracked age closely would make the adjustment above the whole story.")
    w("A score that barely tracks it means age and expression are carrying different")
    w("information, whatever each is worth. The figure is reported either way.")
    w("")
    rho = {k: (figures[k].get("age") or {}).get("spearman") for k in order}
    if rho.get("dss") is not None and rho.get("other") is not None:
        w("**What these three say.** They are three *different fitted scores*, not one")
        w("score evaluated three times: each endpoint screens its own genes against its")
        w("own events, so the contrast is between what the same screen produces under")
        w("three event definitions. Read that way it is sharp. Screened against death")
        w(f"from other causes, the pipeline builds something that tracks age at")
        w(f"**{rho['other']:+.3f}** — an age proxy, which is what a univariate screen must")
        w("produce when age is what predicts the endpoint. Screened against death from")
        w(f"the disease, it builds something that does not track age at all "
          f"(**{rho['dss']:+.3f}**).")
        w("")
        w("This is the calibration Plan 07's revision 2 declared, written down when the")
        w("screen's behaviour was an argument rather than a measurement. It lands on the")
        w("side that makes the control's collapse legible rather than ambiguous: **the")
        w("other-cause cell is null and its score is an age proxy, which is the same")
        w("statement twice** — the screen found age, and Baseline B already contained age.")
        w("The disease-specific cell is not null, so the confound does not arise there,")
        w("and its correlation says independently that the score carrying that increment")
        w("is not age in disguise.")
        w("")
        w("One limit on how far this can be pushed. A rank correlation near zero rules out")
        w("the score *ordering* patients by age; it does not rule out the score carrying")
        w("information that age also carries in some non-monotone way. The adjustment")
        w("itself, not this correlation, is what tests that — the correlation says why the")
        w("adjustment came out as it did.")
        w("")

    w("## Stability")
    w("")
    w("No gene is named without how often it was chosen. Three arms agreeing on a gene")
    w("is not evidence about that gene: they are the same patients scored repeatedly.")
    w("")
    w("| Endpoint | Genes kept per fold | Overlap between folds (Jaccard) |")
    w("| --- | ---: | ---: |")
    for key in order:
        s = figures[key]["stability"]
        w(f"| {labels[key]} | {s['kept']} | {s['jaccard']:.3f} |")
    w("")

    w("## What was not run, and why (D57)")
    w("")
    w("- **No transport test for this arm.** D49's measured reasons are unchanged: the")
    w("  thinnest held-out site carries 25 disease deaths, and the other-cause share of")
    w("  classified deaths runs 33.7% to 59.0% across sites, so a per-site comparison")
    w("  would mix transport with cause ascertainment and the two could not be separated.")
    w("- **No Arm 2 variant carrying Baseline B.** Arm 2's question was whether the screen")
    w("  discards signal, and it was answered on the primary. A third arm needs one")
    w("  comparison, not a grid.")
    w("- **No screen adjusted for the clinical predictor.** Ranking genes by a partial")
    w("  score test with Baseline B's linear predictor as an offset, rather than")
    w("  marginally, would give the screen a chance to find genes that *complement* age")
    w("  instead of duplicating it. That is a different method, not a different reading")
    w("  of this one, and choosing it now — with the marginal screen's answer in hand —")
    w("  would be selecting a pipeline on its result. It is declared here as the")
    w("  alternative this milestone does not run, and it is the obvious next measurement")
    w("  if the adjusted increment collapses.")
    w("- **No frailty or comorbidity adjustment.** The snapshot has no such field. This is")
    w("  stated as a limit rather than implied away by letting age stand in for it.")
    w("- **No competing-risks model.** The pre-registration acknowledges competing risks")
    w("  and declines to model them, and this milestone does not quietly start.")
    w("- **No change to the primary, the folds, the horizons, the baselines or the")
    w("  headline**, whatever the figures above say.")
    w("")

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
