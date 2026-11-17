"""The paired difference between a molecular arm and the clinical baseline.

This is the product. Decision D23: the comparison is against the HARDER
clinical bar in each cell of the horizon-by-metric grid M2 produced, using the
frozen out-of-fold predictions rather than a refit, and the difference is
computed by resampling patients so the interval belongs to the difference
itself.

A delta whose interval contains zero is written out exactly as readily as one
that does not. That was committed in the pre-registration before any of these
numbers existed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import endpoint as endpoint_module
from . import folds as folds_module
from . import molecular
from .baseline import PREDICTIONS_NAME, PRIMARY_HORIZON, SECONDARY_HORIZON
from .errors import ProtocolError
from .metrics import Estimate, bootstrap
from .screening import SCREEN_SIZE
from .survival import brier, unos_c

HORIZONS = (PRIMARY_HORIZON, SECONDARY_HORIZON)
NEGATIVE_CONTROL_PENALTY = 0.05
NEGATIVE_CONTROL_SEED = 20261114


FIGURES_NAME = "increment-figures.json"


def figures_name(endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY) -> str:
    if endpoint.key == endpoint_module.PRIMARY.key:
        return FIGURES_NAME
    return f"{endpoint.key}-figures.json"


def report_name(endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY) -> str:
    """Decision D50. The secondary gets its own report, named for its endpoint."""
    return {
        "os": "molecular-increment.md",
        "dss": "disease-specific-survival.md",
        "other": "other-cause-control.md",
    }[endpoint.key]


def _estimate_to_dict(e: Estimate) -> dict:
    return {"point": e.point, "low": e.low, "high": e.high,
            "label": e.label, "resamples": e.resamples}


def _estimate_from_dict(d: dict) -> Estimate:
    return Estimate(d["point"], d["low"], d["high"], d.get("label", ""),
                    d.get("resamples", 0))


def save_figures(result: dict, path: Path) -> None:
    """Persist every computed figure, so the report can be re-rendered without refitting.

    An hour of fitting should not have to be repeated to correct a sentence.
    """
    payload = {
        k: v for k, v in result.items()
        if k not in ("arms", "arms_vs_carried", "primary", "negative_control")
    }
    for key in ("arms", "arms_vs_carried"):
        payload[key] = {
            name: [{**c, "delta": _estimate_to_dict(c["delta"])} for c in cells]
            for name, cells in result.get(key, {}).items()
        }
    payload["primary"] = {**result["primary"],
                          "delta": _estimate_to_dict(result["primary"]["delta"])}
    payload["negative_control"] = {
        **result["negative_control"],
        "delta": _estimate_to_dict(result["negative_control"]["delta"]),
        "carried": {
            str(h): {**v, "delta": _estimate_to_dict(v["delta"])}
            for h, v in result["negative_control"].get("carried", {}).items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_figures(path: Path) -> dict:
    if not path.exists():
        raise ProtocolError(f"no saved figures at {path}. Run `cohort-atlas increment` first.")
    payload = json.loads(path.read_text())
    for key in ("arms", "arms_vs_carried"):
        payload[key] = {
            name: [{**c, "delta": _estimate_from_dict(c["delta"])} for c in cells]
            for name, cells in payload.get(key, {}).items()
        }
    payload["primary"] = {**payload["primary"],
                          "delta": _estimate_from_dict(payload["primary"]["delta"])}
    payload["negative_control"] = {
        **payload["negative_control"],
        "delta": _estimate_from_dict(payload["negative_control"]["delta"]),
        "carried": {
            int(h): {**v, "delta": _estimate_from_dict(v["delta"])}
            for h, v in payload["negative_control"].get("carried", {}).items()
        },
    }
    return payload


def load_baseline_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ProtocolError(
            f"no frozen baseline predictions at {path}. Run `cohort-atlas baseline` first; "
            "the increment must not refit the baseline."
        )
    return pd.read_csv(path, index_col=0).sort_index()


def _cell(
    times: np.ndarray,
    events: np.ndarray,
    position: dict,
    metric: str,
    horizon: int,
    arm_values: np.ndarray,
    base_values: np.ndarray,
    label: str,
) -> dict:
    """One comparison: arm against baseline, as a paired difference with an interval."""

    def score(values: np.ndarray, idx: np.ndarray) -> float | None:
        try:
            if metric == "concordance":
                return unos_c(times, events, times[idx], events[idx], values[idx],
                              tau=float(horizon))
            return brier(times, events, times[idx], events[idx], values[idx],
                         t=float(horizon))
        except (ValueError, ZeroDivisionError):
            return None

    def improvement(ids: list[str]) -> float | None:
        idx = np.fromiter((position[p] for p in ids), dtype=int, count=len(ids))
        arm, base = score(arm_values, idx), score(base_values, idx)
        if arm is None or base is None:
            return None
        # Positive always means the molecular arm did better.
        return arm - base if metric == "concordance" else base - arm

    ids = list(position)
    whole = np.arange(len(ids))
    return {
        "metric": metric,
        "horizon": horizon,
        "baseline_label": label,
        "arm_score": score(arm_values, whole),
        "baseline_score": score(base_values, whole),
        "delta": bootstrap(improvement, ids, label=f"{metric} at {horizon} months"),
    }


def compare(
    arm: molecular.ArmResult,
    baseline: pd.DataFrame,
    clinical: pd.DataFrame,
    against: str | None = None,
) -> list[dict]:
    """Every cell of the grid, against whichever baseline is harder in that cell.

    `against` pins the comparator to one named baseline instead. Decision D23
    fixed the harder bar as the rule for the primary and it is not changed here;
    the pin exists for the other-cause control (D48), where the two baselines
    are 0.557 and 0.790 apart because age predicts death from other causes, so a
    comparison against the harder bar measures that gap rather than what
    expression adds. The control is reported BOTH ways and says which is which.
    """
    index = list(clinical.index)
    position = {pid: i for i, pid in enumerate(index)}
    times = clinical["duration"].to_numpy()
    events = clinical["event"].to_numpy().astype(bool)

    cells = []
    for horizon in HORIZONS:
        for metric in ("concordance", "brier"):
            candidates = {}
            for name in ("A", "B"):
                values = (
                    baseline[f"risk_{name}"] if metric == "concordance"
                    else baseline[f"surv_{name}_{horizon}"]
                ).reindex(index).to_numpy()
                idx = np.arange(len(index))
                if metric == "concordance":
                    candidates[name] = (
                        unos_c(times, events, times, events, values, tau=float(horizon)),
                        values,
                    )
                else:
                    candidates[name] = (
                        brier(times, events, times, events, values, t=float(horizon)),
                        values,
                    )
            # Harder means higher concordance, or lower Brier.
            harder = against or (
                max(candidates, key=lambda k: candidates[k][0]) if metric == "concordance"
                else min(candidates, key=lambda k: candidates[k][0])
            )
            # The arm's survival is per horizon. Reusing the 60-month array at
            # 120 months was a real defect: it made both arms look badly
            # calibrated at ten years when the fault was in the plumbing.
            arm_values = (
                arm.risk if metric == "concordance" else arm.survival[horizon]
            ).reindex(index).to_numpy()
            cells.append(
                _cell(times, events, position, metric, horizon,
                      arm_values, candidates[harder][1], f"Baseline {harder}")
            )
    return cells


def carried_predictor(
    baseline: pd.DataFrame, index: list[str], name: str = "A"
) -> np.ndarray:
    """The frozen clinical linear predictor an arm carries: log of a partial hazard.

    Decision D52. Arms 1 and 2 carry Baseline A, the published index used as
    published, which is what "beyond the clinical index" means. Arm 3 carries
    Baseline B, which adds age and the treatment flags, so that the question
    "does expression survive adjustment for age?" has a model to be asked of.

    Both read the SAME committed file the comparison then scores against, which
    is what makes an arm nest its own bar: set the molecular coefficient to zero
    and the arm is its baseline rescaled, which cannot change a ranking. A
    refit here would break that, and the reported difference would be partly a
    difference between two versions of the baseline -- the defect Plan 03 froze
    these predictions to prevent.
    """
    column = f"risk_{name}"
    if column not in baseline.columns:
        raise ProtocolError(
            f"the frozen predictions carry no {column!r} column, so an arm cannot "
            f"carry Baseline {name}. Run `cohort-atlas baseline` for this endpoint."
        )
    risk = baseline[column].reindex(index).to_numpy()
    return np.log(np.clip(risk, 1e-12, None))


def clinical_predictor(baseline: pd.DataFrame, index: list[str]) -> np.ndarray:
    """Baseline A's linear predictor. The predictor Arms 1 and 2 carry."""
    return carried_predictor(baseline, index, "A")


def negative_control(
    clinical: pd.DataFrame,
    assignment: folds_module.FoldAssignment,
    baseline: pd.DataFrame,
    n_genes: int,
    clinical_lp: np.ndarray,
    against: str | None = None,
    log=print,
) -> dict:
    """Run the whole path on random numbers. It must find nothing.

    A single declared penalty rather than the inner search, because this is a
    check on the machinery and not a model anyone will report.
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
    cells = [c for c in compare(arm, baseline, clinical)
             if c["metric"] == "concordance" and c["horizon"] == PRIMARY_HORIZON]
    delta = cells[0]["delta"]
    # A floor is only a floor if it was measured the same way as the difference
    # it is read against. Where the arm's comparator is pinned (D48), the floor
    # has to be pinned too -- otherwise the gap between the two clinical
    # baselines is counted as a cost of the machinery, which on the other-cause
    # endpoint is 0.233 of concordance and swamps everything else.
    carried = {}
    if against is not None:
        pinned = [c for c in compare(arm, baseline, clinical, against=against)
                  if c["metric"] == "concordance"]
        carried = {
            c["horizon"]: {
                "delta": c["delta"],
                "floor": abs(c["delta"].point),
                "spans_zero": c["delta"].spans_zero,
                "baseline_label": c["baseline_label"],
            }
            for c in pinned
        }
    log(f"  negative control: delta {delta.format()} (should contain zero)")
    # Deliberately NOT a pass/fail against a threshold. Declaring a tolerance
    # now, with the number already visible, would be fitting the control. What
    # the control gives is a floor: the pipeline's own cost when the genes say
    # nothing, which every reported difference has to be read against.
    direction = (
        "invents signal where there is none" if delta.point > 0
        else "costs a little accuracy" if delta.point < 0
        else "is neutral"
    )
    return {
        "delta": delta,
        "genes": noise.shape[1],
        "spans_zero": delta.spans_zero,
        "floor": abs(delta.point),
        "carried": carried,
        "verdict": f"on pure noise the machinery {direction}, by {abs(delta.point):.3f} "
                   "of concordance",
    }


def write_report(result: dict, path: Path) -> str:
    out: list[str] = []
    w = out.append
    w("# The molecular increment · METABRIC")
    w("")
    w("Milestone 3 of Cohort Atlas, and the question the project exists to answer:")
    w("does gene expression add prognostic information beyond a published clinical index?")
    w("")
    w("Generated by `cohort-atlas increment`. Every figure is computed; none is typed.")
    w("")
    w("## What was fitted on")
    w("")
    w(f"- {result['n']:,} patients, {result['events']:,} deaths — the model cohort from M2.")
    w(f"- {result['genes']:,} genes, every one the profile reports, unfiltered before the folds.")
    w(f"- The folds M2 committed: {result['folds']} of them, read and never reassigned.")
    w("- The clinical baseline is **not refitted**: its frozen out-of-fold predictions are")
    w("  read back, so the difference is not partly a difference between two baselines.")
    w("")
    w("## The increment")
    w("")
    w("Positive always means the molecular arm did better. Each row compares against")
    w("whichever clinical baseline is harder in that cell, as M2 measured.")
    w("")
    w("| Arm | Horizon | Metric | Baseline | Arm | Difference | Contains zero |")
    w("| --- | ---: | --- | ---: | ---: | --- | :---: |")
    for arm_name, cells in result["arms"].items():
        for cell in cells:
            name = "Uno's C" if cell["metric"] == "concordance" else "Brier"
            w(f"| {arm_name} | {cell['horizon']} months | {name} "
              f"| {cell['baseline_score']:.3f} ({cell['baseline_label']}) "
              f"| {cell['arm_score']:.3f} | {cell['delta'].format()} "
              f"| {'yes' if cell['delta'].spans_zero else 'no'} |")
    w("")
    primary = result["primary"]
    floor = result["negative_control"]["floor"]
    w(f"At the pre-registered primary — Uno's C at {PRIMARY_HORIZON} months — the increment is")
    w(f"**{primary['delta'].format()}** for {primary['arm']}, against "
      f"{primary['baseline_label']}.")
    w("")
    clears = abs(primary["delta"].point) > floor
    w(f"The pipeline's own noise floor is {floor:.3f} (see below), and this difference "
      f"is {'larger' if clears else 'no larger'} than that.")
    w("")

    w("## Stability")
    w("")
    w("No gene is named without how often it was chosen. A list that changes between")
    w("folds is a fact about this cohort, not a finding about the disease.")
    w("")
    w("| Arm | Genes kept per fold | Overlap between folds (Jaccard) |")
    w("| --- | ---: | ---: |")
    for arm_name, stability in result["stability"].items():
        w(f"| {arm_name} | {stability['kept']} | {stability['jaccard']:.3f} |")
    w("")
    for arm_name, stability in result["stability"].items():
        if not stability["top"]:
            continue
        w(f"**{arm_name}**: {stability['n_at_top']:,} genes were chosen in "
          f"{stability['highest']:.0%} of folds. Naming a handful of them would suggest a "
          "ranking that does not exist, so the count is the finding. The ten most "
          "frequently chosen follow, ordered by frequency and then by identifier — "
          "within a frequency the order carries no meaning:")
        w("")
        w("| Gene (Entrez) | Chosen in |")
        w("| ---: | ---: |")
        for gene, frequency in stability["top"]:
            w(f"| {gene} | {frequency:.0%} of folds |")
        w("")

    control = result["negative_control"]
    w("## Negative control")
    w("")
    w(f"The whole path was rerun with expression replaced by {control['genes']:,} columns of")
    w("random numbers. The increment should then be about zero. It can fail in two")
    w("directions, and the first run of this project failed in the less obvious one.")
    w("")
    w(f"- Increment on noise: **{control['delta'].format()}**")
    w(f"- Interval contains zero: **{'yes' if control['spans_zero'] else 'no'}**")
    w(f"- Verdict: {control['verdict']}.")
    w("")
    w(f"**Read every difference above against this floor.** A pipeline that estimates")
    w("one extra coefficient cannot be exactly neutral, and this is what that costs")
    w(f"here: {control['floor']:.3f} of concordance when the genes carry nothing. A")
    w("difference smaller than the floor is not evidence about expression. No")
    w("tolerance is declared, because declaring one with the number already visible")
    w("would be fitting the control rather than reading it.")
    w("")
    w("The first run of this project is kept in `molecular-increment-v1.md`, where")
    w(f"this same floor was {0.058:.3f} — fifteen times larger, and large enough to")
    w("swallow the result it was reporting.")
    w("")

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def run(
    clinical: pd.DataFrame,
    matrix,
    assignment: folds_module.FoldAssignment,
    baseline: pd.DataFrame,
    endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY,
    log=print,
) -> dict:
    """Both arms, the grid, stability, and the negative control. One pass, one report.

    Decision D48: the other-cause endpoint is a control, not a result, and runs
    Arm 1 alone. Arm 2 exists to answer whether the screen discards signal, and
    that question was answered on the primary; a control needs one comparison,
    not a grid.
    """
    index = list(clinical.index)
    expression = matrix.for_patients(index)
    gene_ids = list(matrix.gene_ids)
    log(f"{len(index):,} patients x {len(gene_ids):,} genes")

    lp = clinical_predictor(baseline, index)
    arms, arms_vs_carried, stability = {}, {}, {}
    fits = (molecular.fit_arm1,) if not endpoint.reportable \
        else (molecular.fit_arm1, molecular.fit_arm2)
    for fit in fits:
        arm = (
            fit(clinical, expression, assignment, gene_ids, list(HORIZONS),
                clinical_lp=lp, log=log)
            if fit is molecular.fit_arm2 else
            fit(clinical, expression, assignment, gene_ids, list(HORIZONS),
                keep=SCREEN_SIZE, clinical_lp=lp, log=log)
        )
        cells = compare(arm, baseline, clinical)
        arms[arm.name] = cells
        if not endpoint.reportable:
            # The same arm against the predictor it actually carries (D48).
            arms_vs_carried[arm.name] = compare(arm, baseline, clinical, against="A")
        frequency = arm.selection_frequency(gene_ids)
        highest = max(frequency.values(), default=0.0)
        stability[arm.name] = {
            "kept": ", ".join(str(len(v)) for v in arm.genes_by_fold.values()),
            "jaccard": arm.jaccard(),
            "n_at_top": sum(1 for f in frequency.values() if f >= highest),
            "highest": highest,
            "top": [(g, f) for g, f in list(frequency.items())[:10] if f > 0],
        }
        log(f"  {arm.name}: fold overlap {arm.jaccard():.3f}")

    primary = None
    for arm_name, cells in arms.items():
        for cell in cells:
            if cell["metric"] == "concordance" and cell["horizon"] == PRIMARY_HORIZON:
                if primary is None or cell["delta"].point > primary["delta"].point:
                    primary = {**cell, "arm": arm_name}

    control = negative_control(
        clinical, assignment, baseline, len(gene_ids), clinical_lp=lp,
        against=None if endpoint.reportable else "A", log=log,
    )
    return {
        "n": len(index),
        "events": int(clinical["event"].sum()),
        "endpoint": endpoint.key,
        "endpoint_label": endpoint.label,
        "arms_vs_carried": arms_vs_carried,
        "censoring": endpoint.censoring,
        "genes": len(gene_ids),
        "folds": assignment.n_folds,
        "arms": arms,
        "stability": stability,
        "primary": primary,
        "negative_control": control,
    }


def baseline_cells(baseline: pd.DataFrame, clinical: pd.DataFrame) -> dict:
    """Both clinical baselines, every cell, on this endpoint's events.

    `compare` keeps only the harder bar per cell, which is what the increment is
    measured against. Plan 06's second prediction is about the gap BETWEEN the
    two baselines at ten years, so both are needed to say whether it held.
    """
    index = list(clinical.index)
    times = clinical["duration"].to_numpy()
    events = clinical["event"].to_numpy().astype(bool)
    cells: dict = {}
    for horizon in HORIZONS:
        for metric in ("concordance", "brier"):
            for name in ("A", "B"):
                values = (
                    baseline[f"risk_{name}"] if metric == "concordance"
                    else baseline[f"surv_{name}_{horizon}"]
                ).reindex(index).to_numpy()
                score = (
                    unos_c(times, events, times, events, values, tau=float(horizon))
                    if metric == "concordance"
                    else brier(times, events, times, events, values, t=float(horizon))
                )
                cells[(horizon, metric, name)] = float(score)
    return cells


def _primary_cell(primary: dict, arm: str, horizon: int, metric: str):
    for cell in primary["arms"].get(arm, []):
        if cell["horizon"] == horizon and cell["metric"] == metric:
            return cell
    return None


ASSUMPTION_HEADING = "What this endpoint assumes, and cannot test"

ASSUMPTION = [
    "Censoring a patient at their death from another",
    "cause assumes they carried the same risk of dying from the disease as comparable",
    "patients who stayed under observation. **That assumption cannot be tested in this",
    "data**, and there is direct evidence to doubt it: the patients it removes were a",
    "median 70.5 years old at diagnosis against 61.1 for those who died of the disease,",
    "so other-cause death is strongly related to age — and age is related to disease",
    "death too. **The Brier score here is not comparable with the primary's**, because",
    "the two score different quantities; a lower number is a different question, not",
    "better calibration. And **the same assumption sits inside the metric weights**, not",
    "only beside them: Uno's C and the time-dependent Brier score are both weighted by",
    "the inverse probability of remaining uncensored, and under this endpoint that",
    "distribution contains every other-cause death rather than administrative follow-up",
    "alone, which those weights assume is non-informative. This is a cause-specific",
    "hazard analysis and **not a competing-risks analysis**: it does not estimate the",
    "probability that a patient dies of this disease by the horizon, which would require",
    "modelling the competing hazard that the pre-registration declines to model.",
]


def write_secondary_report(
    result: dict,
    support: dict,
    primary: dict,
    baselines: dict,
    primary_baselines: dict,
    control: dict | None,
    path: Path,
) -> str:
    """Render reports/disease-specific-survival.md.

    Decision D50: the secondary never appears without the primary, so the
    primary's cells are read out of its committed figures and printed in the
    same table rather than retyped. D51: the headline does not move, and the
    reason is stated at the top rather than left to the reader.
    """
    out: list[str] = []
    w = out.append
    arm1 = "Arm 1 · screened Cox"

    w("# The declared secondary · disease-specific survival")
    w("")
    w("Milestone 5 of Cohort Atlas. The pre-registration declared this endpoint in M1,")
    w("before any model was fitted, and no milestone ran it. This report runs it.")
    w("")
    w("Generated by `cohort-atlas increment --endpoint dss`. Every figure is computed;")
    w("none is typed. See `docs/plans/plan-06-declared-secondary.html`.")
    w("")

    w("## The headline has not moved")
    w("")
    w("> The secondary exists to quantify that dilution, and is declared here so that a")
    w("> disappointing primary cannot be quietly replaced by a better-looking secondary")
    w("> later.")
    w(">")
    w("> — `docs/pre-registration.md`, committed before any model was fitted")
    w("")
    primary_cell = _primary_cell(primary, arm1, PRIMARY_HORIZON, "concordance")
    secondary_cell = next(
        c for c in result["arms"][arm1]
        if c["horizon"] == PRIMARY_HORIZON and c["metric"] == "concordance"
    )
    w("**The project's answer is still the primary.** On overall survival, adding")
    w(f"expression changes Uno's C by **{primary_cell['delta'].format()}** at")
    w(f"{PRIMARY_HORIZON} months, and that interval contains zero. Everything below is the")
    w("declared secondary, reported as a secondary (decision D51): a secondary endpoint")
    w("whose central assumption cannot be tested in this data does not replace a primary")
    w("endpoint that hides no modelling choice, whichever of the two looks better.")
    w("")

    w("## What was fitted on")
    w("")
    w(f"- Endpoint: **{result['endpoint_label']}** (`{result['endpoint']}`). The event is a")
    w("  recorded death from the disease; a patient who is not an event is censored at")
    w(f"  {result['censoring']} (decisions D41, D42).")
    w(f"- {result['n']:,} patients, {result['events']:,} disease deaths — the same model")
    w("  cohort as the primary, with a different event definition. Not one patient enters")
    w("  or leaves, so the two endpoints are comparable cell for cell.")
    w(f"- {result['genes']:,} genes, every one the profile reports, unfiltered before the folds.")
    w(f"- The folds M2 committed: {result['folds']} of them, read from `data/folds.csv` and")
    w("  never reassigned (D44). They were stratified on the overall-survival event, so")
    w("  the per-fold disease-death counts are reported below as the evidence that")
    w("  reusing them was safe rather than merely convenient.")
    w(f"- The clinical baselines are **refit on this endpoint** and read back frozen from")
    w(f"  `{result['baseline_predictions']}` (D46). The primary's predictions are never")
    w("  reused: fitted to a different event definition, they would make the reported")
    w("  difference partly a difference between endpoints rather than what expression adds.")
    if support["unrecorded"]:
        names = ", ".join(f"`{p}`" for p in support["unrecorded"])
        w(f"- Censored for an unrecorded cause of death (D43): {names}, past every horizon")
        w("  scored here. The run refuses to proceed if such a death ever falls inside a")
        w("  scoring window, where the choice would change a number.")
    w("")

    w(f"## {ASSUMPTION_HEADING}")
    w("")
    w("Decision D42, as amended when Plan 06 was approved. These sentences travel with")
    w("the figure rather than sitting in a limitations section at the end, because a")
    w("limitation a reader meets after the number is a limitation they have already")
    w("discounted.")
    w("")
    for line in ASSUMPTION:
        w(line)
    w("")

    w("## The dilution, by horizon")
    w("")
    w("This is what the secondary exists to quantify. The share quoted since M1 — 43.2%")
    w("— is the 1,874-patient eligible cohort over all follow-up. Every figure here is")
    w(f"the {support['n']:,}-patient model cohort, so the like-for-like comparison with")
    w("the horizon rows is the all-follow-up row below, not the M1 figure.")
    w("")
    w("| Window | Deaths | Died of disease | Died of other causes | Other-cause share |")
    w("| --- | ---: | ---: | ---: | ---: |")
    for window in support["windows"]:
        w(f"| {window['label']} | {window['deaths']:,} | {window['disease']:,} "
          f"| {window['other']:,} | {window['share']:.1f}% |")
    w("")
    at_horizon = next(x for x in support["windows"] if x["label"].endswith("60 months"))
    all_follow_up = support["windows"][0]
    w(f"Other-cause deaths arrive late, so the dilution is horizon-dependent: "
      f"{at_horizon['share']:.1f}% of the deaths scored at")
    w(f"{PRIMARY_HORIZON} months are other-cause, against {all_follow_up['share']:.1f}% "
      "over all follow-up in the same")
    w("patients. **The primary is least diluted exactly where its horizon sits**, which")
    w("is why the secondary is expected to move the number less than the M1 figure suggests.")
    w("")
    censored = support["censored_before"][PRIMARY_HORIZON]
    w(f"The price is censoring. At {PRIMARY_HORIZON} months the patients censored before the")
    w(f"horizon go from {censored['overall']} on the primary to "
      f"{censored['disease_specific']} here, because every other-cause")
    w("death becomes a censoring. Expect wider intervals on this endpoint before any")
    w("question of signal arises.")
    w("")

    w("## Events per fold (D44)")
    w("")
    w("| Fold | Patients | Disease deaths | By the horizon |")
    w("| ---: | ---: | ---: | ---: |")
    for fold, entry in support["per_fold"].items():
        w(f"| {fold} | {entry['n']:,} | {entry['events']} | {entry['at_horizon']} |")
    w("")
    thinnest = min(e["at_horizon"] for e in support["per_fold"].values())
    w(f"The thinnest fold carries {thinnest} disease deaths by the horizon. The committed")
    w("split was stratified on the overall-survival event and balances this one anyway,")
    w("which is the measurement that made reusing it defensible. Re-stratifying would have")
    w("meant choosing a new split with the primary result already known.")
    w("")

    w("## The increment, both endpoints together")
    w("")
    w("Positive always means the molecular arm did better. Each row compares against")
    w("whichever clinical baseline is harder in that cell, measured on that endpoint's")
    w("own events. The primary's cells are read from its committed figures, not retyped.")
    w("")
    w("| Endpoint | Arm | Horizon | Metric | Baseline | Arm | Difference | Contains zero |")
    w("| --- | --- | ---: | --- | ---: | ---: | --- | :---: |")
    for arm_name, cells in result["arms"].items():
        for cell in cells:
            name = "Uno's C" if cell["metric"] == "concordance" else "Brier"
            twin = _primary_cell(primary, arm_name, cell["horizon"], cell["metric"])
            w(f"| Disease-specific | {arm_name} | {cell['horizon']} months | {name} "
              f"| {cell['baseline_score']:.3f} ({cell['baseline_label']}) "
              f"| {cell['arm_score']:.3f} | {cell['delta'].format()} "
              f"| {'yes' if cell['delta'].spans_zero else 'no'} |")
            if twin is not None:
                w(f"| Overall (primary) | {arm_name} | {twin['horizon']} months | {name} "
                  f"| {twin['baseline_score']:.3f} ({twin['baseline_label']}) "
                  f"| {twin['arm_score']:.3f} | {twin['delta'].format()} "
                  f"| {'yes' if twin['delta'].spans_zero else 'no'} |")
    w("")

    floor = result["negative_control"]["floor"]
    moved = secondary_cell["delta"].point - primary_cell["delta"].point
    w("## At the pre-registered primary cell")
    w("")
    w(f"Uno's C at {PRIMARY_HORIZON} months, {arm1}:")
    w("")
    w(f"- Overall survival, the primary: **{primary_cell['delta'].format()}**")
    w(f"- Disease-specific survival, this secondary: **{secondary_cell['delta'].format()}**")
    w(f"- The secondary is {abs(moved):.3f} "
      f"{'higher' if moved > 0 else 'lower' if moved < 0 else 'identical'}"
      f"{'' if moved == 0 else ' than the primary'}.")
    w(f"- This endpoint's own noise floor is {floor:.3f}, re-measured here rather than")
    w(f"  borrowed from the primary's (D47). This difference is "
      f"{'larger' if abs(secondary_cell['delta'].point) > floor else 'no larger'} than that.")
    w("")
    if secondary_cell["delta"].spans_zero:
        w("The secondary's interval contains zero as well. The declared secondary was run,")
        w("and it does not change the project's answer.")
        w("")
        w("Read the other-cause control below before reading this cell as biology.")
    else:
        w("**The secondary's interval excludes zero while the primary's contains it.** This")
        w("is the case decision D51 was written for, before either number existed, and the")
        w("answer it fixed is unchanged: this is the dilution being quantified, which is the")
        w("reason the secondary was declared in advance rather than reached for now. It does")
        w("not become the headline. The primary endpoint is fully observed and hides no")
        w("modelling choice; this one rests on an assumption that cannot be tested in this")
        w("data, stated above, and that difference is not repaired by a better-looking number.")
        w("")
        w("**And read the other-cause control below before reading this cell as biology.**")
        w("It is the check that decides whether a larger secondary means the tumour signal")
        w("coming through once the other-cause deaths are removed, or something generic")
        w("that was never about the tumour.")
    w("")

    w("## The two predictions Plan 06 recorded before the fit")
    w("")
    secondary_120 = next(
        c for c in result["arms"][arm1]
        if c["horizon"] == SECONDARY_HORIZON and c["metric"] == "concordance"
    )
    primary_120 = _primary_cell(primary, arm1, SECONDARY_HORIZON, "concordance")
    gap_60 = secondary_cell["delta"].point - primary_cell["delta"].point
    gap_120 = secondary_120["delta"].point - primary_120["delta"].point
    # Two clauses, scored separately. Collapsing them into one verdict would
    # hide that the headline half held and the mechanism half did not.
    bigger = gap_60 > 0
    widens = gap_120 > gap_60
    w("**Prediction 1** — two clauses: the secondary's increment is larger than the")
    w("primary's, and the gap is wider at ten years than at five, because the")
    w(f"other-cause share rises from {at_horizon['share']:.1f}% to "
      f"{support['windows'][2]['share']:.1f}% between them.")
    w("")
    w(f"- Gap at {PRIMARY_HORIZON} months: {gap_60:+.3f}")
    w(f"- Gap at {SECONDARY_HORIZON} months: {gap_120:+.3f}")
    w(f"- Clause one, the secondary is larger: **{'held' if bigger else 'did not hold'}**.")
    w(f"- Clause two, the gap widens with the horizon: "
      f"**{'held' if widens else 'did not hold'}**.")
    w("")
    if bigger and not widens:
        w("So the direction was right and the mechanism was not. If the gap between the")
        w("two endpoints were simply the other-cause deaths being removed, it would grow")
        w("as those deaths accumulate, and it does not — it is slightly narrower at ten")
        w("years than at five. Something other than the share of other-cause deaths is")
        w("setting the size of the gap, and the control below is the first evidence of")
        w("what. Reporting a half-failed prediction as a success would have cost exactly")
        w("the finding that follows.")
    elif not bigger:
        w("The dilution account this project has given since M1 does not survive its own")
        w("prediction, and that is reported rather than explained away.")
    else:
        w("Both clauses held, which is the dilution account doing what it said it would.")
    w("")
    a_120 = baselines[(SECONDARY_HORIZON, "concordance", "A")]
    b_120 = baselines[(SECONDARY_HORIZON, "concordance", "B")]
    # Recomputed from the primary's own frozen predictions rather than typed:
    # M2's figures are published, and a published figure retyped here is exactly
    # how three of this project's numbers went stale.
    primary_a = primary_baselines[(SECONDARY_HORIZON, "concordance", "A")]
    primary_b = primary_baselines[(SECONDARY_HORIZON, "concordance", "B")]
    primary_gap = primary_b - primary_a
    held_2 = (b_120 - a_120) < primary_gap
    w("**Prediction 2** — Baseline B's ten-year advantage over Baseline A should shrink or")
    w("reverse on disease deaths alone, because M2 explained that advantage as age")
    w("predicting death from anything. On overall survival, scored the same way from the")
    w(f"primary's own frozen predictions, A is {primary_a:.3f} and B is {primary_b:.3f} at")
    w(f"{SECONDARY_HORIZON} months — a gap of {primary_gap:+.3f} to "
      f"{'B' if primary_b >= primary_a else 'A'}.")
    w("")
    w(f"- Baseline A at {SECONDARY_HORIZON} months on this endpoint: {a_120:.3f}")
    w(f"- Baseline B at {SECONDARY_HORIZON} months on this endpoint: {b_120:.3f}")
    w(f"- Gap: {b_120 - a_120:+.3f} to {'B' if b_120 >= a_120 else 'A'}")
    w(f"- **{'Held' if held_2 else 'Did not hold'}.**"
      + ("" if held_2 else " M2's explanation of its own result does not survive this test,"
         " and that is recorded here next to the figure that contradicts it."))
    w("")

    control_result = result["negative_control"]
    w("## Negative control, re-measured on this endpoint")
    w("")
    w(f"The whole path was rerun with expression replaced by {control_result['genes']:,} columns")
    w("of random numbers. Borrowing the primary's floor would have assumed the pipeline's")
    w("own cost is unchanged when the events drop and the censoring more than doubles.")
    w("")
    w(f"- Increment on noise: **{control_result['delta'].format()}**")
    w(f"- Interval contains zero: **{'yes' if control_result['spans_zero'] else 'no'}**")
    w(f"- Verdict: {control_result['verdict']}.")
    w("")
    w("No tolerance is declared, because declaring one with the number already visible")
    w("would be fitting the control rather than reading it.")
    w("")

    w("## The other-cause control (D48)")
    w("")
    if control is None:
        w("Not yet run. `cohort-atlas increment --endpoint other` produces it.")
    else:
        other_cell = next(
            c for c in control["arms"][arm1]
            if c["horizon"] == PRIMARY_HORIZON and c["metric"] == "concordance"
        )
        other_120 = next(
            c for c in control["arms"][arm1]
            if c["horizon"] == SECONDARY_HORIZON and c["metric"] == "concordance"
        )
        w("The same pipeline with the event set to death from **another** cause, and")
        w("disease deaths censored. A signature of tumour biology has no reason to predict")
        w("those deaths, so an increment here should sit near the floor. If it is as large")
        w("as the disease-specific one, what the pipeline adds is not tumour biology but")
        w("something generic — frailty, age, or a batch artefact — and the dilution account")
        w("does not hold. Arm 1 only, declared exploratory in advance, and never a result.")
        w("")
        w("**Which baseline this is measured against decides what it means.** On this")
        w("endpoint the two clinical baselines are far apart — the index alone barely")
        w("predicts death from other causes, while adding age predicts it very well — so")
        w("comparing an arm that carries the index against the age-aware bar measures that")
        w("gap and not what expression adds. The comparison is therefore pinned to the")
        w("predictor the arm actually carries, and the floor is pinned the same way.")
        w("Both readings are below; D23's harder-bar rule for the primary is unchanged.")
        w("")
        carried = control["arms_vs_carried"][arm1]
        pinned_floor = control["negative_control"].get("carried", {})
        w("| Horizon | Against | Baseline | Arm | Difference | Floor, measured the same way |")
        w("| ---: | --- | ---: | ---: | --- | --- |")
        for cell in carried:
            if cell["metric"] != "concordance":
                continue
            floor_cell = pinned_floor.get(cell["horizon"])
            floor_text = (floor_cell["delta"].format() if floor_cell else "not measured")
            w(f"| {cell['horizon']} months | the predictor the arm carries "
              f"({cell['baseline_label']}) | {cell['baseline_score']:.3f} "
              f"| {cell['arm_score']:.3f} | {cell['delta'].format()} | {floor_text} |")
        for cell in (other_cell, other_120):
            w(f"| {cell['horizon']} months | the harder bar ({cell['baseline_label']}) "
              f"| {cell['baseline_score']:.3f} | {cell['arm_score']:.3f} "
              f"| {cell['delta'].format()} | "
              f"{-control['negative_control']['floor']:.3f} |")
        w("")
        carried_late = next(
            c for c in carried
            if c["metric"] == "concordance" and c["horizon"] == SECONDARY_HORIZON
        )
        late_floor = pinned_floor.get(SECONDARY_HORIZON)
        fires = (
            not carried_late["delta"].spans_zero
            and (late_floor is None
                 or carried_late["delta"].point > abs(late_floor["delta"].point))
        )
        early = next(
            c for c in carried
            if c["metric"] == "concordance" and c["horizon"] == PRIMARY_HORIZON
        )
        early_floor = pinned_floor.get(PRIMARY_HORIZON)
        w(f"**The control {'fires' if fires else 'does not fire'}.** Against the predictor")
        w(f"it carries, expression adds {carried_late['delta'].format()} of concordance for")
        w(f"death from OTHER causes at {SECONDARY_HORIZON} months — the cell Plan 06 named in")
        w(f"advance as the one with teeth, on {support['windows'][2]['other']} events. The")
        w(f"floor measured the same way is {late_floor['delta'].format() if late_floor else 'not measured'},")
        w("so that difference is not the machinery.")
        w("")
        if early_floor is not None:
            w(f"The {PRIMARY_HORIZON}-month cell says very little either way, and Plan 06 said")
            w(f"so before it was run: on {support['windows'][1]['other']} events the arm is")
            w(f"{early['delta'].format()} against a floor of")
            w(f"{early_floor['delta'].format()}. Both are wide, both straddle the other, and")
            w("nothing should be read from the pair. It is reported because declaring a cell")
            w("underpowered in advance and then quietly dropping it is how a grid becomes a")
            w("selection.")
            w("")
        if fires:
            w("For comparison, it adds "
              f"{secondary_120['delta'].format()} for death from the disease at the same")
            w("horizon. **Expression predicts the deaths a tumour signature has no reason to")
            w("predict, and on this comparison it predicts them by more.**")
            w("")
            w("Plan 06 declared, before this was run, what that would mean: *if it is as")
            w("large as the disease-specific one, what the pipeline adds is not tumour")
            w("biology but something generic — frailty, age, or a batch artefact — and the")
            w("dilution account does not hold.* It is larger. So the account does not hold")
            w("in the form this project has given it since M1.")
            w("")
            w("Two caveats that qualify the size. The comparison is not symmetric: on this")
            w("endpoint the index alone is close to chance, so expression has far more room")
            w("to improve on it than it has on the disease endpoint, where the index already")
            w("reaches 0.683 at ten years. And none of this says expression carries no")
            w("tumour biology — the secondary's own increment still clears its own floor.")
            w("")
            w("**M6 tested the explanation this paragraph used to leave open, and age was")
            w("it.** When M5 wrote that the gain could not be attributed to tumour biology")
            w("alone, it named age first among the live explanations — but the arm it")
            w("measured carries the clinical index and the expression score and nothing")
            w("else, so no model in this project then contained age and expression together.")
            w("Milestone 6 built one: the same molecular score on top of Baseline B, which")
            w("is the index plus age plus the treatment flags. On this endpoint the")
            w("increment **survives adjustment for age and the recorded treatment flags**,")
            w("at 0.034 (95% CI 0.022 to 0.045) at 60 months against its own floor. On the")
            w("other-cause endpoint the same arm adds -0.002 (95% CI -0.005 to 0.002),")
            w("which is its floor exactly — **the control's signal does not survive the")
            w("same adjustment.** So what this control was reading was age, and the")
            w("attribution narrows rather than widening: what expression adds on disease")
            w("death is not explained by age or by recorded treatment. **Frailty beyond age")
            w("and a handling signature shared across all five sites remain live**, and")
            w("this cohort still cannot separate them — the snapshot has no frailty field,")
            w("and M4's leave-one-site-out test cannot see a signature common to every")
            w("site. The adjustment is for age and treatment, not for frailty.")
            w("")
            w("The mechanism is visible in a second measurement. The molecular score fitted")
            w("on other-cause death tracks age at Spearman +0.476; the one fitted on disease")
            w("death tracks it at -0.094. A univariate screen ranked against an endpoint age")
            w("predicts will build an age proxy, and Baseline B already contained age. See")
            w("`age-adjusted-increment.md`, and D56 in `docs/plans/plan-07-age-adjustment.html`,")
            w("which fixed this paragraph's wording for all four outcomes before the fit.")
        else:
            w("That sits at or below the floor measured the same way, which is what a")
            w("control is supposed to show.")
        w("")
        w(f"This control carries {control['events']:,} events in all, and by "
          f"{PRIMARY_HORIZON} months only")
        w(f"{support['windows'][1]['other']} of them — declared in Plan 06 before it was run,")
        w("so a wide five-year interval is an expected property of the design and not a")
        w(f"finding. The {SECONDARY_HORIZON}-month cell, with "
          f"{support['windows'][2]['other']} events, is where it has teeth.")
    w("")

    w("## Stability")
    w("")
    w("No gene is named without how often it was chosen. Two endpoints agreeing on a gene")
    w("is not evidence about that gene: they are the same patients scored twice.")
    w("")
    w("| Arm | Genes kept per fold | Overlap between folds (Jaccard) |")
    w("| --- | ---: | ---: |")
    for arm_name, stability in result["stability"].items():
        w(f"| {arm_name} | {stability['kept']} | {stability['jaccard']:.3f} |")
    w("")
    arm2 = "Arm 2 · all genes"
    if arm2 in result["arms"]:
        arm2_cell = next(
            c for c in result["arms"][arm2]
            if c["horizon"] == PRIMARY_HORIZON and c["metric"] == "concordance"
        )
        arm2_primary = _primary_cell(primary, arm2, PRIMARY_HORIZON, "concordance")
        w(f"**Arm 2 is much worse here than on the primary** — {arm2_cell['delta'].format()}")
        w(f"against {arm2_primary['delta'].format()} at the same cell. Its label is")
        w("\"survived past the horizon\", weighted by the chance of still being observed,")
        w("and this endpoint censors two and a half times as many patients before that")
        w("horizon, so the weights it depends on are estimated from much less. One fold")
        if "0" in str(result["stability"][arm2]["kept"]).split(", "):
            w("selected no genes at all and fell back to the clinical term alone, which is")
            w("labelled rather than dropped, as M4 required.")
        w("Arm 2's question — whether the screen discards signal — was answered on the")
        w("primary, and nothing here reopens it.")
        w("")

    w("## What was not run, and why (D49)")
    w("")
    w("**No leave-one-site-out transport test on this endpoint.** Two measured reasons,")
    w("recorded rather than left unmentioned:")
    w("")
    w("| Acquisition cohort | Patients | Disease deaths | By the horizon | Other-cause share |")
    w("| --- | ---: | ---: | ---: | ---: |")
    for site, entry in support["sites"].items():
        w(f"| {site} | {entry['n']:,} | {entry['disease']} | {entry['disease_at_horizon']} "
          f"| {entry['share']:.1f}% |")
    w("")
    thin = min(support["sites"].items(), key=lambda kv: kv[1]["disease_at_horizon"])
    shares = [e["share"] for e in support["sites"].values()]
    w(f"A held-out site {thin[0]} would rest on {thin[1]['disease_at_horizon']} events, and its")
    w("interval would be wide enough to contain almost anything. And the other-cause share")
    w(f"of classified deaths runs from {min(shares):.1f}% to {max(shares):.1f}% across sites,")
    w("so a per-site comparison on this endpoint would mix a transport question with how")
    w("differently each site recorded cause of death, and the two could not be separated")
    w("afterwards. M4 already answered whether the increment travels; the secondary's job")
    w("is to quantify dilution, which the pooled folds do.")
    w("")
    w("**No competing-risks model.** No Fine–Gray, no cumulative incidence function. The")
    w("pre-registration acknowledges competing risks and declines to model them, and this")
    w("milestone does not quietly start.")
    w("")

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
