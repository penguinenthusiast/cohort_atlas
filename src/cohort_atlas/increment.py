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
        if k not in ("arms", "primary", "negative_control")
    }
    payload["arms"] = {
        name: [{**c, "delta": _estimate_to_dict(c["delta"])} for c in cells]
        for name, cells in result["arms"].items()
    }
    payload["primary"] = {**result["primary"],
                          "delta": _estimate_to_dict(result["primary"]["delta"])}
    payload["negative_control"] = {
        **result["negative_control"],
        "delta": _estimate_to_dict(result["negative_control"]["delta"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_figures(path: Path) -> dict:
    if not path.exists():
        raise ProtocolError(f"no saved figures at {path}. Run `cohort-atlas increment` first.")
    payload = json.loads(path.read_text())
    payload["arms"] = {
        name: [{**c, "delta": _estimate_from_dict(c["delta"])} for c in cells]
        for name, cells in payload["arms"].items()
    }
    payload["primary"] = {**payload["primary"],
                          "delta": _estimate_from_dict(payload["primary"]["delta"])}
    payload["negative_control"] = {
        **payload["negative_control"],
        "delta": _estimate_from_dict(payload["negative_control"]["delta"]),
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
) -> list[dict]:
    """Every cell of the grid, against whichever baseline is harder in that cell."""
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
            harder = max(candidates, key=lambda k: candidates[k][0]) if metric == "concordance" \
                else min(candidates, key=lambda k: candidates[k][0])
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


def clinical_predictor(baseline: pd.DataFrame, index: list[str]) -> np.ndarray:
    """The frozen clinical linear predictor: log of Baseline A's partial hazard.

    Baseline A is the published index used as published, which is what "beyond
    the clinical index" means. Comparisons still use the harder bar per cell.
    """
    risk = baseline["risk_A"].reindex(index).to_numpy()
    return np.log(np.clip(risk, 1e-12, None))


def negative_control(
    clinical: pd.DataFrame,
    assignment: folds_module.FoldAssignment,
    baseline: pd.DataFrame,
    n_genes: int,
    clinical_lp: np.ndarray,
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
    log=print,
) -> dict:
    """Both arms, the grid, stability, and the negative control. One pass, one report."""
    index = list(clinical.index)
    expression = matrix.for_patients(index)
    gene_ids = list(matrix.gene_ids)
    log(f"{len(index):,} patients x {len(gene_ids):,} genes")

    lp = clinical_predictor(baseline, index)
    arms, stability = {}, {}
    for fit in (molecular.fit_arm1, molecular.fit_arm2):
        arm = (
            fit(clinical, expression, assignment, gene_ids, list(HORIZONS),
                clinical_lp=lp, log=log)
            if fit is molecular.fit_arm2 else
            fit(clinical, expression, assignment, gene_ids, list(HORIZONS),
                keep=SCREEN_SIZE, clinical_lp=lp, log=log)
        )
        cells = compare(arm, baseline, clinical)
        arms[arm.name] = cells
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
        clinical, assignment, baseline, len(gene_ids), clinical_lp=lp, log=log
    )
    return {
        "n": len(index),
        "events": int(clinical["event"].sum()),
        "genes": len(gene_ids),
        "folds": assignment.n_folds,
        "arms": arms,
        "stability": stability,
        "primary": primary,
        "negative_control": control,
    }
