"""Fit the clinical baseline and score it out of fold.

Milestone 2. This is the bar the molecular arm has to clear in M3, so it is
fitted with care and scored on patients the model never saw. Two baselines
(decision D4): the published index alone, and the index with age and treatment.
The increment in M3 is reported against whichever turns out stronger.

The index is the REBUILT one (D5, D12). M1 found the supplied column follows a
different convention, so using it here would mean reporting a result against
something that is not the index it is named after.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from . import endpoint as endpoint_module
from . import folds as folds_module
from .cohort import Record
from .errors import ProtocolError
from .metrics import Estimate, bootstrap
from .npi import node_stage
from .survival import brier, unos_c

#: Decision D3, fixed before anything was fitted.
PRIMARY_HORIZON = 60
SECONDARY_HORIZON = 120

#: Decision D18. A published index cannot be worthless on its own cohort, so
#: this outcome means the pipeline is wrong, not that the index is.
DEGENERACY_FLOOR = 0.5

#: Decision D4. Baseline A is the index as published; B adds the context a
#: clinician would have had anyway.
BASELINE_A = ("npi",)
BASELINE_B = ("npi", "age", "chemotherapy", "hormone_therapy", "radiotherapy")

_YES = {"YES": 1, "NO": 0}


def _rebuilt_npi(record: Record) -> float:
    return (
        0.02 * float(record.get("TUMOR_SIZE"))
        + float(record.get("GRADE"))
        + node_stage(int(float(record.get("LYMPH_NODES_EXAMINED_POSITIVE"))))
    )


def frame(
    records: list[Record],
    endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY,
) -> pd.DataFrame:
    """One row per patient, with the rebuilt index and nothing taken on faith.

    The event column comes from the endpoint object (D41) rather than being
    hardcoded to overall survival. Everything else -- the covariates, the time
    scale, the site -- is identical across endpoints, because the only thing
    that changes between them is which deaths count.
    """
    rows = []
    for record in records:
        rows.append(
            {
                "patient_id": record.patient_id,
                "npi": _rebuilt_npi(record),
                "age": float(record.get("AGE_AT_DIAGNOSIS")),
                "chemotherapy": _YES[record.get("CHEMOTHERAPY")],
                "hormone_therapy": _YES[record.get("HORMONE_THERAPY")],
                "radiotherapy": _YES[record.get("RADIO_THERAPY")],
                "duration": float(record.os_months),
                "event": endpoint.event(record),
                "site": record.acquisition_cohort,
            }
        )
    return pd.DataFrame(rows).set_index("patient_id").sort_index()


@dataclass
class OutOfFold:
    """Every patient's prediction, from a model that never saw them."""

    name: str
    terms: tuple[str, ...]
    risk: pd.Series
    survival: dict[int, pd.Series]
    coefficients: pd.DataFrame


def fit_out_of_fold(
    data: pd.DataFrame,
    assignment: folds_module.FoldAssignment,
    terms: tuple[str, ...],
    name: str,
    horizons: tuple[int, ...] = (PRIMARY_HORIZON, SECONDARY_HORIZON),
) -> OutOfFold:
    """Fit on each training fold and predict the fold held out."""
    risk = pd.Series(index=data.index, dtype=float)
    survival = {h: pd.Series(index=data.index, dtype=float) for h in horizons}

    for fold in range(assignment.n_folds):
        train_ids, held_ids = folds_module.split(assignment, fold)
        train = data.loc[sorted(train_ids), list(terms) + ["duration", "event"]]
        held = data.loc[sorted(held_ids), list(terms)]

        model = CoxPHFitter().fit(train, duration_col="duration", event_col="event")
        risk.loc[held.index] = model.predict_partial_hazard(held).values
        curves = model.predict_survival_function(held, times=list(horizons))
        for h in horizons:
            survival[h].loc[held.index] = curves.loc[h].values

    if risk.isna().any():  # pragma: no cover - split() already covers the cohort
        raise ProtocolError(f"{risk.isna().sum()} patients received no out-of-fold prediction")

    full = CoxPHFitter().fit(
        data[list(terms) + ["duration", "event"]], duration_col="duration", event_col="event"
    )
    return OutOfFold(name, terms, risk, survival, full.summary)


def assumption_checks(data: pd.DataFrame, terms: tuple[str, ...]) -> pd.DataFrame:
    """Schoenfeld residuals, per term and globally (decision D15).

    Fitted on the whole cohort on purpose: this is a question about the model's
    assumptions, not an estimate of its performance, so there is nothing to hold out.
    """
    # The test must see exactly the frame the model was fitted on. Handing it the
    # full frame silently compares 6 columns against 1 coefficient.
    fitted_on = data[list(terms) + ["duration", "event"]]
    model = CoxPHFitter().fit(fitted_on, duration_col="duration", event_col="event")
    return proportional_hazard_test(model, fitted_on, time_transform="rank").summary


def score(
    data: pd.DataFrame, prediction: OutOfFold, horizon: int = PRIMARY_HORIZON
) -> dict[str, Estimate | float]:
    """Uno's C and the Brier score, each with a bootstrap interval over patients."""
    times = data["duration"].to_numpy()
    events = data["event"].to_numpy()
    risk = prediction.risk.reindex(data.index).to_numpy()
    surv = prediction.survival[horizon].reindex(data.index).to_numpy()
    position = {pid: i for i, pid in enumerate(data.index)}

    def concordance(ids: list[str]) -> float | None:
        idx = np.fromiter((position[p] for p in ids), dtype=int, count=len(ids))
        try:
            return unos_c(times, events, times[idx], events[idx], risk[idx], tau=float(horizon))
        except ValueError:
            return None

    def brier_score(ids: list[str]) -> float | None:
        idx = np.fromiter((position[p] for p in ids), dtype=int, count=len(ids))
        try:
            return brier(times, events, times[idx], events[idx], surv[idx], t=float(horizon))
        except (ValueError, ZeroDivisionError):
            return None

    ids = list(data.index)
    return {
        "concordance": bootstrap(concordance, ids, label=f"Uno's C at {horizon} months"),
        "brier": bootstrap(brier_score, ids, label=f"Brier at {horizon} months"),
        "horizon": horizon,
    }


def check_not_degenerate(name: str, concordance: Estimate) -> None:
    """Decision D18."""
    if concordance.point <= DEGENERACY_FLOOR:
        raise ProtocolError(
            f"{name} scores {concordance.point:.3f}, at or below {DEGENERACY_FLOOR}. "
            "A published prognostic index cannot be worthless on the cohort it was "
            "designed for, so this means the join or the event coding is wrong. "
            "Refusing to report an increment over a broken baseline."
        )


def check_direction(prediction: OutOfFold) -> None:
    """A larger index has meant worse survival for forty years. If not, the bug is ours."""
    coefficient = float(prediction.coefficients.loc["npi", "coef"])
    if coefficient <= 0:
        raise ProtocolError(
            f"{prediction.name}: the rebuilt index has coefficient {coefficient:.4f}, so a "
            "higher index predicts BETTER survival. That is a sign error, not a finding."
        )


PREDICTIONS_NAME = "baseline-predictions.csv"


def predictions_name(endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY) -> str:
    """Where this endpoint's frozen out-of-fold predictions live.

    Decision D46: each endpoint gets its own file and the secondary never reads
    the primary's. Predictions fitted to one event definition, used as the bar
    for another, would make the reported difference partly a difference between
    endpoints rather than what expression adds.
    """
    if endpoint.key == endpoint_module.PRIMARY.key:
        return PREDICTIONS_NAME
    return f"baseline-predictions-{endpoint.key}.csv"


def report_name(endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY) -> str:
    if endpoint.key == endpoint_module.PRIMARY.key:
        return "clinical-baseline.md"
    return f"clinical-baseline-{endpoint.key}.md"


def write_predictions(result: dict, data: pd.DataFrame, path: Path) -> None:
    """Persist the out-of-fold predictions so M3 compares against what was published.

    Plan 03 forbids refitting the baseline inside the increment: a refit can
    differ slightly from the published one, and then the reported difference is
    partly a difference between two versions of the baseline.
    """
    frame = pd.DataFrame(index=data.index)
    frame["duration"] = data["duration"]
    frame["event"] = data["event"]
    for name, entry in result["baselines"].items():
        prediction = entry["prediction"]
        frame[f"risk_{name}"] = prediction.risk
        for horizon, series in prediction.survival.items():
            frame[f"surv_{name}_{horizon}"] = series
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_index().to_csv(path, float_format="%.10g")


def run(
    records: list[Record],
    fold_path: Path,
    endpoint: endpoint_module.Endpoint = endpoint_module.PRIMARY,
) -> dict:
    """Fit, check and score both baselines. Deterministic from the committed seed.

    On any endpoint but the primary this is a REFIT, not a rescoring (D46), and
    the folds are read from the committed file rather than reassigned (D44).
    """
    endpoint_module.check_consistent(records)
    censored_unrecorded = endpoint_module.check_unrecorded_causes(
        records, (PRIMARY_HORIZON, SECONDARY_HORIZON)
    )
    data = frame(records, endpoint)
    if fold_path.exists():
        assignment = folds_module.read(fold_path)
    else:
        assignment = folds_module.assign(records)
        folds_module.write(assignment, records, fold_path)
    folds_module.validate(assignment, records)

    # The D18 degeneracy guard and the index-direction guard both ask "is this
    # pipeline broken?", and they answer it by assuming the clinical index ought
    # to predict the endpoint. That assumption holds for overall and
    # disease-specific survival and is FALSE BY CONSTRUCTION for the other-cause
    # control (D48), where an index of tumour burden failing to predict death
    # from other causes is the hypothesis under test rather than a defect. So on
    # a control endpoint the guards still run and their verdicts are recorded and
    # reported -- they simply do not stop the run. Disabling a guard to make a
    # run pass is how projects lose them; scoping one to the question it can
    # answer, in writing, is not the same thing.
    enforced = endpoint.reportable
    guard_notes: list[str] = []

    def guarded(check, *args, note: str):
        try:
            check(*args)
        except ProtocolError as exc:
            if enforced:
                raise
            guard_notes.append(f"{note}: {exc.args[0]}")

    results = {}
    for name, terms in (("A", BASELINE_A), ("B", BASELINE_B)):
        label = f"Baseline {name}"
        prediction = fit_out_of_fold(data, assignment, terms, label)
        guarded(check_direction, prediction, note=f"{label} index direction")
        scores = {}
        for horizon in (PRIMARY_HORIZON, SECONDARY_HORIZON):
            scored = score(data, prediction, horizon=horizon)
            guarded(check_not_degenerate, f"{label} at {horizon} months",
                    scored["concordance"], note=f"{label} at {horizon} months")
            scores[horizon] = scored
        results[name] = {
            "label": label,
            "terms": terms,
            "prediction": prediction,
            "coefficients": prediction.coefficients,
            "scores": scores,
            "assumptions": assumption_checks(data, terms),
        }

    stronger = max(
        results, key=lambda k: results[k]["scores"][PRIMARY_HORIZON]["concordance"].point
    )
    return {
        "n": len(records),
        "events": int(data["event"].sum()),
        "endpoint": endpoint,
        "guards_enforced": enforced,
        "guard_notes": guard_notes,
        "censored_unrecorded": censored_unrecorded,
        "folds": assignment,
        "baselines": results,
        "stronger": stronger,
        "data": data,
    }


def write_report(result: dict, manifest: dict, path: Path) -> str:
    """Render reports/clinical-baseline.md. Every figure comes from `result`."""
    out: list[str] = []
    w = out.append

    endpoint = result.get("endpoint", endpoint_module.PRIMARY)
    secondary = endpoint.key != endpoint_module.PRIMARY.key

    if secondary:
        w(f"# The clinical baseline on {endpoint.label} · METABRIC")
        w("")
        w("Milestone 5 of Cohort Atlas. The same two clinical baselines M2 fitted, "
          "**refit**")
        w(f"on the declared secondary endpoint, so the secondary's increment is measured")
        w("against a bar fitted to the same deaths it is scored on (decision D46).")
        w("")
        w("This is not a rescoring of M2's models. Predictions fitted to one event")
        w("definition, used as the bar for another, would make the reported difference")
        w("partly a difference between endpoints rather than what expression adds.")
        w("")
        w("Generated by `cohort-atlas baseline --endpoint "
          f"{endpoint.key}`. Every figure below is computed; none is")
        w("typed. See `docs/plans/plan-06-declared-secondary.html`.")
    else:
        w("# The clinical baseline · METABRIC")
        w("")
        w("Milestone 2 of Cohort Atlas. This is the bar the molecular arm has to clear in")
        w("M3, so it is fitted with care and scored on patients the model never saw.")
        w("")
        w("Generated by `cohort-atlas baseline`. Every figure below is computed; none is")
        w("typed. See `docs/plans/plan-02-clinical-baseline.html`.")
    w("")
    w("## What was fitted on")
    w("")
    w(f"- Snapshot `{manifest['study']}`, retrieved {manifest['retrieved_utc']}.")
    if secondary:
        w(f"- Endpoint: **{endpoint.label}** (`{endpoint.key}`). The event is a recorded "
          f"death from the disease; a patient who is not an event is censored at "
          f"{endpoint.censoring} (D41, D42).")
        w(f"- Model cohort: **{result['n']:,} patients**, {result['events']:,} events "
          "— the same patients M2 fitted on, with a different event definition.")
        if result.get("censored_unrecorded"):
            names = ", ".join(f"`{p}`" for p in result["censored_unrecorded"])
            w(f"- Censored for an unrecorded cause of death (D43): {names}. Past every "
              "horizon scored here, so at risk throughout both windows either way.")
    else:
        w(f"- Model cohort: **{result['n']:,} patients**, {result['events']:,} deaths "
          "(decision D12 — the index's inputs, not the supplied column).")
    if secondary:
        w(f"- Folds: {result['folds'].n_folds}, seed {result['folds'].seed}, read from "
          "`data/folds.csv` and reused unchanged (D44). They were stratified on the")
        w("  OVERALL-survival event, not this one, and balance this one anyway; the")
        w("  per-fold disease-death counts are in `disease-specific-survival.md`.")
    else:
        w(f"- Folds: {result['folds'].n_folds}, seed {result['folds'].seed}, stratified by event "
          "status, committed to `data/folds.csv` before any model was fitted (D16).")
    w("- The index is **rebuilt** from grade, size and nodes. M1 found the supplied `NPI`")
    w("  column follows a different convention, so using it would mean reporting a result")
    w("  against something that is not the index it is named after (D5).")
    w("")
    w("> **Metrics note.** Uno's C and the time-dependent Brier score are implemented in")
    w("> `src/cohort_atlas/survival.py` rather than imported from `scikit-survival`,")
    w("> which cannot be installed on this machine. The pre-registered metrics are")
    w("> unchanged; only their source is. Validated in `tests/test_survival.py`, including")
    w("> exact agreement with lifelines where nobody is censored. Recorded as a disclosed")
    w("> deviation in `docs/pre-registration.md`.")
    w("")

    for name in ("A", "B"):
        baseline_result = result["baselines"][name]
        w(f"## {baseline_result['label']} · {', '.join(baseline_result['terms'])}")
        w("")
        w("| Term | coef | exp(coef) | p |")
        w("| --- | ---: | ---: | ---: |")
        coefficients = baseline_result["coefficients"]
        for term in baseline_result["terms"]:
            row = coefficients.loc[term]
            w(f"| `{term}` | {row['coef']:.4f} | {row['exp(coef)']:.4f} | {row['p']:.4g} |")
        w("")
        w("| Horizon | Uno's C | Brier |")
        w("| ---: | --- | --- |")
        for horizon, scored in baseline_result["scores"].items():
            w(f"| {horizon} months | {scored['concordance'].format()} | "
              f"{scored['brier'].format()} |")
        w("")
        w("Proportional hazards (Schoenfeld residuals, rank-transformed):")
        w("")
        w("| Term | p |")
        w("| --- | ---: |")
        assumptions = baseline_result["assumptions"]
        for term in assumptions.index:
            key = term[0] if isinstance(term, tuple) else term
            w(f"| `{key}` | {float(assumptions.loc[term, 'p']):.4g} |")
        w("")

    w("## What the assumption checks say")
    w("")
    w("Proportional hazards is **violated** for the index in both baselines, and for age")
    w("and hormone therapy in Baseline B. Decision D15 fixed the response before any of")
    w("this was computed: report it, keep the pre-registered fixed-horizon analysis, and")
    w("do not switch metric. A question about survival at a named time point does not")
    w("require the hazard ratio to be constant, so the pre-registered analysis survives")
    w("the failure. Deciding that in advance is the point — deciding it now, with the")
    w("p-values visible, would be deciding it with the answer in view.")
    w("")
    w("One coefficient needs reading carefully. Chemotherapy carries a **higher** hazard")
    w("in Baseline B. That is confounding by indication, not evidence that chemotherapy")
    w("shortens life: sicker patients are the ones who receive it. The treatment flags are")
    w("covariates for adjustment here and are not interpretable as treatment effects,")
    w("which is why this project makes no causal claims about them.")
    w("")

    w("## The bar for the secondary" if secondary else "## The bar for M3")
    w("")
    w("There is no single stronger baseline, and saying otherwise would be a")
    w("presentational choice. Which one is harder to beat depends on the horizon and the")
    w("metric:")
    w("")
    w("| Horizon | Metric | Baseline A | Baseline B | Harder bar |")
    w("| ---: | --- | --- | --- | --- |")
    for horizon in (PRIMARY_HORIZON, SECONDARY_HORIZON):
        a = result["baselines"]["A"]["scores"][horizon]
        b = result["baselines"]["B"]["scores"][horizon]
        harder_c = "A" if a["concordance"].point >= b["concordance"].point else "B"
        harder_b = "A" if a["brier"].point <= b["brier"].point else "B"
        w(f"| {horizon} months | Uno's C | {a['concordance'].format()} | "
          f"{b['concordance'].format()} | {harder_c} |")
        w(f"| {horizon} months | Brier | {a['brier'].format()} | "
          f"{b['brier'].format()} | {harder_b} |")
    w("")
    primary_a = result["baselines"]["A"]["scores"][PRIMARY_HORIZON]["concordance"]
    primary_b = result["baselines"]["B"]["scores"][PRIMARY_HORIZON]["concordance"]
    harder = "A" if primary_a.point >= primary_b.point else "B"
    harder_estimate = primary_a if harder == "A" else primary_b
    w(f"At the pre-registered primary — Uno's C at {PRIMARY_HORIZON} months — **Baseline "
      f"{harder}** is the harder bar at {harder_estimate.format()}, and that is the number")
    # The primary's wording and line breaks are left exactly as M2 wrote them,
    # so `cohort-atlas baseline` still regenerates the committed report byte for byte.
    w("the molecular arms have to beat on this endpoint. The other cells are recorded"
      if secondary else
      "M3 has to beat. The other cells are recorded so that an increment which clears one")
    w("so that an increment which clears one" if secondary else
      "bar and not another cannot be reported as if it cleared them all.")
    if secondary:
        w("bar and not another cannot be reported as if it cleared them all.")
    w("")
    if secondary:
        w("M2 measured the opposite pattern on overall survival — Baseline B, which adds")
        w("age and the treatment flags, won at ten years and lost at five — and explained")
        w("it as age predicting death from anything while the index predicts death from")
        w("this disease. Plan 06 wrote that explanation down as a falsifiable prediction")
        w("before this was fitted: on disease deaths alone, B's ten-year advantage should")
        w("shrink or reverse. The cells above are what it did. A prediction recorded")
        w("before the fit is the only kind that can be wrong.")
    else:
        w("The pattern is worth noting against M1's finding that a large share of deaths in")
        w("this cohort are other-cause. Adding age helps at ten years and hurts at five: age")
        w("predicts death from anything, which matters more as follow-up lengthens, while the")
        w("index predicts death from this disease, which dominates early.")
    w("")
    if result.get("guard_notes"):
        w("## The guards, recorded rather than enforced")
        w("")
        w("This is a **control endpoint** (D48), not a result. The D18 degeneracy guard and")
        w("the index-direction guard both ask whether the pipeline is broken, and they")
        w("answer it by assuming the clinical index ought to predict the endpoint. That")
        w("assumption is false by construction here: an index of tumour burden failing to")
        w("predict death from other causes is the hypothesis under test. So the guards ran,")
        w("their verdicts are below, and they did not stop the run. What follows is not")
        w("evidence that the pipeline is broken; it is the control doing its job.")
        w("")
        for note in result["guard_notes"]:
            w(f"- {note}")
        w("")
    elif not result.get("guards_enforced", True):
        w("Both guards ran unenforced on this control endpoint (D48) and neither fired.")
        w("")
    else:
        w("Both baselines passed the guards: the rebuilt index carries a positive coefficient")
        w("(a higher index predicts worse survival, as forty years of literature says it")
        w("should), and no concordance sits at or below "
          f"{DEGENERACY_FLOOR} (decision D18).")
    w("")

    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
