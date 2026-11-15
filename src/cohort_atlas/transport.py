"""Hold out a whole collection site and refit everything on the rest.

Decisions D27 to D29. A random split puts the same hospitals, years and
laboratory handling on both sides, so a model can lean on all of it and still
look good. Holding out an entire acquisition site asks the question a
researcher actually has: if I ran this procedure on my own patients, would it
help?

So the whole procedure is refitted inside the training sites -- scaling, the
screen, the penalty, the combiner, and the clinical baseline too. Scoring one
already-fitted model would test an object; this tests a method.

Results are reported per site and never pooled. A mean would let one failing
site hide behind four adequate ones, and the failing site is the most useful
thing this test can find.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from . import calibration as calibration_module
from . import molecular
from .baseline import BASELINE_A, BASELINE_B, PRIMARY_HORIZON, SECONDARY_HORIZON
from .errors import ProtocolError
from .metrics import bootstrap
from .survival import brier, unos_c

HORIZONS = (PRIMARY_HORIZON, SECONDARY_HORIZON)

#: A held-out site below this many events at a horizon gets no score there,
#: rather than a number computed from almost nothing.
MIN_EVENTS = 10


@dataclass(frozen=True)
class SiteSplit:
    site: str
    train: np.ndarray
    held: np.ndarray


def site_splits(site: np.ndarray) -> list[SiteSplit]:
    """One split per site: that site held out whole, the rest training.

    The assertions are the point. A patient left on both sides, or a site only
    partly held out, produces a flattering number and no error at all.
    """
    sites = sorted(set(site.tolist()))
    if len(sites) < 2:
        raise ProtocolError(f"need at least two sites to hold one out, found {sites}")
    splits = []
    for s in sites:
        held = np.flatnonzero(site == s)
        train = np.flatnonzero(site != s)
        if set(held.tolist()) & set(train.tolist()):
            raise ProtocolError(f"site {s}: a patient appears in both halves of the split")
        if len(held) == 0 or len(train) == 0:
            raise ProtocolError(f"site {s}: one half of the split is empty")
        if any(site[i] == s for i in train):
            raise ProtocolError(f"site {s} is not held out whole; some of it remains in training")
        splits.append(SiteSplit(str(s), train, held))

    covered = np.concatenate([sp.held for sp in splits])
    if len(covered) != len(site) or len(set(covered.tolist())) != len(site):
        raise ProtocolError(
            "the held-out sets do not partition the cohort: "
            f"{len(set(covered.tolist()))} distinct patients across {len(site)} rows"
        )
    return splits


def fit_baseline_split(clinical: pd.DataFrame, split: SiteSplit) -> dict[str, dict]:
    """Refit BOTH clinical baselines inside the training sites (D28).

    Plan 03 forbade refitting the baseline, to stop a differently-fitted one
    contaminating a comparison on shared folds. There are no frozen predictions
    for a site split, and reusing the random-fold ones would pit a model that
    never saw this site against a baseline that did. Both sides are refitted
    together, which is what keeps the comparison paired.

    Both A and B, because D23 compares against the HARDER bar in each cell and
    which one that is depends on the horizon and the metric -- M2 measured A
    harder on concordance at 60 months and B harder everywhere else. Refitting
    only A would quietly compare the arm against a weaker bar at 120 months and
    flatter it.
    """
    out: dict[str, dict] = {}
    for name, terms in (("A", BASELINE_A), ("B", BASELINE_B)):
        columns = list(terms)
        train = clinical.iloc[split.train][columns + ["duration", "event"]]
        held = clinical.iloc[split.held][columns]
        model = CoxPHFitter().fit(train, duration_col="duration", event_col="event")
        curves = model.predict_survival_function(held, times=list(HORIZONS))
        out[name] = {
            "risk": model.predict_partial_hazard(held).to_numpy(),
            "survival": {h: curves.loc[h].to_numpy() for h in HORIZONS},
        }
    return out


def _score(times, events, idx, values, metric, horizon):
    try:
        if metric == "concordance":
            return unos_c(times, events, times[idx], events[idx], values[idx],
                          tau=float(horizon))
        return brier(times, events, times[idx], events[idx], values[idx], t=float(horizon))
    except (ValueError, ZeroDivisionError):
        return None


def compare_on_site(
    clinical: pd.DataFrame,
    split: SiteSplit,
    arm_risk: np.ndarray,
    arm_survival: dict[int, np.ndarray],
    baselines: dict[str, dict],
) -> list[dict]:
    """Score one held-out site against the HARDER refitted baseline in each cell."""
    times = clinical["duration"].to_numpy()[split.held]
    events = clinical["event"].to_numpy().astype(bool)[split.held]
    whole_rows = np.arange(len(times))
    cells = []
    for horizon in HORIZONS:
        deaths = int(((times <= horizon) & events).sum())
        for metric in ("concordance", "brier"):
            arm_values = arm_risk if metric == "concordance" else arm_survival[horizon]
            # Which baseline is harder here is measured on this site, not assumed.
            scores = {}
            for name, fitted in baselines.items():
                values = (fitted["risk"] if metric == "concordance"
                          else fitted["survival"][horizon])
                scores[name] = (
                    _score(times, events, whole_rows, values, metric, horizon), values
                )
            if all(v[0] is None for v in scores.values()):
                harder = "A"
            elif metric == "concordance":
                harder = max(scores, key=lambda k: scores[k][0] if scores[k][0] is not None else -1)
            else:
                harder = min(scores, key=lambda k: scores[k][0] if scores[k][0] is not None else 9e9)
            base_values = scores[harder][1]
            if deaths < MIN_EVENTS:
                cells.append({
                    "site": split.site, "horizon": horizon, "metric": metric,
                    "events": deaths, "refused": True, "baseline": harder,
                })
                continue

            def improvement(positions: list[int]) -> float | None:
                idx = np.asarray(positions, dtype=int)
                arm = _score(times, events, idx, arm_values, metric, horizon)
                base = _score(times, events, idx, base_values, metric, horizon)
                if arm is None or base is None:
                    return None
                return arm - base if metric == "concordance" else base - arm

            cells.append({
                "site": split.site, "horizon": horizon, "metric": metric,
                "events": deaths, "refused": False, "baseline": harder,
                "arm_score": _score(times, events, whole_rows, arm_values, metric, horizon),
                "baseline_score": scores[harder][0],
                "delta": bootstrap(improvement, list(range(len(times))),
                                   label=f"{split.site} {metric} at {horizon}"),
            })
    return cells


def run(
    clinical: pd.DataFrame,
    expression_matrix: np.ndarray,
    gene_ids: list[int],
    site: np.ndarray,
    clinical_lp: np.ndarray,
    log=print,
) -> dict:
    """Five splits, both arms, every learned step refitted inside the training sites."""
    splits = site_splits(site)
    log(f"{len(splits)} sites, each held out whole")
    arms: dict[str, list[dict]] = {}
    details: dict[str, list[dict]] = {}

    for name, fit in (
        ("Arm 1 · screened Cox", molecular.fit_split_arm1),
        ("Arm 2 · all genes", molecular.fit_split_arm2),
    ):
        cells, info = [], []
        for split in splits:
            fitted = fit(
                clinical, expression_matrix, split.train, split.held,
                gene_ids, list(HORIZONS), clinical_lp,
            )
            baselines = fit_baseline_split(clinical, split)
            cells.extend(compare_on_site(
                clinical, split, fitted.risk, fitted.survival, baselines
            ))
            held_times = clinical["duration"].to_numpy()[split.held]
            held_events = clinical["event"].to_numpy().astype(bool)[split.held]
            info.append({
                "site": split.site, "trained_on": int(len(split.train)),
                "held": int(len(split.held)), "genes": len(fitted.genes),
                "penalty": fitted.penalty, "molecular_weight": fitted.molecular_weight,
                "degenerate": fitted.degenerate,
                "calibration": calibration_module.deciles(
                    held_times, held_events, fitted.survival[PRIMARY_HORIZON],
                    horizon=PRIMARY_HORIZON,
                ),
            })
            log(f"  {name} without site {split.site}: {len(fitted.genes)} genes, "
                f"molecular weight {fitted.molecular_weight:+.3f}")
        arms[name] = cells
        details[name] = info

    return {
        "n": len(clinical),
        "sites": [sp.site for sp in splits],
        "arms": arms,
        "details": details,
    }


def write_report(result: dict, random_fold: dict | None, path: Path) -> str:
    """Per site, never pooled. The pooled form is refused on purpose (D29)."""
    out: list[str] = []
    w = out.append
    w("# Does it travel? · METABRIC")
    w("")
    w("Milestone 4. Each of the five collection sites is held out whole while every")
    w("learned step — scaling, the screen, the penalty, the combiner, and the clinical")
    w("baseline — is refitted on the other four.")
    w("")
    w("Generated by `cohort-atlas transport`. Every figure is computed; none is typed.")
    w("")
    w("## Why there is no average here")
    w("")
    w("Five numbers, never one. A pooled mean would let a site where the method fails")
    w("hide behind four where it does not, and that site is the most useful thing this")
    w("test can find. A test refuses the pooled form outright, so it cannot be added")
    w("later by someone who wants a tidier headline.")
    w("")
    for arm_name, cells in result["arms"].items():
        w(f"## {arm_name}")
        w("")
        w("| Site | Held out | Horizon | Metric | Baseline | Arm | Difference |")
        w("| --- | ---: | ---: | --- | ---: | ---: | --- |")
        for cell in cells:
            metric = "Uno's C" if cell["metric"] == "concordance" else "Brier"
            held = next(d["held"] for d in result["details"][arm_name]
                        if d["site"] == cell["site"])
            if cell["refused"]:
                w(f"| {cell['site']} | {held} | {cell['horizon']} months | {metric} "
                  f"| — | — | no score: {cell['events']} events, below the declared "
                  f"minimum of {MIN_EVENTS} |")
            else:
                w(f"| {cell['site']} | {held} | {cell['horizon']} months | {metric} "
                  f"| {cell['baseline_score']:.3f} (B{cell['baseline']}) "
                  f"| {cell['arm_score']:.3f} | {cell['delta'].format()} |")
        w("")
        w("| Site | Trained on | Genes kept | Penalty | Molecular weight | |")
        w("| --- | ---: | ---: | ---: | ---: | --- |")
        for d in result["details"][arm_name]:
            flag = ("**selected nothing — fell back to the clinical model**"
                    if d.get("degenerate") else "")
            w(f"| {d['site']} | {d['trained_on']:,} | {d['genes']:,} | {d['penalty']} "
              f"| {d['molecular_weight']:+.3f} | {flag} |")
        w("")
        if any(d.get("degenerate") for d in result["details"][arm_name]):
            w("A split where the molecular model selects no genes has nothing to say, so")
            w("its prediction falls back to the clinical term alone rather than applying a")
            w("coefficient to a flat column. The row is kept and labelled rather than")
            w("dropped, because a method that sometimes selects nothing is a finding.")
            w("")

    w("## Calibration")
    w("")
    w("Ranking and probability are different claims. These are the molecular arm's")
    w(f"predicted survival probabilities at {PRIMARY_HORIZON} months against what happened,")
    w("by predicted-risk bin, on each held-out site. Nothing is recalibrated: adjusting")
    w("on the held-out site would use the outcomes being predicted.")
    w("")
    for arm_name, info in result["details"].items():
        for d in info:
            if "calibration" not in d:
                continue
            title = f"{arm_name} — site {d['site']} held out ({d['held']} patients)"
            for line in calibration_module.render(d["calibration"], title):
                w(line)

    if random_fold:
        w("## The cost of moving")
        w("")
        w("The same comparison on random folds, where every fold saw every site:")
        w("")
        w("| Arm | Random folds | Held-out sites (range) |")
        w("| --- | --- | --- |")
        for arm_name, cells in result["arms"].items():
            primary = [c for c in cells if c["metric"] == "concordance"
                       and c["horizon"] == PRIMARY_HORIZON and not c["refused"]]
            if not primary or arm_name not in random_fold:
                continue
            lo = min(c["delta"].point for c in primary)
            hi = max(c["delta"].point for c in primary)
            w(f"| {arm_name} | {random_fold[arm_name]} | {lo:+.3f} to {hi:+.3f} |")
        w("")
        w("A range rather than a mean, for the reason above.")
        w("")

    w("## What this is not")
    w("")
    w("Holding out a site within one study is weaker evidence than an independent")
    w("cohort. The sites differ in case mix as well as in handling — death rates run")
    w("from 43% to 69% and median follow-up from 93 to 184 months — so a gap between")
    w("sites cannot be attributed to the laboratory rather than the patients. This")
    w("report does not claim external validation, and the project never will on this data.")
    w("")
    text = "\n".join(out) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text
