"""The two molecular arms, fitted on the folds M2 froze.

Arm 1 screens genes inside each training fold and fits an elastic-net Cox on
what survives. Arm 2 keeps every gene and fits a weighted elastic-net model of
survival past the pre-registered horizon. Decisions D21 and D22.

Both arms carry the clinical index alongside the genes, because the question is
whether expression adds something BEYOND the index, not whether it can replace
it. Both are scored out of fold against the frozen clinical baseline.

Everything learned from data -- centring, scaling, dropping constant genes, the
screen, the penalty strength -- is fitted on the training rows of a split and
applied to the held-out rows. That is the whole of Plan 01's leakage ladder,
and `tests/test_molecular.py` fails each rung when it is climbed the wrong way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression

from . import folds as folds_module
from .errors import LeakageError, ProtocolError
from .screening import SCREEN_SIZE, screen
from .survival import censoring_distribution

#: Declared before the run, part of the protocol (D25).
COX_PENALTIES = (0.01, 0.05, 0.2, 1.0)
#: Moved after the first run's negative control: the original grid (0.01, 0.1, 1.0)
#: chose its weakest value on every fold, kept about 85% of genes and never
#: converged. This range penalises hard enough to produce a sparse, converged fit.
#: Recorded as a disclosed deviation in docs/pre-registration.md.
LOGISTIC_C = (0.0002, 0.001, 0.005)
INNER_FOLDS = 3
INNER_SEED = 20261114
MAX_ITER = 400


@dataclass
class ArmResult:
    """Out-of-fold predictions, and which genes each fold chose."""

    name: str
    risk: pd.Series
    survival: dict                           # horizon -> Series of P(survive past it)
    genes_by_fold: dict[int, list[int]] = field(default_factory=dict)
    penalty_by_fold: dict[int, float] = field(default_factory=dict)
    #: The molecular score alone, out of fold, with no clinical term in it.
    #: Reported as a DESCRIPTION and never fitted on: M6 states how strongly the
    #: score tracks the patient characteristics the clinical baseline already
    #: carries, and a number used to pick genes or pick a model would be a
    #: choice made after seeing which choice flatters the result.
    score: pd.Series | None = None

    def selection_frequency(self, gene_ids: list[int]) -> dict[int, float]:
        """How often each gene was chosen, across folds. D24 reports this beside any gene."""
        folds = len(self.genes_by_fold) or 1
        counts: dict[int, int] = {}
        for chosen in self.genes_by_fold.values():
            for gene in chosen:
                counts[gene] = counts.get(gene, 0) + 1
        return {g: counts[g] / folds for g in sorted(counts, key=lambda g: -counts[g])}

    def jaccard(self) -> float:
        """Mean overlap between fold-level gene lists. Low means the list is arbitrary."""
        lists = [set(v) for v in self.genes_by_fold.values()]
        pairs = [
            len(a & b) / len(a | b)
            for i, a in enumerate(lists) for b in lists[i + 1:] if (a | b)
        ]
        return float(np.mean(pairs)) if pairs else float("nan")


def check_fold_contained(step: str, n_fitted: int, n_train: int) -> None:
    """Refuse a learned step that saw more rows than the training fold.

    The guard is crude on purpose: a step fitted on the whole cohort has a row
    count that gives it away, and no amount of care elsewhere recovers from it.
    """
    if n_fitted != n_train:
        raise LeakageError(
            f"{step} was fitted on {n_fitted} rows but this fold trains on {n_train}. "
            "Fit it inside the fold."
        )


class _Standardiser:
    """Centre and scale on training rows only, and remember which genes were usable."""

    def __init__(self, train: np.ndarray):
        self.n_fitted = len(train)
        self.mean = np.nanmean(train, axis=0)
        std = np.nanstd(train, axis=0)
        self.usable = np.isfinite(self.mean) & np.isfinite(std) & (std > 1e-9)
        self.std = np.where(self.usable, std, 1.0)

    def apply(self, values: np.ndarray) -> np.ndarray:
        # float32 throughout: at twenty thousand genes the float64 promotion
        # doubles every intermediate, and several live at once during a fold.
        out = (values - self.mean.astype(np.float32)) / self.std.astype(np.float32)
        out = np.where(np.isfinite(out), out, np.float32(0.0))
        return np.ascontiguousarray(out[:, self.usable], dtype=np.float32)


def _inner_splits(n: int, seed: int = INNER_SEED, k: int = INNER_FOLDS):
    """Deterministic inner folds for choosing a penalty."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    return [(np.setdiff1d(order, order[i::k]), order[i::k]) for i in range(k)]


def combine(
    clinical_lp_train: np.ndarray,
    molecular_train: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> CoxPHFitter:
    """Join the clinical predictor to the molecular score WITHOUT penalising either.

    The first run put the clinical index among the genes under one shared
    penalty, so it was shrunk along with them and the combined model scored
    below the index alone. Its own negative control caught that: on pure noise
    the pipeline lost about 0.058 of concordance before any gene said anything.

    Here the clinical predictor enters an unpenalised two-term model, so it can
    never be shrunk, and the molecular score has to earn its coefficient. Given
    noise, that coefficient goes to roughly zero and the combination reduces to
    the clinical baseline -- which is what a negative control is supposed to show.
    """
    frame = pd.DataFrame(
        {"clinical": clinical_lp_train, "molecular": molecular_train,
         "duration": times, "event": events}
    )
    if np.std(molecular_train) < 1e-12:
        frame = frame.drop(columns=["molecular"])
    return CoxPHFitter().fit(frame, "duration", "event")


def _apply_combiner(model: CoxPHFitter, clinical_lp: np.ndarray,
                    molecular: np.ndarray, horizons):
    """Risk, and survival probability at EVERY horizon that will be scored.

    Returning one horizon was a real defect: the caller then used 60-month
    probabilities to score the 120-month Brier, which is systematically
    optimistic and made both arms look badly calibrated at ten years when the
    fault was in the plumbing.
    """
    horizons = [horizons] if isinstance(horizons, (int, float)) else list(horizons)
    columns = {"clinical": clinical_lp}
    if "molecular" in model.params_.index and float(np.std(molecular)) > 1e-12:
        columns["molecular"] = molecular
    frame = pd.DataFrame(columns)
    if "molecular" in model.params_.index and "molecular" not in frame:
        # The final model selected nothing, so the score is constant and the
        # combiner's coefficient would be applied to a flat column. The arm has
        # nothing to say for this split; fall back to the clinical term alone.
        frame = pd.DataFrame({"clinical": clinical_lp, "molecular": np.zeros(len(clinical_lp))})
    risk = model.predict_partial_hazard(frame).to_numpy()
    curves = model.predict_survival_function(frame, times=list(horizons))
    return risk, {h: curves.loc[h].to_numpy() for h in horizons}


def _concordance(times, events, risk) -> float:
    """Plain Harrell concordance, used only to CHOOSE a penalty in the inner loop.

    The reported score is Uno's C on the outer fold; this is a selection
    criterion and never leaves the training data.
    """
    order = np.argsort(times)
    t, e, r = times[order], events[order], risk[order]
    num = den = 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        later = t > t[i]
        den += later.sum()
        num += (r[later] < r[i]).sum() + 0.5 * (r[later] == r[i]).sum()
    return num / den if den else 0.5


@dataclass
class SplitFit:
    """One training/held-out split, fitted and predicted."""

    risk: np.ndarray
    survival: dict          # horizon -> predicted P(survive past it)
    genes: list[int]
    penalty: float
    molecular_weight: float
    degenerate: bool = False
    #: The held-out molecular score this split produced, before the combiner.
    score: np.ndarray | None = None


def fit_split_arm1(
    clinical: pd.DataFrame,
    expression: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    gene_ids: list[int],
    horizons,
    clinical_lp: np.ndarray,
    keep: int = SCREEN_SIZE,
) -> SplitFit:
    """Arm 1 on ONE split: screen, penalised Cox on genes, unpenalised combiner.

    Shared by the random-fold run (M3) and the leave-one-site-out run (M4), so
    the two cannot drift apart. Everything learned is fitted on `tr` only.
    """
    scaler = _Standardiser(expression[tr])
    check_fold_contained("the scaler", scaler.n_fitted, len(tr))
    x_tr, x_te = scaler.apply(expression[tr]), scaler.apply(expression[te])
    kept_ids = [g for g, u in zip(gene_ids, scaler.usable) if u]

    times = clinical["duration"].to_numpy()[tr]
    events = clinical["event"].to_numpy()[tr]
    check_fold_contained("the screen", len(x_tr), len(tr))

    def screened_fit(rows, t, e, penalty):
        """Screen and fit on exactly these rows.

        The screen lives INSIDE this helper on purpose. Screening once on the
        whole training set and reusing the genes in the inner loop lets the
        inner held-out rows influence which genes they are scored on, which
        does not inflate the outer result but does inflate the molecular score
        the combiner trains on -- so the combiner over-weights it and the
        pipeline loses accuracy out of fold. M3's negative control exposed this.
        """
        picked = screen(rows, t, e, keep=keep)
        cols = [f"g{i}" for i in range(len(picked))]
        frame = pd.DataFrame(rows[:, picked], columns=cols)
        frame["duration"], frame["event"] = t, e
        return CoxPHFitter(penalizer=penalty, l1_ratio=0.5).fit(
            frame, "duration", "event"
        ), picked, cols

    def score_of(model, cols, picked, rows):
        return np.log(model.predict_partial_hazard(
            pd.DataFrame(rows[:, picked], columns=cols)
        ).to_numpy())

    splits = _inner_splits(len(x_tr))
    best, best_score = None, -np.inf
    for penalty in COX_PENALTIES:
        scores = []
        for inner_tr, inner_te in splits:
            try:
                model, picked, cols = screened_fit(
                    x_tr[inner_tr], times[inner_tr], events[inner_tr], penalty
                )
                scores.append(_concordance(
                    times[inner_te], events[inner_te].astype(bool),
                    score_of(model, cols, picked, x_tr[inner_te]),
                ))
            except Exception:  # a penalty that will not converge is not chosen
                scores.append(0.5)
        mean = float(np.mean(scores))
        if mean > best_score:
            best, best_score = penalty, mean

    oof = np.zeros(len(x_tr))
    for inner_tr, inner_te in splits:
        try:
            model, picked, cols = screened_fit(
                x_tr[inner_tr], times[inner_tr], events[inner_tr], best
            )
            oof[inner_te] = score_of(model, cols, picked, x_tr[inner_te])
        except Exception:
            oof[inner_te] = 0.0

    combiner = combine(clinical_lp[tr], oof, times, events)
    final, chosen, final_cols = screened_fit(x_tr, times, events, best)
    molecular_te = score_of(final, final_cols, chosen, x_te)
    risk_te, surv_te = _apply_combiner(combiner, clinical_lp[te], molecular_te, horizons)
    weight = (float(combiner.params_["molecular"])
              if "molecular" in combiner.params_.index else 0.0)
    return SplitFit(risk_te, surv_te, [kept_ids[i] for i in chosen], best, weight,
                    degenerate=float(np.std(molecular_te)) <= 1e-12,
                    score=np.asarray(molecular_te, dtype=float))


def fit_arm1(
    clinical: pd.DataFrame,
    expression: np.ndarray,
    assignment: folds_module.FoldAssignment,
    gene_ids: list[int],
    horizon: int,
    keep: int = SCREEN_SIZE,
    clinical_lp: np.ndarray | None = None,
    log=print,
) -> ArmResult:
    """Arm 1 across every fold, producing an out-of-fold prediction per patient."""
    if clinical_lp is None:
        clinical_lp = np.log(np.clip(clinical["npi"].to_numpy(), 1e-9, None))
    index = list(clinical.index)
    position = {pid: i for i, pid in enumerate(index)}
    horizons = list(horizon) if isinstance(horizon, (list, tuple)) else [horizon]
    risk = pd.Series(index=clinical.index, dtype=float)
    survival = {h: pd.Series(index=clinical.index, dtype=float) for h in horizons}
    score = pd.Series(index=clinical.index, dtype=float)
    result = ArmResult("Arm 1 · screened Cox", risk, survival, score=score)

    for fold in range(assignment.n_folds):
        train_ids, held_ids = folds_module.split(assignment, fold)
        tr = np.array([position[p] for p in sorted(train_ids)])
        te = np.array([position[p] for p in sorted(held_ids)])
        fitted = fit_split_arm1(
            clinical, expression, tr, te, gene_ids, horizons, clinical_lp, keep
        )
        held = sorted(held_ids)
        risk.loc[held] = fitted.risk
        if fitted.score is not None:
            score.loc[held] = fitted.score
        for h in horizons:
            survival[h].loc[held] = fitted.survival[h]
        result.genes_by_fold[fold] = fitted.genes
        result.penalty_by_fold[fold] = fitted.penalty
        log(f"  arm 1 fold {fold}: penalty {fitted.penalty}, {len(fitted.genes)} genes, "
            f"molecular weight {fitted.molecular_weight:+.3f}")

    if risk.isna().any():  # pragma: no cover
        raise ProtocolError("arm 1 left patients without an out-of-fold prediction")
    return result


def fit_split_arm2(
    clinical: pd.DataFrame,
    expression: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    gene_ids: list[int],
    horizons,
    clinical_lp: np.ndarray,
) -> SplitFit:
    """Arm 2 on ONE split: every gene, weighted by the chance of still being observed.

    Shared by the random-fold run and the leave-one-site-out run, so the two
    cannot drift apart. Everything learned is fitted on `tr` only.
    """
    scaler = _Standardiser(expression[tr])
    check_fold_contained("the scaler", scaler.n_fitted, len(tr))
    x_tr, x_te = scaler.apply(expression[tr]), scaler.apply(expression[te])
    kept_ids = [g for g, u in zip(gene_ids, scaler.usable) if u]

    times = clinical["duration"].to_numpy()[tr]
    events = clinical["event"].to_numpy().astype(bool)[tr]

    # Survived past the horizon, with censored-before-horizon patients carrying
    # no weight because they say nothing about it.
    primary = list(horizons)[0] if not isinstance(horizons, (int, float)) else horizons
    label = (times > primary).astype(int)
    g = censoring_distribution(times, events)
    weight = np.zeros(len(times))
    past = times > primary
    died_before = (times <= primary) & events
    g_at_h = float(np.asarray(g(primary)))
    g_before = np.asarray(g.before(times), dtype=float)
    if g_at_h > 0:
        weight[past] = 1.0 / g_at_h
    np.divide(1.0, g_before, out=weight, where=died_before & (g_before > 0))
    usable = weight > 0
    idx = np.flatnonzero(usable)
    splits = _inner_splits(len(idx))

    def genes_only(rows, labels, weights, c):
        # random_state is not optional: saga shuffles, and without a fixed seed
        # the report would not reproduce byte for byte on rerun.
        return LogisticRegression(
            solver="saga", l1_ratio=0.5, C=c, max_iter=MAX_ITER, tol=1e-3,
            random_state=INNER_SEED,
        ).fit(rows, labels, sample_weight=weights)

    best, best_score = None, -np.inf
    for c in LOGISTIC_C:
        scores = []
        for inner_tr, inner_te in splits:
            a, b = idx[inner_tr], idx[inner_te]
            model = genes_only(x_tr[a], label[a], weight[a], c)
            scores.append(_concordance(
                times[b], events[b], -model.predict_proba(x_tr[b])[:, 1]
            ))
        mean = float(np.mean(scores))
        if mean > best_score:
            best, best_score = c, mean

    oof = np.zeros(len(times))
    for inner_tr, inner_te in splits:
        a, b = idx[inner_tr], idx[inner_te]
        oof[b] = genes_only(x_tr[a], label[a], weight[a], best).predict_proba(x_tr[b])[:, 1]

    final = genes_only(x_tr[usable], label[usable], weight[usable], best)
    nonzero = np.flatnonzero(final.coef_[0] != 0)
    combiner = combine(clinical_lp[tr][idx], -oof[idx], times[idx], events[idx])
    molecular_te = -final.predict_proba(x_te)[:, 1]
    risk_te, surv_te = _apply_combiner(combiner, clinical_lp[te], molecular_te, horizons)
    weight_m = (float(combiner.params_["molecular"])
                if "molecular" in combiner.params_.index else 0.0)
    return SplitFit(risk_te, surv_te, [kept_ids[i] for i in nonzero], best, weight_m,
                    degenerate=len(nonzero) == 0 or float(np.std(molecular_te)) <= 1e-12,
                    score=np.asarray(molecular_te, dtype=float))


def fit_arm2(
    clinical: pd.DataFrame,
    expression: np.ndarray,
    assignment: folds_module.FoldAssignment,
    gene_ids: list[int],
    horizon: int,
    clinical_lp: np.ndarray | None = None,
    log=print,
) -> ArmResult:
    """Arm 2 across every fold, producing an out-of-fold prediction per patient."""
    if clinical_lp is None:
        clinical_lp = np.log(np.clip(clinical["npi"].to_numpy(), 1e-9, None))
    index = list(clinical.index)
    position = {pid: i for i, pid in enumerate(index)}
    horizons = list(horizon) if isinstance(horizon, (list, tuple)) else [horizon]
    risk = pd.Series(index=clinical.index, dtype=float)
    survival = {h: pd.Series(index=clinical.index, dtype=float) for h in horizons}
    score = pd.Series(index=clinical.index, dtype=float)
    result = ArmResult("Arm 2 · all genes", risk, survival, score=score)

    for fold in range(assignment.n_folds):
        train_ids, held_ids = folds_module.split(assignment, fold)
        tr = np.array([position[p] for p in sorted(train_ids)])
        te = np.array([position[p] for p in sorted(held_ids)])
        fitted = fit_split_arm2(
            clinical, expression, tr, te, gene_ids, horizons, clinical_lp
        )
        held = sorted(held_ids)
        risk.loc[held] = fitted.risk
        if fitted.score is not None:
            score.loc[held] = fitted.score
        for h in horizons:
            survival[h].loc[held] = fitted.survival[h]
        result.genes_by_fold[fold] = fitted.genes
        result.penalty_by_fold[fold] = fitted.penalty
        log(f"  arm 2 fold {fold}: C={fitted.penalty}, {len(fitted.genes)} genes kept, "
            f"molecular weight {fitted.molecular_weight:+.3f}")

    if risk.isna().any():  # pragma: no cover
        raise ProtocolError("arm 2 left patients without an out-of-fold prediction")
    return result
