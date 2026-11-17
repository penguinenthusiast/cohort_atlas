"""The command line. One command per milestone-1 step, both deterministic."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import audit, cohort, snapshot
from . import endpoint as endpoint_module
from .errors import CohortAtlasError

DEFAULT_DATA = Path("data/metabric")
DEFAULT_REPORT = Path("reports/cohort-audit.md")
DEFAULT_BASELINE_REPORT = Path("reports/clinical-baseline.md")
DEFAULT_FOLDS = Path("data/folds.csv")
DEFAULT_EXPRESSION = Path("data/expression")
DEFAULT_INCREMENT_REPORT = Path("reports/molecular-increment.md")
DEFAULT_TRANSPORT_REPORT = Path("reports/transport.md")
DEFAULT_PROFILE_REPORT = Path("reports/expression-profile.md")


def _build(data_dir: Path) -> tuple[cohort.CohortBuild, dict]:
    manifest = snapshot.verify(data_dir)
    files = snapshot.load_all(data_dir)
    build = cohort.build(
        files["patient-clinical"],
        files["sample-clinical"],
        files["samples"],
        files["mrna-sample-ids"],
    )
    return build, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cohort-atlas", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("snapshot", help="download and freeze the cBioPortal responses")
    freeze.add_argument("--data", type=Path, default=DEFAULT_DATA)

    check = sub.add_parser("verify", help="recompute every checksum against the manifest")
    check.add_argument("--data", type=Path, default=DEFAULT_DATA)

    run = sub.add_parser("audit", help="apply the eligibility rules and write the cohort report")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run.add_argument("--report", type=Path, default=DEFAULT_REPORT)

    fit = sub.add_parser("baseline", help="fit the clinical baselines and score them out of fold")
    fit.add_argument("--data", type=Path, default=DEFAULT_DATA)
    fit.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    fit.add_argument("--report", type=Path, default=None)
    fit.add_argument("--endpoint", choices=sorted(endpoint_module.ENDPOINTS), default="os",
                     help="which declared endpoint to fit on (D41). Default is the primary.")

    grab = sub.add_parser("expression", help="fetch and freeze the expression matrix")
    grab.add_argument("--out", type=Path, default=DEFAULT_EXPRESSION)

    inc = sub.add_parser("increment", help="run both molecular arms and report the increment")
    inc.add_argument("--data", type=Path, default=DEFAULT_DATA)
    inc.add_argument("--expression", type=Path, default=DEFAULT_EXPRESSION)
    inc.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    inc.add_argument("--baseline", type=Path, default=Path("reports"))
    inc.add_argument("--report", type=Path, default=None)
    inc.add_argument("--endpoint", choices=sorted(endpoint_module.ENDPOINTS), default="os",
                     help="which declared endpoint to measure on (D41). Default is the primary.")
    inc.add_argument("--render-only", action="store_true",
                     help="re-render the report from saved figures, without refitting")

    adj = sub.add_parser(
        "adjusted", help="fit Arm 3: the molecular score on top of the age-aware baseline"
    )
    adj.add_argument("--data", type=Path, default=DEFAULT_DATA)
    adj.add_argument("--expression", type=Path, default=DEFAULT_EXPRESSION)
    adj.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    adj.add_argument("--baseline", type=Path, default=Path("reports"))
    adj.add_argument("--report", type=Path, default=None)
    adj.add_argument("--endpoint", choices=sorted(endpoint_module.ENDPOINTS), default="os",
                     help="which declared endpoint to measure on (D41). Default is the primary.")
    adj.add_argument("--render-only", action="store_true",
                     help="re-render the report from saved figures, without refitting")

    prof = sub.add_parser("profile", help="describe the expression matrix (D31)")
    prof.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prof.add_argument("--expression", type=Path, default=DEFAULT_EXPRESSION)
    prof.add_argument("--report", type=Path, default=DEFAULT_PROFILE_REPORT)

    trans = sub.add_parser("transport", help="hold out each site whole and refit")
    trans.add_argument("--data", type=Path, default=DEFAULT_DATA)
    trans.add_argument("--expression", type=Path, default=DEFAULT_EXPRESSION)
    trans.add_argument("--baseline", type=Path, default=Path("reports"))
    trans.add_argument("--report", type=Path, default=DEFAULT_TRANSPORT_REPORT)

    pub = sub.add_parser("publish", help="build the explorer's payload from the reports")
    pub.add_argument("--data", type=Path, default=DEFAULT_DATA)
    pub.add_argument("--reports", type=Path, default=Path("reports"))
    pub.add_argument("--out", type=Path, default=Path("docs/explorer/cohort.json"))

    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            manifest = snapshot.freeze(args.data)
            total = sum(e["bytes"] for e in manifest["files"].values())
            print(f"froze {len(manifest['files'])} files ({total:,} bytes) into {args.data}")
            print(f"retrieved {manifest['retrieved_utc']}")
            return 0

        if args.command == "verify":
            manifest = snapshot.verify(args.data)
            print(f"snapshot matches its manifest ({len(manifest['files'])} files)")
            return 0

        if args.command == "publish":
            from . import publish as publish_module
            from .cohort import model_cohort

            build_result, _ = _build(args.data)
            records = model_cohort(build_result)
            bundle = publish_module.build(records, args.reports)
            size = publish_module.write(bundle, args.out)
            print(f"{len(bundle['patients']):,} patient rows, {size / 1024:.0f} KB")
            print(f"increment {bundle['increment']['text']}, "
                  f"floor {bundle['noise_floor']:.3f}")
            print(f"wrote {args.out}")
            return 0

        if args.command in ("profile", "transport"):
            import numpy as np

            from . import baseline as baseline_module
            from . import expression as expression_module
            from . import increment as increment_module
            from .cohort import model_cohort

            build, _ = _build(args.data)
            records = model_cohort(build)
            clinical = baseline_module.frame(records)
            matrix = expression_module.load(args.expression)
            values = matrix.for_patients(list(clinical.index))
            site = np.array([r.acquisition_cohort for r in records])

            if args.command == "profile":
                from . import profile as profile_module

                described = profile_module.build(
                    values, site, clinical["npi"].to_numpy(),
                    clinical["duration"].to_numpy(),
                    clinical["event"].to_numpy().astype(bool),
                )
                profile_module.write_report(described, args.report)
                print(f"{described.n_patients:,} x {described.n_genes:,}, "
                      f"{described.constant_genes:,} constant genes")
                print("site share of PC variance: "
                      + ", ".join(f"PC{i+1} {s:.1%}"
                                  for i, s in enumerate(described.pc_site_share)))
                print(f"wrote {args.report}")
                return 0

            from . import transport as transport_module

            predictions = increment_module.load_baseline_predictions(
                args.baseline / baseline_module.PREDICTIONS_NAME
            )
            lp = increment_module.clinical_predictor(predictions, list(clinical.index))
            result = transport_module.run(clinical, values, list(matrix.gene_ids), site, lp)
            figures = args.report.parent / increment_module.FIGURES_NAME
            random_fold = None
            if figures.exists():
                cached = increment_module.load_figures(figures)
                random_fold = {
                    name: next(
                        c["delta"].format() for c in cells
                        if c["metric"] == "concordance" and c["horizon"] == 60
                    )
                    for name, cells in cached["arms"].items()
                }
            transport_module.write_report(result, random_fold, args.report)
            print(f"{len(result['sites'])} sites held out, {result['n']:,} patients")
            print(f"wrote {args.report}")
            return 0

        if args.command == "expression":
            from . import expression as expression_module  # needs the `baseline` extra

            manifest = expression_module.fetch(args.out)
            print(f"{manifest['present_genes']:,} genes x {manifest['samples']:,} samples, "
                  f"{manifest['wire_bytes'] / 1e6:.0f} MB on the wire")
            return 0

        if args.command == "adjusted":
            from . import adjusted as adjusted_module
            from . import baseline as baseline_module
            from . import expression as expression_module
            from . import folds as folds_module
            from . import increment as increment_module
            from .cohort import model_cohort

            endpoint = endpoint_module.get(args.endpoint)
            report = args.report or Path("reports") / adjusted_module.REPORT_NAME
            reports_dir = report.parent

            build, _ = _build(args.data)
            records = model_cohort(build)
            endpoint_module.check_consistent(records)
            figures_path = reports_dir / adjusted_module.figures_name(endpoint)

            if not args.render_only:
                clinical = baseline_module.frame(records, endpoint)
                assignment = folds_module.read(args.folds)
                folds_module.validate(assignment, records)
                matrix = expression_module.load(args.expression)
                predictions_path = args.baseline / baseline_module.predictions_name(endpoint)
                predictions = increment_module.load_baseline_predictions(predictions_path)
                result = adjusted_module.run(
                    clinical, matrix, assignment, predictions, endpoint=endpoint
                )
                result["baseline_predictions"] = predictions_path.name
                adjusted_module.save_figures(result, figures_path)

            # The report holds all three endpoints, so it renders from whichever
            # figure files exist. Running the three commands in any order fills it
            # in, and the last one to finish produces the complete page.
            figures, arm1 = {}, {}
            for key in sorted(endpoint_module.ENDPOINTS):
                one = endpoint_module.get(key)
                path = reports_dir / adjusted_module.figures_name(one)
                if path.exists():
                    figures[key] = adjusted_module.load_figures(path)
                committed = reports_dir / increment_module.figures_name(one)
                if committed.exists():
                    arm1[key] = increment_module.load_figures(committed)
            if not figures:
                raise CohortAtlasError(
                    "no adjusted figures exist yet, so there is nothing to render. "
                    "Run `cohort-atlas adjusted --endpoint dss` first."
                )
            primary = increment_module.load_figures(
                reports_dir / increment_module.FIGURES_NAME
            )
            adjusted_module.write_report(figures, primary, arm1, report)

            branch = adjusted_module.outcome(figures)
            headline = adjusted_module.cell(
                figures[endpoint.key]["pinned"], baseline_module.PRIMARY_HORIZON
            )
            print(f"{adjusted_module.ARM} on {endpoint.label}: "
                  f"{headline['delta'].format()} against Baseline {adjusted_module.CARRIED}")
            print(f"interval contains zero: "
                  f"{'yes' if headline['delta'].spans_zero else 'no'}")
            print(f"endpoints rendered: {', '.join(sorted(figures))}")
            print(f"D56 outcome: {branch if branch else 'not decidable yet (needs dss and other)'}")
            print(f"wrote {report}")
            return 0

        if args.command == "increment":
            from . import baseline as baseline_module
            from . import expression as expression_module
            from . import folds as folds_module
            from . import increment as increment_module
            from .cohort import model_cohort

            endpoint = endpoint_module.get(args.endpoint)
            report = args.report or Path("reports") / increment_module.report_name(endpoint)

            build, _ = _build(args.data)
            records = model_cohort(build)
            endpoint_module.check_consistent(records)
            clinical = baseline_module.frame(records, endpoint)
            assignment = folds_module.read(args.folds)
            folds_module.validate(assignment, records)
            matrix = expression_module.load(args.expression)
            predictions_path = args.baseline / baseline_module.predictions_name(endpoint)
            predictions = increment_module.load_baseline_predictions(predictions_path)
            figures = report.parent / increment_module.figures_name(endpoint)
            if args.render_only:
                result = increment_module.load_figures(figures)
            else:
                result = increment_module.run(
                    clinical, matrix, assignment, predictions, endpoint=endpoint
                )
                result["baseline_predictions"] = predictions_path.name
                increment_module.save_figures(result, figures)

            if endpoint.key == "os":
                increment_module.write_report(result, report)
            elif endpoint.key == "dss":
                support = endpoint_module.support(records, assignment)
                primary_figures = increment_module.load_figures(
                    report.parent / increment_module.FIGURES_NAME
                )
                control_path = report.parent / increment_module.figures_name(
                    endpoint_module.OTHER_CAUSE
                )
                control = (
                    increment_module.load_figures(control_path)
                    if control_path.exists() else None
                )
                primary_predictions = increment_module.load_baseline_predictions(
                    args.baseline / baseline_module.predictions_name(
                        endpoint_module.PRIMARY
                    )
                )
                increment_module.write_secondary_report(
                    result,
                    support,
                    primary_figures,
                    increment_module.baseline_cells(predictions, clinical),
                    increment_module.baseline_cells(
                        primary_predictions,
                        baseline_module.frame(records, endpoint_module.PRIMARY),
                    ),
                    control,
                    report,
                )
            else:
                # D48: a control, never a result. Its figures are committed and the
                # secondary's report reads them; it gets no report of its own,
                # because a report is how a number starts being quoted.
                print(f"control figures only; wrote {figures}")
                cell = next(
                    c for c in result["arms"]["Arm 1 · screened Cox"]
                    if c["metric"] == "concordance" and c["horizon"] == 60
                )
                print(f"other-cause increment at 60 months: {cell['delta'].format()}")
                return 0

            primary = result["primary"]
            print(f"primary increment: {primary['delta'].format()} "
                  f"({primary['arm']} vs {primary['baseline_label']})")
            print(f"interval contains zero: "
                  f"{'yes' if primary['delta'].spans_zero else 'no'}")
            print(f"wrote {report}")
            return 0

        if args.command == "baseline":
            from . import baseline as baseline_module  # needs the `baseline` extra
            from .cohort import model_cohort

            endpoint = endpoint_module.get(args.endpoint)
            report = args.report or Path("reports") / baseline_module.report_name(endpoint)
            build, manifest = _build(args.data)
            records = model_cohort(build)
            result = baseline_module.run(records, args.folds, endpoint=endpoint)
            baseline_module.write_report(result, manifest, report)
            predictions = report.parent / baseline_module.predictions_name(endpoint)
            baseline_module.write_predictions(result, result["data"], predictions)
            stronger = result["baselines"][result["stronger"]]
            primary = stronger["scores"][baseline_module.PRIMARY_HORIZON]["concordance"]
            print(f"{result['n']:,} patients, {result['events']:,} deaths, "
                  f"{result['folds'].n_folds} folds (seed {result['folds'].seed})")
            for name in ("A", "B"):
                entry = result["baselines"][name]
                score = entry["scores"][baseline_module.PRIMARY_HORIZON]["concordance"]
                print(f"  {entry['label']}: Uno's C {score.format()}")
            print(f"the bar on {endpoint.label} is {stronger['label']} at {primary.format()}")
            print(f"wrote {report} and {predictions}")
            return 0

        build, manifest = _build(args.data)
        result = audit.run(build)
        audit.write_report(result, manifest, args.report)
        print(f"{result['n_eligible']:,} of {result['n_total']:,} patients eligible")
        print(f"{result['outcome']['deaths']:,} deaths, "
              f"median follow-up {result['follow_up']['median']:.1f} months")
        disagree = result["npi"]["disagree_with_published"]
        if disagree:
            print(f"clinical index: {disagree:,} of {result['npi']['checked']:,} supplied "
                  "NPI values disagree with the published definition (D5)")
        print(f"wrote {args.report}")
        return 0
    except CohortAtlasError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
