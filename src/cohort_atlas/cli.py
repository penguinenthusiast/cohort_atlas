"""The command line. One command per milestone-1 step, both deterministic."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import audit, cohort, snapshot
from .errors import CohortAtlasError

DEFAULT_DATA = Path("data/metabric")
DEFAULT_REPORT = Path("reports/cohort-audit.md")
DEFAULT_BASELINE_REPORT = Path("reports/clinical-baseline.md")
DEFAULT_FOLDS = Path("data/folds.csv")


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
    fit.add_argument("--report", type=Path, default=DEFAULT_BASELINE_REPORT)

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

        if args.command == "baseline":
            from . import baseline as baseline_module  # needs the `baseline` extra
            from .cohort import model_cohort

            build, manifest = _build(args.data)
            records = model_cohort(build)
            result = baseline_module.run(records, args.folds)
            baseline_module.write_report(result, manifest, args.report)
            stronger = result["baselines"][result["stronger"]]
            primary = stronger["scores"][baseline_module.PRIMARY_HORIZON]["concordance"]
            print(f"{result['n']:,} patients, {result['events']:,} deaths, "
                  f"{result['folds'].n_folds} folds (seed {result['folds'].seed})")
            for name in ("A", "B"):
                entry = result["baselines"][name]
                score = entry["scores"][baseline_module.PRIMARY_HORIZON]["concordance"]
                print(f"  {entry['label']}: Uno's C {score.format()}")
            print(f"the bar for M3 is {stronger['label']} at {primary.format()}")
            print(f"wrote {args.report}")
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
