"""Run Section 7 removals from I11 or the uniform-mixing W7 architecture."""
import argparse
from functools import partial
import json
from pathlib import Path
import signal
import sys

from removal_experiments import DATASETS, DEFAULT_DATASETS, SEEDS, VARIANTS, REUSABLE_VARIANTS, make_spec
from removal_reuse import prepare_reuse, import_reuse
from run_cumulative import ROOT, run_study, write_results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--reference-model", choices=("I11", "W7"), default="I11",
                        help="Removal reference: original I11 (default) or uniform-mixing W7. W0 denotes the selected reference.")
    parser.add_argument("--output-root", type=Path,
                        help="Output directory (default: removal_results for I11; removal_results_uniform for W7).")
    parser.add_argument("--reuse-cumulative", type=Path, metavar="ROOT",
                        help="Reuse completed I11 as W0 and I10 as W10 from this cumulative output root.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DEFAULT_DATASETS),
                        help="Datasets to run (default: qata MosMed); select kvasir explicitly.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--experiments", nargs="+", choices=VARIANTS,
                        help="Variants to run (default: all; omit redundant W7 when W7 is the reference).")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--precision", choices=("16-mixed", "bf16-mixed", "32"), default="16-mixed")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved specs without ML imports or writes.")
    parser.add_argument("--preflight-only", action="store_true", help="Validate data, CUDA, and model tests without training.")
    args = parser.parse_args(argv)
    if args.output_root is None:
        args.output_root = ROOT / ("removal_results_uniform" if args.reference_model == "W7" else "removal_results")
    if args.experiments is None:
        args.experiments = [v for v in VARIANTS if not (args.reference_model == "W7" and v == "W7")]
    if args.reference_model == "W7":
        if "W7" in args.experiments:
            parser.error("W7 is already the uniform reference; select W0 to run the reference model.")
        if args.reuse_cumulative:
            parser.error("--reuse-cumulative applies only to the I11 reference; I11/I10 do not match uniform W0/W10.")
    if args.workers < 0 or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("workers must be nonnegative and seeds must be in [0, 2**32).")
    for values in (args.datasets, args.seeds, args.experiments):
        if len(values) != len(set(values)):
            parser.error("Duplicate datasets, seeds, or experiments would duplicate runs.")
    # Run the reference first, sharing its untrained common tensors with each removal.
    variants = sorted(args.experiments, key=VARIANTS.index)
    specs = [make_spec(dataset, variant, seed, args.data_root, args.output_root,
                       workers=args.workers, precision=args.precision,
                       save_predictions=args.save_predictions, reference_model=args.reference_model)
             for dataset in args.datasets for seed in args.seeds for variant in variants]
    if args.reuse_cumulative:
        source = args.reuse_cumulative.resolve()
        destination = args.output_root.resolve()
        if source == destination or source in destination.parents or destination in source.parents:
            parser.error("Cumulative and removal output directories must be separate, non-nested directories.")
        for spec in specs:
            if spec["experiment"] in REUSABLE_VARIANTS:
                spec["reuse_cumulative_root"] = str(source)
                spec["reused_experiment"] = REUSABLE_VARIANTS[spec["experiment"]]
                spec["reused_from"] = str(source / spec["dataset"] / spec["reused_experiment"] /
                                          f"seed_{spec['seed']}")
    reused = sum("reused_from" in spec for spec in specs)
    print(f"{len(specs)} rows; {len(specs) - reused} train/test runs; {reused} reused; "
          f"{args.reference_model} reference; batch size 32.", flush=True)
    if args.dry_run:
        print(json.dumps(specs, indent=2))
        return 0
    return run_study(specs, args, results_writer=partial(write_results, removals=True),
                     model_tests=("test_cumulative_models.py", "test_removal_models.py"),
                     prepare_study=prepare_reuse, initialize_study=import_reuse)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume; see results.csv.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
