import sys
import time
import argparse
import traceback

from cli.source import TimingSources
from cli.merge import CLITimingModelMerger, CLITimingModelForceMerger
from backend.utils.logger import logger

N_RETIMED_WARNING = 30 # warn if more than this number of observations will be retimed

# Initialize logger
logger = logger()

# Load timing sources
sources = TimingSources(load_error=False, logger=logger.copy())

# Parse arg
parser = argparse.ArgumentParser(description="Merge a timing model into a timing source: replace the current timing model (pulsar.par) and rerun timing from where it was fitted. TOAs are not changed (use the update tool to change the initial parfile or template, which reprocesses all archives).")
parser.add_argument("--psr", type=str, required=True, help="Pulsar name.")
source_group = parser.add_mutually_exclusive_group(required=True)
source_group.add_argument("--dealiased", action="store_true", default=False, help="Merge the dealiased solution (<psrdir>/dealiasing/dealiased.par). Timing is rerun from FINISH in the parfile (overrides --from-mjd; --from-mjd is used only if FINISH is not found).")
source_group.add_argument("--parfile", type=str, default=None, help="Merge a given parfile. Timing is rerun from --from-mjd if given, otherwise only the latest timing is rerun.")
parser.add_argument("--from-mjd", type=float, default=None, help="Rerun timing from this MJD (i.e., remove the timing info on or after this day).")
parser.add_argument("--latest-only", action="store_true", default=False, help="Only remove and rerun the latest timing info (by timestamp, even if it is a backfill timing info). Overrides FINISH with --dealiased; cannot be used with --from-mjd.")
parser.add_argument("--ncpus", type=int, default=1, help="Number of CPUs to use.")
parser.add_argument("--skip-checkers", action="store_true", default=False, help="Skip running checkers after timing.")
parser.add_argument("--skip-dealiasing", action="store_true", default=False, help="Skip running dealiasing pipeline after timing.")
parser.add_argument("--force", action="store_true", help="Only replace the timing model (pulsar.par) without sanity checks, a backup or rerunning timing (equivalent to replacing pulsar.par by a new parfile manually).")
parser.add_argument("--confirm", action="store_true", help="Confirm without asking.")
args = parser.parse_args()

# Sanity check the input
if args.latest_only and args.from_mjd is not None:
    parser.error("--latest-only cannot be used with --from-mjd")
if args.latest_only and args.force:
    parser.error("--latest-only cannot be used with --force (timing is not rerun)")

# Check inputs before touching anything
try:
    # Load timing source
    source = sources.load(args.psr, with_data=True)

    # Timing model to merge
    if args.dealiased:
        parfile = source.paths.dealiased_parfile
        merge_source = "dealiased"
    else:
        parfile = args.parfile
        merge_source = args.parfile

    # Choose the right merger to use
    if args.force:
        merger = CLITimingModelForceMerger(
            source=source,
            parfile=parfile,
            logger=logger.copy()
        )
    else:
        merger = CLITimingModelMerger(
            source=source, 
            parfile=parfile,
            from_mjd=args.from_mjd,
            use_finish=args.dealiased,
            latest_only=args.latest_only,
            merge_source=merge_source,
            ncpus=args.ncpus,
            run_checkers=not args.skip_checkers,
            run_dealiasing=not args.skip_dealiasing,
            workspace_root=sources.paths.workspace,
            logger=logger.copy()
        )

except Exception as e:
    logger.error(f"Invalid input: {e}")
    sys.exit(1)

# Force merge: only replace pulsar.par
if args.force:
    # Sanity check the input
    if args.from_mjd is not None:
        logger.error("Invalid input: --from-mjd cannot be used with --force (timing is not rerun).")
        sys.exit(1)

    # Print information about the force merge
    print(f"Force merging timing model into: {args.psr}")
    print(f"Timing model: {parfile} -> {source.paths.parfile}")
    print("No backup is taken and timing is not rerun. The next pipeline run continues timing from this timing model.")
    if not args.confirm and input("Continue? (y/n): ") != "y":
        print("Merge cancelled by user.")
        exit()

    try:
        merger.merge()
    except Exception as e:
        logger.error(f"Force merge failed: {e}")
        sys.exit(1)

    sys.exit(0)

# Show information
print(f"Merging timing model into: {args.psr}")
print(f"Timing model: {parfile}")
if merger.from_mjd is None:
    print(f"Only the latest timing will be rerun (from MJD {merger.mjd_keep}).")
    if args.latest_only:
        print("", f"(^as requested)")
elif merger.rerun_latest_only:
    print(f"No timing info on or after MJD {merger.from_mjd}. Only the latest timing will be rerun (from MJD {merger.mjd_keep}).")
else:
    print(f"Timing will be rerun from MJD {merger.from_mjd} (timing info after MJD {merger.mjd_keep} will be removed).")
print(f"Timing info to be removed: {merger.n_removed}")
print(f"Observations to be retimed: {len(merger.retimed_mjds)}" + (f" (MJD {merger.retimed_mjds[0]} - {merger.retimed_mjds[-1]})" if len(merger.retimed_mjds) > 0 else ""))

# Show changes to the timing model
diff = merger.get_diff()
if len(diff) > 0:
    print("Changes to the timing model:")
    print("\n".join(diff))

# Warn if many observations will be retimed
if len(merger.retimed_mjds) > N_RETIMED_WARNING:
    logger.warning(f"{len(merger.retimed_mjds)} observations will be retimed (more than {N_RETIMED_WARNING}). This may take a while. ")

# Ask for confirmation
if not args.confirm:
    response = input("Continue? (y/n): ")
    if response != "y":
        print("Merge cancelled by user.")
        exit()
else:
    for i in range(2):
        print(f"Continuing in {2 - i} seconds...", end="\r")
        time.sleep(1)

# Merge (the timing source is restored from the snapshot if anything fails)
try:
    n_timed, snapshot_path = merger.merge()
except (Exception, KeyboardInterrupt):
    logger.error(f"Merge failed for {args.psr} and the timing source has been restored. Please refer to the traceback below. ")
    logger.error(traceback.format_exc())
    sys.exit(1)

logger.success(f"Timing model merged into {args.psr} ({n_timed} timing rerun). Backup saved to {snapshot_path}")
