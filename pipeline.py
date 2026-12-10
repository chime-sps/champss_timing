import os
import time
import traceback
import sys
import argparse
from backend.pipeline import TimingPipeline
from backend.utils import logger
from cli.source import TimingSources
from backend.source import TimingSourceLockedError

import ssl
ssl._create_default_https_context = ssl._create_unverified_context  # To avoid SSL error on Narval

# Initialize logger
logger = logger.logger()

# Load timing sources
sources = TimingSources(load_error=False, logger=logger.copy())

# Parse arg
parser = argparse.ArgumentParser(description="CHAMPSS Timing Main Pipeline.")
parser.add_argument("--ncpus", type=int, default=1, help="Number of CPUs to use.")
parser.add_argument("--psr", type=str, action="append", help="Pulsar name (can be given multiple times; run timing for all pulsars if not specified).")
parser.add_argument("--no-beep", action="store_true", help="Disable beep sound at the end of the script.")
parser.add_argument("--no-cleanup", action="store_true", default=False, help="Disable cleaning up temporary files after pipeline run.")
parser.add_argument("--skip-checkers", action="store_true", default=False, help="Skip running checkers after timing.")
parser.add_argument("--skip-dealiasing", action="store_true", default=False, help="Skip running dealiasing pipeline after timing.")
args = parser.parse_args()

# Remove duplicated pulsars (keep order)
if args.psr is not None:
    args.psr = list(dict.fromkeys(args.psr))

# Get run_checkers
run_checkers = True
if args.skip_checkers:
    run_checkers = False
    print("Skipping checkers after timing.")

run_dealiasing = True
if args.skip_dealiasing:
    run_dealiasing = False
    print("Skipping dealiasing after timing.")

print(f"Number of CPUs: {args.ncpus}")
print(f"Pulsar: {', '.join(args.psr) if args.psr else 'all'}")
print(f"Run checkers: {run_checkers}")
print(f"Run dealiasing: {run_dealiasing}")
print(f"Clean up temporary files: {not args.no_cleanup}")
print(f"Start timing... (press Ctrl+C to cancel)")
time.sleep(3)

# Fetch master db
with sources.masterdb(readonly=True) as tm_hdl:
    # Load pulsars
    pulsars = sources.list() if args.psr is None else args.psr

    # Get timing sources
    timing_sources = []
    for pulsar in pulsars:
        # Check if pulsar directory exists
        if pulsar not in sources:
            logger.error(f"Pulsar directory not found: {sources.get_psrdir_path(pulsar)}")
            continue

        # Query master db
        try:
            source = sources.load(pulsar, with_data=True, tm_hdl=tm_hdl)
        except TimingSourceLockedError as e:
            logger.error(str(e)) # e.g., an update killed before it finished: skip until restored
            continue

        # Check if model exists
        if not os.path.exists(source.paths.parfile):
            logger.error(f"Model file not found: {source.paths.parfile}")
            continue

        # Check if template exists
        if not os.path.exists(source.paths.template):
            logger.error(f"Template file not found: {source.paths.template}")
            continue

        # Check if there are files to process
        if source.count_obs()["total"] == 0:
            logger.error(f"No data to process for {pulsar}")
            continue

        timing_sources.append(source)

# Pulsars requested by --psr but skipped above (e.g., not found) count as failures
# ^ when running all pulsars, skipped ones (e.g., a new source without data yet) are not failures
skipped_requested = [] if args.psr is None else [p for p in pulsars if p not in [s.psr for s in timing_sources]]

# Start timing
timing_results = []
for source in timing_sources:
    counts = source.count_obs()
    logger.debug(f"Timing {source.psr}")
    logger.debug(f"> PsrDir: {source.psrdir}")
    logger.debug(f"> Model: {source.paths.parfile}")
    logger.debug(f"> Template: {source.paths.template}")
    logger.debug(f"> Data: ")
    for c in counts:
        logger.debug(f"> {c}: {counts[c]}", layer=1)
    timing_results.append({"psr": source.psr, "n_files": counts["total"], "success": True, "n_timed": 0})

    try:
        # Start timing
        logger.debug(f"Starting pipeline for {source.psr}")
        with TimingPipeline(
                source=source,
                run_checkers=run_checkers,
                run_dealiasing=run_dealiasing,
                logger=logger.copy(),
                workspace_cleanup=not args.no_cleanup,
                workspace_root=sources.paths.workspace,
                n_pools=args.ncpus
        ) as ctim:
            timing_results[-1]["n_timed"] = ctim.run()["n_timed"]
        
    except Exception as e:
        logger.error(f"Error while timing {source.psr}: {e}")
        logger.error(traceback.format_exc())
        timing_results[-1]["success"] = False
    
    # Update master db
    try:
        with sources.masterdb(readonly=False) as tm_hdl:
            tm_hdl.update_timing(
                psr_id=source.psr, 
                timing_dir=os.path.abspath(source.psrdir),
                last_updated=time.time(), 
                last_status="ok" if timing_results[-1]["success"] else "error", 
                notes={}, 
                create_if_not_exists=True
            )
        logger.success("Status synced with master db.")
    except Exception as e:
        logger.error(f"Error while syncing status with master db: {e}")
        logger.error(traceback.format_exc())

# Send alert when finished
if not args.no_beep:
    logger.cli_alert()

# If any timing failed (or nothing could be timed, or a requested pulsar was skipped), end with a non-zero exit code
if len(skipped_requested) > 0:
    logger.error(f"Requested pulsars skipped: {', '.join(skipped_requested)}. Check if the pulsar names are correct and if the data is available.")
if len(timing_results) == 0 or not all(r["success"] for r in timing_results) or len(skipped_requested) > 0:
    sys.exit(1)