import sys
import time
import argparse
import traceback

from cli.config import CLIConfig
from cli.update import CLITimingSourceUpdater
from backend.utils.logger import logger

TIMING_SOURCES_PATH = "./timing_sources"
TMG_MASTER_DB_PATH = "./timing_sources/TMGMaster.sqlite3.db"

# Load configuration
cli_config = CLIConfig(load_error=False)

# Initialize logger
logger = logger()

# Parse arg
parser = argparse.ArgumentParser(description="Update the initial parfile and/or the pulse template of a timing source. All archives will be reprocessed and the latest timing will be rerun. If neither --par nor --template is given, the template (paas.std) and initial parfile (parfile_bak/initial_parfile.bak) changed in place are used, or, if neither was changed, the latest timing model (pulsar.par) is used as the new initial parfile.")
parser.add_argument("--psr", type=str, required=True, help="Pulsar name.")
parser.add_argument("--parfile", type=str, default=None, help="New initial parfile.")
parser.add_argument("--template", type=str, default=None, help="New pulse template.")
parser.add_argument("--keep-parfile", action="store_true", default=False, help="Only replace the initial parfile, and keep the current timing model (pulsar.par).")
parser.add_argument("--allow-missing", action="store_true", default=False, help="Proceed even if some archives in master db do not exist on disk (their TOAs will be lost).")
parser.add_argument("--ncpus", type=int, default=1, help="Number of CPUs to use.")
parser.add_argument("--skip-checkers", action="store_true", default=False, help="Skip running checkers after timing.")
parser.add_argument("--skip-dealiasing", action="store_true", default=False, help="Skip running dealiasing pipeline after timing.")
parser.add_argument("--confirm", action="store_true", help="Confirm without asking.")
args = parser.parse_args()

if args.keep_parfile and args.parfile is None:
    parser.error("--keep-parfile can only be used with --parfile")

# Check inputs before touching anything
try:
    updater = CLITimingSourceUpdater(
        args.parfile, 
        args.template, 
        args.keep_parfile, 
        TIMING_SOURCES_PATH, 
        args.psr, 
        TMG_MASTER_DB_PATH, 
        cli_config.config["backends"], 
        allow_missing=args.allow_missing, 
        ncpus=args.ncpus, 
        run_checkers=not args.skip_checkers, 
        run_dealiasing=not args.skip_dealiasing, 
        logger=logger.copy()
    )
except Exception as e:
    logger.error(f"Invalid input: {e}")
    sys.exit(1)

# Show information
print(f"Updating timing source: {args.psr}")
if "timing_model" in updater.detected_changes:
    print("Template and initial parfile are unchanged. Update the initial parfile to the latest parfile.")
elif len(updater.detected_changes) > 0:
    print(f"Changed in place (detected): {', '.join(updater.detected_changes)}")
print(f"New initial parfile: {updater.parfile}")
print(f"Replace current timing model (pulsar.par): {updater.parfile is not None and not updater.keep_parfile}")
print(f"New pulse template: {updater.template}")
print(f"All archives will be reprocessed and the latest timing will be rerun.")

# Show changes to the initial parfile
diff = updater.get_initial_parfile_diff()
if len(diff) > 0:
    print("Changes to the initial parfile:")
    print("\n".join(diff))

# Ask for confirmation
if not args.confirm:
    response = input("Continue? (y/n): ")
    if response != "y":
        print("Update cancelled by user.")
        exit()
else:
    for i in range(2):
        print(f"Continuing in {2 - i} seconds...", end="\r")
        time.sleep(1)

# Update (the timing source is restored from the snapshot if anything fails)
try:
    n_timed, snapshot_path = updater.update()
except (Exception, KeyboardInterrupt):
    logger.error(f"Update failed for {args.psr} and the timing source has been restored. Please refer to the traceback below. ")
    logger.error(traceback.format_exc())
    sys.exit(1)

logger.success(f"Timing source {args.psr} updated ({n_timed} timing rerun). Backup saved to {snapshot_path}")
