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
parser = argparse.ArgumentParser(description="Update the initial parfile and/or the pulse template of a timing source. All archives will be reprocessed and the latest timing will be rerun.")
parser.add_argument("--psr", type=str, required=True, help="Pulsar name.")
parser.add_argument("--par", type=str, default=None, help="New initial parfile.")
parser.add_argument("--template", type=str, default=None, help="New pulse template.")
parser.add_argument("--keep-parfile", action="store_true", default=False, help="Only replace the initial parfile, and keep the current timing model (pulsar.par).")
parser.add_argument("--allow-missing", action="store_true", default=False, help="Proceed even if some archives in master db do not exist on disk (their TOAs will be lost).")
parser.add_argument("--ncpus", type=int, default=1, help="Number of CPUs to use.")
parser.add_argument("--skip-checkers", action="store_true", default=False, help="Skip running checkers after timing.")
parser.add_argument("--skip-dealiasing", action="store_true", default=False, help="Skip running dealiasing pipeline after timing.")
parser.add_argument("--confirm", action="store_true", help="Confirm without asking.")
args = parser.parse_args()

if args.keep_parfile and args.par is None:
    parser.error("--keep-parfile can only be used with --par")

# Check inputs before touching anything
try:
    updater = CLITimingSourceUpdater(TIMING_SOURCES_PATH, args.psr, TMG_MASTER_DB_PATH, cli_config.config["backends"], logger=logger.copy())
    template_info = updater.check(par=args.par, template=args.template, keep_parfile=args.keep_parfile, allow_missing=args.allow_missing)
except Exception as e:
    logger.error(f"Invalid input: {e}")
    sys.exit(1)

# Show information
print(f"Updating timing source: {args.psr}")
print(f"New initial parfile: {args.par}")
print(f"Replace current timing model (pulsar.par): {args.par is not None and not args.keep_parfile}")
print(f"New pulse template: {args.template}")
print(f"All archives will be reprocessed and the latest timing will be rerun.")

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

# Update
updater.backup()
try:
    update_notes = updater.apply(par=args.par, template=args.template, template_info=template_info, keep_parfile=args.keep_parfile)
    n_timed = updater.rebuild(update_notes, n_pools=args.ncpus, run_checkers=not args.skip_checkers, run_dealiasing=not args.skip_dealiasing)
except (Exception, KeyboardInterrupt):
    logger.error(f"Update failed for {args.psr}. Please refer to the traceback below. ")
    logger.error(traceback.format_exc())
    updater.restore()
    sys.exit(1)

backup_zip = updater.finalize()
logger.success(f"Timing source {args.psr} updated ({n_timed} timing rerun). Backup saved to {backup_zip}")
