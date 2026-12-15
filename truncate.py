import time
import datetime
import os
import shutil
import argparse
import traceback
from astropy.time import Time
from backend.datastores.database import database, get_timing_info_before_mjd
from backend.pipecore.config import write_parfile
from backend.utils.utils import utils
from cli.source import TimingSources
from backend.source import TimingSourceLockedError

# Initialize parameters
sources = TimingSources(load_error=False)
pulsars = sources.list()

# Define arguments
parser = argparse.ArgumentParser(description="Truncate timing info for CHAMPSS Timing Pipeline. ")
parser.add_argument("--psr", type=str, help="Pulsar name.")
parser.add_argument("-m", "--mjd", type=int, help="Remove timing info later than this MJD.")
parser.add_argument("-d", "--days", type=int, help="Remove timing info within the last N days before today.")
parser.add_argument("-l", type=int, help="Remove timing info within the last N days before the latest timing entry.")
parser.add_argument("-n", type=int, help="Remove the latest N timing info entries.")
parser.add_argument("--delete-archive-cache", action="store_true", help="Delete archive cache.")
parser.add_argument("--delete-database", action="store_true", help="Delete database.")
parser.add_argument("--truncate-config", action="store_true", help="Truncate config.")
parser.add_argument("--confirm", action="store_true", help="Confirm without asking.")
args = parser.parse_args()

# Sanity check for -m -l -n arguments
if sum([args.mjd is not None, args.l is not None, args.n is not None, args.days is not None]) > 1:
    print("Only one of -m, -l, -n, or -d can be specified at a time.")
    exit()
    
# Sanity check for positive values of -m, -l, -n, and -d arguments
for name in ("mjd", "days", "l", "n"):
    v = getattr(args, name)
    if v is not None and v <= 0:
        parser.error(f"argument {name} must be positive")

# Get pulsars
if args.psr is None:
    # Show warning if no pulsar name is provided (so that all pulsars will be truncated)
    utils.print_warning(f"WARNING: No pulsar name provided. Will truncate all pulsars in {sources.paths.source_dir}")
    for i in range(5):
        print(f"Press Ctrl+C to cancel or wait {5-i} seconds to continue...", end="\r")
        time.sleep(1)
    response = input("Type 'confirm' to continue applying truncation for ALL pulsars: ")
    if response != "confirm":
        print("Truncation cancelled by user.")
        exit()
else:
    pulsars = [args.psr]

# Show information
print(f"Truncating timing info for pulsars: {pulsars}")
if args.mjd:
    print(f"Remove timing info later than MJD: {args.mjd}")
elif args.l:
    print(f"Remove timing info within the last N days before the latest timing entry: {args.l}")
elif args.n:
    print(f"Remove the latest N timing info entries: {args.n}")
elif args.days:
    print(f"Remove timing info within the last N days before today: {args.days}")
else:
    print(f"Truncate entire timing info: {not any([args.mjd, args.l, args.n])}")
print(f"Delete archive cache: {args.delete_archive_cache}")
print(f"Delete database: {args.delete_database}")
print(f"Truncate config: {args.truncate_config}")

# Ask for confirmation
if not args.confirm:
    response = input("Continue? (y/n): ")
    if response != "y":
        print("Truncation cancelled by user.")
        exit()
else:
    for i in range(2):
        print(f"Continuing in {2 - i} seconds...", end="\r")
        time.sleep(1)

# Loop through each pulsar and perform the operations
for pulsar in pulsars:
    if pulsar not in sources:
        print(f"Skipping truncation for {pulsar}. Pulsar directory does not exist.")
        continue

    try:
        source = sources.load(pulsar)
    except TimingSourceLockedError as e:
        utils.print_warning(f"Skipping truncation for {pulsar}. {e}")
        continue
    db_path = source.paths.db
    parfile_path = source.paths.parfile
    ar_cache_path = source.paths.archive_cache

    try:
        # Truncate timing info
        if os.path.exists(db_path):
            print(f"Truncating timing info for {pulsar} at {db_path}")

            # Get timing info
            print("Reading database")
            with database(db_path, readonly=True) as db:
                all_timing_info = db.get_all_timing_info()

            # Get mjds for timing info and sort them in descending order
            mjds = [max(info["obs_mjds"]) for info in all_timing_info]
            mjds.sort(reverse=True)

            # Determine the MJD threshold for truncation based on the provided arguments
            this_truncate_mjd = None
            this_truncate_timestamp = None # keep the timing info up to this timestamp (set by -n, or by the final safety check below for the MJD thresholds)
            if args.mjd:
                if args.mjd <= min(mjds):
                    print(f"Provided MJD {args.mjd} is earlier than the earliest timing info MJD {min(mjds)}")
                    print(f" Skipping truncation for {pulsar}")
                    continue
                
                this_truncate_mjd = args.mjd
            elif args.l:
                if max(mjds) - args.l <= min(mjds):
                    print(f"Truncating by {args.l} days before the latest timing info MJD {max(mjds)} would result in a truncation MJD earlier than the earliest timing info MJD {min(mjds)}")
                    print(f" Skipping truncation for {pulsar}")
                    continue
                
                this_truncate_mjd = max(mjds) - args.l
            elif args.n:
                if len(mjds) <= args.n:
                    print(f"Cannot truncate to the last {args.n} timing info entries because there are only {len(mjds)} entries available.")
                    print(f" Skipping truncation for {pulsar}")
                    continue

                # The latest N entries by timestamp (a BACKFILL entry has the same MJD as the entry before it, so the MJD cannot tell them apart)
                entry_keep = all_timing_info[-args.n - 1]
                this_truncate_timestamp = entry_keep["timestamp"]
                this_truncate_mjd = entry_keep["mjd"] # for the dealias history (removed by MJD as before)
            elif args.days:
                mjd_today = Time(datetime.datetime.now()).mjd
                this_truncate_mjd = mjd_today - args.days

                if this_truncate_mjd <= min(mjds):
                    print(f"Truncating by {args.days} days before today would result in a truncation MJD earlier than the earliest timing info MJD {min(mjds)}")
                    print(f" Skipping truncation for {pulsar}")
                    continue

            # Final safety check (MJD thresholds): keep the timing info up to the MJD threshold, i.e., remove the ones later than it
            if this_truncate_mjd is not None and this_truncate_timestamp is None:
                kept = get_timing_info_before_mjd(all_timing_info, this_truncate_mjd, inclusive=True)
                if len(kept) == 0:
                    print(f"Truncation at MJD {this_truncate_mjd} would remove all timing info. Skipping {pulsar}")
                    continue
                if len(kept) == len(all_timing_info):
                    print(f"No timing info later than MJD {this_truncate_mjd}. Skipping {pulsar}")
                    continue
                this_truncate_timestamp = kept[-1]["timestamp"]

            print(f"Truncating timing info for {pulsar} with MJD threshold: {this_truncate_mjd}")

            # Reopen the database for writing
            with database(db_path) as db:
                # Get the initial parfile recorded in database
                initial_parfile = db.get_initial_parfile()

                # Truncate timing info and dealias history based on the calculated MJD threshold
                print("Truncating timing info and dealias history")
                if this_truncate_mjd is not None:
                    db.remove_timing_info_after(timestamp=this_truncate_timestamp, show_warning=False)
                    db.remove_dealias_history(mjd_later_than=this_truncate_mjd, show_warning=False)
                else:
                    db.truncate_timing_info(show_warning=False)
                    db.truncate_dealias_history(show_warning=False)

                # Truncate config if requested
                if args.truncate_config:
                    print("Truncating config")
                    print("p.s., if you aim to update settings specified in the config, consider using the update routine instead of truncation.")
                    db.truncate_config(show_warning=False)

                    # Keep the initial parfile (the existing TOAs are based on it)
                    if initial_parfile is not None:
                        db.set_initial_parfile(initial_parfile)

                # Restore parfile
                if this_truncate_mjd is not None:
                    last = db.get_last_timing_info()
                    parfile_to_restore = last["notes"]["fitted_parfile"]
                    print(f"Restoring parfile for {pulsar} at {parfile_path} from MJD {max(last['obs_mjds'])}")
                    write_parfile(parfile_to_restore, parfile_path) # keep line endings so that the md5 matches the one recorded

                    # Warn if the latest timing is now a BACKFILL timing (the pipeline only ends a run with a regular timing)
                    # ^ the next pipeline run fixes it on its own, since the removed regular timing has a TOA after the latest remaining MJD
                    if "BACKFILL" in last["notes"]["remark"]:
                        n_trailing_backfill = 0
                        for info in reversed(db.get_all_timing_info()):
                            if "BACKFILL" not in info["notes"]["remark"]:
                                break
                            n_trailing_backfill += 1
                        utils.print_warning(
                            f"WARNING: The latest timing info is now a BACKFILL timing (the last {n_trailing_backfill} timing info are BACKFILL). "
                            f"The next pipeline run will re-add the removed observations and end with a regular timing. "
                            f"To end at the last regular timing instead, truncate {n_trailing_backfill} more (`-n {n_trailing_backfill}`). "
                        )

                    # # The pipeline compares pulsar.par with the md5 of the parfile written by the last timing to detect a force merge
                    # # ^ timing info recorded before fitted_parfile was the exact written text would not match
                    # written_md5 = last["notes"].get("written_parfile_md5")
                    # if written_md5 is not None and utils.get_md5sum(parfile_path) != written_md5:
                    #     utils.print_warning(f"WARNING: The restored parfile differs from the one written by the timing at MJD {max(last['obs_mjds'])} (recorded by an older pipeline version). The next pipeline run will record it as a force merge (TIMING_MODEL_FORCE_MERGED).")
                else:
                    if initial_parfile is not None:
                        print(f"Restoring initial parfile for {pulsar} at {parfile_path}")
                        write_parfile(initial_parfile["text"], parfile_path)
                    else:
                        print(f"No initial parfile recorded in database for {pulsar}. Keeping {parfile_path} unchanged.")

            # Delete archive cache
            if args.delete_archive_cache and os.path.exists(ar_cache_path):
                print(f"Deleting archive cache for {pulsar} at {ar_cache_path}")
                shutil.rmtree(ar_cache_path)
                print("Done")

            # Delete database
            if args.delete_database and os.path.exists(db_path):
                print(f"Deleting database for {pulsar} at {db_path}")
                os.remove(db_path)
                print("Done")

            print(f"Finished truncation for {pulsar}")
        else:
            print(f"Skipping truncation for {pulsar}. Database does not exist.")
    except Exception as e:
        traceback.print_exc()
        print(f"An error occurred while truncating timing info for {pulsar}: {e}")