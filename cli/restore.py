import os
import sys
import time
import socket
import zipfile
import argparse
import tempfile
import traceback

from cli.source import TimingSources
from backend.datastores.database import database, quicklook_db
from backend.utils.utils import utils
from backend.utils.logger import logger

class CLISnapshots:
    def __init__(self, source, logger):
        self.source = source
        self.psr = self.source.psr
        self.logger = logger

        # Read current state
        self.current = quicklook_db(self.source.paths.db)
        self.lock = self.source.get_lock()
        self.backups = self.source.backups
        self.snapshots = [name for name, _ in self.backups.list()] # oldest first
        
    def __format_summary(self, summary):
        if summary is None:
            return "no database"
        
        return f"{summary['n_timing_info']} timing entries" + (f", latest at MJD {summary["latest_mjd"]:.0f}" if summary["latest_mjd"] is not None else "")

    def __get_notes(self, snapshot_name):
        """Get backup notes for a given snapshot."""

        notes = []

        # Check if the snapshot was associated with the current state 
        if self.current is not None and snapshot_name in self.current["used_by"]:
            kind, mjd = self.current["used_by"][snapshot_name]
            notes.append(f"taken before the {kind} recorded at MJD {mjd:.0f}" if mjd is not None else f"taken before a {kind}")

        # Check if the snapshot was associated with the lock state
        if self.lock is not None and self.lock.get("snapshot") == snapshot_name:
            notes.append(f"taken before the unfinished {self.lock.get('action')} (locked)")
        
        # Check if the snapshot includes the archive cache
        if os.path.isdir(self.backups.get_cache_path(snapshot_name)):
            notes.append("includes the archive cache")

        return notes

    def __check_lock_owner(self):
        """Exit if the process that locked the timing source is still running (only checkable on the same host)."""

        if self.lock.get("host") == socket.gethostname() and self.lock.get("pid") is not None:
            try:
                os.kill(self.lock["pid"], 0)
                self.logger.error(f"The {self.lock.get('action')} that locked the timing source is still running (pid {self.lock['pid']}). Wait for it to finish, or stop it first.")
                sys.exit(1)
            except ProcessLookupError:
                pass # not running
            except PermissionError:
                self.logger.error(f"The {self.lock.get('action')} that locked the timing source may still be running (pid {self.lock['pid']}, owned by another user).")
                sys.exit(1)
        elif self.lock.get("slurm_job_id"):
            self.logger.warning(f"Make sure SLURM job {self.lock['slurm_job_id']} is no longer running (e.g., squeue -j {self.lock['slurm_job_id']}).")

    def list(self):
        """
        List all backup snapshots for the current timing source.
        """

        self.logger.info(f"Listing backup snapshots of {self.psr} ({self.backups.path_backup}) (oldest -> newest):")

        # Check if there are any snapshots to list
        if len(self.snapshots) == 0:
            self.logger.info("  (none)")

        # List snapshot information
        for name in self.snapshots:
            # Fetch notes for this snapshot
            notes = self.__get_notes(name)

            # Get size of the snapshot zip file
            size = os.path.getsize(self.backups.get_zip_path(name)) / 1e6

            self.logger.info(f"  {name}  {size:7.1f} MB" + (f"  ({'; '.join(notes)})" if notes else ""))

        # Print summary of the current state
        self.logger.info(f"Current state: {self.__format_summary(self.current)}")

    def unlock(self, confirm=False):
        """
        Unlock the current timing source without restoring it.
        """

        # Check if the source is not locked
        if self.lock is None:
            self.logger.info(f"Timing source {self.psr} is not locked. Nothing to do.")
            return

        # Do not unlock under an operation that is still running
        self.__check_lock_owner()

        # Ask for confirmation before proceeding
        self.logger.warning("WARNING: The timing source will be unlocked without restoring it. Only do this if it was not changed by the unfinished operation.")
        if not confirm and input("Continue? (y/n): ") != "y":
            self.logger.debug("Cancelled by user.")
            return

        # Unlock
        self.source.unlock()
        self.logger.success(f"Timing source {self.psr} unlocked.")

    def restore(self, snapshot, confirm=False):
        """
        Restore the timing source to a given snapshot.
        """

        # Default to the snapshot of the unfinished operation if locked
        if snapshot is None:
            if self.lock is None or self.lock.get("snapshot") is None:
                self.logger.error("No snapshot specified (use --snapshot, see the list action).")
                return
            snapshot = self.lock["snapshot"]

        # Check if the snapshot to be recovered is not the one locked by an unfinished operation
        if self.lock is not None:
            if snapshot != self.lock.get("snapshot"):
                raise RuntimeError(f"The timing source is locked by an unfinished {self.lock.get('action')}. Restore its snapshot ({self.lock['snapshot']}) first; other snapshots can be restored afterwards.")

            # Do not restore under an operation that is still running
            self.__check_lock_owner()

        # Check if the snapshot exists
        if snapshot not in self.snapshots:
            self.logger.error(f"Snapshot not found: {self.backups.get_zip_path(snapshot)} (see the list action)")
            return

        # Quicklook at the snapshot
        restored = {}
        try:
            restored = self.backups.quicklook(snapshot)
        except Exception as e:
            self.logger.warning(f"Failed to extract snapshot {snapshot}: {e}")
            self.logger.warning(f"This snapshot may be corrupted or incomplete.")
            if input("Continue? (y/n): ") != "y":
                return

        # Show information
        print(f"Restoring timing source: {self.psr}")
        print(f"Snapshot: {snapshot} ({self.backups.get_zip_path(snapshot)})")
        print(f"Files restored: {', '.join(restored.get('files', []))}" + (" and the archive cache" if os.path.isdir(self.backups.get_cache_path(snapshot)) else ""))
        print(f"Current state: {self.__format_summary(self.current)}")
        print(f"After restoring: {self.__format_summary(restored.get('summary'))}")

        # Ask for confirmation
        if not confirm:
            if input("Continue? (y/n): ") != "y":
                print("Restore cancelled by user.")
                return
        else:
            for i in range(2):
                print(f"Continuing in {2 - i} seconds...", end="\r")
                time.sleep(1)

        # # Save the current state first, so that restoring an older snapshot can be undone
        # # ^ not needed if locked: the current state is the one left by the unfinished operation
        # undo_snapshot = None
        # if self.lock is None:
        #     undo_snapshot = self.backups.backup()

        # Restore
        try:
            self.backups.restore(snapshot)
            self.source.unlock()
        except (Exception, KeyboardInterrupt):
            self.logger.error(f"Restoring {self.psr} from snapshot {snapshot} failed. Please refer to the traceback below. ")
            self.logger.error(traceback.format_exc())
            sys.exit(1)

        # logger.success(f"Timing source {args.psr} restored from snapshot {snapshot}." + (f" The state before restoring was saved to snapshot {undo_snapshot}." if undo_snapshot else ""))
        self.logger.success(f"Timing source {self.psr} restored from snapshot {snapshot}.")

    def backup(self):
        if self.lock is not None:
            self.logger.error(f"Cannot create backup while locked. Please wait for the unfinished operation to complete. If the lock persists, you may need to manually restore it to the last known good snapshot using restore command.")
            sys.exit(1)

        try:
            snapshot = self.backups.backup()
            self.logger.success(f"Timing source {self.psr} backed up to snapshot {snapshot}.")
        except Exception as e:
            self.logger.error(f"Failed to create backup for {self.psr}: {e}")
            self.logger.error(traceback.format_exc())
            sys.exit(1)