import os
import json
import shutil
import socket
import zipfile
import time
from datetime import datetime
from dataclasses import dataclass, fields, asdict

from backend.utils.utils import utils
from backend.utils.logger import logger
from backend.utils.tempfile import TempDir
from backend.datastores.database import database, quicklook_db

def is_parfile_valid(parfile):
    """Check if a parfile is valid."""

    # Check if parfile exists
    if not os.path.isfile(parfile):
        return False

    # Check if parfile has name
    if not utils.parfile_has_name(parfile):
        return False

    # Check if parfile is readble with PINT (imported here since PINT is slow to import)
    from pint.models import get_model
    try:
        get_model(parfile)
    except Exception:
        return False
    
    return True

def is_template_valid(template):
    """Check if a template is valid."""

    from backend.pipecore.config import load_template

    # Check if template exists
    if not os.path.isfile(template):
        return False, None

    # Check if template can be loaded
    try:
        return True, load_template(template)
    except Exception:
        return False, None

class TimingSourceLockedError(RuntimeError):
    """Raised when loading a timing source that is locked by an unfinished operation."""
    pass

@dataclass
class TimingSourcePaths:
    """A dataclass contains paths related to a timing source."""

    db: str
    config: str
    parfile: str
    template: str
    parfile_bakdir: str
    archive_cache: str
    backup: str
    lock: str
    diagnostic_plot: str
    realtime_diagnostic_plot: str
    checker_results: str
    log: str
    dealiasing: str
    dealiasing_initial_parfile: str
    dealiased_parfile: str
    dealiasing_stacked_data: str
    dealiasing_aliasing_plot: str
    dealiasing_dmo_plot: str

    # Paths that must exist for timing for validation
    required = ("parfile", "template")

    def to_dict(self):
        return asdict(self)

    def validate(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not value:
                raise ValueError(f"Field {field.name} is not set")
            if field.name in self.required and not os.path.exists(value):
                raise ValueError(f"Field {field.name} path does not exist: {value}")

        # Check if parfile is valid
        if not is_parfile_valid(self.parfile):
            raise ValueError(f"Invalid parfile: {self.parfile}")

        # Check if template is valid
        valid, _ = is_template_valid(self.template)
        if not valid:
            raise ValueError(f"Invalid template: {self.template}")

@dataclass
class TimingData:
    """A dataclass contains information about a timing observation."""

    path: str
    label: str
    rcvr: str
    mjd: float

    def validate(self):
        if not self.path:
            raise ValueError("Path is not set")
        if not self.label:
            raise ValueError("Label is not set")
        if not self.rcvr:
            raise ValueError("Receiver is not set")
        if isinstance(self.mjd, bool) or not isinstance(self.mjd, (int, float)):
            raise ValueError(f"Invalid MJD: {self.mjd}")

@dataclass
class TimingJump:
    """A dataclass contains information about a timing jump."""

    rcvr: str
    value: float
    error: float

class TimingSourceSnapshots:
    def __init__(self, psrdir, paths, logger):
        self.psrdir = psrdir
        self.paths = paths
        self.path_backup = paths.backup
        self.files = [paths.db, paths.parfile, paths.template] # files to be included in the snapshot (the initial parfile is now recorded in the database as of pipeline v3)
        self.cache_dir = paths.archive_cache # namely the "__champss_archive_cache__" directory
        self.logger = logger

    def get_zip_path(self, snapshot_name):
        """Helper function to get the path of the zip file for a given snapshot name."""
        return f"{self.path_backup}/{snapshot_name}.zip"

    def get_cache_path(self, snapshot_name):
        """Helper function to get the path of the cache directory for a given snapshot name."""
        return f"{self.path_backup}/{snapshot_name}__cache"

    def backup(self, cache=None):
        """
        Build a backup by compressing files in a timing source directory to a zipfile.

        Parameters:
        cache: If "copy" or "move", the archive cache is included in the snapshot accordingly (separately in {snapshot_name}__cache). If None, the cache is not included.

        Returns:
        The snapshot name.
        """

        if cache not in [None, "copy", "move"]:
            raise ValueError(f"Invalid cache option: {cache} (must be None, 'copy' or 'move')")

        # Ensure the backup path exists
        os.makedirs(self.path_backup, exist_ok=True)

        # Initialize the name and path
        snapshot_name = f"{time.strftime('%Y_%m_%d__%H_%M_%S', time.gmtime())}__{utils.get_rand_string()}"
        snapshot_path = self.get_zip_path(snapshot_name)
        self.logger.debug(f"Creating snapshot: {snapshot_name} ({snapshot_path})")

        # Loop over the files and add each file to the zip archive
        with zipfile.ZipFile(snapshot_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
            for file_path in self.files:
                if os.path.isfile(file_path):
                    arcname = os.path.relpath(file_path, self.psrdir) # Archive name relative to psrdir
                    zipf.write(file_path, arcname)
                    self.logger.debug(f"Added file to snapshot: {file_path} -> {arcname}", layer=1)

        # Archive cache
        if cache is not None and os.path.isdir(self.cache_dir):
            if cache == "copy":
                shutil.copytree(self.cache_dir, self.get_cache_path(snapshot_name))
            else:
                shutil.move(self.cache_dir, self.get_cache_path(snapshot_name))
            self.logger.debug(f"Archive cache {self.cache_dir} -> {self.get_cache_path(snapshot_name)} ({cache})", layer=1)

        self.logger.info(f"Snapshot taken: {snapshot_name} ({snapshot_path})")

        return snapshot_name

    def restore(self, snapshot_name):
        """
        Restore data from a snapshot. Files that did not exist when the snapshot was taken are removed.

        For archive cache, it is only restored if it was included in the snapshot (it is moved back, i.e., removed from the snapshot).

        Parameters:
        snapshot_name: The name of the snapshot to restore.
        """

        # Get snapshot path
        snapshot_path = self.get_zip_path(snapshot_name)
        self.logger.debug(f"Restoring snapshot: {snapshot_name} ({snapshot_path})")

        # Check if snapshot exists
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

        # Remove leftover SQLite journals from the last database transaction
        # ^ to avoid SQLite from rolling the journal back into the restored database at the next connection and corrupt it
        for file_path in self.files:
            for suffix in ("-journal", "-wal", "-shm"):
                if os.path.isfile(file_path + suffix):
                    os.remove(file_path + suffix)
                    self.logger.debug(f"Removed leftover database journal: {file_path + suffix}", layer=1)

        # Restore files
        with zipfile.ZipFile(snapshot_path, 'r') as zipf:
            arcnames = zipf.namelist()
            for file_path in self.files:
                arcname = os.path.relpath(file_path, self.psrdir)
                if arcname in arcnames:
                    zipf.extract(arcname, self.psrdir)
                    self.logger.debug(f"Restored file from snapshot: {file_path} -> {arcname}", layer=1)
                elif os.path.isfile(file_path):
                    os.remove(file_path) # file did not exist when the snapshot was taken
                    self.logger.debug(f"Removed file not present in snapshot: {file_path}", layer=1)

        # Restore archive cache
        cache_path = self.get_cache_path(snapshot_name)
        if os.path.isdir(cache_path):
            # Remove existing archive cache if it exists
            if os.path.isdir(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                self.logger.debug(f"Removed existing archive cache: {self.cache_dir}", layer=1)

            # Move the cache
            shutil.move(cache_path, self.cache_dir)
            self.logger.debug(f"Restored archive cache: {cache_path} -> {self.cache_dir}", layer=1)

        self.logger.info(f"Snapshot restored: {snapshot_name} ({snapshot_path})")

    def quicklook(self, snapshot_name, out=None):
        """
        Quick look at a snapshot. 

        Parameters:
        snapshot_name: The name of the snapshot.
        out: The directory to extract the database file to. If None, will not save the extracted database file.

        Returns:
        A tuple containing:
        - The path to the extracted database file.
        - The list of all files in the snapshot archive.
        - A boolean indicating whether the archive cache is included in the snapshot.
        """

        snapshot_path = self.get_zip_path(snapshot_name)

        # Check if the snapshot exists
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

        # Check if the cache is included in the snapshot
        cache_path = self.get_cache_path(snapshot_name)
        cache = os.path.isdir(cache_path)

        # Get database and a list of files in the snapshot archive
        with TempDir() as tmpdir:
            if out is None:
                out = tmpdir

            with zipfile.ZipFile(snapshot_path, 'r') as zipf:
                # Get the list of files in the snapshot archive
                arcnames = zipf.namelist()

                # Get the name of the database file within the archive
                db_arcname = os.path.relpath(self.paths.db, self.psrdir)

                # Check if the database file exists in the archive
                if db_arcname not in arcnames:
                    raise FileNotFoundError(f"Database file not found in snapshot: {db_arcname}")

                # Extract database
                db_path = zipf.extract(db_arcname, out)

                # Sumamrize the database
                summary = quicklook_db(db_path)
                
        return {
            "db": db_path,
            "summary": summary,
            "files": arcnames,
            "cache": cache
        }

    def remove_cache(self, snapshot_name, skip_if_not_exist=True):
        """
        Remove the archive cache of a snapshot (if any)

        Parameters:
        snapshot_name: The name of the snapshot whose cache should be removed.
        skip_if_not_exist: If True, do not raise an error if the cache does not exist.
        """

        # Get path
        cache_path = self.get_cache_path(snapshot_name)

        # Remove
        if os.path.isdir(cache_path):
            shutil.rmtree(cache_path)
            self.logger.info(f"Snapshot archive cache removed: {snapshot_name} ({cache_path})")
        elif not skip_if_not_exist:
            raise FileNotFoundError(f"Snapshot archive cache not found: {cache_path}")
        else:
            self.logger.debug(f"Snapshot archive cache not found: {cache_path}. Nothing removed.", layer=1)

    def remove(self, snapshot_name):
        """
        Remove a snapshot. 

        Parameters:
        snapshot_name: The name of the snapshot to remove.
        """

        # Get path
        snapshot_path = self.get_zip_path(snapshot_name)
        
        # Check if exists
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

        # Remove snapshot file
        os.remove(snapshot_path)

        # Also remove the corresponding archive cache (if any)
        self.remove_cache(snapshot_name, skip_if_not_exist=True)
        
        self.logger.info(f"Snapshot removed: {snapshot_name} ({snapshot_path})") # Log the removed snapshot path

    def list(self, reverse=False):
        """
        List all snapshots.

        Parameters:
        - reverse: If True, list snapshots from newest to oldest. Default is False (oldest first).

        Returns:
        A list of tuples containing the snapshot name and its corresponding date: (snapshot_name, date)
        Sorted by date, oldest first by default. Use reverse=True to get newest first.
        """

        # Check if backup directory exists
        if not os.path.isdir(self.path_backup):
            return []

        # List the directory
        snapshots = []
        for f in os.listdir(self.path_backup):
            if f.endswith(".zip"):
                try:
                    name = f[:-4] # Remove the .zip extension
                    date = datetime.strptime(name[:20], '%Y_%m_%d__%H_%M_%S') # Parse the date from the snapshot name
                    snapshots.append((name, date))
                except ValueError:
                    self.logger.debug(f"Ignoring non-snapshot file in backup directory: {f}", layer=1)
                    continue
            else:
                self.logger.debug(f"Ignoring non-zip file in backup directory: {f}", layer=1)
                continue

        # Sort snapshots by date
        snapshots = sorted(snapshots, key=lambda s: s[1], reverse=reverse)

        return snapshots

class TimingSource:
    def __init__(self, psrdir, force=False, logger=logger()):
        """
        Parameters:
        - psrdir: Pulsar directory.
        - force: Load the timing source even if it is locked by an unfinished operation (e.g., to restore it).
        - logger: Logger instance.
        """

        self.psrdir = psrdir
        self.logger = logger

        # Get pulsar name from the directory path
        self.psr = os.path.basename(psrdir.rstrip("/"))

        # Check if psrdir exists
        if not os.path.isdir(self.psrdir):
            raise FileNotFoundError(f"Pulsar directory '{self.psrdir}' does not exist.")

        # Setup paths
        self.paths = TimingSourcePaths(
            db=f"{self.psrdir}/champss_timing.sqlite3.db",
            config=f"{self.psrdir}/champss_timing.config",
            parfile=f"{self.psrdir}/pulsar.par",
            template=f"{self.psrdir}/paas.std",
            parfile_bakdir=f"{self.psrdir}/parfile_bak", # legacy from pipeline v2: only read to migrate initial_parfile.bak from previous pipeline versions
            archive_cache=f"{self.psrdir}/__champss_archive_cache__",
            backup=f"{self.psrdir}/backup",
            lock=f"{self.psrdir}/champss_timing.lock",
            diagnostic_plot=f"{self.psrdir}/champss_diagnostic.pdf",
            realtime_diagnostic_plot=f"{self.psrdir}/realtime_diagnostics.pdf",
            checker_results=f"{self.psrdir}/checker_results.pkl",
            log=f"{self.psrdir}/champss_timing.log",
            dealiasing=f"{self.psrdir}/dealiasing",
            dealiasing_initial_parfile=f"{self.psrdir}/dealiasing/initial.par",
            dealiased_parfile=f"{self.psrdir}/dealiasing/dealiased.par",
            dealiasing_stacked_data=f"{self.psrdir}/dealiasing/stacked_data.npz",
            dealiasing_aliasing_plot=f"{self.psrdir}/dealiasing/aliasing.pdf",
            dealiasing_dmo_plot=f"{self.psrdir}/dealiasing/dmo.pdf"
        )

        # Setup snapshots
        self.backups = TimingSourceSnapshots(psrdir=self.psrdir, paths=self.paths, logger=self.logger)

        # Refuse to load a timing source left in an inconsistent state by an unfinished operation (unless forced, e.g., to restore it)
        lock = self.get_lock()
        if lock is not None:
            if not force:
                self.logger.error(f"Timing source {self.psr} is locked by an unfinished operation:")
                for key, value in lock.items():
                    self.logger.error(f"{key}: {value}")
                raise TimingSourceLockedError(f"Timing source {self.psr} is locked by an unfinished operation.")
            else:
                self.logger.warning(f"Loaded timing source {self.psr} despite it being locked by an unfinished operation.")

        # Initialize blank dicts for data and jumps
        self.data = {}
        self.jumps = {}

    def lock(self, action, snapshot=None):
        """
        Lock the timing source while an operation modifies it so that it cannot be loaded by default. 

        Parameters:
        - action: Name of the operation (e.g., "update" and "merge").
        - snapshot: Name of the snapshot taken before the operation (to restore if it does not finish).
        """

        # Check if the timing source is already locked
        if self.get_lock() is not None:
            raise TimingSourceLockedError(f"Timing source {self.psr} is already locked ({self.paths.lock}).")

        # Write info to the lock file
        with open(self.paths.lock, "w") as f:
            json.dump({
                "action": action,
                "snapshot": snapshot,
                "started": time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID")
            }, f, indent=4)
        self.logger.debug(f"Locked for {action}: {self.paths.lock}", layer=1)

    def unlock(self):
        """Remove the lock after the operation finishes. Do nothing if the lock file does not exist."""
        
        if os.path.isfile(self.paths.lock):
            os.remove(self.paths.lock)
            self.logger.debug(f"Lock removed: {self.paths.lock}", layer=1)

    def get_lock(self):
        """Get the lock information as a dict if the timing source is locked, otherwise None."""

        if not os.path.isfile(self.paths.lock):
            return None
        
        try:
            with open(self.paths.lock, "r") as f:
                return json.load(f)
        except Exception:
            return {} # locked, but the lock file is unreadable

    def add_obs(self, path, label, rcvr, mjd):
        """
        Add an observation to the timing source.
        
        Parameters:
        - path: Path to the observation file.
        - label: Label for the observation (e.g., CHAMPSS Fold-mode).
        - rcvr: Receiver used for the observation (e.g., champss).
        - mjd: Modified Julian Date of the observation.
        """

        # Round the MJD to one decimal place as the index 
        # This is okay since the observations from different digital instruments at CHIME on the 
        # same day will have the same rounded MJD (i.e., they are unlikely to be separated by 1/10 day = 2.4 hours).
        # (In the master database, ~4% of multi-backend transits are split into two indices due to the rounding of MJDs.)
        # NOTE: DO NOT CHANGE THIS ROUNDING FOR AN EXISTING TIMING SOURCE without rerunning its timing (i.e., truncate and start over).
        #       In the main pipeline, timing data are indexed by these rounded MJDs. It matches the data with these rounded MJDs to determine
        #       which observations belong to which timing (see timed_mjds in pipeline.timing). A natural and safer way would be to index them by
        #       transit number, but existing timing sources would need a migration of their recorded MJDs. Instead, as a patch, 
        #       merge_split_transits will merge them back into one after all observations are added so that the pipeline is still backward compatible.
        if round(mjd, 1) not in self.data:
            self.data[round(mjd, 1)] = []

        self.data[round(mjd, 1)].append(
            TimingData(
                path=path,
                label=label,
                rcvr=rcvr,
                mjd=mjd
            )
        )

    def add_jump(self, rcvr, jump_val, jump_err):
        """
        Add a timing jump for a receiver.

        Parameters:
        - rcvr: Receiver for which the jump is applied (e.g., champss).
        - jump_val: Value of the timing jump.
        - jump_err: Error associated with the timing jump.
        """

        self.jumps[rcvr] = TimingJump(
            rcvr=rcvr,
            value=jump_val,
            error=jump_err
        )

    def database(self, readonly=False, logger=None):
        """
        Get a handle to the database of the timing source (per pulsar).

        Parameters:
        - readonly: If True, open the database in read-only mode.
        - logger: Logger to use for database operations.

        Returns:
        - Database handle to the timing source database.
        """

        if logger is None:
            logger = self.logger
        return database(self.paths.db, readonly=readonly, logger=logger)
    
    def archive_cache(self, db_hdl=None, logger=None):
        """
        Get a handle to the archive cache for the pulsar directory.

        Parameters:
        - db_hdl: Database handle to use for the archive cache.
        - logger: Logger to use for archive cache operations.

        Returns:
        - Archive cache handle.
        """

        from backend.datastores.archive_cache import archive_cache

        if logger is None:
            logger = self.logger
            
        return archive_cache(self.psrdir, db_hdl=db_hdl, logger=logger)

    def merge_split_transits(self, merge_width=0.25):
        """
        This is a patch to handle transits that are split over neighbouring MJD indices due to rounding (see notes under add_obs)
        This function should be called once all observations are added (e.g., see cli.source.load), so that all users of self.data see the merged indices.

        Parameters:
        - merge_width: Maximum gap (in days) between the observations of neighbouring indices to merge them.

        """

        # Backend priority (jumps are indiced by their priority, see cli/source.py)
        priority = list(self.jumps.keys())

        def priority_index(obs):
            if obs.rcvr in priority:
                return priority.index(obs.rcvr)
            return len(priority) # unknown backends last

        # Group neighbouring indices whose observations are close enough to be the same transit
        groups = []
        for mjd in sorted(self.data):
            obs_list = list(self.data[mjd])
            if len(groups) > 0:
                gap = min(obs.mjd for obs in obs_list) - max(obs.mjd for obs in groups[-1])
                if gap < merge_width:
                    groups[-1] += obs_list
                    continue
            groups.append(obs_list)

        # Index each group by the rounded MJD of its highest-priority observation (see add_obs)
        merged = {}
        for obs_list in groups:
            obs_list.sort(key=priority_index) # keep the priority order of the backends
            merged[round(obs_list[0].mjd, 1)] = obs_list

        self.data = merged

    def data_dict(self):
        """Observations in the format used by the pipeline: {mjd: [{"path", "label", "rcvr", "mjd"}, ...]} (sorted by mjd)"""
        return {mjd: [asdict(obs) for obs in self.data[mjd]] for mjd in sorted(self.data)}

    def count_obs(self):
        """Number of observations per receiver (and in total): {"total": n, rcvr: n, ...}"""

        counts = {"total": 0}
        for obs_list in self.data.values():
            for obs in obs_list:
                counts[obs.rcvr] = counts.get(obs.rcvr, 0) + 1
                counts["total"] += 1

        return counts

    def jumps_dict(self):
        """Jumps in the format used by the pipeline: {rcvr: [value, error]}"""
        return {rcvr: [jump.value, jump.error] for rcvr, jump in self.jumps.items()}

    def validate(self):
        """
        Validate the timing sources data and paths.

        Raises:
        - ValueError: If any observation or path is invalid.
        """
        
        for mjd in self.data:
            for observation in self.data[mjd]:
                observation.validate()

        self.paths.validate()
