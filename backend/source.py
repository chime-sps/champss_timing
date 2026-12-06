import os
import shutil
import zipfile
import time
from datetime import datetime
from dataclasses import dataclass, fields, asdict

from backend.utils.utils import utils
from backend.utils.logger import logger
from backend.pipecore.config import load_template
from backend.datastores.database import database
from backend.datastores.archive_cache import archive_cache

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

    # Check if template exists
    if not os.path.isfile(template):
        return False, None

    # Check if template can be loaded
    try:
        return True, load_template(template)
    except Exception:
        return False, None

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
    def __init__(self, psrdir, path_backup, files, cache_dir, logger):
        self.psrdir = psrdir
        self.path_backup = path_backup
        self.files = files # files to be included in the snapshot
        self.cache_dir = cache_dir # namely the "__champss_archive_cache__" directory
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

    def list(self):
        """
        List all snapshots.

        Returns:
        A list of tuples containing the snapshot name and its corresponding date: (snapshot_name, date)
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
        snapshots = sorted(snapshots, key=lambda s: s[1])

        return snapshots

class TimingSource:
    def __init__(self, psrdir, logger=logger()):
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
        self.backups = TimingSourceSnapshots(
            psrdir=self.psrdir,
            path_backup=self.paths.backup,
            files=[self.paths.db, self.paths.parfile, self.paths.template], # the initial parfile is now recorded in the database as of pipeline v3
            cache_dir=self.paths.archive_cache,
            logger=self.logger
        )

        # Initialize blank dicts for data and jumps
        self.data = {}
        self.jumps = {}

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
        # same day will have the same rounded MJD (i.e., they won't be separated by 1/10 day = 2.4 hours).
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

        if logger is None:
            logger = self.logger
        return archive_cache(self.psrdir, db_hdl=db_hdl, logger=logger)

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
