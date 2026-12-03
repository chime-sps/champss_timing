import os
from dataclasses import dataclass, fields, asdict
from backend.utils.logger import logger
import time
from datetime import datetime
import shutil
from backend.utils.utils import utils
import zipfile

@dataclass
class TimingSourcePaths:
    db: str
    parfile: str
    template: str
    parfile_bakdir: str
    parfile_initial: str
    archive_cache: str

    def __dict__(self):
        return asdict(self)

    def to_dict(self):
        return asdict(self)

    def validate(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not value:
                raise ValueError(f"Field {field.name} is not set")
            if os.path.exists(value) is False:
                raise ValueError(f"Field {field.name} path does not exist: {value}")
@dataclass
class TimingData:
    path: str
    label: str
    rcvr: str
    mjd: float

    def validate(self):
        if not self.path or not os.path.exists(self.path):
            raise ValueError(f"Invalid path: {self.path}")
        if not self.label:
            raise ValueError("Label is not set")
        if not self.rcvr:
            raise ValueError("Receiver is not set")
        if not isinstance(self.mjd, float):
            raise ValueError(f"Invalid MJD: {self.mjd}")

@dataclass
class TimingJump:
    label: str
    value: float
    error: float
        
class TimingSourceSnapshots:
    def __init__(self, psrdir, path_backup, paths, logger):
        self.psrdir = psrdir
        self.path_backup = path_backup
        self.paths = paths
        self.logger = logger

    def backup(self):
        """
        Compress data in a timing source directory to a zipfile
        """

        # Initialize the name and path
        snapshot_name = f"{time.strftime('%Y_%m_%d__%H_%M_%S', time.gmtime())}"
        snapshot_path = f"{self.path_backup}/{snapshot_name}.zip"

        # Loop over the data and add each file to the zip archive
        with zipfile.ZipFile(snapshot_path, 'w') as zipf:
            for field in fields(self.paths):
                file_path = getattr(self.paths, field.name)

                if os.path.isfile(file_path):
                    arcname = os.path.relpath(file_path, self.psrdir) # Archive name relative to psrdir
                    zipf.write(file_path, arcname) # File
                elif os.path.isdir(file_path): # Directory
                    for root, _, files in os.walk(file_path):
                        for f in files:
                            full_path = os.path.join(root, f)
                            arcname = os.path.relpath(full_path, self.psrdir) # Archive name relative to psrdir
                            zipf.write(full_path, arcname)

        self.logger.info(f"Snapshot taken: {snapshot_name} ({snapshot_path})") # Log the snapshot path

        return snapshot_name, snapshot_path

    def restore(self, snapshot_name):
        """
        Restore data from a snapshot
        """

        snapshot_path = f"{self.path_backup}/{snapshot_name}.zip"
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

        with zipfile.ZipFile(snapshot_path, 'r') as zipf:
            zipf.extractall(self.psrdir)

        self.logger.info(f"Snapshot restored: {snapshot_name} ({snapshot_path})") # Log the restored snapshot path

    def remove(self, snapshot_name):
        """
        Remove a snapshot
        """

        snapshot_path = f"{self.path_backup}/{snapshot_name}.zip"
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"Snapshot not found: {snapshot_path}")

        os.remove(snapshot_path)
        self.logger.info(f"Snapshot removed: {snapshot_name} ({snapshot_path})") # Log the removed snapshot path

    def list(self):
        """
        List all snapshots
        """

        if not os.path.isdir(self.path_backup):
            return []

        snapshots = []
        for f in os.listdir(self.path_backup):
            if f.endswith(".zip"):
                try:
                    name = f[:-4] # Remove the .zip extension
                    date = datetime.strptime(name, '%Y_%m_%d__%H_%M_%S') # Parse the date from the snapshot name
                    snapshots.append((name, date))
                except ValueError:
                    continue
        return snapshots

class TimingSource:
    def __init__(self, sourcedir, psr):
        self.sourcedir = sourcedir
        self.psr = psr
        self.psrdir = f"{self.sourcedir}/{psr}"
        self.logger = logger

        # Paths
        self.paths = TimingSourcePaths(
            db=f"{self.psrdir}/champss_timing.sqlite3.db",
            parfile=f"{self.psrdir}/pulsar.par",
            template=f"{self.psrdir}/paas.std",
            parfile_bakdir=f"{self.psrdir}/parfile_bak",
            parfile_initial=f"{self.psrdir}/parfile_bak/initial_parfile.bak",
            archive_cache=f"{self.psrdir}/__champss_archive_cache__"
        )

        # Snapshots
        self.backups = TimingSourceSnapshots(
            psrdir=self.psrdir,
            path_backup=f"{self.psrdir}/backup",
            paths=self.paths,
            logger=self.logger
        )

        # Data and jumps
        self.data = {}
        self.jumps = {}

        if not os.path.isdir(self.psrdir):
            raise FileNotFoundError(f"Pulsar directory '{self.psrdir}' does not exist.")

    def add_obs(self, path, label, rcvr, mjd):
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

    def add_jump(self, label, data_path, jump_val, jump_err):
        self.jumps[label] = TimingJump(
            label=label,
            data_path=data_path,
            value=jump_val,
            error=jump_err
        )

    def validate(self):
        for mjd in self.data:
            for observation in self.data[mjd]:
                observation.validate()

        self.paths.validate()
        self.backups.validate()