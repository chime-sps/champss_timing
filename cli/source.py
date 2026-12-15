import os
from dataclasses import dataclass, asdict
from collections.abc import Mapping

from backend.source import TimingSource
from backend.datastores.tmg_master import tmg_master
from backend.utils.logger import logger
from cli.config import CLIConfig, DEFAULT_CONFIG_FILE

@dataclass
class TimingSourcesPaths:
    """A dataclass contains paths shared by all timing sources."""

    source_dir: str
    masterdb: str
    config: str
    workspace: str

    def to_dict(self):
        return asdict(self)

class TimingSources(Mapping):
    def __init__(self, source_dir="./timing_sources", config_file=DEFAULT_CONFIG_FILE, workspace=None, load_error=True, logger=logger()):
        """
        All timing sources in a source directory, together with the resources shared by them (master database, CLI config and workspace).

        Parameters:
        - source_dir: Directory containing the timing sources (one directory per pulsar) and the master database.
        - config_file: CLI config file (used if it exists in the current directory, otherwise looked up in source_dir; created in the current directory if not found).
        - workspace: Root directory for temporary files (shared by all tools; each run creates its own subdirectory). 
          Default: $SLURM_TMPDIR/champss_timing when running in a SLURM job, otherwise ./__champss_timing__workspace.
        - load_error: Whether raise error when loading the CLI config fails. Passed to CLIConfig.
        - logger: Logger instance (default: logger()).
        """

        self.logger = logger

        # Find out which CLI config to use (note, not the per pulsar champss_timing.config)
        if not os.path.exists(config_file) and os.path.exists(os.path.join(source_dir, config_file)):
            config_file = os.path.join(source_dir, config_file) # the config file found in the source directory in some deployments

        # If slurm is used, set workspace to $SLURM_TMPDIR (unless a workspace is given)
        if workspace is None and "SLURM_TMPDIR" in os.environ:
            if os.environ["SLURM_TMPDIR"] != "" and os.path.isdir(os.environ["SLURM_TMPDIR"]):

                # Set workspace
                workspace = os.environ["SLURM_TMPDIR"] + "/champss_timing"
                logger.info(f"Running in SLURM environment. Setting workspace to {workspace}")

                # Create the directory if not exists
                if not os.path.isdir(workspace):
                    os.makedirs(workspace, exist_ok=True)

        # Default workspace
        if workspace is None:
            workspace = "./__champss_timing__workspace"

        # Set paths
        self.paths = TimingSourcesPaths(
            source_dir=source_dir,
            masterdb=os.path.join(source_dir, "TMGMaster.sqlite3.db"),
            config=config_file,
            workspace=workspace
        )

        # Load CLI config
        self.cli_config = CLIConfig(config_file, load_error=load_error)

    @property
    def config(self):
        """The loaded CLI config (dict)."""
        return self.cli_config.config

    @property
    def backends(self):
        """Backends with their labels and jumps (from the CLI config)."""
        return self.config["backends"]

    def get_psrdir_path(self, psr):
        """Get the path to the pulsar directory for a given pulsar (the directory may not exist)."""
        return os.path.join(self.paths.source_dir, psr)

    def list(self):
        """
        List the names of all timing sources (i.e., directories in the source directory, sorted).
        Directories starting with "__" (e.g., temporary directories) or "." are skipped.

        Returns:
        - List of pulsar names (directories) in the source directory, sorted.
        """

        if not os.path.isdir(self.paths.source_dir):
            return []

        return sorted(
            name for name in os.listdir(self.paths.source_dir)
            if os.path.isdir(self.get_psrdir_path(name)) and not name.startswith(("__", "."))
        )

    def load(self, psr, with_data=False, validate=False, tm_hdl=None, force=False):
        """
        Load a timing source with its jumps and observations (if with_data is True).

        Parameters:
        - psr: Pulsar name (raise FileNotFoundError if the pulsar directory does not exist).
        - with_data: If True, also add the observations from the master database.
        - validate: If True, validate the timing source (raise an error if invalid).
        - tm_hdl: Master database handle to query (default: create a new connection in read-only mode).
        - force: Load the timing source even if it is locked by an unfinished operation (otherwise raise TimingSourceLockedError), e.g., to restore it.

        Returns:
        - TimingSource object for the specified pulsar.
        """

        # Initialize timing source
        source = TimingSource(self.get_psrdir_path(psr), force=force, logger=self.logger.copy())

        # Add jumps to the timing source
        # (We have add jumps in the order of the backend priority so that TimingSource.merge_split_transits still works)
        for bknd, bknd_info in self.backends.items():
            source.add_jump(rcvr=bknd, jump_val=bknd_info["jump"][0], jump_err=bknd_info["jump"][1])

        # Add observations from the master database
        if with_data:
            if tm_hdl is None:
                with self.masterdb(readonly=True) as tm_hdl:
                    self.__add_obs(source, tm_hdl)
            else:
                self.__add_obs(source, tm_hdl)

        # Validate
        if validate:
            source.validate()

        return source

    def __add_obs(self, source, tm_hdl):
        """Add the observations of a timing source from the master database."""

        # Get filenames of the observations for the timing source from the master database
        filenames, _ = tm_hdl.get_timing_data(
            source.psr,
            backends=list(self.backends.keys()),
            labels={bknd: self.backends[bknd]["label"] for bknd in self.backends}
        )

        # Add individual observations
        for ar_infos in filenames.values():
            for ar_info in ar_infos:
                source.add_obs(
                    path=ar_info["path"], 
                    label=ar_info["label"], 
                    rcvr=ar_info["rcvr"], 
                    mjd=ar_info["mjd"]
                )

        # Merge the observations of a transit split over neighbouring MJD indices (see TimingSource.merge_split_transits)
        source.merge_split_transits()

    def masterdb(self, readonly=True, **kwargs):
        """
        Get a handle to the master database.

        Parameters:
        - readonly: If True, open the database in read-only mode (raise FileNotFoundError if it does not exist).
        - kwargs: Additional arguments for tmg_master (e.g., mem_gb).

        Returns:
        - tmg_master handle.
        """

        if readonly and not os.path.isfile(self.paths.masterdb):
            raise FileNotFoundError(f"Master database not found at {self.paths.masterdb}")

        return tmg_master(self.paths.masterdb, readonly=readonly, **kwargs)

    def __getitem__(self, psr):
        if psr not in self:
            raise KeyError(psr)
        return self.load(psr)

    def __contains__(self, psr):
        return isinstance(psr, str) and os.path.isdir(self.get_psrdir_path(psr))

    def __iter__(self):
        return iter(self.list())

    def __len__(self):
        return len(self.list())
