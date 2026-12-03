from backend.updater import TimingSourceUpdater
from backend.datastores.tmg_master import tmg_master
from backend.utils.logger import logger
from cli.source import load_timing_source

class CLITimingSourceUpdater(TimingSourceUpdater):
    def __init__(self, sourcedir, psr, master_db_path, backends, logger=logger(), **kwargs):
        """
        A wrapper function to initialize timing source updater from CLI.

        Parameters:
        - sourcedir: Directory containing the timing source.
        - psr: Pulsar name.
        - master_db_path: Path to the master database.
        - backends: Dictionary of backends with their labels and jumps.
        - logger: Logger instance (default: logger()).
        - kwargs: Additional arguments for the TimingSourceUpdater.
        """

        with tmg_master(master_db_path, readonly=True) as tm_hdl:
            source, _ = load_timing_source(tm_hdl, sourcedir, psr, backends, logger=logger.copy())

        super().__init__(source, logger=logger, **kwargs)
