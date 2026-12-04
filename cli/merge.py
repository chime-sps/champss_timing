import os

from backend.merger import TimingModelMerger
from backend.datastores.tmg_master import tmg_master
from backend.utils.utils import utils
from backend.utils.logger import logger
from backend.pipecore.config import load_parfile
from cli.source import load_timing_source

def get_finish(parfile):
    """Get FINISH from a parfile (None if not found or the parfile does not exist)."""

    if not os.path.isfile(parfile):
        return None

    with open(parfile, "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "FINISH":
                return float(parts[1])

    return None

class CLITimingModelMerger(TimingModelMerger):
    def __init__(self, sourcedir, parfile, from_mjd, use_finish, psr, master_db_path, backends, logger=logger(), **kwargs):
        """
        A wrapper function to initialize timing model merger from CLI.

        Parameters:
        - sourcedir: Directory containing the timing source.
        - parfile: Timing model to merge.
        - from_mjd: Remove the timing info on or after this MJD (i.e., >= from_mjd).
        - use_finish: Use FINISH in the parfile as from_mjd if from_mjd is not given.
        - psr: Pulsar name.
        - master_db_path: Path to the master database.
        - backends: Dictionary of backends with their labels and jumps.
        - logger: Logger instance (default: logger()).
        - kwargs: Additional arguments for the TimingModelMerger.
        """

        with tmg_master(master_db_path, readonly=True) as tm_hdl:
            source, _ = load_timing_source(tm_hdl, sourcedir, psr, backends, logger=logger.copy())

        # Read mjd from the parfile if use_finish is specified
        if use_finish:
            # Read FINISH line from the parfile
            finish = get_finish(parfile)

            if finish is not None:
                # Show warning if both from_mjd and use_finish are specified
                if from_mjd is not None:
                    logger.warning("Both from_mjd and use_finish are specified. Using FINISH in the parfile to override from_mjd.")
                from_mjd = finish
            elif from_mjd is None:
                raise ValueError(f"FINISH not found in parfile '{parfile}'. Please specify the MJD to rerun timing from. ")
            else:
                logger.warning(f"FINISH not found in parfile '{parfile}'. Using from_mjd={from_mjd} instead.")

        super().__init__(
            timing_source=source, 
            parfile=parfile,
            from_mjd=from_mjd, 
            logger=logger, 
            **kwargs
        )

    def get_diff(self):
        """Get the difference between the current timing model (pulsar.par) and the one to be merged (as a list of unified diff lines)."""

        return utils.get_text_diff(
            load_parfile(self.source.paths.parfile)["text"],
            load_parfile(self.parfile)["text"],
            fromfile="timing model (pulsar.par)",
            tofile=f"timing model (new: {self.parfile})"
        )