import os
import shutil

from backend.merger import TimingModelMerger
from backend.source import is_parfile_valid
from backend.utils.utils import utils
from backend.utils.logger import logger
from backend.pipecore.config import load_parfile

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

class CLITimingModelForceMerger:
    def __init__(self, source, parfile, logger=logger()):
        self.source = source
        self.parfile = parfile
        self.logger = logger

        # The only sanity check: a broken pulsar.par would break the next pipeline run
        if not os.path.isfile(self.parfile):
            raise FileNotFoundError(f"Parfile '{self.parfile}' does not exist.")
        if not is_parfile_valid(self.parfile):
            raise ValueError(f"Invalid parfile '{self.parfile}'")

    def merge(self):
        # Force merge by copying the new parfile over the existing one (skip if it is already in place)
        if not (os.path.exists(self.source.paths.parfile) and os.path.samefile(self.parfile, self.source.paths.parfile)):
            shutil.copy(self.parfile, self.source.paths.parfile)
        self.logger.info(f"Timing model force merged from '{self.parfile}' into '{self.source.paths.parfile}'.")

class CLITimingModelMerger(TimingModelMerger):
    def __init__(self, source, parfile, from_mjd, use_finish, latest_only=False, logger=logger(), **kwargs):
        """
        A wrapper function to initialize timing model merger from CLI.

        Parameters:
        - source: Timing source with its observations (e.g., TimingSources.load(psr, with_data=True)).
        - parfile: Timing model to merge.
        - from_mjd: Remove the timing info on or after this MJD (i.e., >= from_mjd).
        - use_finish: Use FINISH in the parfile as from_mjd if from_mjd is not given.
        - latest_only: Only remove and rerun the latest timing info (i.e., from_mjd=None for the merger; FINISH is not used).
        - logger: Logger instance (default: logger()).
        - kwargs: Additional arguments for the TimingModelMerger.
        """

        # Only rerun the latest timing info (the merger reruns only the latest one when from_mjd is None)
        if latest_only:
            if from_mjd is not None:
                logger.warning("latest_only is specified. Ignoring from_mjd and only rerunning the latest timing info.")
            from_mjd = None

        # Read mjd from the parfile if use_finish is specified
        elif use_finish:
            # Read FINISH line from the parfile
            if not os.path.isfile(parfile):
                raise FileNotFoundError(f"Parfile '{parfile}' does not exist.")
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