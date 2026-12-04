import os

from backend.updater import TimingSourceUpdater
from backend.datastores.tmg_master import tmg_master
from backend.datastores.database import database
from backend.pipecore.config import load_parfile
from backend.utils.logger import logger
from backend.utils.utils import utils
from cli.source import load_timing_source

def get_recorded_template_and_initial_parfile(source, logger):
    """Get the template md5 and the initial parfile's text and md5 recorded in the database."""

    if not os.path.exists(source.paths.db):
        # Return immediately to make sure not creating a database connection if the database file doesn't exist
        return {"template": None, "initial_parfile": None}

    with source.database(readonly=True, logger=logger.copy()) as db:
        config = db.get_all_config()

    initial_parfile = config.get("__initial_parfile", {})
    return {
        "template": config.get("__template", {}).get("md5"),
        "initial_parfile": initial_parfile if "text" in initial_parfile else None
    }


def is_template_changed(source, recorded, logger):
    """Check if the template in the pulsar directory differs from the one recorded in the database."""

    if recorded["template"] is None:
        return False

    return recorded["template"] != utils.get_md5sum(source.paths.template, raise_if_not_exist=False)

def is_initial_parfile_changed(source, recorded, logger):
    """Check if the initial parfile in the pulsar directory differs from the one recorded in the database."""

    if recorded["initial_parfile"] is None:
        logger.warning("The initial parfile's text and md5 are not recorded in the database (they will be recorded by the next pipeline run), so changes to the initial parfile cannot be detected. ")
        return False

    if not os.path.isfile(source.paths.parfile_initial):
        return False

    return recorded["initial_parfile"]["text"] != load_parfile(source.paths.parfile_initial)["text"]

class CLITimingSourceUpdater(TimingSourceUpdater):
    def __init__(self, parfile, template, keep_parfile, sourcedir, psr, master_db_path, backends, logger=logger(), **kwargs):
        """
        A wrapper function to initialize timing source updater from CLI.

        Parameters:
        - parfile: Path to the initial parfile.
        - template: Path to the template file.
        - sourcedir: Directory containing the timing source.
        - psr: Pulsar name.
        - master_db_path: Path to the master database.
        - backends: Dictionary of backends with their labels and jumps.
        - logger: Logger instance (default: logger()).
        - kwargs: Additional arguments for the TimingSourceUpdater.
        """

        # Get source
        with tmg_master(master_db_path, readonly=True) as tm_hdl:
            source, _ = load_timing_source(tm_hdl, sourcedir, psr, backends, logger=logger.copy())

        # Get recorded info for the template and initial parfile from database
        # Here we save it to self since get_initial_parfile_diff reuses it
        self.recorded = get_recorded_template_and_initial_parfile(source, logger.copy())

        # If no parfile or template is given, look for the ones changed in place
        if parfile is None and template is None:
            
            # Template change? 
            if is_template_changed(source, self.recorded, logger.copy()):
                template = source.paths.template

            # Initial parfile change?
            if is_initial_parfile_changed(source, self.recorded, logger.copy()):
                parfile = source.paths.parfile_initial
                keep_parfile = self.__get_n_timing_info() > 1 # only the initial parfile was changed (pulsar.par is reset if timing restarts from scratch)

            # If nothing was changed in place, use the latest timing model as the new initial parfile
            if parfile is None and template is None:
                logger.info("No changes detected in the template or initial parfile. Checking the latest timing model...")
                if load_parfile(source.paths.parfile)["text"] != self.recorded["initial_parfile"]["text"]:
                    parfile = source.paths.parfile
                    keep_parfile = self.__get_n_timing_info() > 1 # pulsar.par is already in place
                else:
                    logger.info("The latest timing model is identical to the recorded initial parfile.")
                    raise RuntimeError("There's nothing to update. ")

        # Set to default values (i.e., unchanged)
        if parfile is None:
            parfile = source.paths.parfile
            keep_parfile = False
        if template is None:
            template = source.paths.template

        super().__init__(
            timing_source=source, 
            parfile=parfile,
            template=template,
            keep_parfile=keep_parfile,
            logger=logger, **kwargs)

    def get_initial_parfile_diff(self):
        """Get the difference between the recorded initial parfile and the new one (as a list of unified diff lines). Returns an empty list if the initial parfile is not updated."""

        # Old initial parfile (recorded in the database, or the current file if not recorded)
        if self.recorded["initial_parfile"] is not None:
            old_text = self.recorded["initial_parfile"]["text"]
        elif os.path.isfile(self.source.paths.parfile_initial):
            old_text = load_parfile(self.source.paths.parfile_initial)["text"]
        else:
            old_text = ""

        # New initial parfile
        new_text = load_parfile(self.parfile)["text"]

        if old_text == new_text:
            return []

        return utils.get_text_diff(
            old_text,
            new_text,
            fromfile="initial parfile (recorded)",
            tofile=f"initial parfile (new: {self.parfile})"
        )