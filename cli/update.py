import os

from backend.updater import TimingSourceUpdater
from backend.datastores.database import database
from backend.pipecore.config import config, load_parfile
from backend.utils.logger import logger
from backend.utils.utils import utils

def get_recorded_template_and_initial_parfile(source, logger):
    """Get the template md5 and the initial parfile's text and md5 recorded in the database."""

    if not os.path.exists(source.paths.db):
        # Return immediately to make sure not creating a database connection if the database file doesn't exist
        return {"template": None, "initial_parfile": None}

    with source.database(readonly=True, logger=logger.copy()) as db:
        return {
            "template": db.get_all_config().get("__template", {}).get("md5"),
            "initial_parfile": db.get_initial_parfile()
        }


def is_template_changed(source, recorded, logger):
    """Check if the template in the pulsar directory differs from the one recorded in the database."""

    if recorded["template"] is None:
        return False

    return recorded["template"] != utils.get_md5sum(source.paths.template, raise_if_not_exist=False)

def get_changed_config(source, logger):
    """Get the config settings (that require reprocessing all archives) changed in the config file since they were recorded in the database, as ["key.sub_key", ...]."""

    if not os.path.exists(source.paths.db):
        return []

    with source.database(readonly=True, logger=logger.copy()) as db:
        db_config = db.get_all_config()

    changes = config(path=source.paths.config, logger=logger.copy(), sync=False).get_checklist_changes(db_config)
    return [".".join(item["key"]) for item, _, _ in changes if item["update"]]

class CLITimingSourceUpdater(TimingSourceUpdater):
    def __init__(self, source, parfile, template, keep_parfile, logger=logger(), **kwargs):
        """
        A wrapper function to initialize timing source updater from CLI.

        Parameters:
        - source: Timing source with its observations (e.g., TimingSources.load(psr, with_data=True)).
        - parfile: Path to the new initial parfile (None: keep the initial parfile recorded in the database).
        - template: Path to the template file.
        - keep_parfile: Whether to keep the current parfile (pulsar.par) unchanged if the initial parfile is updated.
        - logger: Logger instance (default: logger()).
        - kwargs: Additional arguments for the TimingSourceUpdater.
        """

        # Get recorded info for the template and initial parfile from database
        # Here we save it to self since get_initial_parfile_diff reuses it
        self.recorded = get_recorded_template_and_initial_parfile(source, logger.copy())

        # Config settings changed since recorded (applied by any update since all archives are reprocessed)
        self.changed_config = get_changed_config(source, logger.copy())

        # If no parfile or template is given, look for the ones changed in place
        self.detected_changes = [] # for cli interface
        if parfile is None and template is None:
            
            # Template change? 
            if is_template_changed(source, self.recorded, logger.copy()):
                template = source.paths.template
                logger.info("Will update template since it has changed in place.")

                self.detected_changes.append("template")

            # Config change? (nothing else to replace, all archives are reprocessed with the new settings)
            if len(self.changed_config) > 0:
                logger.info(f"Will apply the config settings changed in the config file: {', '.join(self.changed_config)}")

                self.detected_changes.append("config")

            # If neither the template nor the config was changed in place, use the latest timing model as the new initial parfile
            if template is None and len(self.changed_config) == 0:
                logger.info("No changes detected in the template. Checking the latest timing model...")
                
                if self.recorded["initial_parfile"] is None:
                    raise RuntimeError("There's nothing to update (the initial parfile is not recorded in the database yet, it will be recorded by the next pipeline run). ")
                
                if load_parfile(source.paths.parfile)["text"] == self.recorded["initial_parfile"]["text"]:
                    raise RuntimeError("There's nothing to update (the latest timing model is identical to the recorded initial parfile). ")

                parfile = source.paths.parfile
                keep_parfile = True # keep parfile, we are updating the initial parfile to that parfile anyway
                logger.info("Will update the initial parfile using the latest timing model.")
                
                self.detected_changes.append("timing_model")

        super().__init__(
            timing_source=source, 
            parfile=parfile,
            template=template,
            keep_parfile=keep_parfile,
            logger=logger, **kwargs)

    def get_initial_parfile_diff(self):
        """Get the difference between the recorded initial parfile and the new one (as a list of unified diff lines). Returns an empty list if the initial parfile is not updated."""

        # Initial parfile is kept
        if self.keep_initial_parfile:
            return []

        # Old initial parfile
        old_text = self.recorded["initial_parfile"]["text"] if self.recorded["initial_parfile"] is not None else ""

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