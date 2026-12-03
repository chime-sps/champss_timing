import os
import time
import shutil

from backend.pipeline import TimingPipeline
from backend.datastores.database import database
from backend.pipecore.config import load_template
from backend.utils.utils import utils
from backend.utils.logger import logger

class TimingSourceUpdater:
    def __init__(self, timing_source, parfile=None, template=None, keep_parfile=False, allow_missing=False, ncpus=1, run_checkers=True, run_dealiasing=True, logger=logger()):
        self.source = timing_source
        self.parfile = parfile
        self.template = template
        self.keep_parfile = keep_parfile
        self.allow_missing = allow_missing
        self.ncpus = ncpus
        self.run_checkers = run_checkers
        self.run_dealiasing = run_dealiasing
        self.logger = logger

        # Check the timing source
        self.source.validate()

        # Check if there's something to update
        if self.parfile is None and self.template is None:
            raise ValueError("Nothing to update: both parfile and template are None.")

        # Check if the parfile is valid
        if self.parfile is not None:
            if not os.path.isfile(self.parfile):
                raise FileNotFoundError(f"Parfile '{self.parfile}' does not exist.")
            if not utils.parfile_has_name(self.parfile):
                raise ValueError(f"Parfile '{self.parfile}' does not have PSR name. This is required for timing. ")

        # Check if the template is valid
        self.template_info = None
        if template is not None:
            try:
                self.template_info = load_template(template)
            except Exception as e:
                raise ValueError(f"Failed to load template '{template}': {e}")

        # With only one timing info, the update reruns timing from scratch, which requires pulsar.par to match the initial parfile
        if self.parfile is not None and self.keep_parfile and self.__get_n_timing_info() == 1:
            raise ValueError("Cannot keep the current parfile when there is only one timing info, since timing will restart from the initial parfile. Please try to set keep_parfile=False.")

        # All archives will be reprocessed from raw data, so make sure they still exist
        missing = self.__get_missing_archives()
        if len(missing) > 0:
            for path in missing:
                self.logger.error(f"Missing archive: {path}")
            if not allow_missing:
                raise FileNotFoundError(f"{len(missing)} archives in master db do not exist on disk. Their TOAs would be lost after the update.")
            self.logger.warning(f"{len(missing)} archives in master db do not exist on disk. Their TOAs will be lost after the update.")

    def __get_n_timing_info(self):
        """Get the number of timing info entries in the database."""

        if not os.path.exists(self.source.paths.db):
            return 0

        with database(self.source.paths.db, readonly=True, logger=self.logger.copy()) as db:
            return len(db.get_all_timing_info())

    def __get_missing_archives(self):
        """Get the archives that cannot be reprocessed (i.e., their existing TOAs would be lost after the update)."""

        missing = []
        for obs in self.source.data.values():
            for obs_info in obs:
                if not os.path.isfile(obs_info.path):
                    missing.append(obs_info.path)

        return missing

    def __md5_or_none(self, filename):
        return utils.get_md5sum(filename) if os.path.isfile(filename) else None

    def __copy(self, src, dest):
        # Skip if the file is already in place (e.g., edited in place)
        if os.path.exists(dest) and os.path.samefile(src, dest):
            return

        # Actually copy the file
        shutil.copy(src, dest)
        self.logger.debug(f"{src} -> {dest}", layer=1)

    def update(self):
        """
        Run the actual update.
        
        Returns:
        - n_timed: Number of timed days.
        - snapshot_path: Path to the snapshot.
        """

        # Trigger a backup
        snapshot_name = self.source.backups.backup(cache="move")
        snapshot_path = self.source.backups.get_zip_path(snapshot_name) # the archive cache is moved to the snapshot so that all archives will be reprocessed

        try:
            # Update timing source
            update_notes = self.__apply(snapshot_path)

            # Rebuild the timing information
            n_timed = self.__rebuild(update_notes)
        except (Exception, KeyboardInterrupt):
            # Restore the timing source from the snapshot if the update fails
            self.logger.error(f"Update failed. Restoring timing source from snapshot {snapshot_name}. ")
            self.source.backups.restore(snapshot_name)
            raise

        # Remove the old archive cache to save disk space
        self.source.backups.remove_cache(snapshot_name)

        return n_timed, snapshot_path

    def __apply(self, snapshot_path):
        """
        This function does: 
        - Replace the timing source files.
        - Reset the database so that all archives will be reprocessed.
        - Return the update notes to be attached to the rerun timing info.
        """

        # Get md5 of the old files (for update notes)
        update_notes = {
            "timestamp": time.time(),
            "backup": snapshot_path,
            "replaced_parfile": self.parfile is not None and not self.keep_parfile,
            "initial_parfile": {
                "old_md5": self.__md5_or_none(self.source.paths.parfile_initial),
                "new_md5": self.__md5_or_none(self.source.paths.parfile_initial)
            },
            "template": {
                "old_md5": self.__md5_or_none(self.source.paths.template),
                "new_md5": self.__md5_or_none(self.source.paths.template)
            }
        }

        # Replace parfile
        if self.parfile is not None:
            # Update the md5 in the update notes
            update_notes["initial_parfile"]["new_md5"] = utils.get_md5sum(self.parfile)

            # Ensure the parfile_bak directory exists
            os.makedirs(self.source.paths.parfile_bakdir, exist_ok=True)

            # Overwrite the initial parfile (i.e., the parfile used to fold the observations)
            self.__copy(self.parfile, self.source.paths.parfile_initial)

            # Overwrite the current parfile if we are not keeping it
            if not self.keep_parfile:
                self.__copy(self.parfile, self.source.paths.parfile)

        # Replace template
        if self.template is not None:
            if self.template_info is None:
                raise ValueError("Template info does not exist for the provided template. This should not happen. Please debug. ")

            # Update the md5 in the update notes
            update_notes["template"]["new_md5"] = self.template_info["md5"]

            # Overwrite the template file with the new template
            self.__copy(self.template, self.source.paths.template)

        # Now update the database entries
        with database(self.source.paths.db, logger=self.logger.copy()) as db:
            # Update template stored in database
            if self.template is not None:
                self.logger.info("Updating template in database")
                db.insert_config({"__template": self.template_info})

            # Remove all TOAs and archive info so that all archives will be reprocessed
            self.logger.info("Removing all TOAs and archive info from database")
            db.truncate_toas(show_warning=False)
            db.truncate_archive_info(show_warning=False)

            # Remove the latest timing info so that it will be rerun
            mjds = sorted([max(info["obs_mjds"]) for info in db.get_all_timing_info()], reverse=True)
            if len(mjds) > 1:
                self.logger.info(f"Removing the latest timing info (MJD {mjds[0]}) so that it will be rerun")
                db.remove_timing_info(mjds[1], show_warning=False)
            elif len(mjds) == 1:
                self.logger.info("Removing the only timing info so that timing will be rerun from scratch")
                db.truncate_timing_info(show_warning=False)

            # Timing from scratch starts from the initial parfile
            if len(mjds) <= 1 and os.path.isfile(self.source.paths.parfile_initial):
                if open(self.source.paths.parfile_initial).read() != open(self.source.paths.parfile).read():
                    self.logger.warning("Timing will restart from scratch. Resetting pulsar.par to the initial parfile. ")
                    self.__copy(self.source.paths.parfile_initial, self.source.paths.parfile)

        return update_notes

    def __rebuild(self, update_notes):
        """
        This function runs the main pipeline to trigger reprocessing of all archives and rerun the latest timing.

        Returns:
        - n_timed: Number of timed days.
        """

        self.logger.info("Reprocessing all archives and rerunning the latest timing. A warning about filenames in timing_info but not in toas is expected until the TOAs are regenerated. ")
        with TimingPipeline(
                source=self.source,
                run_checkers=self.run_checkers,
                run_dealiasing=self.run_dealiasing,
                logger=self.logger.copy(),
                n_pools=self.ncpus,
                update_notes=update_notes
        ) as ctim:
            return ctim.run()["n_timed"]
