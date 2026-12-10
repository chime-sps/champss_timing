import os
import shutil

from backend.pipeline import TimingPipeline, generate_update_notes
from backend.datastores.database import database
from backend.source import is_parfile_valid, is_template_valid

from backend.pipecore.config import config, load_parfile, write_parfile
from backend.utils.utils import utils
from backend.utils.logger import logger

class TimingSourceUpdater:
    def __init__(self, timing_source, parfile=None, template=None, keep_parfile=False, allow_missing=False, ncpus=1, run_checkers=True, run_dealiasing=True, workspace_root="./__champss_timing__workspace", logger=logger()):
        """
        Initialize the TimingSourceUpdater.

        Parameters:
        - timing_source: The timing source object.
        - parfile: Path to the new initial parfile (set to None to keep the currently recorded initial parfile).
        - template: Path to the template (set to None to keep the currently recorded template).
        - keep_parfile: Whether to keep the current pulsar.par (even if timing restarts from scratch).
        - allow_missing: Whether to allow missing archives.
        - ncpus: Number of CPUs to use.
        - run_checkers: Whether to run checkers after rebuild.
        - run_dealiasing: Whether to run dealiasing after rebuild.
        - workspace_root: Root directory for the workspace.
        - logger: Logger instance.
        """
        
        self.source = timing_source
        self.parfile = parfile
        self.template = template
        self.keep_parfile = keep_parfile
        self.allow_missing = allow_missing
        self.ncpus = ncpus
        self.run_checkers = run_checkers
        self.run_dealiasing = run_dealiasing
        self.workspace_root = workspace_root
        self.logger = logger
        self.keep_initial_parfile = parfile is None # no new initial parfile is given (keep the recorded one)
        self.parfile_tmp = None # temporary export of the recorded initial parfile (removed on exit)

        # Check the timing source
        self.source.validate()

        # Export recorded initial parfile (if specified)
        if self.parfile is None:
            # Get recorded initial parfile
            recorded_initial_parfile = self.__get_recorded_initial_parfile()
            if recorded_initial_parfile is None:
                raise ValueError("No initial parfile is recorded in the database. Please specify a parfile.")
            
            # Write the recorded initial parfile to a temporary parfile path
            os.makedirs(self.workspace_root, exist_ok=True)
            self.parfile_tmp = f"{self.workspace_root}/{utils.get_time_string()}__{utils.get_rand_string()}__initial.par"
            write_parfile(
                recorded_initial_parfile["text"], 
                self.parfile_tmp
            )
            self.parfile = self.parfile_tmp
            self.logger.debug("Will keep the parfile unchanged.")

        try:
            self.__check_inputs() # in try except so that cleanup is called if input check fails (__exit__ is not called if __init__ fails)
        except Exception:
            self.cleanup()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.cleanup()

    def __check_inputs(self):
        """Check the parfile, template and archives before touching anything."""

        # Use the template in place (if not specified)
        if self.template is None:
            self.template = self.source.paths.template
            self.logger.debug("Will keep the template unchanged.")

        # Check if the parfile is valid
        if not is_parfile_valid(self.parfile):
            raise ValueError(f"Invalid parfile '{self.parfile}'")
        
        # Check if the template is valid
        valid, self.template_info = is_template_valid(self.template)
        if not valid:
            raise ValueError(f"Invalid template '{self.template}'")

        # All archives will be reprocessed from raw data, so make sure they still exist
        missing = self.__get_missing_archives()
        if len(missing) > 0:
            for path in missing:
                self.logger.error(f"Missing archive: {path}")
            if not self.allow_missing:
                raise FileNotFoundError(f"{len(missing)} archives in master db do not exist on disk. Their TOAs would be lost after the update.")
            self.logger.warning(f"{len(missing)} archives in master db do not exist on disk. Their TOAs will be lost after the update.")

    @property
    def replace_parfile(self):
        """Whether the current pulsar.par will be replaced by the new initial parfile."""
        return not self.keep_initial_parfile and not self.keep_parfile

    def cleanup(self):
        """Remove the temporary export of the recorded initial parfile (if any)."""
        if self.parfile_tmp is not None and os.path.isfile(self.parfile_tmp):
            os.remove(self.parfile_tmp)

    def __get_recorded_initial_parfile(self):
        """Get the initial parfile recorded in the database (None if not recorded)."""

        if not os.path.exists(self.source.paths.db):
            return None

        with self.source.database(readonly=True, logger=self.logger.copy()) as db:
            return db.get_initial_parfile()

    def __get_recorded_template_md5(self):
        """Get the md5 of the template recorded in the database (falls back to the template in place if not recorded)."""

        recorded_md5 = None
        if os.path.exists(self.source.paths.db):
            with self.source.database(readonly=True, logger=self.logger.copy()) as db:
                recorded_md5 = db.get_all_config().get("__template", {}).get("md5")

        if recorded_md5 is None:
            recorded_md5 = utils.get_md5sum(self.source.paths.template, raise_if_not_exist=False)
        return recorded_md5

    def __get_missing_archives(self):
        """Get the archives that cannot be reprocessed (i.e., their existing TOAs would be lost after the update)."""

        missing = []
        for obs in self.source.data.values():
            for obs_info in obs:
                if not os.path.isfile(obs_info.path):
                    missing.append(obs_info.path)

        return missing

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
        
        # Lock the timing source while updating
        self.source.lock("update", snapshot_name)

        try:
            # Update timing source
            update_notes = self.__apply(snapshot_path)

            # Rebuild the timing information
            n_timed = self.__rebuild(update_notes)
        except (Exception, KeyboardInterrupt):
            # Restore the timing source from the snapshot if the update fails
            self.logger.error(f"Update failed. Restoring timing source from snapshot {snapshot_name}. ")
            self.source.backups.restore(snapshot_name)

            # Unlock the timing source after restoring from the snapshot
            self.logger.debug(f"Unlocking timing source: {self.source.paths.lock}")
            self.source.unlock()

            raise

        # Unlock 
        # ^ doing thisbefore removing the old archive cache so that a kill while removing it leaves no lock on a finished update
        self.source.unlock()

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
        
        ################################################
        # Setup payload
        ################################################

        # Get the old (recorded) and new initial parfiles
        old_initial_parfile = self.__get_recorded_initial_parfile()
        new_initial_parfile = load_parfile(self.parfile)

        # Get md5 of the old files (for update notes)
        old_timing_model_md5 = utils.get_md5sum(self.source.paths.parfile, raise_if_not_exist=False)
        old_template_md5 = self.__get_recorded_template_md5() # the template in place may have been changed in place already


        ################################################
        # Replacing timing parfile
        ################################################

        # Overwrite the current parfile if a new initial parfile is given and we are not keeping it
        if self.replace_parfile:
            self.logger.debug("Replacing current parfile with the new parfile", layer=1)
            self.__copy(self.parfile, self.source.paths.parfile)


        ################################################
        # Replacing template
        ################################################

        self.logger.debug("Replacing template with the new template")

        # Overwrite the template file with the new template
        self.__copy(self.template, self.source.paths.template)


        ######################################################
        # Update database entries as well as initial parfile
        ######################################################

        self.logger.debug("Updating database entries")

        # Now update the database entries
        with self.source.database(logger=self.logger.copy()) as db:
            # Update template stored in database
            self.logger.debug("Updating template in database", layer=1)
            db.insert_config({"__template": self.template_info})

            # Update initial parfile stored in database
            self.logger.debug("Updating initial parfile in database", layer=1)
            db.set_initial_parfile(new_initial_parfile)

            # Remove the recorded settings that require reprocessing (e.g., filters) so that the next run records the ones in the config file
            self.logger.debug("Removing recorded config settings that require reprocessing", layer=1)
            config.wipe_checklist_values(db)

            # Remove all TOAs and archive info so that all archives will be reprocessed
            self.logger.debug("Removing all TOAs and archive info from database", layer=1)
            db.truncate_toas(show_warning=False)
            db.truncate_archive_info(show_warning=False)

            # Remove the latest timing info so that it will be rerun
            db.remove_the_latest_timing_info(n=1, show_warning=False)

            # Check if we are timing from scratch
            if len(db.get_all_timing_info()) == 0:
                if self.keep_parfile:
                    # Keep the current parfile as requested (the pipeline warns if it differs from the initial parfile)
                    self.logger.warning("Timing will restart from scratch with the current pulsar.par (kept as requested). ", layer=1)
                else:
                    # Overwrite the current parfile with the initial parfile
                    self.logger.warning("Timing will restart from scratch. Resetting pulsar.par to the initial parfile. ", layer=1)
                    write_parfile(new_initial_parfile["text"], self.source.paths.parfile)

        # Notes to be attached to the first rerun timing info (new md5 are taken after the files are replaced)
        return generate_update_notes(
            kind="update",
            backup=snapshot_path,
            timing_model_md5=(old_timing_model_md5, utils.get_md5sum(self.source.paths.parfile)),
            template_md5=(old_template_md5, self.template_info["md5"]),
            details={
                "initial_parfile": {
                    "updated": old_initial_parfile is None or old_initial_parfile["md5"] != new_initial_parfile["md5"],
                    "old_md5": old_initial_parfile["md5"] if old_initial_parfile is not None else None,
                    "new_md5": new_initial_parfile["md5"]
                }
            }
        )

    def __rebuild(self, update_notes):
        """
        This function runs the main pipeline to trigger reprocessing of all archives and rerun the latest timing.

        Returns:
        - n_timed: Number of timed days.
        """

        self.logger.info("Reprocessing all archives and rerunning the latest timing. ")
        with TimingPipeline(
                source=self.source,
                run_checkers=self.run_checkers,
                run_dealiasing=self.run_dealiasing,
                logger=self.logger.copy(),
                n_pools=self.ncpus,
                workspace_root=self.workspace_root,
                update_notes=update_notes, 
                update_remark="TIMING_SOURCE_UPDATED"
        ) as ctim:
            return ctim.run()["n_timed"]
