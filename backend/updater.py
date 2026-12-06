import os
import time
import shutil

from backend.pipeline import TimingPipeline
from backend.datastores.database import database
from backend.source import is_parfile_valid, is_template_valid

from backend.pipecore.config import load_parfile
from backend.utils.utils import utils
from backend.utils.logger import logger

class TimingSourceUpdater:
    def __init__(self, timing_source, parfile, template, keep_parfile=False, allow_missing=False, ncpus=1, run_checkers=True, run_dealiasing=True, workspace_root="./__champss_timing__workspace", logger=logger()):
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

        # Check the timing source
        self.source.validate()

        # Check if the parfile is valid
        if not is_parfile_valid(self.parfile):
            raise ValueError(f"Invalid parfile '{self.parfile}'")
        
        # Check if the template is valid
        valid, self.template_info = is_template_valid(self.template)
        if not valid:
            raise ValueError(f"Invalid template '{self.template}'")
            
        # Check if there's only one timing info and we have to keep the parfile
        # When there's only one timing info, the truncation will remove everything and start the timing fresh. 
        # Then the pipeline requires the input parfile (pulsar.par) to be consistent with the initial parfile.
        if self.keep_parfile and self.__get_n_timing_info() == 1:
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

        with self.source.database(readonly=True, logger=self.logger.copy()) as db:
            return len(db.get_all_timing_info())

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
        
        ################################################
        # Setup payload
        ################################################

        # Get md5 of the old files (for update notes)
        update_notes = {
            "timestamp": time.time(),
            "backup": snapshot_path,
            "replaced_parfile": not self.keep_parfile,
            "initial_parfile": {
                "old_md5": utils.get_md5sum(self.source.paths.parfile_initial, raise_if_not_exist=False),
                "new_md5": utils.get_md5sum(self.source.paths.parfile_initial, raise_if_not_exist=False) # <- this is always the current (if no need to update) or new one anyway
            },
            "template": {
                "old_md5": utils.get_md5sum(self.source.paths.template, raise_if_not_exist=False),
                "new_md5": utils.get_md5sum(self.source.paths.template, raise_if_not_exist=False) # <- again, this is always the current (if no need to update) or new one anyway
            }
        }


        ################################################
        # Replacing parfiles
        ################################################

        self.logger.debug("Replacing initial parfile with the new parfile")

        # Ensure the parfile_bak directory exists
        os.makedirs(self.source.paths.parfile_bakdir, exist_ok=True)

        # Overwrite the initial parfile (i.e., the parfile used to fold the observations)
        self.__copy(self.parfile, self.source.paths.parfile_initial)
        update_notes["initial_parfile"]["new_md5"] = utils.get_md5sum(self.parfile)

        # Overwrite the current parfile if we are not keeping it
        if not self.keep_parfile:
            self.logger.debug("Replacing current parfile with the new parfile", layer=1)
            self.__copy(self.parfile, self.source.paths.parfile)


        ################################################
        # Replacing template
        ################################################

        self.logger.debug("Replacing template with the new template")

        # Overwrite the template file with the new template
        self.__copy(self.template, self.source.paths.template)
        update_notes["template"]["new_md5"] = self.template_info["md5"]


        ################################################
        # Update database entries
        ################################################

        self.logger.debug("Updating database entries")

        # Now update the database entries
        with self.source.database(logger=self.logger.copy()) as db:
            # Update template stored in database
            self.logger.debug("Updating template in database", layer=1)
            db.insert_config({"__template": self.template_info})

            # Update initial parfile stored in database
            self.logger.debug("Updating initial parfile in database", layer=1)
            db.insert_config({"__initial_parfile": load_parfile(self.source.paths.parfile_initial)})

            # Remove all TOAs and archive info so that all archives will be reprocessed
            self.logger.debug("Removing all TOAs and archive info from database", layer=1)
            db.truncate_toas(show_warning=False)
            db.truncate_archive_info(show_warning=False)

            # Remove the latest timing info so that it will be rerun
            db.remove_the_latest_timing_info(n=1, show_warning=False)

            # Check if we are timing from scratch
            if len(db.get_all_timing_info()) == 0:
                # Overwrite the current parfile with the initial parfile
                self.logger.warning("Timing will restart from scratch. Resetting pulsar.par to the initial parfile. ", layer=1)
                self.__copy(self.source.paths.parfile_initial, self.source.paths.parfile)

        return update_notes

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
                update_notes=update_notes
        ) as ctim:
            return ctim.run()["n_timed"]
