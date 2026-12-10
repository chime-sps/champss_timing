import os
import shutil

from backend.source import is_parfile_valid
from backend.pipeline import TimingPipeline, generate_update_notes
from backend.utils.utils import utils
from backend.utils.logger import logger

class TimingModelMerger:
    def __init__(self, timing_source, parfile, from_mjd=None, merge_source=None, ncpus=1, run_checkers=True, run_dealiasing=True, workspace_root="./__champss_timing__workspace", logger=logger()):
        """
        Merge a timing model (e.g., a dealiased solution) into a timing source with the following steps: 
        - remove the timing info that will be redone (after from_mjd if specified; otherwise the latest timing info)
        - replace the current parfile with the new parfile specified
        - rerun the timing starting from the kept timing info

        p.s., this class has nothing related to a neutron star merger :)

        Parameters:
        - timing_source: TimingSource to merge the timing model into.
        - parfile: Timing model to merge.
        - from_mjd: Remove the timing info on or after this MJD (if None, use the latest timing info before the last one).
        - merge_source: Description of where the timing model is from (saved in the notes of the timing info, default: parfile path).
        - ncpus: Number of CPUs to use for rerunning the timing.
        - run_checkers: Whether to run timing checkers after merging.
        - run_dealiasing: Whether to run dealiasing after merging.
        - workspace_root: Root directory for temporary files.
        - logger: Logger instance for logging messages.
        """

        self.source = timing_source
        self.parfile = parfile
        self.from_mjd = from_mjd
        self.merge_source = merge_source if merge_source is not None else parfile
        self.ncpus = ncpus
        self.run_checkers = run_checkers
        self.run_dealiasing = run_dealiasing
        self.workspace_root = workspace_root
        self.logger = logger

        # Check if the timing source is valid
        self.source.validate()

        # Check if the new parfile is valid
        if not is_parfile_valid(self.parfile): # exists and has PSR name?
            raise ValueError(f"Invalid parfile '{self.parfile}'")

        # Get the last MJD of each timing info
        last_mjds = self.__get_timing_info_last_mjds()
        if len(last_mjds) < 2:
            raise ValueError(f"At least 2 timing info are required to merge a timing model ({len(last_mjds)} found). Otherwise timing will restart from the initial parfile. ")

        # If no from_mjd is specified, use the latest timing info before the last one
        if from_mjd is None:
            # Only the latest timing info before the last one
            self.mjd_keep = last_mjds[-2]
        else:
            # Sanity check if there are any timing info before the from_mjd (i.e., if there's anything after truncation)
            kept = [mjd for mjd in last_mjds if mjd < round(self.from_mjd, 1)]
            if len(kept) == 0:
                raise ValueError(f"All timing info are on or after MJD {self.from_mjd}. At least 1 timing info must be kept, otherwise timing will restart from the initial parfile. ")

            # Always ensure we rerun at least the latest timing so that the merge is recorded in the timing history
            if len(kept) == len(last_mjds):
                self.logger.warning(f"No timing info on or after MJD {self.from_mjd} (the latest one is at MJD {last_mjds[-1]}). Only the latest timing will be rerun. ")
                kept = last_mjds[:-1]

            self.mjd_keep = kept[-1]

        # Information about what will be removed and retimed
        self.n_removed = len([mjd for mjd in last_mjds if mjd > self.mjd_keep])
        self.retimed_mjds = [mjd for mjd in self.__get_latest_obs_mjds() if mjd > self.mjd_keep]

    def __get_timing_info_last_mjds(self):
        """Get the last observation MJD of each timing info (sorted)."""

        if not os.path.exists(self.source.paths.db):
            return []

        with self.source.database(readonly=True, logger=self.logger.copy()) as db:
            return sorted([max(info["obs_mjds"]) for info in db.get_all_timing_info()])

    def __get_latest_obs_mjds(self):
        """Get the observation MJDs in the latest timing info."""

        with self.source.database(readonly=True, logger=self.logger.copy()) as db:
            return sorted(db.get_last_timing_info()["obs_mjds"])

    def merge(self):
        """
        Run the actual merge. The timing source is restored from the snapshot if anything fails.

        Returns:
        - n_timed: Number of timed days.
        - snapshot_path: Path to the snapshot.
        """

        # Trigger a backup (without backing up the archive_bak since initial parfile is unchanged)
        self.logger.debug("Creating a backup before merging.")
        snapshot_name = self.source.backups.backup()
        snapshot_path = self.source.backups.get_zip_path(snapshot_name)
        
        # Lock the source while merging
        self.source.lock("merge", snapshot_name)

        try:
            # Notes to be attached to the first rerun timing info
            template_md5 = utils.get_md5sum(self.source.paths.template)
            notes_payload = generate_update_notes(
                kind="merge",
                backup=snapshot_path,
                timing_model_md5=(utils.get_md5sum(self.source.paths.parfile), utils.get_md5sum(self.parfile)),
                template_md5=(template_md5, template_md5), # the template is not changed by a merge
                details={
                    "source": self.merge_source,
                    "from_mjd": self.from_mjd,
                    "n_removed_timing_info": self.n_removed
                }
            )

            # Remove the timing info that will be redone
            self.logger.debug(f"Removing {self.n_removed} timing info after MJD {self.mjd_keep}")
            with self.source.database(logger=self.logger.copy()) as db:
                db.remove_timing_info(
                    mjd_later_than=self.mjd_keep, 
                    show_warning=False
                )

            # Replace the timing model (skip if it is already in place, i.e., only rerun timing)
            self.logger.debug(f"Overwriting timing model: {self.parfile} -> {self.source.paths.parfile}")
            if not os.path.samefile(self.parfile, self.source.paths.parfile):
                shutil.copy(self.parfile, self.source.paths.parfile)

            # Rerun timing
            self.logger.debug(f"Rerunning timing from MJD {self.mjd_keep} with the merged timing model. ")
            with TimingPipeline(
                    source=self.source,
                    run_checkers=self.run_checkers,
                    run_dealiasing=self.run_dealiasing,
                    logger=self.logger.copy(),
                    n_pools=self.ncpus,
                    workspace_root=self.workspace_root,
                    update_notes=notes_payload,
                    update_remark="TIMING_MODEL_MERGED"
            ) as ctim:
                n_timed = ctim.run()["n_timed"]
        except (Exception, KeyboardInterrupt):
            # Restore the timing source from the snapshot if the merge fails
            self.logger.error(f"Merge failed. Restoring timing source from snapshot {snapshot_name} at {snapshot_path}. ")
            self.source.backups.restore(snapshot_name)

            # Unlock the timing source after restoring from the snapshot
            self.logger.debug(f"Unlocking timing source: {self.source.paths.lock}")
            self.source.unlock()

            raise

        # Unlock the timing source after the merge completes successfully
        self.source.unlock()

        return n_timed, snapshot_path

    @staticmethod
    def neutron_stars():
        from random import choices
        return choices(["Prompt BH", "HMNS", "SMNS", "Stable NS"], weights=[16, 39.5, 41.5, 3])[0] # Metzger 2019