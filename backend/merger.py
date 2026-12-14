import os
import shutil

from backend.source import is_parfile_valid
from backend.pipeline import TimingPipeline, generate_update_notes
from backend.datastores.database import get_timing_info_before_mjd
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

        # Get all timing info (ordered by timestamp, i.e., the last one is the latest timing)
        timing_info = self.__get_all_timing_info()
        if len(timing_info) < 2:
            raise ValueError(f"At least 2 timing info are required to merge a timing model ({len(timing_info)} found). Otherwise timing will restart from the initial parfile. ")

        # Find the timing info to keep (the timing info after it will be removed and rerun)
        self.rerun_latest_only = False
        if from_mjd is None:
            # Only rerun the latest timing (by timestamp, even if it is a BACKFILL timing info)
            kept = timing_info[:-1]
            self.rerun_latest_only = True
        else:
            # Keep the timing info before from_mjd (the ones on or after it are removed and rerun)
            kept = get_timing_info_before_mjd(timing_info, round(self.from_mjd, 1), inclusive=False)

            # Sanity check if there are any timing info before the from_mjd (i.e., if there's anything after truncation)
            if len(kept) == 0:
                raise ValueError(f"All timing info are on or after MJD {self.from_mjd}. At least 1 timing info must be kept, otherwise timing will restart from the initial parfile. ")

            # Always ensure we rerun at least the latest timing so that the merge is recorded in the timing history
            if len(kept) == len(timing_info):
                self.logger.warning(f"No timing info on or after MJD {self.from_mjd} (the latest one is at MJD {timing_info[-1]['mjd']}). Only the latest timing will be rerun. ")
                kept = timing_info[:-1]
                self.rerun_latest_only = True

        self.mjd_keep = kept[-1]["mjd"]
        self.timestamp_keep = kept[-1]["timestamp"]

        # Information about what will be removed and retimed (MJDs in the latest timing info that are not in the kept one, including backfilled ones)
        self.n_removed = len(timing_info) - len(kept)
        self.retimed_mjds = sorted(set(timing_info[-1]["obs_mjds"]) - set(kept[-1]["obs_mjds"]))

    def __get_all_timing_info(self):
        """Get all timing info (ordered by timestamp)."""

        if not os.path.exists(self.source.paths.db):
            return []

        with self.source.database(readonly=True, logger=self.logger.copy()) as db:
            return db.get_all_timing_info()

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
            self.logger.debug(f"Removing {self.n_removed} timing info after the one at MJD {self.mjd_keep} (timestamp {self.timestamp_keep})")
            with self.source.database(logger=self.logger.copy()) as db:
                db.remove_timing_info_after(
                    timestamp=self.timestamp_keep,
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