import os
import time
import shutil
import traceback
import astropy.units as u

from .pipecore.timing import timing
from .pipecore.preprocessing import preprocessing
from .pipecore.plot import plot
from .pipecore.config import config, load_parfile, write_parfile, load_template
from .pipecore.checker import checker
from .pipecore.dealias import dealias
from .utils.logger import logger
from .utils.utils import utils

def generate_update_notes(kind, backup, timing_model_md5, template_md5, details=None):
    """
    Make the notes of a timing source update (e.g., update, merge), attached to the next timing info by TimingPipeline(update_notes=...).

    Parameters:
    - kind: Kind of the update (e.g., "update", "merge").
    - backup: Path to the snapshot taken before the update.
    - timing_model_md5: (old_md5, new_md5) of the timing model (pulsar.par) before and after the update.
    - template_md5: (old_md5, new_md5) of the template before and after the update.
    - details: Notes specific to the kind of update.

    Returns:
    - Update notes (dict).
    """

    def md5_change(old_md5, new_md5):
        return {"updated": old_md5 != new_md5, "old_md5": old_md5, "new_md5": new_md5}

    return {
        "kind": kind,
        "timestamp": time.time(),
        "backup": backup,
        "timing_model": md5_change(*timing_model_md5),
        "template": md5_change(*template_md5),
        "details": {} if details is None else details
    }

class TimingPipeline:
    def __init__(self, source, run_checkers=True, run_dealiasing=True, timing_mode="opd", n_pools=4, workspace_cleanup=True, workspace_root="./__champss_timing__workspace", update_notes=None, update_remark=None, logger=logger()):
        """
        CHAMPSS timing pipeline

        Parameters
        ----------
        source : TimingSource
            Timing source (pulsar directory, paths, data archives and jumps, see backend/source.py)
        timing_mode : str
            Which archives of each observation MJD are preprocessed and timed (see select_archives). Each selected archive
            gives one TOA; the archives that are not selected are ignored entirely.

            Observations are grouped by MJD rounded to 0.1 day (TimingSource.add_obs), so an "MJD" here is one CHIME transit
            (all backends observing the same transit share it). Within an MJD, the archives are listed in the order of the
            backends in .champss_timing.config ("backends"), then in the master database order (tmg_master.get_timing_data).

            "opd" ("One TOA Per Day", default and what the pipeline runs with): only the first archive listed for each MJD is used,
                  i.e., the one from the first backend in the config that observed that transit. The other archives of the
                  same MJD are not preprocessed or timed.
            "mpd" ("Multiple TOAs Per Day"): all archives of each MJD are used (one TOA per archive, e.g., one per backend).

            Switching an existing timing source from "opd" to "mpd" adds the other archives of the timed MJDs as "swaps"
            (see get_next_mjds): the next timing (i.e., of the next new observation) uses them, without adding timing info of
            their own. Switching back drops them from the next timing.
        n_pools : int
            Number of pools to be used for multiprocessing
        workspace_cleanup : bool
            Clean up workspace after timing
        workspace_root : str
            Root directory for temporary files (callers pass TimingSources.paths.workspace, which is $SLURM_TMPDIR/champss_timing in a SLURM job)
        update_notes : dict
            Notes of a timing source update, attached to the next timing info (with update_remark)
        update_remark : str
            Remark attached to the next timing info together with update_notes (e.g., TIMING_SOURCE_UPDATED, TIMING_MODEL_MERGED)
        logger : logger
            Logger object for logging

        Returns
        -------
        None
        """

        # Parameters
        self.psr_id = None
        self.run_checkers = run_checkers
        self.run_dealiasing = run_dealiasing
        self.source = source
        # self.path_mcmc_report = f"{source.psrdir}/mcmc_report.pdf"
        self.info_ars_mjds = []
        self.info_ars_paths = []
        self.info_first_mjd = 0
        self.info_last_mjd = 0

        # Get data to process
        self.archives = self.source.data_dict()

        # Get TOA jumps
        self.toa_jumps = self.source.jumps_dict()

        # Settings
        self.n_pools = n_pools
        self.logger = logger
        self.workspace_root = workspace_root
        self.workspace_cleanup = workspace_cleanup
        self.parfile_initial_tmp = None # temporary copy of the initial parfile recorded in database (see export_initial_parfile)
        self.timing_mode = timing_mode
        self.update_notes = update_notes
        self.update_remark = update_remark
        self.added_mjds = [] # MJDs added by the current timing (see get_next_mjds)
        self.is_backfill = False # whether the current timing is a backfill (i.e., does not move the latest MJD)
        self.swapped_mjds = [] # timed MJDs whose selected archive changed, picked up by the current timing (see get_next_mjds)

        # Objects
        self.db_hdl = self.source.database(logger=self.logger)
        self.archive_cache = self.source.archive_cache(db_hdl=self.db_hdl, logger=self.logger.copy())

        # Timing config
        self.timing_config = {}

    def initialize(self):
        """Initialize the timing pipeline."""

        # Print git version
        self.logger.success(f"CHAMPSS Timing Pipeline ({utils.get_version_hash()})")

        # Initialize DB (TOAs of timed files are missing until they are regenerated when rebuilding after a timing source update)
        self.db_hdl.initialize(check_timing_info=self.update_notes is None)

        # Initialize archive_cache
        self.archive_cache.initialize()

        # Clear logger cache
        self.logger.clear_log_cache()
        
        # Load config
        self.timing_config = config(
            path=self.source.paths.config, 
            logger=self.logger.copy(), 
            db_hdl=self.db_hdl
        ).to_dict()

        # Record the template (if not recorded yet) and make sure it did not change since (the TOAs were made with it)
        self.check_template()

        # Get psr id
        self.psr_id = self.source.psr
        
        # Check number of data archives
        if len(self.archives) < 2:
            raise ValueError("No enough data archives to perform timing (at least 2 needed)")

        # Sort data archives by MJD key
        self.archives = {k: v for k, v in sorted(self.archives.items(), key=lambda item: item[0])}
        # self.archives = dict(sorted(self.archives.items()))

        # ignore archive that has mjds earlier than self.timing_config["ignore_mjds"]["earlier_than"]
        for mjd in list(self.archives.keys()):
            if mjd < self.timing_config["ignore_mjds"]["earlier_than"]:
                self.logger.debug(f"Archive mjd:{mjd} is ignored due to the earlier_than setting in the config file. ")
                del self.archives[mjd]
            if mjd > self.timing_config["ignore_mjds"]["later_than"]:
                self.logger.debug(f"Archive mjd:{mjd} is ignored due to the later_than setting in the config file. ")
                del self.archives[mjd]

        # Get first and last MJD
        self.info_ars_mjds = list(self.archives.keys())
        self.info_ars_paths = list(self.archives.values())
        self.info_first_mjd = list(self.archives.keys())[0]
        self.info_last_mjd = list(self.archives.keys())[-1]
            
        # Check folder exists
        if not os.path.isdir(self.source.psrdir):
            raise FileNotFoundError(f"Directory {self.source.psrdir} not found for pulsar directory")

        # Check model and template exist
        if not os.path.isfile(self.source.paths.template):
            raise FileNotFoundError(f"File {self.source.paths.template} not found for pulse template")
        if not os.path.isfile(self.source.paths.parfile):
            raise FileNotFoundError(f"File {self.source.paths.parfile} not found for timing model")

        # Remove non-existent data archives
        archives_ = {}
        for mjd in self.archives:
            for this_archive_info in self.archives[mjd]:
                # Skip non-existent files
                if not os.path.isfile(this_archive_info["path"]):
                    self.logger.warning(f"File {this_archive_info['path']} not found for data archive. Skipping.")
                    continue
                # Add existing file to the new dictionary
                if mjd not in archives_:
                    archives_[mjd] = []
                archives_[mjd].append(this_archive_info)
        self.archives = archives_

    def run(self):
        """Run the timing pipeline."""

        # Record the initial parfile from the copy on disk if not recorded yet 
        # ^ for backward compatibility from previous pipeline versions (writing the initial parfile to database was not introduced until pipeline v3)
        # ^ record_initial_parfile_if_not_recorded only records the initial parfile if it is not yet in the database
        initial_parfile_path_v2 = os.path.join(self.source.paths.parfile_bakdir, "initial_parfile.bak")
        if os.path.isfile(initial_parfile_path_v2):
            self.record_initial_parfile_if_not_recorded(initial_parfile_path_v2)

        # Preprocess all untimed archives and extract TOAs before timing
        self.preprocess()

        n_timed = 0
        while True:
            timing_res = self.timing()
            if timing_res["status"] != "success":
                if timing_res["status"] == "error":
                    raise Exception("Timing failed. ")

                # if n_timed == 1:
                if n_timed == 0:
                    # plot(db_hdl=self.db_hdl).diagnostic(savefig=self.source.paths.diagnostic_plot)
                    self.logger.success(f"No additional file for timing. ")
                    break

                # Remove existing diagnostic plot, then will be created again below
                if os.path.isfile(self.source.paths.diagnostic_plot):
                    os.remove(self.source.paths.diagnostic_plot)

                break
            n_timed += 1

        # The update notes are attached to the first timing info after an update or merge
        # ^ if they are still here, no timing was rerun and the update or merge is not recorded in the timing history
        if self.update_notes is not None: # (i.e., if the update notes was inserted to a timing info entry, it should be reset to None after that)
            self.logger.warning(f"No timing was rerun, so the {self.update_notes['kind']} ({self.update_remark}) is not recorded in the timing history. ")

        # If no diagnostic plot, create one
        if not os.path.isfile(self.source.paths.diagnostic_plot):
            # Update model for cached archives
            self.logger.debug(f"Updating model for all cached archives")
            self.archive_cache.update_model_internal(jumps=self.toa_jumps, n_pools=self.n_pools)

            # Create diagnostic plot
            self.logger.info(f"Creating diagnostic plot")
            plot(db_hdl=self.db_hdl).diagnostic(savefig=self.source.paths.diagnostic_plot)

            # Create diagnostics for sidereal day aliasing
            if self.run_dealiasing:
                dealias(
                    psr_dir=self.source.psrdir, 
                    db_hdl=self.db_hdl, 
                    archive_files=self.archives, 
                    jumps=self.toa_jumps, 
                    potential_fit_params=self.timing_config["settings"]["fit_params"],
                    n_subints=self.timing_config["dealiasing"]["n_subints"], 
                    min_snr_per_subint=self.timing_config["dealiasing"]["min_snr_per_subint"], 
                    max_n_files=self.timing_config["dealiasing"]["max_n_files"], 
                    n_bins=self.timing_config["dealiasing"]["n_bins"], 
                    n_freqs=self.timing_config["dealiasing"]["n_freqs"], 
                    recent_threshold=self.timing_config["dealiasing"]["recent_threshold"], 
                    workspace=self.workspace_root, 
                    cleanup=self.workspace_cleanup, 
                    n_pools=self.n_pools, 
                    logger=self.logger.copy()
                ).run()

            # Run checker
            if self.run_checkers:
                checker(
                    psr_dir=self.source.psrdir, 
                    db_hdl=self.db_hdl, 
                    psr_id=self.psr_id, 
                    logger=self.logger.copy()
                ).check(save=True)

            # End of the script
            self.logger.success("Script finished. ")
                
            # Save log
            self.logger.info(f"Saving log to {self.source.paths.log}")
            self.logger.save_log(self.source.paths.log)

        return {"n_timed": n_timed}

    def preprocess(self):
        """
        Preprocess the untimed archives by dedispersing and generating TOAs.

        This method will:
        1. Identify untimed archives.
        2. Create an initial parfile if it does not exist.
        3. Run the preprocessing pipeline.
        4. Save the resulting TOAs to the timing database.
        """

        # Get all archives that do not have any toas in the database
        ar_list_untimed = self.get_untimed_archives(self.select_archives(list(self.archives.values())))
        if len(ar_list_untimed) == 0:
            self.logger.debug("No untimed archive to preprocess. ")
            return

        # Record initial parfile
        # ^ for new pulsar, no database entry -> record the parfile in place (i.e., pulsar.par)
        # ^ for existing pulsar, the initial parfile is already in database, so nothing will happen
        self.record_initial_parfile_if_not_recorded(self.source.paths.parfile)

        self.logger.success(f"Starting preprocessing for {len(ar_list_untimed)} archives. ")
        with preprocessing(
            ars = ar_list_untimed,
            std = self.source.paths.template,
            par_initial = self.export_initial_parfile(),
            archive_cache = self.archive_cache,
            n_pools = self.n_pools,
            filters = self.timing_config["settings"]["use_filters"],
            workspace_cleanup = self.workspace_cleanup,
            logger = self.logger.copy(),
            workspace_root = self.workspace_root
        ) as prep:
            timfiles = prep.run()

            # Save TOAs to timing database
            self.logger.debug(f"Committing TOAs -> database")
            for i, timfile in enumerate(timfiles):
                # If the processing went through
                if timfile is not None:
                    if(self.commit_toas(timfile, ar_list_untimed, commit=False) == 0):
                        # There's no TOAs was committed, but the processing went through without error
                        # It's probably the file was corrupted or contained no valid TOAs.
                        # We create a placeholder TOA entry to avoid the pipeline to retry the processing in the next iteration. 
                        self.logger.warning(f"No TOA created from {ar_list_untimed[i]['path']}. Placeholder with INVALID_TOA remark has created. ", layer=1)
                        self.commit_toas_placeholder(ar_list_untimed[i]["path"], commit=False)
                else:
                    # If no TOAs was created, the processing is likely failed in on the midway. 
                    # We just retry it in the next run.
                    self.logger.warning(f"Preprocessing failed for {ar_list_untimed[i]['path']}. It will be retried in the next run. ")

            # Commit added TOAs
            self.db_hdl.commit()

        n_failed = sum(timfile is None for timfile in timfiles)
        self.logger.success(f"Preprocessed {len(ar_list_untimed)} archives ({len(ar_list_untimed) - n_failed} succeeded, {n_failed} failed). ")
    
    def timing(self):
        """Main loop for timing analysis."""

        self.logger.level_up()
        self.logger.debug("Starting timing... ")
        # Get last timing info
        last_timing_info = self.db_hdl.get_last_timing_info()

        # Check if last timing info exists
        mjds = []
        archives = []
        if last_timing_info["timestamp"] == 0:
            # Start timing from scratch
            self.logger.info("No timing info found, starting from scratch. ")
            
            # Get the number of initial TOAs to start with
            n_initial_toas = self.timing_config["settings"]["n_initial_toas"]
            if not isinstance(n_initial_toas, int) or n_initial_toas < 2:
                self.logger.error(f"Invalid n_initial_toas ({n_initial_toas}) in the config file. It must be an integer >= 2. ")
                return {"status": "error"}

            # Select the initial set of archives
            self.logger.info(f"Starting timing with the first {n_initial_toas} observations. ")
            mjds = list(self.archives.keys())[0:n_initial_toas]
            archives = [self.archives[mjd] for mjd in mjds]

            # Set flags for backfill (i.e., initial timing should never be considered as backfill)
            self.added_mjds, self.is_backfill = list(mjds), False

            # Start with a simple model
            fit_params = ["F0"]
            potential_fit_params = []

            # Get the initial parfile (recorded in preprocess before any TOA is created, so it should always exist here)
            initial_parfile = self.db_hdl.get_initial_parfile()
            if initial_parfile is None:
                raise Exception(f"Initial parfile is not recorded in the database. Please run `python champss_timing update --psr {self.source.psr} --parfile <parfile>` to set it (all observations will be refolded with it). ")

            # Warn if the current timing model differs from the initial parfile (the one used to fold the observations)
            # Timing starts from the current timing model anyway, but the archives are not refolded with it
            if initial_parfile["text"] != load_parfile(self.source.paths.parfile)["text"]:
                self.logger.warning(f"The current timing model ({self.source.paths.parfile}) differs from the initial parfile recorded in the database. Timing will start from the current timing model, but the observations were folded with the initial parfile. If the timing model has changed significantly (e.g., F0 or DM), consider running `python champss_timing update --psr {self.source.psr} --parfile {self.source.paths.parfile}` to refold all observations with it. ")
        else:
            # Continue timing from the last known state
            self.logger.info(f"Last timing info found: ")
            self.logger.data("Timestamp", last_timing_info["timestamp"])
            self.logger.data("n_obs", len(last_timing_info["files"]))
            self.logger.data("obs_mjds", last_timing_info["obs_mjds"])
            self.logger.data("unfreeze_params", last_timing_info["unfreeze_params"])
            self.logger.data("chi2", last_timing_info["chi2"])
            self.logger.data("chi2_reduced", last_timing_info["chi2_reduced"])

            # Find MJDs timed so far
            timed_mjds = []
            for mjd in last_timing_info["obs_mjds"]:
                if mjd not in self.archives:
                    self.logger.warning(f"MJD {mjd} was fitted in the last iteration but is no longer in the timing source. Skipping it.")
                    continue # skipping mjds no longer in the timing source (e.g., ignored by the config or missing files)
                timed_mjds.append(mjd)
            
            # Sanity check if there's any timed MJDs left for this new iteration
            if len(timed_mjds) == 0:
                self.logger.error(f"None of the MJDs in the last timing info is in the timing source. Restart timing from scratch (e.g., `python champss_timing truncate --psr {self.source.psr}`). ")
                return {"status": "error"}

            # Get new MJDs to add in this timing iteration, either *new* TOAs or backfilled ones
            self.added_mjds = self.get_next_mjds(last_timing_info, timed_mjds)
            if len(self.added_mjds) == 0:
                return {"status": "no_files"}

            # Check if this is a backfill timing
            # (a backfill timing does not move the latest MJD forward)
            self.is_backfill = max(self.added_mjds) <= max(timed_mjds)
            self.logger.info(f"Adding MJD(s) {self.added_mjds}" + (" (backfill)" if self.is_backfill else ""))

            # Time all MJDs timed so far plus the added ones
            mjds = sorted(set(timed_mjds) | set(self.added_mjds)) # i.e., all MJDs that have been or will be timed in this iteration, sorted in ascending order
            archives = [self.archives[mjd] for mjd in mjds]

            # Get the parameters to fit as well as what could be fitted based on the timing baseline
            fit_params, potential_fit_params = self.get_fit_parameters(last_timing_info, n_days_to_fit=max(mjds) - min(mjds))

            # Check if there are any fit parameters to work with
            if len(fit_params) == 0:
                self.logger.error(f"No enough data to fit. ")
                return {"status": "error"} 

            # Check if the parfile in place (pulsar.par) was changed since the last timing (e.g., replaced by `merge --force` or edited manually)
            parfile_written_md5 = last_timing_info["notes"].get("written_parfile_md5") # not recorded by earlier versions
            parfile_in_place_md5 = utils.get_md5sum(self.source.paths.parfile)
            if parfile_written_md5 is not None and parfile_in_place_md5 != parfile_written_md5:
                if self.update_notes is None: # i.e., if the update is not expected (update and merge pass their own update notes)
                    self.logger.warning("The parfile in place is different from the parfile written by the last timing.")
                    self.logger.warning("This update or merge is not described in the update notes. Assuming this is a force merge.")

                    # Set flag and payload for force update
                    template_md5 = utils.get_md5sum(self.source.paths.template)
                    self.update_remark = "TIMING_MODEL_FORCE_MERGED"
                    self.update_notes = generate_update_notes(
                        kind="merge_forced",
                        backup=None, # no backup is taken for a force merge
                        timing_model_md5=(parfile_written_md5, parfile_in_place_md5),
                        template_md5=(template_md5, template_md5), # the template is not changed by a merge
                        details={
                            "source": self.source.paths.parfile,
                            "from_mjd": min(self.added_mjds),
                            "n_removed_timing_info": 0
                        }
                    )


        # Select the archives to process
        ar_list = self.select_archives(archives)

        # # Check if mcmc report is needed
        # mcmc_report = None # None = not generate the report
        # if os.path.isfile(self.path_mcmc_report):
        #     # Get last mcmc report modified date
        #     mcmc_report_mtime = os.path.getmtime(self.path_mcmc_report)

        #     # Re-generate the report every 30 days after the first report been generated
        #     if time.time() - mcmc_report_mtime > 30 * 24 * 60 * 60:
        #         mcmc_report = self.path_mcmc_report
        # else:
        #     # Generate the first report once there are more than 3 fit params
        #     if len(fit_params) >= 3:
        #         mcmc_report = self.path_mcmc_report
                

        # Run timing
        try:
            # Skip archives without TOAs (i.e., failed in preprocessing)
            # ^ they will be retried in the next run until they are marked as corrupted in masterdb
            ar_list_untimed = self.get_untimed_archives(ar_list)

            if len(ar_list_untimed) > 0:
                self.logger.warning("The following archives will be skipped due to missing TOAs:")
                for ar_info in ar_list_untimed:
                    self.logger.warning(f"Skipping {ar_info['path']} ", layer=1)
                    ar_list.remove(ar_info)
                self.logger.warning("(These archives will be retried in the next run until they are marked as corrupted in masterdb.)", layer=1)

            self.logger.info(f"Timing module input parameters: ")
            self.logger.data(f"Number of input files: {len(ar_list)}")
            self.logger.data(f"Fit params: {fit_params}")
            self.logger.data(f"Potential Fit params: {potential_fit_params}")
            self.logger.data(f"MJD range: {min(mjds)} - {max(mjds)}")
            self.logger.data(f"Number of Observations: {len(mjds)} ({len(ar_list_untimed)} skipped)")
            self.logger.data(f"Input timing model: {self.source.paths.parfile}")

            self.logger.success("======== Running timing modules ========")
            self.logger.level_up()
            with timing(
                par = self.source.paths.parfile,
                par_initial = self.export_initial_parfile(),
                std = self.source.paths.template,
                jumps = self.toa_jumps,
                output_dir = self.source.psrdir,
                n_pools = self.n_pools, 
                reset_params = self.timing_config["settings"]["reset_params"],
                workspace_cleanup = self.workspace_cleanup, 
                logger = self.logger.copy(),
                workspace_root = self.workspace_root
            ) as tim:
                # Processing initialize workspace
                self.logger.debug(f" > Initializing modules")
                tim.initialize()
                
                # Apply quality check threshold
                self.logger.debug(f" > Applying quality check thresholds")
                ar_list_filtered = self.archive_cache.filter_archives_by_quality_checks(ar_list, checks=self.timing_config["settings"]["use_quality_checks"])

                # Check if the same set of files are already timed in the last timing info
                run_fit = True
                for ar in ar_list_filtered["good"]:
                    if utils.get_archive_id(ar["path"]) not in last_timing_info["files"]:
                        break
                else:
                    self.logger.info(f"The same set of files have been timed in the last timing info. Skip fitting and just update the database with the timing info from PINT. ")
                    run_fit = False

                # Sanity check for number of good files after quality check
                if len(ar_list_filtered["good"]) < 1:
                    self.logger.error(f"No good file after quality check. Timing failed. Please make sure the first observation is of good quality to get the timing started. ")
                    return {"status": "error"}
                elif len(ar_list_filtered["good"]) < 2:
                    run_fit = False
                    self.logger.warning(f"Skip fitting since only one good file after quality check. ")

                # Create new timfile from database and overwrite the one in the workspace
                self.logger.debug(f" > Creating timfile")
                open(f"{tim.workspace}/pulsar.tim", "w").write(
                    self.db_hdl.create_timfile(ar_list=ar_list_filtered["good"])
                )

                # Run timing from PINT
                self.logger.debug(f" > Timing TOAs")
                # tim.time(fit_params=fit_params, potential_params=potential_fit_params, mcmc_report=mcmc_report)
                tim.time(fit_params=fit_params, potential_params=potential_fit_params, run_fit=run_fit)
                # tim.time(fit_params=fit_params)
                
                # Insert timing info
                self.logger.debug(f"Saving timing info to database")
                self.commit_timing_info(ar_list_filtered, mjds, tim.pint, tim.par_output)

                # Write new timing model (every fitted timing model is recorded in the timing info in database)
                self.logger.debug(f" Writing new timing model > {self.source.paths.parfile}")
                shutil.copy(tim.par_output, self.source.paths.parfile)

                # Finishing and print summary
                self.logger.success(f"Timing module finished")
                self.logger.debug(tim.pint.f.get_summary(), layer=1)

                
            self.logger.level_down()
            self.logger.success("======== Timing completed ========")
        except Exception as e:
            self.logger.error(f"Timing failed for {self.source.psrdir}. Please refer to the traceback below. ")
            self.logger.error(traceback.format_exc())
            return {"status": "error"}

        # Finish
        self.logger.success("Timing completed. ")
        self.logger.level_down()

        return {"status": "success"}


    ##################################################
    # Database shortcuts
    ##################################################
    
    def get_untimed_archives(self, ar_list):
        """
        Get a list of archive files whose TOAs not exist in the database
        """

        untimed_archives = []

        for ar_info in ar_list:
            if not self.db_hdl.check_toa_exists(utils.get_archive_id(ar_info["path"])):
                untimed_archives.append(ar_info)

        return untimed_archives

    def check_template(self):
        """
        Record the template in the database if no template is recorded yet. Otherwise, make sure the template in place is the recorded one.
        """

        # Load the template in place
        template_info = load_template(self.source.paths.template)

        # Record the template if not recorded yet
        recorded_template = self.db_hdl.get_all_config().get("__template", {})
        if "md5" not in recorded_template:
            self.db_hdl.insert_config({"__template": template_info})
            self.logger.debug(f"Recorded the template in database ({self.source.paths.template})")
            return

        # Make sure the template did not change since it was recorded
        if recorded_template["md5"] != template_info["md5"]:
            self.logger.error(f"The template ({self.source.paths.template}) differs from the one recorded in the database. The existing TOAs were made with the recorded template. ")
            self.logger.error(f"If it was replaced on purpose, run the update tool (`python champss_timing update --psr {self.source.psr}`) to reprocess all archives with it. ", layer=1)
            raise Exception("Template changed since it was recorded in the database. ")

    def record_initial_parfile_if_not_recorded(self, parfile):
        """
        Record a parfile as the initial parfile (i.e., the parfile used to dedisperse the archives) in the database ONLY IF NO INITIAL PARFILE IS RECORDED YET.

        Parameters
        ----------
        parfile : str
            Path to the parfile to record (must exist).
        """

        # Check if the initial parfile is already recorded in the database
        if self.db_hdl.get_initial_parfile() is not None:
            return

        # Record the initial parfile in the database
        self.db_hdl.set_initial_parfile(load_parfile(parfile))
        self.logger.debug(f"Recorded the initial parfile in database ({parfile})")

    def export_initial_parfile(self):
        """
        Write the initial parfile recorded in the database to a temporary file in the workspace (preprocessing and timing modules take a file path).

        Returns
        -------
        path : str
            Path to the temporary initial parfile (removed in cleanup).
        """

        initial_parfile = self.db_hdl.get_initial_parfile()
        if initial_parfile is None:
            raise Exception("Initial parfile is not recorded in the database. ")

        if self.parfile_initial_tmp is None:
            os.makedirs(self.workspace_root, exist_ok=True)
            self.parfile_initial_tmp = f"{self.workspace_root}/{utils.get_time_string()}__{utils.get_rand_string()}__initial.par"

        write_parfile(initial_parfile["text"], self.parfile_initial_tmp)
        return self.parfile_initial_tmp

    def commit_timing_info(self, ar_list_filtered, mjds, pint, parfile_output):
        """
        Insert timing information into the database.

        Parameters
        ----------
        ar_list_filtered : list
            List of filtered archives.
        mjds : array-like
            Array of Modified Julian Dates corresponding to the TOAs.
        pint : object
            PINT timing object containing the fit results and residuals.
        parfile_output : str
            Path to the output parfile that will be written to pulsar.par (its md5 is recorded to detect changes to pulsar.par before the next timing).
        """

        # Get PINT objects
        pint_f = pint.f
        pint_t_mask = pint.t_mask
        pint_f_remarks = pint.f_remarks
        pint_postfit_resids = pint.postfit_resids
        pint_mjds = pint.t.get_mjds().value
        unfreezed_params = pint.get_unfreezed_params()
        correlation_matrix = pint.correlation_matrix

        # Get postfit parameters
        fitted_params = pint_f.get_params_dict("all", "quantity")

        # Get postfit good residuals
        residuals = pint_postfit_resids.time_resids[pint_t_mask].to(u.us).value
        residuals_err = pint_postfit_resids.get_data_error(scaled=True)[pint_t_mask].to(u.us).value
        residual_mjds = pint_mjds[pint_t_mask]

        # Get postfit bad residuals
        bad_residuals = pint_postfit_resids.time_resids[~pint_t_mask].to(u.us).value
        bad_residuals_err = pint_postfit_resids.get_data_error(scaled=True)[~pint_t_mask].to(u.us).value
        bad_residual_mjds = pint_mjds[~pint_t_mask]
        
        # Prepare timing info for JSON dump
        fitted_params_dict = {}
        for key in fitted_params:
            try:
                fitted_params_dict[key] = float(fitted_params[key].value)
            except:
                fitted_params_dict[key] = str(fitted_params[key].value)
        residuals_list = [float(this_resid) for this_resid in residuals]
        residuals_err_list = [float(this_resid_err) for this_resid_err in residuals_err]
        residual_mjds_list = [float(this_mjd) for this_mjd in residual_mjds]
        bad_residuals_list = [float(this_resid) for this_resid in bad_residuals]
        bad_residuals_err_list = [float(this_resid_err) for this_resid_err in bad_residuals_err]
        bad_toa_mjds_list = [float(this_mjd) for this_mjd in bad_residual_mjds]

        # Get archive ids
        archive_ids = []
        for ar_info in ( ar_list_filtered["good"] + ar_list_filtered["bad"] ): # include both good and bad files
            archive_ids.append(utils.get_archive_id(ar_info["path"]))

        # Get chi2 and reduced chi2
        chi2 = fitted_params["CHI2"].value
        chi2_reduced = fitted_params["CHI2R"].value

        # Prepare the payload for notes
        notes = {
            "fitted_parfile": load_parfile(parfile_output)["text"], # using the same parfile text as written to pulsar.par (in pipeline v2, they were different and the one written to db was pint_f.model.as_parfile(), i.e., format="pint" instead of "tempo2")
            "fitted_summary": pint_f.get_summary(),
            "fitted_mjds": residual_mjds_list,
            "correlation_matrix": correlation_matrix,
            "bad_toa_mjds": bad_toa_mjds_list,
            "bad_toa_residuals": {"val": bad_residuals_list, "err": bad_residuals_err_list},
            "bad_files": [utils.get_archive_id(ar_info["path"]) for ar_info in ar_list_filtered["bad"]],
            "remark": list(pint_f_remarks),
            "written_parfile_md5": utils.get_md5sum(parfile_output),
            "added_mjds": list(self.added_mjds), # MJDs added by this timing (see get_next_mjds)
            "swapped_mjds": list(self.swapped_mjds) # timed MJDs whose newer archive is used from this timing on (see get_next_mjds)
        }

        # Tag backfill timings
        if self.is_backfill:
            notes["remark"].append("BACKFILL")

        # Attach update notes to the first timing info after a timing source update (or a timing model merge)
        if self.update_notes is not None:
            notes["remark"].append(self.update_remark)
            notes["update"] = self.update_notes
            self.update_notes = None

        # Insert timing info
        self.db_hdl.insert_timing_info(
            files = archive_ids,
            obs_mjds = mjds,
            unfreeze_params = unfreezed_params,
            residuals = {"val": residuals_list, "err": residuals_err_list},
            chi2 = chi2,
            chi2_reduced = chi2_reduced,
            fitted_params = fitted_params_dict,
            notes = notes
        )
    
    def commit_toas(self, timfile, ar_list, commit=True):
        """
        Insert TOAs from a .tim file into the database.

        Parameters
        ----------
        timfile : str
            Content of the .tim file as a string.
        ar_list : list
            List of archive information.
        commit : bool, optional
            Whether to commit the inserted TOAs to the database immediately (default is True).

        Returns
        -------
        n_inserted : int
            Number of TOAs successfully inserted into the database.
        """

        n_inserted = 0

        # Parse all TOAs first, so that nothing is written to the database if the .tim file is unexpected
        toas = []
        for this_toa in timfile.split("\n"):
            if "FORMAT 1" in this_toa or len(this_toa.strip()) == 0:
                continue

            splitted = []
            for this_param in this_toa.split(" "):
                if len(this_param.strip()) > 0:
                    splitted.append(this_param)
                    
            if(len(splitted) != 5):
                raise Exception(f"Unexpected .tim file format: {this_toa}")

            toas.append((this_toa, splitted))

        # Sanity check: one TOA per archive (i.e., by the design of the pipeline)
        n_toas_by_archive = {}
        for _, splitted in toas:
            archive_id = utils.get_archive_id(splitted[0])
            n_toas_by_archive[archive_id] = n_toas_by_archive.get(archive_id, 0) + 1
        for archive_id, n_toas in n_toas_by_archive.items():
            if n_toas > 1:
                raise Exception(f"Archive {archive_id} produced {n_toas} TOAs; only one TOA per archive is supported. ")

        for this_toa, splitted in toas:
            ar_info = {}
            for ar_info_ in ar_list:
                if utils.get_archive_id(ar_info_["path"]) == utils.get_archive_id(splitted[0]):
                    ar_info = ar_info_
                    break
            
            if ar_info == {}:
                raise Exception(f"Archive {splitted[0]} not found in the archive list (unknown TOA). ")
            
            self.logger.debug(f"[TOA] filename={utils.get_archive_id(splitted[0])}, freq={splitted[1]}, toa={splitted[2]}, toa_err={splitted[3]}, telescope={splitted[4]}, label={ar_info['label']}", layer=1)

            # Make sure the error is non-zero (PINT complains if toa_err is zero)
            if float(splitted[3]) == 0:
                self.logger.warning(f"Skipping TOA with zero error: {this_toa}", layer=1)
                continue

            self.db_hdl.insert_toa(
                filename = utils.get_archive_id(splitted[0]), # set only the filename as the index, otherwise the ws id will be different...
                freq = splitted[1], 
                toa = splitted[2], 
                toa_err = splitted[3], 
                telescope = splitted[4], 
                raw_tim = this_toa, 
                notes = {
                    "label": ar_info["label"], 
                    "rcvr": ar_info["rcvr"]
                }, 
                commit=commit
            )

            n_inserted += 1

        return n_inserted
        
    def commit_toas_placeholder(self, archive, commit=True):
        """
        Insert an invalid TOA record for the given archive into the database.

        Parameters
        ----------
        archive : str
            Path to the archive file.

        commit : bool, optional
            Whether to commit the inserted TOA to the database immediately (default is True).
        """

        self.db_hdl.insert_toa(
            filename = utils.get_archive_id(archive), # set only the filename as the index, otherwise the ws id will be different...
            freq = 0, 
            toa = 0, 
            toa_err = 0, 
            telescope = "", 
            raw_tim = "", 
            notes = {"remark": "INVALID_TOA"},
            commit=commit
        )


    ##################################################
    # Utility functions
    ##################################################

    def select_archives(self, archives):
        """
        Select archives based on the timing mode (see timing_mode in __init__).

        Parameters
        ----------
        archives : list
            List of archive information of each MJD (i.e., values of self.archives).

        Returns
        -------
        ar_list : list
            List of selected archives.

        """

        ar_list = []
        if self.timing_mode == "opd":
            # In "One-Per-Day" ("OPD") mode, we select only the first archive of each MJD by assuming that the backends
            # are listed in order of priority, so the first one is the one we want to use.
            # TODO: This introduces a potential problem that, if the higher priority data was corrupted, the pipeline will
            #       still keep retrying on the same file without falling back to lower priority ones. A fallback mechanism 
            #       might be needed to handle such cases.
            for ar_info in archives:
                ar_list.append(ar_info[0])
        elif self.timing_mode == "mpd":
            for ar_info in archives:
                ar_list += ar_info
        else:
            raise ValueError("Invalid timing mode. ")

        return ar_list

    def get_next_mjds(self, last_timing_info, timed_mjds):
        """
        Get the MJDs to add in the next timing.

        One MJD is added at a time. A "pending" MJD (i.e., an MJD with a valid TOA that is not timed yet) is either:
        a. a new observation: after the latest timed MJD (the "usual" case, where new TOAs are added in order)
        b. a "backfilled" observation: not after the latest timed MJD, i.e., within the range of the timed MJDs or before the first
           one (e.g., data that arrived late, or an archive that failed before and was fixed)

        If we have an MJD that has been timed, but the selected archive changed, we simply "swap" their archives without
        adding a new backfill timing. The swapped MJDs are recorded in notes["swapped_mjds"] of that timing. A real example 
        to illustrate why we need this mechanism: in "opd" mode, CHIME/Pulsar data of a day arriving after the CHAMPSS data 
        of that day was timed, while the former has a higher priority, should not trigger a new backfill timing on its own.

        The order is:
        1. If a new observation is pending, the backfilled MJDs are added first, the one closest to the center (i.e., mean) of the
           timed MJDs first, so that the timing model is extended from the best-constrained regime.
        2. Then the new observations, in order from earliest to latest.

        The way the order is designed ensures:
        1. Backfilled MJDs are added in a way that minimally disrupts the existing timing model.
        2. New observations are always added last, so the pipeline run that adds a new observation always ends with a regular (non-BACKFILL) 
           timing that includes all TOAs, so that the rest of the pipeline can be built based on a simple assumption of the latest timing being regular.
        3. Truncate, update and merge only remove the latest timings, and the removed regular timing (if any) always has a TOA after the
           latest remaining MJD, so the rerun adds the backfilled MJDs and then re-adds it.

        If only backfilled MJDs are pending, nothing is added. They will be deferred to the next run with a new observation.

        The idea here is: 
        1. Always considering backfill as an edge case that the pipeline fixes missing data on its own. 
        2. We should try to keep these backfill timing as transparent and minimally disruptive as possible to other modules.
        

        Parameters
        ----------
        last_timing_info : dict
            The last timing info (the latest timing).
        timed_mjds : list
            MJDs of the last timing info that are still in the timing source.

        Returns
        -------
        mjds : list
            MJDs to add (a single MJD, or empty if nothing is pending).
        """

        timed_files = set(last_timing_info["files"])

        # Check if an MJD has a valid TOA that is not timed yet
        def has_new_toa(mjd):
            for ar_info in self.select_archives([self.archives[mjd]]):
                archive_id = utils.get_archive_id(ar_info["path"])

                # Check if the archive has already been timed
                if archive_id in timed_files:
                    continue

                # Check if the archive has any TOAs in the database
                # (no TOA probably means the file was failed during preprocessing)
                if not self.db_hdl.check_toa_exists(archive_id):
                    continue

                # Check if the archive has any valid TOAs
                if self.db_hdl.db_check_valid_toa(ar_info["path"]):
                    return True
                
            return False

        # Get "pending" MJDs (TOAs that hasn't been timed yet and can be added in this new iteration)
        pending_swap = []
        pending_backfill = []
        pending_new = []
        latest_mjd = max(timed_mjds)
        for mjd in self.archives: # sorted by MJD
            if has_new_toa(mjd):
                # pending.append(mjd)
                if mjd in timed_mjds:
                    pending_swap.append(mjd) # timed already, but its selected archive changed (e.g., a higher-priority backend arrived later)
                elif mjd <= latest_mjd:
                    pending_backfill.append(mjd)
                else:
                    pending_new.append(mjd)

        # Swapped archives are not added on their own, but simply replace the toa from the previously selected archive by the next timing
        self.swapped_mjds = pending_swap
        if len(pending_swap) > 0:
            self.logger.info(f"A newer replacement for the previously selected archives will be used for {len(pending_swap)} timed MJD(s) ({pending_swap}). ")

            # If nothing else is pending, let the user know how to use the newer replacement archive(s) now
            if len(pending_new) == 0 and len(pending_backfill) == 0:
                self.logger.info(
                    f"To use the newer replacement archive(s) now, run `python champss_timing truncate --psr {self.source.psr} -n 1` "
                    f"(i.e., removes the latest timing at MJD {last_timing_info['mjd']}) and rerun the pipeline. "
                )

        if len(pending_backfill) == 0 and len(pending_new) == 0:
            return []

        # If only backfilled TOAs are pending, defer them to the next new observation
        if len(pending_new) == 0:
            self.logger.info(
                f"{len(pending_backfill)} late observation(s) pending (MJD {pending_backfill}). "
                f"They will be timed with the next new observation (after MJD {latest_mjd}). "
                f"To time them now, run `python champss_timing truncate --psr {self.source.psr} -n 1` "
                f"(i.e., removes the latest timing at MJD {last_timing_info['mjd']}) and rerun the pipeline. "
            )
            return []

        # If a late observation is pending, add them before the next new observation
        if len(pending_backfill) > 0:
            # Compute center mjd
            center = sum(timed_mjds) / len(timed_mjds)

            # Find the backfilled MJD closest to the center
            closest_mjd = pending_backfill[0] # pending_backfill is sorted and only a strictly closer MJD replaces the current one, so ties go to the earlier MJD
            for mjd in pending_backfill[1:]:
                # Set the closest MJD if this one is closer to the center than the current closest
                if abs(mjd - center) < abs(closest_mjd - center):
                    closest_mjd = mjd

            return [closest_mjd]

        # Finally, add the next new observation
        return [pending_new[0]] # i.e., the earliest one after the latest timed MJD

    def get_fit_parameters(self, last_timing_info, n_days_to_fit):
        """
        Get the fit parameters based on the last timing information and the number of days to fit.
        
        Parameters
        ----------
        last_timing_info : dict
            Dictionary containing the last timing information.
        n_days_to_fit : int
            Number of days to fit.

        Returns
        -------
        fit_params : list
            List of fit parameters.
        potential_fit_params : list
            List of potential fit parameters that could be fitted based on the timing baseline.
        """

        fit_params = list(last_timing_info["unfreeze_params"]) # create a new list (i.e., copy) so the last timing info is not modified
        potential_fit_params = []

        # Sanity check: if basic parameters are presented iin fit params
        if "F0" not in self.timing_config["settings"]["fit_params"]:
            raise Exception("F0 must be in the fit_params list in the config file. ")
        if "F1" not in self.timing_config["settings"]["fit_params"]:
            self.logger.warning("F1 is not in the fit_params list in the config file. It is recommended to include F1 in the fit_params list. ")
        if "RAJ" not in self.timing_config["settings"]["fit_params"]:
            self.logger.warning("RAJ is not in the fit_params list in the config file. It is recommended to include RAJ in the fit_params list. ")
        if "DECJ" not in self.timing_config["settings"]["fit_params"]:
            self.logger.warning("DECJ is not in the fit_params list in the config file. It is recommended to include DECJ in the fit_params list. ")

        if "F0" in self.timing_config["settings"]["fit_params"]:
            if "F0" not in fit_params:
                fit_params.append("F0")

        if "F1" in self.timing_config["settings"]["fit_params"]:
            if "F1" not in fit_params:
                if n_days_to_fit >= 7:
                    potential_fit_params.append("F1")

        if "DECJ" in self.timing_config["settings"]["fit_params"]:
            if "DECJ" not in fit_params:
                if n_days_to_fit >= 15: # DEC offset can be large for detections at CHIME
                    potential_fit_params.append("DECJ")
        
        if "RAJ" in self.timing_config["settings"]["fit_params"]:
            if "RAJ" not in fit_params:
                if n_days_to_fit >= 30:
                    potential_fit_params.append("RAJ")

        if "PX" in self.timing_config["settings"]["fit_params"]:
            if "PX" not in fit_params:
                if n_days_to_fit >= 300:
                    potential_fit_params.append("PX")

        if "F2" in self.timing_config["settings"]["fit_params"]:
            if "F2" not in fit_params and "F1" in fit_params:
                if n_days_to_fit >= 90:
                    potential_fit_params.append("F2")

        if "F3" in self.timing_config["settings"]["fit_params"]:
            if "F3" not in fit_params and "F2" in fit_params and "F1" in fit_params:
                if n_days_to_fit >= 120:
                    potential_fit_params.append("F3")

        if "F4" in self.timing_config["settings"]["fit_params"]:
            if "F4" not in fit_params and "F3" in fit_params and "F2" in fit_params and "F1" in fit_params:
                if n_days_to_fit >= 150:
                    potential_fit_params.append("F4")

        if "F5" in self.timing_config["settings"]["fit_params"]:
            if "F5" not in fit_params and "F4" in fit_params and "F3" in fit_params and "F2" in fit_params and "F1" in fit_params:
                if n_days_to_fit >= 180:
                    potential_fit_params.append("F5")

        if "PMDEC" in self.timing_config["settings"]["fit_params"]:
            if "PMDEC" not in fit_params:
                if n_days_to_fit >= 700:
                    potential_fit_params.append("PMDEC")

        if "PMRA" in self.timing_config["settings"]["fit_params"]:
            if "PMRA" not in fit_params:
                if n_days_to_fit >= 800:
                    potential_fit_params.append("PMRA")

        # Glitch parameters
        for this_p in self.timing_config["settings"]["fit_params"]:
            if this_p not in fit_params:
                if n_days_to_fit >= 90: # at least 3 months of data to fit glitch robustly
                    if this_p.startswith("GLEP"):
                        potential_fit_params.append(this_p)

                    if this_p.startswith("GLF0"):
                        potential_fit_params.append(this_p)

                    if this_p.startswith("GLF1"):
                        if this_p.replace("GLF1", "GLF0") in fit_params:
                            potential_fit_params.append(this_p)

                    if this_p.startswith("GLF2"):
                        if this_p.replace("GLF2", "GLF1") in fit_params and this_p.replace("GLF2", "GLF0") in fit_params:
                            potential_fit_params.append(this_p)

        # Binary parameters
        __allowed_binary_params = ["PB", "A1", "T0", "ECC", "OM", "PBDOT", "OMDOT", "EDOT", "GAMMA"]
        for this_p in self.timing_config["settings"]["fit_params"]:
            if this_p not in fit_params:
                if n_days_to_fit >= 30: # at least 3 months of data to fit binary parameters robustly
                    if this_p in __allowed_binary_params:
                        potential_fit_params.append(this_p)

        # Remove fit parameters that are not in the config file
        for this_param in list(fit_params): # iterate over a copy since items are removed
            if this_param not in self.timing_config["settings"]["fit_params"]:
                self.logger.warning(f"Removing {this_param} from fit parameters since it is not in the config file. ")
                fit_params.remove(this_param)

        return fit_params, potential_fit_params

    def cleanup(self):
        # Close DB
        self.db_hdl.close()

        # Cleanup archive_cache
        self.archive_cache.cleanup()

    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        # Remove the temporary initial parfile
        if self.parfile_initial_tmp is not None and os.path.isfile(self.parfile_initial_tmp):
            os.remove(self.parfile_initial_tmp)

        if exc_type is not None:
            self.logger.error(f"A fetal error occurred while timing for {self.source.psrdir}. Script exited.")
            raise exc_type(exc_value).with_traceback(traceback)
        self.cleanup()
        