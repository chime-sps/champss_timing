# from .psrchive import psrchive_handler
from .filters import Filters
from ..utils.exec import exec
from ..utils.utils import utils
from ..utils.logger import logger
from ..processing.dspsr_shutils import dspsr_shutils
from ..processing.archive_shutils import archive_shutils
from ..io.archive import ArchiveReader

import os
import glob
import tqdm
import traceback
import multiprocessing
from shutil import copyfile, rmtree

def _preprocessing__prepare_worker(payload):
        """
        Prepare a worker for preprocessing an archive.

        Parameters
        ----------
        payload : tuple
            A tuple containing the following elements:
            - i : int
                Index of the archive (each archive is processed in its own workdir, {workspace}/{i}).
            - filename : str
                Path to the raw archive or filterbank file (filterbank files are folded into an archive first).
            - cached : str or None
                Path to the processed archive in the archive cache. If not None, the processing is skipped and the TOAs are extracted from it.
            - par : str
                Path to the parfile.
            - std : str
                Path to the standard profile.
            - workspace : str
                Path to the workspace directory.
            - filters : list
                List of filters to apply.
            - n_threads : int
                Number of dspsr threads to fold a filterbank file.
            - logger : logger
                Logger instance.

        Returns
        -------
        tuple
            A tuple containing:
            - workfilename : str
                Path to the processed archive (i.e., a 1D profile) in the workspace.
            - toas : str
                Extracted TOAs as a string.
            Both are None if the processing failed.
        """

        # Unpack payload
        i, filename, cached, par, std, workspace, filters, n_threads, logger = payload

        # Setup paths
        # (a workdir per archive, so that archives with the same basename do not collide)
        basename = os.path.basename(filename)
        workdir = os.path.join(workspace, str(i))
        workfilename = os.path.join(workdir, basename)
        workzapfile = workfilename + ".zapfile"

        # Check if the input file is in filterbank
        is_filterbank = False
        if filename.endswith(".fil"):
            is_filterbank = True

        try:
            # Create workdir if it doesn't exist
            os.makedirs(workdir, exist_ok=True)

            # Initialize archive_shutils
            if cached is not None:
                # Copy the processed archive from the cache
                copyfile(cached, workfilename)
                ashu = archive_shutils(workfilename)
            else:
                if is_filterbank:
                    # Fold the filterbank file into an archive
                    dspsr_shutils(n_pools=n_threads).fil2ar(
                        filename, 
                        workfilename, 
                        par
                    )

                    # Rename the output to the workfilename
                    # (dspsr adds a .ar extension, we rename it back to the workfilename)
                    os.rename(workfilename + ".ar", workfilename)
                else:
                    # Copy file to workdir
                    copyfile(filename, workfilename)

                # Initialize archive_shutils
                ashu = archive_shutils(workfilename)

                # Install initial timing model and dedisperse
                if not is_filterbank: # (filterbank data already folded with the input parfile)
                    ashu.install_parfile(par, update_dm=True)

                # Scrunch polarisation to save RAM
                ashu.scrunch(pol=True)

                # Generate zapfile for bad channels
                zapfile_clfd, bad_percentage = ArchiveReader(workfilename).get_bad_channels(output_format="clfd")
                open(workzapfile, "w").write(zapfile_clfd)

                if bad_percentage > 0.95:
                    logger.warning(f"[{workfilename}] Bad channels exceed 95% ({bad_percentage * 100}%). ")

                # Zap bad channels and run clfd
                ashu.clfd(zapfile=workzapfile)

                # Scrunch to 1d pulse profile
                ashu.scrunch(freq=True, time=True)

                # Apply filters
                if "champss" in filters:
                    Filters(
                        ar=workfilename,
                        outfile=workfilename, # overwrite the existing file
                        filters=["champss"],
                        std_profile=std,
                        n_pools=1,
                        logger=logger.copy()
                    ).run()

            # Extract TOAs
            toas = ashu.extract_toas(std=std, outfile=False)

            return workfilename, toas
        except Exception as e:
            # Report the traceback and the logs left by the failed command (the workspace may be removed afterwards)
            details = traceback.format_exc()
            for log in glob.glob(f"{workdir}/*.log") + glob.glob(f"{workdir}/*.err"): # e.g., dspsr writes its errors to *.fil2ar.err
                details += f"\n{log}:\n" + open(log).read()[-2000:]
            logger.error(f"Error processing archive {filename}: {e}")
            logger.error(details, layer=1)
            return None, None

class preprocessing():
    def __init__(self, ars, std, par_initial, archive_cache, n_pools=4, filters=[], workspace_cleanup=True, logger=logger(), workspace_root="./__champss_timing__workspace"):
        # Set parameters
        self.ars = ars # a list of input archives
        self.std = std # profile template
        self.par_initial = par_initial # initial timing model
        self.archive_cache = archive_cache
        self.n_pools = n_pools
        self.filters = filters
        self.workspace_root = workspace_root
        self.workspace_cleanup = workspace_cleanup

        # Set up workspace
        self.workspace = f"{self.workspace_root}/{utils.get_time_string()}__{utils.get_rand_string()}"
        self.par_workspace = f"{self.workspace}/pulsar.par.initial" # temporary files derived from the parfile (e.g., by pam -E) are created next to it

        # Set utility functions
        self.logger = logger # logging function
        self.utils = utils # ultilities
        self.exec_handler = exec # exec handler

        # Set flags
        self.initialized = False

    def initialize(self):
        if self.initialized:
            return

        # Sanity check: if archives exist
        for f in self.ars:
            if not os.path.exists(f["path"]):
                raise Exception(f"Archive {f['path']} does not exist")

        # Sanity check: if initial timing model and profile template exist
        for f in [self.par_initial, self.std]:
            if not os.path.exists(f):
                raise Exception(f"Initial timing model or profile template file {f} does not exist")

        # Initialize workspace
        self.logger.debug(f"Creating workspace at {self.workspace}")
        os.makedirs(self.workspace, exist_ok=True)

        # Copy the initial parfile to workspace
        copyfile(self.par_initial, self.par_workspace)

        self.logger.debug("Initialized workspace", layer=1)
        self.initialized = True

    def cleanup(self):
        if not self.initialized:
            raise Exception("Workspace not initialized")

        # Remove workspace
        self.logger.debug(f"Removing workspace at {self.workspace}")
        rmtree(self.workspace)

        # Remove the root workspace if empty
        if(len(os.listdir(self.workspace_root)) == 0):
            rmtree(self.workspace_root)

    def prepare(self):
        if not self.initialized:
            raise Exception("Workspace not initialized")

        # Get a list of archives to process
        filenames = [f["path"] for f in self.ars]
        rcvrs = [f["rcvr"] for f in self.ars]

        # Find processed archives in the archive cache (their processing, including folding, is skipped)
        cached = [
            f"{self.archive_cache.cache_dir}/{utils.get_archive_id(f)}" if self.archive_cache.archive_exists(f) else None
            for f in filenames
        ]
        self.logger.debug(f"{sum(c is not None for c in cached)} of {len(filenames)} archives found in the archive cache. ")

        return filenames, rcvrs, cached

    def run(self):
        # Prepare data
        self.logger.debug("Preparing data...")
        filenames, rcvrs, cached = self.prepare()

        if len(filenames) == 0:
            self.logger.warning("No files to process.")
            return []

        # Split CPUs between parallel workers and dspsr threads (as in dspsr_shutils.fil2ar_many):
        # with fewer archives to process than CPUs, the leftover CPUs fold filterbanks as dspsr threads
        # (the account for edge cases such as one filterband file from daily observation being processed alone given 8 cores)
        # TODO: this undersplits for batches mixing filterbanks and archives, e.g. 2 .fil + 14 .ar on 6 CPUs gives each fold
        #       1 thread, and once the (single-threaded) archives finish, the folds carry on alone with the other CPUs idle.
        #       Counting only the filterbanks to fold (c is None and f.endswith(".fil")) would give each fold 3 threads and finish
        #       sooner, but uses more threads than CPUs while archives are processed alongside (up to 2 x 3 + 4 = 10 on 6 CPUs) and
        #       raises peak memory (dspsr's memory grows with its threads); check the memory requested for the job before switching.
        n_uncached = sum(c is None for c in cached)
        n_threads = max(1, self.n_pools // max(1, min(n_uncached, self.n_pools)))

        # Run processing to extract TOAs
        self.logger.debug(f"Extracting TOAs from {len(filenames)} files ({n_uncached} to process, {n_threads} dspsr thread(s) per filterbank)... ")
        with multiprocessing.Pool(self.n_pools) as pool:
            res = list(
                tqdm.tqdm(
                    pool.imap(
                        _preprocessing__prepare_worker,
                        [
                            (i, filename, cached[i], self.par_workspace, self.std, self.workspace, self.filters, n_threads, self.logger)
                            for i, filename in enumerate(filenames)
                        ]
                    ),
                    total=len(filenames)
                )
            )

            # CLose and join to let workers exit normally instead of being terminated by SIGTERM
            # PSRCHIVE's unload handler is not safe to run on SIGTERM, so we avoid terminating the workers abruptly
            # (it can leave a worker hung indefinitely)
            pool.close()
            pool.join()

        # Unpack results (None for failed archives)
        timfiles = [t for _, t in res]

        # Add processed archives to the cache
        # (also cached archives without archive info, e.g., after the database was deleted)
        workfilenames_new, rcvrs_new = [], []
        for (w, _), rcvr in zip(res, rcvrs):
            if w is not None and (not self.archive_cache.archive_exists(w) or not self.archive_cache.archive_info_exists(w)):
                workfilenames_new.append(w)
                rcvrs_new.append(rcvr)

        self.archive_cache.add_archives(
            workfilenames_new,
            rcvrs_new,
            n_pools=self.n_pools
        )

        return timfiles


    # def run(self):
    #     if not self.initialized:
    #         raise Exception("Workspace not initialized")

    #     # Run processing for all archives
    #     failed = []
    #     self.logger.debug("Starting preprocessing of archives... ")
    #     try:
    #         processed = self.process(self.ars, self.workspace)
    #     except Exception:
    #         # Fallback to processing without parallelization
    #         # (This helps when parallelized processing overwhelms narval's file system... :( )
    #         self.logger.warning("Preprocessing failed for the batch. Retrying archives one by one... ")
    #         self.logger.warning(traceback.format_exc())
            
    #         processed = []
    #         for i, ar in enumerate(self.ars):
    #             try:
    #                 processed += self.process([ar], f"{self.workspace}/retry_{i}")
    #             except Exception as e:
    #                 self.logger.error(f"Preprocessing failed for {ar['path']}: {e}")
    #                 failed.append({"ar": ar, "reason": str(e)})

    #     # Get a list of newly processed archives
    #     archives_ready_filenames = []
    #     archives_ready_rcvrs = []
    #     for ar, f, cached in processed:
    #         if not cached or not self.archive_cache.archive_info_exists(f):
    #             archives_ready_filenames.append(f"{f}.clfd.FTp")
    #             archives_ready_rcvrs.append(ar["rcvr"])

    #     # Save newly processed archives to cache and database 
    #     # (also for cached archives without archive info, e.g., after the database was deleted)
    #     self.logger.debug("Saving and caching archive information... ")
    #     self.archive_cache.add_archives(archives_ready_filenames, archives_ready_rcvrs, n_pools=self.n_pools)

    #     return {
    #         "done": [{"ar": ar, "tim": f"{f}.clfd.FTp.tim"} for ar, f, _ in processed],
    #         "failed": failed
    #     }

    # def process(self, ars, workdir):
    #     # Ensure the working directory exists
    #     os.makedirs(workdir, exist_ok=True)
    #     self.logger.debug(f"Created working directory: {workdir}", layer=1)

    #     # Copy from cache if available, otherwise copy the raw archive to workdir
    #     processed = [] # List of tuples (input_ar_dict, filename in workspace, whether cached)
    #     fs_uncached = []
    #     for ar in ars:
    #         # Get the target filename
    #         f = f"{workdir}/{os.path.basename(ar['path'])}"
    #         f_ar = f"{f}.ar" if f.endswith(".fil") else f # filterbank will be converted to {f}.ar

    #         # Check if the archive is already processed and exists in the archive cache
    #         if self.archive_cache.archive_exists(f):
    #             # Get cache
    #             self.archive_cache.get_archive(f, f"{f_ar}.clfd.FTp")
    #             self.logger.debug(f"[Archive] {f} -> {f_ar}.clfd.FTp copied from cache. ", layer=1)

    #             processed.append((ar, f_ar, True))
    #         else:
    #             # Copy the raw data to the workspace
    #             copyfile(ar["path"], f)

    #             fs_uncached.append(f)
    #             processed.append((ar, f_ar, False))

    #     # Process only uncached archives
    #     if len(fs_uncached) > 0:
    #         self.prepare(fs_uncached)

    #     # Get TOAs
    #     self.logger.debug("Getting TOAs...")
    #     self.psrchive.get_toas(
    #         [f for _, f, _ in processed], 
    #         template=f"{self.workspace}/paas.std", 
    #         output=f"{workdir}/pulsar.tim"
    #     )
    #     self.logger.debug("Getting TOAs... Done. ")

    #     return processed

    # def prepare(self, fs):
    #     # Dedisperse
    #     if self.dedisperse:
    #         self.logger.debug("Dedispersing... ")
    #         fs_no_filterbank = []
    #         for f in fs:
    #             if not f.endswith(".fil"):
    #                 fs_no_filterbank.append(f)
    #         self.psrchive.dedisperse(fs_no_filterbank, f"{self.workspace}/pulsar.par.initial")

    #     # Convert filterbank to ar as needed.
    #     fs_filterbank = [f for f in fs if f.endswith(".fil")]
    #     if len(fs_filterbank) > 0:
    #         self.logger.debug(f"Converting {len(fs_filterbank)} filterbank files -> .ar... ")
    #         self.dspsr_shutils.fil2ar_many(fs_filterbank, fs_filterbank, f"{self.workspace}/pulsar.par.initial")
    #     fs = [f"{f}.ar" if f.endswith(".fil") else f for f in fs]

    #     # Zap back channels and run clfd
    #     self.logger.debug("Zapping bad channels...")
    #     self.psrchive.zap_bad_channel(fs)
    #     self.logger.debug("Zapping bad channels... Done. ")

    #     # Scrunch to 1d pulse profile
    #     self.logger.debug("Scrunching...")
    #     self.psrchive.scrunch(fs)
    #     self.logger.debug("Scrunching... Done. ")

    #     # Apply filters
    #     if "champss" in self.filters:
    #         self.logger.debug("Applying CHAMPSS filter... ")
    #         Filters(
    #             ars=[f + ".clfd.FTp" for f in fs],
    #             filters=["champss"],
    #             std_profile=f"{self.workspace}/paas.std",
    #             n_pools=self.n_pools,
    #             logger=self.logger.copy()
    #         ).filter()
    #         self.logger.debug("Applying CHAMPSS filter... Done. ")

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            # Cleanup workspace if interrupted by the user
            if issubclass(exc_type, KeyboardInterrupt) and self.workspace_cleanup:
                self.logger.error(f"Preprocessing interrupted. Removing workspace at {self.workspace}")
                try:
                    self.cleanup()
                except Exception as e: # e.g., files still being written by the workers; do not hide the interruption
                    self.logger.error(f"Failed to remove workspace at {self.workspace}: {e}")
                raise exc_value

            self.logger.error(f"Error while running preprocessing. Workspace will NOT be removed at {self.workspace}")
            raise exc_value
        else:
            if self.workspace_cleanup:
                self.cleanup()
        return False
