from .psrchive import psrchive_handler
from .filters import Filters
from ..utils.exec import exec
from ..utils.utils import utils
from ..utils.logger import logger
from ..processing.dspsr_shutils import dspsr_shutils

import os
import traceback
from shutil import copyfile, rmtree

class preprocessing():
    def __init__(self, ars, std, par_initial, archive_cache, dedisperse=True, n_pools=4, filters=[], workspace_cleanup=True, logger=logger(), workspace_root="./__champss_timing__workspace"):
        # Set parameters
        self.ars = ars # a list of input archives
        self.std = std # profile template
        self.par_initial = par_initial # initial timing model
        self.archive_cache = archive_cache
        self.dedisperse = dedisperse
        self.n_pools = n_pools
        self.filters = filters
        self.workspace_root = workspace_root
        self.workspace_cleanup = workspace_cleanup

        # Set up workspace
        self.workspace = f"{self.workspace_root}/{utils.get_time_string()}__{utils.get_rand_string()}"

        # Set utility functions
        self.logger = logger # logging function
        self.utils = utils # ultilities
        self.exec_handler = exec # exec handler
        self.psrchive = psrchive_handler(self) # psrchive handler
        self.dspsr_shutils = dspsr_shutils(n_pools=self.n_pools) # dspsr utils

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

        # Copy files to workspace
        self.logger.debug("Copying par and std to workspace... ", layer=1)
        copyfile(self.par_initial, f"{self.workspace}/pulsar.par.initial")
        copyfile(self.std, f"{self.workspace}/paas.std")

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

    def run(self):
        if not self.initialized:
            raise Exception("Workspace not initialized")

        # Run processing for all archives
        failed = []
        self.logger.debug("Starting preprocessing of archives... ")
        try:
            processed = self.process(self.ars, self.workspace)
        except Exception:
            # Fallback to processing without parallelization
            # (This helps when parallelized processing overwhelms narval's file system... :( )
            self.logger.warning("Preprocessing failed for the batch. Retrying archives one by one... ")
            self.logger.warning(traceback.format_exc())
            
            processed = []
            for i, ar in enumerate(self.ars):
                try:
                    processed += self.process([ar], f"{self.workspace}/retry_{i}")
                except Exception as e:
                    self.logger.error(f"Preprocessing failed for {ar['path']}: {e}")
                    failed.append({"ar": ar, "reason": str(e)})

        # Get a list of newly processed archives
        archives_ready_filenames = []
        archives_ready_rcvrs = []
        for ar, f, cached in processed:
            if not cached or not self.archive_cache.archive_info_exists(f):
                archives_ready_filenames.append(f"{f}.clfd.FTp")
                archives_ready_rcvrs.append(ar["rcvr"])

        # Save newly processed archives to cache and database 
        # (also for cached archives without archive info, e.g., after the database was deleted)
        self.logger.debug("Saving and caching archive information... ")
        self.archive_cache.add_archives(archives_ready_filenames, archives_ready_rcvrs, n_pools=self.n_pools)

        return {
            "done": [{"ar": ar, "tim": f"{f}.clfd.FTp.tim"} for ar, f, _ in processed],
            "failed": failed
        }

    def process(self, ars, workdir):
        # Ensure the working directory exists
        os.makedirs(workdir, exist_ok=True)
        self.logger.debug(f"Created working directory: {workdir}", layer=1)

        # Copy from cache if available, otherwise copy the raw archive to workdir
        processed = [] # List of tuples (input_ar_dict, filename in workspace, whether cached)
        fs_uncached = []
        for ar in ars:
            # Get the target filename
            f = f"{workdir}/{os.path.basename(ar['path'])}"
            f_ar = f"{f}.ar" if f.endswith(".fil") else f # filterbank will be converted to {f}.ar

            # Check if the archive is already processed and exists in the archive cache
            if self.archive_cache.archive_exists(f):
                # Get cache
                self.archive_cache.get_archive(f, f"{f_ar}.clfd.FTp")
                self.logger.debug(f"[Archive] {f} -> {f_ar}.clfd.FTp copied from cache. ", layer=1)

                processed.append((ar, f_ar, True))
            else:
                # Copy the raw data to the workspace
                copyfile(ar["path"], f)

                fs_uncached.append(f)
                processed.append((ar, f_ar, False))

        # Process only uncached archives
        if len(fs_uncached) > 0:
            self.prepare(fs_uncached)

        # Get TOAs
        self.logger.debug("Getting TOAs...")
        self.psrchive.get_toas(
            [f for _, f, _ in processed], 
            template=f"{self.workspace}/paas.std", 
            output=f"{workdir}/pulsar.tim"
        )
        self.logger.debug("Getting TOAs... Done. ")

        return processed

    def prepare(self, fs):
        # Dedisperse
        if self.dedisperse:
            self.logger.debug("Dedispersing... ")
            fs_no_filterbank = []
            for f in fs:
                if not f.endswith(".fil"):
                    fs_no_filterbank.append(f)
            self.psrchive.dedisperse(fs_no_filterbank, f"{self.workspace}/pulsar.par.initial")

        # Convert filterbank to ar as needed.
        fs_filterbank = [f for f in fs if f.endswith(".fil")]
        if len(fs_filterbank) > 0:
            self.logger.debug(f"Converting {len(fs_filterbank)} filterbank files -> .ar... ")
            self.dspsr_shutils.fil2ar_many(fs_filterbank, fs_filterbank, f"{self.workspace}/pulsar.par.initial")
        fs = [f"{f}.ar" if f.endswith(".fil") else f for f in fs]

        # Zap back channels and run clfd
        self.logger.debug("Zapping bad channels...")
        self.psrchive.zap_bad_channel(fs)
        self.logger.debug("Zapping bad channels... Done. ")

        # Scrunch to 1d pulse profile
        self.logger.debug("Scrunching...")
        self.psrchive.scrunch(fs)
        self.logger.debug("Scrunching... Done. ")

        # Apply filters
        if "champss" in self.filters:
            self.logger.debug("Applying CHAMPSS filter... ")
            Filters(
                ars=[f + ".clfd.FTp" for f in fs],
                filters=["champss"],
                std_profile=f"{self.workspace}/paas.std",
                n_pools=self.n_pools,
                logger=self.logger.copy()
            ).filter()
            self.logger.debug("Applying CHAMPSS filter... Done. ")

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
