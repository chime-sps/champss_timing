import sys
import argparse
import glob
import os
import time
import numpy as np
import traceback
import pandas as pd

from cli.source import TimingSources
from backend.datastores.database import database
from backend.utils.logger import logger
from backend.utils.utils import utils
from backend.pipecore.config import config
from backend.tools.dealiasing import (
    Dealiasing, 
    estimate_minimal_obs_for_subint_snr_from_database, 
    get_files_for_dealiasing_pipeline
)

##################################################
# Initialize parameters                          #
##################################################

# Initialize modules and parameters
logger = logger()
sources = TimingSources(logger=logger.copy())
t_start = time.time()

# Initialize parser
parser = argparse.ArgumentParser(description=f"Run the de-aliasing pipeline for a timing source. The pipeline will also automatically run after the main pipeline processing regularly once the signal-to-noise ratio of the stacked data reaches a certain threshold. \nThe pipeline will generate dealiasing diagnostics under {sources.paths.source_dir}/<psr_id>/dealiasing. If the pulsar's timing solution is likely aliased, the pipeline will attempt to create an unaliased timing solution and write it as dealiased.par. \nTo accept the new unaliased timing solution, run `python champss_timing merge --psr <psr_id> --dealiased`. \nTo show the dealias history, run `python champss_timing query dealias --psr <psr_id>`. \nTo trigger the dealiasing pipeline run automatically after the next main pipeline process (so you don't have to manually re-run the de-aliasing pipeline), remove the {sources.paths.source_dir}/<psr_id>/dealiasing directory. \nTo refit the new timing solution, run `python champss_timing pintk --psr <psr_id> --dealiased-par`.")
parser.add_argument("-p", "--psr", type=str, help="Pulsar name.", default=None, required=True)
parser.add_argument("-n", "--ncpus", type=int, help="Number of pools.", default=1)
parser.add_argument("-s", "--subint-snr", type=float, help="Desired SNR per subintegration (default: dealiasing.min_snr_per_subint in the config file).", default=None, required=False)
parser.add_argument("-N", "--n-files", type=int, help="Maximum number of archives to use (set N=0 to use all available files; default: dealiasing.max_n_files in the config file).", default=None, required=False)
parser.add_argument("--parfile", type=str, help=f"Specify the path to timing model (default: {sources.paths.source_dir}/<psr_id>/pulsar.par).", default=None, required=False)
parser.add_argument("--ignore-subints", type=str, help="Subint indices to ignore for alias factor calculation (e.g., 0,1,2).", default=None, required=False)
parser.add_argument("--n-subints", type=int, help="Binsize for alias factor calculation (default: dealiasing.n_subints in the config file).", default=None, required=False)
parser.add_argument("--n-bins", type=int, help="Number of bins for alias factor calculation (default: dealiasing.n_bins in the config file).", default=None, required=False)
parser.add_argument("--n-freqs", type=int, help="Number of frequency channels (frequencies are averaged during de-aliasing, but multi-frequency stacked data are produced as a by-product for other purposes; default: dealiasing.n_freqs in the config file).", default=None, required=False)
parser.add_argument("--mjd-range", type=str, help="MJD range to use for alias factor calculation (e.g., 59000:60000, inclusive).", default=None, required=False)
parser.add_argument("--backend", type=str, help="Use the data from the specified backend.", default=None, required=False)
parser.add_argument("--no-commit", action="store_true", help="Do not commit changes to the psrdir and database.", required=False, default=False)
parser.add_argument("--no-beep", action="store_true", help="Do not beep when the process is finished.", required=False, default=False)
args = parser.parse_args()

# Get the timing source
if args.psr not in sources:
    raise ValueError(f"Pulsar directory not found: {sources.get_psrdir_path(args.psr)}")
source = sources.load(args.psr)

# Fill in the options not given from the config file (i.e., the same settings as the dealiasing run by the main pipeline)
dealias_config = config(path=source.paths.config, logger=logger.copy(), sync=False).to_dict()["dealiasing"]
for arg, key in [("subint_snr", "min_snr_per_subint"), ("n_files", "max_n_files"), ("n_subints", "n_subints"), ("n_bins", "n_bins"), ("n_freqs", "n_freqs")]:
    if getattr(args, arg) is None:
        setattr(args, arg, dealias_config[key])


##################################################
# Sanity checks                                  #
##################################################

# Ignore subints
ignore_subints = []
if args.ignore_subints is not None:
    ignore_subints = list(map(int, args.ignore_subints.split(",")))

# MJD range
mjd_range = []
if args.mjd_range is not None:
    mjd_range = list(map(float, args.mjd_range.split(":")))
    if len(mjd_range) != 2:
        raise ValueError("Invalid MJD range.")


##################################################
# Print user input                               #
##################################################

# Print arguments
logger.info(f"Pulsar: {args.psr}")
logger.info(f"Number of pools: {args.ncpus}")
logger.info(f"Ignore subints: {args.ignore_subints}")
logger.info(f"Number of subints: {args.n_subints}")
logger.info(f"Number of bins: {args.n_bins}")
logger.info(f"Number of frequency channels: {args.n_freqs}")
logger.info(f"Desired SNR per subint: {args.subint_snr}")
logger.info(f"Maximum number of archives: {args.n_files if args.n_files != 0 else 'all'}")
logger.info(f"MJD range: {mjd_range}")


##################################################
# Gather useful information                      #
##################################################

# Process pulsars
logger.debug(f"Processing pulsar {args.psr}")

# Get psrdir
psrdir = source.psrdir
logger.info(f"PsrDir: {psrdir}")

# Get parfile
if args.parfile is not None:
    parfile = args.parfile
else:
    parfile = source.paths.parfile

#  determine range of mjds
if mjd_range == []:
    mjd_range = utils.read_start_end_from_parfile(parfile, raise_exception=False)
    logger.info(f"Auto-detected MJD range: {mjd_range}")

# Check if parfile exists
if not os.path.exists(parfile):
    raise ValueError(f"Parfile not found for pulsar {args.psr}")

# Compute the desired number of archives required
min_obs_by_rcvr = estimate_minimal_obs_for_subint_snr_from_database(source.paths.db, args.n_subints, args.subint_snr)


##################################################
# Find what data to use                          #
##################################################

# Get the list all available files
ar_list_by_backend = {}
with sources.masterdb(readonly=True) as mdb_hdl:
    raw_data = mdb_hdl.get_raw_data_by_mjd_range(args.psr, mjd_range=mjd_range)

for f_info in raw_data:
    # Skip bad files
    if f_info["status"] != "good":
        logger.info(f"Skipping archive {f_info['location']} due to bad status.")
        continue

    if f_info["backend"] not in ar_list_by_backend:
        ar_list_by_backend[f_info["backend"]] = []

    ar_list_by_backend[f_info["backend"]].append({
        "location": f_info["location"],
        "backend": f_info["backend"],
        "mjd": f_info["mjd"]
    })

# Determine backend data to use
this_backend = None
if args.backend is None: 
    this_backend, ar_list, min_n_obs = get_files_for_dealiasing_pipeline(min_obs_by_rcvr, ar_list_by_backend)

    if this_backend is None:
        logger.error(f"No suitable backend found with enough good archives to reach SNR {args.subint_snr} in each of the {args.n_subints} subints. ")
        logger.error("Try a lower SNR per subint (-s/--subint-snr) or fewer subints (--n-subints), or wait for more observations. ", layer=1)
        sys.exit(1)

    logger.info(f"Using the most sensitive backend that has enough good archives: {this_backend}")
else:
    this_backend = args.backend
    ar_list = ar_list_by_backend.get(this_backend, [])
    min_n_obs = min_obs_by_rcvr.get(this_backend, len(ar_list)) # no estimate -> use all available files
    logger.info(f"Using user specified backend: {this_backend}")

# Check if there are archives to process
if len(ar_list) == 0:
    raise ValueError(f"No archives found for pulsar {args.psr} from backend {this_backend}")
logger.debug(f"Number of archives can be processed: {len(ar_list)}")


##################################################
# Determine the number of files to use           #
##################################################

# Determine the number of files to use
n_files = min_n_obs * 2
if args.n_files is not None:
    if args.n_files == 0: # use all available archives
        n_files = len(ar_list) # TODO: When using all observations, consider to find the best backend by finding the expected SNR using all the data from the backend. 
        logger.info(f"Using all available archives: {n_files}")
    elif args.n_files < n_files: # cap on the user specified number of files
        n_files = args.n_files
        logger.info(f"Cap the list of archives to the newest {n_files} files.")

# Sort the list of archives by mjd (newest to oldest)
ar_list = sorted(ar_list, key=lambda ar: ar["mjd"], reverse=True)

# Cap the list to the specified number of files (always the newest ones)
ar_list = ar_list[:n_files]


##################################################
# Show information                               #
##################################################

# Show archive information
logger.info(f"Number of archives: {len(ar_list)}")
for ar in ar_list:
    logger.info(f"{ar['location']} (backend: {ar['backend']})", layer=1)


##################################################
# Run pipeline                                   #
##################################################

# Find alias
with Dealiasing(
    psrdir=psrdir, 
    ar_list=ar_list, 
    parfile=parfile, 
    n_subints=args.n_subints, 
    n_bins=args.n_bins, 
    n_freqs=args.n_freqs, 
    jumps=source.jumps_dict(), 
    workspace=sources.paths.workspace, 
    ncpus=args.ncpus, 
    logger=logger.copy()
) as adg:
    
    # Optimize DM
    adg.optimize_dm()

    # Resolve aliasing
    adg.resolve_aliasing(
        ignore_subints=ignore_subints
    )

    # Get dealias results
    dealias_results = {
        "n_stacked": adg.payload.af_res_summary["n_stacked"],
        "alias_factor": adg.payload.af_res_summary["alias_factor"],
        "snr_stacked": adg.payload.af_res_summary["snr_stacked"],
        "remark": adg.payload.get_remark()
    }

    # Commit changes
    if not args.no_commit:
        adg.commit()


##################################################
# Finishing                                      #
##################################################

# print summary
dealias_results = pd.DataFrame([dealias_results])
dealias_results_txt = (
        "====================== DEALIAS RESULTS ======================" + "\n" +
        pd.DataFrame(dealias_results).to_string() + "\n" +
        "============================================================="
)
logger.info(dealias_results_txt)

# Send alert when finished
if not args.no_beep:
    logger.cli_alert()