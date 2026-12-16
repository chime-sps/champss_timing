import argparse
import os
import glob
import traceback
from multiprocessing import Pool
from backend.datastores.tmg_master import tmg_master
from backend.utils.utils import utils
from backend.utils.logger import logger
from cli.source import TimingSources
from cli.masterdb import CLIMasterDBHandler

# Load logger
logger = logger()

# Load sources
sources = TimingSources(logger=logger.copy())

# Initialize parser
parser = argparse.ArgumentParser(description="TMGMaster database utilities. ")
parser.add_argument("-p", "--psr", type=str, default=None, help="Set a pulsar id to be processed. ")
parser.add_argument("-id", "--arid", type=str, default=None, help="Set an archive id to be processed. ")
parser.add_argument("--show-details", action="store_true", default=False, help="Show details of a file. (specified by the pulsar id and archive id)")
parser.add_argument("--plot", action="store_true", default=False, help="Plot observations for a pulsar. (specified by the pulsar id)")
parser.add_argument("--include-corrupted", action="store_true", default=False, help="Include corrupted observations in the plot. ")
parser.add_argument("--savefig", type=str, default=None, help="Save the plot to a file if a path is provided. ")
parser.add_argument("--set-corrupted", action="store_true", default=False, help="Set a file as corrupted. (specified by the pulsar id and archive id)")
parser.add_argument("--auto-insert-raw-data", action="store_true", help="Auto insert all data into database. ")
parser.add_argument("--placeholder-if-corrupted", action="store_true", default=False, help="Insert placeholder if a file is corrupted. ")
parser.add_argument("--cleanup-raw-data", action="store_true", help="Cleanup unused raw data on the disk. ")
parser.add_argument("--ncpus", type=int, default=1, help="Number of CPUs to use to read the files for --auto-insert-raw-data. ")
parser.add_argument("--mem", type=str, default="1G", help="Memory to use (e.g., 5G, 5M) for database fast mode. ")
args = parser.parse_args()
logger.info(f"TMGMaster path: {sources.paths.masterdb}")

# Parse fast_mode_mem_gb
fast_mode_mem_gb = 1
if args.mem[-1] == "G":
    fast_mode_mem_gb = int(args.mem[:-1])
elif args.mem[-1] == "M":
    fast_mode_mem_gb = int(args.mem[:-1]) / 1024
else:
    raise ValueError(f"Invalid memory format: {args.mem}")

# Initialize CLI action handler
cli_masterdb_hdl = CLIMasterDBHandler(
    db_path=sources.paths.masterdb,
    backends=sources.backends, 
    fast_mode_mem_gb=fast_mode_mem_gb, 
    logger=logger.copy()
)

# Handle actions
if args.auto_insert_raw_data:
    logger.debug("Auto insert all data into database. ")
    logger.info(f"Add placehold if a file is corrupted: {args.placeholder_if_corrupted}")

    # Run action
    cli_masterdb_hdl.insert_data(placeholder_if_corrupted=args.placeholder_if_corrupted, psr=args.psr, ncpus=args.ncpus)

elif args.cleanup_raw_data:
    logger.debug("Cleanup unused raw data on the disk. ")
    
    # Run action
    cli_masterdb_hdl.cleanup_raw_data()
elif args.show_details:
    if args.psr is None or args.arid is None:
        logger.error("Please specify both pulsar id and archive id to show details. ")
    else:
        cli_masterdb_hdl.show_details(psr_id=args.psr, ar_id=args.arid)
elif args.set_corrupted:
    if args.psr is None or args.arid is None:
        logger.error("Please specify both pulsar id and archive id to set a file as corrupted. ")
    else:
        cli_masterdb_hdl.set_corrupted(psr_id=args.psr, ar_id=args.arid)
elif args.plot:
    if args.psr is None:
        logger.error("Please specify a pulsar id to plot observations. ")
    else:
        cli_masterdb_hdl.plot(psr_id=args.psr, include_corrupted=args.include_corrupted, savefig=args.savefig)
else:
    if args.psr is not None and args.arid is not None:
        cli_masterdb_hdl.show_details(psr_id=args.psr, ar_id=args.arid)
    else:
        logger.error("No operation specified. ")
        parser.print_help()