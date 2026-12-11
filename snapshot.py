import os
import sys
import time
import socket
import zipfile
import argparse
import tempfile
import traceback

from cli.source import TimingSources
from cli.restore import CLISnapshots
from backend.datastores.database import database
from backend.utils.utils import utils
from backend.utils.logger import logger

# Initialize logger
logger = logger()

# Load timing sources
sources = TimingSources(load_error=False, logger=logger.copy())

# Parse arguments
parser = argparse.ArgumentParser(description="Restore a timing source from a snapshot that was taken by update and merge in the backup directory of the pulsar. ")

# Arguments shared by all actions (a separate parent parser: using the main parser as the parent conflicts on -h)
common = argparse.ArgumentParser(add_help=False)
common.add_argument("--psr", type=str, required=True, help="Pulsar name.")
common.add_argument("--confirm", action="store_true", help="Confirm without asking.")

subparsers = parser.add_subparsers(dest="action", required=True)
subparsers.add_parser("list", parents=[common], help="List snapshots of a timing source.")

parser_restore = subparsers.add_parser("restore", parents=[common], help="Restore a timing source from a snapshot.")
parser_restore.add_argument("-s", "--snapshot", type=str, default=None, help="Name of the snapshot to restore (see the list action). Default: the snapshot of the unfinished operation if the timing source is locked.")

subparsers.add_parser("backup", parents=[common], help="Create a backup snapshot of the timing source.")
subparsers.add_parser("unlock", parents=[common], help="Unlock the timing source without restoring.")

args = parser.parse_args()


# Check pulsar
if args.psr not in sources:
    logger.error(f"Pulsar directory not found: {sources.get_psrdir_path(args.psr)}")
    sys.exit(1)

# Load timing source
source = sources.load(args.psr, force=True) # use force in case the source is locked

# Initialize CLI snapshots handler
cli_snapshots = CLISnapshots(source, logger)

# Execute action
if args.action == "list":
    cli_snapshots.list()
elif args.action == "restore":
    cli_snapshots.restore(args.snapshot, confirm=args.confirm)
elif args.action == "backup":
    cli_snapshots.backup()
elif args.action == "unlock":
    cli_snapshots.unlock(confirm=args.confirm)
else:
    logger.error(f"Unknown action: {args.action}")
    sys.exit(1)