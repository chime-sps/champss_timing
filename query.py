import sys
import argparse
import contextlib
from cli.source import TimingSources
from backend.source import TimingSourceLockedError
from cli.query import PSRInfo

# Load timing sources
sources = TimingSources(load_error=False)

# Parse arg
psr_parser = argparse.ArgumentParser(add_help=False)
psr_parser.add_argument("--psr", type=str, required=True, help="Pulsar name.")

parser = argparse.ArgumentParser(description="Query information about a timing source (read-only). Only the queried content is printed to stdout (logs go to stderr), e.g., `query parfile --psr <psr> > pulsar.par`.")

subparsers = parser.add_subparsers(dest="query", required=True)
subparsers.add_parser("info", parents=[psr_parser], help="Show a summary of the timing source (master database and source database).")
subparsers.add_parser("timing", parents=[psr_parser], help="Show the timing history (one row per timing info, with the MJD it was fitted at).")

parfile_parser = subparsers.add_parser("parfile", parents=[psr_parser], help="Print a parfile (default: the latest fitted parfile).")
parfile_group = parfile_parser.add_mutually_exclusive_group()
parfile_group.add_argument("--mjd", type=float, default=None, help="Print the parfile fitted on this MJD (see `query timing`), otherwise the latest one fitted before it.")
parfile_group.add_argument("--initial", action="store_true", default=False, help="Print the initial parfile recorded in the database (the parfile used to fold the observations).")

subparsers.add_parser("dealias", parents=[psr_parser], help="Show the dealias history.")

subparsers.add_parser("toas", parents=[psr_parser], help="Show the TOAs in the source database.")

subparsers.add_parser("list", help="List all timing sources.")

args = parser.parse_args()

# List the timing sources (no database is opened)
if args.query == "list":
    for psr in sources.list():
        print(psr)
    sys.exit()

# Run the query
try:
    with contextlib.redirect_stdout(sys.stderr): # everything printed meanwhile, and logs go to stderr
        if args.psr not in sources:
            raise LookupError(f"Pulsar directory not found: {sources.get_psrdir_path(args.psr)}")

        with PSRInfo(sources, args.psr) as psr_info:
            if args.query == "info":
                output = psr_info.get_info()
            elif args.query == "timing":
                output = psr_info.get_timing_history()
            elif args.query == "parfile":
                output = psr_info.get_parfile(initial=args.initial, mjd=args.mjd)
            elif args.query == "dealias":
                output = psr_info.get_dealias_history()
            elif args.query == "toas":
                output = psr_info.get_toas()
            else:
                raise ValueError(f"Unknown query type: {args.query}")
except (LookupError, TimingSourceLockedError) as e:
    print(e, file=sys.stderr)
    sys.exit(1)

# Print the queried content to stdout
print(output, end="" if output.endswith("\n") else "\n")
