import argparse
import json
from cli.source import TimingSources
from cli.pintk import PintkUtils

# Load timing sources
sources = TimingSources(load_error=False)

# Parse arguments
parser = argparse.ArgumentParser(description="PINTK Utility for CHAMPS Timing Data")
parser.add_argument("--psr", required=True, help="Pulsar name (e.g., J1234+5678)")
parser.add_argument("-o", "--output-dir", default="/tmp", help="Directory to save generated par and tim files (default: /tmp)")
parser.add_argument("--mjd-range", nargs=2, type=float, default=[0, 1e32], help="MJD range for TOAs (default: all)")
parser.add_argument("--par-mjd", type=float, default=None, help="Use the parfile nearest to the specified MJD range")
parser.add_argument("--initial-par", action="store_true", default=False, help="Use initial parfile instead of fitted parfile")
parser.add_argument("--dealiased-par", action="store_true", default=False, help="Use dealiased parfile instead of fitted parfile")
parser.add_argument("--no-pintk", action="store_true", help="Do not run pintk after generating files")
args = parser.parse_args()

source = sources.load(args.psr)
with source.database(readonly=True) as db_hdl:
    pintk_utils = PintkUtils(source, db_hdl)

    parfile_path = f"{args.output_dir}/{args.psr}.par"
    timfile_path = f"{args.output_dir}/{args.psr}.tim"

    print(f"Generating par file at: {parfile_path} (using {'initial' if args.initial_par else 'dealiased' if args.dealiased_par else 'fitted'} parfile)")
    pintk_utils.write_parfile(parfile_path, use_initial=args.initial_par, use_dealiased=args.dealiased_par, par_mjd=args.par_mjd)

    print(f"Generating tim file at: {timfile_path} with MJD range: {args.mjd_range}")
    pintk_utils.write_timfile(timfile_path, mjd_range=args.mjd_range)

    if not args.no_pintk:
        print("Starting pintk...")
        pintk_utils.run_pintk(parfile_path, timfile_path)