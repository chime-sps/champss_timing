import argparse
import json
from cli.source import TimingSources
from cli.info import PSRInfo

def pretty_print_info(info_dict, indent=0):
    """Pretty print the info dictionary."""
    for key, value in info_dict.items():
        if isinstance(value, dict):
            print(' ' * indent + f"{key}:")
            pretty_print_info(value, indent + 4)
        else:
            print(' ' * indent + f"{key}: {value}")

# Load timing sources
sources = TimingSources(load_error=False)

# Parse arg
parser = argparse.ArgumentParser(description="Show information about timing sources.")
parser.add_argument("--psr", type=str, required=True, help="Pulsar name (run timing for all pulsars if not specified).")
args = parser.parse_args()

# Show masterdb info
print(f"Fetching data...")
source = sources.load(args.psr)
with sources.masterdb(readonly=True) as tmgm:
    with source.database(readonly=True) as db_hdl:
        psr_info = PSRInfo(psr=args.psr, masterdb=tmgm, sourcedb=db_hdl).get_info()

# Show info in pretty format
print(f"Showing information for pulsar: {args.psr}")
pretty_print_info(psr_info)