import os
import argparse
from cli.config import CLIConfig
from backend.datastores import tmg_master
from backend.tools.stacking import Stacking

# Define
TIMING_SOURCES_PATH = "./timing_sources"
MASTER_DB_PATH = TIMING_SOURCES_PATH + "/TMGMaster.sqlite3.db"

# Load configuration
cli_config = CLIConfig(load_error=False)

# Parse arg
parser = argparse.ArgumentParser(description="Stack data from multiple observations.")

parser.add_argument("-p", "--psr", type=str, required=True, help="Pulsar name to stack data for.")
parser.add_argument("-N", "--n-files", type=int, required=False, default=32, help="Number of observations to stack (default: all).")
parser.add_argument("-n", "--ncpus", type=int, default=1, help="Number of parallel pools to use (default: 1).")

input_args = parser.add_argument_group("Input")
input_args.add_argument("-b", "--backend", type=str, required=True, help="Backend to use for stacking.")
input_args.add_argument("--mjd-range", type=str, required=False, help="MJD range to stack (START:FINISH).")
input_args.add_argument("--parfile", type=str, required=False, help="Parfile to use for stacking (default: pipeline output parfile).")

preprocessing_args = parser.add_argument_group("Preprocessing")
preprocessing_args.add_argument("--remove-baseline", action="store_true", default=False, help="Enable baseline removal in stacking.")
preprocessing_args.add_argument("--resample-phase-bins", action="store_true", default=False, help="Allow observations to have different number of bins by resampling them to the same length.")

output_args = parser.add_argument_group("Output")
output_args.add_argument("-o", "--output", type=str, required=True, help="Output file for stacked data.")
output_args.add_argument("--output-format", type=str, required=False, default=None, help="Output file format (npz, pkl, json; default: read from output file extension).")
output_args.add_argument("--nsubs", type=int, required=False, default=None, help="Number of frequency channels to scrunch after stacking (default: no scrunching).")
output_args.add_argument("--nfreqs", type=int, required=False, default=None, help="Number of frequency channels to scrunch after stacking (default: no scrunching).")
output_args.add_argument("--nbins", type=int, required=False, default=None, help="Number of phase bins to scrunch after stacking (default: no scrunching).")
output_args.add_argument("--drop-partial-subints", action="store_true", default=False, help="Drop partial subintegrations during stacking.")
output_args.add_argument("--plot", action="store_true", default=False, help="Plot the stacked data to output filename with .png extension.")

other_args = parser.add_argument_group("Other")
other_args.add_argument("--tmpdir", type=str, required=False, default="./__champss_timing__workspace/__stack_utils_workspaces", help="Temporary directory to use during stacking (default: ./__champss_timing__workspace/__stack_utils_workspaces).")
args = parser.parse_args()

# Sanity check
if args.output_format is not None and args.output_format not in ["npz", "pkl", "json"]:
    raise ValueError("Unsupported output format. Use 'npz', 'pkl', or 'json'.")

# Get parfile
if args.parfile is None:
    args.parfile = f"./{TIMING_SOURCES_PATH}/{args.psr}/pulsar.par"

# Get files to stack
with tmg_master.tmg_master(MASTER_DB_PATH, readonly=True) as tmgm:
    data = tmgm.get_raw_data(psr_id=args.psr, backend=args.backend)
    if data is None or len(data) == 0:
        raise ValueError(f"No data found for pulsar {args.psr} in master database.")

    # Filter data by MJD range
    if args.mjd_range is not None:
        try:
            mjd_start, mjd_end = map(float, args.mjd_range.split(":"))
        except:
            raise ValueError("Invalid MJD range format. Use START:FINISH.")
        
        data_ = []
        for entry in data:
            if mjd_start <= entry['mjd'] <= mjd_end:
                data_.append(entry)
        data = data_

    # Sort data by MJD (newest to oldest)
    data.sort(key=lambda x: x['mjd'], reverse=True)

    # Filter data by number of observations
    data = data[:args.n_files]

    # Extract file locations and backends
    files = []
    for entry in data:
        files.append({"location": entry['location'], "backend": entry['backend']})


# Load jump parameters
jumps = {}
config = cli_config.get_config()
for bknd in config['backends']:
    jumps[bknd] = config['backends'][bknd]['jump']

# Print info
print(f"Stacking data for pulsar: {args.psr} (using data from backend: {args.backend})")
print(f"Parfile: {args.parfile}")
print(f"Number of files to stack: {len(files)}")
print(f"Number of frequency channels: {args.nsubs}")
print(f"Number of frequency bins: {args.nfreqs}")
print(f"Number of phase bins: {args.nbins}")
print(f"Number of CPUs: {args.ncpus}")
print(f"Remove baseline: {args.remove_baseline}")
print(f"Resample phase bins: {args.resample_phase_bins}")
print(f"Using jumps: {jumps}")
print(f"Output file: {args.output} (format: {args.output_format})")
print("Files to be stacked:")
for f in files:
    print(f"  - {f['location']} (backend: {f['backend']})")

# Make sure tmpdir exists
if not os.path.exists(args.tmpdir):
    os.makedirs(args.tmpdir)

# Run stacking
stacked_data = Stacking(
    files=files, 
    parfile=args.parfile, 
    ncpus=args.ncpus, 
    jumps=jumps, 
    remove_baseline=args.remove_baseline, 
    resample_phase_bins=args.resample_phase_bins,
    workspace=args.tmpdir
).stack()
print(f"Stacked data shape: {stacked_data.shape}")

# Drop partial subintegrations if requested
if args.drop_partial_subints:
    stacked_data.drop_partial_subints()
    print("Dropped partial subintegrations.")

# Scrunch stacked data to the desired shape
stacked_data.scrunch(axis=1)
if args.nsubs is not None:
    stacked_data.downsample_to_length(args.nsubs, axis=0, skip_if_shorter=True)
    print(f"Downsampled to {stacked_data.nsubs} subbands.")
if args.nfreqs is not None:
    stacked_data.downsample_to_length(args.nfreqs, axis=2, skip_if_shorter=True)
    print(f"Downsampled to {stacked_data.nfreqs} frequency bins.")
if args.nbins is not None:
    stacked_data.downsample_to_length(args.nbins, axis=3, skip_if_shorter=True)
    print(f"Downsampled to {stacked_data.nbins} phase bins.")


# Save output
stacked_data.save(args.output, format=args.output_format)
print(f"Stacked data saved to {args.output}.")

# Plot stacked data if requested
if args.plot:
    # Determine output PNG file name based on output file name
    output_png = args.output + ".png"
    if "." in args.output.split("/")[-1]:
        output_png = args.output.rsplit(".", 1)[0] + ".png"

    # Plot
    stacked_data.plot(savefig=output_png)
    print(f"Stacked data plot saved to {output_png}.")