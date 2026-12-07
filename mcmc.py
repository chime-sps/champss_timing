import argparse
import traceback
from cli.mcmc import CLIMCMCFitter
from cli.source import TimingSources
from backend.utils.logger import logger

# Initialize parser
parser = argparse.ArgumentParser(description="Run MCMC fitting for a pulsar.")
parser.add_argument(
    "--psr",
    dest="psr",
    required=True,
    type=str,
    help="Name of the pulsar. "
)
parser.add_argument(
    "--ncpus",
    dest="ncpus",
    default=4,
    type=int,
    help="Number of CPUs to run in parallel (default=4). "
)
parser.add_argument(
    "-o",
    "--output",
    default=None,
    dest="output",
    help="Output file for the MCMC report (default=PSR_DIR/mcmc_report.pdf). The post-fit model is saved next to it (e.g., mcmc_report_postfit.par). "
)
parser.add_argument(
    "--nwalkers",
    dest="nwalkers",
    default=None,
    type=int,
    help="Number of walkers for MCMC (default=4 x number of free parameters). "
)
parser.add_argument(
    "--nsteps",
    dest="nsteps",
    default=3000,
    type=int,
    help="Number of steps for MCMC (default=3000). "
)
parser.add_argument(
    "--burnin",
    dest="burnin",
    default=1000,
    type=int,
    help="Number of steps discarded as burn-in (default=1000). "
)

# Parse arguments
args = parser.parse_args()

# Initialize logger
logger = logger()

# Print parsed arguments
logger.info(f"Starting MCMC fitting for pulsar: {args.psr}")
logger.info(f"Output will be saved to: {args.output}")
logger.info(f"Number of CPUs to use: {args.ncpus}")

# Start MCMC fitting
try:
    sources = TimingSources(load_error=False)
    with CLIMCMCFitter(
        source=sources.load(args.psr), 
        output=args.output, 
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burnin=args.burnin,
        ncpus=args.ncpus, 
        logger = logger.copy(),
        tmpdir=sources.paths.workspace
    ) as fitter:
        fitter.fit()
except Exception as e:
    logger.error(f"An error occurred during MCMC fitting: {e}")
    logger.error(traceback.format_exc())
    raise e

# Print completion message
logger.info("MCMC fitting completed successfully.")