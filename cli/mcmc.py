import os
import shutil
from pint.models import get_model_and_toas
from pint import logging

from backend.datastores.database import database
from backend.utils.utils import utils
from backend.fitters.mcmc import MCMCFitter

# Mute logging from PINT to avoid flushing the terminal with too many messages
logging.setup(level="ERROR")

class CLIMCMCFitter:
    """
    Command Line Interface for MCMC Fitter.
    """

    def __init__(self, source, output, nwalkers, nsteps, burnin, ncpus, logger, tmpdir="/tmp"):
        # Initialize parameters
        self.source = source
        self.psr = source.psr
        self.output = output
        self.nwalkers = nwalkers
        self.nsteps = nsteps
        self.burnin = burnin
        self.ncpus = ncpus
        self.logger = logger
        self.tmpdir = tmpdir + "/champss_timing__mcmc__" + utils.get_rand_string()
        self.psr_dir = None
        self.db_hdl = None

        # Create temporary directory
        if not os.path.exists(self.tmpdir):
            os.makedirs(self.tmpdir)

        # Pulsar directory (checked when the timing source is loaded)
        self.psr_dir = source.psrdir

        # Set output directory
        if self.output == None:
            self.output = self.psr_dir + "/mcmc_report.pdf"

        # Initialize database handler
        self.db_hdl = database(source.paths.db, readonly=True)

    def __enter__(self):
        self.db_hdl.initialize()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.db_hdl:
            self.db_hdl.close()

        # Remove temporary directory
        if os.path.exists(self.tmpdir):
            shutil.rmtree(self.tmpdir)

    def fit(self):
        # Get paths (temporary files, not to overwrite the timing model of the timing source)
        parfile = os.path.join(self.tmpdir, "pulsar.par")
        timfile = os.path.join(self.tmpdir, "pulsar.tim")

        # Create parfile
        with open(parfile, "w") as f:
            f.write(
                self.db_hdl.create_parfile()
            )
        self.logger.debug(f"Temporary parfile created at {parfile}")

        # Get MJD range
        mjd_range = utils.read_start_end_from_parfile(
            parfile, 
            raise_exception=False
        )
        self.logger.info(f"Using MJD range: {mjd_range}")

        # Create timfile
        with open(timfile, "w") as f:
            f.write(
                self.db_hdl.create_timfile(
                    mjd_range=mjd_range
                )
            )
        self.logger.debug(f"Temporary timfile created at {timfile}")

        # Initialize model and toas
        m, t = get_model_and_toas(parfile, timfile)

        # Initialize fitter
        f = MCMCFitter(
            t, m, 
            nwalkers=self.nwalkers, 
            nsteps=self.nsteps, 
            burnin=self.burnin, 
            n_pools=self.ncpus
        )

        # Run MCMC fitting
        f.fit_toas()

        # Save results
        f.plot(
            savefig=self.output
        )

        # Save the post-fit model (posterior medians) next to the report
        postfit_parfile = os.path.splitext(self.output)[0] + "_postfit.par"
        f.model.write_parfile(postfit_parfile)
        self.logger.info(f"Post-fit model (posterior medians) saved to {postfit_parfile}")