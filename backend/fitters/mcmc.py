###################################################################
# PINT MCMC Fitter                                                #
###################################################################

import copy
import datetime
import numpy as np
import matplotlib.pyplot as plt
import corner
import emcee
import astropy.units as u
from multiprocessing import Pool
from scipy.stats import uniform
from loguru import logger as log

from pint.bayesian import BayesianTiming
from pint.models.priors import Prior
from pint.residuals import Residuals

from .fitter import Fitter
from ..utils.utils import utils

# BayesianTiming held by each worker process (sent once when the pool starts)
# ^ passing the bound method bt.lnposterior to the pool would pickle the whole object with every chunk of work,
#   which costs much more than evaluating the posterior itself
_worker_bt = None

def _init_worker(bt):
    global _worker_bt
    _worker_bt = bt

def _worker_lnposterior(theta):
    return _worker_bt.lnposterior(theta)

def min_max_to_span(min_val, max_val):
    span = max_val - min_val
    return min_val, span

def set_uniform_priors(model, par_priors=None, prior_width=5000):
    """
    Set uniform priors on the free parameters of the model (in place).

    Parameters
    ----------
    model : pint.models.TimingModel
        The timing model.
    par_priors : dict, optional
        Prior ranges {param: [min, max]} for specific parameters (others use the default range).
    prior_width : float, optional
        Default prior range: initial value +/- prior_width * parfile uncertainty (default=5000).
    """

    par_priors = par_priors or {}
    for par in model.free_params:
        param = getattr(model, par)

        if par in par_priors:
            param_min, param_span = min_max_to_span(*par_priors[par])
        else:
            # Unbounded uniform priors do not work, so the parfile uncertainty is needed to set the range
            if not param.uncertainty_value:
                raise ValueError(f"Parameter {par} has no uncertainty in the parfile. Specify its prior range in par_priors. ")
            param_min = float(param.value - prior_width * param.uncertainty_value)
            param_span = float(2 * prior_width * param.uncertainty_value)

        log.debug(f"Setting prior for {par}: min={param_min}, span={param_span}")
        param.prior = Prior(uniform(param_min, param_span))

class MCMCFitter(Fitter):
    fitter_kind = "mcmc"

    def __init__(self, toas, model, nwalkers=None, nsteps=3000, burnin=1000, random_seed=0, n_pools=1, par_priors=None, prior_width=5000, compute_pulse_numbers=True):
        """
        Parameters
        ----------
        toas : pint.toa.TOAs
            TOAs from pint. 
        model : pint.models.TimingModel
            TimingModel from pint (with free parameters specified in the model)
        nwalkers : int, optional
            Number of walkers (default: 4 x number of free parameters).
        nsteps : int, optional
            Number of MCMC steps (default=3000).
        burnin : int, optional
            Number of steps discarded as burn-in (default=1000).
        random_seed : int, optional
            Random seed for the start points and the sampler (default=0).
        n_pools : int, optional
            Number of processes to evaluate the posterior in parallel (default=1).
        par_priors : dict, optional
            Prior ranges {param: [min, max]} for specific parameters.
        prior_width : float, optional
            Default prior range in units of parfile uncertainty (default=5000).
        compute_pulse_numbers : bool, optional
            Whether to compute pulse numbers for the TOAs (default=True).
        """

        log.trace(f"Using MCMCFitter (CHAMPSS ver.)")

        # Setup toas and models
        self.toas = copy.deepcopy(toas)
        self.initial_model = copy.deepcopy(model)

        # Setup parameters
        self.nsteps = nsteps
        self.burnin = burnin
        self.random_seed = random_seed
        self.n_pools = n_pools
        self.fitted = False

        # Sanity check on burn-in and number of steps
        if self.burnin >= self.nsteps:
            raise ValueError(f"Burn-in ({self.burnin}) must be smaller than the number of steps ({self.nsteps}). ")

        # Compute pulse numbers for the TOAs if requested
        if compute_pulse_numbers:
            self.toas.compute_pulse_numbers(self.initial_model)

        # Setup priors to the model
        prior_model = copy.deepcopy(model)
        set_uniform_priors(prior_model, par_priors=par_priors, prior_width=prior_width)

        # Setup Bayesian timing
        self.bt = BayesianTiming(prior_model, self.toas, use_pulse_numbers=True)
        self.nwalkers = nwalkers if nwalkers is not None else self.bt.nparams * 4
        if self.nwalkers < 2 * self.bt.nparams:
            raise ValueError(f"Number of walkers ({self.nwalkers}) must be at least twice the number of free parameters ({self.bt.nparams}). ")

        # Results
        self.sampler = None
        self.samples = None
        self.param_ranges = None
        self.model = copy.deepcopy(self.initial_model) # post-fit model (initial model until fitted)
        self.resids = Residuals(self.toas, self.model, track_mode="use_pulse_numbers")

    @property
    def fitkeys(self):
        return list(self.bt.param_labels)

    @property
    def n_fit_params(self):
        return self.bt.nparams

    def fit_toas(self, *args, **kwargs): # Receive dummy arguments for compatibility with wls fitter (e.g., maxiter)
        """Run MCMC sampling and set the post-fit model to the posterior medians. Returns the log-posterior at the post-fit model."""

        # Seed the global random state (emcee copies it when the sampler is created)
        np.random.seed(self.random_seed)

        # Initialize pool
        pool = None
        if self.n_pools > 1:
            pool = Pool(self.n_pools, initializer=_init_worker, initargs=(self.bt,))

        # Initialize sampler
        try:
            self.sampler = emcee.EnsembleSampler(
                self.nwalkers,
                self.bt.nparams,
                _worker_lnposterior if pool is not None else self.bt.lnposterior,
                pool=pool
            )

            # Choose the MCMC start points in the vicinity of the maximum likelihood estimate available in the model
            maxlike_params = np.array([param.value for param in self.bt.params], dtype=float)
            maxlike_errors = [param.uncertainty_value for param in self.bt.params]
            start_points = (
                np.repeat([maxlike_params], self.nwalkers).reshape(self.bt.nparams, self.nwalkers).T
                + np.random.randn(self.nwalkers, self.bt.nparams) * maxlike_errors
            )

            # Run MCMC
            self.sampler.run_mcmc(
                start_points, 
                self.nsteps, 
                progress=True
            )
        finally:
            # Close the pool if it was created
            if pool is not None:
                pool.close()
                pool.join()
        self.fitted = True

        # Merge all the chains together after discarding the burn-in
        self.samples = self.sampler.get_chain(flat=True, discard=self.burnin)

        # Get ranges for each parameter and set the post-fit model to the medians
        self.param_ranges = {}
        m_postfit = copy.deepcopy(self.initial_model)
        for i, label in enumerate(self.bt.param_labels):
            param_chain = self.samples[:, i]
            median = np.median(param_chain)
            pmin = np.percentile(param_chain, 16)
            pmax = np.percentile(param_chain, 84)
            self.param_ranges[label] = {"median": median, "pmin": pmin, "pmax": pmax}

            param = getattr(m_postfit, label)
            param.value = median
            param.uncertainty = (pmax - pmin) / 2 * param.units # as a quantity (setting uncertainty_value of RAJ/DECJ is interpreted in arcseconds/hourangle seconds instead of values)

        # Compute postfit residuals
        self.resids = Residuals(self.toas, m_postfit, track_mode="use_pulse_numbers")
        
        # Setup postfit model
        if hasattr(m_postfit, "CHI2"):
            m_postfit.CHI2.value = self.resids.chi2
        if hasattr(m_postfit, "CHI2R"):
            m_postfit.CHI2R.value = self.resids.chi2_reduced if self.resids.dof > 0 else np.nan # same degrees of freedom as PINT's fitters (incl. the fitted mean offset)
        self.model = m_postfit

        return self.get_mcmc_final_lnposterior()

    def get_mcmc_final_lnposterior(self):
        """Log-posterior at the post-fit model (posterior medians)."""

        if not self.fitted:
            raise ValueError("MCMC fitter has not been fitted yet.")

        return self.bt.lnposterior(
            np.array([self.param_ranges[label]["median"] for label in self.bt.param_labels], dtype=float)
        )

    def get_mcmc_results(self):
        """
        Get the posterior medians and the 16th/84th percentile ranges.

        Returns
        -------
        dict
            {param: {"value": median, "upper": 84th - median, "lower": median - 16th}}
        """

        if not self.fitted:
            raise ValueError("MCMC fitter has not been fitted yet.")

        return {
            label: {
                "value": r["median"],
                "upper": r["pmax"] - r["median"],
                "lower": r["median"] - r["pmin"]
            }
            for label, r in self.param_ranges.items()
        }

    def plot(self, savefig=None):
        """
        Plot the corner plot, the MCMC chains and the post-fit residuals.
        """

        if not self.fitted:
            raise ValueError("MCMC fitter has not been fitted yet.")

        # Initialize the figure
        fig = plt.figure(figsize=(10, 20))
        subfigs = fig.subfigures(3, 1, height_ratios=[3, 2, 1], wspace=0, hspace=0)

        # Plot corner plot (after burn-in)
        corner.corner(
            self.samples,
            labels=self.fitkeys,
            fig=subfigs[0]
        )

        # Plot MCMC chains (including burn-in)
        ax_chain = subfigs[1].subplots(self.n_fit_params, 1, sharex=True, squeeze=False)[:, 0]
        chain = self.sampler.get_chain()
        for i, param in enumerate(self.fitkeys):
            ax_chain[i].plot(chain[:, :, i], alpha=0.3, color="k", lw=0.5)
            ax_chain[i].axvline(self.burnin, color="r", linestyle="--", lw=1)
            ax_chain[i].set_ylabel(param)
        ax_chain[0].set_title("MCMC Chains (red: end of burn-in)")
        ax_chain[-1].set_xlabel("MCMC step")

        # Plot residuals
        ax_residuals = subfigs[2].subplots(1, 1)
        ax_residuals.errorbar(
            self.toas.get_mjds().value,
            self.resids.time_resids.to(u.us).value,
            self.resids.get_data_error(scaled=True).to(u.us).value,
            fmt="x",
            label="Post-fit",
            alpha=0.75,
            c="k",
            capsize=3
        )
        ax_residuals.axhline(0, color="k", linestyle="--", lw=0.5, alpha=0.5)
        ax_residuals.set_xlabel("MJD")
        ax_residuals.set_ylabel("Residuals (us)")
        ax_residuals.set_title("Post-fit residuals (posterior medians)")

        # Plot MCMC results
        text = "Posterior medians (+ 84th / - 16th percentile):\n"
        text += "\n"
        for key, param in self.get_mcmc_results().items():
            text += f"%8s:" % key + "%25.15g (+ %12.5g  / - %12.5g)" % (param["value"], param["upper"], param["lower"]) + "\n"
        text += "\n"
        text += f"Walkers: {self.nwalkers} | Steps: {self.nsteps} | Burn-in: {self.burnin} | Mean acceptance: {np.mean(self.sampler.acceptance_fraction):.2f}\n"
        text += f"ln-posterior at medians: {self.get_mcmc_final_lnposterior():.6f} | Max ln-posterior in chain: {np.max(self.sampler.get_log_prob()):.6f}\n"
        ax_residuals.text(
            1, 6.75, text, fontsize=10, ha="right", va="top", transform=ax_residuals.transAxes
        )

        # Show version text
        fig.text(0.001, 0, f"CHAMPSS Timing Pipeline MCMCFitter ({utils.get_version_hash()}) | {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=9, ha="left", va="bottom", family="monospace")

        # Save the figure
        if savefig is not None:
            fig.savefig(savefig, bbox_inches="tight", dpi=300)
            plt.close(fig)
            print(f"Saved figure to {savefig}")
        else:
            plt.show()