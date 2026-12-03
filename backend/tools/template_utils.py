import copy
import numpy as np
import matplotlib.pyplot as plt

from ..utils.data_quality import data_quality_utils
from ..utils.correlation import discrete_shifts, fourier_shifts
from ..utils.logger import logger


def center_profile(prof):
    """
    To center the profile so that the phase of the fundamental Fourier harmonic is zero (i.e., the Princeton convention; adopted from PRESTO).

    Parameters
    ----------
    prof : array_like
        The input profile to be centered.

    Returns
    -------
    out : ndarray
        The centered profile.
    rot : float
        The applied leftward rotation in turns (0-1).
    """

    # Take the FFT of the profile
    f = np.fft.rfft(prof)

    # Find the phase of the fundamental Fourier harmonic
    phi = np.angle(f[..., 1].sum())

    # Shift the profile to center the fundamental phase at zero
    f = f * np.exp(-1j * np.arange(len(f)) * phi)

    # Inverse FFT to get the centered profile in the time domain
    out = np.fft.irfft(f, n=len(prof), axis=-1)

    # Calculate the applied rotation in phase
    rot = np.mod(-phi / (2 * np.pi), 1.0)

    return out, rot

def get_template_from_archive(filename):
    from ..io.archive import ArchiveReader

    ar = ArchiveReader(filename)
    amps = ar.get_amps()
    dm = ar.get_dm()
    psr = ar.get_psr()

    return Template(amps, dm=dm, psr=psr)

def get_template_from_stacked_data(stacked_data, psr="Template"):
    return Template(
        stacked_data.get_profile(),
        psr=psr,
        dm=stacked_data.dm()
    )

class Template(list):
    """A pulse profile template that behaves like a list of floats."""

    def __init__(self, template=(), psr="Template", dm=0):
        super().__init__(template)
        self.psr = psr
        self.dm = dm

    def __getitem__(self, index):
        result = super().__getitem__(index)
        return Template(result) if isinstance(index, slice) else result

    def center(self):
        """
        Center the profile following the Princeton convention.
        """

        centered, rot = center_profile(self)
        self[:] = centered
        
        return rot

    def to_list(self):
        """
        Return a plain list copy of the template.
        """

        return list(self)

    def to_archive(self, filename, overwrite=True):
        """
        Write the template to a PSRCHIVE compatible format.
        """

        from ..io.template_writer import TemplateWriter # Import the TemplateWriter here since TemplateWriter uses psrchive package but there's no reason for web server to install it. 
        
        with TemplateWriter(filename, overwrite=overwrite) as writer:
            # Write the data to the archive
            writer.write(self.to_list(), interpolate=True)

            # Set the metadata
            writer.set_source(self.psr)
            writer.set_dm(self.dm)
            
            # Unload the archive
            writer.unload()

class StackTemplateState:
    def __init__(self, profiles, shift_meth):

        # normalize the profiles
        for i, profile in enumerate(profiles):
            if np.std(profile) == 0:
                continue

            # normalize the profile
            profiles[i] = (profile - np.quantile(profile, 0.25)) / np.std(profile)

        self.profiles = profiles
        self.template = np.median(np.array(profiles), axis=0)

        if shift_meth == "discrete":
            self.shifts_utils = discrete_shifts
        elif shift_meth == "fourier":
            self.shifts_utils = fourier_shifts
        else:
            raise ValueError(f"Unknown shift type: {shift_meth}. Use 'discrete' or 'fourier'.")

    def stack_template(self):
        """
        Stack the data from multiple files to create a template.
        """
        # align the data
        aligned_profiles = []
        for profile in self.profiles:
            if np.std(profile) == 0:
                aligned_profiles.append(profile) # still add the profile to keep the same number of profiles
                continue

            # find shift
            lag = self.shifts_utils.find_shift(self.template, profile)

            # shift the profile
            aligned_profiles.append(self.shifts_utils.roll(profile, -lag))

        # stack the data
        self.template = np.median(np.array(aligned_profiles), axis=0)
        self.profiles = aligned_profiles

    def get_chi2(self):
        """
        Sum chi-squared of the residual between profiles and the template compared with pure noise. 
        If the template is optimized, such profile should closely match the template after scaling, 
        so that the chi-squared value (as well as the sum of the values) is minimized.
        """

        # normalize template
        templ_norm = self.template - self.template.mean()

        chi2_sum = 0.0
        for p in self.profiles:
            # Skip bad profiles
            if np.std(p) == 0:
                continue

            # Normalize this profile
            p_norm = p - p.mean()

            # Calculate the amplitude scaling factor
            amp = (np.dot(p_norm, templ_norm)) / np.dot(templ_norm, templ_norm)

            # Calculate chi2 compared with pure noise
            chi2_sum += np.sum((p_norm - amp * templ_norm) ** 2)

        return chi2_sum

        return np.std(self.template)

        from ..utils.data_quality import data_quality_utils

        return data_quality_utils.boxcar_snr(self.template)

        # Center the peak
        n = len(self.template)
        peak_idx = np.argmax(np.abs(self.template))
        shift = (n // 2) - peak_idx
        centered = np.roll(self.template, shift)

        # Estimate duty cycle
        duty_cycle = np.sum(centered > np.min(centered) + np.std(centered)) / n
        if duty_cycle < 0.02:
            duty_cycle = 0.02 
        if duty_cycle > 0.75:
            duty_cycle = 0.75
        # print(f"Estimated duty cycle: {duty_cycle:.4f}")

        # Estimate noise from the off-pulse region 
        n_noise = max(1, int(n * (1 - duty_cycle) / 2))  # Number of samples in the off-pulse region on each side
        noise_samples = np.concatenate([centered[:n_noise], centered[-n_noise:]])
        noise_std = np.std(noise_samples)

        if noise_std == 0:
            return np.inf

        # Calculate signal power from the on-pulse region
        abs_centered = np.abs(centered)
        threshold = duty_cycle * np.max(abs_centered)
        burst_mask = abs_centered >= threshold

        if not np.any(burst_mask):
            return np.nan

        signal_rms = np.sqrt(np.mean(centered[burst_mask] ** 2))

        return signal_rms / noise_std
    
    def plot(self):
        """
        Plot the template.
        """
        
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 10), sharex=True, height_ratios=[1, 4])
        ax[0].set_title('Template')
        ax[0].plot(self.template, label='Template')
        ax[0].set_ylabel('Amplitude')
        ax[0].text(0.975, 0.95, f'Chi2 = {self.get_chi2():.2f}', transform=ax[0].transAxes, va='top', ha='right')
        ax[1].set_title('Daily Profiles')
        ax[1].matshow(self.profiles, aspect='auto')
        ax[1].set_ylabel('Profiles')
        ax[1].set_xlabel('Samples in Phase')
        plt.show()

class StackTemplate:
    """
    This class creates a template.
    """
    def __init__(self, profiles, size=1024, shift_meth="fourier", verbose=False, logger=logger()):
        # make sure the profiles are the same size
        for i, profile in enumerate(profiles):
            if len(profile) != size:
                profiles[i] = np.interp(np.linspace(0, len(profile), size), np.arange(len(profile)), profile)

        self.state = StackTemplateState(profiles, shift_meth=shift_meth)
        self.verbose = verbose
        self.logger = logger

    def optimize(self, tol=1e-16, max_iter=100):
        """
        Optimize the template by iteratively updating it.
        """

        if self.verbose:
            self.logger.debug(f"Initial Chi2 = {self.state.get_chi2():.4f}")
            self.state.plot()

        for i_iter in range(max_iter):
            # copy the state
            this_state = copy.deepcopy(self.state)

            # stack the template
            this_state.stack_template()

            # compare the snr
            d_chi2 = this_state.get_chi2() - self.state.get_chi2()
            if self.verbose:
                self.logger.debug(f"Iteration {i_iter}: ")
                self.logger.debug(f"  Chi2_prev = {self.state.get_chi2():.4f}")
                self.logger.debug(f"  Chi2_this = {this_state.get_chi2():.4f}")
                self.logger.debug(f"  dChi2 = {d_chi2:.4f} (tol = {tol})")
                this_state.plot()

            if d_chi2 > tol:
                if self.verbose:
                    self.logger.success(f"Converged after {i_iter} iterations, dChi2 = {d_chi2}")
                    self.state.plot()
                break

            # update the state
            self.state = this_state

    def get_residuals(self):
        """
        Calculate the residuals of the profiles.
        """
        # Get the template and aligned profiles
        template, aligned_profiles = self.get_template_and_aligned_profiles()

        # Calculate the residuals
        residuals = np.array([profile - template for profile in aligned_profiles])

        return residuals

    def get_template(self, psr="Template", dm=0):
        """
        Get the template. The method returns a Template object with the specified pulsar name and dispersion measure.

        Parameters
        ----------
        psr : str
            Pulsar name for the template (default: "Template").
        dm : float
            Dispersion measure for the template (default: 0).
        """
        return Template(self.state.template, psr=psr, dm=dm)

    def get_aligned_profiles(self):
        """
        Get the aligned profiles.
        """
        return self.state.profiles

    def get_template_and_aligned_profiles(self):
        """
        Get the template and aligned profiles.
        """
        return self.get_template(), self.get_aligned_profiles()

    def to_archive(self, filename, psr="Template", dm=0, center=False, overwrite=True):
        """
        Write the template to a PSRCHIVE compatible format.
        """

        # Get template
        templ = self.get_template(psr=psr, dm=dm)

        # Center the template if requested
        if center:
            templ.center()

        # Save the template to the archive
        templ.to_archive(filename, overwrite=overwrite)

