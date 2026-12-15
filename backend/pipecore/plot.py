from ..fitters.fitter import CorrelationMatrix
from ..datastores.database import database
from ..utils.utils import utils

import datetime
import numpy as np
import  astropy.units as u
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

BACKEND_COLORS = ["black", "darkblue", "darkred", "darkgreen", "darkgoldenrod"]

class plot:
    def __init__(self, db_path=None, db_hdl=None):
        self.db_path = db_path
        self.db_hdl = db_hdl
        self.db_loaded = False
        self.timing_info = []
        self.archive_info = []
        self.archive_info_file_inxed = {}
        self.toas = []
        self.toas_mjdint_idxed = {}
        self.label_colors = BACKEND_COLORS
        self.ignore_ephm_keys = [
            "INFO", 
            "TIMEEPH", 
            "T2CMETHOD", 
            "DILATEFREQ", 
            "DMDATA", 
            "DMRES", 
            "TRACK", 
            "EPHEM", 
            "UNITS", 
            "RM", 
            "JUMP", 
            "START", 
            "FINISH", 
            "TRES", 
            "PLANET_SHAPIRO", 
            "TZRMJD", 
            "TZRSITE", 
            "TZRFRQ",
            "PHOFF", 
            "DMEPOCH"
        ]

        # Parameters hidden in the table only when they are zero (e.g., a fixed proper motion from VLBI is still shown)
        self.ignore_ephm_keys_if_zero = [
            "PMRA", 
            "PMDEC", 
            "PX", 
            "PBDOT", 
            "A1DOT", 
            "EDOT"
        ]

        self.initialize()

    def initialize(self):
        if self.db_hdl is None:
            self.db_hdl = database(self.db_path, readonly=True)
            self.db_hdl.initialize()
            self.db_loaded = True
        
        self.timing_info = self.db_hdl.get_all_timing_info()
        self.archive_info = self.db_hdl.get_all_archive_info()
        self.toas = self.db_hdl.get_all_toas()

        if self.db_loaded:
            self.db_hdl.close()

        toas_file_idxed = {}
        for this_toa in self.toas:
            self.toas_mjdint_idxed[int(this_toa["toa"])] = this_toa

        self.archive_info_file_inxed = {}
        for this_archive in self.archive_info:
            self.archive_info_file_inxed[this_archive["filename"]] = this_archive

    def get_plot_data(self):
        plot_data = {
            # MJDs
            "mjds": [], 
            "bad_toa_mjds": [], 

            # Fitted Residuals
            "resid_mjds": [], 
            "resids": [], 
            "resids_phase": [], 
            "resids_err": [], 
            "resids_err_phase": [], 
            "resids_rcvr": [], 
            "resids_color": [], 
            "rms": [], 

            # Bad Residuals
            "bad_resids": [], 
            "bad_resids_phase": [], 
            "bad_resids_err": [],
            "bad_resids_err_phase": [],

            # Bad Files
            "bad_files": [],
            "bad_files_mjds": [], 

            # Diagnostic Data
            "chi2r": [], 
            "snr": [], 
            "snr_mjds": [], 
            "snr_rcvr": [], 
            "snr_color": [], 
            "n_params": [], 
            "params_x": [], 
            "params_y": [], 
            "color_chi2": [],
            "color_params": [],

            # Amplitudes
            "amps": [], 
            "amps_normalized": [],
            "stacked_amps": [],
            "amps_start_mjd": None, # MJD (integer day) of the first row of amps (row i is MJD amps_start_mjd + i)

            # Other
            "fitted_params": {}, 
            "unfreeze_params": [],
            "mjd_gaps": [], 
            "rcvr_labels": [], 
            "fitting_failure_remarks": [],
            "clustering_fitting_remarks": [],
            "timing_source_update_remarks": [], # (mjd, label)
            "correlation_matrix": None
        }

        # last_mjd = 0
        # for this_timing in self.timing_info:
        #     i_range = np.where(np.array(this_timing["obs_mjds"]) > last_mjd)[0]
        #     for i in i_range:
        #         plot_data["mjds"].append(this_timing["obs_mjds"][i])
        #         plot_data["chi2r"].append(this_timing["chi2_reduced"])
        #         # plot_data["snr"].append(self.archive_info_file_inxed[this_timing["files"][i]]["psr_snr"])

        #         plot_data["n_params"].append(len(this_timing["unfreeze_params"]))
        #         for this_param in this_timing["unfreeze_params"]:
        #             plot_data["params_x"].append(this_timing["obs_mjds"][i])
        #             plot_data["params_y"].append(this_param)

        #         # # Find mjd gaps and add blanks to amplitude for no observation days
        #         # if len(plot_data["mjds"]) > 1:
        #         #     d_mjd = plot_data["mjds"][-1] - plot_data["mjds"][-2]
        #         #     if d_mjd > 1:
        #         #         for _ in range(int(d_mjd - 1)):
        #         #             plot_data["amps"].append(np.zeros_like(plot_data["amps"][-1]))
        #         #             plot_data["amps_normalized"].append(np.zeros_like(plot_data["amps_normalized"][-1]))
        #         #         plot_data["mjd_gaps"].append([plot_data["mjds"][-2] + 0.75, plot_data["mjds"][-1] - 0.75])

        #         # Get Amplitude
        #         # plot_data["amps"].append(self.archive_info_file_inxed[this_timing["files"][i]]["psr_amps"])
                
        #         # Normalize amplitude
        #         # plot_data["amps_normalized"].append(plot_data["amps"][-1])
        #         # if np.any(plot_data["amps_normalized"][-1] != np.min(plot_data["amps_normalized"][-1])) :
        #         #     plot_data["amps_normalized"][-1] = np.array(plot_data["amps_normalized"][-1]) - min(plot_data["amps_normalized"][-1])
        #         #     plot_data["amps_normalized"][-1] = np.array(plot_data["amps_normalized"][-1]) / max(plot_data["amps_normalized"][-1])
        #         # else:
        #         #     plot_data["amps_normalized"][-1] = np.zeros_like(plot_data["amps_normalized"][-1])

        #         # get rms
        #         plot_data["rms"].append(np.sqrt(np.mean(np.array(this_timing["residuals"]["val"])**2)))
        #     last_mjd = max(this_timing["obs_mjds"])

        for this_timing in self.timing_info:
            this_mjd = np.max(this_timing["obs_mjds"])
            this_added_mjd = np.max(this_timing["notes"]["added_mjds"])

            if "BACKFILL" in this_timing["notes"]["remark"]:
                this_color = "lightgray" # set backfilled iterations to gray
            else:
                this_color = "k"
            
            plot_data["mjds"].append(this_added_mjd)
            plot_data["chi2r"].append(this_timing["chi2_reduced"])
            plot_data["color_chi2"].append(this_color)

            plot_data["n_params"].append(len(this_timing["unfreeze_params"]))
            for this_param in this_timing["unfreeze_params"]:
                plot_data["params_x"].append(this_added_mjd)
                plot_data["params_y"].append(this_param)
                plot_data["color_params"].append(this_color)

            plot_data["rms"].append(np.sqrt(np.mean(np.array(this_timing["residuals"]["val"])**2)))

            if "FITTING_FAILED" in this_timing["notes"]["remark"]:
                plot_data["fitting_failure_remarks"].append(this_mjd)

            if "CLUSTERING_FITTER_IMPROVED" in this_timing["notes"]["remark"]:
                plot_data["clustering_fitting_remarks"].append(this_mjd)

            if "TIMING_SOURCE_UPDATED" in this_timing["notes"]["remark"]:
                plot_data["timing_source_update_remarks"].append((this_mjd, "Timing Source Updated"))

            if "TIMING_MODEL_MERGED" in this_timing["notes"]["remark"]:
                plot_data["timing_source_update_remarks"].append((this_mjd, "Timing Model Merged"))

            if "TIMING_MODEL_FORCE_MERGED" in this_timing["notes"]["remark"]:
                plot_data["timing_source_update_remarks"].append((this_mjd, "Timing Model Force Merged"))

        # get files and metadata
        profiles_mjd_idxed = {}
        for ar_id in self.timing_info[-1]["files"]:
            # find the entry in the archive info
            if ar_id in self.archive_info_file_inxed:
                ar_info = self.archive_info_file_inxed[ar_id]
                profiles_mjd_idxed[ar_info["notes"]["init_epoch"]] = {
                    "amps": ar_info["psr_amps"],
                    "snr": ar_info["psr_snr"], 
                    "epoch": ar_info["notes"]["init_epoch"],
                    "rcvr": ar_info["notes"]["rcvr"],
                }
            else:
                utils.print_warning(f"Archive {ar_id} not found in the database. Skipping amplitude retrieval for this file.")

        # sort profiles_mjd_idxed by mjd
        profiles_mjd_idxed = dict(sorted(profiles_mjd_idxed.items()))

        # get bad files
        if "bad_files" in self.timing_info[-1]["notes"]:
            plot_data["bad_files"] = self.timing_info[-1]["notes"]["bad_files"]
            for this_bad_file in plot_data["bad_files"]:
                if this_bad_file in self.archive_info_file_inxed:
                    plot_data["bad_files_mjds"].append(self.archive_info_file_inxed[this_bad_file]["notes"]["init_epoch"])
                else:
                    utils.print_warning(f"Bad file {this_bad_file} not found in the database. Skipping MJD retrieval for this file.")

        # get daily profiles
        profiles_epochs = np.array(list(profiles_mjd_idxed.keys()))
        plot_data["amps_start_mjd"] = int(np.floor(np.min(profiles_epochs))) # one row per day from the first observation
        last_mjd = 0
        no_obs_since_last = False
        for mjd in range(int(np.floor(np.min(profiles_epochs))), int(np.floor(np.max(profiles_epochs))) + 1):
            # profile_i_in_day = np.where(profiles_epochs >= mjd)[0] & np.where(profiles_epochs < mjd + 1)[0]
            profile_i_in_day = np.where((profiles_epochs >= mjd) & (profiles_epochs < mjd + 1))[0]
            if len(profile_i_in_day) > 0: # if there are profiles in this day
                if profile_i_in_day.shape[0] > 1:
                    utils.print_warning(f"Multiple profiles found in MJD {mjd}. Taking the first one for plotting.")

                # take the first one if there are multiple profiles in this day
                profile_i_in_day = profile_i_in_day[0]

                # amp
                this_amp = profiles_mjd_idxed[profiles_epochs[profile_i_in_day]]["amps"]

                # normalized amp
                this_amp_normalized = this_amp
                # this_amp_normalized = np.array(this_amp_normalized) - min(this_amp_normalized)
                # if max(this_amp_normalized) > 0:
                #     this_amp_normalized = this_amp_normalized / max(this_amp_normalized)
                this_amp_normalized = np.array(this_amp_normalized) - np.median(this_amp_normalized)
                if np.std(this_amp_normalized) > 0:
                    this_amp_normalized = this_amp_normalized / np.std(this_amp_normalized)

                # if there is a gap since last observation, update mjd_gaps
                if no_obs_since_last:
                    plot_data["mjd_gaps"].append([last_mjd + 0.75, profiles_epochs[profile_i_in_day] - 0.75])
                    no_obs_since_last = False

                last_mjd = profiles_epochs[profile_i_in_day]
            else: # no profile
                # insert blank profile for days with no observation for better visualization of gaps
                this_amp = np.zeros_like(plot_data["amps"][-1])
                this_amp_normalized = np.zeros_like(plot_data["amps_normalized"][-1])

                # also add the gap to the plot data
                no_obs_since_last = True

            # append to plot data
            plot_data["amps"].append(this_amp)
            plot_data["amps_normalized"].append(this_amp_normalized)
        
        # get residuals
        plot_data["resids"] = self.timing_info[-1]["residuals"]["val"]
        plot_data["resids_err"] = self.timing_info[-1]["residuals"]["err"]
        plot_data["bad_resids"] = self.timing_info[-1]["notes"]["bad_toa_residuals"]["val"]
        plot_data["bad_resids_err"] = self.timing_info[-1]["notes"]["bad_toa_residuals"]["err"]

        # get correlation matrix
        if "correlation_matrix" in self.timing_info[-1]["notes"]:
            plot_data["correlation_matrix"] = CorrelationMatrix.load(self.timing_info[-1]["notes"]["correlation_matrix"])

        # get bad toa mjds
        if "bad_toa_mjds" in self.timing_info[-1]["notes"]:
            plot_data["bad_toa_mjds"] = self.timing_info[-1]["notes"]["bad_toa_mjds"]

        # get residuals mjds
        if "fitted_mjds" in self.timing_info[-1]["notes"]:
            plot_data["resid_mjds"] = self.timing_info[-1]["notes"]["fitted_mjds"]
        else:
            utils.print_warning("No fitted mjds found in the timing info. Using the original mjds.")
            utils.print_warning("Set the fitted mjds to a time series starting from 0 and incrementing by 1.")
            plot_data["resid_mjds"] = np.arange(len(plot_data["resids"]))
                
        # get labels for each residuals
        colors = {}
        for mjd in plot_data["resid_mjds"]:
            if int(mjd) in self.toas_mjdint_idxed:
                this_rcvr = self.toas_mjdint_idxed[int(mjd)]["notes"]["rcvr"]
            else:
                this_rcvr = "unknown"

            # register new color for this receiver if not already done
            if this_rcvr not in colors:
                colors[this_rcvr] = self.label_colors[len(colors) % len(self.label_colors)]

            # assign color
            plot_data["resids_color"].append(colors[this_rcvr])

        # get snrs
        for profile in profiles_mjd_idxed:
            plot_data["snr_mjds"].append(profiles_mjd_idxed[profile]["epoch"])
            plot_data["snr"].append(profiles_mjd_idxed[profile]["snr"])
            plot_data["snr_rcvr"].append(profiles_mjd_idxed[profile]["rcvr"])

            # In case the receiver for the SNR is not already in the colors dictionary, add it
            # This might happen if the data from a rcvr are all outliers
            if plot_data["snr_rcvr"][-1] not in colors:
                colors[plot_data["snr_rcvr"][-1]] = self.label_colors[len(colors) % len(self.label_colors)]

            # assign color
            plot_data["snr_color"].append(colors[plot_data["snr_rcvr"][-1]])

        # Get labels corresponding to each receiver
        rcvr_labels = {}
        for toa in self.toas:
            rcvr_labels[toa["notes"]["rcvr"]] = toa["notes"]["label"]

        # prepare rcvr labels and colors for plotting legend
        for rcvr, color in colors.items():
            plot_data["rcvr_labels"].append({
                "label": rcvr_labels.get(rcvr, f"Unknown ({rcvr})"),
                "color": color
            })

        # Get residuals in phase
        this_F0 = ((1/self.timing_info[-1]["fitted_params"]["F0"]) * u.s).to(u.us).value
        plot_data["resids_phase"] = plot_data["resids"] / this_F0
        plot_data["resids_err_phase"] = plot_data["resids_err"] / this_F0
        plot_data["bad_resids_phase"] = plot_data["bad_resids"] / this_F0
        plot_data["bad_resids_err_phase"] = plot_data["bad_resids_err"] / this_F0

        # Resize amplitudes to the same size
        max_amps_len = max([len(i) for i in plot_data["amps"]])
        for i in range(len(plot_data["amps"])):
            if len(plot_data["amps"][i]) != max_amps_len:
                plot_data["amps"][i] = np.interp(np.linspace(0, 1, max_amps_len), np.linspace(0, 1, len(plot_data["amps"][i])), plot_data["amps"][i])
                plot_data["amps_normalized"][i] = np.interp(np.linspace(0, 1, max_amps_len), np.linspace(0, 1, len(plot_data["amps_normalized"][i])), plot_data["amps_normalized"][i])
  
        # stack absolute amplitudes
        plot_data["stacked_amps"] = np.sum(plot_data["amps_normalized"], axis=0)

        # parameters
        plot_data["fitted_params"] = self.timing_info[-1]["fitted_params"]
        plot_data["unfreeze_params"] = self.timing_info[-1]["unfreeze_params"]

        return plot_data
    
    def _round_axis(self, ticks, n=2):
        rounded_ticks = []
        
        for this_tick in ticks:
            rounded_ticks.append(round(this_tick, n))

        return rounded_ticks

    def _format_y_axis(self, ax):
        for label in ax.get_ymajorticklabels():
            label.set_rotation(90)
            label.set_verticalalignment("center")
    
    def diagnostic(self, savefig=None, show_ephms=True):
        def is_zero(value):
            """Whether a parameter value is zero (values that are not numbers, e.g., "None", are not zero)."""
            try:
                return float(value) == 0
            except (TypeError, ValueError):
                return False
            
        plot_data = self.get_plot_data()

        # calculate xlim for residual plot
        mjds_min = min([min(plot_data["mjds"]), min(plot_data["resid_mjds"]), min(plot_data["snr_mjds"])])
        mjds_max = max([max(plot_data["mjds"]), max(plot_data["resid_mjds"]), max(plot_data["snr_mjds"])])
        resid_xlim = (
            mjds_min - (mjds_max - mjds_min) * 0.02, 
            mjds_max + (mjds_max - mjds_min) * 0.02
        )

        # create grid of plots
        if show_ephms:
            fig, axs = plt.subplots(4, 5, figsize=(20, 11.25))
        else:
            fig, axs = plt.subplots(4, 4, figsize=(16, 11.25))

        # plot stacked amps
        axs[0, 0].plot(np.tile(plot_data["stacked_amps"], 2), color="k", lw=0.5)
        # axs[0, 0].set_title("Stacked Profile")
        # axs[0, 0].set_xlabel("Phase")
        # axs[0, 0].set_ylabel("Amplitude")
        # axs[0, 0].set_yticklabels(axs[0, 0].get_yticks(), rotation=90, fontdict={"verticalalignment": "center"})
        axs[0, 0].set_xticks([])
        axs[0, 0].set_yticks([])
        axs[0, 0].set_xlim(0, len(plot_data["stacked_amps"]) * 2)
        axs[0, 0].set_title("Stacked Profile")

        # plot amps vertically across 3 grids
        ## remove the underlying Axes
        axs[1, 0].remove()
        axs[2, 0].remove()
        axs[3, 0].remove()
        ## combine the 3 grids
        amps_gs = axs[1, 0].get_gridspec()
        axs_amps = fig.add_subplot(amps_gs[1:, 0])
        axs_amps.matshow(np.tile(plot_data["amps_normalized"], (1, 2)), cmap="gray_r", aspect="auto")
        axs_amps.invert_yaxis()
        # axs_amps.set_title("Amplitudes")
        axs_amps.set_xlabel("Phase")
        axs_amps.set_ylabel("MJD")
        # axs_amps.set_yticklabels(self._round_axis(axs_amps.get_yticks(), 1), rotation=90, fontdict={"verticalalignment": "center"})
        ## row i of the image is MJD amps_start_mjd + i (one row per day), so label the rows from amps_start_mjd
        y_ticks_loc = np.linspace(0, len(plot_data["amps_normalized"]) - 1, 7)
        y_ticks_lab = y_ticks_loc + plot_data["amps_start_mjd"]
        axs_amps.set_yticks(y_ticks_loc)
        axs_amps.set_yticklabels(self._round_axis(y_ticks_lab, 1), rotation=90, fontdict={"verticalalignment": "center"})
        axs_amps.set_title("Amplitudes of single observations")
        ## show x-tickes in 0-2
        axs_amps.set_xticks(np.arange(0, len(plot_data["stacked_amps"]) * 2 + 1, len(plot_data["stacked_amps"]) / 2))
        axs_amps.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
        ## also show the same x-tick in the bottom
        axs_amps2 = axs_amps.twiny()
        axs_amps2.set_xlim(axs_amps.get_xlim())
        ## set right axis to mark bad toa mjds and bad file mjds
        if (len(plot_data["bad_toa_mjds"]) + len(plot_data["bad_files_mjds"])) > 0:
            bad_mjds = plot_data["bad_toa_mjds"] + plot_data["bad_files_mjds"]
            bad_mjds_label = ["←"] * len(plot_data["bad_toa_mjds"]) + ["✕"] * len(plot_data["bad_files_mjds"])
            ax_right = axs_amps.twinx()
            ax_right.set_ylim(axs_amps.get_ylim())
            # ax_right.set_yticks(np.array(plot_data["bad_toa_mjds"]) - min(plot_data["mjds"]))
            # ax_right.set_yticklabels(["←"] * len(plot_data["bad_toa_mjds"]), fontdict={"verticalalignment": "center"}, color="r")
            ax_right.set_yticks(np.floor(bad_mjds) - plot_data["amps_start_mjd"]) # mark the row (day) of each bad MJD
            ax_right.set_yticklabels(bad_mjds_label, fontdict={"verticalalignment": "center"}, color="r")
            ax_right.tick_params(axis='y', which='both', length=0)  # hide ticks
            # ax_right.set_title("Red marks indicate bad TOAs. '?' marks indicate bad files.")

        # plot residuals horizontally across 2 grids
        ## remove the underlying Axes
        axs[0, 1].remove()
        axs[0, 2].remove()
        axs[0, 3].remove()
        ## combine the 2 grids
        resids_gs = axs[0, 1].get_gridspec()
        axs_resids = fig.add_subplot(resids_gs[0, 1:4])
        ## plot residuals
        # axs_resids.errorbar(plot_data["resid_mjds"], plot_data["resids_phase"], plot_data["resids_err_phase"], fmt="x", c="k", markersize=5, capsize=2, label="Fitted")
        for i in range(len(plot_data["resid_mjds"])):
            axs_resids.errorbar(plot_data["resid_mjds"][i], plot_data["resids_phase"][i], plot_data["resids_err_phase"][i], fmt="x", c=plot_data["resids_color"][i], markersize=5, capsize=2)
        ## set axis limits
        lim_0, lim_1 = axs_resids.get_ylim()
        lim_0, lim_1 = (-max([np.abs(lim_0), np.abs(lim_1)]), max([np.abs(lim_0), np.abs(lim_1)]))
        # if lim_1 < 0.002: lim_0, lim_1 = (-0.002, 0.002)
        axs_resids.set_ylim(lim_0, lim_1)
        ## plot residuals for bad toas
        # if len(plot_data["bad_toa_mjds"]) > 0:
            # axs_resids.errorbar(plot_data["bad_toa_mjds"], plot_data["bad_resids_phase"], plot_data["bad_resids_err_phase"], fmt="x", c="r", capsize=3, label="Bad TOAs")
        for i in range(len(plot_data["bad_toa_mjds"])):
            if plot_data["bad_resids_phase"][i] > 0:
                axs_resids.text(plot_data["bad_toa_mjds"][i], lim_1, f"{round(plot_data['bad_resids_phase'][i], 2)} → ", c="red", label="Bad TOAs", horizontalalignment="center", verticalalignment="top", rotation=90)
            else:
                axs_resids.text(plot_data["bad_toa_mjds"][i], lim_0, f" ← {round(plot_data['bad_resids_phase'][i], 2)}", c = "red", label="Bad TOAs", horizontalalignment="center", verticalalignment="bottom", rotation=90)
        axs_resids.axhline(y=0, color="k", linestyle="--", alpha=0.25)
        axs_resids.set_xlabel("MJD")
        axs_resids.set_ylabel("Timing Residuals (phase)")
        self._format_y_axis(axs_resids)
        axs_resids.set_title("Diagnostic Plots")
        ## fill mjd gaps
        for this_gap in plot_data["mjd_gaps"]:
            axs_resids.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10, label="No Observation")    
        ## show bad file mjds
        for this_bad_file_mjd in plot_data["bad_files_mjds"]:
            axs_resids.fill_between([this_bad_file_mjd-0.5, this_bad_file_mjd+0.5], lim_0, lim_1, color="mistyrose", label="Data Quality Issue")
        ## show timing source updates
        for this_mjd, this_label in plot_data["timing_source_update_remarks"]:
            axs_resids.axvline(x=this_mjd, color="g", linestyle="-.", alpha=0.7, lw=0.8)
            axs_resids.annotate(this_label, xy=(this_mjd, lim_0), xytext=(1.5, 1.5), textcoords="offset points", rotation=90, verticalalignment="bottom", horizontalalignment="left", color="g", alpha=0.7, fontsize=6)
        ## scientific notation for y-axis
        axs_resids.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ## set xlim to the range of mjds
        axs_resids.set_xlim(resid_xlim[0], resid_xlim[1])
        # self.__legend_without_duplicate_labels(axs_resids)

        # plot chi2r horizontally across 2 grids
        ## remove the underlying Axes
        axs[1, 1].remove()
        axs[1, 2].remove()
        axs[1, 3].remove()
        ## combine the 2 grids
        chi2r_gs = axs[1, 1].get_gridspec()
        axs_chi2r = fig.add_subplot(chi2r_gs[1, 1:4])
        axs_chi2r.axhline(y=1, color="k", linestyle="--", alpha=0.25)
        # axs_chi2r.plot(plot_data["mjds"], plot_data["chi2r"], "kx", label="CHI2R")
        axs_chi2r.scatter(plot_data["mjds"], plot_data["chi2r"], c=plot_data["color_chi2"], label="CHI2R", marker="x")
        axs_chi2r.set_yscale("log")
        # axs_chi2r.set_title("Reduced Chi2")
        axs_chi2r.set_xlabel("MJD")
        axs_chi2r.set_ylabel("Reduced Chi2")
        self._format_y_axis(axs_chi2r)
        ## fill mjd gaps
        lim_0, lim_1 = axs_chi2r.get_ylim()
        axs_chi2r.set_ylim(lim_0, lim_1)
        for this_gap in plot_data["mjd_gaps"]:
            axs_chi2r.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10)
        ## show bad file mjds
        for this_bad_file_mjd in plot_data["bad_files_mjds"]:
            axs_chi2r.fill_between([this_bad_file_mjd-0.5, this_bad_file_mjd+0.5], lim_0, lim_1, color="mistyrose", label="Data Quality Issue")
        ## show remarks
        for this_mjd in plot_data["clustering_fitting_remarks"]:
            axs_chi2r.axvline(x=this_mjd, color="b", linestyle="--", alpha=0.5, lw=0.5)
            axs_chi2r.annotate("Clustering Fitting", xy=(this_mjd, lim_0), xytext=(1.5, 1.5), textcoords="offset points", rotation=90, verticalalignment="bottom", horizontalalignment="left", color="b", alpha=0.5, fontsize=6)
        for this_mjd in plot_data["fitting_failure_remarks"]:
            axs_chi2r.axvline(x=this_mjd, color="r", linestyle="--", alpha=0.5, lw=0.5)
            axs_chi2r.annotate("Fitting Failure", xy=(this_mjd, lim_0), xytext=(1.5, 1.5), textcoords="offset points", rotation=90, verticalalignment="bottom", horizontalalignment="left", color="r", alpha=0.5, fontsize=6)
        for this_mjd, this_label in plot_data["timing_source_update_remarks"]:
            axs_chi2r.axvline(x=this_mjd, color="g", linestyle="-.", alpha=0.7, lw=0.8)
            axs_chi2r.annotate(this_label, xy=(this_mjd, lim_0), xytext=(1.5, 1.5), textcoords="offset points", rotation=90, verticalalignment="bottom", horizontalalignment="left", color="g", alpha=0.7, fontsize=6)
        ## set xlim to the range of mjds
        axs_chi2r.set_xlim(resid_xlim[0], resid_xlim[1])
        # self.__legend_without_duplicate_labels(axs_chi2r)

        # # plot n_params horizontally across 2 grids
        # ## remove the underlying Axes
        # axs[2, 1].remove()
        # axs[2, 2].remove()
        # axs[2, 3].remove()
        # ## combine the 2 grids
        # n_params_gs = axs[2, 1].get_gridspec()
        # axs_n_params = fig.add_subplot(n_params_gs[2, 1:4])
        # axs_n_params.plot(plot_data["mjds"], plot_data["n_params"], "kx", label="Nparams")
        # # axs_n_params.set_title("N Params")
        # axs_n_params.set_xlabel("MJD")
        # axs_n_params.set_ylabel("Number of Parameters Fitted")
        # axs_n_params.set_yticklabels(self._round_axis(axs_n_params.get_yticks(), 1), rotation=90, fontdict={"verticalalignment": "center"})
        # ## fill mjd gaps
        # lim_0, lim_1 = axs_n_params.get_ylim()
        # axs_n_params.set_ylim(lim_0, lim_1)
        # for this_gap in plot_data["mjd_gaps"]:
        #     axs_n_params.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10)
        # # self.__legend_without_duplicate_labels(axs_n_params)

        # plot n_params horizontally across 2 grids
        ## remove the underlying Axes
        axs[2, 1].remove()
        axs[2, 2].remove()
        axs[2, 3].remove()
        ## combine the 2 grids
        n_params_gs = axs[2, 1].get_gridspec()
        axs_n_params = fig.add_subplot(n_params_gs[2, 1:4])
        # axs_n_params.plot(plot_data["params_x"], plot_data["params_y"], "k.", label="Nparams")
        axs_n_params.scatter(plot_data["params_x"], plot_data["params_y"], c=plot_data["color_params"], marker=".", label="Nparams")
        # axs_n_params.set_title("N Params")
        axs_n_params.set_xlabel("MJD")
        axs_n_params.set_ylabel("Parameters Fitted")
        # axs_n_params.set_yticklabels(self._round_axis(axs_n_params.get_yticks(), 1), rotation=90, fontdict={"verticalalignment": "center"})
        self._format_y_axis(axs_n_params)
        ## fill mjd gaps
        lim_0, lim_1 = axs_n_params.get_ylim()
        axs_n_params.set_ylim(lim_0, lim_1)
        for this_gap in plot_data["mjd_gaps"]:
            axs_n_params.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10)
        ## show bad file mjds
        for this_bad_file_mjd in plot_data["bad_files_mjds"]:
            axs_n_params.fill_between([this_bad_file_mjd-0.5, this_bad_file_mjd+0.5], lim_0, lim_1, color="mistyrose", label="Data Quality Issue")
        ## set xlim to the range of mjds
        axs_n_params.set_xlim(resid_xlim[0], resid_xlim[1])
        # self.__legend_without_duplicate_labels(axs_n_params)

        # # plot rms horizontally across 2 grids
        # axs[3, 1].remove()
        # axs[3, 2].remove()
        # axs[3, 3].remove()
        # ## combine the 2 grids
        # rms_gs = axs[3, 1].get_gridspec()
        # axs_rms = fig.add_subplot(rms_gs[3, 1:4])
        # axs_rms.plot(plot_data["mjds"], plot_data["rms"], "kx", label="RMS")
        # # axs_rms.set_title("RMS")
        # axs_rms.set_xlabel("MJD")
        # axs_rms.set_ylabel("RMS")
        # self._format_y_axis(axs_rms)
        # ## fill mjd gaps
        # lim_0, lim_1 = axs_rms.get_ylim()
        # axs_rms.set_ylim(lim_0, lim_1)
        # for this_gap in plot_data["mjd_gaps"]:
        #     axs_rms.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10)
        # # self.__legend_without_duplicate_labels(axs_rms)
        
        # plot snr horizontally across 2 grids
        ## remove the underlying Axes
        axs[3, 1].remove()
        axs[3, 2].remove()
        axs[3, 3].remove()
        ## combine the 2 grids
        snr_gs = axs[3, 1].get_gridspec()
        axs_snr = fig.add_subplot(snr_gs[3, 1:4])
        for i in range(len(plot_data["snr_mjds"])):
            axs_snr.plot(plot_data["snr_mjds"][i], plot_data["snr"][i], "x", label="SNR", color=plot_data["snr_color"][i])
        # axs_snr.set_title("SNR")
        axs_snr.set_xlabel("MJD")
        axs_snr.set_ylabel("Signal to Noise Ratio")
        self._format_y_axis(axs_snr)
        ## fill mjd gaps
        lim_0, lim_1 = axs_snr.get_ylim()
        axs_snr.set_ylim(lim_0, lim_1)
        for this_gap in plot_data["mjd_gaps"]:
            axs_snr.fill_between(this_gap, lim_0, lim_1, color="gray", alpha=0.10)
        for this_bad_file_mjd in plot_data["bad_files_mjds"]:
            axs_snr.fill_between([this_bad_file_mjd-0.5, this_bad_file_mjd+0.5], lim_0, lim_1, color="mistyrose", label="Data Quality Issue")
        ## set xlim to the range of mjds
        axs_snr.set_xlim(resid_xlim[0], resid_xlim[1])
        # self.__legend_without_duplicate_labels(axs_snr)

        if show_ephms:
            # Plot fitted_params as table
            table_data = []
            for key, value in plot_data["fitted_params"].items():
                if key in self.ignore_ephm_keys and key not in plot_data["unfreeze_params"]:
                    continue

                if key in self.ignore_ephm_keys_if_zero and key not in plot_data["unfreeze_params"] and is_zero(value):
                    continue
                
                if key.startswith("JUMP"):
                    continue

                if value == "None":
                    continue

                if key in plot_data["unfreeze_params"]:
                    table_data.append(["◼︎ " + key, value])
                else:
                    table_data.append(["◻︎ " + key, value])

            # # Append correlation matrix (not available, e.g., for a failed fit, MCMC, or timing info recorded before it was saved)
            # n_param_rows = len(table_data) # table rows 1..n_param_rows are parameters (row 0 is the header)
            # if plot_data["correlation_matrix"] is not None:
            #     table_data.append([plot_data["correlation_matrix"].plain_text.strip(), ""])
            # else:
            #     table_data.append(["Correlation matrix was not computed.", ""])

            # Remove axis for the entire column where the table will be placed
            for i in range(4):
                axs[i, 4].remove()

            # Information panel
            table_gs = axs[0, 3].get_gridspec()

            # Correlation matrix
            axs_corr_mat = fig.add_subplot(table_gs[0, 4])
            if plot_data["correlation_matrix"] is not None:
                plot_data["correlation_matrix"].plot(ax=axs_corr_mat)
            else:
                axs_corr_mat.text(0.5, 0.5, "Correlation matrix was not computed.", ha="center", va="center")
                axs_corr_mat.set_xticks([])
                axs_corr_mat.set_yticks([])
            axs_corr_mat.set_title("Correlation Matrix")

            # Table
            axs_table = fig.add_subplot(table_gs[1:, 4])
            axs_table.axis("off")
            axs_table_hdl = axs_table.table(
                cellText=table_data, 
                colLabels=["Parameter", "Value"], 
                loc="upper center",
                cellLoc="left", 
                colLoc="left", 
                colWidths=[0.42, 0.58]
            )
            axs_table_hdl.auto_set_font_size(False)
            axs_table_hdl.set_fontsize(8)
            axs_table_hdl.scale(1, 1.3)
            axs_table_hdl.AXESPAD = 0
            axs_table_hdl[0, 0].set_text_props(weight="bold")
            axs_table_hdl[0, 1].set_text_props(weight="bold")
            axs_table.set_title("Model Parameters")

            # Set property for individual cells (header and parameter rows)
            for i in range(len(table_data) + 1):
                axs_table_hdl[i, 0].PAD = 0.1
                axs_table_hdl[i, 1].PAD = 0.05

            # Set parameter values to monospace
            for i in range(1, len(table_data) + 1):
                axs_table_hdl[i, 1].set_text_props(family="monospace")

            for cell in axs_table_hdl.get_celld().values():
                cell.set_linewidth(plt.rcParams["axes.linewidth"])

            # # Adjust the row for the correlation matrix cell
            # row = len(table_data)
            # left, right = axs_table_hdl[row, 0], axs_table_hdl[row, 1]
            # left.visible_edges = "BLT"   # bottom, left, top
            # right.visible_edges = "BRT"  # bottom, right, top
            # right.set_facecolor("none")

            # # Set the cell height
            # nlines = table_data[row-1][0].count("\n") + 0.5
            # for cell in (left, right):
            #     cell.set_height(cell.get_height() * nlines)
            #     cell.set_text_props(family="monospace")

        fig.text(0.001, 0, f"CHAMPSS Timing Pipeline ({utils.get_version_hash()}) | PSR {plot_data['fitted_params']['PSR']} | {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=9, ha="left", va="bottom", family="monospace")
        if show_ephms:
            # Add info to the right bottom corner
            for i, rcvr_info in enumerate(plot_data["rcvr_labels"]):
                fig.text(0.999, 0 + (i) * 0.0125, f"{rcvr_info['label']} ⨯", fontsize=9, ha="right", va="bottom", color=rcvr_info["color"])
            if len(plot_data["bad_files"]) > 0:
                fig.text(0.999, 0 + (i + 1) * 0.0125, f"Nulling ✕ | Outliers →", fontsize=9, ha="right", va="bottom", color="red")
            else:
                fig.text(0.999, 0 + (i + 1) * 0.0125, f"Outliers →", fontsize=9, ha="right", va="bottom", color="red")
        else:
            # show the info horizontally at the bottom
            legend_text = ""
            for i, rcvr_info in enumerate(plot_data["rcvr_labels"]):
                legend_text += f"{rcvr_info['label']} [ {rcvr_info['color']} ⨯ ] | "
            if len(plot_data["bad_files"]) > 0:
                legend_text += f"Nulling [ red ✕ ] | "
            legend_text += f"Outliers [ red → ]"
            fig.text(0.999, 0, legend_text, fontsize=9, ha="right", va="bottom")

        # Tight layout
        fig.tight_layout(rect=[0, 0.005, 1, 1])

        # Save the figure
        if savefig is not None:
            print(f"  > Diagnostic plot > {savefig}")
            plt.savefig(savefig)   
        else:
            plt.show()
        
        return plot_data

    def __legend_without_duplicate_labels(self, figure):
        # Ref: https://stackoverflow.com/questions/19385639/duplicate-items-in-legend-in-matplotlib
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        figure.legend(by_label.values(), by_label.keys(), loc='lower right')
