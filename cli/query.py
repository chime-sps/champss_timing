import time
import math
import struct
import datetime
import contextlib
import pandas as pd

def get_fitted_mjd(timing_info):
    """Get the MJD a timing info was fitted at (i.e., its last observation MJD)."""
    return max(timing_info["obs_mjds"])

def find_timing_info_by_mjd(timing_infos, mjd):
    """
    Find the timing info fitted on a given MJD (i.e., its last observation is on that day).

    Parameters:
    - timing_infos: List of timing info (e.g., from database.get_all_timing_info()).
    - mjd: MJD to look up.

    Returns:
    - The latest timing info fitted on or before the day of the given MJD (i.e., the timing model the pipeline had on that day). None if all timing info were fitted after that day.
    """

    # Skip timing info without observations and sort by the fitted MJD
    timing_infos = sorted([info for info in timing_infos if len(info["obs_mjds"]) > 0], key=get_fitted_mjd)

    # The latest one fitted on or before the day of the given MJD
    before = [info for info in timing_infos if math.floor(get_fitted_mjd(info)) <= math.floor(mjd)]
    if len(before) > 0:
        return before[-1]

    return None

class PSRInfo:
    def __init__(self, sources, psr):
        self.sources = sources
        self.source = sources[psr]
        self.psr = psr
        self.__stack = None
        self.__masterdb = None

    def __enter__(self):
        self.__stack = contextlib.ExitStack()
        self.sourcedb = self.__stack.enter_context(self.source.database(readonly=True))
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.__stack.close()

    @property
    def masterdb(self):
        # Opened on first use only (most queries do not need the master database)
        if self.__masterdb is None:
            self.__masterdb = self.__stack.enter_context(self.sources.masterdb(readonly=True))
        return self.__masterdb

    def get_info(self):
        return f"Showing information for pulsar: {self.psr}\n" + self.format_info({
            "masterdb": self.get_masterdb_info(),
            "sourcedb": self.get_sourcedb_info()
        })

    def get_masterdb_info(self):
        # Raw data info
        raw_data = self.masterdb.get_raw_data(self.psr)
        raw_data_types = {}
        for status in self.masterdb.allowed_status:
            raw_data_types["n_" + status] = len(
                [d for d in raw_data if d["status"] == status]
            )
        for status in self.masterdb.allowed_formats:
            raw_data_types["n_" + status] = len(
                [d for d in raw_data if d["format"] == status]
            )
        raw_data_types["n_total"] = len(raw_data)

        # Timing summary
        timing_info = self.masterdb.get_timing(psr_id=self.psr)[0]
        timing_summary = {
            "timing_dir": timing_info["timing_dir"],
            "last_status": timing_info["last_status"],
            "last_updated": self.format_timestamp(timing_info["last_updated"]),
        }

        return {
            "raw_data_summary": raw_data_types,
            "timing_summary": timing_summary
        }

    def get_sourcedb_info(self):
        # Get number of loaded files
        n_loaded_files = len(
            self.sourcedb.get_all_archive_info()
        )

        # Get number of generated TOAs
        n_generated_toas = len(
            self.sourcedb.get_all_toas()
        )

        # Get number of iterations of timing runs
        n_timing_runs = len(
            self.sourcedb.get_all_timing_info()
        )

        # Get latest timing info
        latest_timing = {"timestamp": 0, "n_toas": 0, "n_bad_toas": 0, "n_params": 0, "chi2r": 0, "mjd_start": 0, "mjd_finish": 0}
        if n_timing_runs > 0:
            latest_timing_entry = self.sourcedb.get_last_timing_info()
            latest_timing["timestamp"] = self.format_timestamp(latest_timing_entry["timestamp"])
            latest_timing["n_toas"] = len(latest_timing_entry["obs_mjds"])
            latest_timing["n_bad_toas"] = len(latest_timing_entry["notes"]["bad_toa_mjds"])
            latest_timing["n_params"] = len(latest_timing_entry["unfreeze_params"])

            if "CHI2R" in latest_timing_entry["fitted_params"]: # older version of pint may not have CHI2R by default
                latest_timing["chi2r"] = latest_timing_entry["fitted_params"]["CHI2R"]

            if len(latest_timing_entry["obs_mjds"]) > 0:
                latest_timing["mjd_start"] = min(latest_timing_entry["obs_mjds"])
                latest_timing["mjd_finish"] = max(latest_timing_entry["obs_mjds"])
        else:
            latest_timing["notes"] = "No timing runs yet."


        # Get dealias info
        n_dealiased = len(
            self.sourcedb.get_all_dealias_history()
        )
        latest_dealiased_info = {}
        if n_dealiased > 0:
            latest_dealias_info = self.sourcedb.get_last_dealias_history()
            latest_dealiased_info["timestamp"] = self.format_timestamp(latest_dealias_info["timestamp"])
            latest_dealiased_info["alias_factor"] = latest_dealias_info["alias_factor"]
            latest_dealiased_info["n_stacked"] = latest_dealias_info["n_stacked"]
            latest_dealiased_info["finishing_remark"] = latest_dealias_info["notes"]["remark"]

        else:
            latest_dealiased_info["notes"] = "No dealiasing yet."

        return {
            "summary": {
                "n_loaded_files": n_loaded_files,
                "n_generated_toas": n_generated_toas,
                "n_timing_runs": n_timing_runs,
            }, 
            "latest_timing": latest_timing,
            "dealiasing": {
                "n_dealiased": n_dealiased,
                "latest_dealiasing": latest_dealiased_info
            }
        }

    def format_timestamp(self, ts):
        # never run
        if ts <= 0:
            return "Never"

        # calculate time offset
        time_offset = time.time() - ts
        offset_str = ""
        if time_offset < 60:
            offset_str = f"{ts}, {int(time_offset)} seconds ago"
        elif time_offset < 24 * 3600:
            offset_str = f"{ts}, {int(time_offset // 3600)} hours ago"
        elif time_offset < 7 * 24 * 3600:
            offset_str = f"{ts}, {int(time_offset // (24 * 3600))} days ago"
        elif time_offset < 30 * 24 * 3600:
            offset_str = f"{ts}, {int(time_offset // (7 * 24 * 3600))} weeks ago"
        elif time_offset < 365 * 24 * 3600:
            offset_str = f"{ts}, {int(time_offset // (30 * 24 * 3600))} months ago"
        else:
            offset_str = f"{ts}, {int(time_offset // (365 * 24 * 3600))} years ago"

        return str(datetime.datetime.fromtimestamp(ts).isoformat()) + f" ({offset_str})"

    def format_info(self, info_dict, indent=0):
        """Format the info dictionary in a pretty format."""
        lines = []
        for key, value in info_dict.items():
            if isinstance(value, dict):
                lines.append(' ' * indent + f"{key}:")
                lines.append(self.format_info(value, indent + 4))
            else:
                lines.append(' ' * indent + f"{key}: {value}")
        return "\n".join(lines)

    def get_parfile(self, initial=False, mjd=None):
        # Initial parfile
        if initial:
            initial_parfile = self.sourcedb.get_initial_parfile()
            if initial_parfile is None:
                raise LookupError(f"No initial parfile is recorded in the database for {self.psr}.")
            return initial_parfile["text"]

        timing_infos = self.sourcedb.get_all_timing_info()
    
        if len(timing_infos) == 0:
            raise LookupError(f"No timing info found for {self.psr}.")
    
        # Latest fitted parfile, or the one fitted at the given MJD
        if mjd is None:
            timing_info = timing_infos[-1]
        else:
            timing_info = find_timing_info_by_mjd(timing_infos, mjd)
            if timing_info is None:
                raise LookupError(f"No timing info fitted on or before MJD {mjd} (the earliest one was fitted at MJD {min(get_fitted_mjd(info) for info in timing_infos if len(info['obs_mjds']) > 0)}).")
    
        print(f"Fitted parfile at MJD {get_fitted_mjd(timing_info)}")
        return timing_info["notes"]["fitted_parfile"]

    def get_timing_history(self):
        """Format the timing info as a table (one row per timing info, sorted by fitted MJD)."""

        # Retrieve all timing info from the source database
        timing_infos = self.sourcedb.get_all_timing_info()
        
        if len(timing_infos) == 0:
            raise LookupError(f"No timing info found for {self.psr}.")

        rows = {"MJD": [], "N_obs": [], "N_bad": [], "Chi2r": [], "Fitted params": [], "Remark": [], "Timestamp": []}
        for info in sorted([info for info in timing_infos if len(info["obs_mjds"]) > 0], key=get_fitted_mjd):
            rows["MJD"].append(round(get_fitted_mjd(info), 3))
            rows["N_obs"].append(len(info["obs_mjds"]))
            rows["N_bad"].append(len(info["notes"].get("bad_toa_mjds", [])))
            rows["Chi2r"].append(round(info["chi2_reduced"], 3) if isinstance(info["chi2_reduced"], (int, float)) else info["chi2_reduced"])
            rows["Fitted params"].append(",".join(info["unfreeze_params"]))
            rows["Remark"].append(",".join(info["notes"].get("remark", [])))
            rows["Timestamp"].append(datetime.datetime.fromtimestamp(info["timestamp"]).strftime('%Y-%m-%d %H:%M:%S'))

        return pd.DataFrame(rows).to_string()

    def get_dealias_history(self):
        """Format the dealias history as a table."""

        # Retrieve all dealias histories from the source database
        dealias_histories = self.sourcedb.get_all_dealias_history()
        
        # No dealias history is not an error (dealiasing only runs once the timing model is robust)
        if len(dealias_histories) == 0:
            return f"No dealias history found for {self.psr}."

        rows = {"Last Updated": [], "AF": [], "N_stacked": [], "SNR_stacked": [], "Remark": []}
        for this_history in dealias_histories:
            # A bug in early version of the dealias_utils caused some numbers to be saved as bytes
            if type(this_history["alias_factor"]) == bytes:
                this_history["alias_factor"] = struct.unpack('d', this_history["alias_factor"])[0]
            if type(this_history["snr_stacked"]) == bytes:
                this_history["snr_stacked"] = struct.unpack('f', this_history["snr_stacked"])[0]

            rows["Last Updated"].append(datetime.datetime.fromtimestamp(this_history["timestamp"]).strftime('%Y-%m-%d %H:%M:%S'))
            rows["AF"].append(this_history["alias_factor"])
            rows["N_stacked"].append(this_history["n_stacked"])
            rows["SNR_stacked"].append(this_history["snr_stacked"])
            rows["Remark"].append(this_history["notes"]["remark"])

        return pd.DataFrame(rows).to_string()

    def get_toas(self):
        """Format the TOAs as a table (sorted by TOA; invalid placeholders are listed at the end)."""

        # Retrieve all TOAs from the source database
        toas = self.sourcedb.get_all_toas()
        
        if len(toas) == 0:
            raise LookupError(f"No TOAs found for {self.psr}.")
    
        rows = {"Archive": [], "TOA": [], "TOA_err": [], "Freq": [], "Rcvr": [], "Label": [], "Remark": []}
        for toa in sorted(toas, key=lambda toa: (toa["toa"] == 0, toa["toa"])):
            rows["Archive"].append(toa["filename"])
            rows["TOA"].append(toa["toa"])
            rows["TOA_err"].append(toa["toa_err"])
            rows["Freq"].append(toa["freq"])
            rows["Rcvr"].append(toa["notes"].get("rcvr", ""))
            rows["Label"].append(toa["notes"].get("label", ""))
            rows["Remark"].append(toa["notes"].get("remark", ""))

        return pd.DataFrame(rows).to_string()
