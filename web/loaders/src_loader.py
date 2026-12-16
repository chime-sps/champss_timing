import os
import traceback
import requests
import json
import time
import base64
import numpy as np
import hashlib
import threading
from scipy.spatial import KDTree
from backend.pipecore.checker import checker, checker_pickle
from backend.datastores.database import database
from backend.utils.stacked_data import StackedData
from backend.utils.utils import utils
from backend.utils.data_quality import data_quality_utils

# Prevent matplotlib fail on a server thread by using a non-interactive backend
import matplotlib
matplotlib.use('agg')

def normalize_profile(profile):
    profile = np.asarray(profile)
    profile = data_quality_utils.remove_baseline(profile)
    profile = profile / np.max(profile)
    return profile.tolist()

class LockedDatabase:
    """
    A patch that wraps a database handler that holds a lock during every method call (i.e., one query at a time) to fix threading issues with sqlite3 connections.
    """

    def __init__(self, db, lock):
        self._db = db
        self._lock = lock

    def __getattr__(self, name):
        attr = getattr(self._db, name)
        if not callable(attr):
            return attr

        def locked_call(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)
        return locked_call

class src_loader():
    def __init__(self, source_dir, query_simbad=True):
        self.source_dir = source_dir
        self.query_simbad = query_simbad
        self.db = None
        self.db_md5 = None
        self.config = None
        self.checker_warnings = None
        self.checker_warnings_length = 0
        self.pdf = source_dir + "/champss_diagnostic.pdf"
        self.logfile = source_dir + "/champss_timing.log"
        self.dealias_diagnostic = source_dir + "/dealiasing/aliasing.pdf"
        self.dealias_parfile_initial = source_dir + "/dealiasing/initial.par"
        self.dealias_parfile_dealiased = source_dir + "/dealiasing/dealiased.par"
        self.dealias_dmo_diagnostics = source_dir + "/dealiasing/dmo.pdf"
        self.dealias_stack_file = source_dir + "/dealiasing/stacked_data.npz"
        self.psr_id = source_dir.split("/")[-1]
        self.psr_id_esc = self.psr_id.replace("+", "p").replace("-", "m")
        self.initialized = False

        # Initialize locks for thread-safe database and checker access
        self.db_lock = threading.RLock() # one database query at a time
        self.checker_lock = threading.Lock() # one checker run at a time (the others wait and use its results)

        self.last_timing_info = {}
        self.last_archive_info = {}
        self.last_aliasing_info = {}
        self.pointing_positions = []
        self.last_updated = None
        self.stats = {}
        self.parameter_info = {}
        self.tags = []
        self.preview_residual_data = []
        self.stacked_profile = []
        self.source_coincidences = None
        self.source_coincidences_radius = 0.25 # deg
        self.source_coincidences_catalogs = []
        self.source_coincidences_map_default = "SIMBAD Query"
        self.resources_status = {
            "pdf": False, 
            "logfile": False, 
            "dealias_diagnostic": False, 
            "dealias_parfile_initial": False, 
            "dealias_parfile_dealiased": False, 
            "dealias_dmo_diagnostics": False,
            "dealias_stack_file": False
        }

        self.plot_colors = ["black", "red", "blue", "green", "orange", "purple", "brown", "pink", "gray"]

    def connect_db(self):
        self.db = LockedDatabase(
            database(self.source_dir + "/champss_timing.sqlite3.db", readonly=True, readonly_tempdir="/tmp"), 
            self.db_lock
        )
        self.db.initialize()

    def initialize(self):
        # Get resource status
        self.resources_status = self.get_resources_status()
        
        # Get md5
        self.db_md5 = self.get_db_md5()

        # Load database
        self.connect_db()

        # Get config
        self.config = self.db.get_all_config()

        # Get last_timing_info
        self.last_timing_info = self.db.get_last_timing_info()

        # Get last dealiasing info
        self.last_aliasing_info = self.db.get_last_dealias_history()

        # Get last_archive_info
        self.last_archive_info = self.db.get_last_archive_info()

        # Get last updated
        self.last_updated = self.get_last_updated()

        # Get statistics
        self.stats = self.get_statistics(from_db=True)

        # Get tags
        self.tags = self.get_all_tags()

        # Get parameter info
        self.parameter_info = self.get_parameter_info(ra_in_deg=True)

        # Get preview residual data
        self.preview_residual_data = self.get_preview_residual_data()

        # Set initialized flag
        self.initialized = True

    def on_diagnostic_request(self):
        """
        Called on each request to load diagnostic data. 
        This allow some procedure to perform asynchronously as possible to save some time on initialization.
        """

        try:
            # Get source coincidences
            if self.source_coincidences is None:
                self.source_coincidences, self.source_coincidences_map_default = self.source_coincidence_query(
                    self.last_timing_info["fitted_params"]["RAJ"] / 24 * 360,
                    self.last_timing_info["fitted_params"]["DECJ"],
                    # radius=0.0166667
                    radius=self.source_coincidences_radius, 
                    simbad=self.query_simbad
                )
        except Exception as e:
            print(f"Error while loading source coincidences: {e}")
            print(traceback.format_exc())

        try:
            # Get checker warnings (run once and other threads requesting it meanwhile wait for the result)
            with self.checker_lock:
                if self.checker_warnings is None:
                    self.checker_warnings = self.get_checker_warnings()
                    self.checker_warnings_length = len(self.checker_warnings)

            # Update tags to check for checker warnings
            self.tags = self.get_all_tags()
        except Exception as e:
            print(f"Error while loading diagnostic data: {e}")
            print(traceback.format_exc())
            return False

        return True

    def cleanup(self):
        # Close database
        if self.db is not None:
            self.db.close()

    def get_resources_status(self):
        status = {
            "pdf": os.path.exists(self.pdf),
            "logfile": os.path.exists(self.logfile),
            "dealias_diagnostic": os.path.exists(self.dealias_diagnostic),
            "dealias_parfile_initial": os.path.exists(self.dealias_parfile_initial),
            "dealias_parfile_dealiased": os.path.exists(self.dealias_parfile_dealiased),
            "dealias_dmo_diagnostics": os.path.exists(self.dealias_dmo_diagnostics),
            "dealias_stack_file": os.path.exists(self.dealias_stack_file)
        }
        return status

    def get_db_md5(self):
        with open(self.source_dir + "/champss_timing.sqlite3.db", "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    def get_resids(self, outliers=False):
        timing_info = self.last_timing_info

        if outliers:
            mjds = timing_info["notes"]["bad_toa_mjds"]
            resids = timing_info["notes"]["bad_toa_residuals"]
        else:
            mjds = timing_info["notes"]["fitted_mjds"]
            resids = timing_info["residuals"]

        if len(mjds) == 0:
            return {"mjd": [], "val": [], "err": [], "updated": self.last_updated.strftime("%Y-%m-%d")}

        period = 1 / timing_info["fitted_params"]["F0"]
        resids_val =[float(t) for t in list(np.array(resids["val"]) / period * 1e-6)]
        resids_err = [float(t) for t in list(np.array(resids["err"]) / period * 1e-6)]

        return {"mjd": mjds, "val": resids_val, "err": resids_err, "updated": self.last_updated.strftime("%Y-%m-%d")}
    
    def get_last_updated(self):
        return utils.mjd_to_datetime(np.max(self.last_timing_info["obs_mjds"]), utc=True)

    def get_snrs(self):
        # Get archive id indexed snrs
        snrs = self.db.get_archive_snrs()

        # Get mjds for each archive id
        toas = self.db.get_all_toas()
        
        # Prepare snrs data for plotting
        snrs_plot_data = {}
        for toa in toas:
            this_rcvr = toa["notes"]["rcvr"]
            this_toa = toa["toa"]
            this_arid = toa["filename"]

            # Sanity check
            if this_toa == 0: # PSRCHIVE bad TOA has 0 MJD (i.e., corrupted data)
                continue

            # assign color to receiver
            if this_rcvr not in snrs_plot_data:
                snrs_plot_data[this_rcvr] = {"mjd": [], "snr": []}
                if len(snrs_plot_data) < len(self.plot_colors):
                    snrs_plot_data[this_rcvr]["color"] = self.plot_colors[len(snrs_plot_data) - 1]
                else:
                    snrs_plot_data[this_rcvr]["color"] = "black"

            # Append data
            if this_arid in snrs:
                snrs_plot_data[this_rcvr]["mjd"].append(this_toa)
                snrs_plot_data[this_rcvr]["snr"].append(snrs[this_arid])
            else:
                self.db.logger.warning(f"Archive ID {this_arid} not found in snrs data.")

        return snrs_plot_data

    def get_parameter_info(self, ra_in_deg=False):
        all_timing_info = self.db.get_all_timing_info()
        mjd = []
        parameter_info = {}
        # parameter_info = {"F0": [], "F1": [], "RAJ": [], "DECJ": [], "PX": [], "PMRA": [], "PMDEC": []}

        for param in all_timing_info[-1]["unfreeze_params"]:
            parameter_info[param] = []

        backfill = [] # whether each timing info is a backfill
        for timing_info in all_timing_info:
            mjd.append(max(timing_info["notes"]["added_mjds"]))
            backfill.append("BACKFILL" in timing_info["notes"]["remark"])
            for key in parameter_info.keys():
                if key in timing_info["fitted_params"]:
                    parameter_info[key].append(timing_info["fitted_params"][key])
                else:
                    parameter_info[key].append("nan")
        
        if ra_in_deg:
            if "RAJ" in parameter_info:
                for i in range(len(parameter_info["RAJ"])):
                    parameter_info["RAJ"][i] = parameter_info["RAJ"][i] / 24 * 360
            if "PMRA" in parameter_info:
                for i in range(len(parameter_info["PMRA"])):
                    parameter_info["PMRA"][i] = parameter_info["PMRA"][i] / 24 * 360

        for key in parameter_info.keys():
            parameter_info[key] = {"val": parameter_info[key], "mjd": mjd, "backfill": backfill}

        return parameter_info

    def get_mjd_range(self, padding=0.02):
        """
        The range of MJD of the timing baseline. 
        """
        mjds = []
        for toa in self.db.get_all_toas():
            if toa["toa"] != 0: # i.e., corrupted data
                mjds.append(toa["toa"])

        if len(mjds) == 0:
            return None

        mjd_padding = max((max(mjds) - min(mjds)) * padding, 1)
        return [min(mjds) - mjd_padding, max(mjds) + mjd_padding]

    def get_statistics(self, from_db=False):
        if not from_db:
            if self.stats != {}:
                return self.stats

        all_timing_info = self.db.get_all_timing_info()
        period = 1 / self.last_timing_info["fitted_params"]["F0"]
        mjd = []
        statistics = {"chi2": [], "chi2r": [], "rms": []}

        backfill = [] # whether each timing info is a BACKFILL timing (shown in gray)
        for timing_info in all_timing_info:
            # Plot each timing at the MJD it added (same as get_parameter_info)
            mjd.append(max(timing_info["notes"]["added_mjds"]))
            backfill.append("BACKFILL" in timing_info["notes"]["remark"])
            statistics["chi2"].append(timing_info["chi2"])
            statistics["chi2r"].append(timing_info["chi2_reduced"])
            statistics["rms"].append(
                float(np.sqrt(np.mean(np.square(timing_info["residuals"]["val"])))) / period * 1e-6
            )

        for key in statistics.keys():
            for i in range(len(statistics[key])):
                if statistics[key][i] == np.inf or statistics[key][i] == np.nan or statistics[key][i] is None:
                    statistics[key][i] = 0

        for key in statistics.keys():
            statistics[key] = {"val": statistics[key], "mjd": mjd, "backfill": backfill}

        return statistics
    
    def get_all_tags(self):
        tags = []

        # Source tag
        tags.append(self.config["metadata"]["tag"])

        # Week tag
        if (time.time() - self.last_updated.timestamp()) < 7 * 24 * 3600:
            tags.append("__week")

        # Today tag
        if (time.time() - self.last_updated.timestamp()) < 24 * 3600:
            tags.append("__today")

        # Checker warning tags
        if self.checker_warnings_length > 0:
            tags.append("__checker_warning")

        # Check for aliasing tags
        if self.is_timing_solution_aliased() is not None and self.is_timing_solution_aliased():
            tags.append("__aliasing")

        return tags
    
    def get_preview_residual_data(self, min_height=3):
        timing_info = self.last_timing_info

        if len(timing_info["notes"]["fitted_mjds"]) == 0:
            return []

        # Prepare data
        residual_data = []
        for i in range(len(timing_info["notes"]["fitted_mjds"])):
            residual_data.append([
                timing_info["residuals"]["val"][i] + timing_info["residuals"]["err"][i], 
                timing_info["residuals"]["val"][i] - timing_info["residuals"]["err"][i], 
                timing_info["notes"]["fitted_mjds"][i]
            ])

        # Get max and min for vertical and horizontal lines
        residual_data = np.array(residual_data)
        vert_max = np.max(residual_data[:, 0])
        vert_min = np.min(residual_data[:, 1])
        hori_max = np.max(residual_data[:, 2])
        hori_min = np.min(residual_data[:, 2])

        # Normalize data into percentage for plotting
        residual_data[:, 0] = (residual_data[:, 0] - vert_min)
        residual_data[:, 0] = residual_data[:, 0] / (vert_max - vert_min) * 100 if vert_max - vert_min != 0 else 50
        residual_data[:, 1] = (residual_data[:, 1] - vert_min)
        residual_data[:, 1] = residual_data[:, 1] / (vert_max - vert_min) * 100 if vert_max - vert_min != 0 else 50
        residual_data[:, 2] = (residual_data[:, 2] - hori_min)
        residual_data[:, 2] = residual_data[:, 2] / (hori_max - hori_min) * 100 if hori_max - hori_min != 0 else 50

        return residual_data


    def get_parfile(self, derived_params=False):
        parfile = self.last_timing_info["notes"]["fitted_parfile"]
        # parfile = "\n".join([line for line in parfile.split("\n") if not line.startswith("#")])

        if derived_params:
            if len(self.get_summary().split("Derived Parameters")) > 1:
                derived_params = "Derived Parameters" + self.get_summary().split("Derived Parameters")[1]
                derived_params = "\n".join(["# " + line for line in derived_params.split("\n") if line.strip() != ""])
                parfile += "\n" + derived_params

        return parfile
    
    def get_timfile(self):
        return self.db.create_timfile()
    
    def get_ephms(self):
        return self.last_timing_info["fitted_params"]
    
    def get_summary(self):
        return self.last_timing_info["notes"]["fitted_summary"]

    def get_diagnostic_pdf_base64(self):
        with open(self.pdf, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
        
    def get_config(self):
        return self.db.get_all_config()
    
    def get_checker_warnings(self):
        # Get warnings from checker
        warnings = None
        pickle_path = os.path.join(self.source_dir, "checker_results.pkl")

        #Use checker pickle if available
        try:
            if os.path.exists(pickle_path):
                with open(pickle_path, "rb") as f:
                    # Read pickle
                    warnings, timestamp = checker_pickle.load(f)

                    # Check if timestamp is older than the last timing info
                    if timestamp < self.last_timing_info["timestamp"]:
                        raise ValueError("Checker pickle is outdated.")

                    print("Loaded checker results from pickle.")
            else:
                raise FileNotFoundError(f"Checker pickle not found at {pickle_path}.")
        except Exception as e:
            print(f"{e} Re-running checker.")
            warnings = checker(psr_dir=self.source_dir, db_hdl=self.db).check()

        warnings_formatted = []
        for checker_module in warnings.keys():
            for key in warnings[checker_module].keys():
                if warnings[checker_module][key]["level"] > 0:
                    warnings_formatted.append(warnings[checker_module][key])

        # Sort warnings by level (higher level first)
        warnings_formatted = sorted(warnings_formatted, key=lambda x: x["level"], reverse=True)
                
        return warnings_formatted
    
    def get_processing_log(self, to_json=True):
        if not os.path.exists(self.logfile):
            if to_json:
                return '["No log file available."]'
            return "No log file available."
        
        with open(self.logfile, "r") as f:
            if to_json:
                return json.dumps(f.readlines())
            return f.read()
        
    def get_profile_mjds(self):
        mjds = {}
        obs_mjds = self.last_timing_info["obs_mjds"]
        obs_filenames = self.last_timing_info["files"]

        for i, mjd in enumerate(self.last_timing_info["obs_mjds"]):
            if utils.mjd_to_datetime(mjd, utc=False).strftime("%Y.%m") not in mjds:
                mjds[utils.mjd_to_datetime(mjd, utc=False).strftime("%Y.%m")] = []

            mjds[utils.mjd_to_datetime(mjd, utc=False).strftime("%Y.%m")].append({
                "mjd": mjd,
                "day": utils.mjd_to_datetime(mjd, utc=False).strftime("%d"),
                "filename": obs_filenames[i]
            })

            # sort by mjd 
            mjds[utils.mjd_to_datetime(mjd, utc=False).strftime("%Y.%m")] = sorted(
                mjds[utils.mjd_to_datetime(mjd, utc=False).strftime("%Y.%m")], 
                key=lambda x: x["mjd"], 
                reverse=False
            )

        # sort by month lastest first
        mjds = {k: mjds[k] for k in sorted(mjds.keys(), reverse=True)}

        return mjds
    
    def get_profile_data(self, filename):
        return self.db.get_archive_info_by_filename(filename)
    
    def get_latest_profile(self, xy=False, rotate=0, normalize=True):
        # Last archive info
        last_archive_info = self.last_archive_info

        # Sanity check
        if last_archive_info is None or "psr_amps" not in last_archive_info:
            last_archive_info = {
                "psr_amps": []
            }

        # Center profile if needed
        amp = last_archive_info["psr_amps"]
        
        if normalize and len(amp) > 0:
            amp = normalize_profile(amp)

        if rotate != 0 and len(amp) > 0:
            amp = np.roll(amp, int(len(amp)*rotate)).tolist()

        if xy:
            x = np.linspace(0, 1, len(amp)) - rotate
            return {"x": x.tolist(), "y": amp}
        
        return amp
    
    def get_profile_template(self, xy=False, rotate=0, normalize=True):
        # Get template from config
        template = self.db.get_config("__template:amps")

        # Sanity check
        if template is None or len(template) == 0:
            template = []
        else:
            template = json.loads(template)

        # Normalize template if needed
        if normalize and len(template) > 0:
            template = normalize_profile(template)

        # Center template if needed
        if rotate != 0 and len(template) > 0:
            template = np.roll(template, int(len(template)*rotate)).tolist()

        if xy:
            x = np.linspace(0, 1, len(template)) - rotate
            return {"x": x.tolist(), "y": template}
        
        return template

    def get_aliasing_factor(self, absolute_value=False):
        factor = self.last_aliasing_info["alias_factor"]
        return int(abs(factor)) if absolute_value else int(factor)

    def is_timing_solution_aliased(self):
        # Return None if there is no aliasing information
        if self.last_aliasing_info["timestamp"] == 0:
            return None

        # Return None if no aliasing diagnostics had been created
        if not os.path.exists(self.dealias_diagnostic):
            return None
        
        return self.last_aliasing_info["alias_factor"] != 0

    def is_recently_dealiased(self):
        return time.time() - self.last_aliasing_info["timestamp"] < 7 * 24 * 60 * 60  # 7 days in seconds

    def cache_stacked_profile_and_pointing_positions(self, prof_length=1024):
        # Get profiles from database
        archive_info = self.db.get_all_archive_info()

        # Resize profiles
        stacked_profile = []
        pointing_positions = {}
        for archive in archive_info:
            this_amps = archive["psr_amps"]
            
            # Resize if needed
            if len(this_amps) != prof_length:
                this_amps = self.resize_1d_array(this_amps, prof_length)

            # Normalize
            this_amps = np.array(this_amps)
            this_amps -= np.mean(this_amps)
            this_amps /= np.std(this_amps) if np.std(this_amps) != 0 else 1

            stacked_profile.append(this_amps)

            # Get pointing position
            this_rcvr = archive["notes"]["rcvr"]
            this_epoch = archive["notes"]["init_epoch"]
            this_ra_deg = archive["notes"]["ra_deg"]
            this_dec_deg = archive["notes"]["dec_deg"]
            if this_rcvr not in pointing_positions:
                pointing_positions[this_rcvr] = {"ra_deg": 3.33, "dec_deg": 3.33, "epoch": 0}
            if this_epoch > pointing_positions[this_rcvr]["epoch"]:
                pointing_positions[this_rcvr]["ra_deg"] = this_ra_deg
                pointing_positions[this_rcvr]["dec_deg"] = this_dec_deg
                pointing_positions[this_rcvr]["epoch"] = this_epoch
                pointing_positions[this_rcvr]["rcvr"] = this_rcvr

            # Remove placeholder values (3.33, 3.33)
            if pointing_positions[this_rcvr]["ra_deg"] == 3.33 and pointing_positions[this_rcvr]["dec_deg"] == 3.33:
                del pointing_positions[this_rcvr]

        # Stack profiles
        if len(stacked_profile) > 0:
            stacked_profile = np.mean(np.array(stacked_profile), axis=0).tolist()
        else:
            stacked_profile = [0] * prof_length

        # Sort pointing positions by receiver name alphabetically
        pointing_positions = dict(sorted(pointing_positions.items(), key=lambda item: item[0]))

        # Format pointing positions into a list of dicts
        pointing_positions = [pointing_positions[rcvr] for rcvr in pointing_positions]

        # Cache stacked profile and pointing positions
        self.stacked_profile = stacked_profile
        self.pointing_positions = pointing_positions

        return stacked_profile, pointing_positions
    
    def get_stacked_profile(self, xy=False, rotate=0, normalize=True):
        # Get stacked profile if not already loaded
        if self.stacked_profile == [] or self.stacked_profile is None:
            self.cache_stacked_profile_and_pointing_positions()

        # Rotate stacked profile if needed
        profile = self.stacked_profile
        if rotate != 0 and len(self.stacked_profile) > 0:
            profile = np.roll(profile, int(len(profile)*rotate)).tolist()

        if normalize and len(profile) > 0:
            profile = normalize_profile(np.array(profile))

        if xy:
            x = np.linspace(0, 1, len(profile)) - rotate
            return {"x": x.tolist(), "y": profile}

        return profile

    def get_pointing_positions(self):
        # Get pointing positions if not already loaded
        if self.pointing_positions == [] or self.pointing_positions is None:
            self.cache_stacked_profile_and_pointing_positions()

        return self.pointing_positions

    def get_source_position_error(self):
        raj_err = 0.5
        decj_err = 0.5 

        parfile = self.get_parfile()
        for line in parfile.split("\n"):
            if line.startswith("RAJ"):
                if len(line.split()) == 4:
                    raj_err = float(line.split()[3]) / 3600
            if line.startswith("DECJ"):
                if len(line.split()) == 4:
                    decj_err = float(line.split()[3]) / 3600

        return {"RAJ": raj_err, "DECJ": decj_err}

    def get_stacked_data(self, axis):
        if not os.path.exists(self.dealias_stack_file):
            return None

        # Load the stacked data from the file
        stacked_data = StackedData.load(self.dealias_stack_file)
        stacked_data.scrunch(axis=1)

        # Averages to get stacked phase and stacked frequencies 
        data = None
        if axis == "time":
            stacked_data.scrunch(axis=2) # freq scrunch
            data = stacked_data.get_data(normalize=True)[:, 0, 0, :]
        elif axis == "freq":
            stacked_data.scrunch(axis=0) # time scrunch
            data = stacked_data.get_data(normalize=True)[0, 0, :, :]
        else:
            raise ValueError("Invalid axis specified. Must be 'time' or 'freq'.")

        return utils.numpy_to_native({
            "data": data.tolist(),
            "metadata": {
                "freq_hi": stacked_data.meta.freq_hi,
                "freq_lo": stacked_data.meta.freq_lo, 
                "n_days": len(stacked_data.meta.input_files)
            }, 
            "exposure": stacked_data.expos.tolist()
        })

    def get_dealiased_parfile(self, initial=False):
        path = self.dealias_parfile_initial if initial else self.dealias_parfile_dealiased
        if not os.path.exists(path):
            return None
        return open(path, 'r').read()

    def simbad_query(self, ra, dec, radius=0.5, timeout=10):
        def parse_coord(coord):
            # split coord
            coord = coord.split(" ")
            ra_h = coord[0]
            ra_m = coord[1]
            ra_s = coord[2]
            dec_d = coord[3]
            dec_m = coord[4]
            dec_s = coord[5]

            # convert to deg
            ra = (float(ra_h) + float(ra_m)/60 + float(ra_s)/3600) * 15
            dec = float(dec_d) + float(dec_m)/60 + float(dec_s)/3600

            return ra, dec
            

        api = "https://simbad.cds.unistra.fr/simbad/sim-coo?output.format=ASCII&Coord=%RA%+%DEC%&Radius=%RADIUS%&Radius.unit=deg"
        api = api.replace("%RA%", str(ra)).replace("%DEC%", str(dec)).replace("%RADIUS%", str(radius))
        table_raw = requests.get(api, timeout=timeout).text
        
        table = {}
        for line in table_raw.split("\n"):
            if " # |" in line:
                for key in line.split("|"):
                    table[key.strip()] = []
            elif "|" in line and "----" not in line and table != {}:
                for i, value in enumerate(line.split("|")):
                    table[list(table.keys())[i]].append(value.strip())
        

        if table == {}:
            return []
        
        table_formatted = []
        for i in range(len(table[list(table.keys())[0]])):
            row = {}
            for key in table.keys():
                if "coord" in key.lower():
                    row["coord"] = table[key][i]
                if "ident" in key.lower():
                    row["ident"] = table[key][i]
                if "dist" in key.lower():
                    row["dist"] = table[key][i]
                if "typ" in key.lower():
                    row["type"] = table[key][i]
                
            name = row["ident"]
            ra, dec = parse_coord(row["coord"])
            radius = 0.01
            notes = f"Type: {row['type']}"
            dist = float(row["dist"]) / 3600 # convert to deg

            table_formatted.append({
                'name': name,
                'ra': ra,
                'dec': dec,
                'radius': radius,
                'notes': notes,
                'catalog': 'SIMBAD Query', 
                "distance": dist
            })

            return table_formatted

    def source_coincidence_query(self, ra, dec, radius=0.5, data=None, simbad=True):
        def distance(ra1, dec1, ra2, dec2):
            ra1 = np.radians(ra1)
            dec1 = np.radians(dec1)
            ra2 = np.radians(ra2)
            dec2 = np.radians(dec2)

            return float(np.degrees(np.arccos(np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2))))
        
        sources = []
        self.source_coincidences_catalogs = []

        if data is None:
            data = json.loads(
                open(os.path.dirname(__file__) + "/../data/source_coincidence_data.json", "r").read()
            )
        self.source_coincidences_catalogs = data["catalogs"]

        # initialize kd-tree
        tree = KDTree(data["kdt_index"])

        # query all
        idx = tree.query_ball_point([ra, dec], radius)

        print(f"Found {len(idx)} sources within {radius} deg of ({ra}, {dec})")
        for i in idx:
            sources.append(data["sources"][i])
            sources[-1]["distance"] = distance(ra, dec, sources[-1]["ra"], sources[-1]["dec"])

        # simbad query
        if simbad:
            try:
                sources += self.simbad_query(ra, dec, radius)
                self.source_coincidences_catalogs.append("SIMBAD Query")
                print(f"Found {len(sources)} sources in total with SIMBAD Query")
            except Exception as e:
                print(f"SIMBAD query failed: {e}")

        # sort by distance
        sources = sorted(sources, key=lambda x: x["distance"])

        # # get most frequent catalog name
        # source_counts = {}
        # most_frequent_catalog = "SIMBAD Query"
        # for source in sources:
        #     if source["catalog"] not in source_counts:
        #         source_counts[source["catalog"]] = 0
        #     source_counts[source["catalog"]] += 1
            
        # if source_counts != {}:
        #     most_frequent_catalog = max(source_counts, key=source_counts.get)
        # print(f"Most frequent catalog: {most_frequent_catalog}")

        # return sources, most_frequent_catalog

        # Make sure values are not nan
        for source in sources:
            for key in source.keys():
                if source[key] is None or (isinstance(source[key], float) and np.isnan(source[key])):
                    source[key] = "N/A"

        # get nearest source
        nearest_source_catalog = "SIMBAD Query"
        if len(sources) > 0:
            nearest_source_catalog = sources[0]["catalog"]

        return sources, nearest_source_catalog

    def resize_1d_array(self, array, new_size):
        return np.interp(
            np.linspace(0, len(array) - 1, new_size),
            np.arange(len(array)),
            array
        )
        

    def is_solution_reliable(self):
        if max(self.last_timing_info["notes"]["fitted_mjds"]) - min(self.last_timing_info["notes"]["fitted_mjds"]) < 90:
            return False
        
        if self.last_timing_info["fitted_params"]["F1"] >= 0:
            return False
    
        return True