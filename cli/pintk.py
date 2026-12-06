import subprocess
from backend.datastores.database import database

class PintkUtils:
    def __init__(self, source, sourcedb):
        self.source = source
        self.sourcedb = sourcedb

    def create_parfile(self, initial=False, dealiased=False, par_mjd=None):
        if (initial and dealiased) or (par_mjd is not None and (initial or dealiased)):
            raise ValueError("Cannot use both initial and dealiased parfiles at the same time or with par_mjd specified.")

        if initial:
            initial_parfile = self.sourcedb.get_initial_parfile()
            if initial_parfile is None:
                raise ValueError("No initial parfile is recorded in the database.")
            return initial_parfile["text"]

        if dealiased:
            with open(self.source.paths.dealiased_parfile, 'r') as f:
                return f.read()

        if par_mjd is not None:
            # Get all the parfiles indexed by their latest observation MJD
            parfile_idx_by_mjd = {}
            for this_info in self.sourcedb.get_all_timing_info():
                parfile_idx_by_mjd[max(this_info["obs_mjds"])] = this_info["notes"]["fitted_parfile"]

            # Find the parfile with the closest MJD to the specified par_mjd
            closest_mjd = min(parfile_idx_by_mjd.keys(), key=lambda x: abs(x - par_mjd))
            print(f"Using parfile closest to MJD {par_mjd}: {parfile_idx_by_mjd[closest_mjd]}")

            return parfile_idx_by_mjd[closest_mjd]

        return self.sourcedb.get_all_timing_info()[-1]["notes"]["fitted_parfile"]

    def create_timfile(self, mjd_range=[0, 1e32], add_rcvr_flag=True):
        timfiles = ""

        if not isinstance(mjd_range, list) or len(mjd_range) != 2:
            raise ValueError("mjd_range must be a list of two values [start_mjd, end_mjd].")

        for toa in self.sourcedb.get_all_toas():
            # Skip TOAs with empty raw_tim field
            if toa['raw_tim'].strip() == "":
                continue

            # Check if the TOA is within the specified MJD range
            if toa['toa'] < mjd_range[0] or toa['toa'] > mjd_range[1]:
                continue

            # Add the raw_tim value to the timfiles string
            timfiles += f" {toa['raw_tim']}"

            # Add receiver flag if requested and available
            if add_rcvr_flag:
                if 'rcvr' in toa['notes']:
                    timfiles += f" -rcvr {toa['notes']['rcvr']}"
                else:
                    print(f"Warning: Receiver information not found for TOA with MJD {toa['toa']}.")

            timfiles += f" \n"

        return timfiles.strip()

    def write_parfile(self, path, use_initial=False, use_dealiased=False, par_mjd=None):

        parfile_content = self.create_parfile(initial=use_initial, dealiased=use_dealiased, par_mjd=par_mjd)
        with open(path, 'w') as parfile:
            parfile.write(parfile_content)

    def write_timfile(self, path, mjd_range=[0, 1e32], add_rcvr_flag=True):
        timfile_content = self.create_timfile(mjd_range, add_rcvr_flag)
        with open(path, 'w') as timfile:
            timfile.write(timfile_content)

    def run_pintk(self, parfile_path, timfile_path):
        try:
            subprocess.run(["pintk", parfile_path, timfile_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error starting pintk: {e}")