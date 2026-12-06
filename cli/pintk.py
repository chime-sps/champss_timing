import subprocess

class PintkUtils:
    def __init__(self, psr_info):
        self.psr_info = psr_info
        self.source = psr_info.source
        self.sourcedb = psr_info.sourcedb

    def create_parfile(self, initial=False, dealiased=False, par_mjd=None):
        if (initial and dealiased) or (par_mjd is not None and (initial or dealiased)):
            raise ValueError("Cannot use both initial and dealiased parfiles at the same time or with par_mjd specified.")

        if dealiased:
            with open(self.source.paths.dealiased_parfile, 'r') as f:
                return f.read()

        # Initial parfile, the parfile fitted on par_mjd (otherwise the latest one fitted before it), or the latest fitted parfile
        return self.psr_info.get_parfile(initial=initial, mjd=par_mjd)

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