import json
import os

from ..utils.logger import logger
from ..utils.utils import utils
from ..datastores.database import database
from ..io.archive import ArchiveReader

def load_template(template):
    """Helper function to load template and compute md5"""

    # Read template
    profile_template = ArchiveReader(template)
    amps = profile_template.get_amps(tolist=True)

    # Compute md5
    md5 = utils.get_md5sum(template)
    

    return {
        "amps": amps, 
        "md5": md5
    }

def load_parfile(parfile):
    """Helper function to load parfile text and compute md5"""

    # Read parfile (keep line endings as they are)
    with open(parfile, "r", newline="") as f:
        text = f.read()

    return {
        "text": text, 
        "md5": utils.get_md5sum(parfile)
    }

def write_parfile(text, parfile):
    """Helper function to write parfile text to a file"""

    # newline="" to keep line ending as they are so that the md5 remains consistent
    # ^ we need this when writing initial parfiles since we compare their md5 with the one in the database
    with open(parfile, "w", newline="") as f:
        f.write(text)

class config():
    def __init__(self, path=False, template=False, logger=logger(), db_path=None, db_hdl=None):
        self.db_hdl = db_hdl
        self.db_path = db_path
        self.logger = logger
        self.data = {
            "settings": {
                "fit_every_n_days": 1, # number of toas fitting every iteration
                "n_initial_toas": 2, # number of initial toas to start timing with
                "reset_params": True, # whether to reset parameters before fitting
                "fit_params": ["F0", "F1", "RAJ", "DECJ"], # list of parameters to fit
                "use_filters": [], # list of filters to apply (see pipecore/filters.py)
                "use_quality_checks": [], # list of quality checks to apply
            }, 
            "ignore_mjds": {
                "earlier_than": 0, # ignore mjds earlier than this value
                "later_than": 999999, # ignore mjds later than this value
            }, 
            "metadata": {
                "tag": "untagged" # metadata tag for the configuration
            }, 
            "dealiasing": {
                "n_subints": 8, # number of sub-integrations
                "min_snr_per_subint": 15.0, # minimum SNR per sub-integration
                "max_n_files": 200, # maximum number of files to cap
                "n_bins": 128, # number of profile bins
                "n_freqs": 256, # number of frequency channels
                "recent_threshold": 90 * 24 * 3600, # threshold for recent data in seconds
            }
        }

        # load config file
        if path is not False:
            if os.path.exists(path):
                self.load(path, template=template)
            else:
                self.logger.warning(f"Config file '{path}' does not exist. Using default config.")

        # check database connection
        if self.db_hdl is None and self.db_path is None:
            raise Exception("Either db_hdl or db_path must be provided.")
        
        # create database connection
        if self.db_path is not None:
            self.db_hdl = database(self.db_path)
            self.db_hdl.initialize()

        # Sync to database and make sure the config matches the first time the timing was started
        self.sync_to_db()

    def load(self, path, template=False):
        # If template is not provided, assuming under the same directory as this file
        if template is False:
            template = os.path.join(os.path.dirname(__file__), "paas.std")

        # Make sure the template file exists
        if not os.path.exists(template):
            self.logger.error(f"Template file '{template}' does not exist. Please provide a valid template file.")
            raise FileNotFoundError(f"Template file '{template}' does not exist.")

        # Load template
        try:
            template_info = load_template(template)
        except FileNotFoundError:
            self.logger.error(f"Failed to load template file '{template}'.")
            raise

        # Load config file
        with open(path, "r") as file:
            self.data_loaded = json.load(file)
            self.logger.info("Config file loaded.")
            
        # Load user-defined config
        for key in self.data_loaded:
            if key not in self.data:
                raise ValueError(f"Unknown key '{key}' in config file.")

            for sub_key in self.data_loaded[key]:
                if sub_key not in self.data[key]:
                    self.logger.warning(f"Unknown sub-key '{sub_key}' in config file.")
                    continue

                self.data[key][sub_key] = self.data_loaded[key][sub_key]
                self.logger.info(f"Set '{key}.{sub_key}' to '{self.data[key][sub_key]}'.")

        # Load standard profile template
        self.data["__template"] = template_info
        self.logger.info(f"Loaded profile template from '{template}'")
                
    def to_dict(self):
        return self.data

    def compare_config(self, config1, config2):
        whitelist = ["dealiasing"]
        # Compare user-defined configs
        for key in config1:
            if key.startswith("__"):
                # Skip internal keys that start with "__"
                continue
            
            if key in whitelist:
                # Skip keys that are in the whitelist
                continue

            if key not in config2:
                return False

            for sub_key in config1[key]:
                if sub_key not in config2[key]:
                    return False

                if config1[key][sub_key] != config2[key][sub_key]:
                    return False

        # Compare md5 sums of the template profile
        if "__template" in config1 and "__template" in config2:
            if "md5" in config1["__template"] and "md5" in config2["__template"]:
                if config1["__template"]["md5"] != config2["__template"]["md5"]:
                    return False
            else:
                self.logger.warning("Template md5 sum not found in one of the configs. Assuming they match.")
        else:
            self.logger.warning("Template not found in one of the configs. Assuming they match.")

        return True

    def check_no_missing_param(self, db_config, loaded_config):
        for key in loaded_config:
            if key not in db_config:
                return False

            for sub_key in loaded_config[key]:
                if sub_key not in db_config[key]:
                    return False

        return True

    def sync_to_db(self):
        db_config = self.db_hdl.get_all_config()

        if db_config == {} or self.check_no_missing_param(db_config, self.data) == False:
            self.logger.success("No config found in database or config file has more parameters than database. Inserting config to database.")
            self.db_hdl.insert_config(self.data)
        else:
            if not self.compare_config(self.data, db_config):
                self.logger.error("Config file and database config do not match. This may be due to a change in the config file after the timing was first started. Please resolve this issue manually.")
                self.logger.error("If the template (paas.std) was replaced on purpose, run the update tool (python champss_timing update --psr <psr>) to apply it.")
                self.logger.error("Local config:")
                self.logger.error(self.data, layer=1)
                self.logger.error("Database config:")
                self.logger.error(db_config, layer=1)
                raise Exception("Config file and database config do not match. ")
        