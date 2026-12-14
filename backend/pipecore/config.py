import json
import os

from ..utils.logger import logger
from ..utils.utils import utils
from ..datastores.database import database
from ..io.archive import ArchiveReader

def load_template(template):
    """Helper function to load template and compute md5"""

    # Read template
    # ^ the template is dedispersed when loaded (ArchiveReader's default). This behaviour is different from pipeline v2 which loaded it with dedisperse=False. 
    # ^ the difference is negligible on a 1D profile (~2e-8 in amps, ~1e-7 relative in the matched filter SNRs computed from them). 
    # ^ I think dedisperse=True is the correct choice for our use case. 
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
    # Settings that must stay the same since they were recorded in the database (the data in the database depends on them)
    # - "update": True if changing it requires reprocessing all archives (the update tool wipes the recorded value so that the new one is recorded by the next run)
    #             False if it is only used when timing starts from scratch (the recorded value is replaced whenever there is no timing info)
    checklist = [
        {
            "key": ["settings", "use_filters"],
            "update": True,
            "message": "Filters are applied when archives are preprocessed, so the existing TOAs were made with the recorded filters. "
        },
        {
            "key": ["ignore_mjds", "earlier_than"],
            "update": True,
            "message": "It sets the start of the data used for timing, so the existing timing info includes observations it would now ignore. "
        },
        {
            "key": ["settings", "n_initial_toas"],
            "update": False,
            "message": "It is only used when timing starts from scratch (kept fixed for reproducibility). To use the new value, restart timing from scratch (e.g., `python champss_timing truncate --psr <psr>` removes all timing info). "
        }
    ]

    # Settings that are no longer used: {(key, sub_key): (the value the pipeline now always behaves as, message)}
    # ^ they are ignored when loading a config file (with a warning only if the file sets a different value)
    retired = {
        ("settings", "fit_every_n_days"): (1, "Timing always adds one observation MJD at a time (see TimingPipeline.get_next_mjds). ")
    }

    @staticmethod
    def wipe_checklist_values(db_hdl):
        """
        Remove the recorded values of the settings in the checklist that require reprocessing all archives (i.e., these with update=True above). 
        """
        db_hdl.remove_config([":".join(item["key"]) for item in config.checklist if item["update"]])

    def __init__(self, path=False, logger=logger(), db_path=None, db_hdl=None, sync=True):
        """
        Timing config (settings from the config file, with defaults for the missing ones).

        Parameters:
        - path: Path to the config file (False to use the defaults).
        - logger: Logger instance.
        - db_path / db_hdl: Database to sync the config with (one of them is required if sync is True).
        - sync: Whether to check the config against the database and record it there (see sync_to_db).
        """

        self.db_hdl = db_hdl
        self.db_path = db_path
        self.logger = logger
        self.data = {
            "settings": {
                "n_initial_toas": 2, # number of initial toas to start timing with
                "reset_params": False, # whether to reset parameters before fitting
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
                self.load(path)
            else:
                self.logger.warning(f"Config file '{path}' does not exist. Using default config.")

        if not sync:
            return

        # check database connection
        if self.db_hdl is None and self.db_path is None:
            raise Exception("Either db_hdl or db_path must be provided.")
        
        # create database connection
        if self.db_path is not None:
            self.db_hdl = database(self.db_path)
            self.db_hdl.initialize()

        # Sync to database and make sure the settings in the checklist did not change since they were recorded
        self.sync_to_db()

    def load(self, path):
        # Load config file
        with open(path, "r") as file:
            self.data_loaded = json.load(file)
            self.logger.info("Config file loaded.")
            
        # Load user-defined config
        for key in self.data_loaded:
            if key not in self.data:
                raise ValueError(f"Unknown key '{key}' in config file.")

            for sub_key in self.data_loaded[key]:
                # Settings that are no longer used (ignored; warn only if set to something other than the fixed behavior)
                if (key, sub_key) in self.retired:
                    fixed_value, message = self.retired[(key, sub_key)]
                    if self.data_loaded[key][sub_key] != fixed_value:
                        self.logger.warning(f"'{key}.{sub_key}' in config file is no longer used and is ignored ({self.data_loaded[key][sub_key]} -> {fixed_value}). {message}")
                    continue

                if sub_key not in self.data[key]:
                    self.logger.warning(f"Unknown sub-key '{sub_key}' in config file.")
                    continue

                self.data[key][sub_key] = self.data_loaded[key][sub_key]
                self.logger.info(f"Set '{key}.{sub_key}' to '{self.data[key][sub_key]}'.")
                
    def to_dict(self):
        return self.data

    def get_checklist_changes(self, db_config, has_timing_info=True):
        """
        Get the settings in the checklist that differ from the ones recorded in the database.

        Parameters:
        - db_config: Config recorded in the database (database.get_all_config()).
        - has_timing_info: Whether the database has timing info (settings only used when starting from scratch are not checked otherwise).

        Returns:
        - List of (checklist item, recorded value, current value).
        """

        changes = []
        for item in self.checklist:
            key, sub_key = item["key"]

            # Not recorded yet (e.g., first run, or wiped by the update tool)
            if sub_key not in db_config.get(key, {}):
                continue

            # Only used when timing starts from scratch, so it can change while there is no timing info
            if not item["update"] and not has_timing_info:
                continue

            if db_config[key][sub_key] != self.data[key][sub_key]:
                changes.append((item, db_config[key][sub_key], self.data[key][sub_key]))

        return changes

    def sync_to_db(self):
        db_config = self.db_hdl.get_all_config()
        has_timing_info = len(self.db_hdl.get_all_timing_info()) > 0

        # Settings in the checklist must not change since they were recorded
        changes = self.get_checklist_changes(db_config, has_timing_info=has_timing_info)
        for item, recorded, current in changes:
            self.logger.error(f"'{'.'.join(item['key'])}' in the config file ({current}) differs from the one recorded in the database ({recorded}). {item['message']}")
            if item["update"]:
                self.logger.error("To apply the new value, run the update tool (`python champss_timing update --psr <psr>`) to reprocess all archives, or revert the change in the config file. ", layer=1)
            else:
                self.logger.error("Otherwise, revert the change in the config file. ", layer=1)
        if len(changes) > 0:
            raise Exception(f"Config settings changed since they were recorded in the database: {', '.join('.'.join(item['key']) for item, _, _ in changes)}")

        # Record the current config (settings not in the checklist always follow the config file)
        self.db_hdl.insert_config(self.data)
