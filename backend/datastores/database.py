import sqlite3
import time
import json
import shutil
import os
import copy

from ..utils.utils import utils
from ..utils.logger import logger

def _timing_info_cut_index(timing_info, mjd, equal_goes_before):
    """
    Index of the first timing info (by timestamp) that is after the given MJD, i.e., whose latest MJD is > mjd
    (equal_goes_before=True) or >= mjd (equal_goes_before=False). len(timing_info) if there is none.
    Everything from this entry onwards (by timestamp) is "after" the MJD, everything before it is "before" the MJD.
    """

    for i, info in enumerate(timing_info):
        if info["mjd"] is None: # no observation (should not happen), never a cut point
            continue
        if info["mjd"] > mjd or (not equal_goes_before and info["mjd"] == mjd):
            return i

    return len(timing_info)

def get_timing_info_before_mjd(timing_info, mjd, inclusive=False):
    """
    Get the timing info before the given MJD following the steps:
    1. Find the index of the first timing info whose latest MJD is after the given MJD (or on/after if inclusive=False).
    2. Return all timing info before this index. The timing info is sorted by timestamp, so this effectively returns the timing 
    history up to the first timing info after the given MJD.

    How does this different from simply filtering timing info by MJD?

    The timing info is not necessarily written in the order of increasing MJDs (as of pipeline v3). We could have backfilled timing 
    info with earlier MJDs appearing after later ones. This behavior makes it necessary to split the timing info by timestamp rather 
    than simply filtering by MJD.

    Parameters
    ----------
    timing_info : list
        All timing info ordered by timestamp (i.e., database.get_all_timing_info()).
    mjd : float
        The MJD to split at.
    inclusive : bool
        Whether the timing info whose latest MJD equals mjd are included (i.e., before the MJD).

    Returns
    -------
    list
        Timing info before the MJD (ordered by timestamp).
    """

    return timing_info[:_timing_info_cut_index(timing_info, mjd, equal_goes_before=inclusive)]

def get_timing_info_after_mjd(timing_info, mjd, inclusive=True):
    """
    Get the timing info after the given MJD following the steps:
    1. Find the index of the first timing info whose latest MJD is after the given MJD (or on/after if inclusive=True).
    2. Return all timing info from this index onwards. The timing info is sorted by timestamp, so this effectively returns the timing 
    history from the first timing info after the given MJD.

    How does this different from simply filtering timing info by MJD?

    The timing info is not necessarily written in the order of increasing MJDs (as of pipeline v3). We could have backfilled timing 
    info with earlier MJDs appearing after later ones. This behavior makes it necessary to split the timing info by timestamp rather 
    than simply filtering by MJD.

    Parameters
    ----------
    timing_info : list
        All timing info ordered by timestamp (i.e., database.get_all_timing_info()).
    mjd : float
        The MJD to split at.
    inclusive : bool
        Whether the timing info whose latest MJD equals mjd are included (i.e., after the MJD).

    Returns
    -------
    list
        Timing info after the MJD (ordered by timestamp).
    """

    return timing_info[_timing_info_cut_index(timing_info, mjd, equal_goes_before=not inclusive):]

def format_notes(data, defaults):
    """
    Format the notes dictionary by merging it with the default values.

    Args:
        data (dict): The input notes data.
        defaults (dict): The default notes structure.

    Returns:
        dict: The formatted notes dictionary.
    """

    formatted = copy.deepcopy(defaults)

    if data is None:
        return formatted
    
    formatted.update(data)

    return formatted

def quicklook_db(db_path):
    """
    Quicklook at what's in a timing database. 

    Parameters
    ----------
    db_path : str
        Path to the timing database.

    Returns
    -------
    tuple
        (number of timing entries, latest fitted MJD, dictionary of the updates recorded)
        Returns None if the database does not exist.
    """

    # Check if database exists
    if db_path is None or not os.path.isfile(db_path):
        return None

    # Read timing info
    with database(db_path, readonly=True) as db:
        timing_info = db.get_all_timing_info()

    # Number of timing info
    n_timing_info = len(timing_info)

    # Check what snapshots have been used by the timing entries
    all_mjds, used_by = [], {}
    for info in timing_info:
        # Get the mjd of this entry
        this_mjd = None
        if len(info["obs_mjds"]) > 0:
            this_mjd = max(info["obs_mjds"])
            all_mjds.append(this_mjd)

        # Check if there's anything related to an update backup
        update = info["notes"].get("update")
        if isinstance(update, dict) and update.get("backup"):
            used_by[os.path.basename(update["backup"])[:-len(".zip")]] = (update.get("kind"), this_mjd)

    # Get latest mjd
    latest_mjd = None
    if len(all_mjds) > 0:
        latest_mjd = max(all_mjds)

    return {
        "n_timing_info": n_timing_info,
        "latest_mjd": latest_mjd,
        "used_by": used_by
    }

class database:
    """
    Database structure:
    ---
    Table: info
    Columns: version
    ---
    Table: timing_info
    Columns: timestamp, files, obs_mjds, unfreeze_params, residuals, chi2, chi2_reduced, fitted_params, notes
    timestamp unique
    ---
    Table: toas
    Columns: timestamp, filename, freq, toa, toa_err, telescope, raw_tim, notes
    timestamp unique
    filename unique
    ---
    Table: archive_info
    Columns: timestamp, filename, psr_amps, psr_snr, notes
    timestamp unique
    filename unique
    ---
    Table: dealias_history
    Columns: timestamp, n_stacked, alias_factor, snr_stacked, notes
    timestamp unique
    ---
    Table: config
    Columns: key, value
    key unique
    """
    def __init__(self, psr_db, readonly=False, readonly_tempdir=None, logger=logger()):
        self.version = "1.1"
        self.readonly = readonly
        self.psr_db = None
        self.logger = logger

        if not os.path.exists(os.path.dirname(psr_db)):
            raise Exception(f"Database folder {os.path.dirname(psr_db)} does not exist. Please provide a valid path for psr_db.")
        
        if self.readonly:
            # check if database exists
            if not os.path.exists(psr_db):
                raise Exception(f"Database {psr_db} does not exist. Please provide a valid database file.")

            # copy the database to a temporary file
            if readonly_tempdir is None:
                readonly_tempdir = os.path.dirname(psr_db)
            self.psr_db = os.path.abspath(f"{readonly_tempdir}/{os.path.basename(psr_db)}.readonly{utils.get_rand_string()}.tmp")
            shutil.copyfile(psr_db, self.psr_db)
            self.logger.debug(f"Readonly temporary database created at {self.psr_db}")

            # open the temporary database in readonly mode
            self.conn = sqlite3.connect("file://" + self.psr_db + "?mode=ro", uri=True, check_same_thread=False)
        else:
            self.psr_db = psr_db
            self.conn = sqlite3.connect(self.psr_db)
        self.cur = self.conn.cursor()

    def initialize(self, self_check=True, check_timing_info=True):
        if self.readonly:
            return
        
        if not os.path.exists(self.psr_db):
            self.logger.info(f"Creating database {self.psr_db}")

        # create tables
        self.cur.execute("CREATE TABLE IF NOT EXISTS info (version TEXT)")
        self.cur.execute("CREATE TABLE IF NOT EXISTS timing_info (timestamp INT, files LONGTEXT, obs_mjds LONGTEXT, unfreeze_params LONGTEXT, residuals LONGTEXT, chi2 REAL, chi2_reduced REAL, fitted_params TEXT, notes LONGTEXT)")
        self.cur.execute("CREATE TABLE IF NOT EXISTS toas (timestamp INT, filename TEXT, freq REAL, toa REAL, toa_err REAL, telescope TEXT, raw_tim LONGTEXT, notes LONGTEXT)")
        self.cur.execute("CREATE TABLE IF NOT EXISTS archive_info (timestamp INT, filename TEXT, psr_amps LONGTEXT, psr_snr REAL, notes LONGTEXT)")
        self.cur.execute("CREATE TABLE IF NOT EXISTS dealias_history (timestamp INT, n_stacked INT, alias_factor REAL, snr_stacked REAL, notes LONGTEXT)")
        self.cur.execute("CREATE TABLE IF NOT EXISTS config (key TEXT, value TEXT)")
        
        # create indices
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_timestamp ON toas (timestamp)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_filename ON toas (filename)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_timestamp_timing ON timing_info (timestamp)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_filename_archive ON archive_info (filename)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_timestamp_archive ON archive_info (timestamp)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_timestamp_dealias ON dealias_history (timestamp)")
        self.cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_key_config ON config (key)")

        # insert version
        # self.cur.execute("INSERT INTO info (version) VALUES (?)", (self.version,))
        self.cur.execute("SELECT version FROM info")
        version = self.cur.fetchone()
        if version is None:
            self.cur.execute("INSERT INTO info (version) VALUES (?)", (self.version,))
        
        # check integrity
        if self_check:
            self.self_check(check_timing_info=check_timing_info)

        self.conn.commit()

    def self_check(self, check_timing_info=True):
        # Check if filenames in toas and archive_info are consistent

        ## Get filenames from toas and archive_info
        self.cur.execute("SELECT filename FROM toas")
        toas_filenames = self.cur.fetchall()
        toas_filenames = [filename[0] for filename in toas_filenames]

        ## Get filenames from archive_info
        self.cur.execute("SELECT filename FROM archive_info")
        archive_filenames = self.cur.fetchall()
        archive_filenames = [filename[0] for filename in archive_filenames]

        ## Check if filenames are consistent
        for filename in toas_filenames:
            if filename not in archive_filenames:
                self.logger.warning(f"!!!Filename {filename} in table[toas] but not in table[archive_info]. Removing entry filename={filename} from table[toas]")
                self.cur.execute("DELETE FROM toas WHERE filename = ?", (filename,))
                self.conn.commit()

        for filename in archive_filenames:
            if filename not in toas_filenames:
                self.logger.warning(f"!!!Filename {filename} in table[archive_info] but not in table[toas]. Removing entry filename={filename} from table[archive_info]")
                self.cur.execute("DELETE FROM archive_info WHERE filename = ?", (filename,))
                self.conn.commit()

        # Check if files in timing_info are consistent with filenames in toas (skipped when TOAs are being regenerated, e.g., timing source update)
        if not check_timing_info:
            return

        ## Get filenames from toas and archive_info again (it might have been modified)
        self.cur.execute("SELECT filename FROM toas")
        toas_filenames = self.cur.fetchall()
        toas_filenames = [filename[0] for filename in toas_filenames]

        ## Get files from timing_info
        self.cur.execute("SELECT files FROM timing_info")
        files = self.cur.fetchall()
        files = [json.loads(file[0]) for file in files]

        ## Check if filenames are consistent
        toas_filenames = set(toas_filenames)
        missing_filenames = sorted(set(filename for file in files for filename in file if filename not in toas_filenames))
        if len(missing_filenames) > 0:
            self.logger.error(f"!!!{len(missing_filenames)} filenames in table[timing_info] but not in table[toas]. This might cause issues with plotting and due to errors in the processing. Please resolve this issue manually.")
            self.logger.error(f"The list of missing filenames: ")
            for filename in missing_filenames:
                self.logger.error(filename, layer=1)
    
    def truncate_timing_info(self, show_warning=True):
        if show_warning:
            self.logger.warning("!!!Emptying timing_info table")
            input("Press Enter to continue...")
        self.cur.execute("DELETE FROM timing_info")
        self.conn.commit()

    def truncate_toas(self, show_warning=True):
        if show_warning:
            self.logger.warning("!!!Emptying toas table")
            input("Press Enter to continue...")
        self.cur.execute("DELETE FROM toas")
        self.conn.commit()

    def truncate_archive_info(self, show_warning=True):
        if show_warning:
            self.logger.warning("!!!Emptying archive_info table")
            input("Press Enter to continue...")
        self.cur.execute("DELETE FROM archive_info")
        self.conn.commit()

    def remove_timing_info(self, mjd_later_than, show_warning=True):
        if show_warning:
            self.logger.warning(f"!!!Removing timing_info entries with obs_mjd later than {mjd_later_than}")
            input("Press Enter to continue...")

        # Remove the timing info after the MJD (i.e., from the first one whose latest MJD is later than mjd_later_than, by timestamp)
        for this_info in get_timing_info_after_mjd(self.get_all_timing_info(), mjd_later_than, inclusive=False):
            self.logger.warning(f"Removing timing_info entry with timestamp={this_info['timestamp']}, mjd={this_info['mjd']}")
            self.cur.execute("DELETE FROM timing_info WHERE timestamp = ?", (this_info["timestamp"],))

        self.conn.commit()

    def remove_timing_info_after(self, timestamp, show_warning=True):
        """
        Remove the timing info entries recorded after the given timestamp (i.e., keep the timing history up to the entry with this timestamp).
        """

        if show_warning:
            self.logger.warning(f"!!!Removing timing_info entries recorded after timestamp {timestamp}")
            input("Press Enter to continue...")

        for this_info in self.get_all_timing_info():
            if this_info["timestamp"] > timestamp:
                self.logger.warning(f"Removing timing_info entry with timestamp={this_info['timestamp']}, mjd={this_info['mjd']}")
                self.cur.execute("DELETE FROM timing_info WHERE timestamp = ?", (this_info["timestamp"],))

        self.conn.commit()

    def remove_the_latest_timing_info(self, n=1, show_warning=True):
        if show_warning:
            self.logger.warning(f"!!!Removing the latest {n} timing_info entries")
            input("Press Enter to continue...")

        # The latest n timing info entries by timestamp (a BACKFILL entry has the same MJD as the entry before it)
        timing_info = self.get_all_timing_info()
        if len(timing_info) > n:
            self.logger.debug(f"Removing the latest {n} timing info (latest MJD {timing_info[-1]['mjd']}) so that it will be rerun", layer=1)
            self.remove_timing_info_after(timing_info[-n - 1]["timestamp"], show_warning=False)
        else:
            self.logger.debug("Removing all timing info so that timing will be rerun from scratch", layer=1)
            self.truncate_timing_info(show_warning=False)

    def insert_toa(self, filename, freq, toa, toa_err, telescope, raw_tim, notes, timestamp="auto", commit=True):
        notes = json.dumps(notes)
        
        if timestamp == "auto":
            timestamp = time.time()

        self.cur.execute("INSERT INTO toas (timestamp, filename, freq, toa, toa_err, telescope, raw_tim, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (timestamp, filename, freq, toa, toa_err, telescope, raw_tim, notes))
        
        if commit:
            self.conn.commit()

    def get_all_toas(self, mjd_sort=True):
        """
        Get all TOAs, ordered by TOA MJD (default) or by insertion time if mjd_sort=False.

        Parameters:
        - mjd_sort: Default by True to sort TOAs by MJD (ties by insertion time). If False, sort by insertion time (i.e., timestamp).
        """

        if mjd_sort:
            self.cur.execute("SELECT * FROM toas ORDER BY toa, timestamp")
        else:
            self.cur.execute("SELECT * FROM toas ORDER BY timestamp")
        toas_raw = self.cur.fetchall()

        toas = []
        for toa in toas_raw:
            toas.append(self.format_toa(toa))

        return toas

    # Not sure if we need a separate method to get the last TOA. The method if ambiguous since the last TOA by insertion time may not correspond to the latest observation by MJD.
    # def get_last_toa(self):
    #     self.cur.execute("SELECT * FROM toas ORDER BY timestamp DESC LIMIT 1")
    #     return self.format_toa(self.cur.fetchone())
    
    def get_toa_by_filename(self, filename):
        self.cur.execute("SELECT * FROM toas WHERE filename = ?", (filename,))
        return self.format_toa(self.cur.fetchone())
    
    def check_toa_exists(self, filename):
        self.cur.execute("SELECT EXISTS(SELECT 1 FROM toas WHERE filename = ?)", (filename,))
        return self.cur.fetchone()[0]
    
    def get_toa_by_mjd(self, mjd_start, mjd_end, mjd_sort=True):
        if mjd_sort:
            self.cur.execute("SELECT * FROM toas WHERE toa > ? AND toa < ? ORDER BY toa", (mjd_start, mjd_end))
        else:
            self.cur.execute("SELECT * FROM toas WHERE toa > ? AND toa < ? ORDER BY timestamp", (mjd_start, mjd_end))
        toas_raw = self.cur.fetchall()

        toas = []
        for toa in toas_raw:
            toas.append(self.format_toa(toa))

        return toas
    
    def format_toa(self, toa):     
        if toa is None:  
            toa = [0, "", 0, 0, 0, "", "", "{}"]
        
        formatted_toa = {
            "timestamp": toa[0],
            "filename": toa[1],
            "freq": toa[2],
            "toa": toa[3],
            "toa_err": toa[4],
            "telescope": toa[5],
            "raw_tim": toa[6],
            "notes": format_notes(
                json.loads(toa[7]), 
                {
                    "label": "NO_LABEL",
                    "rcvr": "unknown"
                }
            )
        }

        return formatted_toa

    def insert_timing_info(self, files, obs_mjds, unfreeze_params, residuals, chi2, chi2_reduced, fitted_params, notes, timestamp="auto", commit=True):
        files = json.dumps(files)
        obs_mjds = json.dumps(obs_mjds)
        residuals = json.dumps(residuals)
        unfreeze_params = json.dumps(unfreeze_params)
        fitted_params = json.dumps(fitted_params)
        notes = json.dumps(notes)
        
        if timestamp == "auto":
            timestamp = time.time()

        self.cur.execute("INSERT INTO timing_info (timestamp, files, obs_mjds, unfreeze_params, residuals, chi2, chi2_reduced, fitted_params, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (timestamp, files, obs_mjds, unfreeze_params, residuals, chi2, chi2_reduced, fitted_params, notes))
        
        if commit:
            self.conn.commit()
     
    def get_all_timing_info(self, mjd_sort=False, include_backfill=True):
        """
        Get all timing info, ordered by timestamp (i.e., the last one is the latest timing).

        Parameters:
        - mjd_sort: Sort the timing info by the number of observation MJDs instead.
        - include_backfill: Include BACKFILL timing info (default: True).
            Without them, each timing info adds a new latest MJD (i.e., "mjd" strictly increases).
            Timing info from earlier versions have no BACKFILL remark and are always included.
        """

        self.cur.execute("SELECT * FROM timing_info ORDER BY timestamp")
        timing_info_raw = self.cur.fetchall()

        timing_info = []
        for info in timing_info_raw:
            formatted_info = self.format_timing_info(info)

            # Skip BACKFILL timing info if requested
            if not include_backfill and "BACKFILL" in formatted_info["notes"]["remark"]:
                continue

            timing_info.append(formatted_info)

        if mjd_sort:
            return self.sort_timing_info(timing_info)

        return timing_info
    
    def get_last_timing_info(self):
        self.cur.execute("SELECT * FROM timing_info ORDER BY timestamp DESC LIMIT 1")
        return self.format_timing_info(self.cur.fetchone())

    def format_timing_info(self, timing_info):
        if timing_info is None:
            timing_info = [0, "[]", "[]", "[]", "{}", 0, 0, "[]", "{}"]

        notes = format_notes(
            json.loads(timing_info[8]), 
            {
                "fitted_parfile": "NO_PARFILE_PROVIDED",
                "fitted_summary": "NO_SUMMARY_PROVIDED",
                "fitted_mjds": [],
                "correlation_matrix": {"matrix": [], "axis_labels": []},
                "bad_toa_mjds": [],
                "bad_toa_residuals": {"val": [], "err": []},
                "bad_files": [],
                "remark": [],
                "written_parfile_md5": None, # None = not recorded (earlier versions); the force merge check is skipped then
                "added_mjds": None # MJDs added by this timing (None = not recorded by earlier versions)
            }
        )

        obs_mjds = json.loads(timing_info[2])
        formatted_info = {
            "timestamp": timing_info[0], # the latest timing is the one with the largest timestamp
            "mjd": max(obs_mjds) if len(obs_mjds) > 0 else None, # latest MJD of this timing (never decreases with the timestamp; a BACKFILL timing keeps the one before)
            "files": json.loads(timing_info[1]),
            "obs_mjds": obs_mjds,
            "unfreeze_params": json.loads(timing_info[3]),
            "residuals": json.loads(timing_info[4]),
            "chi2": timing_info[5],
            "chi2_reduced": timing_info[6],
            "fitted_params": json.loads(timing_info[7]),
            "notes": notes
        }

        # Backward compatible for older versions that do not have the "added_mjds" field in notes
        if notes["added_mjds"] is None and len(obs_mjds) > 0:
            notes["added_mjds"] = [max(obs_mjds)]

        return formatted_info

    def sort_timing_info(self, timing_info):
        timing_info_mjd_idx = []
        for i, info in enumerate(timing_info):
            timing_info_mjd_idx.append((i, len(info["obs_mjds"])))

        timing_info_mjd_idx = sorted(timing_info_mjd_idx, key=lambda x: x[1])

        sorted_timing_info = []
        for idx in timing_info_mjd_idx:
            sorted_timing_info.append(timing_info[idx[0]])

        return sorted_timing_info

    
    def insert_archive_info(self, filename, psr_amps, psr_snr, notes, timestamp="auto", commit=True):
        psr_amps = json.dumps(psr_amps)
        notes = json.dumps(notes)
        
        if timestamp == "auto":
            timestamp = time.time()

        self.cur.execute("INSERT INTO archive_info (timestamp, filename, psr_amps, psr_snr, notes) VALUES (?, ?, ?, ?, ?)", (timestamp, filename, psr_amps, psr_snr, notes))
        
        if commit:
            self.conn.commit()

    def update_archive_info(self, filename=None, psr_amps=None, psr_snr=None, notes=None, commit=True):
        if filename is None:
            raise Exception("Filename must be provided")
            
        if psr_amps is None and psr_snr is None and notes is None:
            raise Exception("At least one of psr_amps, psr_snr, or notes must be provided")
        
        sql = "UPDATE archive_info SET "
        sql_values = []
        if psr_amps is not None:
            sql += "psr_amps = ?, "
            sql_values.append(json.dumps(psr_amps))
        if psr_snr is not None:
            sql += "psr_snr = ?, "
            sql_values.append(psr_snr)
        if notes is not None:
            sql += "notes = ?, "
            sql_values.append(json.dumps(notes))

        sql += "timestamp = ?, "
        sql_values.append(time.time())

        sql = sql[:-2] + " WHERE filename = ?"
        sql_values.append(filename)

        self.cur.execute(sql, sql_values)

        if commit:
            self.conn.commit()

    def update_archive_amps_info_many(self, filenames, amps, snrs=None, commit=True):
        if snrs is not None:
            args = []   
            for i, filename in enumerate(filenames):
                args.append((json.dumps(amps[i]), snrs[i], time.time(), filename))
            self.cur.executemany("UPDATE archive_info SET psr_amps = ?, psr_snr = ?, timestamp = ? WHERE filename = ?", args)
        else:
            args = []   
            for i, filename in enumerate(filenames):
                args.append((json.dumps(amps[i]), time.time(), filename))
            self.cur.executemany("UPDATE archive_info SET psr_amps = ?, timestamp = ? WHERE filename = ?", args)

        if commit:
            self.conn.commit()

    def get_all_archive_info(self):
        self.cur.execute("SELECT * FROM archive_info ORDER BY timestamp")
        archive_info_raw = self.cur.fetchall()

        archive_info = []
        for info in archive_info_raw:
            archive_info.append(self.format_archive_info(info))

        return archive_info
    
    def get_last_archive_info(self):
        self.cur.execute("SELECT * FROM archive_info ORDER BY timestamp DESC LIMIT 1")
        return self.format_archive_info(self.cur.fetchone())
    
    def get_archive_info_by_filename(self, filename):
        self.cur.execute("SELECT * FROM archive_info WHERE filename = ?", (filename,))
        return self.format_archive_info(self.cur.fetchone())
    
    def get_archive_snrs(self):
        """
        Get all SNRs from archive_info table
        Returns a dictionary with filename as key and SNR as value
        """
        self.cur.execute("SELECT filename, psr_snr FROM archive_info")
        archive_info_raw = self.cur.fetchall()

        archive_snrs = {}
        for info in archive_info_raw:
            archive_snrs[info[0]] = info[1]

        return archive_snrs
    
    def format_archive_info(self, archive_info):
        if archive_info is None:
            archive_info = [0, "", "[]", 0, "{}"]
        
        formatted_info = {
            "timestamp": archive_info[0],
            "filename": archive_info[1],
            "psr_amps": json.loads(archive_info[2]),
            "psr_snr": archive_info[3],
            "notes": format_notes(
                json.loads(archive_info[4]), 
                {
                    "rcvr": "unknown",
                    "ra_deg": 3.33, # dummy placeholder for old database versions without the coordinates
                    "dec_deg": 3.33
                }
            )
        }

        if self.get_version() < 1.1:
            formatted_info["notes"]["md5"] = "" # md5 information should be present in the notes

        return formatted_info

    def insert_dealias_history(self, n_stacked, alias_factor, snr_stacked, notes, timestamp="auto", commit=True):
        notes = json.dumps(notes)
        
        if timestamp == "auto":
            timestamp = time.time()

        self.cur.execute("INSERT INTO dealias_history (timestamp, n_stacked, alias_factor, snr_stacked, notes) VALUES (?, ?, ?, ?, ?)", (timestamp, n_stacked, alias_factor, snr_stacked, notes))
        
        if commit:
            self.conn.commit()

    def get_all_dealias_history(self):
        self.cur.execute("SELECT * FROM dealias_history ORDER BY timestamp")
        dealias_history_raw = self.cur.fetchall()

        dealias_history = []
        for info in dealias_history_raw:
            dealias_history.append(self.format_dealias_history(info))

        return dealias_history

    def get_last_dealias_history(self):
        self.cur.execute("SELECT * FROM dealias_history ORDER BY timestamp DESC LIMIT 1")
        return self.format_dealias_history(self.cur.fetchone())

    def format_dealias_history(self, dealias_history):
        if dealias_history is None:
            dealias_history = [0, 0, 0, 0, "{}"]
        
        formatted_info = {
            "timestamp": dealias_history[0],
            "n_stacked": dealias_history[1],
            "alias_factor": dealias_history[2],
            "snr_stacked": dealias_history[3],
            "notes": format_notes(
                json.loads(dealias_history[4]), 
                {
                    "remark": "",
                    # not recorded by earlier versions
                    "best_dm": {"optimized": False, "val": None, "err": None}, 
                    "status": None, 
                    "archive_ids": [], 
                    "input_parfile": {"text": None, "md5": None}, 
                    "output_parfile": None, # also None if dealiasing failed
                    "trial_curve": {"alias_factor": [], "rms": []}, 
                    "backend": [], 
                    "settings": {}
                }
            )
        }

        return formatted_info
    
    def truncate_dealias_history(self, show_warning=True):
        if show_warning:
            self.logger.warning("!!!Emptying dealias_history table")
            input("Press Enter to continue...")
        self.cur.execute("DELETE FROM dealias_history")
        self.conn.commit()
    
    def remove_dealias_history(self, mjd_later_than=None, timestamp_later_than=None, show_warning=True):
        if show_warning:
            self.logger.warning(f"!!!Removing dealias_history entries with obs_mjd later than {mjd_later_than}")
            input("Press Enter to continue...")

        if timestamp_later_than is None:
            if mjd_later_than is None:
                raise ValueError("mjd_later_than must be provided if timestamp_later_than is provided")
            timestamp_later_than = utils.mjd_to_timestamp(mjd_later_than)

        dealias_history = self.get_all_dealias_history()
        for this_info in dealias_history:
            if this_info["timestamp"] > timestamp_later_than:
                self.logger.warning(f"Removing dealias_history entry with timestamp={this_info['timestamp']}, mjd={utils.timestamp_to_mjd(this_info['timestamp'])}")
                self.cur.execute("DELETE FROM dealias_history WHERE timestamp = ?", (this_info["timestamp"],))
        
        self.conn.commit()

    def get_all_info(self):
        timing_info = self.get_all_timing_info()

        for i, info in enumerate(timing_info):
            this_files = {}
            for file in info["files"]:
                this_files[file] = {}
                this_files[file]["toa"] = self.get_toa_by_filename(file)
                this_files[file]["archive_info"] = self.get_archive_info_by_filename(file)
            timing_info[i]["files"] = this_files

        return timing_info

    def insert_config(self, config, commit=True):
        for key, value in self.format_config(config, reverse=True):
            self.cur.execute("INSERT OR REPLACE INTO config (key, value) VALUES (?, ?)", (key, value))
        
        if commit:
            self.conn.commit()

    def remove_config(self, keys, commit=True):
        """Remove config entries by their keys (e.g., ["settings:use_filters"])."""
        for key in keys:
            self.cur.execute("DELETE FROM config WHERE key = ?", (key,))

        if commit:
            self.conn.commit()

    def get_config(self, key):
        self.cur.execute("SELECT value FROM config WHERE key = ?", (key,))
        return self.cur.fetchone()[0]

    def get_initial_parfile(self):
        """Get the initial parfile recorded in the database ({"text": ..., "md5": ...}), or None if not recorded."""
        initial_parfile = self.get_all_config().get("__initial_parfile", {})
        return initial_parfile if "text" in initial_parfile else None

    def set_initial_parfile(self, initial_parfile):
        """Record the initial parfile in the database ({"text": ..., "md5": ...}, e.g., from load_parfile)."""
        self.insert_config({"__initial_parfile": {"text": initial_parfile["text"], "md5": initial_parfile["md5"]}})

    def get_all_config(self):
        self.cur.execute("SELECT * FROM config")
        config_raw = self.cur.fetchall()

        config = {}
        for c in config_raw:
            config[c[0]] = c[1]

        return self.format_config(config.items())

    def format_config(self, config, reverse=False):
        if reverse:
            listed_config = []

            for key, value in config.items():
                for subkey, subvalue in value.items():
                    listed_config.append([key + ":" + subkey, json.dumps(subvalue)])

            return listed_config
        else:
            formatted_config = {}

            for key, value in config:
                parts = key.split(":")

                if len(parts) != 2:
                    raise ValueError("Invalid key: {}".format(key))

                if parts[0] not in formatted_config:
                    formatted_config[parts[0]] = {}
                formatted_config[parts[0]][parts[1]] = json.loads(value)

            return formatted_config

    def truncate_config(self, show_warning=True):
        if show_warning:
            self.logger.warning("!!!Emptying config table")
            input("Press Enter to continue...")
        self.cur.execute("DELETE FROM config")
        self.conn.commit()
    
    def get_version(self):
        self.cur.execute("SELECT version FROM info")
        return float(self.cur.fetchone()[0])

    def get_mjd_by_filename(self, filename):
        """
        Get the MJD of the TOA by filename
        If the TOA does not exist, return 0
        """

        return self.get_toa_by_filename(filename)["toa"]

    def is_blank_db(self):
        self.cur.execute("SELECT COUNT(*) FROM timing_info")
        count = self.cur.fetchone()[0]

        return (count == 0)

    def create_parfile(self):
        """
        Create a parfile from the last timing info
        If the last timing info does not exist, return None
        """

        # Get timing info
        timing_info = self.get_all_timing_info()

        # Sanity check: if timing info is empty, return None
        if len(timing_info) == 0:
            self.logger.warning("No timing info found. Cannot create parfile.")
            return None

        return timing_info[-1]["notes"]["fitted_parfile"]

    def create_timfile(self, ar_list=None, mjd_range=None):
        """
        Create a timfile from toas in the database
        If the TOA does not exist, return blank timfile
        
        Parameters
        ----------
        ar_list : list
            List of archive info. If None, get all archive info from the database.
        mjd_range : list
            List of two elements. The first element is the start MJD, the second element is the end MJD (e.g. [59000, 59148]).
            If None, do not filter by MJD range.
        
        Returns
        -------
        str
            The timfile string.
        """

        timfile = ""

        # Sanity check for mjd_range
        if mjd_range is not None:
            if not isinstance(mjd_range, list) and not isinstance(mjd_range, tuple):
                raise ValueError("mjd_range must be a list")
            if len(mjd_range) != 2:
                raise ValueError("mjd_range must be a list of two elements")
            if mjd_range[0] > mjd_range[1]:
                raise ValueError("mjd_range[0] must be less than mjd_range[1]")

        # Get ar_list if not given
        if ar_list is None:
            ar_list = []
            for archive in self.get_all_archive_info():
                ar_list.append({"path": archive["filename"]})

        # Get TOA from archive
        for ar_info in ar_list:
            this_toa = self.get_toa_by_filename(utils.get_archive_id(ar_info["path"]))

            # Apply mjd_range filter
            if mjd_range is not None:
                if this_toa["toa"] < mjd_range[0] or this_toa["toa"] > mjd_range[1]:
                    continue
                    
            # Check if the TOA is valid
            if(not self.db_check_valid_toa(ar_info["path"])):
                self.logger.warning(f"INVALID_TOA remark was found for {ar_info['path']}. Skipped while creating timfile...", layer=1)
                continue
            
            # Check if the TOA actually exists
            if(this_toa["timestamp"] == 0 or this_toa["raw_tim"].strip() == ""):
                raise Exception(f"TOA from archive [{ar_info['path']}] does not exist in database. ")
            
            # Append to timfile
            timfile += this_toa["raw_tim"] + f" -rcvr {this_toa['notes']['rcvr']} " + "\n"

        return timfile
    
    def db_check_valid_toa(self, archive):
        toa = self.get_toa_by_filename(utils.get_archive_id(archive))

        if "remark" in toa["notes"]:
            if toa["notes"]["remark"] == "INVALID_TOA":
                return False
            
        return True
    
    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()

        if self.readonly:
            # remove temporary database
            self.logger.info(f"Removing temporary database {self.psr_db}")
            if os.path.exists(self.psr_db):
                os.remove(self.psr_db)

    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
