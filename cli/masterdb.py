import os
import glob
import traceback
import shutil
import time
import contextlib
from multiprocessing import Pool
from backend.datastores.tmg_master import tmg_master
from backend.utils.utils import utils
from backend.utils.logger import logger

def read_raw_data_file(payload):
    """
    Read a raw data file in a worker process (see tmg_master.read_raw_data_file; no database access).

    Parameters:
    - payload: (psr_id, location, backend, placeholder_if_corrupted)

    Returns:
    - (payload, row, error): row is None if reading failed, error is (message, traceback) or None.
    """
    psr_id, location, backend, placeholder_if_corrupted = payload
    try:
        row = tmg_master.read_raw_data_file(location, backend, format="auto", placeholder_if_corrupted=placeholder_if_corrupted)
        return payload, row, None
    except Exception as e:
        return payload, None, (str(e), traceback.format_exc())

class CLIMasterDBHandler:
    def __init__(self, db_path, backends, fast_mode_mem_gb, logger=logger()):
        self.db_path = db_path
        self.backends = backends
        self.fast_mode_mem_gb = fast_mode_mem_gb
        self.logger = logger

    # def ls_champss(self, psr="*"):
    #     return glob.glob(self.path_champss.replace("%PSR%", psr))
        
    # def ls_chimepsr_fm(self, psr="*"):
    #     return glob.glob(self.path_chimepsr_fm.replace("%PSR%", psr))

    # def ls_chimepsr_fil(self, psr="*"):
    #     return glob.glob(self.path_chimepsr_fil.replace("%PSR%", psr))

    def ls(self, path, psr=None):
        """
        List files in the given path with the specified pulsar ID.
        """
        if psr is None:
            psr = "*"

        print(f"Listing files in {path.replace('%PSR%', psr)}")
        return glob.glob(path.replace("%PSR%", psr))
    
    def ls_psr_ids(self, path, psr=None):
        """
        List the pulsar names that have a data directory for the given path.

        The function assumes that the pulsar ID is represented by a directory in the path 
        where %PSR% appears (e.g., /data/%PSR%/*.ar)
        
        Parameters:
        - path: data path, with %PSR% as a whole directory name (e.g., /data/%PSR%/*.ar)
        - psr: pulsar ID (or a glob pattern), all pulsars if None

        Returns:
        - list of pulsar names (in the order returned by glob)
        """
        
        if psr is None:
            psr = "*"

        # Sanity check: the path must contain %PSR%
        if "%PSR%" not in path:
            raise ValueError(f"The data path does not contain %PSR%: {path}")

        # Split the path at the (first) %PSR%
        before, after = path.split("%PSR%", 1)

        # %PSR% has to be a whole directory name, otherwise the directory name is not the pulsar ID
        if (before != "" and not before.endswith("/")) or not after.startswith("/"):
            raise ValueError(f"%PSR% must be a whole directory name in the data path: {path}")

        print(f"Listing pulsar directories in {before + psr}")
        psr_ids = []
        for psr_dir in glob.glob(before + psr):
            if os.path.isdir(psr_dir):
                psr_ids.append(os.path.basename(psr_dir))

        return psr_ids

    def insert_data(self, placeholder_if_corrupted, psr=None, ncpus=1):
        """
        Insert the raw data files that are not in the database yet.

        Parameters:
        - placeholder_if_corrupted: insert a placeholder for files that are corrupted
        - psr: pulsar name (or a glob pattern), all pulsars if None
        - ncpus: number of worker processes to read the files
        """

        with tmg_master(self.db_path, fast_mode=True, mem_gb=self.fast_mode_mem_gb) as tm_hdl:
            # Get archive id for each pulsar already in the database
            db_records = {}
            for psr_id, ar_ids in tm_hdl.get_ar_ids_idxed_by_psr_id().items():
                db_records[psr_id] = set(ar_ids) # use set to speed up "in" checks

            # Compare and insert
            with (Pool(processes=ncpus) if ncpus > 1 else contextlib.nullcontext()) as pool:
                for bknd, info in self.backends.items():
                    self.logger.info(f"Inserting raw data from {info['label']} (path: {info['data_path']})")

                    # List psr_ids in the data path for this backend
                    psr_ids = self.ls_psr_ids(info['data_path'], psr=psr)
                    self.logger.debug(f"Found {len(psr_ids)} pulsars", layer=1)

                    for j, this_psr in enumerate(psr_ids):
                        self.logger.debug(f"Processing pulsar {this_psr} ({j+1}/{len(psr_ids)})", layer=1)

                        # Get the list of files of this pulsar that are not in the database yet
                        tasks = []
                        for file in glob.glob(info['data_path'].replace("%PSR%", this_psr)):
                            ar_id = utils.get_archive_id(file)

                            if this_psr in db_records:
                                if ar_id in db_records[this_psr]:
                                    continue

                            tasks.append((this_psr, file, bknd, placeholder_if_corrupted))

                        # Read the metadata from the raw data files
                        self.logger.debug(f"Reading metadata for {len(tasks)} files", layer=1)
                        if pool is not None:
                            results = pool.imap(read_raw_data_file, tasks)
                        else:
                            results = map(read_raw_data_file, tasks)

                        # Wait for the files to be read
                        read_rows = []
                        for i, ((_, file, _, _), row, error) in enumerate(results):
                            self.logger.debug(f"[pulsar {j+1}/{len(psr_ids)}] [{i+1}/{len(tasks)}] Reading: {this_psr} -> {file}", end="\r", layer=1)

                            if error is not None:
                                self.logger.error(f"Failed to insert: {this_psr} -> {file} ({error[0]})")
                                self.logger.error(error[1])
                                continue

                            read_rows.append((file, row))

                        # Commit the metadata to the database at once
                        self.logger.debug(f"Committing {len(read_rows)} files to database", layer=1)
                        for file, row in read_rows:
                            try:
                                tm_hdl.insert_raw_data(psr_id=this_psr, **row, skip_if_exists=True, commit=False)
                            except Exception as e:
                                self.logger.error(f"Failed to insert: {this_psr} -> {file} ({e})")
                                self.logger.error(traceback.format_exc())
                        tm_hdl.conn.commit()

    def cleanup_raw_data(self):
        with tmg_master(self.db_path, fast_mode=True, mem_gb=self.fast_mode_mem_gb) as tm_hdl:
            # Get pulsars that are in use in the timing pipeline
            psrs_in_use = tm_hdl.get_psr_ids(table="timing")

            # Get all pulsars in record
            db_records = tm_hdl.get_ar_ids_idxed_by_psr_id()

            # Cross-matching to get unused pulsars
            psrs_unused = []
            tot_size = 0
            tot_n_files = 0
            for this_psr in db_records.keys():
                if this_psr not in psrs_in_use:
                    # Append info
                    psrs_unused.append({
                        "psr_id": this_psr, 
                        "records": [tm_hdl.get_raw_data(ar_id=ar_id, psr_id=this_psr)[0] for ar_id in db_records[this_psr]]
                    })

                    # Calculate total size
                    total_size = 0
                    for ar_info in psrs_unused[-1]["records"]:
                        total_size += ar_info["size"]

                    # Add to stats
                    tot_size += total_size
                    tot_n_files += len(db_records[this_psr])

                    self.logger.debug(f"Unused pulsar: {this_psr} [n_files= {len(db_records[this_psr])}, size= {total_size/1e9:.2f} GB]")

            # Prompt user to confirm
            self.logger.info(f"Will cleanup {len(psrs_unused)} pulsars.")
            self.logger.info(f"This action will remove {tot_n_files} files, freeing {tot_size/1e9:.2f} GB of space.")

            if input("Commit changes? Type \"commit\" to confirm.").lower() != "commit":
                self.logger.success("Aborted.")
                return

            # Remove files from masterdb
            self.logger.debug("Removing raw data from masterdb...")
            for this_psr in psrs_unused:
                self.logger.debug(f"Removing {this_psr['psr_id']} from masterdb.", layer=1)
                for ar_info in this_psr["records"]:
                    try:
                        tm_hdl.get_raw_data(ar_id=ar_info["ar_id"], psr_id=this_psr["psr_id"], remove_action=True)
                    except Exception as e:
                        self.logger.error(f"Failed to remove {ar_info['ar_id']} from masterdb: {e}")
                        self.logger.error(traceback.format_exc())
                        time.sleep(1)

            # Remove files from disk
            self.logger.debug("Removing raw data from disk...")
            for this_psr in psrs_unused:
                self.logger.debug(f"Removing {this_psr['psr_id']} from disk.", layer=1)
                for ar_info in this_psr["records"]:
                    if os.path.exists(ar_info["location"]):
                        try:
                            os.remove(ar_info["location"])
                        except Exception as e:
                            self.logger.error(f"Failed to remove {ar_info['location']}: {e}")
                            self.logger.error(traceback.format_exc())
                            time.sleep(1)
                    else:
                        self.logger.warning(f"File {ar_info['location']} does not exist. Skipping.")

            self.logger.success("Cleanup completed.")
            self.logger.success(f"Freed {tot_size/1e9:.2f} GB of space.")
            self.logger.success(f"Removed {tot_n_files} files, {len(psrs_unused)} pulsars.")

    def set_corrupted(self, psr_id, ar_id):
        with tmg_master(self.db_path, fast_mode=True, mem_gb=self.fast_mode_mem_gb) as tm_hdl:
            try:
                tm_hdl.update_raw_data(
                    psr_id=psr_id, 
                    ar_id=ar_id, 
                    status="corrupted"
                )
                self.logger.success(f"Set {psr_id} -> {ar_id} as corrupted.")
            except Exception as e:
                self.logger.error(f"Failed to set {psr_id} -> {ar_id} as corrupted: {e}")
                self.logger.error(traceback.format_exc())

    def show_details(self, psr_id, ar_id):
        with tmg_master(self.db_path, fast_mode=True, mem_gb=self.fast_mode_mem_gb) as tm_hdl:
            try:
                record = tm_hdl.get_raw_data(psr_id=psr_id, ar_id=ar_id)
                if record:
                    self.logger.info(f"Details for {psr_id} -> {ar_id}:")
                    for key, value in record[0].items():
                        self.logger.info(f"{key}: {value}")
                else:
                    self.logger.warning(f"No record found for {psr_id} -> {ar_id}.")
            except Exception as e:
                self.logger.error(f"Failed to show details for {psr_id} -> {ar_id}: {e}")
                self.logger.error(traceback.format_exc())

    def plot(self, psr_id, include_corrupted=False, savefig=None):
        import matplotlib.pyplot as plt
        from astropy.time import Time
        from backend.pipecore.plot import BACKEND_COLORS
        
        with tmg_master(self.db_path, fast_mode=True, mem_gb=self.fast_mode_mem_gb) as tm_hdl:
            try:
                # Get every observations
                record = tm_hdl.get_raw_data(psr_id=psr_id)
                if not include_corrupted:
                    record = [r for r in record if r["status"] != "corrupted"]

                # Index record by backends
                record_by_backend = {}
                for r in record:
                    backend = r["backend"]
                    if backend not in record_by_backend:
                        record_by_backend[backend] = []
                    record_by_backend[backend].append(r)

                if record:
                    _, ax = plt.subplots(figsize=(12, 3))

                    for i, (b, rec) in enumerate(record_by_backend.items()):
                        # Get mjds and time label
                        mjds = [r["mjd"] for r in rec]

                        # Get colour
                        color = BACKEND_COLORS[i % len(BACKEND_COLORS)]

                        # Plot observations
                        plt.plot(mjds, [b]*len(mjds), '|', color=color, linestyle='None', alpha=0.75)

                    # Convert x-axis mjds to dates
                    label_mjds = ax.get_xticks()
                    label_dates = []
                    for mjd in label_mjds:
                        label_dates.append(Time(mjd, format='mjd').iso.split()[0])
                    
                    # Set twin x axis for dates
                    ax2 = ax.twiny()
                    ax2.set_xlim(ax.get_xlim())
                    ax2.set_xticks(ax.get_xticks())
                    ax2.set_xticklabels(label_dates)
                    ax2.set_xlabel("Date")


                    plt.xlabel("MJD")
                    plt.ylabel("Backend")
                    plt.legend()
                    plt.title(f"Observations for {psr_id}")
                    if savefig:
                        plt.savefig(savefig)
                    else:
                        plt.show()
                else:
                    self.logger.warning(f"No observations found for {psr_id}.")
            except Exception as e:
                self.logger.error(f"Failed to plot observations for {psr_id}: {e}")
                self.logger.error(traceback.format_exc())