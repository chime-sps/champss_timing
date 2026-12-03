import os
import time
import shutil

from backend import champss_timing
from backend.datastores.database import database
from backend.datastores.tmg_master import tmg_master
from backend.pipecore.config import load_template
from backend.utils.utils import utils
from backend.utils.logger import logger

class CLITimingSourceUpdater:
    def __init__(self, sourcedir, psr, master_db_path, backends, logger=logger()):
        self.psr = psr
        self.master_db_path = master_db_path
        self.backends = backends
        self.logger = logger

        # Paths (same as in backend/champss_timing.py)
        self.psrdir = f"{sourcedir}/{psr}"
        self.path_db = f"{self.psrdir}/champss_timing.sqlite3.db"
        self.path_timing_model = f"{self.psrdir}/pulsar.par"
        self.path_pulse_template = f"{self.psrdir}/paas.std"
        self.path_timing_model_bakdir = f"{self.psrdir}/parfile_bak"
        self.path_timing_model_initial = f"{self.path_timing_model_bakdir}/initial_parfile.bak"
        self.path_archive_cache = f"{self.psrdir}/__champss_archive_cache__"
        self.path_backup = None

        # A list of files and directories to backup before updating
        self.backup_by_copy = [
            self.path_db, 
            self.path_timing_model, 
            self.path_pulse_template, 
            self.path_timing_model_initial
        ]
        self.backup_by_move = [
            self.path_archive_cache
        ]

        if not os.path.isdir(self.psrdir):
            raise FileNotFoundError(f"Pulsar directory '{self.psrdir}' does not exist.")

    def get_n_timing_info(self):
        """Get the number of timing info entries in the database."""

        if not os.path.exists(self.path_db):
            return 0

        with database(self.path_db, readonly=True, logger=self.logger.copy()) as db:
            return len(db.get_all_timing_info())

    def get_data_archives(self):
        """Get the data archives for the pulsar from the master database."""

        # Get data archives from master db (same as the main pipeline)
        with tmg_master(self.master_db_path, readonly=True) as tm_hdl:
            filenames, counts = tm_hdl.get_timing_data_config(
                self.psr,
                backends=list(self.backends.keys()),
                labels={bknd: self.backends[bknd]["label"] for bknd in self.backends}
            )

        return filenames

    def get_missing_archives(self):
        """Get the archives that cannot be reprocessed (i.e., their existing TOAs would be lost after the update)."""

        missing = []
        for ar_infos in self.get_data_archives().values():
            for ar_info in ar_infos:
                if not os.path.isfile(ar_info["path"]):
                    missing.append(ar_info["path"])

        return missing

    def check(self, par=None, template=None, keep_parfile=False, allow_missing=False):
        """Check the new parfile and template before actually running the update. Returns the template info (amps and md5) if a template is given."""

        if par is None and template is None:
            raise ValueError("At least one of the parfile or the template must be given.")

        # Check parfile
        if par is not None:
            if not os.path.isfile(par):
                raise FileNotFoundError(f"Parfile '{par}' does not exist.")
            if not utils.parfile_has_name(par):
                raise ValueError(f"Parfile '{par}' does not have PSR name. This is required for timing. ")

        # Check template
        template_info = None
        if template is not None:
            template_info = load_template(template)

        # With only one timing info, the update reruns timing from scratch, which requires pulsar.par to match the initial parfile
        if par is not None and keep_parfile and self.get_n_timing_info() == 1:
            raise ValueError("--keep-parfile cannot be used when there is only one timing info, since timing will restart from the (new) initial parfile. ")

        # All archives will be reprocessed from raw data, so make sure they still exist
        missing = self.get_missing_archives()
        if len(missing) > 0:
            missing_txt = "\n".join(missing)
            if not allow_missing:
                raise FileNotFoundError(f"{len(missing)} archives in master db do not exist on disk. Their TOAs would be lost after the update (use --allow-missing to proceed anyway):\n{missing_txt}")
            self.logger.warning(f"{len(missing)} archives in master db do not exist on disk. Their TOAs will be lost after the update:\n{missing_txt}")

        return template_info

    def backup(self):
        """Backup the database and timing source files, and move the archive cache to the backup directory (so that it will be regenerated)."""

        # Initialize backup directory
        self.path_backup = f"{self.path_timing_model_bakdir}/update__{time.strftime('%Y_%m_%d__%H_%M_%S', time.gmtime())}__{utils.get_rand_string()}"
        os.makedirs(self.path_backup)
        self.logger.info(f"Backing up timing source to {self.path_backup}")

        # Copy files to backup
        for f in self.backup_by_copy:
            if os.path.isfile(f):
                shutil.copy(f, self.path_backup)
                self.logger.debug(f"{f} -> {self.path_backup}", layer=1)

        # Move directories to backup
        for f in self.backup_by_move:
            if os.path.isdir(f):
                shutil.move(f, self.path_backup)
                self.logger.debug(f"{f} -> {self.path_backup} (moved)", layer=1)
            else:
                self.logger.debug(f"{f} does not exist, skipping (it will be regenerated)", layer=1)
    
    def restore(self):
        """Restore the timing source from the backup."""

        self.logger.warning(f"Restoring timing source from {self.path_backup}")

        # Restore files that were backed up by copy
        for f in self.backup_by_copy:
            f_bak = f"{self.path_backup}/{os.path.basename(f)}"
            if os.path.isfile(f_bak):
                shutil.copy(f_bak, f)
            elif os.path.isfile(f):
                os.remove(f) # file did not exist before the update

        # Restore directories that were backed up by move
        for f in self.backup_by_move:
            f_bak = f"{self.path_backup}/{os.path.basename(f)}"
            if os.path.isdir(f):
                shutil.rmtree(f)
            if os.path.isdir(f_bak):
                shutil.move(f_bak, f)

        self.logger.warning(f"Timing source restored. The backup is kept at {self.path_backup}")

    def apply(self, par=None, template=None, template_info=None, keep_parfile=False):
        """
        Replace the timing source files, and reset the database so that all archives will be reprocessed and the latest timing will be rerun.
        Returns the update notes to be attached to the rerun timing info.
        """
        if self.path_backup is None:
            raise Exception("Timing source must be backed up before applying the update.")

        # Get md5 of the old files (for update notes)
        update_notes = {
            "timestamp": time.time(),
            "backup": f"{self.path_backup}.zip",
            "replaced_parfile": par is not None and not keep_parfile,
        }

        # Replace parfile
        if par is not None:
            update_notes["initial_parfile"] = {"old_md5": self.__md5_or_none(self.path_timing_model_initial), "new_md5": utils.get_md5sum(par)}
            os.makedirs(self.path_timing_model_bakdir, exist_ok=True)
            self.__copy(par, self.path_timing_model_initial)
            if not keep_parfile:
                self.__copy(par, self.path_timing_model)

        # Replace template
        if template is not None:
            update_notes["template"] = {"old_md5": self.__md5_or_none(self.path_pulse_template), "new_md5": template_info["md5"]}
            self.__copy(template, self.path_pulse_template)

        with database(self.path_db, logger=self.logger.copy()) as db:
            # Update template stored in database
            if template is not None:
                self.logger.info("Updating template in database")
                db.insert_config({"__template": template_info})

            # Remove all TOAs and archive info so that all archives will be reprocessed
            self.logger.info("Removing all TOAs and archive info from database")
            db.truncate_toas(show_warning=False)
            db.truncate_archive_info(show_warning=False)

            # Remove the latest timing info so that it will be rerun
            mjds = sorted([max(info["obs_mjds"]) for info in db.get_all_timing_info()], reverse=True)
            if len(mjds) > 1:
                self.logger.info(f"Removing the latest timing info (MJD {mjds[0]}) so that it will be rerun")
                db.remove_timing_info(mjds[1], show_warning=False)
            elif len(mjds) == 1:
                self.logger.info("Removing the only timing info so that timing will be rerun from scratch")
                db.truncate_timing_info(show_warning=False)

            # Timing from scratch starts from the initial parfile
            if len(mjds) <= 1 and os.path.isfile(self.path_timing_model_initial):
                if open(self.path_timing_model_initial).read() != open(self.path_timing_model).read():
                    self.logger.warning("Timing will restart from scratch. Resetting pulsar.par to the initial parfile. ")
                    self.__copy(self.path_timing_model_initial, self.path_timing_model)

        return update_notes

    def rebuild(self, update_notes, n_pools=1, run_checkers=True, run_dealiasing=True):
        """
        Reprocess all archives and rerun the latest timing (same as the main pipeline). Returns the number of timed days.
        """
        # Get data archives from master db
        filenames = self.get_data_archives()

        # Run timing
        self.logger.info("Reprocessing all archives and rerunning the latest timing. A warning about filenames in timing_info but not in toas is expected until the TOAs are regenerated. ")
        with champss_timing.champss_timing(
                psr_dir=self.psrdir,
                data_archives=filenames,
                toa_jumps={bknd: self.backends[bknd]["jump"] for bknd in self.backends},
                run_checkers=run_checkers,
                run_dealiasing=run_dealiasing,
                logger=self.logger.copy(),
                n_pools=n_pools,
                update_notes=update_notes
        ) as ctim:
            return ctim.run()["n_timed"]

    def finalize(self):
        """
        Remove the moved directories (e.g., old archive cache) and zip the backup. Returns the path to the zipped backup.
        """
        for f in self.backup_by_move:
            f_bak = f"{self.path_backup}/{os.path.basename(f)}"
            if os.path.isdir(f_bak):
                self.logger.debug(f"Removing {f_bak}")
                shutil.rmtree(f_bak)

        self.logger.debug("Zipping backup")
        backup_zip = shutil.make_archive(self.path_backup, "zip", root_dir=self.path_backup)
        shutil.rmtree(self.path_backup)

        return backup_zip

    def __copy(self, src, dest):
        # Skip if the file is already in place (e.g., edited in place)
        if os.path.exists(dest) and os.path.samefile(src, dest):
            return
        shutil.copy(src, dest)
        self.logger.debug(f"{src} -> {dest}", layer=1)

    def __md5_or_none(self, filename):
        return utils.get_md5sum(filename) if os.path.isfile(filename) else None
