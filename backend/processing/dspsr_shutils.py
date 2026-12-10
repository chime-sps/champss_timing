import os
import tqdm
import numpy as np
import subprocess
import multiprocessing

def _fil2ar_worker(payload): 
    """
    Convert filterbank file to archive format using dspsr.
    Adopted from CHAMPSS Software (https://github.com/chime-sps/champss_software/blob/main/champss/folding/folding/fold_candidate.py)
    """

    # unpack payload
    fin, fout, parfile, n_threads, nbin = payload
    
    # read f0 from parfile
    f0 = None
    with open(parfile, "r") as f:
        for l in f:
            if l.strip().startswith("F0"):
                f0 = float(l.strip().split()[1])
                break
    
    if f0 is None:
        raise Exception("Failed to read F0 from parfile")

    # Remove TZRSITE to fix a problem with psrchive for CHIME observations
    # ^ one temporary parfile per output, so that parallel workers do not overwrite or remove each other's
    parfile_tmp = f"{fout}.fil2ar.par"
    open(parfile_tmp, "w").write(
        open(parfile).read().replace("TZRSITE", "# TZRSITE")
    )

    # set number of turns, roughly equalling 10s 
    turns = int(np.ceil(10 * f0))
    if turns <= 2:
        intflag = "-turns"
    else:
        intflag = "-L"
        turns = 10

    # dspsr -t 1 -L 10 -A -k chime -E ../pulsar.par -O ${f}.ar ${f} > ${f}.fil2ar.log 2> ${f}.fil2ar.err
    try:
        with open(f"{fout}.fil2ar.log", "w") as log, open(f"{fout}.fil2ar.err", "w") as err:
            returncode = subprocess.run(
                [
                    "dspsr",
                    "-t",
                    f"{n_threads}",
                    f"{intflag}",
                    f"{turns}",
                    "-A",
                    "-k",
                    "chime",
                    "-b",
                    f"{nbin}",
                    "-E",
                    parfile_tmp,
                    "-O",
                    f"{fout}",
                    f"{fin}"
                ], stdout=log, stderr=err
            ).returncode
    finally:
        # Remove temp parfile
        if os.path.exists(parfile_tmp):
            os.remove(parfile_tmp)

    # Check output files exist
    if returncode != 0 or not os.path.exists(f"{fout}.ar"):
        raise Exception(f"Failed to convert {fin} to ar (exit code {returncode}), please check the log file -> {fout}.fil2ar.log and error file -> {fout}.fil2ar.err")


class dspsr_shutils:
    def __init__(self, n_pools="auto"):
        self.n_pools = n_pools

    def fil2ar(self, fin, fout, parfile, nbin=512): 
        _fil2ar_worker((fin, fout, parfile, self.n_pools, nbin))

    def fil2ar_many(self, fin_list, fout_list, parfile, nbin=512):
        if len(fin_list) == 0:
            return

        # Split CPUs so that one process per file, and the leftover CPUs as dspsr threads (so that we are not wasting cpus when processing n files < n cpus)
        n_procs = max(1, min(len(fin_list), self.n_pools))
        n_threads = max(1, self.n_pools // n_procs)

        with multiprocessing.Pool(n_procs) as pool:
            list(tqdm.tqdm(pool.imap(
                _fil2ar_worker,
                [(fin, fout, parfile, n_threads, nbin) for fin, fout in zip(fin_list, fout_list)]
            ), total=len(fin_list)))
