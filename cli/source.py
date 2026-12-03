from backend.source import TimingSource
from backend.utils.logger import logger

def load_timing_source(tm_hdl, sourcedir, psr, backends, logger=logger()):
    """
    Create a timing source with its data archives (from masterdb) and jumps (from the CLI config).

    Parameters:
    - tm_hdl: Masterdb handler to fetch timing data configuration.
    - sourcedir: Directory containing the timing source.
    - psr: Pulsar name.
    - backends: Dictionary of backends with their labels and jumps.
    - logger: Logger instance (default: logger()).

    Returns:
    - source: The created timing source.
    - counts: Number of archives per backend (from masterdb).
    """

    # Initialize timing source
    source = TimingSource(sourcedir, psr, logger=logger)

    # Get data from masterdb
    filenames, counts = tm_hdl.get_timing_data_config(
        psr,
        backends=list(backends.keys()),
        labels={bknd: backends[bknd]["label"] for bknd in backends}
    )

    # Add observations to the timing source
    for ar_infos in filenames.values():
        for ar_info in ar_infos:
            source.add_obs(path=ar_info["path"], label=ar_info["label"], rcvr=ar_info["rcvr"], mjd=ar_info["mjd"])

    # Add jumps to the timing source
    for bknd in backends:
        source.add_jump(rcvr=bknd, jump_val=backends[bknd]["jump"][0], jump_err=backends[bknd]["jump"][1])

    return source, counts
