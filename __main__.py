import sys
import importlib
from backend.utils.utils import utils

def print_menu(module_groups):
    """Print the available modules, grouped by kind."""
    print(f"CHAMPSS Timing Pipeline ({utils.get_version_hash()})")
    print()
    print("usage: python champss_timing <command> [options]   (python champss_timing <command> -h for details)")
    for group, modules in module_groups.items():
        print()
        print(f"{group}:")
        for name, desc in modules.items():
            print(f"  {name:<12} {desc}")

def main(module_groups):
    # All modules regardless of group
    module_avail = {name: desc for modules in module_groups.values() for name, desc in modules.items()}

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        # No module given or help asked before subcommand
        print_menu(module_groups)
        sys.exit()

    selected_module = sys.argv[1]
    if selected_module not in module_avail:
        print(f"Unknown module: {selected_module}")
        print()
        print_menu(module_groups)
        sys.exit(1)

    # Reconstruct argv for the target module
    sys.argv = [selected_module] + sys.argv[2:]
    importlib.import_module(selected_module)

if __name__ == "__main__":
    module_groups = {
        "Main Pipeline": {
            "pipeline": "Run the main pipeline.",
            "masterdb": "Run master database utilities.",
            "server": "Run the pipeline web server.",
        },
        "Analysis Tools": {
            "dealias": "Resolve dealiasing in pulsar period solution.",
            "template": "Generate a template for the pulsar.",
            "stack": "Stack data in subints from multiple observations.",
            "search": "Search for initial timing solutions given a coarse spindown measurement.",
            "mcmc": "Run MCMC fitting routine for the pulsar.",
        },
        "Managing Timing Sources": {
            "add": "Add new timing sources through an interactive CLI.",
            "update": "Update the initial parfile and/or template of a timing source.",
            "merge": "Merge a timing model (e.g., dealiased solution) and rerun timing from where it was fitted.",
            "truncate": "Truncate source database.",
            "snapshot": "Restore a timing source from a snapshot (e.g., after an update or merge that did not finish) or manually trigger a backup.",
            "config": "Setup, show, or edit the configuration file.",
        },
        "Diagnostics": {
            "query": "Query information about the timing sources (info, timing, parfile, dealias, toas, list).",
            "pintk": "Generate par and tim files and run pintk.",
        },
        "Miscellaneous": {
            "misc": "Run user-defined miscellaneous scripts.",
        },
    }
    main(module_groups)
