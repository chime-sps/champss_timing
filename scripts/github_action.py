############################################################
# This is the script that will be run by the GitHub Action #
############################################################

import os
import time
import glob
import datetime
import requests
from backend.pipecore.checker import checker
from backend.datastores.database import database
from cli.config import CLIConfig

def parse_timing_results(text):
    timing_results = {}

    for line in text.strip().split('\n'):
        if "===" in line or not line.strip():
            continue

        if timing_results == {}:
            timing_results["id"] = []
            for header in line.split():
                timing_results[header] = []
            continue

        parts = line.split()
        if len(parts) != len(timing_results):
            raise ValueError(f"Line does not match header length: {line}")
        
        for i, header in enumerate(timing_results):
            timing_results[header].append(parts[i])

    return timing_results

# Load configuration
cli_config = CLIConfig()

# Define
TIMING_SOURCES = "./champss_timing_sources"
SUMMARY_TEXT = "./champss_timing_sources/timing_summary.txt"
MONITOR_URL = cli_config.config["user_defined"]["monitor_url"]
UPTIME_URL = cli_config.config["user_defined"]["uptime_url"]
HEARTBEAT_URL = cli_config.config["user_defined"]["heartbeat_url_narval_github"]



# Trigger the monitor to update the database
try:
    requests.get(MONITOR_URL + "/public/api/update_psrdir")
except Exception as e:
    print("Error while updating the timing monitor: " + str(e))

# Log commit
print("Timing sources committed to champss_timing_sources repo at " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

# Run checker
all_checkers_passed = True
for source in glob.glob(os.path.join(TIMING_SOURCES, "*", "*.db")):
    try:
        with database(source) as db_hdl:
            if db_hdl.get_last_timing_info()["timestamp"] > time.time() - 43200:
                checker_res = checker(
                    psr_dir=os.path.dirname(source),
                    db_hdl=db_hdl,
                    psr_id=source.split("/")[-2]
                ).check()
                
                # check if all checkers are passed
                for checker_module in checker_res.keys():
                    for checker_key in checker_res[checker_module].keys():
                        if checker_res[checker_module][checker_key]["level"] > 0:
                            all_checkers_passed = False
    except Exception as e:
        print(f"Error while checking {source}: {str(e)}")
        all_checkers_passed = False

# Print summary
if os.path.exists(SUMMARY_TEXT):
    with open(SUMMARY_TEXT, "r") as f:
        summary_content = f.read()

        # if "False" in summary_content:
        #     print("Not all pipeline processing finished successfully. Please check the following pipeline summary and processing log on Narval.")
        # else:
        #     if all_checkers_passed:
        #         print("The timing pipeline is healthy with no exceptions found in the last 24 hours of timing solutions.")

        # Parse timing results
        try:
            timing_results = parse_timing_results(summary_content)
        except ValueError as e:
            print("Error parsing timing summary. Please check the summary text file.")
            timing_results = {}

        # Check if all processing passed
        all_processing_passed = True
        try:
            for t in timing_results["success"]:
                if t.lower() == "false":
                    all_processing_passed = False
                    break
        except KeyError:
            all_processing_passed = False

        # Get number of files processed
        n_files_processed = 0
        try:
            for t in timing_results["n_timed"]:
                n_files_processed += int(t)
        except KeyError:
            n_files_processed = 0

        # Print status
        if not all_processing_passed:
            print("Not all pipeline processing finished successfully. Please check the following pipeline summary and processing log on Narval.")
        elif n_files_processed == 0:
            print("No files processed in the last 24 hours. If this is unexpected, please check the timing pipeline status.")
        else:
            if all_checkers_passed:
                print("The timing pipeline is healthy with no exceptions found in the last 24 hours of timing solutions.")
            else:
                print("Checkers found some issues in timing solutions. Please check the warning messages above.")

        print(summary_content)
else:
    print("No summary text file found.")

# End text
print(f"For timing results, please refer to {MONITOR_URL} (CHAMPSS Timing Monitor) or processing log on Narval. For pipeline status, please refer to {UPTIME_URL} (CHAMPSS Timing Status Page)")

# Send heartbeat
requests.get(HEARTBEAT_URL + str(int(time.time())))