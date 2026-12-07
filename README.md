# CHAMPSS Timing Pipeline

CHAMPSS Timing Pipeline is a pulsar timing and monitoring pipeline developed and used by the [CHIME All-sky Multiday Pulsar Stacking Search (CHAMPSS) Survey](https://github.com/chime-sps). The pipeline is designed for transit radio telescopes (e.g., [CHIME](https://chime-experiment.ca/en)) to process daily pulsar data and to alert for transient events (e.g., sudden brightening events and pulsar glitches).

## Basic Setup and Customization

***FOR CHIME COLLABORATION MEMBERS:** This pipeline has been deployed on the Narval Cluster. For more details, please refer to the CHIME Wiki.*

### Requirements

* [PSRCHIVE](https://psrchive.sourceforge.net/)
* [DSPSR](https://dspsr.sourceforge.net/)
* [LaTeX](https://www.latex-project.org/get/) / [TinyTeX](https://github.com/rstudio/tinytex) (for generating monitoring reports)
* Python packages listed in `backend/requirements.txt` (install using `pip install -r champss_timing/backend/requirements.txt`; see the comments in the file for setting up PSRCHIVE and DSPSR with conda)

### Workspace Setup

1. Clone the pipeline repository:

   ```bash
   git clone git@github.com:chime-sps/champss_timing.git
   ```

2. Create the `timing_sources` directory in the same directory as the clone:

   ```bash
   mkdir timing_sources
   ```

3. Test the pipeline (all commands are run from this directory, which contains both `champss_timing` and `timing_sources`):

   ```bash
   python champss_timing -h
   ```

### Configure

1. Initialize a configuration file:

   ```bash
   python champss_timing config -e
   ```

2. Modify the configuration as needed, and test it with:

   ```bash
   python champss_timing config -t
   ```
   
   Slack tokens and JUMP parameters can be left blank and added later. Data paths are glob patterns matching the archive files, where %PSR% is replaced by the pulsar name. The following is an example of a configuration:
   
   ```
   {
        "slack_token": {
            "chime": {
                "CHANNEL_ID": "CHANNEL_ID_HERE", 
                "SLACK_BOT_TOKEN": "SLACK_BOT_TOKEN_HERE",
                "SLACK_APP_TOKEN": "SLACK_APP_TOKEN_HERE"
            }, 
            "test": {
                "CHANNEL_ID": "CHANNEL_ID_HERE", 
                "SLACK_BOT_TOKEN": "SLACK_BOT_TOKEN_HERE",
                "SLACK_APP_TOKEN": "SLACK_APP_TOKEN_HERE"
            }
        }, 
        "backends": {
            "champss": {
                "label": "CHAMPSS Fold Mode", 
                "data_path": "/PATH/TO/CHAMPSS/DATA/%PSR%/*.ar",
                "jump": [0, 0]
            }, 
            "backend2": {
                "label": "NAME OF THE BACKEND",
                "data_path": "/PATH/TO/BACKEND2/DATA/%PSR%/*.ar",
                "jump": [0, 0]
            }
        }, 
        "user_defined": {}
    }
   ```

   **NOTE:** The pipeline expects the data directories to have the following layout (the pulsar name is taken from the name of the directory containing each file): 

   ```
    ├── B0329+54
    │   ├── B0329+54_2026-01-31.ar
    │   ├── B0329+54_2026-02-01.ar
    │   ├── B0329+54_2026-02-02.ar
    │   ├── ...
    ├── B0531+21
    │   ├── B0531+21_2026-01-31.ar
    │   ├── ...
    ├── B1508+55
    │   ├── B1508+55_2026-01-31.ar
    │   ├── ...
   ```
   
   Alternatively, please modify the code in champss_timing/cli/masterdb.py (search for the line `this_psr = file.split("/")[-2]`) to match the layout of your data directory.
   

### Adding Pulsars to the Pipeline

1. Prepare a per-pulsar configuration (optional; `add` asks whether to create one, which is saved as `timing_sources/<PSR>/champss_timing.config`):

     Example:
   
     ```
     {
         "ignore_mjds": {
             "earlier_than": 60300
         },
         "settings": {
             "reset_params": false, 
             "use_filters": ["champss"]
         }, 
         "metadata": {
             "tag": "champss"
         }
     }
     ```

     (For details, see `champss_timing/backend/pipecore/config.py`)

2. Add new pulsars interactively: 

   ```bash
   python champss_timing add --psr B0329+54
   ```

### Run the Pipeline

1. Add observations to the pipeline's master database:

   ```
   python champss_timing masterdb --auto-insert-raw-data
   ```

   (The pipeline will look through the data directories that are specified by the pipeline configuration file. For each observation, the pipeline reads its metadata and saves them to a master database under "timing_sources".)

2. Run the main processing pipeline:

   ```
   python champss_timing pipeline
   ```

