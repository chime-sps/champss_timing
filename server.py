import os
import shutil
import threading
import time
import argparse

from web import server
from cli.source import TimingSources

try:
    import git
except ImportError:
    import subprocess
    git = None
    print("gitpython is not installed. Using subprocess instead.")

# Load configuration
sources = TimingSources(load_error=False)

# Initialize parser
parser = argparse.ArgumentParser(description="CHAMPSS Timing Pipeline Web Server")
parser.add_argument("-p", "--port", type=int, default=1508, help="Port number for the web server (default: 1508)")
parser.add_argument("-r", "--repo", type=str, default=None, help="Repository URL for the timing sources", required=False)
parser.add_argument("-k", "--ssh-key", type=str, help="SSH key for the repository", default="")
parser.add_argument("--slack", type=str, help="Slack token for the run notes service", default=None)
parser.add_argument("--authenticator", type=str, default="default", help="Authenticator to use for the web server (default: default)")
parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address for the web server (default: 127.0.0.1)")
parser.add_argument("--root", type=str, default="/", help="Root path for the web server (default: /)")
parser.add_argument("--proxy", action="append", dest="proxy", help="Proxy another service through this web server. Format: id::name::url", default=[])
parser.add_argument("--no-simbad", action="store_false", dest="query_simbad", help="Disable querying Simbad for pulsar information (i.e., faster debug)", default=True)
parser.add_argument("--debug", action="store_true", help="Enable debug mode", default=False)
args = parser.parse_args()

# Initialize parameters
repo_url = args.repo
ssh_key = args.ssh_key
psr_dir = os.path.abspath(sources.paths.source_dir)

# Start the web server
def update_repo(dir):
    '''
    Update the repository by removing the old directory and cloning a new one.
    '''

    if repo_url is None:
        if not os.path.exists(dir):
            raise FileNotFoundError(f"Repository URL is not provided and the directory {dir} does not exist.")
        print("No repository URL provided. Using existing directory.")
        return

    # Check if the directory exists
    if os.path.exists(dir):
        os.system(f"rm -rf " + os.path.abspath(sources.paths.source_dir))
        print("Remove the old directory: %s" % dir)

    # Construct options
    multi_options = ["--depth", "1", "--single-branch", "--branch", "main"]
    if ssh_key != "":
        multi_options.append(f"--config core.sshCommand='ssh -i {ssh_key}'")

    # Clone the repository
    if git is not None:
        git.Repo.clone_from(repo_url, dir, multi_options=multi_options, allow_unsafe_options=True)
        print("Clone the new directory: %s (gitpython)" % dir)
    else:
        # Use subprocess to clone the repository
        cmd = ["git", "clone"] + multi_options + [repo_url, dir]
        subprocess.run(cmd, check=True)
        print("Clone the new directory: %s (subprocess)" % dir)

# Parse slack token
slack_token = None
if args.slack is not None:
    if args.slack in sources.config["slack_token"]:
        print(f"Using {args.slack} slack token.")
        slack_token = {
            "CHANNEL_ID": sources.config["slack_token"][args.slack]["CHANNEL_ID"],
            "SLACK_BOT_TOKEN": sources.config["slack_token"][args.slack]["SLACK_BOT_TOKEN"],
            "SLACK_APP_TOKEN": sources.config["slack_token"][args.slack]["SLACK_APP_TOKEN"]
        }
    else:
        raise ValueError("Unknown slack token name.")

# Parse proxied applications
proxied_apps = {}
if args.proxy:
    for app in args.proxy:
        try:
            app_id, app_name, app_url = app.split("::", 2)
            proxied_apps[app_id] = {
                "id": app_id,
                "name": app_name,
                "url": app_url
            }
            print(f"Added proxied application: {app_id} - {app_name} ({app_url})")
        except ValueError:
            raise ValueError(f"Invalid format for proxied application: {app}. Expected format is 'id::name::url'.")

# Start the web server
server.run(
    psr_dir=psr_dir, 
    update_hdl=update_repo, 
    host=args.host,
    root=args.root,
    port=args.port, 
    query_simbad=args.query_simbad, 
    debug=args.debug,
    authenticator=args.authenticator,
    slack_token=slack_token,
    proxied_apps=proxied_apps
)