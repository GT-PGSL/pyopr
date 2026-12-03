# Install

Install pyopr once, on the computer that will do the processing. pyopr runs on Linux and macOS with Python 3.10 or newer; Windows is not yet tested.

## 1. Get pyopr

```bash
git clone https://github.com/GT-PGSL/pyopr.git ~/pyopr
```

The repository is private while pyopr is tested, so GitHub asks you to sign in: use your GitHub user name and a personal access token as the password, or clone over SSH (`git clone git@github.com:GT-PGSL/pyopr.git ~/pyopr`) if your GitHub account has an SSH key.

Later, `git -C ~/pyopr pull` brings in updates (then repeat step 3).

## 2. Make a Python environment

An environment keeps pyopr and its packages apart from any other Python on the machine. Choose one.

**Miniforge (recommended; works the same on laptops, servers and clusters, needs no administrator):**

```bash
cd ~
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh
bash Miniforge3-$(uname)-$(uname -m).sh -b -p ~/miniforge3
source ~/miniforge3/bin/activate
conda create -n pyopr python=3.12 -y
conda activate pyopr
```

**Or a plain virtual environment,** if `python3 --version` already shows 3.10 or newer:

```bash
python3 -m venv ~/pyopr-env
source ~/pyopr-env/bin/activate
```

On a shared server, avoid installing into a shared Anaconda: it may refuse, or install into other people's Python. If `curl` fails with a certificate error, use the system's `/usr/bin/curl`.

## 3. Install pyopr into it

```bash
python -c "import sys; print(sys.prefix)"    # must point into your new environment
pip install ~/pyopr
```

`pip` installs everything pyopr needs: NumPy 2.0+, SciPy 1.13+, h5py 3.11+, openpyxl 3.0.6+, rich 13.7+ (the screen display), and `tomli` on Python 3.10.

## 4. Check it worked

```bash
which pyopr          # must be inside your environment, e.g. .../envs/pyopr/bin/pyopr
pyopr run --version  # names pyopr's version, the Python it runs on, and where it is installed
```

If both point into your environment, pyopr is installed. **On shared servers, check this:** a system-wide Python (for example a shared `/opt/anaconda3`) can sit ahead of your environment on the search path, so `python`, `pip` and `pyopr` silently use it, and `pip install` puts pyopr in the wrong place. pyopr prints a `Note:` line when it is not running from your own environment. The fix, for that terminal: `export PATH="<your environment>/bin:$PATH"`, then `pip install` again.

**Updating pyopr later:** `git -C ~/pyopr pull`, then `pip install --force-reinstall --no-deps ~/pyopr` (the version number may not change between updates, so a plain `pip install` can keep the old copy). `pyopr run --version` shows the installed commit.

**In every new terminal,** switch the environment on again before using pyopr: `source ~/miniforge3/bin/activate && conda activate pyopr` (or `source ~/pyopr-env/bin/activate`). Add that line to `~/.bashrc` to do it automatically.

## 5. Set up CReSIS access (once)

pyopr gets all data over **your own CReSIS account**, through CReSIS's SSH gateway (`ssh.cresis.ku.edu`, port 443). pyopr never asks for, stores or types your password.

On the computer that will run pyopr, add this to `~/.ssh/config`, with your CReSIS user name:

```
Host cresis-gw
  HostName ssh.cresis.ku.edu
  Port 443
  User <your CReSIS user name>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h:%p
  ControlPersist 2h
  ServerAliveInterval 60
```

`cresis-gw` is the name your project file uses (`raw_from = "ssh:cresis-gw"`). The last four lines keep one login open for up to 2 hours, so pyopr's downloads reuse it; pyopr closes it when its downloads are done.

**At the start of each working session, log in once:**

```bash
ssh cresis-gw            # password and Duo, then type: exit
ssh -O check cresis-gw   # "Master running" = pyopr can use the connection
```

If there is no open connection, `pyopr run` stops and tells you to log in; it never logs in itself. Gateway problems are on **[Troubleshooting](Troubleshooting.md)**.
