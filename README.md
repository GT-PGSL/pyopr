# pyopr

A Python port of the CReSIS [Open Polar Radar (OPR) toolbox](https://gitlab.com/openpolarradar/opr): OPR's MATLAB radar-sounder processing translated into Python, following OPR's own methods and CReSIS's parameter sheets.

> **Status: pre-release, for testing.** pyopr reproduces OPR's quick-look (`CSARP_qlook`), f-k SAR (`CSARP_sar`), the array step (`CSARP_standard`, `CSARP_standardphase`, `CSARP_mvdr`) and the coherent-noise analysis, each checked against MATLAB OPR (commit `cae962a`) on the same input; see [CHECKING.md](CHECKING.md). Interfaces may still change. Please report problems to the maintainers.

## Relation to OPR

pyopr is a port, not a new processor: each function translates an OPR function and names its source (OPR file, function, line range, commit) in its docstring. Settings come from CReSIS's parameter sheets (`opr_params`), read the same way OPR reads them, and products are written in OPR's file format and folder layout (`out/rds/<season>/CSARP_<product>/<segment>/`), readable by OPR and by tools that read CReSIS's products. OPR's preprocessing, which creates the records and frames files, is not ported: pyopr uses CReSIS's records and frames files.

## Install

Python 3.10 or later. In the pyopr folder:

```
pip install .
```

| Package | Minimum | Reason |
|---|---|---|
| Python | 3.10 | 3.9 is past end of life |
| NumPy | 2.0 | single-precision FFTs for single-precision data (as MATLAB) |
| SciPy | 1.13 | the first SciPy built for NumPy 2.0; MATLAB files older than version 7.3 |
| h5py | 3.11 | the first h5py built for NumPy 2.0; MATLAB 7.3 (HDF5) files |
| openpyxl | 3.0.6 | CReSIS's parameter sheets (`.xlsx`) |
| tomli | 2.0 (Python 3.10 only) | project files; Python 3.11 and later have `tomllib` |
| rich | 13.7 | the screen of `pyopr run` |

Other versions of these packages can change results at the rounding level only.

## Run a project

The [user guide](docs/guide/Home.md) explains installation, a first run and troubleshooting step by step. In short: one project file says which flights, which steps, where to work and where the raw data come from. Copy `examples/my_project.toml` into a work folder and edit it, then:

```
pyopr run my_project.toml --check       # the plan: steps, boards, files, sizes, free disk
pyopr run my_project.toml               # download what is missing, then process
pyopr run my_project.toml --fetch-only  # download and stop; process later
```

- **CReSIS access:** pyopr downloads raw data, records, frames and surface-layer files over CReSIS's SSH gateway, through one shared SSH connection that you open yourself (one login per session). It never logs in, never stores credentials and never retries; with no open connection it stops and says so. After its last download it closes that connection, unless `keep_connection = true` in `[tools]`. The SSH entry to add to `~/.ssh/config` is in the [user guide](docs/guide/Home.md).
- **Files:** the parameter sheet from `opr_params` on GitLab; records, frames and the surface layer from CReSIS's servers; for each step only the raw files of the boards it reads. The plan is printed before any download, and the disk check stops before copying if the files and outputs will not fit. Downloaded files are checked by rsync's whole-file checksum, set read-only and listed in `raw/manifest.jsonl`; a rerun downloads nothing it already has.
- **Output:** OPR's products in `out/rds/<season>/`, OPR's processing messages in `logs/`, and a run record in `runs/` that is itself a project file. At the end pyopr prints the `rsync` command that copies the products to another computer.
- Pictures of the screen (`--check`, a run in progress, a finished run, a failure) are in `docs/screens/`.

## OPR-style use

For users who know OPR, and for files already on disk: read the sheet, select segments, frames and steps, set `param_override`, run, as with OPR's `run_master.m`. Paths come from a JSON start-up profile with the fields of OPR's `gRadar` (copy `pyopr_startup.example.json` and point `PYOPR_STARTUP` to it).

```python
from pyopr import read_param_xls, opr_set_params, run_master
params = read_param_xls("/path/to/opr_params/rds_param_2018_Greenland_P3.xlsx")
params = opr_set_params(params, "cmd.frms", [2, 3], "day_seg", "20180422_01")
for step in ("qlook", "sar", "array"):
    params = opr_set_params(params, f"cmd.{step}", 1, "day_seg", "20180422_01")
run_master(params, param_override={}, workers=8)
```

or from a shell:

```
pyopr-run rds_param_2018_Greenland_P3.xlsx --segments 20180422_01 --frms 2 3 --steps qlook sar array --workers 8
```

- OPR's `run_master.m` builds the chain of steps and saves it for `cluster_run`; pyopr's `run_master` builds the chain and runs it at once, `workers` at a time (`--dry-run` only prints it).
- **Anything pyopr does not port stops the run before any file is written,** with a message naming the OPR file and step.
- On a shared machine, set `OMP_NUM_THREADS` (for example 2) so that `workers` × threads stays within the machine.

## Tests

```
pip install ".[test]"
pytest
```

The tests in this repository run without radar data. The comparisons with MATLAB OPR need the reference data and are described in [CHECKING.md](CHECKING.md).

## Citing

Cite OPR as CReSIS asks (the OPR wiki, https://gitlab.com/openpolarradar/opr/-/wikis/; software DOI [10.5281/zenodo.5683959](https://doi.org/10.5281/zenodo.5683959)), and pyopr as:

> pyopr: a Python port of the Open Polar Radar toolbox, version 0.1.0 (pre-release). Polar Geophysical Simulation Lab (PGSL), Georgia Tech, 2026.

## Licence and credit

MIT licence (see `LICENSE`). Built on the OPR toolbox by The Center for Remote Sensing of Ice and Snow (CReSIS), University of Kansas; OPR's copyright and licence notice are kept with the ported code (`LICENSE`, `LICENSE_OPR`). Port by the Polar Geophysical Simulation Lab (PGSL), Georgia Tech (https://pgsl.eas.gatech.edu/).
