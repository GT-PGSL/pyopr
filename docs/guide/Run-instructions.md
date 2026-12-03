# Run instructions

Once pyopr is installed, every run follows the same three steps: fill in a project file, check the plan, and run. The example on this page processes two frames of a 2018 Greenland flight (season `2018_Greenland_P3`, segment `20180422_01`, frames 002 and 003). It needs about **110 GB** of raw data plus room for the outputs; check you have at least 200 GB free.

## 1. Fill in the project file

Copy the example into a work folder, rename it (for example, `russell_2018.toml`), and edit it. Below, `<project>` stands for your file's name.

```bash
mkdir -p /path/to/work && cp ~/pyopr/examples/my_project.toml /path/to/work/<project>.toml
```

```toml
# ---- What to process ----
season      = "2018_Greenland_P3"      # season as CReSIS names it (YYYY_Place_Platform)
steps       = ["qlook", "sar", "array"] # any of qlook, sar, array, analysis; always run in OPR's order

# ---- Where ----
work_folder = "/path/to/work"           # everything goes here, in OPR's folder layout
raw_from    = "ssh:cresis-gw"           # download over your CReSIS gateway entry (see Install)
workers     = 4                        # tasks side by side; each uses 2 threads
# sheet     = "b152491"                # optional: opr_params commit of the parameter sheet; default the newest

[flights]                              # one line per segment (YYYYMMDD_NN) = [frames]
20180422_01 = [2, 3]
# YYYYMMDD_NN = []                     # empty list = the whole segment

# ---- Optional: change the CReSIS parameter sheet's settings (OPR's param_override) ----
[changes]
# "array.method"   = "standardphase"   # phase-preserving product; also needs the next two lines
# "array.line_rng" = 0
# "array.dline"    = 1

# ---- Optional extras ----
[tools]
confirm_downloads = false              # true: ask once before downloading raw data
keep_connection   = false              # false: pyopr closes your gateway connection once its downloads are done
verify            = "size"             # raw files already on disk that pyopr did not download: "size" check, or
                                       # "full" checksums (slower; downloads are always checked by rsync)
figures           = false              # echogram picture of each product (not yet available)
search            = false              # find flights by area with xopr (not yet available)
compare           = false              # compare with CReSIS's published product (not yet available)
remove_raw        = false              # delete downloaded raw files once a segment is done (not yet available)
```

## 2. Check the plan

Log in to the gateway once (`ssh cresis-gw`, then `exit`), then:

```bash
pyopr run <project>.toml --check
```

pyopr reads the CReSIS parameter sheet for the season, works out every file each step needs, and prints the plan for you to check before processing:

![pyopr --check output for russell_2018.toml: settings, support files and raw-file list done, then the plan box](../screens/check.svg)

*The check from pyopr's own test of this example. 412 of the 420 raw files were already on disk, so only 8 are listed to download; on a first run all 420 are.*

Check that the segment, frames and steps are the ones you meant. Each step reads only the receiver boards it needs; pyopr takes them from the parameter sheet.

## 3. Run

Once you're happy with the plan, start the run:

```bash
pyopr run <project>.toml
```

pyopr reads the plan, downloads and verifies the missing files, then runs your selected steps through OPR's processing chain. Progress shows as one row per task:

![pyopr run part-way: download, verify and qlook done, sar running at chunk 8 of 20](../screens/run_progress.svg)

Each row updates in place: a spinner while a task runs, `✓` when it is done, `·` for steps still waiting, and a red `✗` with the reason underneath if something stops the run.

Recommendation: start long runs inside `tmux` so they survive a dropped connection. If anything stops a run, run the same command again: pyopr skips the files already downloaded and remakes the products.

## 4. Find the results

Products are under `out/rds/2018_Greenland_P3/` in the work folder, in OPR's layout:

| Folder | Files |
| --- | --- |
| `CSARP_qlook/20180422_01/` | `Data_20180422_01_002.mat`, `_003.mat` (the images combined) and `Data_img_01_...` to `Data_img_03_...` (one per image) |
| `CSARP_sar/20180422_01/` | focused SAR per chunk, receiver and image; input to the array step |
| `CSARP_standard/20180422_01/` | the final product: `Data_20180422_01_002.mat`, `_003.mat` and one file per image |

These are the same files, names and variables that MATLAB OPR writes, so anything that reads CReSIS's products reads them.

Each run also saves a record in `runs/`: the settings, plan, versions of pyopr, OPR and the sheet, and timings. The record is itself a project file: `pyopr run runs/<record>.toml` repeats the run.

At the end, pyopr prints the command to copy the products to another computer, with the paths filled in, for example:

```bash
rsync -a yourserver:/path/to/work/out/rds/2018_Greenland_P3/CSARP_standard/20180422_01 .
```

The end of a finished run:

![pyopr run finished: every step done, then the work folder, run record, log and the copy commands](../screens/run_done.svg)

## On a cluster: `--fetch-only`

Compute nodes usually cannot reach the CReSIS gateway. Download on the login node with `pyopr run <project>.toml --fetch-only`, then run `pyopr run <project>.toml` inside a job: everything is already there, so it goes straight to processing.

## For OPR users

`pyopr-run` mirrors OPR's `run_master.m` directly (parameter sheet, `--segments`, `--frms`, `--steps`, `--set field=value`, hand-written start-up profile) and only processes files already in place. `pyopr-run --help` lists its options.
