# pyopr user guide

pyopr reprocesses CReSIS radar depth sounder data (MCoRDS, Operation IceBridge and later campaigns) from the raw files, with one command and one settings file. It is a Python translation of CReSIS's Open Polar Radar (OPR) MATLAB toolbox, checked against OPR step by step, and it writes the same products with the same names and file formats.

## What pyopr makes

| Product | Folder | What it is |
| --- | --- | --- |
| Quick look | `CSARP_qlook` | pulse compressed and averaged along track; fast, no focusing |
| Focused SAR | `CSARP_sar` | f-k migrated data per receiver, the input to the array step |
| Array products | `CSARP_standard`, `CSARP_mvdr`, `CSARP_standardphase` | receivers combined with the season's array method; `standardphase` keeps the phase |
| Coherent noise | `CSARP_analysis` | noise estimates used by later processing |

## How a run works

1. **Install** pyopr once on the computer that will do the processing.
2. **Log in** to CReSIS's SSH gateway once per session, with your own CReSIS account.
3. **Write a project file** (`my_project.toml`): which season, which segments and frames, which steps, and where to put everything.
4. **Check:** `pyopr run my_project.toml --check` shows what will be downloaded and made, the total size and your free disk space. Only the parameter sheet and small support files are downloaded; no raw data.
5. **Run:** `pyopr run my_project.toml` downloads only what is missing and runs OPR's processing chain. A run that stops can be started again; it skips files already downloaded and remakes the products.
6. **Use the results:** products land under your work folder in OPR's folder layout; pyopr prints the command to copy them to another computer.

## Reading order

**[Install](Install.md)** sets pyopr up once. **[Run instructions](Run-instructions.md)** covers every run, with a real 2018 flight as the example: the project file, `--check`, `pyopr run` and `--fetch-only`. **[Troubleshooting](Troubleshooting.md)** lists messages and what to do.

How pyopr is checked against MATLAB OPR is in [CHECKING.md](../../CHECKING.md).

## Credits

pyopr is developed by the Polar Geophysical Simulation Lab (PGSL), Georgia Tech, in collaboration with CReSIS. It ports OPR (MIT licence) and is released under the same licence. When you use pyopr products, cite OPR and pyopr.
