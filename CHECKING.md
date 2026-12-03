# How pyopr is checked against MATLAB OPR

pyopr is a port: each function translates an OPR MATLAB function (OPR commit `cae962a`), with the same algorithm, order of steps, defaults and parameter-sheet fields. Its docstring names the OPR file, function and line range.

## The rule

- Every ported function is compared with MATLAB OPR **on the same input** before the next one is built on it.
- Wrapper scripts call OPR's own functions, unmodified, and save their inputs and outputs. The Python port runs on those saved inputs.
- The pass criteria and their tolerances are written and approved **before** a comparison runs, and are not changed after a result is seen.
- A criterion that is not met stops the work. Any accepted exception is recorded with its cause and size.
- A result counts only when it matches MATLAB within the stated tolerance on the stated test data; a plausible-looking result is not a check.

## Test data

- `2017_Greenland_P3`, segment `20170502_01`, frames 070 and 071 (MCoRDS 3, four boards, three waveforms, CReSIS's parameter sheet at `opr_params` commit `b152491`).
- `2018_Greenland_P3`, segment `20180422_01`, frames 002 and 003, for the quick-look check against CReSIS's distributed product and for the deployment test of `pyopr run`.
- MATLAB R2024a (Mac) and R2025b (Linux). The difference between the two MATLAB versions on the same input is the **yardstick** for floating-point differences: pyopr may differ from MATLAB by at most about twice what MATLAB differs from itself.

## Criteria families

Each processing step has a criteria table of this form (the quick-look and SAR steps as examples):

| Family | Typical criterion |
|---|---|
| Size and order | same files, file names, numbers of traces and samples, chunks, `out_rlines`, in the same order |
| Intermediate outputs | integers and text identical; relative difference $\le10^{-6}$ for quantities computed in double, $\le10^{-5}$ where MATLAB stores single precision |
| Axes and positions | `Time` $\le10^{-12}$ s; `GPS_time` within a few units in the last place; latitude, longitude $\le10^{-9}$ degrees; elevation $\le1$ mm; roll, pitch, heading $\le10^{-9}$ rad |
| Data, whole file | relative difference $\le10^{-5}$ |
| Strong echoes (at least 40 dB above the noise floor) | $\le0.001$ dB in amplitude or power, $\le0.01^\circ$ in phase, at every such sample |
| Weaker echoes (20 to 40 dB above the noise floor) | in each 10 dB band and waveform, the largest difference at most twice the MATLAB-version yardstick |
| File metadata | `file_version`, `file_type`, surface and stored settings identical |

## What has been checked

| Step | OPR product | Result |
|---|---|---|
| Records, waveforms, data loading, pulse compression | single records (`CSARP_qlook_unstacked`) | reproduced within the criteria |
| Quick-look | `CSARP_qlook` (also with motion compensation) | reproduced; one recorded exception |
| f-k SAR | `CSARP_sar` (also sub-apertures and sub-bands) | reproduced; recorded exceptions for one weak-echo cell and the SAR `z` axis (about $2\times10^{-9}$, from the coordinate computation in `SAR_coord_system.m`) |
| Array | `CSARP_standard`, `CSARP_standardphase`, steered beams, `CSARP_mvdr` | reproduced; one recorded weak-echo exception each |
| Coherent-noise analysis | analysis, collation, subtraction in pulse compression | reproduced; collated `threshold` in three files recorded as exceptions |
| Driver | `run_master` chains, one-step runs, unported items stop the run | passed |
| `pyopr run` (download and run) | raw-file lists (`get_raw_files_sub`), records per task, fetch, run record | raw-file lists identical to MATLAB in 28 cases; a full run of `20180422_01` frames 002–003 (quick-look, SAR, array) gave products identical bit for bit to a run of the same steps with pyopr's OPR-style driver (`pyopr-run`) from the same raw files |

Not ported: OPR's preprocessing (creating records and frames files), SAR methods other than f-k, array methods other than those above, and file locking. pyopr stops with a message naming the OPR file when a sheet asks for them.

## Before a public release

- Check the copyright holder named in `LICENSE` ("Polar Geophysical Simulation Lab (PGSL), Georgia Tech") with Georgia Tech's licensing office.
