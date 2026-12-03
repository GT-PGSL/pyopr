"""pyopr: a Python port of the CReSIS Open Polar Radar (OPR) toolbox (MATLAB, commit cae962a).

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
OPR_COMMIT = "cae962a"
OPR_COMMIT_FULL = "cae962a5112ecbaae9dfffab32aa4618f2327806"


def __getattr__(name):
    """OPR's user-facing names, imported on first use: read_param_xls, opr_set_params, run_master, run_qlook,
    run_sar, run_array, run_analysis, run_collate_coh_noise, load_startup."""
    if name == "read_param_xls":
        from .params import read_param_xls
        return read_param_xls
    if name in ("opr_set_params", "run_master", "run_qlook", "run_sar", "run_array", "run_analysis",
                "run_collate_coh_noise", "load_startup"):
        from . import driver
        return getattr(driver, name)
    raise AttributeError(name)
