"""pyopr.matfile.loadmat on CReSIS's distributed products with no variable list (inbox 2026-12-01). CReSIS's 2018
qlook files hold MATLAB's internal groups #refs# and #subsystem#, and anonymous function handles in param_qlook
(collate_coh_noise.firdec_fcutoff). Data: CReSIS's public CSARP_qlook for 20180422_01 frames 002 and 003 (made
December 2020), copied to data/cresis_ref_2018/ (not tracked)."""
from pathlib import Path

import pytest

from pyopr.matfile import loadmat, variables
from pyopr.mvalue import FunctionHandle

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "data/cresis_ref_2018/Data_20180422_01_002.mat", ROOT / "data/cresis_ref_2018/Data_20180422_01_003.mat"]
VARS = ["Data", "Elevation", "GPS_time", "Heading", "Latitude", "Longitude", "Pitch", "Roll", "Surface", "Time",
        "file_type", "file_version", "param_qlook", "param_records", "radiometric_corr_dB"]
COLS = {"002": 1189, "003": 1136}


@pytest.mark.parametrize("fn", FILES, ids=lambda p: p.stem[-3:])
def test_loadmat_cresis_product_all_variables(fn):
    if not fn.exists():
        pytest.skip(f"{fn} not present")
    m = loadmat(fn)
    assert sorted(m) == sorted(VARS)                       # no '#refs#' or '#subsystem#'
    assert sorted(variables(fn)) == sorted(VARS)
    assert m["Data"].shape == (3030, COLS[fn.stem[-3:]])
    fc = m["param_qlook"]["collate_coh_noise"]["param_collate"]["collate_coh_noise"]["firdec_fcutoff"]
    assert fc.shape == (1, 6)
    assert all(v == FunctionHandle("@(t)1/120*(t<1.834e-6)+-1*(t>=1.834e-6)") for v in fc.ravel())
    assert m["param_records"]["sar"]["st_wind"] == FunctionHandle("hanning")
