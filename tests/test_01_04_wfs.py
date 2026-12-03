"""Task 01.04: data_load_wfs against MATLAB OPR (criterion S3). Needs $PYOPR_DATA/opr/ref/01_04; skipped otherwise."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PYOPR_DATA", ROOT / "data"))
SHEET = Path(os.environ.get("PYOPR_PARAMS", Path.home() / "Documents/GitHub/opr_params")) / "rds_param_2017_Greenland_P3.xlsx"


@pytest.mark.skipif(not (DATA / "opr/ref/01_04/data_load_wfs.mat").exists() or not SHEET.exists(),
                    reason="MATLAB reference or parameter sheet not available")
def test_data_load_wfs_matches_matlab():
    sys.path.insert(0, str(ROOT / "scripts" / "01_single_records"))
    from compare_01_04 import main
    assert main(DATA, SHEET)


def test_rat_and_hanning():
    from pyopr.mfuncs import hanning, rat
    assert rat(30e6 / (1e9 / 9)) == (27.0, 100.0)
    w = hanning(5).ravel()
    assert w[0] == w[-1] and abs(w[2] - 1.0) < 1e-15
