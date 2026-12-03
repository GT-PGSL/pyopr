"""Task 01.03: records_load and frames_load against MATLAB OPR (criterion S3). Needs the MATLAB reference
(scripts/01_single_records/ref_01_03_records_frames.m) in $PYOPR_DATA/opr/ref/01_03; skipped otherwise."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PYOPR_DATA", ROOT / "data"))
PARAMS = Path(os.environ.get("PYOPR_PARAMS", Path.home() / "Documents/GitHub/opr_params"))
SHEET = PARAMS / "rds_param_2017_Greenland_P3.xlsx"
CAPTURE = os.environ.get("PYOPR_CAPTURE")


@pytest.mark.skipif(not (DATA / "opr/ref/01_03/records_frames.mat").exists() or not SHEET.exists(),
                    reason="MATLAB reference or parameter sheet not available")
def test_records_frames_match_matlab():
    sys.path.insert(0, str(ROOT / "scripts" / "01_single_records"))
    from compare_01_03 import main
    assert main(DATA, SHEET, CAPTURE)
