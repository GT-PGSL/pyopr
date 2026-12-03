"""Task 01.02: parameter-sheet reader against MATLAB OPR (criterion S3).

Needs the MATLAB reference (scripts/01_single_records/ref_01_02_read_param_xls.m) in $PYOPR_DATA/opr/ref/01_02
and the sheet in $PYOPR_PARAMS (opr_params folder). Skipped when either is missing.
"""
import os
from pathlib import Path

import pytest

DATA = Path(os.environ.get("PYOPR_DATA", Path(__file__).resolve().parents[1] / "data"))
PARAMS = Path(os.environ.get("PYOPR_PARAMS", Path.home() / "Documents/GitHub/opr_params"))
REF = DATA / "opr" / "ref" / "01_02"
SHEET = PARAMS / "rds_param_2017_Greenland_P3.xlsx"

pytestmark = pytest.mark.skipif(not (REF / "read_param_xls.mat").exists() or not SHEET.exists(),
                                reason="MATLAB reference or parameter sheet not available")


def test_read_param_xls_matches_matlab():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "01_single_records"))
    from compare_01_02 import main
    assert main(REF, SHEET)


def test_eval_sheet_expr_rejects_unsupported():
    from pyopr.mvalue import eval_sheet_expr
    for text in ["system('ls')", "x = 1", "a.^2", "@(x) x+1"]:
        with pytest.raises((NotImplementedError, ValueError)):
            eval_sheet_expr(text)
