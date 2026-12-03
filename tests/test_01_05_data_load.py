"""Task 01.05: data_load against MATLAB OPR captures. Needs $PYOPR_CAPTURE (folder of <tag>_load.mat) and raw
files under $PYOPR_RAW (default $PYOPR_DATA/raw); skipped otherwise. Long: about a minute per 20,000-record block."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PYOPR_DATA", ROOT / "data"))
CAPTURE = os.environ.get("PYOPR_CAPTURE")


@pytest.mark.skipif(not CAPTURE, reason="set PYOPR_CAPTURE to a folder of run1 captures")
def test_data_load_matches_matlab():
    sys.path.insert(0, str(ROOT / "scripts" / "01_single_records"))
    from compare_01_05 import main
    raw = DATA / "opr/ref/01_05"
    assert main(DATA, CAPTURE, raw if raw.exists() else None)
