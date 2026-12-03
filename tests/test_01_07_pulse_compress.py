"""Task 01.07: pulse compression against MATLAB OPR captures (criterion S3). Needs $PYOPR_CAPTURE."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = os.environ.get("PYOPR_CAPTURE")


@pytest.mark.skipif(not CAPTURE, reason="set PYOPR_CAPTURE to a folder of run1 captures")
def test_pulse_compress_matches_matlab():
    sys.path.insert(0, str(ROOT / "scripts" / "01_single_records"))
    from compare_01_07 import main
    assert main(CAPTURE)


def test_resample_length_and_dc_gain():
    from pyopr.pulse_compress import resample
    y = resample(np.ones((1000, 1)), 27, 100)
    assert y.shape == (270, 1)
    assert abs(y[135, 0] - 1) < 1e-3
