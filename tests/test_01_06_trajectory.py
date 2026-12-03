"""Task 01.06: record positions against MATLAB OPR captures (criteria S5-S8, S3). Needs $PYOPR_CAPTURE."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = os.environ.get("PYOPR_CAPTURE")


@pytest.mark.skipif(not CAPTURE, reason="set PYOPR_CAPTURE to a folder of run1 captures")
def test_trajectories_match_matlab():
    sys.path.insert(0, str(ROOT / "scripts" / "01_single_records"))
    from compare_01_06 import main
    assert main(CAPTURE)


def test_ecef_round_trip():
    import numpy as np
    from pyopr.trajectory import ecef2geodetic, geodetic2ecef
    x, y, z = geodetic2ecef(np.array([66.97]), np.array([-48.5]), np.array([1500.0]))
    lat, lon, h = ecef2geodetic(x, y, z)
    assert abs(lat[0] - 66.97) < 1e-12 and abs(lon[0] + 48.5) < 1e-12 and abs(h[0] - 1500) < 1e-6
