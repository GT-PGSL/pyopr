"""Stage 08, task 08.02: get_raw_files_sub (pyopr/raw_files.py). The MATLAB comparison (criterion F1) runs with
MATLAB OPR (comparison script kept with the development notes); here: OPR's rules on a small hand-made records struct,
and the 2017 cases of MATLAB's reference file when it and the 2017 support files are present (data/opr/ref/08,
data/opr/support)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pyopr.mvalue import mat
from pyopr.raw_files import get_raw_files_sub

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PYOPR_DATA", ROOT / "data"))


def _param(version=403):
    return {"records": {"file": {"version": mat(version), "boards": np.array([["board0", "board1"]], dtype=object),
                                 "base_dir": "/archive/2099_Test", "board_folder_name": "/20990101/%b"}},
            "data_path": "/unused", "radar_name": "rds", "season_name": "2099_Test", "day_seg": "20990101_01"}


def _records():
    rrn = np.empty((1, 2), dtype=object)
    rfn = np.empty((1, 2), dtype=object)
    for b in range(2):
        rrn[0, b] = np.array([[1.0, 11.0, 21.0]])                      # files start at records 1, 11, 21
        fn = np.empty((1, 3), dtype=object)
        for k in range(3):
            fn[0, k] = f"f{b}_{k}.bin"
        rfn[0, b] = fn
    offset = np.tile(np.arange(30, dtype=float) * 100, (2, 1))
    offset[1, 10] = -50.0                                               # board1: record 11 starts in file 1
    return {"relative_rec_num": rrn, "relative_filename": rfn, "offset": offset}


def test_files_per_board_and_previous_file():
    li = get_raw_files_sub(_param(), [[1, 1], [1, 5]], _records(), np.arange(11, 22))
    assert li["board_idx"] == [1, 2]
    assert li["filenames"][0] == ["/archive/2099_Test/20990101/board0/f0_1.bin", "/archive/2099_Test/20990101/board0/f0_2.bin"]
    # board1's first record has a negative offset, so the file before it is added (lines 12-14)
    assert li["filenames"][1] == ["/archive/2099_Test/20990101/board1/f1_0.bin", "/archive/2099_Test/20990101/board1/f1_1.bin",
                                  "/archive/2099_Test/20990101/board1/f1_2.bin"]
    # file_idx is the last board's (OPR overwrites it in the board loop); one longer because of the added file
    assert li["file_idx"].tolist() == [1] + [2] * 10 + [3]
    assert li["offset"].shape == (2, 11)


def test_missing_record_marker_is_not_a_previous_file():
    r = _records()
    r["offset"][1, 10] = -2.0 ** 31
    li = get_raw_files_sub(_param(), [[1, 5]], r, np.arange(11, 22))
    assert [Path(f).name for f in li["filenames"][0]] == ["f1_1.bin", "f1_2.bin"]


def test_version_414_raises():
    with pytest.raises(NotImplementedError, match="414"):
        get_raw_files_sub(_param(414), [[1, 1]], _records(), [1])


REF = DATA / "opr/ref/08/get_raw_files_ref.mat"
SHEETS = Path(os.environ.get("OPR_PARAMS", Path.home() / "Documents/GitHub/opr_params"))


@pytest.mark.skipif(not (REF.exists() and (DATA / "opr/support/records/rds/2017_Greenland_P3").exists()
                         and SHEETS.exists()), reason="F1 reference or 2017 support files not present")
def test_matches_matlab_2017_frames(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts/08_access"))
    import json
    import compare_f1
    from pyopr.matfile import loadmat
    ref = loadmat(str(REF))["ref"]
    keep = [r for r in ref if r["seg"] == "20170502_01"]
    small = tmp_path / "ref.mat"
    from pyopr.matwrite import savemat
    from pyopr.mvalue import StructArray
    savemat(str(small), {"ref": StructArray(keep)})
    startup = tmp_path / "startup.json"
    startup.write_text(json.dumps({"param_path": str(SHEETS), "support_path": str(DATA / "opr/support"),
                                   "data_path": str(DATA / "raw"), "out_path": str(tmp_path / "out")}))
    assert compare_f1.main(str(small), str(startup))
