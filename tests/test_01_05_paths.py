"""Raw-file folders as OPR builds them (get_segment_file_list.m line 219: fullfile(opr_filename_data(...),
board_folder_name)). Expected values from MATLAB R2024a fullfile on macOS (2026-11-30). Many sheets from 2013 on
write board_folder_name with a leading slash ('/20180422/%b'); MATLAB's fullfile still joins it to base_dir."""
from pathlib import Path

import pytest

from pyopr.data_load import segment_base_dir
from pyopr.mfuncs import fullfile

SHEETS = Path.home() / "Documents/GitHub/opr_params"

MATLAB = [
    (("/a/raw/2018/", "/20180422/board1"), "/a/raw/2018/20180422/board1"),
    (("/a/raw/2018", "20180422/board1"), "/a/raw/2018/20180422/board1"),
    (("/a/raw//x", "b"), "/a/raw/x/b"),
    (("/a/", "//b//c/"), "/a/b/c/"),
    (("/a", "P6-217_ICEBIRD_2019-1903080101//chan1"), "/a/P6-217_ICEBIRD_2019-1903080101/chan1"),
    (("/a/./b", "c"), "/a/b/c"),
    (("", "/20180422/board1"), "/20180422/board1"),
    (("/a/raw/2017/", "20170502/board1"), "/a/raw/2017/20170502/board1"),
    (("/a", "b\\c"), "/a/b\\c"),
]


@pytest.mark.parametrize("parts,expected", MATLAB)
def test_fullfile_matches_matlab(parts, expected):
    assert fullfile(*parts) == expected


def _param(day_seg, board_folder_name):
    return {"day_seg": day_seg, "data_path": "/x/raw", "radar_name": "mcords3", "season_name": "s",
            "records": {"file": {"base_dir": "/path/to/opr_data/raw/2018_Greenland_P3",
                                 "board_folder_name": board_folder_name,
                                 "boards": [["board0", "board1", "board2", "board3"]]}}}


def test_leading_slash_board_folder():
    p = _param("20180422_01", "/20180422/%b")
    assert segment_base_dir(p, 2) == "/path/to/opr_data/raw/2018_Greenland_P3/20180422/board1"


def test_relative_board_folder_unchanged():
    p = _param("20170502_01", "20170502/%b")
    assert segment_base_dir(p, 2) == "/path/to/opr_data/raw/2018_Greenland_P3/20170502/board1"


@pytest.mark.skipif(not (SHEETS / "rds_param_2018_Greenland_P3.xlsx").exists(), reason="opr_params not present")
def test_2018_sheet_row():
    from pyopr.params import read_param_xls
    p = read_param_xls(str(SHEETS / "rds_param_2018_Greenland_P3.xlsx"), "20180422_01")[0]
    p["records"]["file"]["base_dir"] = "/path/to/opr_data/raw/2018_Greenland_P3"
    assert segment_base_dir(p, 2) == "/path/to/opr_data/raw/2018_Greenland_P3/20180422/board1"
