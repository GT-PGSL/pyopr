"""Stage 08, task 08.03: the project file, the profile built from work_folder, [changes], and the checks that stop a
run with a one-line message before anything is downloaded or processed (criteria F10 and F12, download mode)."""
import os
from pathlib import Path

import numpy as np
import pytest

from pyopr.project import (ProjectError, build, check_write_paths, check_work_folder, load_project, param_override,
                           profile, select_params)

ROOT = Path(__file__).resolve().parents[1]
SHEETS = Path(os.environ.get("OPR_PARAMS", Path.home() / "Documents/GitHub/opr_params"))
SHEET_2018 = SHEETS / "rds_param_2018_Greenland_P3.xlsx"

BASE = '''season = "2018_Greenland_P3"
steps = ["qlook", "sar", "array"]
work_folder = "{work}"
raw_from = "ssh:cresis-gw"
workers = 8
{extra}
[flights]
20180422_01 = [2, 3]
{tables}'''


def _write(tmp_path, extra="", tables="", work=None, text=None):
    work = work or str(tmp_path / "work")
    fn = tmp_path / "p.toml"
    fn.write_text(text if text is not None else BASE.format(work=work, extra=extra, tables=tables))
    return str(fn)


def test_example_project_file_loads():
    p = load_project(ROOT / "examples/my_project.toml")
    assert p["season"] == "2018_Greenland_P3" and p["steps"] == ["qlook", "sar", "array"]
    assert p["raw_from"] == "ssh" and p["host"] == "cresis-gw" and p["flights"] == {"20180422_01": [2, 3]}


def test_defaults_and_order(tmp_path):
    p = load_project(_write(tmp_path, tables='[tools]\nconfirm_downloads = false\n').replace("x", "x"))
    assert p["workers"] == 8 and p["sheet"] is None and p["tools"]["confirm_downloads"] is False
    p = load_project(_write(tmp_path, text=BASE.format(work=tmp_path, extra="", tables="").replace(
        '["qlook", "sar", "array"]', '["array", "qlook"]').replace("[2, 3]", "[]")))
    assert p["steps"] == ["qlook", "array"]                 # OPR's order
    assert p["flights"] == {"20180422_01": None}             # [] = every frame


def test_profile_below_work_folder(tmp_path):
    p = load_project(_write(tmp_path))
    g = profile(p)
    w = str(tmp_path / "work")
    assert g["param_path"] == f"{w}/opr_params" and g["support_path"] == f"{w}/opr_support"
    assert g["data_path"] == f"{w}/raw" and g["out_path"] == f"{w}/out" and g["opr_tmp_path"] == f"{w}/out/opr_tmp"
    o = param_override(p)
    assert o["records"]["file"]["base_dir"] == f"{w}/raw/2018_Greenland_P3"


def test_changes_become_param_override(tmp_path):
    p = load_project(_write(tmp_path, tables='[changes]\n"array.method" = "standardphase"\n"array.line_rng" = 0\n'
                                             '"qlook.motion_comp" = true\n"sar.sigma_x" = 2.5\n'))
    o = param_override(p)
    assert o["array"]["method"] == "standardphase"
    assert np.array_equal(o["array"]["line_rng"], [[0.0]]) and o["qlook"]["motion_comp"].dtype == bool
    assert float(o["sar"]["sigma_x"][0, 0]) == 2.5


@pytest.mark.parametrize("extra,tables,match", [
    ("colour = 1", "", "unknown field colour"),
    ("", "[tools]\nfigurs = true\n", "did you mean figures"),
    ("", "", None),
])
def test_unknown_fields(tmp_path, extra, tables, match):
    fn = _write(tmp_path, extra=extra, tables=tables)
    if match is None:
        load_project(fn)
        return
    with pytest.raises(ProjectError, match=match):
        load_project(fn)


@pytest.mark.parametrize("old,new,match", [
    ('season = "2018_Greenland_P3"', 'season = "Greenland"', "not a season name"),
    ('["qlook", "sar", "array"]', '["qlook", "focus"]', "unknown field focus in steps"),
    ('"ssh:cresis-gw"', '"in_place"', "not available yet"),
    ('"ssh:cresis-gw"', '"cresis-gw"', "ssh:<your gateway entry>"),
    ("workers = 8", "workers = 0", "at least 1"),
    ("20180422_01 = [2, 3]", "2018042201 = [2]", "not a segment name"),
    ("20180422_01 = [2, 3]", "20180422_01 = [0]", "list of frame numbers"),
])
def test_bad_values_one_line(tmp_path, old, new, match):
    fn = _write(tmp_path)
    Path(fn).write_text(Path(fn).read_text().replace(old, new))
    with pytest.raises(ProjectError, match=match) as e:
        load_project(fn)
    assert "\n" not in str(e.value)


def test_fields_after_a_table_heading(tmp_path):
    text = 'season = "2018_Greenland_P3"\nsteps = ["qlook"]\n[flights]\n20180422_01 = [2]\nwork_folder = "/w"\n' \
           'raw_from = "ssh:cresis-gw"\n'
    with pytest.raises(ProjectError, match=r"work_folder is inside \[flights\]"):
        load_project(_write(tmp_path, text=text))


def test_missing_and_invalid_file(tmp_path):
    with pytest.raises(ProjectError, match="does not exist"):
        load_project(tmp_path / "nothing.toml")
    with pytest.raises(ProjectError, match="not a valid project file"):
        load_project(_write(tmp_path, text="season = \n"))
    with pytest.raises(ProjectError, match="has no work_folder"):
        load_project(_write(tmp_path, text='season = "2018_Greenland_P3"\nsteps = ["qlook"]\n'
                                           'raw_from = "ssh:x"\n[flights]\n20180422_01 = [2]\n'))


def test_work_folder_checks(tmp_path):
    p = load_project(_write(tmp_path))
    with pytest.raises(ProjectError, match="does not exist; create it first"):
        check_work_folder(p)
    (tmp_path / "work").mkdir()
    check_work_folder(p)


def test_read_only_rule(tmp_path):
    # directly inside a CReSIS source root
    p = load_project(_write(tmp_path, work="/cresis/dataproducts/opr_data/mine"))
    with pytest.raises(ProjectError, match="output inside a source folder"):
        check_write_paths(p)
    # through a symbolic link into a listed read-only folder
    src = tmp_path / "shared"
    (src / "sub").mkdir(parents=True)
    os.symlink(src / "sub", tmp_path / "link")
    p = load_project(_write(tmp_path, work=str(tmp_path / "link" / "work"), extra=f'read_only = ["{src}"]'))
    with pytest.raises(ProjectError, match="read-only source"):
        check_write_paths(p)
    # a fake CReSIS root given as a parameter (as the fake-archive tests do)
    p = load_project(_write(tmp_path, work=str(tmp_path / "fake_cresis" / "data" / "w")))
    with pytest.raises(ProjectError):
        check_write_paths(p, roots=[str(tmp_path / "fake_cresis" / "data")])
    p = load_project(_write(tmp_path))
    check_write_paths(p, roots=[str(tmp_path / "fake_cresis" / "data")])


@pytest.mark.skipif(not SHEET_2018.exists(), reason="2018 sheet not found")
def test_sheet_rows_and_chain(tmp_path):
    p = load_project(_write(tmp_path))
    params = select_params(p, str(SHEET_2018))
    assert [x["day_seg"] for x in params] == ["20180422_01"]
    assert np.array_equal(params[0]["cmd"]["frms"], [[2.0, 3.0]]) and params[0]["cmd"]["qlook"] == 1
    _, override, chain = build(p, str(SHEET_2018))
    assert [s for s, _ in chain[0][1]] == ["qlook", "sar", "array"]


@pytest.mark.skipif(not SHEET_2018.exists(), reason="2018 sheet not found")
def test_unknown_segment_and_unported_option(tmp_path):
    fn = _write(tmp_path)
    Path(fn).write_text(Path(fn).read_text().replace("20180422_01 = [2, 3]", "20180422_09 = [2]"))
    with pytest.raises(ProjectError, match="unknown segment 20180422_09.*segments of 20180422: 20180422_01"):
        select_params(load_project(fn), str(SHEET_2018))
    p = load_project(_write(tmp_path, tables='[changes]\n"sar.sar_type" = "tdbp"\n'))
    with pytest.raises(ProjectError, match="not ported or not valid.*sar_type"):
        build(p, str(SHEET_2018))


def test_stored_bytes_of_matlab_like_values():
    """The SAR size estimate counts the stored structures (wfs, param_sar) by their arrays and text."""
    import numpy as np
    from pyopr.mvalue import StructArray
    from pyopr.project import _nbytes
    wfs = StructArray([{"ref": np.zeros((1, 10), complex), "name": "ab"}, {"ref": np.zeros((1, 5), complex),
                                                                          "name": "c"}])
    cell = np.empty((1, 2), dtype=object)
    cell[0, 0], cell[0, 1] = np.zeros(3), "xy"
    assert _nbytes({"radar": {"wfs": wfs}, "c": cell, "n": 1.0}) == 16 * 15 + 2 * 3 + 8 * 3 + 2 * 2 + 8
