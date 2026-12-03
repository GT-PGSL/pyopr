"""Stage 07: the driver (run_master / master.m) builds OPR's chain, and every unported step or option stops the
build before any file is written (criterion D4). Needs the 2017 sheet (OPR_PARAMS or ~/Documents/GitHub/opr_params)."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pyopr.driver import build_chain, load_startup, opr_set_params, run_master
from pyopr.params import read_param_xls

SHEET = Path(os.environ.get("OPR_PARAMS", Path.home() / "Documents/GitHub/opr_params")) / "rds_param_2017_Greenland_P3.xlsx"
pytestmark = pytest.mark.skipif(not SHEET.exists(), reason="2017 parameter sheet not found")


@pytest.fixture(scope="module")
def params():
    return read_param_xls(str(SHEET))


@pytest.fixture()
def startup(tmp_path):
    fn = tmp_path / "startup.json"
    fn.write_text(json.dumps({"param_path": str(SHEET.parent), "data_path": str(tmp_path / "raw"),
                              "support_path": str(tmp_path / "support"), "out_path": str(tmp_path / "out")}))
    return load_startup(str(fn))


def _sel(params, **cmd):
    p = params
    for k, v in cmd.items():
        p = opr_set_params(p, f"cmd.{k}", v, "day_seg", "20170502_01")
    return p


def test_chain_order_as_master(params, startup):
    p = _sel(params, frms=70, qlook=1, sar=1, array=1)
    chain = build_chain(p, startup)
    assert [seg for seg, _ in chain] == ["20170502_01"]
    assert [s for s, _ in chain[0][1]] == ["qlook", "sar", "array"]


def test_dry_run_writes_nothing(params, startup, tmp_path):
    p = _sel(params, frms=70, qlook=1)
    out = run_master(p, startup=startup, dry_run=True)
    assert out == {"20170502_01": ["qlook"]}
    assert not (tmp_path / "out").exists()


def test_numeric_generic_stops(params, startup):
    with pytest.raises(ValueError, match="numeric true"):
        build_chain(_sel(params, generic=1), startup)


def test_generic_analysis_cell_reads_worksheet(params, startup):
    p = opr_set_params(params, "cmd.generic", [["analysis", ["analysis_noise", "analysis"]]], "day_seg", "20170426_06")
    chain = build_chain(p, startup)
    (seg, stages), = chain
    assert seg == "20170426_06" and [s for s, _ in stages] == ["analysis"]
    a = stages[0][1]["analysis"]
    assert float(np.ravel(a["block_size"])[0]) == 6000


@pytest.mark.parametrize("override,match", [
    ({"sar": {"sar_type": "tdbp"}}, "sar_type"),
    ({"array": {"method": "music"}}, "music"),
    ({"cluster": {"rerun_only": True}}, "rerun_only"),
    ({"opr_file_lock": True}, "opr_file_lock"),
])
def test_unported_options_stop(params, startup, override, match):
    p = _sel(params, frms=70, sar=1, array=1)
    o = copy.deepcopy(startup)
    o.update(override) if "opr_file_lock" in override else None
    with pytest.raises(NotImplementedError, match=match):
        build_chain(p, o if "opr_file_lock" in override else _merge(o, override))


def _merge(a, b):
    from pyopr.qlook import merge_structs
    return merge_structs(copy.deepcopy(a), copy.deepcopy(b))


def test_records_step_stops(params, startup):
    with pytest.raises(NotImplementedError, match="records_create"):
        build_chain(_sel(params, records=1), startup)


def test_other_generic_step_stops(params, startup):
    with pytest.raises(NotImplementedError, match="post"):
        build_chain(opr_set_params(params, "cmd.generic", ["post"], "day_seg", "20170502_01"), startup)


def test_other_analysis_method_stops(params, startup):
    p = opr_set_params(params, "cmd.generic", [["analysis", ["analysis_noise", "analysis"]]], "day_seg", "20170426_06")
    o = _merge(startup, {"analysis": {"cmd": [{"method": "specular"}]}})
    with pytest.raises(NotImplementedError, match="specular"):
        build_chain(p, o)


def test_opr_set_params_filter(params):
    p = opr_set_params(params, "cmd.qlook", 1, "day_seg", "20170502")
    hit = [q["day_seg"] for q in p if q["cmd"]["qlook"] == 1]
    assert hit and all(h.startswith("20170502") for h in hit)


def test_startup_comments_not_in_params(tmp_path):
    fn = tmp_path / "s.json"
    fn.write_text(json.dumps({"_note": "x", "data_path": "a", "support_path": "b", "out_path": "c"}))
    g = load_startup(str(fn))
    assert "_note" not in g and g["out_path"] == "c"


def test_generic_rename_keeps_only_new_field():
    p = read_param_xls(str(SHEET), "20170426_06", ["analysis_noise", "analysis"])[0]
    assert "analysis" in p and "analysis_noise" not in p


def test_other_collation_stops(startup):
    from pyopr.driver import run_collate_coh_noise
    p = read_param_xls(str(SHEET), "20170426_06", ["analysis_noise", "analysis"])
    p = opr_set_params(p, "cmd.generic", 1, "day_seg", "20170426_06")
    for o, match in (({"collate_coh_noise": {"method": ["firdec"]}}, "method"),
                     ({"collate_coh_noise": {"dft_corr_time": [10.0]}}, "dft_corr_time")):
        with pytest.raises(NotImplementedError, match=match):
            run_collate_coh_noise(p, o, startup)
    assert not Path(startup["out_path"]).exists()


def test_old_sheet_version_stops(tmp_path):
    import openpyxl
    wb = openpyxl.load_workbook(str(SHEET))
    wb.worksheets[0]["B1"] = "3.0"
    old = tmp_path / "rds_param_old.xlsx"
    wb.save(str(old))
    with pytest.raises(NotImplementedError, match="version < 4"):
        read_param_xls(str(old))


def test_dry_run_describes_steps(params, startup, tmp_path, capsys):
    """The dry-run printout (inbox 2026-12-01): frames, each step's key settings and output folder, and the boards
    and raw-file folders of the steps that read raw data (base_dir joined as MATLAB's fullfile)."""
    from pyopr.driver import describe_chain
    p = _sel(params, frms=[70, 71], qlook=1, sar=1, array=1)
    override = copy.deepcopy(startup)
    override["records"] = {"file": {"base_dir": "/data/raw/2017_Greenland_P3/"}}
    lines = describe_chain(build_chain(p, override))
    out = tmp_path / "out" / "rds" / "2017_Greenland_P3"
    assert lines[0] == "  20170502_01: qlook -> sar -> array"
    assert lines[1].startswith("    frames: cannot read the frames file")        # no frames file in tmp support
    assert lines[2:] == [
        "    qlook: 3 images, dec 50, inc_dec 10, motion_comp 0, surf.en 0",
        f"      output: {out / 'CSARP_qlook' / '20170502_01'}",
        "      raw board1: /data/raw/2017_Greenland_P3/20170502/board1",
        "      raw board2: /data/raw/2017_Greenland_P3/20170502/board2",
        "    sar: fk, 3 images, sigma_x 2.5, chunk_len 5000",
        f"      output: {out / 'CSARP_sar' / '20170502_01'}",
        "      raw board1: /data/raw/2017_Greenland_P3/20170502/board1",
        "      raw board2: /data/raw/2017_Greenland_P3/20170502/board2",
        "    array: method mvdr, 3 images",
        f"      input: {out / 'CSARP_sar' / '20170502_01'}",
        f"      output: {out / 'CSARP_mvdr' / '20170502_01'}",
    ]
    run_master(p, override, startup=startup, dry_run=True)
    assert "      raw board2: /data/raw/2017_Greenland_P3/20170502/board2" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


SHEET_2018 = SHEET.parent / "rds_param_2018_Greenland_P3.xlsx"


@pytest.mark.skipif(not SHEET_2018.exists(), reason="2018 parameter sheet not found")
def test_dry_run_2018_boards_per_step(startup):
    """2018 sheet: six waveforms, qlook reads board 2 only and SAR boards 0-3; board_folder_name '/20180422/%b'
    (leading slash) stays below base_dir."""
    from pyopr.driver import describe_chain
    p = read_param_xls(str(SHEET_2018), "20180422_01")
    p = opr_set_params(p, "cmd.qlook", 1, "day_seg", "20180422_01")
    p = opr_set_params(p, "cmd.sar", 1, "day_seg", "20180422_01")
    override = copy.deepcopy(startup)
    override["records"] = {"file": {"base_dir": "/data/raw/2018_Greenland_P3"}}
    lines = describe_chain(build_chain(p, override))
    raw = [ln.strip() for ln in lines if ln.strip().startswith("raw ")]
    assert raw == ["raw board2: /data/raw/2018_Greenland_P3/20180422/board2"] + \
        [f"raw board{b}: /data/raw/2018_Greenland_P3/20180422/board{b}" for b in range(4)]
    assert "    qlook: 3 images, dec 20, inc_dec 5, motion_comp 0, surf.en 0" in lines
