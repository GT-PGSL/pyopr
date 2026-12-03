"""Stage 08, tasks 08.04-08.05: plan and fetch against a fake CReSIS archive on this machine (criteria F4, F5, F10,
F12). The archive holds CReSIS's real 2017 sheet, records, frames and surface-layer files and small stand-ins for the
raw files (the fetch does not look inside them); processing is not run here (mode 'fetch').
Needs the 2017 sheet (OPR_PARAMS or ~/Documents/GitHub/opr_params) and data/opr/support (2017 records and frames) and
a 2017 CSARP_layer copy under data/opr/out."""
import glob
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from pyopr import project as P
from pyopr.matfile import loadmat

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PYOPR_DATA", ROOT / "data"))
SHEETS = Path(os.environ.get("OPR_PARAMS", Path.home() / "Documents/GitHub/opr_params"))
SEASON, SEG = "2017_Greenland_P3", "20170502_01"
REC = DATA / f"opr/support/records/rds/{SEASON}/records_{SEG}.mat"
FRM = DATA / f"opr/support/frames/rds/{SEASON}/frames_{SEG}.mat"
LAYERS = sorted(glob.glob(str(DATA / f"opr/out/*/rds/{SEASON}/CSARP_layer/{SEG}")))
pytestmark = pytest.mark.skipif(not (REC.exists() and FRM.exists() and LAYERS and SHEETS.exists()),
                                reason="2017 support files, layer or sheet not present")


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    """A fake server: raw/MCoRDS/<season>/20170502/board<N>/<files>, dataproducts working and public copies. The
    working copy's frames file is unreadable (as the 2018 frames file is for users outside group aq-opr), so the
    public copy must be used."""
    base = tmp_path_factory.mktemp("fake_cresis")
    server = {"raw": str(base / "data"), "work": str(base / "dataproducts/opr_data"),
              "public": str(base / "dataproducts/public/data")}
    # as on CReSIS's server, the working copy is reached through a link to another folder (2026-12-02)
    (base / "scratch_opr_data").mkdir()
    (base / "dataproducts").mkdir()
    os.symlink(base / "scratch_opr_data", base / "dataproducts/opr_data")
    sup = f"opr_support/{{}}/rds/{SEASON}/{{}}_{SEG}.mat"
    for root in ("work", "public"):
        for kind, src in (("records", REC), ("frames", FRM)):
            fn = Path(server[root]) / sup.format(kind, kind)
            fn.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src, fn)
    work_frames = Path(server["work"]) / sup.format("frames", "frames")
    os.unlink(work_frames)
    shutil.copy(FRM, work_frames)
    os.chmod(work_frames, 0)
    lay = Path(server["work"]) / f"rds/{SEASON}/CSARP_layer/{SEG}"
    shutil.copytree(LAYERS[0], lay)
    # raw stand-ins: every file the records name, on every board, 2000 bytes with the file's own content
    names = loadmat(str(REC), ["relative_filename"])["relative_filename"]
    boards = ["board0", "board1", "board2", "board3"]
    for b, cell in zip(boards, np.asarray(names, dtype=object).ravel(order="F")):
        d = Path(server["raw"]) / f"MCoRDS/{SEASON}/20170502/{b}"
        d.mkdir(parents=True, exist_ok=True)
        for n in np.asarray(cell, dtype=object).ravel(order="F"):
            (d / str(n)).write_bytes((str(n) * 200)[:2000].encode().ljust(2000, b"."))
    yield server
    os.chmod(work_frames, 0o644)


def _project(tmp_path, steps='["qlook"]', tools="confirm_downloads = false", work=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    work = work or tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "opr_params").mkdir(exist_ok=True)
    shutil.copy(SHEETS / f"rds_param_{SEASON}.xlsx", work / "opr_params")
    fn = tmp_path / "p.toml"
    fn.write_text(f'season = "{SEASON}"\nsteps = {steps}\nwork_folder = "{work}"\nraw_from = "ssh:fake"\n'
                  f'workers = 2\n[flights]\n{SEG} = [70]\n[tools]\n{tools}\n')
    return str(fn), work


def test_fetch_then_nothing_twice(archive, tmp_path):
    fn, work = _project(tmp_path)
    pr = P.load_project(fn)
    t = P.LocalTransport()
    lines = []
    rec = P.run_project(fn, "fetch", transport=t, server=archive, out=lines.append)
    raw = [l for l in P.read_manifest(pr) if "/raw/" in l]
    assert raw and all(oct(os.stat(l).st_mode)[-3:] == "444" for l in raw)
    # batched: per stage (support, raw) one listing command, then one copy per local folder (no MD5: rsync checks)
    folders = {os.path.dirname(l) for l in P.read_manifest(pr)}
    copies = [c for c in t.log if c.startswith("rsync ")]
    assert len(copies) == len(folders) and t.commands == 2 + len(folders), "\n".join(t.log)
    man = P.read_manifest(pr)
    frames_local = [l for l in man if l.endswith(f"frames_{SEG}.mat")][0]
    assert "/public/" in man[frames_local]["source"]    # unreadable working copy -> public copy
    assert any("/opr_data/opr_support/records/" in e["source"] for e in man.values())
    assert os.path.exists(rec) and "[record]" in open(rec).read()
    # a second run: every file known from the manifest, so no command on the server at all
    t2 = P.LocalTransport(open_=False)
    P.run_project(fn, "fetch", transport=t2, server=archive, out=lambda s: None)
    assert t2.commands == 0


def _prefill(archive, tmp_path, tools):
    """A project whose work folder holds two planned raw files from an earlier fetch: one intact, one corrupted with
    the right size, and a third with the wrong size."""
    fn0, work0 = _project(tmp_path / "x", work=tmp_path / "w0")
    P.run_project(fn0, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)
    planned = sorted(l for l in P.read_manifest(P.load_project(fn0)) if "/raw/" in l)
    fn, work = _project(tmp_path / "y", tools=tools)
    loc = []
    for src in planned[:3]:
        dst = src.replace(str(work0), str(work))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        os.chmod(dst, 0o644)
        loc.append(dst)
    Path(loc[1]).write_bytes(b"x" * os.path.getsize(loc[1]))     # same size, wrong content
    Path(loc[2]).write_bytes(b"short")                           # another size
    return fn, planned, loc


def test_prefilled_files_size_check(archive, tmp_path):
    fn, planned, loc = _prefill(archive, tmp_path, "confirm_downloads = false")
    lines = []
    P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lines.append)
    man = P.read_manifest(P.load_project(fn))
    assert man[loc[0]]["how"] == man[loc[1]]["how"] == "present, size check"     # size check keeps both
    assert man[loc[2]]["how"] == "fetched, rsync check"                          # another size: downloaded again
    n = len(planned) - 2
    assert f" ✓ download        {n} raw files · " in " ".join(lines) or any(
        l.startswith(f" ✓ download        {n} raw files") for l in lines), lines
    assert (f" ✓ verify          {n} files checked during download · 1 already here had another size and were "
            "downloaded again · 2 already here (size check)") in lines
    i_dl = next(i for i, l in enumerate(lines) if l.startswith(" ✓ download"))
    assert i_dl < next(i for i, l in enumerate(lines) if l.startswith(" ✓ verify"))   # download, then verify


def test_prefilled_files_full_checksum(archive, tmp_path):
    fn, planned, loc = _prefill(archive, tmp_path, 'confirm_downloads = false\nverify = "full"')
    t = P.LocalTransport()
    lines = []
    P.run_project(fn, "fetch", transport=t, server=archive, out=lines.append)
    man = P.read_manifest(P.load_project(fn))
    assert man[loc[0]]["how"] == "present, full checksum"
    assert man[loc[1]]["how"] == "fetched, rsync check" and P.file_md5(loc[1]) == P.file_md5(planned[1])
    assert any(l.startswith(" ✓ verify") and "2 already here (full checksum); 1 differed and were downloaded again"
               in l for l in lines), lines
    assert sum(1 for c in t.log if "md5" in c) == 1                # one server checksum command, for the 2 files


def test_download_retries_a_failed_file_once(archive, tmp_path):
    class Flaky(P.LocalTransport):
        def __init__(self, fails):
            super().__init__()
            self.fails = fails

        def copy(self, sources, dest):
            if self.fails:
                self.fails -= 1
                super().copy(sources[1:], dest)        # one file does not arrive
                raise P.ProjectError("copy into x failed (rsync exit 23): file vanished")
            super().copy(sources, dest)
    fn, _ = _project(tmp_path / "a")
    t = Flaky(1)
    P.run_project(fn, "fetch", transport=t, server=archive, out=lambda s: None)
    assert all(oct(os.stat(l).st_mode)[-3:] == "444" for l in P.read_manifest(P.load_project(fn)))
    fn2, _ = _project(tmp_path / "b")
    with pytest.raises(P.ProjectError, match="after a second try") as e:
        P.run_project(fn2, "fetch", transport=Flaky(99), server=archive, out=lambda s: None)
    assert "\n" not in str(e.value)


def test_no_open_connection_one_line(archive, tmp_path):
    fn, _ = _project(tmp_path)
    t = P.LocalTransport(open_=False)
    with pytest.raises(P.ProjectError, match=r"no open connection to fake-archive: log in with") as e:
        P.run_project(fn, "fetch", transport=t, server=archive, out=lambda s: None)
    assert t.commands == 0 and "\n" not in str(e.value)


def test_check_fetches_support_files_only(archive, tmp_path):
    fn, work = _project(tmp_path)
    t = P.LocalTransport()
    lines = []
    P.run_project(fn, "check", transport=t, server=archive, out=lines.append)
    text = "\n".join(lines)
    assert " ✓ support files   records, frames, surface layer (downloaded 74 files, 0.5 GB)" in lines
    assert f" What     {SEASON} · segment {SEG} · frames 070" in lines
    assert "✓ support files   ready (fetched now: 74 files" in text and "↓ raw files       60 files" in text
    assert "0 here, 60 to download" in text and lines[-1].startswith(" Next:    pyopr run p.toml")
    assert os.path.exists(os.path.join(work, "opr_support")) and not os.path.exists(os.path.join(work, "raw", SEASON))
    assert t.commands == 1 + 3 + 1 and "sh -s" in t.log[-1]  # support: listing, 3 folder copies; raw: listing


def test_check_without_connection_downloads_nothing(archive, tmp_path):
    fn, work = _project(tmp_path)
    t = P.LocalTransport(open_=False)
    lines = []
    P.run_project(fn, "check", transport=t, server=archive, out=lines.append)
    text = "\n".join(lines)
    assert "↓ support files   to download" in text and "✗ CReSIS login    not open" in text
    assert " Next:    ssh fake (log in, then exit), then pyopr run p.toml --check" in lines
    assert t.commands == 0 and not os.path.exists(os.path.join(work, "opr_support"))


def test_check_after_fetch_shows_the_plan(archive, tmp_path):
    fn, work = _project(tmp_path)
    P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)
    lines = []
    P.run_project(fn, "check", transport=P.LocalTransport(open_=False), server=archive, out=lines.append)
    text = "\n".join(lines)
    assert " Steps    qlook   boards 1–2" in lines and "✓ support files   ready" in text
    assert "· all here" in text and "✓ CReSIS login    not needed (all files here)" in text, text


def test_disk_and_confirmation(archive, tmp_path, monkeypatch):
    fn, _ = _project(tmp_path, tools="confirm_downloads = true")
    with pytest.raises(P.ProjectError, match="stopped before downloading the raw files; the support files are kept"):
        P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None,
                      ask=lambda q: False)
    fn, _ = _project(tmp_path / "d", work=tmp_path / "w2")
    monkeypatch.setattr(P, "_free", lambda p: 10_000)
    with pytest.raises(P.ProjectError, match="not enough disk"):
        P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)


def test_unattended_confirmation_stops(archive, tmp_path, monkeypatch):
    fn, _ = _project(tmp_path, tools="confirm_downloads = true")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(P.ProjectError, match="no terminal to answer"):
        P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)


def test_work_folder_inside_the_archive(archive, tmp_path):
    w = Path(archive["work"]) / "mine"
    w.mkdir(exist_ok=True)
    fn, _ = _project(tmp_path, work=w)
    with pytest.raises(P.ProjectError, match="output inside a source folder"):
        P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)


def test_sheet_download(tmp_path):
    fn = tmp_path / "p.toml"
    fn.write_text(f'season = "{SEASON}"\nsteps = ["qlook"]\nwork_folder = "{tmp_path}"\nraw_from = "ssh:x"\n'
                  f'[flights]\n{SEG} = [70]\n')
    pr = P.load_project(str(fn))
    urls = []

    def http(url):
        urls.append(url)
        if "/api/" in url:
            return b'{"id": "' + b"a" * 40 + b'"}'
        return (SHEETS / f"rds_param_{SEASON}.xlsx").read_bytes()
    path, commit = P.fetch_sheet(pr, http=http)
    assert commit == "a" * 40 and urls[0].endswith("/repository/commits/main")
    assert urls[1] == f"https://gitlab.com/openpolarradar/opr_params/-/raw/{'a' * 40}/rds_param_{SEASON}.xlsx"
    assert P.sheet_file(pr) == (path, "a" * 40)


def test_run_record_is_a_project_file(archive, tmp_path):
    fn, work = _project(tmp_path, tools="confirm_downloads = false")
    (Path(work) / "opr_params" / f"rds_param_{SEASON}.xlsx.commit").write_text("b" * 40 + "\n")
    rec = P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lambda s: None)
    again = P.load_project(rec)                         # [record] is accepted and ignored
    orig = P.load_project(fn)
    for k in ("season", "steps", "work_folder", "workers", "flights", "changes", "tools", "host"):
        assert again[k] == orig[k], k
    assert again["sheet"] == "b" * 40                    # the sheet commit used is pinned
    text = open(rec).read()
    assert "connection_ids = " in text and "server_commands = " in text and 'opr_commit = "cae962a"' in text
    lines = []
    P.run_project(rec, "check", transport=P.LocalTransport(open_=False), server=archive, out=lines.append)
    assert any("· all here" in l for l in lines) and any("not needed (all files here)" in l for l in lines)



def test_connection_closed_after_downloads_unless_kept(archive, tmp_path):
    fn, _ = _project(tmp_path / "a")
    t = P.LocalTransport()
    lines = []
    rec = P.run_project(fn, "fetch", transport=t, server=archive, out=lines.append)
    assert not t.is_open() and any(l.startswith(" ✓ finished") and "CReSIS connection closed" in l for l in lines), lines
    text = open(rec).read()
    assert "server_bytes_checksummed = " in text and "server_bytes_copied = " in text
    t2 = P.LocalTransport(open_=True)                   # nothing left to download: no command, nothing closed
    P.run_project(fn, "fetch", transport=t2, server=archive, out=lambda s: None)
    assert t2.commands == 0 and t2.is_open()
    fn3, _ = _project(tmp_path / "b", tools="confirm_downloads = false\nkeep_connection = true")
    t3 = P.LocalTransport()
    P.run_project(fn3, "fetch", transport=t3, server=archive, out=lambda s: None)
    assert t3.commands > 0 and t3.is_open()


def test_run_shows_a_one_line_plan(archive, tmp_path):
    """Decision 2026-12-02: `pyopr run` shows a one-line plan before downloading; the full plan is for --check (and
    for a run the plan stops)."""
    fn, _ = _project(tmp_path)
    lines = []
    P.run_project(fn, "fetch", transport=P.LocalTransport(), server=archive, out=lines.append)
    plan = [l for l in lines if l.startswith(" ✓ plan")]
    assert len(plan) == 1 and "60 raw files" in plan[0] and "to download" in plan[0] and "disk" in plan[0]
    assert "login open" in plan[0] and not any(l.startswith("pyopr · plan for") for l in lines)
