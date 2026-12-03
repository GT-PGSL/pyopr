"""pyopr's project file and `pyopr run` (stage 08): one TOML file says which flights, which steps, where to work and
where the raw data come from; pyopr builds OPR's start-up profile from the work folder, plans the files each step
needs, fetches what is missing over the user's own SSH connection, processes with run_master and writes a run
record.

This module is pyopr's own and has no OPR counterpart. The OPR parts it calls are ported elsewhere: the parameter
sheet (pyopr.params), the driver (pyopr.driver), the records per task (pyopr.qlook, pyopr.sar) and the raw-file
lists (pyopr.raw_files).

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import difflib
import os
import re
import sys

import numpy as np

from .mvalue import mat

STEPS = ("qlook", "sar", "array", "analysis")
FIELDS = ("season", "steps", "work_folder", "raw_from", "workers", "sheet", "read_only", "flights", "changes", "tools",
          "record")
TOOLS = {"figures": False, "confirm_downloads": False, "search": False, "compare": False, "remove_raw": False,
         "keep_connection": False, "verify": "size"}
VERIFY = ("size", "full")     # files already on disk that pyopr did not download: size check, or full checksums
LATER_TOOLS = ("figures", "search", "compare", "remove_raw")     # not in the minimum version (stage 08 scope)
SOURCE_ROOTS = ("/cresis/data", "/cresis/dataproducts")          # pyopr never writes inside these
# OPR's start-up fields (gRadar) and their folders below work_folder
FOLDERS = {"param_path": "opr_params", "support_path": "opr_support", "data_path": "raw", "out_path": "out",
           "tmp_path": "tmp", "data_support_path": "metadata", "gis_path": "GIS_data"}
SEGMENT = re.compile(r"^\d{8}_\d{2}$")


class ProjectError(Exception):
    """A problem with the project, its settings or the machine, found before anything is downloaded or processed.
    The message is one line for the user."""


def read_toml(path):
    """A TOML file as a dict (tomllib from Python 3.11, tomli on 3.10)."""
    try:
        import tomllib
    except ModuleNotFoundError:          # Python 3.10
        import tomli as tomllib
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ProjectError(f"{path} is not a valid project file: {exc}") from None


def _unknown(name, known, where):
    near = difflib.get_close_matches(name, known, n=1)
    hint = f" (did you mean {near[0]}?)" if near else ""
    return ProjectError(f"unknown field {name}{where} in the project file{hint}")


def load_project(path):
    """Read and check a project file. Returns a dict with every field, defaults filled in: season, steps, work_folder
    (absolute), raw_from ('ssh' or 'in_place'), host (the SSH alias), workers, sheet (opr_params commit or None),
    read_only (list), flights ({segment: list of frames or None for the whole segment}), changes ({field: value}),
    tools (dict), file (the project file's path). Raises ProjectError with a one-line message."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        raise ProjectError(f"project file {path} does not exist")
    raw = read_toml(path)
    for table in ("flights", "changes", "tools"):
        misplaced = [k for k in raw.get(table, {}) if k in FIELDS] if isinstance(raw.get(table), dict) else []
        if misplaced:
            raise ProjectError(f"{misplaced[0]} is inside [{table}]: in TOML every line after a [table] heading belongs "
                               "to that table, so put season, steps, work_folder, raw_from and workers above the first "
                               "[table]")
    for k in raw:
        if k not in FIELDS:
            raise _unknown(k, FIELDS, "")
    for k in ("season", "steps", "work_folder", "raw_from", "flights"):
        if k not in raw:
            raise ProjectError(f"the project file has no {k} (see the example project file)")
    p = {"file": path}
    season = raw["season"]
    if not isinstance(season, str) or not re.match(r"^\d{4}_\w+$", season):
        raise ProjectError(f"season = {season!r} is not a season name like \"2018_Greenland_P3\"")
    p["season"] = season
    steps = raw["steps"]
    if isinstance(steps, str):
        steps = [steps]
    if not isinstance(steps, list) or not steps:
        raise ProjectError("steps must be a list such as [\"qlook\", \"sar\", \"array\"]")
    for s in steps:
        if s not in STEPS:
            raise _unknown(str(s), STEPS, " in steps")
    p["steps"] = [s for s in STEPS if s in steps]                 # OPR's order (master.m)
    wf = raw["work_folder"]
    if not isinstance(wf, str) or not wf:
        raise ProjectError("work_folder must be a folder path")
    wf = os.path.expanduser(wf)
    p["work_folder"] = os.path.abspath(os.path.join(os.path.dirname(path), wf))
    rf = raw["raw_from"]
    if isinstance(rf, str) and rf.startswith("ssh:") and len(rf) > 4:
        p["raw_from"], p["host"] = "ssh", rf[4:]
    elif rf == "in_place":
        raise ProjectError("raw_from = \"in_place\" is not available yet (reading on CReSIS's servers comes later); "
                           "use raw_from = \"ssh:<your gateway entry>\"")
    else:
        raise ProjectError(f"raw_from = {rf!r}: use \"ssh:<your gateway entry>\", for example \"ssh:cresis-gw\"")
    workers = raw.get("workers", 1)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ProjectError(f"workers = {workers!r} must be a whole number of at least 1")
    p["workers"] = workers
    sheet = raw.get("sheet")
    if sheet is not None and (not isinstance(sheet, str) or not re.match(r"^[0-9a-f]{7,40}$", sheet)):
        raise ProjectError(f"sheet = {sheet!r} must be an opr_params commit, for example \"b152491\"")
    p["sheet"] = sheet
    ro = raw.get("read_only", [])
    if not isinstance(ro, list) or not all(isinstance(x, str) for x in ro):
        raise ProjectError("read_only must be a list of folders")
    p["read_only"] = [os.path.abspath(os.path.expanduser(x)) for x in ro]
    fl = raw["flights"]
    if not isinstance(fl, dict) or not fl:
        raise ProjectError("[flights] must list at least one segment, for example 20180422_01 = [2, 3]")
    p["flights"] = {}
    for seg, frms in fl.items():
        if not SEGMENT.match(seg):
            raise ProjectError(f"{seg} in [flights] is not a segment name like 20180422_01")
        if not isinstance(frms, list) or not all(isinstance(f, int) and not isinstance(f, bool) and f >= 1 for f in frms):
            raise ProjectError(f"{seg} = {frms!r} in [flights] must be a list of frame numbers, or [] for every frame")
        p["flights"][seg] = sorted(set(frms)) or None
    ch = raw.get("changes", {})
    if not isinstance(ch, dict):
        raise ProjectError("[changes] must hold lines like \"array.method\" = \"standard\"")
    p["changes"] = {}
    for k, v in _flatten(ch).items():
        if not re.match(r"^[A-Za-z]\w*(\.[A-Za-z]\w*)+$", k):
            raise ProjectError(f"{k} in [changes] is not a sheet field name like \"array.method\"")
        p["changes"][k] = v
    tools = dict(TOOLS)
    for k, v in raw.get("tools", {}).items():
        if k not in TOOLS:
            raise _unknown(k, tuple(TOOLS), " in [tools]")
        if k == "verify":
            if v not in VERIFY:
                raise ProjectError(f"verify = {v!r} in [tools] must be \"size\" or \"full\"")
        elif not isinstance(v, bool):
            raise ProjectError(f"{k} = {v!r} in [tools] must be true or false")
        tools[k] = v
    p["tools"] = tools
    return p


def _flatten(d, prefix=""):
    """[changes] written either as "array.method" = ... or as a nested table [changes.array] method = ..."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def later_tools(project):
    """Tools set to true that the minimum version does not have yet (a note is printed; the run goes on)."""
    return [t for t in LATER_TOOLS if project["tools"][t]]


def profile(project):
    """OPR's start-up profile (gRadar fields) below work_folder, with OPR's folder names."""
    w = project["work_folder"]
    g = {k: os.path.join(w, v) for k, v in FOLDERS.items()}
    g["opr_tmp_path"] = os.path.join(g["out_path"], "opr_tmp")      # example_startup.m: out_path/opr_tmp
    return g


def write_paths(project):
    """Every folder `pyopr run` writes in: the profile's folders, the logs and the run records."""
    w = project["work_folder"]
    return [w] + list(profile(project).values()) + [os.path.join(w, "logs"), os.path.join(w, "runs")]


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _real_existing(path):
    """realpath of the deepest existing part of path, with the rest appended (so a link anywhere above counts)."""
    head, tail = path, []
    while not os.path.exists(head) and os.path.dirname(head) != head:
        head, t = os.path.split(head)
        tail.insert(0, t)
    return os.path.join(os.path.realpath(head), *tail)


def check_write_paths(project, roots=SOURCE_ROOTS):
    """The read-only rule: no folder pyopr writes in may lie inside CReSIS's source folders (/cresis/data,
    /cresis/dataproducts) or a folder listed in read_only, directly or through a symbolic link."""
    for root in list(roots) + project["read_only"]:
        for p in write_paths(project):
            for cand in {p, _real_existing(p)}:
                if _inside(cand, root):
                    raise ProjectError(f"output inside a source folder: {p} lies inside the read-only source {root}; "
                                       "choose a work_folder of your own")


def check_work_folder(project):
    w = project["work_folder"]
    if not os.path.isdir(w):
        raise ProjectError(f"work folder {w} does not exist; create it first (mkdir -p {w})")
    if not os.access(w, os.W_OK):
        raise ProjectError(f"work folder {w} is not writable for you")


def sheet_name(project):
    return f"rds_param_{project['season']}.xlsx"


def _mvalue(v):
    """A TOML value as a sheet value in pyopr's MATLAB value model."""
    if isinstance(v, bool):
        return np.array([[v]])
    if isinstance(v, (int, float)):
        return mat(float(v))
    if isinstance(v, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return mat([float(x) for x in v]) if v else np.zeros((0, 0))
    if isinstance(v, list) and v and all(isinstance(x, list) for x in v):
        return mat([[float(y) for y in x] for x in v])
    return v


def param_override(project):
    """param_override for run_master: the start-up profile, records.file.base_dir of the fetched raw files, and
    the [changes] entries."""
    from .qlook import merge_structs
    o = profile(project)
    o["records"] = {"file": {"base_dir": os.path.join(o["data_path"], project["season"])}}
    o["opr_file_lock"] = np.array([[False]])
    for field, v in project["changes"].items():
        d = {}
        cur = d
        keys = field.split(".")
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        cur[keys[-1]] = _mvalue(v)
        o = merge_structs(o, d)
    return o


def select_params(project, sheet_fn):
    """The sheet's rows for the project's segments, with cmd.frms and the step commands set as opr_set_params
    would (one segment at a time). Raises ProjectError for a segment the sheet does not have."""
    from .driver import opr_set_params
    from .params import read_param_xls
    from .mvalue import StructArray
    params = read_param_xls(sheet_fn)
    have = [p["day_seg"] for p in params]
    out = []
    for seg, frms in project["flights"].items():
        if seg not in have:
            near = difflib.get_close_matches(seg, have, n=1)
            same_day = [s for s in have if s[:8] == seg[:8]]
            hint = f"; segments of {seg[:8]}: {', '.join(same_day)}" if same_day else \
                (f"; nearest: {near[0]}" if near else "")
            raise ProjectError(f"unknown segment {seg}: not in {os.path.basename(sheet_fn)}{hint}")
        p = StructArray([copy.deepcopy(params[have.index(seg)])])
        p = opr_set_params(p, "cmd.frms", mat(frms) if frms else np.zeros((0, 0)))
        for step in ("records", "qlook", "sar", "array"):
            p = opr_set_params(p, f"cmd.{step}", 1 if step in project["steps"] else 0)
        p = opr_set_params(p, "cmd.generic", [["analysis", ["analysis_noise", "analysis"]]]
                           if "analysis" in project["steps"] else 0)
        out.append(p[0])
    return StructArray(out)


def build(project, sheet_fn):
    """The chain run_master will run (pyopr.driver.build_chain): every unported step or option stops here, before
    any download. Returns (params, override, chain)."""
    from .driver import build_chain
    params = select_params(project, sheet_fn)
    override = param_override(project)
    try:
        chain = build_chain(params, override)
    except (NotImplementedError, ValueError) as exc:
        raise ProjectError(f"not ported or not valid: {exc}") from None
    return params, override, chain


def check_frames(project, chain):
    """Frames that do not exist in a segment (needs the frames files)."""
    from .driver import _n_frames
    for seg, stages in chain:
        n = _n_frames(stages[0][1])
        frms = project["flights"][seg]
        bad = [f for f in (frms or []) if f > n]
        if bad:
            raise ProjectError(f"frame {bad[0]} not in segment {seg} (frames 1-{n})")


# ---------------------------------------------------------------------------------------------------------------
# Where CReSIS keeps each file type (server paths seen 2026-11-30 and 2026-12-01; stage 08 note, "Where each file
# comes from"). Tests replace these roots with a fake archive.
SERVER = {"raw": "/cresis/data",                                  # raw: <raw>/MCoRDS/<season>/<board folder>
          "work": "/cresis/dataproducts/opr_data",                # working copy: opr_support/..., rds/<season>/...
          "public": "/cresis/dataproducts/public/data"}           # public copy, same sub-paths


def _archive_base(param, server):
    """The archive folder of the season's raw files on the server: the sheet's base_dir below its '/data/' part
    (e.g. /kucresis/scratch/data/MCoRDS/2018_Greenland_P3/ -> <raw>/MCoRDS/2018_Greenland_P3), as seen for the
    MCoRDS test seasons."""
    base = str(param["records"]["file"].get("base_dir", "") or "")
    i = base.find("/data/")
    if i < 0:
        raise ProjectError(f"cannot tell where the raw files of {param['day_seg']} are on the archive (sheet base_dir "
                           f"{base!r}); only MCoRDS sheets with a .../data/MCoRDS/<season> base_dir are supported")
    return os.path.join(server["raw"], base[i + len("/data/"):].strip("/"))


def support_items(project, param, server=None):
    """The support files of one segment: kind, local path, and the server paths to try in order (working copy first,
    public copy second). The layer is a folder (every file of the segment's CSARP_layer folder)."""
    from .records import opr_filename_support
    server = server or SERVER
    season, seg = project["season"], param["day_seg"]
    items = []
    for kind in ("records", "frames"):
        local = opr_filename_support(param, "", kind)
        rel = os.path.relpath(local, param["support_path"])        # records/rds/<season>/records_<seg>.mat
        items.append({"kind": kind, "local": local, "folder": False,
                      "sources": [os.path.join(server["work"], "opr_support", rel),
                                  os.path.join(server["public"], "opr_support", rel)]})
    from .qlook import opr_filename_out
    local = opr_filename_out(param, "layer")                       # out/rds/<season>/CSARP_layer/<seg>
    rel = os.path.relpath(local, param["out_path"])
    items.append({"kind": "surface layer", "local": local, "folder": True,
                  "sources": [os.path.join(server["work"], rel), os.path.join(server["public"], rel)]})
    return items


def _ranges_files(param, rows, records, ranges):
    """Raw files (local paths) per board name for the record ranges [(r0, r1), ...] (1-based inclusive) and the wf-adc
    rows, with OPR's get_raw_files_sub."""
    from .raw_files import get_raw_files_sub
    boards = [str(b) for b in np.asarray(param["records"]["file"]["boards"], dtype=object).ravel(order="F")]
    out = {}
    for r0, r1 in ranges:
        li = get_raw_files_sub(param, rows, records, np.arange(int(r0), int(r1) + 1))
        for bi, fns in zip(li["board_idx"], li["filenames"]):
            out.setdefault(boards[bi - 1], set()).update(fns)
    return out


def _stack(imgs):
    return np.vstack([np.asarray(x, dtype=float).reshape(-1, 2) for x in imgs])


def qlook_tasks(param, frms, progress=None):
    """Records each qlook task loads: the frame's blocks (qlook.m 280-312) extended for the filters' support
    (qlook_task.m 104-157, pyopr.qlook.qlook_block_indices). Returns (list of (frm, [r0, r1] loaded, [b0, b1] block),
    wf-adc rows)."""
    from .qlook import _s, frame_blocks, qlook_block_indices, qlook_defaults
    from .records import frames_load, records_load
    param = qlook_defaults(copy.deepcopy(param))
    frames = frames_load(param)
    n = np.asarray(records_load(param, "gps_time")[0]["gps_time"]).size
    tasks = []
    bsize = int(_s(param["qlook"]["block_size"]))
    blocks = [(frm, recs) for frm in frms for recs in frame_blocks(frames, n, frm, bsize)]
    for i, (frm, recs) in enumerate(blocks):
        if progress:
            progress("qlook blocks", i, len(blocks))
        p = copy.deepcopy(param)
        p["load"] = {"recs": mat([float(recs[0]), float(recs[1])]), "frm": mat(float(frm)),
                     "imgs": param["qlook"]["imgs"]}
        qlook_block_indices(p)
        r = [int(x) for x in np.asarray(p["load"]["recs"], dtype=float).ravel()]
        tasks.append((frm, r, [int(recs[0]), int(recs[1])]))
    from .wfs import _imgs_cells
    rows = np.vstack([ml for img in _imgs_cells(param["qlook"]["imgs"]) for ml in img])
    return tasks, rows


def sar_tasks(param, frms, progress=None):
    """Records each SAR task loads, as sar.m and sar_task.m 88-239 set param.load.recs (chunks with the aperture
    overlap), from SAR coordinates computed as sar_coord_task does (needs the records file and the surface layer, no
    raw data). Returns (list of (frm, chunk, group, [r0, r1], wf-adc rows), all wf-adc rows, sar_coord dict)."""
    from .wfs import data_load_wfs
    from .qlook import merge_structs
    from .records import frames_load
    from .sar import sar_chunks, sar_imgs_list, sar_records_setup, sar_task_param, sar_task_setup
    from .sar_coord import sar_coord_task, sar_defaults
    param = sar_defaults(copy.deepcopy(param))
    records, _, at_approx = sar_records_setup(param)
    p_w = dict(param)
    p_w["load"] = {"imgs": param["sar"]["imgs"]}
    wfs, _ = data_load_wfs(p_w, records)                            # sar.m lines 229-230
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    del records
    if progress:
        progress("SAR coordinates of the segment", 0, None)
    sc, _, _ = sar_coord_task(copy.deepcopy(param))
    frames = frames_load(param)
    tasks = []
    groups = sar_imgs_list(param)
    chunks = sar_chunks(param, frames, at_approx, frms)
    for ci, chunk in enumerate(chunks):
        if progress:
            progress("SAR tasks", ci * len(groups), len(chunks) * len(groups))
        done = {}
        for g, imgs in enumerate(groups, start=1):
            rows = _stack(imgs)
            # sar_task_setup depends on the task's images only through their waveforms (the time axes of the
            # loaded waveforms and the first image's centre frequency), so groups with the same waveforms share it
            key = (tuple(sorted({int(w) for w in rows[:, 0]})), int(abs(np.asarray(imgs[0]).reshape(-1, 2)[0, 0])))
            if key not in done:
                p, st = sar_task_setup(sar_task_param(param, chunk, imgs), sc)
                done[key] = ([int(x) for x in np.asarray(p["load"]["recs"], dtype=float).ravel()],
                             {int(w): np.asarray(st["wfs"][int(w) - 1]["time"]).size for w in key[0]},
                             len(st["out_rlines"]), _nbytes(st["wfs"]) + _nbytes(p))
            r, nts, nout, stored = done[key]
            # output size estimate, one file per wf-adc pair as sar_task_save writes it: fk_data in complex double
            # (16 bytes per output line and fast-time sample), the per-line positions (fcs: 21 doubles; lat, lon,
            # elev, out_rlines: 4), and the stored structures (wfs, and param_sar, which holds radar.wfs again)
            per_file = [16 * nout * nts[int(w)] + 8 * 25 * nout + stored for w in rows[:, 0]]
            tasks.append((chunk["frm"], chunk["chunk_idx"], g, r, rows, sum(per_file)))
    return tasks, np.vstack([t[4] for t in tasks]) if tasks else np.zeros((0, 2)), sc


def _nbytes(x):
    """Bytes of the arrays and text in a MATLAB-like value (dicts, struct arrays, cells, arrays), as saved."""
    if isinstance(x, dict):
        return sum(_nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_nbytes(v) for v in x)
    if isinstance(x, np.ndarray):
        return sum(_nbytes(v) for v in x.ravel()) if x.dtype == object else x.nbytes
    if isinstance(x, str):
        return 2 * len(x)
    return 8


def analysis_tasks(param):
    """The analysis step reads every record of the segment (analysis.m lines 40-43: cmd.frms is ignored)."""
    from .analysis import analysis_defaults
    from .records import records_load
    a = analysis_defaults(param)["analysis"]
    n = np.asarray(records_load(param, "gps_time")[0]["gps_time"]).size
    return [(None, [1, n])], _stack(a["imgs"])


def _boards_of(param, rows):
    from .wfs import wf_adc_to_board
    names = [str(b) for b in np.asarray(param["records"]["file"]["boards"], dtype=object).ravel(order="F")]
    return [names[bi - 1] for bi in sorted({b for r in rows for b in wf_adc_to_board(param, r.reshape(1, 2))[1]})]


def plan_segment(project, seg, stages, sheet_param, server=None, progress=None):
    """The raw files each step of one segment needs (needs the segment's support files present). sheet_param: the
    segment's sheet row before param_override (its base_dir names the archive folder). Returns a dict: seg, frms,
    steps (list of dicts step, boards, tasks, recs, files per board, task_recs, method), raw ({local path: server
    path})."""
    from .driver import _n_frames, frames_param_cmd_frms
    from .records import records_load
    server = server or SERVER
    p0 = stages[0][1]
    frms = frames_param_cmd_frms(p0, _n_frames(p0))
    records = None
    steps = []
    raw = {}
    for step, p in stages:
        info = {"step": step, "boards": [], "tasks": 0, "recs": None, "files": {}}
        if step == "array":
            from .array import array_imgs
            method = p["array"].get("method")
            info["method"] = method if isinstance(method, str) else str(method)
            info["boards"] = _boards_of(p, _stack(array_imgs(p["array"].get("imgs"))))
            steps.append(info)
            continue
        if records is None:
            records = records_load(p)[0]
        if step == "qlook":
            tasks, rows = qlook_tasks(p, frms, progress)
            ranges = [t[1] for t in tasks]
            files = _ranges_files(p, rows, records, ranges)
        elif step == "sar":
            tasks, rows, sc = sar_tasks(p, frms, progress)
            info["out_bytes"] = sum(t[5] for t in tasks) + _nbytes(sc)        # and sar_coord.mat
            info["task_files"] = [(t[0], t[1], len(t[4])) for t in tasks]
            files = {}
            for t in tasks:                                     # each task group reads only its own boards
                for b, fns in _ranges_files(p, t[4], records, [t[3]]).items():
                    files.setdefault(b, set()).update(fns)
            ranges = [t[3] for t in tasks]
        else:
            tasks, rows = analysis_tasks(p)
            ranges = [t[1] for t in tasks]
            files = _ranges_files(p, rows, records, ranges)
        info.update(tasks=len(tasks), recs=[min(r[0] for r in ranges), max(r[1] for r in ranges)],
                    boards=_boards_of(p, rows), files={b: sorted(f) for b, f in files.items()},
                    task_recs=[list(t[:4]) if step == "sar" else list(t) for t in tasks])
        steps.append(info)
        for fns in files.values():
            for f in fns:
                raw[f] = None
    # server paths: the same path below the archive folder as below the local base_dir
    arch = _archive_base(sheet_param, server)
    local_base = stages[0][1]["records"]["file"]["base_dir"]
    for f in raw:
        raw[f] = os.path.join(arch, os.path.relpath(f, local_base))
    return {"seg": seg, "frms": frms, "steps": steps, "raw": raw}


# ---------------------------------------------------------------------------------------------------------------
# The server: every command goes through the user's one shared SSH connection (ControlMaster). pyopr never logs in,
# never retries and sends many files per command (the gateway blocks addresses that connect often).
# POSIX sh; file sizes with GNU stat (Linux) or BSD stat (macOS, BSD), following links
_LIST = r'''size() { stat -L -c %s "$1" 2>/dev/null || stat -L -f %z "$1"; }
while IFS= read -r p; do
  if [ -d "$p" ]; then
    for f in "$p"/*; do [ -f "$f" ] && printf 'F\t%s\t%s\t%s\n' "$(size "$f")" "$([ -r "$f" ] && echo 1 || echo 0)" "$f"; done
    printf 'D\t\t%s\t%s\n' "$([ -r "$p" ] && echo 1 || echo 0)" "$p"
  elif [ -f "$p" ]; then printf 'F\t%s\t%s\t%s\n' "$(size "$p")" "$([ -r "$p" ] && echo 1 || echo 0)" "$p"
  else printf 'M\t\t\t%s\n' "$p"; fi
done'''
# MD5 with GNU md5sum or BSD md5; one line "<md5>  <path>" per file
_MD5 = r'''if command -v md5sum >/dev/null 2>&1; then
  while IFS= read -r p; do md5sum "$p" | { read -r h _; printf '%s  %s\n' "$h" "$p"; }; done
else
  while IFS= read -r p; do printf '%s  %s\n' "$(md5 -q "$p")" "$p"; done
fi'''


def _exec(argv, stdin="", on_line=None):
    """Run a command with stdin; return (returncode, stdout, stderr). With on_line, stdout lines are passed on as
    they arrive (progress of a long server command)."""
    import subprocess
    import threading
    if on_line is None:
        r = subprocess.run(argv, input=stdin, capture_output=True, text=True)
        return r.returncode, r.stdout, r.stderr
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    err = []
    threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True).start()

    def feed():
        try:
            p.stdin.write(stdin)
        finally:
            p.stdin.close()
    threading.Thread(target=feed, daemon=True).start()
    out = []
    for line in p.stdout:
        out.append(line)
        on_line(line)
    p.wait()
    return p.returncode, "".join(out), "".join(err)


class Transport:
    """Commands on the CReSIS server over the user's open, shared SSH connection to `host` (an alias of the user's
    ~/.ssh/config). `commands` counts the commands sent; none opens a new connection: each is preceded by
    `ssh -O check`, and sent with BatchMode=yes and ControlMaster=no, so no login can be attempted."""

    def __init__(self, host):
        self.host = host
        self.commands = 0
        self.log = []
        self.masters = []          # process id of the shared connection at each check (the same id = one connection)

    def _ssh(self, *args):
        return ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=no", *args]

    def sharing(self):
        """(ok, lines to add): whether the alias shares one connection (ControlMaster, ControlPath)."""
        import subprocess
        r = subprocess.run(["ssh", "-G", self.host], capture_output=True, text=True)
        cfg = {}
        for line in r.stdout.splitlines():
            k, _, v = line.partition(" ")
            cfg[k.lower()] = v.strip()
        ok = cfg.get("controlmaster", "false") in ("auto", "yes", "autoask", "true") and \
            cfg.get("controlpath", "none") not in ("", "none")
        return ok, f"Host {self.host}\n  ControlMaster auto\n  ControlPath ~/.ssh/cm-%r@%h:%p\n  ControlPersist 2h"

    def is_open(self):
        import subprocess
        r = subprocess.run(["ssh", "-O", "check", self.host], capture_output=True, text=True)
        m = re.search(r"pid=(\d+)", r.stderr + r.stdout)
        if r.returncode == 0 and m:
            self.masters.append(int(m.group(1)))
        return r.returncode == 0

    def close(self):
        """Close the user's shared connection (ssh -O exit), after the run's last server command. Returns True if it
        was open."""
        import subprocess
        if not self.is_open():
            return False
        subprocess.run(["ssh", "-O", "exit", self.host], capture_output=True, text=True)
        return True

    def require_open(self):
        if not self.is_open():
            raise ProjectError(f"no open connection to {self.host}: log in with \"ssh {self.host}\" (password and "
                               f"Duo), type exit, then run again; pyopr never logs in itself")

    def run(self, command, stdin="", on_line=None):
        """One command on the server, after checking the shared connection. Returns its standard output."""
        self.require_open()
        self.commands += 1
        self.log.append(command.split("\n")[0][:80])
        rc, out, err = _exec(self._ssh(self.host, command), stdin, on_line)
        if rc != 0:
            raise ProjectError(f"command on {self.host} failed ({rc}): " + " | ".join(err.strip().splitlines()[:2]))
        return out

    def copy(self, sources, dest):
        """rsync the server files `sources` (absolute paths) into the folder `dest`, through the shared connection
        (one command). Absolute paths, not --files-from: CReSIS's paths run through symbolic links (opr_data,
        opr_support, CSARP_layer), which rsync 3.2.7 refuses inside a --files-from relative path ("Too many levels
        of symbolic links"); -L copies a linked file's content."""
        self.require_open()
        self._rsync(["-e", " ".join(self._ssh())] + [f"{self.host}:{s}" for s in sources], sources, dest)

    def _rsync(self, args, sources, dest):
        import subprocess
        import time
        self.commands += 1
        self.log.append(f"rsync {len(sources)} files to {dest}")
        os.makedirs(dest, exist_ok=True)
        r = subprocess.run(["rsync", "-a", "-L", "--partial", *_rsync_protect(sources), *args, f"{dest}/"],
                           capture_output=True,
                           text=True)
        if r.returncode != 0:
            lines = [l for l in r.stderr.strip().splitlines() if l.strip()]
            full = ""
            if getattr(self, "log_dir", None):
                os.makedirs(self.log_dir, exist_ok=True)
                fn = os.path.join(self.log_dir, time.strftime("rsync_error_%Y%m%d_%H%M%S.log"))
                with open(fn, "w") as f:
                    f.write(f"rsync exit {r.returncode}\nsources:\n" + "\n".join(sources) + "\n\n" + r.stderr)
                full = f"; full message in {fn}"
            raise ProjectError(f"copy into {dest} failed (rsync exit {r.returncode}): " + " | ".join(lines[:2]) + full)

    def listing(self, paths):
        """Size and readability of files, and the files of folders, in one command: {path: (size, readable)} for
        files found, None for paths missing; a folder maps to the list of its files."""
        out = {p: None for p in paths}
        for line in self.script(_LIST, paths).splitlines():
            parts = line.split("\t", 3)
            if len(parts) != 4 or parts[0] not in ("F", "D", "M") or (parts[0] == "F" and not parts[1].isdigit()):
                raise ProjectError(f"could not read the server's listing (line {line[:120]!r}); nothing was "
                                   "downloaded; please report this line")
            kind, size, readable, path = parts
            if kind == "F":
                out[path] = (int(size), readable == "1")
            elif kind == "D":
                out[path] = [q for q in out if q.startswith(path.rstrip("/") + "/")] if readable == "1" else "unreadable"
        return out

    def md5(self, paths, progress=None):
        """MD5 of many server files in one command: {path: md5}. progress(k, n) as the lines arrive."""
        out = {}
        if not paths:
            return out
        count = [0]

        def seen(_):
            count[0] += 1
            if progress:
                progress(count[0], len(paths))
        for line in self.script(_MD5, paths, on_line=seen).splitlines():
            h, sep, p = line.partition("  ")
            if not sep or not re.match(r"^[0-9a-f]{32}$", h):
                raise ProjectError(f"could not read the server's checksum line {line[:120]!r}; nothing was "
                                   "downloaded; please report this line")
            out[p] = h
        return out

    def script(self, body, lines, on_line=None):
        """Run a shell script on the server in one command: the script and its input lines go on standard input to
        `sh -s` (input lines in a quoted here-document), so no quoting passes through the server's login shell."""
        end = "PYOPR_INPUT_END"
        if any(l == end for l in lines):
            raise ProjectError(f"a file name equals {end}")
        out = self.run("sh -s", f"{body} <<'{end}'\n" + "\n".join(lines) + f"\n{end}\n", on_line=on_line)
        self.log[-1] = f"sh -s: {body.splitlines()[0][:50]} ({len(lines)} names)"
        return out


def _rsync_protect(sources):
    """--protect-args where the local rsync has it (GNU rsync 3.0 and later), so names reach the server's rsync
    unchanged whatever its version; without it (macOS's openrsync) names with characters a remote shell would
    split or expand stop with a message (rsync 3.2.4 and later on the server would protect them anyway, but older
    ones would not)."""
    import subprocess
    global _PROTECT
    if _PROTECT is None:
        try:
            h = subprocess.run(["rsync", "--help"], capture_output=True, text=True)
            _PROTECT = "--protect-args" in (h.stdout + h.stderr)
        except OSError:
            raise ProjectError("rsync is not installed on this computer; install it (for example with your system's "
                               "package manager or conda install rsync)") from None
    if _PROTECT:
        return ["--protect-args"]
    bad = [x for x in sources if re.search(r"[^A-Za-z0-9_./+=,:@%-]", x)]
    if bad:
        raise ProjectError(f"the server file {bad[0]!r} has characters this computer's rsync cannot pass safely; "
                           "install GNU rsync 3 (for example conda install rsync) and run again")
    return []


_PROTECT = None


class LocalTransport(Transport):
    """A fake CReSIS server on this machine (tests and the fake-archive checks): the same shell scripts and rsync
    copies, run locally (GNU tools on Linux, BSD tools on macOS, as on servers of either kind)."""

    def __init__(self, open_=True):
        super().__init__("fake-archive")
        self.open = open_

    def sharing(self):
        return True, ""

    def is_open(self):
        return self.open

    def close(self):
        was, self.open = self.open, False
        return was

    def run(self, command, stdin="", on_line=None):
        self.require_open()
        self.commands += 1
        self.log.append(command.split("\n")[0][:80])
        rc, out, err = _exec(["sh", "-c", command], stdin, on_line)
        if rc != 0:
            raise ProjectError("command on the fake archive failed: " + " | ".join(err.strip().splitlines()[:2]))
        return out

    def copy(self, sources, dest):
        self.require_open()
        self._rsync(list(sources), sources, dest)


def file_md5(path, chunk=1 << 22):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _n(k, word):
    """'1 raw file', '2 raw files'."""
    return f"{k} {word}" + ("" if k == 1 else "s")


def _gb(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


# ---------------------------------------------------------------------------------------------------------------
# Manifest: one line per fetched file (JSON lines) in work_folder/raw/manifest.jsonl, so a rerun knows which local
# files were fetched and checked, without asking the server again.
def manifest_path(project):
    return os.path.join(profile(project)["data_path"], "manifest.jsonl")


def read_manifest(project):
    import json
    out = {}
    fn = manifest_path(project)
    if os.path.exists(fn):
        with open(fn) as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    out[e["local"]] = e
    return out


def _append_manifest(project, entries):
    import json
    fn = manifest_path(project)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "a") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _verified(local, manifest):
    """A local file fetched and checked before, unchanged since (same size and modification time)."""
    e = manifest.get(local)
    if not e or not os.path.exists(local):
        return False
    st = os.stat(local)
    return st.st_size == e["size"] and abs(st.st_mtime - e["mtime"]) < 1e-3


def sort_files(project, items):
    """Of items (local path, server path, size on the server): files checked before (manifest, unchanged), files on
    disk that pyopr did not download (with the server's size, or another size), and files missing. No server
    command."""
    manifest = read_manifest(project)
    done, same, other, missing = [], [], [], []
    for it in items:
        l, _, n = it
        if _verified(l, manifest):
            done.append(it)
        elif not os.path.exists(l):
            missing.append(it)
        elif os.path.getsize(l) == n:
            same.append(it)
        else:
            other.append(it)
    return done, same, other, missing


def download(project, transport, files, task=None):
    """Copy files (local path, server path, size), one rsync per local folder. rsync checks every file it writes with
    a whole-file checksum of what it sent (decision 2026-12-02: no server MD5 and no local re-read for downloads). A
    file rsync could not deliver is tried once more; then the run stops with one line. Each delivered file is set
    read-only and added to the manifest (after each folder, so an interrupted run keeps what is done)."""
    import threading
    import time
    groups = {}
    for l, r, n in files:
        if os.path.basename(l) != os.path.basename(r):
            raise ProjectError(f"local name {l} differs from the server's {r}")
        groups.setdefault(os.path.dirname(l), []).append((l, r, n))
    total = sum(n for _, _, n in files)
    done_files, done_bytes = [0], [0]
    t0 = time.time()

    def arriving(ldir, names):
        """Bytes in the folder for this group's files (finished or rsync's temporary .<name>.* files) since t0."""
        got = 0
        try:
            for e in os.scandir(ldir):
                base = e.name[1:].rsplit(".", 1)[0] if e.name.startswith(".") else e.name
                if base in names and e.is_file() and e.stat().st_mtime >= t0 - 1:
                    got += e.stat().st_size
        except OSError:
            pass
        return got

    def show(b):
        if task:
            task.progress(done_files[0], len(files), extra=f"{_gb(b)} of {_gb(total)}")

    for ldir, grp in groups.items():
        for l, _, _ in grp:
            if os.path.exists(l):
                os.chmod(l, 0o644)                     # a partial or wrong copy is replaced
        names = {os.path.basename(l) for l, _, _ in grp}
        stop = threading.Event()

        def watch(ldir=ldir, names=names, grp=grp):
            while not stop.wait(1.0):
                show(done_bytes[0] + min(arriving(ldir, names), sum(n for _, _, n in grp)))
        threading.Thread(target=watch, daemon=True).start()
        try:
            todo = grp
            for attempt in (1, 2):
                try:
                    transport.copy([r for _, r, _ in todo], ldir)
                    err = None
                except ProjectError as exc:
                    err = exc
                todo = [(l, r, n) for l, r, n in todo if not (os.path.exists(l) and os.path.getsize(l) == n)]
                if not todo:
                    break
                if attempt == 2:
                    raise ProjectError(f"could not download {len(todo)} file(s), e.g. {todo[0][1]}, after a second try"
                                       + (f": {err}" if err else ""))
        finally:
            stop.set()
        entries = []
        for l, r, n in grp:
            os.chmod(l, 0o444)
            entries.append({"local": l, "source": r, "size": n, "md5": None, "mtime": os.stat(l).st_mtime,
                            "how": "fetched, rsync check", "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            done_files[0] += 1
            done_bytes[0] += n
        _append_manifest(project, entries)
        show(done_bytes[0])
    transport.copy_bytes = getattr(transport, "copy_bytes", 0) + total
    return {"fetched": len(files), "bytes": total}


def record_present(project, files, how):
    """Files already on disk, checked (size or full checksum): into the manifest, so a rerun does not check them
    again."""
    _append_manifest(project, [{"local": l, "source": r, "size": n, "md5": None, "mtime": os.stat(l).st_mtime,
                                "how": how} for l, r, n in files])


def verify_full(project, transport, files, task=None, workers=4):
    """verify = "full": the server's MD5 of files already on disk (one command for all) and their local MD5,
    `workers` files at a time. Returns the files whose checksums differ (to be downloaded again)."""
    from concurrent.futures import ThreadPoolExecutor
    total = 2 * len(files)
    server = transport.md5([r for _, r, _ in files],
                           progress=(lambda k, n: task.progress(k, total)) if task else None) if files else {}
    transport.md5_bytes = getattr(transport, "md5_bytes", 0) + sum(n for _, _, n in files)
    bad, k = [], [len(files)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (l, r, n), h in zip(files, pool.map(lambda f: file_md5(f[0]), files)):
            if h != server.get(r):
                bad.append((l, r, n))
            k[0] += 1
            if task:
                task.progress(k[0], total)
    good = [f for f in files if f not in bad]
    _append_manifest(project, [{"local": l, "source": r, "size": n, "md5": server[r], "mtime": os.stat(l).st_mtime,
                                "how": "present, full checksum"} for l, r, n in good])
    return bad


def fetch_files(project, transport, items, task=None):
    """Files from the server (support files): missing or other-size files downloaded (rsync check); files already
    here with the server's size kept (size check)."""
    done, same, other, missing = sort_files(project, items)
    res = download(project, transport, missing + other, task)
    record_present(project, same, "present, size check")
    return {"kept": len(done) + len(same), "fetched": res["fetched"], "bytes": res["bytes"]}


# ---------------------------------------------------------------------------------------------------------------
# The parameter sheet: from opr_params on GitLab (public), at the project's commit or the newest, unless a copy is
# already in work_folder/opr_params. The commit used is kept next to the sheet (<sheet>.commit).
OPR_PARAMS = "https://gitlab.com/openpolarradar/opr_params"
OPR_PARAMS_API = "https://gitlab.com/api/v4/projects/openpolarradar%2Fopr_params/repository/commits/"


CA_BUNDLES = ("/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem")


def _http_get(url, opener=None):
    """One HTTPS GET. On a certificate failure (seen with a shared Anaconda whose OpenSSL looks for its own
    cert.pem), one more try with certifi's bundle or the system's; else a one-line message on SSL_CERT_FILE."""
    import ssl
    import urllib.error
    import urllib.request
    opener = opener or (lambda u, ctx: urllib.request.urlopen(u, timeout=60, context=ctx))
    try:
        with opener(url, None) as r:
            return r.read()
    except urllib.error.URLError as exc:
        if not isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
            raise
    bundles = []
    try:
        import certifi
        bundles.append(certifi.where())
    except ImportError:
        pass
    bundles += [b for b in CA_BUNDLES if os.path.exists(b)]
    if not bundles:
        raise ProjectError("the HTTPS certificate check failed and no certificate bundle was found; set "
                           "SSL_CERT_FILE to your system's bundle (for example /etc/ssl/certs/ca-certificates.crt)")
    with opener(url, ssl.create_default_context(cafile=bundles[0])) as r:
        return r.read()


def environment_note():
    """One line when pyopr does not run from the user's own activated environment, else None: a shared Python the
    user cannot write to (such as /opt/anaconda3), or an activated conda environment that is not the one running."""
    prefix = os.path.realpath(sys.prefix)
    conda = os.environ.get("CONDA_PREFIX")
    venv = os.environ.get("VIRTUAL_ENV")
    active = [os.path.realpath(x) for x in (conda, venv) if x]
    if active and prefix not in active:
        return (f"pyopr runs from {sys.executable}, not from your activated environment ({active[0]}): another Python "
                "comes first on PATH; check with \"which pyopr\" (see Install)")
    if not os.access(prefix, os.W_OK):
        return (f"pyopr runs from a shared Python ({sys.executable}), not from an environment of your own; install it "
                "in your own environment (see Install)")
    return None


def sheet_file(project):
    """(path, commit) of the sheet in work_folder, or (path, None) when it is not there yet."""
    fn = os.path.join(profile(project)["param_path"], sheet_name(project))
    if not os.path.exists(fn):
        return fn, None
    cfn = fn + ".commit"
    return fn, open(cfn).read().strip() if os.path.exists(cfn) else "local copy"


def fetch_sheet(project, http=_http_get):
    """Download the sheet from opr_params (one file over HTTPS; public)."""
    import json
    fn, _ = sheet_file(project)
    commit = project["sheet"]
    try:
        if commit is None or len(commit) < 40:
            commit = json.loads(http(OPR_PARAMS_API + (commit or "main")))["id"]
        data = http(f"{OPR_PARAMS}/-/raw/{commit}/{sheet_name(project)}")
    except Exception as exc:
        raise ProjectError(f"could not download {sheet_name(project)} from {OPR_PARAMS} ({exc}); put the sheet in "
                           f"{os.path.dirname(fn)} by hand, or try again later") from None
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "wb") as f:
        f.write(data)
    with open(fn + ".commit", "w") as f:
        f.write(commit + "\n")
    return fn, commit


# ---------------------------------------------------------------------------------------------------------------
def _support_plan(project, chain, transport, server, listed=None):
    """Support files of every segment: list of dicts kind, seg, local, remote, size, present. Files missing here are
    looked up on the server (one listing command for all), working copy first."""
    rows, ask = [], []
    for seg, stages in chain:
        for it in support_items(project, stages[0][1], server):
            if it["folder"]:
                present = os.path.isdir(it["local"]) and any(f.endswith(".mat") for f in os.listdir(it["local"]))
            else:
                present = os.path.exists(it["local"])
            rows.append(dict(it, seg=seg, present=present, files=[]))
            if not present:
                ask += it["sources"]
    if ask and transport is not None and listed is None:
        listed = transport.listing(ask)
    for r in rows:
        if r["present"] or listed is None:
            continue
        for src in r["sources"]:
            v = listed.get(src)
            if r["folder"] and isinstance(v, list) and v:
                files = [(os.path.join(r["local"], os.path.basename(f)), f, listed[f][0]) for f in v if listed[f][1]]
                if files:
                    r["files"], r["source"] = files, src
                    break
            elif not r["folder"] and isinstance(v, tuple) and v[1]:
                r["files"], r["source"] = [(r["local"], src, v[0])], src
                break
        if not r["files"]:
            why = {src: ("missing" if listed.get(src) is None else "no permission" if listed.get(src) in
                         ("unreadable",) or (isinstance(listed.get(src), tuple) and not listed[src][1]) else "empty")
                   for src in r["sources"]}
            raise ProjectError(f"cannot get the {r['kind']} file of {r['seg']} from the server: " +
                               "; ".join(f"{k} ({v})" for k, v in why.items()))
    return rows


def _range_text(frms):
    return f"{frms[0]:03d}" if len(frms) == 1 else f"{frms[0]:03d}-{frms[-1]:03d}" if \
        frms == list(range(frms[0], frms[-1] + 1)) else " ".join(f"{f:03d}" for f in frms)


def _boards_text(boards):
    nums = [int(re.sub(r"\D", "", b) or -1) for b in boards]
    if len(nums) > 1 and nums == list(range(nums[0], nums[-1] + 1)):
        return f"boards {nums[0]}-{nums[-1]}"
    return ("board " if len(nums) == 1 else "boards ") + ", ".join(str(n) for n in nums)


class Run:
    """One `pyopr run`: the project, its sheet, chain, support files, raw plan and what happened, for the screen,
    the fetch, the processing and the run record."""

    def __init__(self, project, transport=None, server=None, screen=None, ask=None):
        from .display import Screen
        self.project = project
        self.server = server or SERVER
        self.transport = transport if transport is not None else Transport(project["host"])
        self.transport.log_dir = os.path.join(project["work_folder"], "logs")      # full rsync error messages
        self.screen = screen or Screen()
        self.ask = ask or _ask
        self.record = {"started": _now()}
        self.chain = self.params = self.override = None
        self.support = []
        self.plans = []
        self.raw_items = []
        self.sheet = None
        self.commit = None
        self.sheet_fetched = False

    # -- stages -----------------------------------------------------------------------------------------------
    def checks(self):
        pr = self.project
        check_work_folder(pr)
        check_write_paths(pr, roots=list(SOURCE_ROOTS) + [v for v in self.server.values() if v not in SOURCE_ROOTS])

    def connection(self, needed=True):
        """Shared connection checks (only when something must come from the server)."""
        if not needed:
            return "not needed"
        ok, lines = self.transport.sharing()
        if not ok:
            raise ProjectError(f"{self.transport.host} has no connection sharing, so every copy would ask for a new "
                               "login; add these lines to ~/.ssh/config: " + lines.replace("\n", " | "))
        self.transport.require_open()
        return "open"

    def connection_state(self):
        """For --check, without stopping: 'open', or why not."""
        ok, _ = self.transport.sharing()
        if not ok:
            return "no connection sharing in ~/.ssh/config (see the user guide, Install)"
        if self.transport.is_open():
            return "open"
        return f"not open: log in with \"ssh {self.project['host']}\", then exit"

    def load_sheet(self):
        fn, commit = sheet_file(self.project)
        if commit is None:
            fn, commit = fetch_sheet(self.project)
            self.sheet_fetched = True
        self.sheet, self.commit = fn, commit
        self.params, self.override, self.chain = build(self.project, fn)

    def plan_support(self):
        self.support = _support_plan(self.project, self.chain, self.transport, self.server)
        return [f for r in self.support for f in r["files"]]

    def plan_raw(self, task=None):
        """The raw files of every segment, with their sizes (one listing command on the server for the files not
        already fetched and checked). Needs the support files here."""
        self.compute_plans(task)
        raw = {l: r for pl in self.plans for l, r in pl["raw"].items()}
        manifest = read_manifest(self.project)
        unknown = [r for l, r in raw.items() if not _verified(l, manifest)]
        if unknown:
            if task:
                task.progress(0, None, text=f"sizes of {len(unknown)} raw files on the server")
            self.connection(True)
        listed = self.transport.listing(unknown) if unknown else {}
        items = []
        for l, r in raw.items():
            if _verified(l, manifest):
                items.append((l, r, manifest[l]["size"]))
            else:
                v = listed.get(r)
                if not isinstance(v, tuple):
                    raise ProjectError(f"raw file {r} is not on the server")
                if not v[1]:
                    raise ProjectError(f"raw file {r} is not readable for you on the server")
                items.append((l, r, v[0]))
        self.raw_items = sorted(items)
        return self.raw_items

    def compute_plans(self, task=None):
        """plan_segment for every segment (once), with progress on the task line."""
        if self.plans:
            return

        def progress(text, k, n):
            if task:
                task.progress(k, n, text=text) if n else task.progress(0, None, text=text)
        check_frames(self.project, self.chain)
        for (seg, stages), sheet_param in zip(self.chain, self.params):
            self.plans.append(plan_segment(self.project, seg, stages, sheet_param, self.server, progress))

    # -- the plan block -----------------------------------------------------------------------------------------
    def needed_bytes(self):
        missing = [i for i in self.raw_items if not os.path.exists(i[0])]
        out_b = sum(s.get("out_bytes", 0) for p in self.plans for s in p["steps"])
        return sum(n for *_, n in missing) + int(1.1 * out_b)

    def plan_summary(self, conn):
        """The one-line plan of `pyopr run`: raw files and size, what will be downloaded, disk, CReSIS login."""
        items = self.raw_items
        missing = [i for i in items if not os.path.exists(i[0]) or os.path.getsize(i[0]) != i[2]]
        parts = [f"{_n(len(items), 'raw file')}, {_gb(sum(n for *_, n in items))}",
                 f"{len(missing)} to download ({_gb(sum(n for *_, n in missing))})" if missing else "all here",
                 f"{_gb(self.needed_bytes())} disk",
                 "login open" if conn == "open" else "login not needed"]
        return " · ".join(parts)

    def plan_block(self, conn, raw_known, mode, project_fn):
        """The plan as grouped blocks (decision 2026-12-02): What, Work, Steps, Data, Checks, Output, Next. Returns
        (lines, stop reason or None)."""
        sc, pr = self.screen, self.project
        dash = sc.dash()
        work = pr["work_folder"]
        title = f"pyopr {'·' if sc.sym['ok'] == '✓' else '-'} plan for {os.path.basename(project_fn)}"
        L = []

        def row(label, text):
            L.append(f" {label:<8} {text}")

        def item(state, label, text):
            sym = sc.sym_of(state) if state else " "
            L.append(f" {'':<8} {sym} {label:<15} {text}")
        for n, (seg, frms) in enumerate(pr["flights"].items()):
            pl = next((p for p in self.plans if p["seg"] == seg), None)
            f = pl["frms"] if pl else frms
            ftext = _range_text(f).replace("-", dash) if f else "all"
            row("What" if n == 0 else "", f"{pr['season']} · segment {seg} · frames {ftext}")
        L.append(f" {'Work':<8} {work}")
        L.append("")
        pl = self.plans[0] if self.plans else None
        if pl:
            for n, st in enumerate(pl["steps"]):
                extra = f" · method {st['method']}" if st.get("method") else ""
                row("Steps" if n == 0 else "", f"{st['step']:<7} {_boards_text(st['boards']).replace('-', dash)}{extra}")
        else:
            row("Steps", ", ".join(pr["steps"]))
        L.append("")
        fetched = [f for r in self.support if r.get("fetched") for f in r["files"]]
        start = len(L)
        if self.support and all(r["present"] for r in self.support):
            txt = "ready" + (f" (fetched now: {len(fetched)} files, {_gb(sum(n for *_, n in fetched))})" if fetched
                             else "")
            item("ok", "support files", txt)
        else:
            item("down", "support files", "to download (records, frames, surface layer)")
        stop = None
        if raw_known:
            items = self.raw_items
            have = [i for i in items if os.path.exists(i[0])]
            missing = [i for i in items if not os.path.exists(i[0])]
            nb = sum(n for *_, n in items)
            if missing:
                item("down", "raw files", f"{len(items)} files, {_gb(nb)} · {len(have)} here, {len(missing)} to "
                                          f"download ({_gb(sum(n for *_, n in missing))})")
            else:
                item("ok", "raw files", f"{len(items)} files, {_gb(nb)} · all here")
        else:
            item("", "raw files", "listed once the support files are here")
        L[start] = " Data" + L[start][5:]
        L.append("")
        start = len(L)
        free = _free(work)
        if raw_known:
            need = self.needed_bytes()
            if need < free:
                item("ok", "disk", f"needs about {_gb(need)} · {_gb(free)} free")
            else:
                item("fail", "disk", f"needs about {_gb(need)} · {_gb(free)} free")
                stop = (f"not enough disk: needs about {_gb(need)}, {_gb(free)} free; free space, use a bigger disk, "
                        "or process fewer frames at a time")
                L.append(f" {'':<8}   {'':<15} {stop}")
        else:
            item("", "disk", f"{_gb(free)} free")
        if conn == "open":
            item("ok", "CReSIS login", f"open ({pr['host']})")
        elif conn == "not needed":
            item("ok", "CReSIS login", "not needed (all files here)")
        else:
            item("fail", "CReSIS login", conn)
        L[start] = " Checks" + L[start][7:]
        L.append("")
        out = os.path.join(profile(pr)["out_path"], "rds", pr["season"])
        row("Output", "<work folder>" + out[len(work):] + os.sep if out.startswith(work) else out + os.sep)
        nxt = None
        if mode == "check":
            name = os.path.basename(project_fn)
            if stop:
                nxt = f" {'Next:':<8} free disk space, then pyopr run {name} --check"
            elif conn not in ("open", "not needed"):
                nxt = f" {'Next:':<8} ssh {pr['host']} (log in, then exit), then pyopr run {name} --check"
            else:
                nxt = f" {'Next:':<8} pyopr run {name}"
        return title, L, nxt, stop


def _free(path):
    import shutil
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def _now():
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _ask(question):
    if not sys.stdin.isatty():
        raise ProjectError("confirm_downloads = true but this run has no terminal to answer; set confirm_downloads = "
                           "false in [tools] for unattended jobs")
    try:                                        # keys typed while pyopr was busy must not answer the question
        import termios
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (ImportError, OSError):
        pass
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


# ---------------------------------------------------------------------------------------------------------------
# Progress: counted from the files each step writes (no change to OPR's processing code), printed to the terminal
# while the processing's own messages go to the log file.
def _progress_targets(run):
    """Per segment and step: (label, unit, total, function counting the finished units since a time t0)."""
    import glob
    from .qlook import opr_filename_out, qlook_defaults
    targets = []
    for (seg, stages), pl in zip(run.chain, run.plans):
        info = {s["step"]: s for s in pl["steps"]}
        for step, p in stages:
            if step == "qlook":
                q = qlook_defaults(copy.deepcopy(p))["qlook"]
                tmp = opr_filename_out(p, q["out_path"], "qlook_tmp")
                n = info["qlook"]["tasks"]
                targets.append((seg, "qlook", "block", n, lambda t0, tmp=tmp: _count(
                    glob.glob(os.path.join(tmp, "ql_data_*_01_01", "qlook_img_01_*.mat")), t0)))
            elif step == "sar":
                d = opr_filename_out(p, "sar")
                per = {}
                for t in info["sar"]["task_files"]:
                    per[(t[0], t[1])] = per.get((t[0], t[1]), 0) + t[2]

                def done_chunks(t0, d=d, per=per):
                    have = {}
                    for f in glob.glob(os.path.join(d, "fk_data_*_01_01", "*_chk_*.mat")):
                        if os.path.getmtime(f) >= t0:
                            m = re.search(r"fk_data_(\d+)_01_01.*_chk_(\d+)\.mat$", f)
                            k = (int(m.group(1)), int(m.group(2)))
                            have[k] = have.get(k, 0) + 1
                    return sum(1 for k, n in per.items() if have.get(k, 0) >= n)
                targets.append((seg, "sar", "chunk", len(per), done_chunks))
            elif step == "array":
                from .array import array_defaults
                a = array_defaults(copy.deepcopy(p))["array"]
                d = opr_filename_out(p, a["out_path"])
                frms = pl["frms"]
                targets.append((seg, "array", "frame", len(frms), lambda t0, d=d, seg=seg, frms=frms: _count(
                    [os.path.join(d, f"Data_{seg}_{f:03d}.mat") for f in frms], t0)))
            elif step == "analysis":
                targets.append((seg, "analysis", "segment", 1, lambda t0: 0))
    return targets


def _count(files, t0):
    return sum(1 for f in files if os.path.exists(f) and os.path.getmtime(f) >= t0)


def _redirect_output(log_fn):
    """Send this process's (and its workers') standard output and error to the log file (OPR's messages, word for
    word). Returns (a file descriptor of the terminal, a function writing one line to the log, a function that
    restores the terminal)."""
    sys.stdout.flush()
    sys.stderr.flush()
    term = os.dup(1)
    term_err = os.dup(2)
    log = open(log_fn, "a", buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)

    def logline(text):
        log.write(text + "\n")

    def restore():
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(term, 1)
        os.dup2(term_err, 2)
        os.close(term)
        os.close(term_err)
        log.close()
    return term, logline, restore


# ---------------------------------------------------------------------------------------------------------------
# Run record: the project as run (a valid project file) plus a [record] table that `pyopr run` ignores.
def _toml_value(v):
    import json
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(str(k))} = {_toml_value(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v))


def write_record(run, result, mode):
    pr = run.project
    import platform
    rec = run.record
    rec.update(finished=_now(), result=result, mode=mode)
    lines = ["# pyopr run record. This file is a project file: pyopr run <this file> repeats the run with the same",
             "# parameter sheet commit. The [record] table is ignored when it is run.",
             f"season = {_toml_value(pr['season'])}", f"steps = {_toml_value(pr['steps'])}",
             f"work_folder = {_toml_value(pr['work_folder'])}", f"raw_from = {_toml_value('ssh:' + pr['host'])}",
             f"workers = {pr['workers']}"]
    if run.commit and re.match(r"^[0-9a-f]{40}$", run.commit):
        lines.append(f"sheet = {_toml_value(run.commit)}")
    if pr["read_only"]:
        lines.append(f"read_only = {_toml_value(pr['read_only'])}")
    lines += ["", "[flights]"] + [f"{seg} = {_toml_value(f or [])}" for seg, f in pr["flights"].items()]
    lines += ["", "[changes]"] + [f"{_toml_value(k)} = {_toml_value(v)}" for k, v in pr["changes"].items()]
    lines += ["", "[tools]"] + [f"{k} = {_toml_value(v)}" for k, v in pr["tools"].items()]
    from . import OPR_COMMIT
    vers = {"python": platform.python_version()}
    for m in ("numpy", "scipy", "h5py", "openpyxl"):
        try:
            vers[m] = __import__(m).__version__
        except Exception:
            pass
    rec.update(pyopr_version=_pyopr_version(), opr_commit=OPR_COMMIT, sheet_file=run.sheet or "",
               sheet_commit=run.commit or "", host=platform.node(), versions=vers,
               server_commands=run.transport.commands,
               connection_ids=sorted(set(getattr(run.transport, "masters", []))),
               server_command_list=run.transport.log)
    lines += ["", "[record]"] + [f"{k} = {_toml_value(v)}" for k, v in rec.items()]
    d = os.path.join(pr["work_folder"], "runs")
    os.makedirs(d, exist_ok=True)
    name = rec["started"].replace("-", "").replace(":", "").replace(" ", "_") + "_" + next(iter(pr["flights"]))
    fn = os.path.join(d, f"{name}.toml")
    with open(fn, "w") as f:
        f.write("\n".join(lines) + "\n")
    return fn


def _pyopr_version():
    """pyopr's version and the repository commit it was installed from (pip's direct_url.json for an install from
    a local clone, else the folder pyopr runs from)."""
    import json
    import subprocess
    try:
        from importlib.metadata import distribution
        dist = distribution("pyopr")
        v = dist.version
        du = dist.read_text("direct_url.json")
        src = json.loads(du)["url"].replace("file://", "") if du else None
    except Exception:
        v, src = "unknown", None
    for where in (src, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
        if where and os.path.isdir(where):
            c = subprocess.run(["git", "-C", where, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
            if c.returncode == 0:
                return f"{v} (commit {c.stdout.strip()})"
    return v


def copy_commands(run):
    """The commands that copy the products to another computer (paths filled in)."""
    import platform
    from .qlook import opr_filename_out
    host = platform.node()
    out = []
    for seg, stages in run.chain:
        for step, p in stages:
            name = {"qlook": "qlook", "sar": "sar", "analysis": "analysis"}.get(step)
            if step == "array":
                m = p["array"].get("out_path") or p["array"].get("method")
                name = m if isinstance(m, str) else "array"
            if step == "qlook" and p["qlook"].get("out_path"):
                name = p["qlook"]["out_path"]
            out.append(f"rsync -a {host}:{opr_filename_out(p, name)} .")
    return out


# ---------------------------------------------------------------------------------------------------------------
def run_project(path, mode="run", transport=None, server=None, out=None, ask=None, log=False):
    """`pyopr run <project>`: mode 'check' (plan only), 'fetch' (download and stop) or 'run'. out: a function taking
    one line (tests); else the terminal. log: send this process's own output (OPR's messages) to
    <work folder>/logs/<start>.log and show only pyopr's lines on the terminal. Returns the run record's path (None
    for 'check'). Errors are ProjectError; those shown on a task line carry .shown = True."""
    from .display import Screen
    pr = load_project(path)
    restore = None
    if log:
        check_work_folder(pr)
        logs = os.path.join(pr["work_folder"], "logs")
        os.makedirs(logs, exist_ok=True)
        log_fn = os.path.join(logs, _now().replace("-", "").replace(":", "").replace(" ", "_") + ".log")
        term, logline, restore = _redirect_output(log_fn)
        screen = Screen(stream=term, log=logline)
    else:
        log_fn = None
        screen = Screen(lines=out) if out is not None else Screen()
    run = Run(pr, transport, server, screen, ask)
    run.log_fn = log_fn
    try:
        return _run(run, path, mode)
    finally:
        screen.close()                                  # the live view printed once; keyboard restored
        if restore:
            restore()


def _run(run, path, mode):
    import time
    pr, sc = run.project, run.screen
    name = os.path.basename(path)
    import time as _time
    dot = "·" if sc.sym["ok"] == "✓" else "-"
    sc.header(f"pyopr {dot} {mode} {dot} {name}", "started " + _time.strftime("%H:%M %Z"))
    sc.announce(["settings", "support files", "raw-file list"] + (["plan"] if mode != "check" else []))
    with sc.start("settings", "project file") as t:
        run.checks()
        t.progress(0, None, text=f"parameter sheet {sheet_name(pr)}")
        run.load_sheet()
        ver = run.commit[:7] if run.commit != "local copy" else "local copy"
        t.done(f"parameter sheet {os.path.basename(run.sheet)} ({'downloaded, ' if run.sheet_fetched else ''}{ver})")
    for tool in later_tools(pr):
        sc.say(f"   note: {tool} = true is not available yet in this version; skipped")
    conn = run.connection_state() if mode == "check" else None
    # support files
    local = _support_plan(pr, run.chain, None, run.server)
    if all(r["present"] for r in local):
        run.support = local
        sc.start("support files", "").done("records, frames, surface layer (all here)")
    elif mode == "check" and conn != "open":
        run.support = local
    else:
        with sc.start("support files", "records, frames, surface layer") as t:
            run.connection(True)
            t.progress(0, None, text="records, frames, surface layer: listing on the server")
            need = run.plan_support()
            t.progress(0, None, text=f"records, frames, surface layer: {len(need)} files, "
                                     f"{_gb(sum(n for *_, n in need))}")
            res = fetch_files(pr, run.transport, need, t)
            for r in run.support:
                r["present"], r["fetched"] = True, bool(r["files"])
            run.record["support"] = {r["kind"] + " " + r["seg"]: r.get("source", "present") for r in run.support}
            run.record["support_fetched"] = res["fetched"]
            t.done(f"records, frames, surface layer (downloaded {len(need)} files, {_gb(sum(n for *_, n in need))})")
    # raw-file list
    raw_known = False
    if all(r["present"] for r in run.support):
        manifest = read_manifest(pr)
        t0 = time.time()
        with sc.start("raw-file list", "working out what each step needs") as t:
            if mode == "check" and conn != "open":
                run.compute_plans(t)
                raw_known = all(_verified(l, manifest) for p in run.plans for l in p["raw"])
                if raw_known:
                    run.plan_raw(t)
            else:
                run.plan_raw(t)
                raw_known = True
            steps = sorted({s["step"] for p in run.plans for s in p["steps"] if s.get("files")},
                           key=STEPS.index)
            n = len({l for p in run.plans for l in p["raw"]})
            t.done(f"{_n(n, 'raw file')} for {', '.join(steps) or 'no step'}")
        run.record["plan_seconds"] = round(time.time() - t0)
    if conn is None:
        conn = "open" if run.transport.commands else "not needed"
    elif conn != "open" and raw_known and all(r["present"] for r in run.support) and \
            all(_verified(i[0], read_manifest(pr)) for i in run.raw_items):
        conn = "not needed"                                         # --check: nothing to download
    title, lines, nxt, stop = run.plan_block(conn, raw_known, mode, path)
    if mode == "check" or stop:
        sc.plan(title, lines, nxt)                      # the full plan (also in run when it stops the run)
    else:
        sc.start("plan", "").done(run.plan_summary(conn))   # run: one line (decision 2026-12-02); full plan in the log
        if sc.log:
            for line in [title] + lines:
                sc.log(line)
    if stop:
        e = ProjectError(stop)
        e.shown = True
        raise e
    if mode == "check":
        return None
    later = (["download"] if any(not os.path.exists(i[0]) or os.path.getsize(i[0]) != i[2] for i in run.raw_items)
             else []) + ["verify"]
    if mode == "run":
        later += list(dict.fromkeys(step for _, stages in run.chain for step, _ in stages))
    sc.announce(later + ["finished"])
    # download first, then verify the files that were already here (decision 2026-12-02)
    done, same, other, missing = sort_files(pr, run.raw_items)
    get = missing + other
    if get and pr["tools"]["confirm_downloads"]:
        sc.pause()                                                  # leave the live view for the question
        if not run.ask(f"Download {_n(len(get), 'raw file')} ({_gb(sum(n for *_, n in get))})?"):
            raise ProjectError("stopped before downloading the raw files; the support files are kept")
    if get:
        nb = sum(n for *_, n in get)
        with sc.start("download", f"{_n(len(get), 'raw file')}") as t:
            t.progress(0, len(get), extra=f"0 MB of {_gb(nb)}")
            download(pr, run.transport, get, t)
            t.done(f"{_n(len(get), 'raw file')} · {_gb(nb)}")
    full = pr["tools"]["verify"] == "full"
    parts = []
    if get:
        parts.append(f"{_n(len(get), 'file')} checked during download")
    if other:
        parts.append(f"{len(other)} already here had another size and were downloaded again")
    if same and not full:
        record_present(pr, same, "present, size check")
        parts.append(f"{len(same)} already here (size check)")
    if same and full:
        mins = sum(n for *_, n in same) / 260e6 / 60
        with sc.start("verify", f"{len(same)} files already here (full checksum, about {max(1, round(mins))} min on "
                                f"the server, then here)") as t:
            bad = verify_full(pr, run.transport, same, t)
            if bad:
                t.progress(0, len(bad), text=f"{len(bad)} files differ from CReSIS's copies: downloading them again")
                download(pr, run.transport, bad, t)
            t.done(", ".join(parts + [f"{len(same)} already here (full checksum)"
                                      + (f"; {len(bad)} differed and were downloaded again" if bad else "")]))
    elif parts:
        sc.start("verify", "").done(" · ".join(parts))
    elif done:
        sc.start("verify", "").done(f"{_n(len(done), 'raw file')} checked before (manifest)")
    else:
        sc.start("verify", "").done("no raw files")
    run.record["raw_fetched"] = len(get)
    run.record["raw_kept"] = len(run.raw_items) - len(get)
    run.record["raw_files"] = len(run.raw_items)
    closed = _close_connection(run)
    if mode == "fetch":
        fn = write_record(run, "fetched", mode)
        sc.start("finished", "").done("raw files in raw/" + (" · CReSIS connection closed" if closed else ""))
        sc.blank()
        sc.say(f" Work folder: {pr['work_folder']}", fit=False)
        sc.say(f" Run record:  runs/{os.path.basename(fn)}", fit=False)
        return fn
    return _process(run, closed)


def _close_connection(run):
    """After the run's last server command: close the user's shared connection unless [tools] keep_connection is
    true (decision 2026-12-02); only a connection this run used. Returns True when it closed it."""
    t = run.transport
    run.record["server_bytes_checksummed"] = getattr(t, "md5_bytes", 0)
    run.record["server_bytes_copied"] = getattr(t, "copy_bytes", 0)
    if t.commands == 0 or run.project["tools"]["keep_connection"]:
        return False
    return t.close()


def _process(run, closed):
    import time
    import traceback
    from .driver import run_master
    pr, sc = run.project, run.screen
    t0 = time.time()
    mon = _Monitor(_progress_targets(run), sc, t0)
    mon.start()
    result = "done"
    try:
        run_master(run.params, run.override, startup=profile(pr), workers=pr["workers"])
    except Exception as exc:
        traceback.print_exc()
        result = f"failed: {str(exc).splitlines()[0][:300]}"
    finally:
        mon.finish(result)
    run.record["process_minutes"] = round((time.time() - t0) / 60, 1)
    run.record["log"] = run.log_fn or ""
    fn = write_record(run, result, "run")
    if result != "done":
        e = ProjectError(f"processing {result}; details in {run.log_fn or 'the output above'}; run record {fn}")
        e.shown = False
        raise e
    work = pr["work_folder"]
    out = os.path.relpath(os.path.join(profile(pr)["out_path"], "rds", pr["season"]), work)
    sc.start("finished", "").done(f"products in {out}{os.sep}" + (" · CReSIS connection closed" if closed else ""))
    sc.blank()
    sc.say(f" Work folder: {work}", fit=False)
    sc.say(f" Run record:  runs/{os.path.basename(fn)}", fit=False)
    if run.log_fn:
        sc.say(f" Log:         logs/{os.path.basename(run.log_fn)}", fit=False)
    sc.say(" Copy the products to another computer with:")
    for c in copy_commands(run):
        sc.say("   " + c, fit=False)
    return fn


class _Monitor:
    """Processing progress: one task line per step (qlook, sar, array, analysis), counted from the files the steps
    write (OPR's processing code is not touched), updated every 2 s."""

    def __init__(self, targets, screen, t0):
        import threading
        self.targets, self.sc, self.t0 = targets, screen, t0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.i = 0
        self.task = None

    def start(self):
        self.thread.start()

    def _text(self, seg, unit):
        return unit + (f" ({seg})" if len({t[0] for t in self.targets}) > 1 else "")

    def _poll(self):
        while self.i < len(self.targets):
            seg, step, unit, total, count = self.targets[self.i]
            if self.task is None:
                self.task = self.sc.start(step, self._text(seg, unit))
                self.task.progress(0, total)
            try:
                k = min(count(self.t0), total)
            except Exception:
                k = 0
            self.task.progress(k, total)
            if k < total:
                return
            self.task.done(self._text(seg, _n(total, unit)))
            self.task = None
            self.i += 1

    def _loop(self):
        while not self.stop.wait(2.0):
            self._poll()

    def finish(self, result):
        self.stop.set()
        self.thread.join()
        self._poll()
        if self.task is not None:
            if result == "done":
                self.task.done()
            else:
                self.task.fail(result)


