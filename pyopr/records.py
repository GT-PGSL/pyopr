"""Records and frames files: port of OPR's records_load, frames_load and the file-name helpers they use.

Port of (OPR commit cae962a):
- opr/matlab/opr_support/records_load.m, lines 51-239 (records_load)
- opr/matlab/opr_support/frames_load.m, lines 16-41 (frames_load)
- opr/matlab/opr_support/opr_filename_support.m, lines 35-93 (opr_filename_support)
- opr/matlab/opr_support/opr_output_dir.m (opr_output_dir), the radar names in use

OPR reads its global gRadar (support_path and other paths) inside these functions; here the caller passes a
param that already holds those fields (MATLAB merge_structs(gRadar, param)).

Ported branches: records files that need no update (records_update and frames_update are not ported and raise
NotImplementedError when OPR would call them); -v7.3 records files; modes 1 (whole file), 2 (records
recs(1):recs(2)) and 3 (named fields); frames files in the current format. Spliced segments (records file
version 500) raise NotImplementedError.

Index note: recs are MATLAB 1-based record numbers, inclusive at both ends, as in OPR.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import math
import os
import warnings

import numpy as np

from . import matfile


def opr_output_dir(radar_name):
    """Port of opr_output_dir.m for the radar names in use: (output_dir, radar_type, radar_name)."""
    output_dir_override = ""
    if "-" in radar_name:
        radar_name, rest = radar_name.split("-", 1)
        output_dir_override = rest
    rn = radar_name.lower()
    if rn in ("rds", "cords", "acords", "hfrds", "hfrds2", "vhfrds", "icards", "mcrds", "mcords", "mcords2",
              "mcords3", "mcords4", "mcords5", "mcords6", "wise"):
        radar_type, output_dir = "pulsed", "rds"
    elif rn in ("kuband", "kuband2", "kuband3", "kaband", "kaband3", "kaband8", "snow", "snow2", "snow3",
                "snow5", "snow8", "snow9", "accum0", "accum", "accum2", "accum3"):
        raise NotImplementedError(f"radar {radar_name} (opr_output_dir.m: deramp/stepped/accum radars)")
    else:
        raise ValueError(f"Invalid radar type {radar_name}")
    if output_dir_override:
        output_dir = output_dir_override
    return output_dir, radar_type, radar_name


def opr_filename_support(param, fn, type_, generic_data_flag=False):
    """Port of opr_filename_support.m lines 35-93. param must hold support_path (merged with gRadar)."""
    rec = param.get("records", {}) if isinstance(param.get("records"), dict) else {}
    if type_.lower() == "records" and "records_fn" in rec and not fn:
        fn = rec["records_fn"]
    if type_.lower() == "frames" and "frames_fn" in rec and not fn:
        fn = rec["frames_fn"]
    if type_.lower() == "gps" and isinstance(rec.get("gps"), dict) and "fn" in rec["gps"] and not fn:
        fn = rec["gps"]["fn"]
    if not fn:
        if not param.get("radar_name"):
            raise ValueError("opr_filename_support requires that param.radar_name exist and be nonempty if input fn is not set.")
        if not param.get("season_name"):
            raise ValueError("opr_filename_support requires that param.season_name exist and be nonempty if input fn is not set.")
        output_dir, _, _ = opr_output_dir(param["radar_name"])
        day_seg = param.get("day_seg", "")
        if not isinstance(day_seg, str) or not day_seg:
            parts = [param["support_path"], type_, param["season_name"]] if generic_data_flag else \
                [param["support_path"], type_, output_dir, param["season_name"]]
        elif generic_data_flag:
            parts = [param["support_path"], type_, param["season_name"], f"{type_}_{day_seg[:8]}.mat"]
        else:
            parts = [param["support_path"], type_, output_dir, param["season_name"], f"{type_}_{day_seg}.mat"]
        fn = os.path.join(*parts)
    elif fn.startswith(os.sep):
        return fn
    else:
        fn = os.path.join(param["support_path"], fn)
    return fn.replace("\\", os.sep).replace("/", os.sep)


def frames_load(param):
    """Port of frames_load.m lines 16-41 (current file format only)."""
    if param is None or (isinstance(param, (dict, str)) and len(param) == 0):
        raise ValueError("param is empty and should contain a radar parameter spreadsheet structure or a frames filename.")
    if isinstance(param, str):
        frames_fn = param
    elif isinstance(param, dict):
        frames_fn = opr_filename_support(param, "", "frames")
    else:
        raise TypeError("param must be a string or struct.")
    frames = matfile.loadmat(frames_fn)
    if "frame_idxs" not in frames:
        raise NotImplementedError("old frames file format: frames_update (frames_load.m lines 30-41)")
    return frames


def _isfield(s, *names):
    for n in names:
        if not isinstance(s, dict) or n not in s:
            return False
        s = s[n]
    return True


def records_load(param, *args):
    """Port of records_load.m lines 51-239.

    records_load(param): every field of the records file (mode 1).
    records_load(param, [r1, r2]): records r1..r2, 1-based inclusive; r2 may be inf (mode 2).
    records_load(param, 'lat', 'lon', ...): the named fields (mode 3).
    Returns (records, records_fn).
    """
    if isinstance(param, str):
        raise NotImplementedError("records_load with a file name (records_load.m lines 51-56)")
    if not isinstance(param.get("day_seg"), str) or not param["day_seg"]:
        raise ValueError("records_load requires that param.day_seg exist and be nonempty")
    records_fn = opr_filename_support(param, "", "records")
    if not os.path.exists(records_fn):
        raise FileNotFoundError(f"Records file does not exist: {records_fn}.")

    # Correct old files (lines 67-114): only detect; the updaters are not ported
    head = matfile.loadmat(records_fn, ["settings", "param_records"])
    upd = False
    st = head.get("settings")
    if _isfield(st, "wfs") and isinstance(st["wfs"], (dict, list)) and _isfield(st["wfs"] if isinstance(st["wfs"], dict) else st["wfs"][0], "wfs"):
        upd = True
    if _isfield(st, "nyquist_zone_hw") or _isfield(st, "nyquist_zone"):
        upd = True
    if not _isfield(head.get("param_records"), "records", "gps", "time_offset"):
        upd = True
    mat_vars = matfile.variables(records_fn)
    if "vectors" in mat_vars:
        upd = True
    upd_frames = False
    if not upd:
        # MATLAB: try ... end (errors ignored)
        try:
            p_off = np.asarray(param["records"]["gps"]["time_offset"], dtype=float)
            r_off = np.asarray(head["param_records"]["records"]["gps"]["time_offset"], dtype=float)
            delta_offset = np.max(p_off) - np.max(r_off)
            if np.all(np.isfinite(p_off)) and delta_offset != 0:
                upd = upd_frames = True
        except Exception:
            pass
    if upd:
        raise NotImplementedError(f"records_update needed for {records_fn} (records_load.m lines 109-111)")
    if upd_frames:
        raise NotImplementedError("frames_update (records_load.m lines 112-114)")

    fv = matfile.loadmat(records_fn, ["file_version"]).get("file_version", "")
    file_version = "".join(c for c in fv if c.isdigit())
    if file_version == "500":
        raise NotImplementedError("spliced segments, records file version 500 (records_load_splice)")

    if len(args) == 0:
        # Mode 1: load all fields (lines 119-129)
        records = matfile.loadmat(records_fn)
        if "bit_mask" not in records:
            records["bit_mask"] = np.zeros(records["offset"].shape, dtype=np.uint8)
        return records, records_fn

    if len(args) == 1 and not isinstance(args[0], str):
        # Mode 2: load specific records (lines 131-206)
        recs = [float(x) for x in np.asarray(args[0], dtype=float).ravel()]
        num_recs = mat_vars["gps_time"][1]
        if recs[1] == math.inf:
            recs[1] = num_recs
        if recs[1] > num_recs:
            warnings.warn(f"Requested records beyond the end of the records file: recs(2)={recs[1]:.0f} > num_recs={num_recs}. "
                          f"There are {num_recs} records in the records file: {records_fn}.")
            recs[1] = num_recs
        if recs[1] < recs[0]:
            raise ValueError(f"Requested records beyond the end of the records file or requested zero records: recs(1)={recs[0]:.0f} > recs(2)={recs[1]:.0f}.")
        r0, r1 = int(recs[0]), int(recs[1])
        records = matfile.loadmat(records_fn, ["gps_source", "param_records", "relative_filename", "relative_rec_num", "settings"])
        for name in ["elev", "gps_time", "heading", "lat", "lon", "offset", "pitch", "roll"]:
            records[name] = matfile.load_columns(records_fn, name, r0, r1)
        if "bit_mask" in mat_vars:
            records["bit_mask"] = matfile.load_columns(records_fn, "bit_mask", r0, r1)
        else:
            records["bit_mask"] = np.zeros(records["offset"].shape, dtype=np.uint8)
        for name in ["phase_correction", "Tadc_correction", "nyquist_zone_sig", "nyquist_zone_hw"]:
            if name in mat_vars:
                records[name] = matfile.load_columns(records_fn, name, r0, r1)
            else:
                records[name] = np.full(records["gps_time"].shape, np.nan)
        return records, records_fn

    if all(isinstance(a, str) for a in args):
        # Mode 3: load specific fields (lines 228-235)
        loaded = matfile.loadmat(records_fn, list(args))
        return {k: loaded[k] for k in args if k in loaded}, records_fn  # MATLAB load keeps the requested order

    raise ValueError("Invalid arguments to records_load.")
