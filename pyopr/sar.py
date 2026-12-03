"""f-k SAR processing: chunks of each frame and the set-up of one chunk.

Port of (OPR commit cae962a):
- opr/matlab/processing/sar.m, lines 189-224 (records, good records, approximate along-track axis),
  357-434 (imgs_list), 498-536 (chunks of each frame)
- opr/matlab/processing/sar_task.m, lines 88-413 (chunk set-up: output lines, overlap, records used, zero padding,
  SAR coordinates of the chunk; records, surface, data_load, data_pulse_compress, data_merge_combine; reference
  trajectory at the output positions)
- opr/matlab/processing/sar_task.m, lines 422-619 for sar_type 'fk' with uniform resampling (phase centre in the
  flight coordinate system, fast-time FFT, motion compensation phase ramp, uniform along-track resampling)
- opr/matlab/processing/sar_motion_comp.m, lines 1-178 (mocomp types 0-3; types 4 and 5 not ported)
- opr/matlab/processing/arbitrary_resample.m, lines 1-57 (method 'sinc')
- opr/matlab/processing/sar_task.m, lines 664-673 (f-k migration of one wf-adc pair)
- opr/matlab/processing/gen_kx.m, lines 1-25; opr/matlab/em_model/perm_profile.m, lines 1-40 (mode 'constant');
  opr/matlab/processing/fk_migration.m, lines 1-74
- opr/matlab/processing/sar_task.m, lines 691-741 (undo motion compensation, save the chunk files)
- opr/matlab/processing/sar.m, lines 25-55, 183-356, 481-624 (the f-k SAR driver; OPR's cluster tasks run as Python
  processes)
- opr/matlab/utility/monotonic_indexes.m, lines 22-44
- MATLAB ppval (R2024a toolbox/matlab/polyfun/ppval.m) for scalar-valued piecewise polynomials

Not ported (NotImplementedError): presums > 1, spliced segments (records file version 500), deramp radars,
sar.time_start / sar.time_stop layers, combine_rx with motion compensation.

Index notes: record numbers, frame_idxs and out_rlines are MATLAB 1-based numbers; arrays are 0-based NumPy arrays.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import math
import os

import numpy as np

from .data_load import data_load
from . import fft as pfft
from .mfuncs import FUNCTIONS, butter, colon, filtfilt, rowsum, sinc, tukeywin
from .mvalue import FunctionHandle
from .mvalue import mat
from .pulse_compress import data_pulse_compress
from .qlook import (_ecef2geodetic_rad, _geodetic2ecef_rad, _isempty, _mround, _s, _times_single, data_merge_combine,
                    interp_finite, load_layer, merge_structs)
from .trajectory import geodetic2ecef as geodetic2ecef_deg
from .records import frames_load, opr_output_dir, records_load
from .sar_coord import C_LIGHT, geodetic_to_along_track, opr_proc_frame
from .wfs import data_load_wfs, wf_adc_to_board


def ppval(pp, xx):
    """MATLAB ppval(pp, xx) for a scalar-valued pp (dim 1), xx a vector. Interval search as MATLAB's
    histc(xs, [-inf, b(2:l), inf]): piece k (1-based) holds b(k) <= x < b(k+1), with x < b(2) in piece 1 and
    x >= b(l) in piece l; NaN stays NaN. Horner's scheme with the coefficients highest power first."""
    b = np.asarray(pp["breaks"], dtype=float).ravel()
    c = np.asarray(pp["coefs"], dtype=float)
    l = b.size - 1
    xs = np.asarray(xx, dtype=float).ravel()
    edges = np.concatenate([[-np.inf], b[1:l], [np.inf]])
    index = np.searchsorted(edges, xs, side="right")   # 1-based piece number; 0 for NaN handled below
    index = np.where(xs == np.inf, l, np.minimum(index, l))
    bad = np.isnan(xs)
    index = np.where(bad, 1, index)
    i0 = index - 1
    x = np.where(bad, np.nan, xs) - b[i0]
    v = c[i0, 0].copy()
    for i in range(1, c.shape[1]):
        v = x * v + c[i0, i]
    return v


def monotonic_indexes(A, strict):
    """Port of monotonic_indexes.m lines 22-44: indices (0-based) of the elements that keep A increasing
    (strictly when strict), starting at the first non-NaN element."""
    a = np.asarray(A, dtype=float).ravel().tolist()
    keep = []
    cur = math.nan
    for i, v in enumerate(a):
        if (v > cur if strict else v >= cur) or (not math.isnan(v) and math.isnan(cur)):
            cur = v
            keep.append(i)
    return np.array(keep, dtype=int)


def sar_records_setup(param):
    """Port of sar.m lines 189-224 (presums 1): records, good records (0-based indices of records with at least
    one good board) and the approximate along-track axis. Returns (records, good_recs, along_track_approx)."""
    q = param["sar"]
    if int(_s(q["presums"])) > 1:
        raise NotImplementedError("sar.presums > 1 (sar.m lines 210-218)")
    records, _ = records_load(param)
    for k in ("gps_time", "lat", "lon", "elev", "roll", "pitch", "heading"):
        if np.any(np.isnan(np.asarray(records[k], dtype=float))):
            raise ValueError("NaN in records gps_time, trajectory, or attitude is not allowed for SAR processing.")
    bm = np.asarray(records["bit_mask"]).astype(np.int64)
    if bm.ndim == 1:
        bm = bm.reshape(1, -1)
    sbm = int(_s(q["bit_mask"]))
    # MATLAB: records.bit_mask(1,:) & param.sar.bit_mask is logical (bit_mask & 7 nonzero), and bitand of two
    # logicals is their AND; good_recs is "true" when every board is bad
    good = (bm[0] != 0) & (sbm != 0)
    for b in range(1, bm.shape[0]):
        good = good & ((bm[b] != 0) & (sbm != 0))
    good_recs = np.flatnonzero(~good)
    lat, lon, elev = (np.asarray(records[k], dtype=float).ravel() for k in ("lat", "lon", "elev"))
    at = np.full(lat.size, np.nan)
    at[good_recs] = geodetic_to_along_track(lat[good_recs], lon[good_recs], elev[good_recs])
    at = interp_finite(at)
    return records, good_recs, np.asarray(at, dtype=float).ravel()


def _cells(v):
    """param.sar.imgs (object array or list) as a list of float arrays (rows [wf adc])."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [np.asarray(x, dtype=float).reshape(-1, 2) for x in v.ravel(order="F")]
    if isinstance(v, (list, tuple)):
        return [np.asarray(x, dtype=float).reshape(-1, 2) for x in v]
    return [np.asarray(v, dtype=float).reshape(-1, 2)]


def _cellrow(lst):
    out = np.empty((1, len(lst)), dtype=object)
    for i, x in enumerate(lst):
        out[0, i] = x
    return out


def sar_imgs_list(param):
    """Port of sar.m lines 357-434: the wf-adc pair lists of each task. Returns a list (one entry per task group)
    of lists of images, each image an array of [wf adc] rows."""
    q = param["sar"]
    imgs = _cells(q["imgs"])
    if bool(_s(q["combine_rx"])):
        return [list(imgs)]
    method = str(q["wf_adc_pair_task_group_method"]).lower()
    if method == "one":
        return [[img[k:k + 1, :].copy()] for img in imgs for k in range(img.shape[0])]
    groups = {}   # board_idx (1-based) -> {img (1-based) -> rows}
    for i, img in enumerate(imgs):
        for k in range(img.shape[0]):
            _, board_idx, _ = wf_adc_to_board(param, img[k:k + 1, :])
            bi = int(np.asarray(board_idx).ravel()[0])
            groups.setdefault(bi, {}).setdefault(i + 1, []).append(img[k, :])
    # cell arrays grown by index, then empty cells removed (lines 405-420): order by board_idx, then img
    il = [[np.vstack(groups[b][i]) for i in sorted(groups[b])] for b in sorted(groups)]
    if method == "img":
        il = [[img] for grp in il for img in grp]
    return il


def sar_chunks(param, frames, along_track_approx, frms):
    """Port of sar.m lines 498-536 (presums 1): chunks of each frame in frms (MATLAB frame numbers). Returns a
    list of dicts frm, chunk_idx, num_chunks, recs ([start, stop], 1-based inclusive)."""
    q = param["sar"]
    fi = np.asarray(frames["frame_idxs"], dtype=float).ravel().astype(int)
    proc_mode = np.asarray(frames["proc_mode"], dtype=float).ravel()
    at = along_track_approx
    n = at.size
    chunk_len = float(_s(q["chunk_len"]))
    out = []
    for frm in frms:
        if not opr_proc_frame(proc_mode[frm - 1:frm], list(np.asarray(q["frm_types"], dtype=object).ravel()))[0]:
            continue
        start_rec = int(math.ceil(fi[frm - 1] / 1))
        stop_rec = int(math.ceil((fi[frm] - 1) / 1)) if frm < fi.size else n
        frm_dist = at[stop_rec - 1] - at[start_rec - 1]
        num_chunks = int(_mround(frm_dist / chunk_len))
        if num_chunks == 0:
            num_chunks = 1
        cur_rec = start_rec
        for chunk_idx in range(1, num_chunks + 1):
            if chunk_idx == num_chunks:
                recs = [cur_rec, stop_rec]
            else:
                rel = at[cur_rec - 1:] - at[start_rec - 1]
                a = np.flatnonzero(rel >= (chunk_idx - 1) * chunk_len)
                b = np.flatnonzero(rel < chunk_idx * chunk_len)
                # MATLAB cur_rec-1 + find(...) with 1-based find results
                recs = [cur_rec - 1 + int(a[0]) + 1, cur_rec - 1 + int(b[-1]) + 1]
            cur_rec = recs[1] + 1
            out.append({"frm": frm, "chunk_idx": chunk_idx, "num_chunks": num_chunks, "recs": recs})
    return out


def sar_task_param(param, chunk, imgs):
    """The dynamic parameters sar.m lines 523-543 set for one task: load.frm, chunk_idx, num_chunks, recs, imgs,
    sub_band_idx."""
    p = copy.deepcopy(param)
    p["load"] = {"frm": mat(float(chunk["frm"])), "chunk_idx": mat(float(chunk["chunk_idx"])),
                 "num_chunks": mat(float(chunk["num_chunks"])), "recs": mat([float(r) for r in chunk["recs"]]),
                 "imgs": _cellrow(imgs), "sub_band_idx": mat(1.0)}
    return p


def sar_task_setup(param, sar):
    """Port of sar_task.m lines 88-239: output lines of the chunk, chunk overlap, records used (param.load.recs),
    zero padding and the SAR coordinates of the chunk. sar: the dict loaded from sar_coord.mat (Lsar, gps_source,
    along_track, surf_pp, origin, x, z, roll, pitch, heading, gps_time). Returns (param, st) with st holding
    out_rlines (1-based), output_along_track, along_track, fcs, wfs, states."""
    q = param["sar"]
    if bool(_s(q["combine_rx"])) and bool(_s(q["mocomp"]["en"])):
        raise NotImplementedError("combine_rx with motion compensation (sar_task.m lines 79-82)")
    _, radar_type, _ = opr_output_dir(param["radar_name"])
    if radar_type == "deramp":
        raise NotImplementedError("deramp radars (sar_task.m lines 158-163)")
    if int(_s(param["records"]["file"]["version"])) == 500:
        raise NotImplementedError("spliced segments (sar_task.m lines 106-113)")
    sigma_x = float(_s(q["sigma_x"]))
    sat = np.asarray(sar["along_track"], dtype=float).ravel()
    recs = [int(r) for r in np.asarray(param["load"]["recs"], dtype=float).ravel()]
    # Output range lines (lines 98-104)
    oat = colon(0.0, sigma_x, sat[-1]).ravel()
    start_x, stop_x = sat[recs[0] - 1], sat[recs[1] - 1]
    out_idx = np.flatnonzero((oat >= start_x) & (oat <= stop_x))
    output_along_track = oat[out_idx]
    # Waveforms (lines 115-120)
    records_s, _ = records_load(param, "settings", "param_records")
    wfs, states = data_load_wfs(param, records_s)
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    # Chunk overlap (lines 132-185)
    times = np.concatenate([np.asarray(w["time"], dtype=float).ravel() for w in wfs])
    max_time = min(np.max(times), float(_s(q["time_of_full_support"])))
    wf = int(abs(_cells(param["load"]["imgs"])[0][0, 0]))
    lam = C_LIGHT / float(_s(wfs[wf - 1]["fc"]))
    start_eps = float(_s(q["start_eps"]))
    ovl = []
    for x in (start_x, stop_x):
        surf_time = min(max_time, float(ppval(sar["surf_pp"], np.array([x]))[0]))
        max_range = ((max_time - surf_time) / math.sqrt(start_eps) + surf_time) * C_LIGHT / 2
        ovl.append(max(16 * sigma_x, (max_range * lam) / (2 * sigma_x) / 2))
    # Records used (lines 187-229); frame_idxs 1-based, ranges inclusive of frame_idxs(frm+1)
    frames = frames_load(param)
    fi = np.asarray(frames["frame_idxs"], dtype=float).ravel().astype(int)
    Nx = int(_s(frames["Nx"]))
    pm = np.asarray(frames["proc_mode"], dtype=float).ravel()
    proc_mask = opr_proc_frame(pm, [mat(0.0), mat(-1.0), mat(-1.0), mat(-1.0), mat(-1.0)])
    stop_mask = opr_proc_frame(pm, [mat(1.0), mat(-1.0), mat(-1.0), mat(-1.0), mat(-1.0)])
    at_mask = np.zeros(sat.size, dtype=bool)
    at_stop = np.zeros(sat.size, dtype=bool)
    for f in range(1, fi.size + 1):
        hi = fi[f] if f < fi.size else Nx
        if proc_mask[f - 1]:
            at_mask[fi[f - 1] - 1:hi] = True
        if stop_mask[f - 1]:
            at_stop[fi[f - 1] - 1:hi] = True
    frm = int(_s(param["load"]["frm"]))
    if frm > 1:
        for rec in range(fi[frm - 1], 0, -1):
            if at_stop[rec - 1]:
                at_mask[:rec] = False
                break
    if frm < fi.size:
        for rec in range(fi[frm], at_mask.size + 1):
            if at_stop[rec - 1]:
                at_mask[rec - 1:] = False
                break
    r0 = int(np.flatnonzero((sat > start_x - ovl[0]) & at_mask)[0]) + 1
    r1 = int(np.flatnonzero((sat < stop_x + ovl[1]) & at_mask)[-1]) + 1
    cur_recs = [r0, r1]
    param["load"]["recs"] = mat([float(r0), float(r1)])
    # Zero padding (lines 231-234)
    param["load"]["start_zero_pad"] = mat(float(math.floor((sat[r0 - 1] - (start_x - ovl[0])) / sigma_x)))
    param["load"]["stop_zero_pad"] = mat(float(math.floor((stop_x + ovl[1] - sat[r1 - 1]) / sigma_x)))
    # Trajectory of the chunk (lines 236-266)
    along_track = sat[r0 - 1:r1]
    fcs = {"Lsar": sar["Lsar"], "gps_source": sar["gps_source"]}
    for k in ("origin", "x", "z"):
        fcs[k] = np.asarray(sar[k], dtype=float)[:, out_idx]
    fcs["y"] = np.cross(fcs["z"].T, fcs["x"].T).T          # MATLAB cross(z, x) column by column
    for k in ("roll", "pitch", "heading", "gps_time"):
        fcs[k] = np.asarray(sar[k], dtype=float).reshape(1, -1)[:, out_idx]
    fcs["surface"] = ppval(sar["surf_pp"], output_along_track).reshape(1, -1)
    fcs["bottom"] = np.full(fcs["surface"].shape, np.nan)
    st = {"out_rlines": out_idx + 1, "output_along_track": output_along_track, "along_track": along_track,
          "fcs": fcs, "wfs": wfs, "states": states, "frames": frames, "cur_recs": cur_recs,
          "chunk_overlap": ovl}
    return param, st


def sar_task_load(param, st):
    """Port of sar_task.m lines 241-405 (presums 1, no spliced segments, no time_start/time_stop layers):
    records of the chunk, surface from the layer files of the neighbouring frames, data_load, data_pulse_compress,
    data_merge_combine, and the reference trajectory resampled to the output positions. Returns
    (param, hdr, data, lat, lon, elev, param_records)."""
    q = param["sar"]
    if int(_s(q["presums"])) > 1:
        raise NotImplementedError("sar.presums > 1 (sar_task.m lines 247-256)")
    if not _isempty(q.get("time_start")) or not _isempty(q.get("time_stop")):
        raise NotImplementedError("sar.time_start / sar.time_stop layers (sar_task.m lines 282-311)")
    recs = [int(r) for r in np.asarray(param["load"]["recs"], dtype=float).ravel()]
    records, _ = records_load(param, np.array(recs, dtype=float))
    param_records = dict(records["param_records"])
    param_records["gps_source"] = records["gps_source"]
    # Surface (lines 129-136 and 265-273): layer 'surface' from layerdata of frames frm-1..frm+1
    frm = int(_s(param["load"]["frm"]))
    nfr = np.asarray(st["frames"]["frame_idxs"]).size
    g, tw = load_layer(param, range(max(1, frm - 1), min(nfr, frm + 1) + 1), "surface", "layer")
    g, tw = np.asarray(g, dtype=float).ravel(), np.asarray(tw, dtype=float).ravel()
    rgps = np.asarray(records["gps_time"], dtype=float)
    if g.size == 0:
        records["surface"] = np.zeros(rgps.shape)
    elif g.size == 1:
        records["surface"] = np.full(rgps.shape, tw[0])
    else:
        records["surface"] = np.asarray(
            interp_finite(np.interp(rgps.ravel(), g, tw, left=np.nan, right=np.nan), 0)).reshape(rgps.shape)
    # Data (lines 375-386, 396-398)
    param["load"]["raw_data"] = np.array([[False]])
    param["load"]["presums"] = q["presums"]
    param["load"]["bit_mask"] = q["bit_mask"]
    hdr, data = data_load(param, records, st["states"])
    param["load"]["pulse_comp"] = np.array([[True]])
    hdr, data, param = data_pulse_compress(param, hdr, data)
    param["load"]["motion_comp"] = np.array([[False]])
    param["load"]["combine_rx"] = q["combine_rx"]
    hdr, data = data_merge_combine(param, hdr, data)
    # Reference trajectory at the output positions (lines 400-413)
    ref = hdr["ref"]
    ex, ey, ez = _geodetic2ecef_rad(np.asarray(ref["lat"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(ref["lon"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(ref["elev"], dtype=float).ravel())
    at = st["along_track"]
    mono = monotonic_indexes(at, True)
    xm = at[mono]
    xq = st["output_along_track"]
    j = np.clip(np.searchsorted(xm, xq, side="right") - 1, 0, xm.size - 2)
    t = (xq - xm[j]) / (xm[j + 1] - xm[j])
    E = [e[mono][j] + t * (e[mono][j + 1] - e[mono][j]) for e in (ex, ey, ez)]  # interp1 'linear', 'extrap'
    phi, lmb, h = _ecef2geodetic_rad(*E)
    lat, lon, elev = phi * 180 / np.pi, lmb * 180 / np.pi, h
    return param, hdr, data, lat.reshape(1, -1), lon.reshape(1, -1), elev.reshape(1, -1), param_records


def _hcell(v, i):
    """Element i of a header cell array (list or object array)."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return v.ravel(order="F")[i]
    return v[i]


def sar_fcs_pos(fcs, rec, along_track, output_along_track):
    """Port of sar_task.m lines 434-481: fcs.pos, the mean phase centre of the records within +/- Lsar/2 of each
    output position, in that position's flight coordinate system; output lines without records are filled by
    linear interpolation and extrapolation over the good lines. rec: hdr.records{img,wf_adc} (lat, lon, elev)."""
    ex, ey, ez = geodetic2ecef_deg(np.asarray(rec["lat"], dtype=float).ravel(),     # geodetic2ecef(wgs84, ...), degrees
                                   np.asarray(rec["lon"], dtype=float).ravel(),
                                   np.asarray(rec["elev"], dtype=float).ravel())
    ecef = np.vstack([ex, ey, ez])
    Lsar = float(_s(fcs["Lsar"]))
    at = np.asarray(along_track, dtype=float).ravel()
    oat = np.asarray(output_along_track, dtype=float).ravel()
    Nx = oat.size
    pos = np.full((3, Nx), np.nan)
    good = np.ones(Nx, dtype=bool)
    for r in range(Nx):
        idx = np.flatnonzero((at >= oat[r] - Lsar / 2) & (at <= oat[r] + Lsar / 2))
        if idx.size == 0:
            good[r] = False
            continue
        M = np.column_stack([fcs["x"][:, r], fcs["y"][:, r], fcs["z"][:, r]])
        pos[:, r] = np.linalg.solve(M, ecef[:, idx].mean(axis=1) - fcs["origin"][:, r])
    if not good.any():
        raise RuntimeError("Data gap extends across entire chunk. Consider breaking segment into two at this gap or "
                           "increasing the chunk size.")
    if (~good).any():
        g = np.flatnonzero(good)
        if g.size > 1:
            xq = oat[~good]
            xg = oat[g]
            j = np.clip(np.searchsorted(xg, xq, side="right") - 1, 0, xg.size - 2)
            t = (xq - xg[j]) / (xg[j + 1] - xg[j])
            for c in range(3):
                pos[c, ~good] = pos[c, g][j] + t * (pos[c, g][j + 1] - pos[c, g][j])
        else:
            pos[:, ~good] = pos[:, g]
    return pos


def sar_motion_comp(fcs, gps, ref, along_track, output_along_track):
    """Port of sar_motion_comp.m lines 1-178 for mocomp types 0-3 and no side-looking geometry: range offset
    drange (along fcs.squint) and along-track offset dx of each record's phase centre from the reference
    trajectory, in the flight coordinate system of the output line whose half-way bin holds the record (only output
    lines with at least two records in [-Lsar/2, +Lsar/2)); dx held constant beyond the first and last output
    position; both low-pass filtered with fcs.filter (filtfilt). Returns (drange, dx)."""
    typ = int(_s(fcs["type"]))
    if typ in (4, 5):
        raise NotImplementedError("sar_motion_comp mocomp types 4 and 5")
    rx, ry, rz = _geodetic2ecef_rad(np.asarray(ref["lat"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(ref["lon"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(ref["elev"], dtype=float).ravel())
    gx, gy, gz = _geodetic2ecef_rad(np.asarray(gps["lat"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(gps["lon"], dtype=float).ravel() / 180 * np.pi,
                                    np.asarray(gps["elev"], dtype=float).ravel())
    ref_ecef, ecef = np.vstack([rx, ry, rz]), np.vstack([gx, gy, gz])
    at = np.asarray(along_track, dtype=float).ravel()
    oat = np.asarray(output_along_track, dtype=float).ravel()
    Lsar = float(_s(fcs["Lsar"]))
    n_out = oat.size
    drange = np.zeros(at.size)
    dx = np.zeros(at.size)
    # rlines_fit: along_track in [o - Lsar/2, o + Lsar/2) (lines 80-84), counted on a sorted copy
    srt = np.sort(at)
    nfit = np.searchsorted(srt, oat + Lsar / 2, side="left") - np.searchsorted(srt, oat - Lsar / 2, side="left")
    # rlines_in: the half-way bins between output positions (lines 86-97); rline 1 takes everything below the first
    # mid-point and the last rline everything at or above the last one
    if n_out < 2:
        raise NotImplementedError("sar_motion_comp with fewer than two output positions")
    mids = 0.5 * (oat[:-1] + oat[1:])
    bins = np.searchsorted(mids, at, side="right")             # 0-based output line of each record
    use = nfit[bins] >= 2
    i = np.flatnonzero(use)
    b = bins[i]
    M = np.stack([np.column_stack([fcs["x"][:, r], fcs["y"][:, r], fcs["z"][:, r]]) for r in range(n_out)])
    org = np.asarray(fcs["origin"], dtype=float)
    gps_fcs = np.linalg.solve(M[b], (ecef[:, i] - org[:, b]).T[:, :, None])[:, :, 0].T
    ref_fcs = np.linalg.solve(M[b], (ref_ecef[:, i] - org[:, b]).T[:, :, None])[:, :, 0].T
    diff_fcs = gps_fcs - ref_fcs
    sq = np.asarray(fcs["squint"], dtype=float).ravel()
    # MATLAB dot(squint, diff_fcs): sum over the three components in order
    drange[i] = (sq[0] * diff_fcs[0] + sq[1] * diff_fcs[1]) + sq[2] * diff_fcs[2]
    dx[i] = diff_fcs[0]
    # Lines 140-141
    lo = at < oat[0]
    if lo.any():
        dx[lo] = dx[np.flatnonzero(at >= oat[0])[0]]
    hi = at > oat[-1]
    if hi.any():
        dx[hi] = dx[np.flatnonzero(at <= oat[-1])[-1]]
    filt = fcs.get("filter")
    if filt is not None and not _isempty(filt):
        f = list(np.asarray(filt, dtype=object).ravel())
        fname = f[0].name if isinstance(f[0], FunctionHandle) else str(f[0])
        if fname != "butter":
            raise NotImplementedError(f"sar.mocomp.filter {fname}")
        B, A = butter(_s(f[1]), _s(f[2]))
        drange = filtfilt(B, A, drange)
        dx = filtfilt(B, A, dx)
    return drange, dx


def arbitrary_resample(data_in, x, out_x, filt_len, dx):
    """Port of arbitrary_resample.m lines 1-57, method 'sinc': each output position is a weighted sum of the inputs
    within +/- filt_len/2 (Hann-tapered sinc of width dx, each weight scaled by the local input spacing over dx,
    at most 1). The start and stop indices advance monotonically as in OPR's while loops. data_in single complex:
    MATLAB converts the double weights to single for the product; the result is stored in a double array."""
    x = np.asarray(x, dtype=float).ravel()
    out_x = np.asarray(out_x, dtype=float).ravel()
    N = data_in.shape[1]
    data = np.zeros((data_in.shape[0], out_x.size), dtype=np.complex128 if np.iscomplexobj(data_in) else float)
    s0 = np.flatnonzero(x > out_x[0] - filt_len / 2)
    e0 = np.flatnonzero(x > out_x[0] + filt_len / 2)
    if s0.size == 0 or e0.size == 0:
        raise NotImplementedError("arbitrary_resample with no input beyond the first output window")
    start, stop = int(s0[0]), int(e0[0])                       # 0-based
    single = data_in.dtype in (np.complex64, np.float32)
    for r in range(out_x.size):
        while x[start] < out_x[r] - filt_len / 2 and start < N - 1:
            start += 1
        while stop <= N - 1 and x[stop] < out_x[r] + filt_len / 2:
            stop += 1
        idxs = np.arange(start, stop)                          # MATLAB start_idx:stop_idx-1
        if idxs.size == 0:
            continue
        if idxs.size == 1:
            data[:, r] = data_in[:, idxs[0]]
            continue
        x_off = x[idxs] - out_x[r]
        Hwin = (0.50 + 0.50 * np.cos(2 * np.pi * x_off / filt_len)) * sinc(x_off / dx)
        sp = np.concatenate([[x_off[1] - x_off[0]], (x_off[2:] - x_off[:-2]) / 2, [x_off[-1] - x_off[-2]]])
        Hwin = Hwin * (np.minimum(dx, np.abs(sp)) / dx)
        if single:
            data[:, r] = data_in[:, idxs] @ Hwin.astype(np.float32)
        else:
            data[:, r] = data_in[:, idxs] @ Hwin
    return data


def sar_task_fk_resample(param, st, hdr, data, img, wf_adc):
    """Port of sar_task.m lines 422-619 for one wf-adc pair (0-based img and wf_adc), sar_type 'fk', uniform
    resampling, no side-looking geometry: fcs.pos; fast-time axis and frequencies (no time_start/time_stop
    restriction); fast-time FFT; motion compensation (sar_motion_comp, phase ramp exp(-j 2 pi f dtime) with
    dtime = 2 drange / c); padded output axis and the processing axis; uniform resampling (arbitrary_resample on
    the good records) and the slow-time FFT. Returns a dict with the stages OPR's captures hold: mc (fk_data after
    the phase ramp, drange, dx, dtime, freq), rs (fk_data after resampling, along_track_mc, proc_along_track,
    good_mask), fcs (with pos), fk_data (after the slow-time FFT), time, freq."""
    q = param["sar"]
    if str(q["sar_type"]).lower() != "fk":
        raise NotImplementedError(f"sar_type {q['sar_type']}")
    if not bool(_s(q["mocomp"]["uniform_en"])):
        raise NotImplementedError("sar.mocomp.uniform_en false (sar_task.m lines 621-662)")
    if "sidelooking" in q and not _isempty(q["sidelooking"]) and _s(q["sidelooking"]["angle"]) != 0:
        raise NotImplementedError("side-looking geometry (sar_task.m lines 562-564)")
    sigma_x = float(_s(q["sigma_x"]))
    fcs = dict(st["fcs"])
    at = st["along_track"]
    oat = st["output_along_track"]
    fcs["pos"] = sar_fcs_pos(fcs, hdr["records"][img, wf_adc], at, oat)
    # Sub-apertures (lines 413-419)
    steer = np.asarray(q["sub_aperture_steering"], dtype=float).ravel()
    nsub = steer.size
    if nsub % 2 != 1:
        raise ValueError("Number of subapertures must be even")
    if not np.array_equal(steer, colon(-(nsub - 1) / 4, 0.5, (nsub - 1) / 4).ravel()):
        raise ValueError("param.sar.sub_aperture_steering must be of the form -N:0.5:N")
    # Fast-time axis (lines 520-525)
    time = np.asarray(_hcell(hdr["time"], img), dtype=float).ravel()
    Nt = time.size
    dt = time[1] - time[0]
    k = np.arange(-math.floor(Nt / 2), math.floor((Nt - 1) / 2) + 1, dtype=float)
    freq = np.asarray(_hcell(hdr["freq"], img), dtype=float).ravel()[0] + 1 / (Nt * dt) * np.fft.ifftshift(k)
    br = np.asarray(_hcell(hdr["bad_rec"], img), dtype=bool)
    good_mask = ~(br[0, :, wf_adc] if br.ndim == 3 else br.reshape(1, -1)[0])   # ~hdr.bad_rec{img}(1,:,wf_adc)
    d = data[img]
    fk = (d[:, :, wf_adc] if d.ndim == 3 else d).copy()
    fk[~np.isfinite(fk)] = 0
    fk = pfft.fft(fk, axis=0)
    fcs["squint"] = np.array([[0.0], [0.0], [-1.0]])
    mc = {}
    if bool(_s(q["mocomp"]["en"])):
        fcs["type"] = q["mocomp"]["type"]
        fcs["filter"] = q["mocomp"]["filter"]
        drange, dx = sar_motion_comp(fcs, hdr["records"][img, wf_adc], hdr["ref"], at, oat)
        dtime = 2 * drange / C_LIGHT
        for c0 in range(0, fk.shape[1], 2048):
            c1 = min(fk.shape[1], c0 + 2048)
            ph = np.exp(-1j * 2 * np.pi * freq[:, None] * dtime[None, c0:c1])
            fk[:, c0:c1] = _times_single(fk[:, c0:c1], ph)
        along_track_mc = at + dx
        mc = {"fk_data": fk.copy(), "drange": drange, "dx": dx, "dtime": dtime, "freq": freq}
    else:
        along_track_mc = at
    # Padded output axis (lines 581-596)
    szp = int(_s(param["load"]["start_zero_pad"]))
    ezp = int(_s(param["load"]["stop_zero_pad"]))
    pre = colon(oat[0] - sigma_x, -sigma_x, at[0]).ravel()[::-1]
    base = oat[0] if pre.size == 0 else pre[0]
    pre = np.concatenate([base - sigma_x * np.arange(szp, 0, -1, dtype=float), pre])
    post = colon(oat[-1] + sigma_x, sigma_x, at[-1]).ravel()
    base = oat[-1] if post.size == 0 else post[-1]
    post = np.concatenate([post, base + sigma_x * np.arange(1, ezp + 1, dtype=float)])
    full = np.concatenate([pre, oat, post])
    # Processing axis (lines 598-602)
    os_ = (1 + nsub) / 2
    proc_sigma_x = sigma_x / os_
    proc_along_track = full[0] + proc_sigma_x * np.arange(int(full.size * os_), dtype=float)  # os_ integer, N odd
    # Uniform resampling (lines 605-619); uniform_mask_en is true, as sar.m line 123 sets it
    if bool(_s(q["mocomp"]["uniform_mask_en"])) and good_mask.any():
        rs = arbitrary_resample(fk[:, good_mask], along_track_mc[good_mask], proc_along_track,
                                proc_sigma_x * 16, proc_sigma_x)
    else:
        rs = arbitrary_resample(fk, along_track_mc, proc_along_track, proc_sigma_x * 16, proc_sigma_x)
    out = {"mc": mc, "rs": {"fk_data": rs, "along_track_mc": along_track_mc, "proc_along_track": proc_along_track,
                            "good_mask": good_mask},
           "fcs": fcs, "time": time, "freq": freq, "output_along_track_full": full, "n_pre": pre.size,
           "n_post": post.size}
    out["fk_data"] = pfft.fft(rs, axis=1)
    return out


def gen_kx(x, Nx=None):
    """Port of gen_kx.m: along-track wavenumbers (rad/m) of a uniform axis x, in FFT order."""
    x = np.asarray(x, dtype=float).ravel()
    if Nx is None:
        Nx = x.size
    dx = (x[-1] - x[0]) / (x.size - 1)
    X = Nx * dx
    dkx = 2 * np.pi / X
    k = np.arange(-math.floor(Nx / 2), math.floor((Nx - 1) / 2) + 1, dtype=float)
    return dkx * np.fft.ifftshift(k)


def perm_profile(h, time, mode, er):
    """Port of perm_profile.m, mode 'constant': relative permittivity 1 up to and including the first fast-time
    sample at or after h, er below it (column of length(time))."""
    if str(mode).lower() != "constant":
        raise NotImplementedError(f"perm_profile mode {mode}")
    time = np.asarray(time, dtype=float).ravel()
    i = np.flatnonzero(time >= h)
    if i.size == 0:
        return np.ones(time.size)
    n = int(i[0]) + 1                                          # MATLAB air_ice_idx (1-based)
    return np.concatenate([np.ones(n), np.ones(time.size - n) * er])


def _mean_cols(a):
    """MATLAB mean(a) of a matrix: mean of each column (sum over the first dimension in order, then / rows)."""
    return a.sum(axis=0) / a.shape[0]


def fk_migration(data, time, freq, kx, eps_r, param):
    """Port of fk_migration.m lines 1-74 (Stolt-free phase-shift migration, one depth step per fast-time sample):
    reference to the first sample's time and depth; for every fast-time sample, the slow-time mean over frequency
    of the phase-shifted spectrum, the slow-time window (param.sar.st_wind) and inverse FFT for each sub-aperture;
    the phase shift exp(j dz sqrt(k^2 - kx^2)) updated where the permittivity changes (evanescent components decay,
    MATLAB's complex square root of negative arguments). data: Nt x Nx complex (fast-time frequency, along-track
    wavenumber). Returns Nt x Nx_out x num_subapertures."""
    time = np.asarray(time, dtype=float).ravel()
    freq = np.asarray(freq, dtype=float).ravel()
    kx = np.asarray(kx, dtype=float).ravel()
    eps_r = np.asarray(eps_r, dtype=float).ravel()
    dt = time[1] - time[0]
    w = (2 * np.pi * freq)[:, None]
    data = data * np.exp(-1j * w * time[0])
    v_p = C_LIGHT / math.sqrt(eps_r[0])
    dz = v_p * time[0] / 2
    k = 2 * w / v_p
    zs = k ** 2 - kx[None, :] ** 2
    zs[zs < 0] = 0
    data = data * np.exp(1j * dz * np.sqrt(zs))
    data = np.fft.fftshift(data, axes=1)
    kx = np.fft.fftshift(kx)
    steer = np.asarray(param["sar"]["sub_aperture_steering"], dtype=float).ravel()
    nsub = steer.size
    os_ = (1 + nsub) / 2
    Nx_out = int(data.shape[1] / os_)
    wind = param["sar"]["st_wind"]
    wname = wind.name if isinstance(wind, FunctionHandle) else str(wind)
    Hwindow = np.asarray(FUNCTIONS[wname](Nx_out), dtype=float).ravel()     # st_wind(Nx_out).'
    fk = np.zeros((data.shape[0], Nx_out, nsub), dtype=data.dtype)
    z_shift = None
    for idx in range(eps_r.size):
        if idx == 0 or eps_r[idx] != eps_r[idx - 1]:
            v_p = C_LIGHT / math.sqrt(eps_r[idx])
            dz = v_p * dt / 2
            k = 2 * w / v_p
            arg = (k ** 2 - kx[None, :] ** 2).astype(complex)  # MATLAB sqrt of negative reals is imaginary
            z_shift = np.exp(1j * dz * np.sqrt(arg))
        dtz = _mean_cols(data)
        for sub in range(nsub):
            good = int(_mround(sub / 2 * Nx_out)) + np.arange(Nx_out)   # MATLAB 1 + round((subap-1)/2*Nx_out) + (0:Nx_out-1)
            fk[idx, :, sub] = pfft.ifft(np.fft.ifftshift(dtz[good] * Hwindow))
        fk[idx, :, :] = fk[idx, :, :] * np.exp(-1j * 2 * np.pi * freq[0] * time[idx])
        data *= z_shift
    return fk


def sar_task_fk_migrate(param, st, hdr, r):
    """Port of sar_task.m lines 664-673 for one wf-adc pair: constant permittivity profile from the mean surface
    time (plus the motion-compensation delay), wavenumbers of the processing axis, fk_migration, and the output
    lines without the padding. r: sar_task_fk_resample's output. Returns (eps_r, kx, fk_data_ml_full,
    fk_data_ml)."""
    q = param["sar"]
    surf = np.asarray(hdr["surface"], dtype=float).ravel()
    if bool(_s(q["mocomp"]["en"])):
        h = rowsum(surf + r["mc"]["dtime"]) / surf.size        # MATLAB mean of a row vector
    else:
        h = rowsum(surf) / surf.size
    eps_r = perm_profile(h, r["time"], "constant", float(_s(q["start_eps"])))
    kx = gen_kx(r["rs"]["proc_along_track"])
    full = fk_migration(r["fk_data"], r["time"], r["freq"], kx, eps_r, param)
    npre = r["n_pre"]
    npost = r["n_post"]
    return eps_r, kx, full, full[:, npre:full.shape[1] - npost, :]


def sar_task_undo_mocomp(param, st, hdr, r, fk_data_ml):
    """Port of sar_task.m lines 691-709: the motion-compensation delay resampled to the output GPS times (interp1
    over the unique header GPS times, NaN outside), a fast-time FFT, OPR's Tukey window (sar.mocomp.tukey) and the
    opposite phase ramp exp(+j 2 pi f dtime), then the inverse FFT. Returns (fk_data_ml, dtime_out)."""
    q = param["sar"]
    if not bool(_s(q["mocomp"]["en"])):
        return fk_data_ml, None
    g = np.asarray(hdr["gps_time"], dtype=float).ravel()
    _, ui = np.unique(g, return_index=True)                    # MATLAB [~, ia] = unique(...): first occurrences
    gq = np.asarray(st["fcs"]["gps_time"], dtype=float).ravel()
    dtime = np.interp(gq, g[ui], r["mc"]["dtime"][ui], left=np.nan, right=np.nan)
    d = pfft.fft(fk_data_ml, axis=0)
    tk = float(_s(q["mocomp"]["tukey"]))
    if tk > 0:
        w = np.fft.ifftshift(tukeywin(d.shape[0], tk).ravel())
        d = d * w.reshape((-1,) + (1,) * (d.ndim - 1))
    f = np.asarray(r["freq"], dtype=float).ravel().reshape((-1,) + (1,) * (d.ndim - 1))
    dt = dtime.reshape((1, -1) + (1,) * (d.ndim - 2))
    d = d * np.exp((1j * 2 * np.pi * f) * dt)
    return pfft.ifft(d, axis=0), dtime


def _struct_array(lst):
    from .mvalue import StructArray
    return StructArray([dict(x) for x in lst])


def sar_task_save(param, st, r, fk_data_ml, lat, lon, elev, param_records, img, wf, adc):
    """Port of sar_task.m lines 711-741: one file per sub-aperture, fk_data_<frm>_<subap>_<sub_band>/
    wf_<wf>_adc_<adc>_chk_<chunk>.mat (img_<img>_chk_<chunk>.mat with combine_rx), with fk_data, fcs, lat, lon,
    elev, out_rlines, wfs (waveform wf's time and freq replaced by the processed axes), param_sar, param_records,
    file_version and file_type, as opr_save writes them. Returns the file names."""
    from .matwrite import savemat
    from .qlook import opr_filename_out
    q = param["sar"]
    frm = int(_s(param["load"]["frm"]))
    chunk = int(_s(param["load"]["chunk_idx"]))
    sb = int(_s(param["load"]["sub_band_idx"]))
    wfs = [dict(w) for w in st["wfs"]]
    wfs[wf - 1]["time"] = r["time"].reshape(-1, 1)
    wfs[wf - 1]["freq"] = r["freq"].reshape(-1, 1)
    file_version = "1L" if bool(_s(param.get("opr_file_lock", mat(0.0)))) else "1"
    fns = []
    for sub in range(fk_data_ml.shape[2] if fk_data_ml.ndim == 3 else 1):
        d = os.path.join(opr_filename_out(param, q["out_path"]), f"{q['sar_type']}_data_{frm:03d}_{sub + 1:02d}_{sb:02d}")
        if bool(_s(q["combine_rx"])):
            fn = os.path.join(d, f"img_{img + 1:02d}_chk_{chunk:03d}.mat")
        else:
            fn = os.path.join(d, f"wf_{wf:02d}_adc_{adc:02d}_chk_{chunk:03d}.mat")
        fk = fk_data_ml[:, :, sub] if fk_data_ml.ndim == 3 else fk_data_ml
        savemat(fn, {"fk_data": fk, "fcs": r["fcs"], "lat": lat, "lon": lon, "elev": elev,
                     "out_rlines": st["out_rlines"].astype(float).reshape(1, -1), "wfs": _struct_array(wfs),
                     "param_sar": param, "param_records": param_records, "file_version": file_version,
                     "file_type": "sar"})
        fns.append(fn)
    return fns


def sar_task(param, sar):
    """Port of sar_task.m lines 88-741 for sar_type 'fk' (paths as in the functions above): one task, i.e. one
    chunk and one group of wf-adc pairs. sar: the dict of sar_coord.mat. Returns the file names written."""
    param, st = sar_task_setup(param, sar)
    param, hdr, data, lat, lon, elev, param_records = sar_task_load(param, st)
    fns = []
    for i, img in enumerate(_cells(param["load"]["imgs"])):
        for k in range(img.shape[0]):
            wf, adc = int(abs(img[k, 0])), int(abs(img[k, 1]))
            r = sar_task_fk_resample(param, st, hdr, data, i, k)
            _, _, _, ml = sar_task_fk_migrate(param, st, hdr, r)
            ml, _ = sar_task_undo_mocomp(param, st, hdr, r, ml)
            st["fcs"] = r["fcs"]                                 # MATLAB's fcs carries pos, squint, type, filter
            fns += sar_task_save(param, st, r, ml, lat, lon, elev, param_records, i, wf, adc)
            del r, ml
    return fns


def _sar_task_star(args):
    p, sar_fn = args
    from .matfile import loadmat
    return sar_task(p, loadmat(sar_fn))


def sar(param, frms, workers=1):
    """Port of sar.m (f-k, presums 1): defaults, records and the approximate along-track axis, waveforms, SAR
    coordinates (sar_coord_task, written to sar_coord.mat unless a matching file exists, in which case its surface
    fit is updated from the current surface layer as sar.m lines 251-336 do), the chunks of each frame and one
    task per chunk and wf-adc group, run in `workers` processes instead of OPR's cluster. Returns the files."""
    from .matfile import loadmat
    from .matwrite import savemat
    from .mfuncs import sgolayfilt, spline_pp
    from .qlook import opr_filename_out
    from .sar_coord import get_equal_alongtrack_spacing_idxs, sar_coord_task, sar_defaults
    param = sar_defaults(param)
    q = param["sar"]
    records, good_recs, at_approx = sar_records_setup(param)
    p_w = dict(param)
    p_w["load"] = {"imgs": q["imgs"]}
    wfs, _ = data_load_wfs(p_w, records)                      # sar.m lines 229-230
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    sar_fn = os.path.join(opr_filename_out(param, q["coord_path"]), "sar_coord.mat")
    fc = float(_s(wfs[0]["fc"]))
    from .sar_coord import ER_ICE
    Lsar = C_LIGHT / fc * (float(_s(q["Lsar"]["agl"])) + float(_s(q["Lsar"]["thick"])) / math.sqrt(ER_ICE)) \
        / (2 * float(_s(q["sigma_x"])))
    rebuild = True
    if os.path.exists(sar_fn):
        f = loadmat(sar_fn, ["Lsar", "gps_source", "gps_time_offset", "type", "sigma_x", "presums", "file_version",
                             "along_track"])
        ver = "".join(ch for ch in str(f["file_version"]) if ch.isdigit())
        rebuild = (_s(f["Lsar"]) != Lsar or str(f["gps_source"]).lower() != str(records["gps_source"]).lower()
                   or _s(f["gps_time_offset"]) != _s(records["param_records"]["records"]["gps"]["time_offset"])
                   or _s(f["type"]) != _s(q["mocomp"]["type"]) or _s(f["sigma_x"]) != _s(q["sigma_x"])
                   or _s(f["presums"]) != _s(q["presums"]) or ver != "2")
    del records
    order = ["Lsar", "gps_source", "gps_time_offset", "type", "sigma_x", "presums", "surf_pp", "along_track", "origin",
             "x", "z", "roll", "pitch", "heading", "gps_time", "file_version", "file_type"]
    if rebuild:
        sc, _, _ = sar_coord_task(copy.deepcopy(param))
        savemat(sar_fn, {k: sc[k] for k in order})
    else:
        raise NotImplementedError("updating the surface fit of an existing sar_coord.mat (sar.m lines 315-335)")
    frames = frames_load(param)
    tasks = []
    for chunk in sar_chunks(param, frames, at_approx, frms):
        for imgs in sar_imgs_list(param):
            tasks.append((sar_task_param(param, chunk, imgs), sar_fn))
    out = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for fns in pool.imap_unordered(_sar_task_star, tasks):
                out += fns
    else:
        for t in tasks:
            out += _sar_task_star(t)
    return out

