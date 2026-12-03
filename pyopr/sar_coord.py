"""SAR coordinates: the along-track axis, reference trajectory and local coordinate system of OPR's f-k SAR step.

Port of (OPR commit cae962a):
- opr/matlab/processing/sar.m, lines 57-180 (defaults of param.sar)
- opr/matlab/opr_support/opr_proc_frame.m, lines 47-61
- opr/matlab/utility/get_equal_alongtrack_spacing_idxs.m, lines 28-67
- opr/matlab/gps/geodetic_to_along_track.m, lines 33-185
- opr/matlab/processing/SAR_coord_system.m, lines 56-267 (mocomp types 0-3; types 4 and 5 not ported)
- opr/matlab/processing/sar_coord_task.m, lines 19-328 (presums 1)

Index notes: record numbers and frame_idxs are MATLAB 1-based; arrays here are 0-based NumPy arrays.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import math

import numpy as np

from .mfuncs import colon, sgolayfilt, spline_pp
from .mvalue import FunctionHandle, mat
from .qlook import (_ecef2geodetic_rad, _geodetic2ecef_rad, _isempty, _mround, _s, interp_finite, load_layer,
                    merge_structs)
from .records import frames_load, records_load
from .trajectory import trajectory_with_leverarm
from .wfs import data_load_wfs

C_LIGHT = 2.997924580003452e+08  # physical_constants.m line 33
ER_ICE = 3.15                    # physical_constants.m (er_ice)


def sar_defaults(param):
    """Port of sar.m lines 57-180: defaults of param.sar (the warning on surf_filt_dist is not printed)."""
    q = param["sar"]
    d = q.setdefault
    if _isempty(q.get("bit_mask")):
        q["bit_mask"] = mat(1 + 2 + 4)
    if _isempty(q.get("combine_rx")):
        q["combine_rx"] = np.array([[False]])
    if _isempty(q.get("chunk_len")):
        q["chunk_len"] = mat(2500.0)
    if _isempty(q.get("imgs")):
        raise NotImplementedError("default sar.imgs {[1 1]}")
    if _isempty(q.get("wf_adc_pair_task_group_method")):
        q["wf_adc_pair_task_group_method"] = "img"
    if _isempty(q.get("frm_types")):
        ft = np.empty((1, 5), dtype=object)
        for i, v in enumerate((0.0, -1.0, -1.0, -1.0, -1.0)):
            ft[0, i] = mat(v)
        q["frm_types"] = ft
    if _isempty(q.get("Lsar")):
        q["Lsar"] = {}
    if _isempty(q["Lsar"].get("agl")):
        q["Lsar"]["agl"] = mat(500.0)
    if _isempty(q["Lsar"].get("thick")):
        q["Lsar"]["thick"] = mat(1000.0)
    if _isempty(q.get("mocomp")):
        q["mocomp"] = {}
    m = q["mocomp"]
    if _isempty(m.get("en")):
        m["en"] = np.array([[False]])
    if _isempty(m.get("filter")):
        f = np.empty((1, 3), dtype=object)
        f[0, 0], f[0, 1], f[0, 2] = FunctionHandle("butter"), mat(2.0), mat(0.1)
        m["filter"] = f
    if _isempty(m.get("tukey")):
        m["tukey"] = mat(0.05)
    if _isempty(m.get("type")):
        m["type"] = mat(2.0)
    if _isempty(m.get("uniform_en")):
        m["uniform_en"] = np.array([[True]])
    # as in OPR: sar.m line 123 tests the field name 'param.sar.mocomp.uniform_mask_en', so the default (true) is
    # always set
    m["uniform_mask_en"] = np.array([[True]])
    if _isempty(q.get("out_path")):
        q["out_path"] = "sar"
    if _isempty(q.get("coord_path")):
        q["coord_path"] = q["out_path"]
    if _isempty(q.get("presums")):
        q["presums"] = mat(1.0)
    if _isempty(q.get("sar_type")):
        q["sar_type"] = "fk"
    if str(q["sar_type"]).lower() == "f-k":
        raise ValueError("Deprecated sar_type name 'f-k'; use 'fk'.")
    if _isempty(q.get("start_eps")):
        q["start_eps"] = mat(ER_ICE)
    for k in ("time_start", "time_stop"):
        if _isempty(q.get(k)):
            q[k] = np.zeros((0, 0))
    if _isempty(q.get("st_wind")):
        q["st_wind"] = FunctionHandle("hanning")
    if _isempty(q.get("sub_aperture_steering")):
        q["sub_aperture_steering"] = mat(0.0)
    if _isempty(q.get("surf_filt_dist")):
        q["surf_filt_dist"] = mat(3e3)
    if _isempty(q.get("surf_layer")):
        q["surf_layer"] = {"name": "surface", "source": "layerData"}
    q["surf_layer"]["existence_check"] = np.array([[False]])
    if _isempty(q.get("time_of_full_support")):
        q["time_of_full_support"] = mat(np.inf)
    return param


def opr_proc_frame(frm_type, frm_types_to_proc):
    """Port of opr_proc_frame.m lines 47-61: which frames to process, from each frame's proc_mode digits."""
    frm_type = np.asarray(frm_type, dtype=float).ravel().copy()
    types = [np.asarray(t, dtype=float).ravel() for t in frm_types_to_proc]
    proc = np.ones(frm_type.size, dtype=bool)
    for idx in range(frm_type.size):
        for digit in range(1, 6):
            if digit == 5:
                d = frm_type[idx]
            else:
                d = frm_type[idx] % 10  # MATLAB mod for non-negative values
                frm_type[idx] = math.floor(frm_type[idx] / 10)
            if np.all(types[digit - 1] >= 0) and not np.any(d == types[digit - 1]):
                proc[idx] = False
                break
    return proc


def get_equal_alongtrack_spacing_idxs(along_track=None, spacing=None, gps=None):
    """Port of get_equal_alongtrack_spacing_idxs.m lines 28-67. With gps (dict with lat, lon, elev in degrees and
    m): spacing by 3-D ECEF distance from the last kept point; else by along_track distance. Returns 0-based
    indices (MATLAB returns 1-based)."""
    if gps is not None:
        lat = np.asarray(gps["lat"], dtype=float).ravel()
        if lat.size == 0:
            return np.zeros(0, dtype=int)
        x, y, z = _geodetic2ecef_rad(lat / 180 * np.pi, np.asarray(gps["lon"], dtype=float).ravel() / 180 * np.pi,
                                     np.asarray(gps["elev"], dtype=float).ravel())
        xs, ys, zs = x.tolist(), y.tolist(), z.tolist()
        keep = [0]
        cx, cy, cz = xs[0], ys[0], zs[0]
        for i in range(1, len(xs)):
            if math.sqrt(abs(xs[i] - cx) ** 2 + abs(ys[i] - cy) ** 2 + abs(zs[i] - cz) ** 2) > spacing:
                cx, cy, cz = xs[i], ys[i], zs[i]
                keep.append(i)
        return np.array(keep, dtype=int)
    at = np.asarray(along_track, dtype=float).ravel()
    if at.size == 0:
        return np.zeros(0, dtype=int)
    a = at.tolist()
    keep = [0]
    cur = a[0]
    for i in range(1, len(a)):
        if a[i] >= cur + spacing:
            cur = a[i]
            keep.append(i)
    return np.array(keep, dtype=int)


def geodetic_to_along_track(lat, lon, elev=None, spacing=None, mask=None):
    """Port of geodetic_to_along_track.m lines 33-185 (vector inputs). Returns along_track (1-D)."""
    lat = np.asarray(lat, dtype=float).ravel()
    lon = np.asarray(lon, dtype=float).ravel()
    elev = np.zeros(lat.shape) if elev is None or np.size(elev) == 0 else np.asarray(elev, dtype=float).ravel()
    mask = np.ones(lat.shape, dtype=bool) if mask is None or np.size(mask) == 0 else np.asarray(mask, dtype=bool).ravel()
    n = lat.size
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.zeros(1)
    x, y, z = _geodetic2ecef_rad(lat / 180 * np.pi, lon / 180 * np.pi, elev)
    if spacing is None:
        return np.concatenate([[0.0], np.cumsum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2))])
    ecef = np.vstack([x, y, z])
    original_idxs = np.flatnonzero(mask)
    decim = get_equal_alongtrack_spacing_idxs(
        gps={"lat": lat[mask], "lon": lon[mask], "elev": elev[mask]}, spacing=spacing / 2)
    decim = original_idxs[decim]                       # 0-based record indices
    if decim.size < 2:
        decim = np.array([0, n - 1])
    if decim.size % 2:
        decim = decim[:-1]
    D = decim.size
    along_track = np.zeros(n)
    pnt_ecef = np.zeros((3, D))
    # MATLAB loops decim_idxs_idx = 2:2:D (1-based); k below is that 1-based index
    for k in range(2, D + 1, 2):
        start = decim[k - 2]
        stop = n - 1 if k >= D - 1 else decim[k] - 1  # MATLAB decim_idxs(k+1)-1, 1-based -> 0-based decim[k]-1
        pnt_ecef[:, k - 1] = ecef[:, start:stop + 1].mean(axis=1)
    for k in range(2, D + 1, 2):
        start = 0 if k == 2 else decim[k - 1]
        stop = n - 1 if k == D else decim[k + 1]
        if D >= 4:
            if k == D:
                sp, ep = k - 2, k
            else:
                sp, ep = k, k + 2
            ref_orig = pnt_ecef[:, k - 1]
            ref_vector = pnt_ecef[:, ep - 1] - pnt_ecef[:, sp - 1]
        else:
            ref_orig = pnt_ecef[:, k - 1]
            ref_vector = ecef[:, n - 1] - ecef[:, 0]
            ref_vector = ref_vector / np.sqrt(np.dot(ref_vector, ref_vector))
        ref_vector = ref_vector / np.sqrt(np.dot(ref_vector, ref_vector))
        idxs = np.arange(start, stop + 1)
        off = ref_vector @ (ecef[:, idxs] - ref_orig[:, None])
        if start == 0:
            along_track[idxs] = off - off[0]
        else:
            along_track[idxs] = along_track[start] + off - off[0]
    return along_track


def _interp1_extrap(x, y, xq):
    """MATLAB interp1(x, y, xq, 'linear', 'extrap') for sorted unique x."""
    x, y, xq = np.asarray(x, float), np.asarray(y, float), np.asarray(xq, float)
    j = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    t = (xq - x[j]) / (x[j + 1] - x[j])
    return y[j] + t * (y[j + 1] - y[j])


def sar_coord_system(param, gps, ref, along_track, output_along_track, batch=20000):
    """Port of SAR_coord_system.m lines 56-267 for mocomp types 0-3 (type 2: a straight line fitted to the
    reference ECEF positions within +/- Lsar/2 of each output position, with MATLAB polyfit's centring and
    scaling). gps and ref: dicts of 1-D arrays (lat, lon, elev, roll, pitch, heading, surface, gps_time[, bottom]).
    Returns fcs (dict)."""
    typ = int(param["type"])
    if typ in (4, 5):
        raise NotImplementedError("SAR_coord_system mocomp types 4 and 5 (sgolayfilt trajectory)")
    if typ not in (0, 1, 2, 3):
        raise ValueError("Motion compensation type must be 0, 1, 2, or 3")
    Lsar = float(param["Lsar"])
    at = np.asarray(along_track, float).ravel()
    out = np.asarray(output_along_track, float).ravel()
    No = out.size
    rx, ry, rz = _geodetic2ecef_rad(np.asarray(ref["lat"], float).ravel() / 180 * np.pi,
                                    np.asarray(ref["lon"], float).ravel() / 180 * np.pi,
                                    np.asarray(ref["elev"], float).ravel())
    ref_ecef = np.vstack([rx, ry, rz])
    gx, gy, gz = _geodetic2ecef_rad(np.asarray(gps["lat"], float).ravel() / 180 * np.pi,
                                    np.asarray(gps["lon"], float).ravel() / 180 * np.pi,
                                    np.asarray(gps["elev"], float).ravel())
    ecef = np.vstack([gx, gy, gz])
    fcs = {"Lsar": Lsar}
    for k in ("x", "y", "z", "origin", "pos"):
        fcs[k] = np.full((3, No), np.nan)
    for k in ("roll", "pitch", "heading", "surface", "bottom", "gps_time"):
        fcs[k] = np.full((1, No), np.nan)
    if bool(param.get("sar_stop", False)):
        return fcs
    lo = np.searchsorted(at, out - Lsar / 2, side="left")      # first rline with along_track >= out - Lsar/2
    hi = np.searchsorted(at, out + Lsar / 2, side="right") - 1  # last rline with along_track <= out + Lsar/2
    nwin = hi - lo + 1
    good = nwin >= 2
    gsurf = np.asarray(gps["surface"], float).ravel()
    groll, gpitch, ghead = (np.asarray(gps[k], float).ravel() for k in ("roll", "pitch", "heading"))
    gbot = np.asarray(gps["bottom"], float).ravel() if "bottom" in gps else None
    for b0 in range(0, No, batch):
        sel = np.flatnonzero(good[b0:b0 + batch]) + b0
        if sel.size == 0:
            continue
        L = int(nwin[sel].max())
        cols = lo[sel][:, None] + np.arange(L)[None, :]       # rline indices (0-based), padded
        valid = np.arange(L)[None, :] < nwin[sel][:, None]
        cols = np.where(valid, cols, lo[sel][:, None])
        n = nwin[sel].astype(float)

        def wmean(a2):
            return np.where(valid, a2, 0.0).sum(axis=1) / n

        R = ref_ecef[:, cols]                                  # 3 x nsel x L
        origin = np.stack([wmean(R[c]) for c in range(3)])
        if typ == 2:
            # polyfit(rlines_in, ref_ecef(c, rlines_in), 1) with mu, polyval at rlines_in: fitted values at the
            # window ends, from the centred least-squares line (same model as MATLAB's QR solution)
            idx = cols.astype(float)
            ibar = wmean(idx)
            di = np.where(valid, idx - ibar[:, None], 0.0)
            sxx = (di ** 2).sum(axis=1)
            first = lo[sel].astype(float) - ibar
            last = hi[sel].astype(float) - ibar
            fit_first = np.empty((3, sel.size))
            fit_last = np.empty((3, sel.size))
            for c in range(3):
                ybar = wmean(R[c])
                slope = (di * np.where(valid, R[c] - ybar[:, None], 0.0)).sum(axis=1) / sxx
                fit_first[c] = ybar + slope * first
                fit_last[c] = ybar + slope * last
        elif typ == 3:
            raise NotImplementedError("SAR_coord_system mocomp type 3")
        else:
            fit_first = ref_ecef[:, lo[sel]]
            fit_last = ref_ecef[:, hi[sel]]
        fx = fit_last - fit_first
        fx = fx / np.sqrt((fx * fx).sum(axis=0))
        phi, lam, h = _ecef2geodetic_rad(fit_first[0], fit_first[1], fit_first[2])
        ux, uy, uz = _geodetic2ecef_rad(phi, lam, h + 1)
        up = np.vstack([ux - fit_first[0], uy - fit_first[1], uz - fit_first[2]])
        up = up / np.sqrt((up * up).sum(axis=0))
        fz = up - fx * (up * fx).sum(axis=0)
        fz = fz / np.sqrt((fz * fz).sum(axis=0))
        fy = np.cross(fz.T, fx.T).T
        fcs["x"][:, sel], fcs["y"][:, sel], fcs["z"][:, sel] = fx, fy, fz
        fcs["origin"][:, sel] = origin
        G = ecef[:, cols]
        dv = np.stack([wmean(G[c]) for c in range(3)]) - origin
        M = np.stack([fx.T, fy.T, fz.T], axis=2)               # nsel x 3 x 3, columns x, y, z
        fcs["pos"][:, sel] = np.linalg.solve(M, dv.T[:, :, None])[:, :, 0].T
        fcs["surface"][0, sel] = wmean(gsurf[cols])
        fcs["bottom"][0, sel] = wmean(gbot[cols]) if gbot is not None else np.nan
        fcs["roll"][0, sel] = wmean(groll[cols])
        fcs["pitch"][0, sel] = wmean(gpitch[cols])
        fcs["heading"][0, sel] = wmean(ghead[cols])
    # GPS time of each output position (lines 184-191)
    _, uidx = np.unique(at, return_index=True)
    ggps = np.asarray(gps["gps_time"], float).ravel()
    if uidx.size == 0:
        fcs["gps_time"] = np.zeros((1, 0))
    elif uidx.size == 1:
        fcs["gps_time"] = ggps[uidx].reshape(1, -1)
    else:
        fcs["gps_time"] = _interp1_extrap(at[uidx], ggps[uidx], out).reshape(1, -1)
    # Fill output positions without at least two inputs (lines 197-265)
    good_rline = good.copy()
    vec = ("x", "y", "z", "origin", "pos")
    sca = ("roll", "pitch", "heading", "surface", "bottom")
    bad = np.flatnonzero(~good_rline)
    i = int(bad[0]) if bad.size else None
    while i is not None:
        nxt = np.flatnonzero(good_rline[i:])
        if i == 0:
            if nxt.size == 0:
                raise RuntimeError("Data gap extends across entire chunk. Consider breaking segment into two at this "
                                   "gap or increasing the chunk size.")
            r = i + int(nxt[0])
            rng = np.arange(i, r)
            for k in vec + sca:
                fcs[k][:, rng] = fcs[k][:, [r]]
        else:
            r0 = i - 1
            if nxt.size == 0:
                rng = np.arange(i, No)
                for k in vec + sca:
                    fcs[k][:, rng] = fcs[k][:, [r0]]
                break
            r = i + int(nxt[0])
            rng = np.arange(r0 + 1, r)
            t = (out[rng] - out[r0]) / (out[r] - out[r0])      # MATLAB interp1 linear between two points
            for k in vec + sca:
                fcs[k][:, rng] = fcs[k][:, [r0]] + t[None, :] * (fcs[k][:, [r]] - fcs[k][:, [r0]])
        start = int(rng[-1]) + 1
        rest = np.flatnonzero(~good_rline[start:])
        i = start + int(rest[0]) if rest.size else None
    return fcs


def sar_coord_task(param):
    """Port of sar_coord_task.m lines 19-328 (presums 1): returns the dict OPR saves as sar_coord.mat, plus
    'ref' (the decimated reference trajectory) and 'records_surface' for checking. param: sheet + gRadar fields
    with sar_defaults applied."""
    q = param["sar"]
    if int(_s(q["presums"])) > 1:
        raise NotImplementedError("sar.presums > 1 (sar_coord_task.m lines 33-42)")
    frames = frames_load(param)
    proc_mode = np.asarray(frames["proc_mode"], float).ravel()
    skip_mask = opr_proc_frame(proc_mode, [mat(2.0), mat(-1.0), mat(-1.0), mat(-1.0), mat(-1.0)])
    stop_mask = opr_proc_frame(proc_mode, [mat(1.0), mat(-1.0), mat(-1.0), mat(-1.0), mat(-1.0)])
    records, _ = records_load(param)
    gps_time = np.asarray(records["gps_time"], float).ravel()
    # Surface (lines 45-54): the whole segment's layer, interp1 (linear, NaN outside), then interp_finite
    nfr = np.asarray(frames["frame_idxs"]).size
    sl = q["surf_layer"]
    if str(sl.get("source", "")).lower() != "layerdata":
        raise NotImplementedError(f"surface layer source {sl.get('source')}")
    g, tw = load_layer(param, range(1, nfr + 1), sl.get("name", "surface"), sl.get("layerdata_source", "layer") or "layer")
    g, tw = np.asarray(g, float).ravel(), np.asarray(tw, float).ravel()
    if g.size == 0:
        surface = np.zeros(gps_time.shape)
    elif g.size == 1:
        surface = np.full(gps_time.shape, tw[0])
    else:
        surface = interp_finite(np.interp(gps_time, g, tw, left=np.nan, right=np.nan), 0)
    records["surface"] = np.asarray(surface, float).reshape(1, -1)
    # Waveforms and Lsar (lines 62-79)
    p_w = dict(param)
    p_w["load"] = {"imgs": q["imgs"]}
    wfs, _ = data_load_wfs(p_w, records)
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    fc = float(_s(wfs[0]["fc"]))
    Lsar = C_LIGHT / fc * (float(_s(q["Lsar"]["agl"])) + float(_s(q["Lsar"]["thick"])) / math.sqrt(ER_ICE)) \
        / (2 * float(_s(q["sigma_x"])))
    # Reference trajectory (lines 81-85)
    tp = {"gps_source": records["gps_source"], "season_name": param["season_name"], "radar_name": param["radar_name"],
          "rx_path": mat(0.0), "tx_weights": np.zeros((0, 0)), "lever_arm_fh": param["radar"]["lever_arm_fh"]}
    ref = trajectory_with_leverarm(records, tp)
    rlat, rlon, relev = (np.asarray(ref[k], float).ravel() for k in ("lat", "lon", "elev"))
    # Along-track axis (lines 93-146), frame_idxs 1-based
    fi = np.asarray(frames["frame_idxs"], float).ravel().astype(int)
    Nx = int(_s(frames["Nx"]))
    along_track = np.zeros(Nx)
    frm_start = 1
    while frm_start <= fi.size:
        if frm_start == 1:
            rec_start = fi[frm_start - 1]
            mask = []
        else:
            rec_start = fi[frm_start - 1] - 1
            mask = [False]
        frm_stop = frm_start
        for frm_stop in range(frm_start, fi.size + 1):
            frs = fi[frm_stop - 1]
            fre = Nx if frm_stop == fi.size else fi[frm_stop] - 1
            if skip_mask[frm_stop - 1]:
                mask += [False] * (fre - frs + 1)
            elif stop_mask[frm_stop - 1]:
                if frm_stop > frm_start:
                    frm_stop -= 1
                else:
                    mask += [True] * (fre - frs + 1)
                break
            else:
                mask += [True] * (fre - frs + 1)
        rec_stop = Nx if frm_stop == fi.size else fi[frm_stop] - 1
        sl_ = slice(rec_start - 1, rec_stop)
        if stop_mask[frm_stop - 1]:
            new_at = geodetic_to_along_track(rlat[sl_], rlon[sl_], relev[sl_], 5)
        else:
            new_at = geodetic_to_along_track(rlat[sl_], rlon[sl_], relev[sl_], Lsar, np.array(mask, dtype=bool))
        if frm_start == 1:
            along_track[rec_start - 1:rec_stop] = new_at
        else:
            along_track[rec_start:rec_stop] = along_track[rec_start - 1] + new_at[1:]
        frm_start = frm_stop + 1
    sigma_x = float(_s(q["sigma_x"]))
    output_along_track = colon(along_track[0], sigma_x, along_track[-1]).ravel()  # MATLAB a:d:b
    # Surface fit (lines 151-174)
    surf_idxs = get_equal_alongtrack_spacing_idxs(along_track, sigma_x)
    if surf_idxs[-1] != along_track.size - 1:
        if along_track[-1] == along_track[surf_idxs[-1]]:
            surf_idxs[-1] = along_track.size - 1
        else:
            surf_idxs = np.append(surf_idxs, along_track.size - 1)
    frame_length = int(_mround(float(_s(q["surf_filt_dist"])) / np.median(np.diff(along_track[surf_idxs])) / 2)) * 2 + 1
    rs = np.asarray(records["surface"], float).ravel()[surf_idxs]
    ns = surf_idxs.size
    if ns < frame_length:
        if ns % 2 == 0:
            surf = sgolayfilt(rs, min(3, ns - 2), ns - 1)
        else:
            surf = sgolayfilt(rs, min(3, ns - 1), ns)
    else:
        surf = sgolayfilt(rs, 3, frame_length)
    # Decimate the reference to sigma_x (lines 182-204)
    keep = [0]
    cur = 0.0
    a = along_track.tolist()
    for i in range(len(a)):
        if cur + sigma_x < a[i]:
            cur = a[i]
            keep.append(i)
    keep = np.array(sorted(set(keep)), dtype=int)
    along_track_dec = along_track[keep]
    refd = {}
    for k in ("gps_time", "lat", "lon", "elev", "roll", "pitch", "heading", "surface"):
        refd[k] = np.asarray(ref[k], float).ravel()[keep]
    if "bottom" in ref:
        refd["bottom"] = np.asarray(ref["bottom"], float).ravel()[keep]
    # SAR coordinate system per group of frames (lines 209-294)
    scp = {"type": float(_s(q["mocomp"]["type"]))}
    frm = 1
    at_start = 1          # 1-based
    out_start = 1         # 1-based
    fcs = None
    while frm <= fi.size:
        start_frm = frm
        if not stop_mask[frm - 1]:
            while frm + 1 <= fi.size and not stop_mask[frm]:
                frm += 1
        if frm == fi.size:
            at_stop = along_track.size
            out_stop = output_along_track.size
        else:
            at_stop = fi[frm]                                 # frames.frame_idxs(frm+1), 1-based
            out_stop = int(np.flatnonzero(output_along_track < along_track[at_stop - 1])[-1]) + 1
        if stop_mask[frm - 1]:
            scp["Lsar"], scp["sar_stop"] = min(5, Lsar), True
        else:
            scp["Lsar"], scp["sar_stop"] = Lsar, False
        dec = (keep + 1 >= at_start) & (keep + 1 <= at_stop)
        tmp = {k: v[dec] for k, v in refd.items()}
        new = sar_coord_system(scp, tmp, tmp, along_track_dec[dec], output_along_track[out_start - 1:out_stop])
        if fcs is None:
            fcs = new
        else:
            for k in ("x", "y", "z", "origin", "pos", "roll", "pitch", "heading", "surface", "bottom", "gps_time"):
                fcs[k] = np.concatenate([fcs[k], new[k]], axis=1)
        frm += 1
        at_start = at_stop + 1
        out_start = out_stop + 1
    sar = {"file_version": "1L" if False else "2", "file_type": "sar_coord", "Lsar": mat(Lsar),
           "gps_source": records["gps_source"],
           "gps_time_offset": records["param_records"]["records"]["gps"]["time_offset"],
           "type": q["mocomp"]["type"], "sigma_x": q["sigma_x"], "presums": q["presums"],
           "along_track": along_track.reshape(1, -1), "surf_pp": spline_pp(along_track[surf_idxs], surf),
           "origin": fcs["origin"], "x": fcs["x"], "z": fcs["z"], "roll": fcs["roll"], "pitch": fcs["pitch"],
           "heading": fcs["heading"], "gps_time": fcs["gps_time"]}
    if bool(_s(param.get("opr_file_lock", mat(0.0)))):
        sar["file_version"] = "2L"
    return sar, refd, output_along_track
