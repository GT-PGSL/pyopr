"""qlook single records: port of OPR's qlook driver, qlook_task, data_merge_combine, qlook_combine_task and img_combine.

Port of (OPR commit cae962a):
- opr/matlab/processing/qlook.m, lines 50-56 and 60-186 (defaults), 186-190 (records, waveforms) and 268-327 (blocks)
- opr/matlab/processing/qlook_task.m, lines 104-521 (non-spliced segments, no nan_dec)
- opr/matlab/processing/data_merge_combine.m, lines 11-65 (with motion compensation, lines 20-38)
- opr/matlab/processing/qlook_combine_task.m, lines 1-375 (surf.en false)
- opr/matlab/processing/img_combine.m, lines 87-260 and img_combine_input_check.m
- opr/matlab/processing/data_resample.m, data_trim.m (identity for resample [1 1;1 1], trim [0 0])
- opr/matlab/utility/fir_dec.m, lines 64-153 (general branch); utility/nanmean.m; utility/merge_structs.m;
  utility/interp1_gps_time.m; utility/interp_finite.m (vector, default arguments)
- opr/matlab/opr_support/opr_filename_out.m; @layerdata (load, gps_time, get_layer) and opsLoadLayers.m
  lines 487-540 for source 'layerData' (current layer file format, read only)

Files are written with pyopr.matwrite in OPR's layout (decision 2026-11-05). Branches not ported raise
NotImplementedError (deramp radars, spliced segments, nan_dec, surface tracking,
resampling or trimming other than the defaults, old layer files).

Index notes: records are MATLAB 1-based numbers; `data{img}` arrays keep MATLAB's (Nt, Nx, Nc) order.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import math
import os

import numpy as np

from . import fft as pfft
from . import matfile
from .data_load import data_load
from .mfuncs import hanning, rowsum
from .mvalue import StructArray, empty, mat
from .pulse_compress import data_pulse_compress
from .records import frames_load, opr_output_dir, records_load
from .trajectory import WGS84_A
from .wfs import data_load_wfs

C_LIGHT = 2.997924580003452e+08  # physical_constants.m line 33 (OPR's value of c)


def _mround(x):
    """MATLAB round for arrays: halves away from zero (numpy rounds halves to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _times_single(data, phase):
    """MATLAB single .* double: the double operand is converted to single first."""
    if data.dtype == np.complex64:
        return data * phase.astype(np.complex64)
    return data * phase


# physical_constants.m lines 49-53: WGS84.ellipsoid = [semimajor eccentricity] (old Mapping Toolbox syntax)
WGS84_ECC = 0.0818191908426215


def _s(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


def _isempty(v):
    if v is None:
        return True
    if isinstance(v, (str, list)):
        return len(v) == 0
    if isinstance(v, np.ndarray):
        return v.size == 0
    return False


# ---------------------------------------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------------------------------------
def merge_structs(S_in, S_over):
    """Port of merge_structs.m (truncate_flag true) for dicts and StructArrays."""
    if _isempty(S_over) and not isinstance(S_over, dict):
        return S_in
    if isinstance(S_over, dict) and not isinstance(S_over, StructArray):
        S_over_l, single = [S_over], True
    elif isinstance(S_over, StructArray):
        S_over_l, single = list(S_over), False
    else:
        return S_over
    if isinstance(S_in, dict):
        S_in_l = [S_in]
    elif isinstance(S_in, StructArray):
        S_in_l = list(S_in)
    else:
        return S_over
    if len(S_in_l) == 0:
        return S_over
    out = [copy.copy(e) for e in S_in_l[:len(S_over_l)]]
    for i, ov in enumerate(S_over_l):
        if i >= len(out):
            out.append(copy.copy(ov))
            continue
        for k, v in ov.items():
            if isinstance(v, dict) and k in out[i]:
                out[i][k] = merge_structs(out[i][k], v)
            else:
                out[i][k] = v
    if single and len(out) == 1:
        return out[0]
    return StructArray(out)


def fir_dec(data, Bfilter, dec_factor=1, start_idx=1, Nidxs=None, renormalize_en=True):
    """Port of fir_dec.m lines 64-153 (general branch, no phase weights). data: rows x columns; filters
    along columns (MATLAB dim 2). start_idx is MATLAB 1-based."""
    data = np.asarray(data)
    B = np.asarray(Bfilter, dtype=float).reshape(1, -1)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data.T
    Nidxs_max = math.ceil((data.shape[1] - start_idx + 1) / dec_factor)
    if Nidxs is None or Nidxs > Nidxs_max:
        Nidxs = Nidxs_max
    order = B.shape[1] - 1
    if order % 2:
        raise ValueError("Only even filter orders allowed (Bfilter should be odd length)")
    out = np.zeros((data.shape[0], Nidxs), dtype=data.dtype)
    for k in range(Nidxs):  # MATLAB out_idx = k+1
        c = start_idx + k * dec_factor
        i0, i1 = c - order // 2, c + order // 2
        f0, f1 = 1, B.shape[1]
        renorm = False
        if i0 < 1:
            f0, i0, renorm = 2 - i0, 1, True
        if i1 > data.shape[1]:
            f1, i1, renorm = B.shape[1] - (i1 - data.shape[1]), data.shape[1], True
        w = B[:, f0 - 1:f1]
        seg = data[:, i0 - 1:i1]
        if data.dtype in (np.float32, np.complex64):
            v = np.sum(seg * w.astype(np.float32), axis=1)  # MATLAB single .* double in single
        elif data.shape[0] == 1 and data.dtype == np.float64:
            v = np.array([rowsum(seg[0] * w[0])])  # MATLAB's summation order for a real double row
        else:
            v = np.sum(seg * w, axis=1)
        if renorm and renormalize_en:
            v = v * (rowsum(B) / rowsum(w))  # sum(Bfilter(1,:)) / sum(Bfilter(1,filter_rng(1):filter_rng(2)))
        out[:, k] = v
    return out


def nanmean3(A):
    """Port of OPR's nanmean.m along dimension 3: sum of non-NaN values over their count."""
    nan_mask = np.isnan(A)
    n = np.sum(~nan_mask, axis=2).astype(float)
    n[n == 0] = np.nan
    A = np.where(nan_mask, 0, A)
    s = A[:, :, 0].copy()
    for k in range(1, A.shape[2]):  # sequential sum over dim 3, in the data's precision
        s = s + A[:, :, k]
    return s / n.astype(s.real.dtype)


def opr_filename_out(param, fn, tmp_dir="", generic_data_flag=False):
    """Port of opr_filename_out.m (param holds out_path)."""
    tmp_dir = f"CSARP_{tmp_dir}" if tmp_dir else ""
    output_dir, _, _ = opr_output_dir(param["radar_name"])
    base = [param["out_path"], output_dir, param["season_name"]]
    if not fn:
        parts = base + ([tmp_dir] if tmp_dir else []) + ([] if generic_data_flag else [param["day_seg"]])
    elif fn.startswith(os.sep):
        parts = [fn] + ([tmp_dir] if tmp_dir else []) + ([] if generic_data_flag else [param["day_seg"]])
    else:
        d, n = os.path.split(fn)
        fn2 = os.path.join(d, f"CSARP_{n}") if d else f"CSARP_{n}"
        parts = base + ([tmp_dir] if tmp_dir else []) + [fn2] + ([] if generic_data_flag else [param["day_seg"]])
    return os.path.join(*parts)


def interp_finite(vals, default_val=None):
    """Port of interp_finite.m for a vector with the default arguments (linear interpolation between finite
    values, ends held at the nearest finite value)."""
    v = np.asarray(vals, dtype=float).ravel().copy()
    good = np.isfinite(v)
    idx = np.flatnonzero(good)
    if idx.size == 0:
        if default_val is None:
            raise ValueError("No valid samples and no default_val was given.")
        v[:] = default_val
    elif idx.size == 1:
        v[:] = v[idx[0]]
    else:
        v[:idx[0]] = v[idx[0]]
        v[idx[-1]:] = v[idx[-1]]
        good[:idx[0]] = True
        good[idx[-1]:] = True
        bad = np.flatnonzero(~good)
        if bad.size:
            gi = np.flatnonzero(good)
            v[bad] = np.interp(bad + 1.0, gi + 1.0, v[gi])  # MATLAB interp1(find(good), vals(good), find(~good))
    return v.reshape(np.asarray(vals).shape)


def _interp1_linear_extrap(x, y, xq):
    """MATLAB interp1(x, y, xq, 'linear', 'extrap') for increasing x."""
    x, y, xq = (np.asarray(a, dtype=float).ravel() for a in (x, y, xq))
    k = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    t = (xq - x[k]) / (x[k + 1] - x[k])
    return y[k] + t * (y[k + 1] - y[k])


def interp1_gps_time(xi, yi, xq):
    """Port of interp1_gps_time.m (linear interpolation within gap-free segments, extrapolation outside)."""
    xi, yi = np.asarray(xi, dtype=float).ravel(), np.asarray(yi, dtype=float).ravel()
    xq0 = np.asarray(xq, dtype=float)
    xq = xq0.ravel()
    step = np.median(np.diff(xi))
    thr = max(60, 100 * step)
    gaps = list(np.flatnonzero(np.abs(np.diff(xi)) > thr) + 1) + [len(xi)]  # MATLAB gap_idxs (1-based ends)
    assign = np.full(xq.shape, np.nan)
    cur = 1
    starts, stops = [], []
    for g_i, g in enumerate(gaps):
        starts.append(xi[cur - 1])
        stops.append(xi[g - 1])
        assign[(xq >= starts[-1]) & (xq <= stops[-1])] = g_i
        cur = g + 1
    for q in np.flatnonzero(~np.isfinite(assign)):
        ds = np.abs(xq[q] - np.array(starts))
        de = np.abs(xq[q] - np.array(stops))
        assign[q] = np.argmin(ds) if ds.min() < de.min() else np.argmin(de)
    yq = np.zeros(xq.shape)
    cur = 1
    for g_i, g in enumerate(gaps):
        m = assign == g_i
        if cur == g:
            yq[m] = yi[cur - 1]
        elif np.any(m):
            yq[m] = _interp1_linear_extrap(xi[cur - 1:g], yi[cur - 1:g], xq[m])
        cur = g + 1
    return yq.reshape(xq0.shape)


# ---------------------------------------------------------------------------------------------------------
# Surface layer (opsLoadLayers, layerdata source)
# ---------------------------------------------------------------------------------------------------------
def load_layer(param, frms, layer_name="surface", layerdata_source="layer"):
    """gps_time and twtt of a layer for frames frms from OPR layer files (opsLoadLayers.m lines 487-540,
    @layerdata/get_layer and gps_time). Missing frame files give no records (OPR creates empty files)."""
    d = opr_filename_out(param, layerdata_source, "")
    org_fn = os.path.join(d, f"layer_{param['day_seg']}.mat")
    gps, twtt = [], []
    if not os.path.exists(org_fn):
        return np.zeros(0), np.zeros(0)
    org = matfile.loadmat(org_fn)
    names = [str(x) for x in np.asarray(org["lyr_name"], dtype=object).ravel()]
    ids = np.asarray(org["lyr_id"], dtype=float).ravel()
    match = [i for i, n in enumerate(names) if n.lower() == layer_name.lower()]
    lid = ids[match[0]] if match else None
    for frm in frms:
        fn = os.path.join(d, f"Data_{param['day_seg']}_{frm:03d}.mat")
        if not os.path.exists(fn):
            continue
        lay = matfile.loadmat(fn)
        if "file_version" not in lay:
            raise NotImplementedError("old layer file format (layerdata.fix)")
        g = np.asarray(lay["gps_time"], dtype=float).ravel()
        lay_ids = np.asarray(lay["id"], dtype=float).ravel()
        tw = np.asarray(lay["twtt"], dtype=float)
        if tw.shape[0] == g.size and tw.shape[1] != g.size:
            tw = tw.T
        gps.append(g)
        k = np.flatnonzero(lay_ids == lid) if lid is not None else np.zeros(0, dtype=int)
        twtt.append(np.full(g.size, np.nan) if k.size == 0 else tw[k[0], :])
    if not gps:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(gps), np.concatenate(twtt)


# ---------------------------------------------------------------------------------------------------------
# data_merge_combine
# ---------------------------------------------------------------------------------------------------------
def _geodetic2ecef_rad(phi, lam, h, a=WGS84_A, e=WGS84_ECC):
    e2 = e ** 2
    s = np.sin(phi)
    N = a / np.sqrt(1 - e2 * s ** 2)
    return (N + h) * np.cos(phi) * np.cos(lam), (N + h) * np.cos(phi) * np.sin(lam), (N * (1 - e2) + h) * s


def _ecef2geodetic_rad(x, y, z, a=WGS84_A, e=WGS84_ECC):
    """Old-syntax ecef2geodetic(x, y, z, [a e]) (radians); Bowring's method as the spheroid syntax."""
    e2 = e ** 2
    f = 1 - math.sqrt(1 - e2)
    b = (1 - f) * a
    ep2 = e2 / (1 - e2)
    rho = np.hypot(x, y)
    beta = np.arctan2(z, (1 - f) * rho)
    phi = np.arctan2(z + b * ep2 * np.sin(beta) ** 3, rho - a * e2 * np.cos(beta) ** 3)
    beta_new = np.arctan2((1 - f) * np.sin(phi), np.cos(phi))
    count = 0
    while np.any(beta != beta_new) and count < 5:
        beta = beta_new
        phi = np.arctan2(z + b * ep2 * np.sin(beta) ** 3, rho - a * e2 * np.cos(beta) ** 3)
        beta_new = np.arctan2((1 - f) * np.sin(phi), np.cos(phi))
        count += 1
    sphi = np.sin(phi)
    N = a / np.sqrt(1 - e2 * sphi ** 2)
    h = rho * np.cos(phi) + (z + e2 * N * sphi) * sphi - N
    return phi, np.arctan2(y, x), h


def data_merge_combine(param, hdr, data):
    """Port of data_merge_combine.m lines 11-65, OPR commit cae962a. Motion compensation (lines 20-38): each
    receiver's phase centre is moved to the reference trajectory's elevation by a delay applied in the frequency
    domain (fast-time FFT, exp(j 2 pi f dt), inverse FFT), NaN samples kept as NaN."""
    if bool(_s(param["load"]["motion_comp"])):
        for i, img in enumerate(_imgs(param)):
            if not np.all(np.asarray(hdr["bad_rec"][i])):
                nanmask = np.isnan(data[i])
                d = np.where(nanmask, 0, data[i]).astype(data[i].dtype)
                d = pfft.fft(d, axis=0)
                f = np.asarray(hdr["freq"][i], dtype=float).reshape(-1, 1)
                ref_elev = np.asarray(hdr["ref"]["elev"], dtype=float).reshape(1, -1)
                for k in range(img.shape[0]):  # MATLAB wf_adc = k+1
                    dtime = (np.asarray(hdr["records"][i, k]["elev"], dtype=float).reshape(1, -1) - ref_elev) / (C_LIGHT / 2)
                    d[:, :, k] = _times_single(d[:, :, k], np.exp(1j * 2 * np.pi * f * dtime))
                d = pfft.ifft(d, axis=0).astype(data[i].dtype)
                d[nanmask] = np.nan
                data[i] = d
    if bool(_s(param["load"]["combine_rx"])):
        recs = hdr["records"]  # object array (n_img, n_wf_adc)
        for i, img in enumerate(_imgs(param)):
            n = img.shape[0]
            X = np.zeros((n, recs[i, 0]["lat"].size))
            Y, Z = X.copy(), X.copy()
            for k in range(n):
                r = recs[i, k]
                X[k], Y[k], Z[k] = _geodetic2ecef_rad(np.asarray(r["lat"]).ravel() * np.pi / 180,
                                                      np.asarray(r["lon"]).ravel() * np.pi / 180,
                                                      np.asarray(r["elev"]).ravel())
            lat, lon, elev = _ecef2geodetic_rad(X.mean(axis=0), Y.mean(axis=0), Z.mean(axis=0))
            r0 = dict(recs[i, 0])
            r0["lat"] = (lat * 180 / np.pi).reshape(1, -1)
            r0["lon"] = (lon * 180 / np.pi).reshape(1, -1)
            r0["elev"] = elev.reshape(1, -1)
            recs[i, 0] = r0
        hdr["records"] = recs[:, 0:1]
        for i in range(len(data)):
            data[i] = nanmean3(data[i])  # MATLAB nanmean(data{img},3): Nt x Nx
    return hdr, data


def _imgs(param):
    return [np.asarray(x, dtype=float) for x in np.asarray(param["load"]["imgs"], dtype=object).ravel(order="F")]


# ---------------------------------------------------------------------------------------------------------
# qlook defaults and driver
# ---------------------------------------------------------------------------------------------------------
def _img_list(v):
    """The images of param.(mode).imgs as a Python list: a cell array (object array) in MATLAB order, or a list (the
    array step's multilook form, a list of lists)."""
    if isinstance(v, (list, tuple)):
        return list(v)
    return list(np.asarray(v, dtype=object).ravel(order="F"))


def _first_wf_adc(img):
    """wf-adc list of one image: imgs{i} or, when it is a cell (array mode), imgs{i}{1}."""
    if isinstance(img, (list, tuple)):
        return np.asarray(img[0], dtype=float)
    if isinstance(img, np.ndarray) and img.dtype == object:
        return np.asarray(img.ravel(order="F")[0], dtype=float)
    return np.asarray(img, dtype=float)


def img_combine_input_check(param, mode="qlook"):
    """Port of img_combine_input_check.m (pulsed radars)."""
    q = param[mode]
    q.setdefault("img_comb_weights", empty())
    if _isempty(q.get("img_comb_weights")):
        q["img_comb_weights"] = empty()
    if _isempty(q.get("img_comb_mult")):
        q["img_comb_mult"] = mat(np.inf)
    if _isempty(q.get("img_comb_bins")):
        q["img_comb_bins"] = mat(0.0)
    if _isempty(q.get("img_comb_weights_mode")):
        q["img_comb_weights_mode"] = ""
    if _isempty(q.get("img_comb_trim")):
        imgs = _img_list(q["imgs"])
        wf_first = int(_first_wf_adc(imgs[0])[0, 0])        # imgs{1}{1} when imgs{1} is a cell (array mode)
        wf_last = wf_first if _isempty(q["img_comb"]) else int(_first_wf_adc(imgs[-1])[0, 0])
        w = param["radar"]["wfs"]
        q["img_comb_trim"] = mat([_s(w[wf_first - 1]["Tpd"]) / 2, -_s(w[wf_last - 1]["Tpd"]) / 2, 0, np.inf])
    if _isempty(q.get("img_comb_layer_params")):
        q["img_comb_layer_params"] = empty()
    return param


def qlook_defaults(param):
    """qlook.m lines 50-56 (records.gps.en) and 60-186: defaults of param.qlook (pulsed radars).
    frames_param_cmd_frms (line 48) is not ported: frames are passed explicitly."""
    rec = param["records"]
    if _isempty(rec.get("gps")) and not isinstance(rec.get("gps"), dict):
        rec["gps"] = {}
    if _isempty(rec["gps"].get("en")):
        rec["gps"]["en"] = np.array([[True]])
    q = param["qlook"]
    if _isempty(q.get("bit_mask")):
        q["bit_mask"] = mat(1 + 4)
    if _isempty(q.get("block_size")):
        raise ValueError("param.qlook.block_size must be specified.")
    if _isempty(q.get("dec")):
        q["dec"] = mat(1.0)
    if _isempty(q.get("B_filter")):
        if _s(q["dec"]) == 1:
            q["B_filter"] = mat(1.0)
        else:  # qlook.m line 80; OPR's utility/hanning.m equals MATLAB's symmetric hanning (mfuncs.hanning)
            q["B_filter"] = hanning(2 * int(_s(q["dec"])) + 1)
    q["B_filter"] = np.asarray(q["B_filter"], dtype=float).reshape(1, -1)
    if abs(np.sum(q["B_filter"]) - 1) > 1e4 * np.finfo(float).eps:
        q["B_filter"] = q["B_filter"] / np.sum(q["B_filter"])
    if _isempty(q.get("frm_types")):
        ft = np.empty((1, 5), dtype=object)
        for i in range(5):
            ft[0, i] = mat(-1.0)
        q["frm_types"] = ft
    if _isempty(q.get("img_comb")):
        q["img_comb"] = empty()
    param = img_combine_input_check(param, "qlook")
    if _isempty(q.get("inc_dec")):
        q["inc_dec"] = mat(1.0)
    if _isempty(q.get("inc_B_filter")):
        if _s(q["inc_dec"]) in (0, 1):
            q["inc_B_filter"] = mat(1.0)
        else:  # qlook.m line 121
            q["inc_B_filter"] = hanning(2 * int(_s(q["inc_dec"])) + 1)
    q["inc_B_filter"] = np.asarray(q["inc_B_filter"], dtype=float).reshape(1, -1)
    if abs(np.sum(q["inc_B_filter"]) - 1) > 1e4 * np.finfo(float).eps:
        q["inc_B_filter"] = q["inc_B_filter"] / np.sum(q["inc_B_filter"])
    if _isempty(q.get("motion_comp")):
        q["motion_comp"] = np.array([[False]])
    if _isempty(q.get("out_path")):
        q["out_path"] = "qlook"
    if _isempty(q.get("nan_dec")):
        q["nan_dec"] = np.array([[False]])
    if _isempty(q.get("nan_dec_normalize_threshold")):
        q["nan_dec_normalize_threshold"] = mat(2.0)
    if _isempty(q.get("presums")):
        q["presums"] = mat(1.0)
    if _isempty(q.get("radiometric_corr_dB")):
        q["radiometric_corr_dB"] = mat(np.nan)
    if _isempty(q.get("resample")):
        q["resample"] = mat([[1, 1], [1, 1]])
    if _isempty(q.get("surf")):
        q["surf"] = {"en": np.array([[False]])}
    if _isempty(q.get("surf_layer")):
        q["surf_layer"] = {"name": "surface", "source": "layerData"}
    q["surf_layer"]["existence_check"] = np.array([[False]])
    if _isempty(q.get("trim")):
        q["trim"] = mat([0, 0])
    return param


def frame_blocks(frames, n_records, frm, block_size):
    """qlook.m lines 280-312: [first, last] record (1-based) of each block of frame frm."""
    fi = np.asarray(frames["frame_idxs"], dtype=float).ravel().astype(int)
    if frm < len(fi):
        recs = np.arange(fi[frm - 1], fi[frm])  # MATLAB frame_idxs(frm):frame_idxs(frm+1)-1
    else:
        recs = np.arange(fi[frm - 1], n_records + 1)
    starts = list(range(1, int(math.ceil(len(recs) - 0.5 * block_size)) + 1, block_size))
    starts = [s for s in starts if s <= len(recs) - 0.5 * block_size]  # MATLAB 1:block_size:length(recs)-0.5*block_size
    if not starts:
        starts = [1]
    out = []
    for b, s in enumerate(starts):
        e = starts[b + 1] - 1 if b + 1 < len(starts) else len(recs)
        out.append((int(recs[s - 1]), int(recs[e - 1])))
    return out


def qlook_block_indices(param):
    """Port of qlook_task.m lines 104-157: records to load around one block so that the filters have full
    support, and the output record numbers. Sets param.load.recs to the records loaded and returns
    (records, idx) with idx holding MATLAB's task_recs, load_recs_ps, output_recs_ps, start_buffer_ps,
    stop_buffer_ps, input_recs_ps, output_coh_recs_ps (1-based record numbers, presummed counts)."""
    q = param["qlook"]
    task_recs = [int(x) for x in np.asarray(param["load"]["recs"], dtype=float).ravel()]
    presums = int(_s(q["presums"]))
    dec_q, inc_dec = int(_s(q["dec"])), int(_s(q["inc_dec"]))
    load_recs_ps = [math.floor((task_recs[0] - 1) / presums) + 1, math.floor(task_recs[1] / presums)]
    dec = dec_q * max(1, inc_dec)
    output_recs_ps = [r for r in range(1, load_recs_ps[1] + 1, dec) if r >= load_recs_ps[0]]
    if len(output_recs_ps) < 2:
        output_recs_ps = load_recs_ps
    B, incB = np.asarray(q["B_filter"]).ravel(), np.asarray(q["inc_B_filter"]).ravel()
    start_buffer = (len(incB) - 1) / 2 * dec_q + (len(B) - 1) / 2
    stop_buffer = start_buffer
    start_buffer = start_buffer - max(0, (1 - (output_recs_ps[0] - start_buffer)))
    input_recs_ps = [output_recs_ps[0] - start_buffer, output_recs_ps[-1] + stop_buffer]
    param["load"]["recs"] = mat([presums * (input_recs_ps[0] - 1) + 1, presums * (input_recs_ps[1] - 1) + 1])
    records, _ = records_load(param, np.asarray(param["load"]["recs"]).ravel())
    n_loaded = records["gps_time"].size
    stop_buffer = stop_buffer + math.floor(n_loaded / presums) - (input_recs_ps[1] - input_recs_ps[0] + 1)
    input_recs_ps[1] = output_recs_ps[-1] + stop_buffer
    r1 = _s(param["load"]["recs"])
    param["load"]["recs"] = mat([r1, r1 + n_loaded - 1])
    output_coh_recs_ps = [r for r in range(1, int(input_recs_ps[1]) + 1, dec_q) if r >= input_recs_ps[0]]
    idx = {"task_recs": task_recs, "load_recs_ps": load_recs_ps, "output_recs_ps": output_recs_ps,
           "start_buffer_ps": start_buffer, "stop_buffer_ps": stop_buffer, "input_recs_ps": input_recs_ps,
           "output_coh_recs_ps": output_coh_recs_ps}
    return records, idx


def qlook_coherent(param, hdr, data, idx):
    """Port of qlook_task.m lines 309-402: coherent along-track filter and decimation (fir_dec with
    qlook.B_filter, factor qlook.dec) of GPS time, surface, data and positions. Returns hdr, data, rline0,
    Nidxs (rline0 1-based, as in MATLAB)."""
    q = param["qlook"]
    B = np.asarray(q["B_filter"]).ravel()
    dec_q = int(_s(q["dec"]))
    rline0 = int(idx["output_coh_recs_ps"][0] - idx["input_recs_ps"][0] + 1)
    Nidxs = len(idx["output_coh_recs_ps"])
    hdr["gps_time"] = fir_dec(hdr["gps_time"], B, dec_q, rline0, Nidxs)
    hdr["surface"] = fir_dec(hdr["surface"], B, dec_q, rline0, Nidxs)
    if bool(_s(q["nan_dec"])):
        raise NotImplementedError("nan_dec")
    mc = bool(_s(param["load"]["motion_comp"]))
    for i in range(len(data)):
        freq_i = np.asarray(hdr["freq"][i], dtype=float).ravel() if mc else np.zeros(0)
        if mc and freq_i.size:  # lines 325-352: remove elevation variations
            ref_td = np.max(np.asarray(hdr["ref"]["elev"], dtype=float)) / (C_LIGHT / 2)
            relative_td = np.asarray(hdr["records"][i, 0]["elev"], dtype=float).reshape(1, -1) / (C_LIGHT / 2) - ref_td
            t = np.asarray(hdr["time"][i], dtype=float).ravel()
            dt = t[1] - t[0]
            zero_pad = int(np.max(np.ceil(np.abs(relative_td / dt))))
            d = np.concatenate([data[i], np.full((zero_pad, data[i].shape[1]), np.nan, dtype=data[i].dtype)], axis=0)
            Nt = d.shape[0]
            df = 1 / (Nt * dt)
            # MATLAB ifftshift(-floor(Nt/2):floor((Nt-1)/2)).'
            freq = freq_i[0] + df * pfft.ifftshift(np.arange(-(Nt // 2), (Nt - 1) // 2 + 1)).reshape(-1, 1)
            nanmask = np.isnan(d)
            d[nanmask] = 0
            d = pfft.fft(d, axis=0)
            d = _times_single(d, np.exp(1j * 2 * np.pi * freq * relative_td))
            d = pfft.ifft(d, axis=0).astype(data[i].dtype)
            relative_bins = _mround(relative_td / dt).ravel().astype(int)
            for rl in range(d.shape[1]):  # circshift(nanmask(:,rline), [-relative_bins(rline) 0])
                nanmask[:, rl] = np.roll(nanmask[:, rl], -relative_bins[rl])
            d[nanmask] = np.nan
            data[i] = d
        data[i] = fir_dec(data[i], B, dec_q, rline0, Nidxs)
        if mc and freq_i.size:  # lines 367-388: reapply elevation variations
            relative_td = fir_dec(relative_td, B, dec_q, rline0, Nidxs)
            d = data[i]
            nanmask = np.isnan(d)
            d[nanmask] = 0
            d = pfft.fft(d, axis=0)
            d = _times_single(d, np.exp(-1j * 2 * np.pi * freq * relative_td))
            d = pfft.ifft(d, axis=0).astype(data[i].dtype)
            relative_bins = _mround(relative_td / dt).ravel().astype(int)
            for rl in range(d.shape[1]):
                nanmask[:, rl] = np.roll(nanmask[:, rl], relative_bins[rl])
            d[nanmask] = np.nan
            data[i] = d[:d.shape[0] - zero_pad, :]
            # As in OPR, relative_td and zero_pad of the last waveform stay for the incoherent step (lines 429-434)
            hdr["_mc_relative_td"], hdr["_mc_zero_pad"] = relative_td, zero_pad
        r = dict(hdr["records"][i, 0])
        for k in ("lat", "lon", "elev", "roll", "pitch", "heading"):
            r[k] = fir_dec(r[k], B, dec_q, rline0, Nidxs)
        hdr["records"][i, 0] = r
    return hdr, data, rline0, Nidxs


def qlook_incoherent(param, hdr, data, idx):
    """Port of qlook_task.m lines 412-475 (no motion compensation, no nan_dec): power detection and
    incoherent along-track filter and decimation (fir_dec with qlook.inc_B_filter, factor qlook.inc_dec) of
    GPS time, surface, data and positions, when qlook.inc_dec >= 1; otherwise the data stay complex.
    Returns hdr, data, rline0, Nidxs (rline0 1-based, as in MATLAB; None when inc_dec < 1)."""
    q = param["qlook"]
    inc_dec = int(_s(q["inc_dec"]))
    if inc_dec < 1:
        return hdr, data, None, None
    incB = np.asarray(q["inc_B_filter"]).ravel()
    dec_q = int(_s(q["dec"]))
    r0 = (idx["output_recs_ps"][0] - idx["input_recs_ps"][0]) / dec_q + 1  # line 419
    if r0 != int(r0):
        raise ValueError(f"rline0 = {r0} is not an integer (MATLAB would fail to index with it)")
    rline0 = int(r0)
    Nidxs = len(idx["output_recs_ps"])
    hdr["gps_time"] = fir_dec(hdr["gps_time"], incB, inc_dec, rline0, Nidxs)
    hdr["surface"] = fir_dec(hdr["surface"], incB, inc_dec, rline0, Nidxs)
    mc = bool(_s(param["load"]["motion_comp"]))
    if bool(_s(q["nan_dec"])):
        raise NotImplementedError("nan_dec")
    for i in range(len(data)):
        if mc:  # lines 429-439, with relative_td and zero_pad left by the coherent step's last waveform
            t = np.asarray(hdr["time"][i], dtype=float).ravel()
            dt = t[1] - t[0]
            relative_td, zero_pad = hdr["_mc_relative_td"], hdr["_mc_zero_pad"]
            relative_bins = _mround(np.asarray(relative_td, dtype=float).ravel() / dt).astype(int)
            d = np.concatenate([data[i], np.full((zero_pad, data[i].shape[1]), np.nan, dtype=data[i].dtype)], axis=0)
            for rl in range(d.shape[1]):
                d[:, rl] = np.roll(d[:, rl], -relative_bins[rl])
            data[i] = d
        data[i] = fir_dec(np.abs(data[i]) ** 2, incB, inc_dec, rline0, Nidxs)  # abs(data{img}).^2 (single)
        if mc:  # lines 449-459
            rb = _mround(fir_dec(relative_bins.astype(float).reshape(1, -1), incB, inc_dec, rline0, Nidxs)).ravel().astype(int)
            d = data[i]
            for rl in range(d.shape[1]):
                d[:, rl] = np.roll(d[:, rl], rb[rl])
            data[i] = d[:d.shape[0] - zero_pad, :]
        r = dict(hdr["records"][i, 0])
        for k in ("lat", "lon", "elev", "roll", "pitch", "heading"):
            r[k] = fir_dec(r[k], incB, inc_dec, rline0, Nidxs)
        hdr["records"][i, 0] = r
    return hdr, data, rline0, Nidxs


def qlook_task_load(param):
    """Port of qlook_task.m lines 104-307: block indices, records, surface layer, data_load,
    data_pulse_compress and data_merge_combine for one block. Returns param, hdr, data, idx, param_records."""
    q = param["qlook"]
    records, idx = qlook_block_indices(param)
    param_records = dict(records["param_records"])
    param_records["gps_source"] = records["gps_source"]

    # Surface layer (lines 167-185)
    frm = int(_s(param["load"]["frm"]))
    frames = frames_load(param)
    nfr = np.asarray(frames["frame_idxs"]).size
    sl = q["surf_layer"]
    if str(sl.get("source", "")).lower() != "layerdata":
        raise NotImplementedError(f"surface layer source {sl.get('source')}")
    g, tw = load_layer(param, range(max(1, frm - 1), min(nfr, frm + 1) + 1), sl.get("name", "surface"),
                       sl.get("layerdata_source", "layer") or "layer")
    rgps = np.asarray(records["gps_time"], dtype=float)
    if g.size == 0 or not np.any(np.isfinite(g)):
        records["surface"] = np.zeros(rgps.shape)
    elif g.size == 1:
        records["surface"] = np.full(rgps.shape, tw[0])
    else:
        records["surface"] = interp_finite(interp1_gps_time(g, tw, rgps), 0)

    # Waveforms and data (lines 281-307)
    if int(_s(param["records"]["file"]["version"])) == 500:
        raise NotImplementedError("spliced segments")
    wfs, states = data_load_wfs(param, records)
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    param["load"]["raw_data"] = np.array([[False]])
    param["load"]["presums"] = q["presums"]
    param["load"]["bit_mask"] = q["bit_mask"]
    hdr, data = data_load(param, records, states)
    param["load"]["pulse_comp"] = np.array([[True]])
    hdr, data, param = data_pulse_compress(param, hdr, data)
    param["load"]["motion_comp"] = q["motion_comp"]
    param["load"]["combine_rx"] = np.array([[True]])
    hdr, data = data_merge_combine(param, hdr, data)
    return param, hdr, data, idx, param_records


def qlook_task(param):
    """Port of qlook_task.m lines 104-521 for one block; writes the qlook_tmp files and returns True."""
    q = param["qlook"]
    inc_dec = int(_s(q["inc_dec"]))
    param, hdr, data, idx, param_records = qlook_task_load(param)
    task_recs = idx["task_recs"]
    frm = int(_s(param["load"]["frm"]))

    # Unfocussed SAR (stacking only) (lines 309-402)
    hdr, data, rline0, Nidxs = qlook_coherent(param, hdr, data, idx)
    # data_resample, data_trim: identity for the defaults
    if not np.array_equal(np.asarray(q["resample"], dtype=float), [[1, 1], [1, 1]]):
        raise NotImplementedError("qlook.resample other than [1 1;1 1]")
    if np.sum(np.asarray(q["trim"], dtype=float)) > 0:
        raise NotImplementedError("qlook.trim")
    # Multilook (lines 412-475)
    hdr, data, _, _ = qlook_incoherent(param, hdr, data, idx)

    # Save quick look results (lines 477-514)
    out_dir = os.path.join(opr_filename_out(param, q["out_path"], "qlook_tmp"), f"ql_data_{frm:03d}_01_01")
    file_version = "1L" if bool(_s(param.get("opr_file_lock", mat(0.0)))) else "1"
    for i in range(len(data)):
        r = hdr["records"][i, 0]
        out_fn = os.path.join(out_dir, f"qlook_img_{i + 1:02d}_{task_recs[0]}_{task_recs[-1]}.mat")
        print(f"  Save {out_fn}")
        from .matwrite import savemat
        savemat(out_fn, {"Data": data[i], "Time": hdr["time"][i], "GPS_time": hdr["gps_time"],
                         "Latitude": r["lat"], "Longitude": r["lon"], "Elevation": r["elev"], "Roll": r["roll"],
                         "Pitch": r["pitch"], "Heading": r["heading"], "Surface": hdr["surface"],
                         "param_qlook": param, "param_records": param_records, "file_version": file_version,
                         "file_type": "qlook_tmp"})
    return True


# ---------------------------------------------------------------------------------------------------------
# img_combine and qlook_combine_task
# ---------------------------------------------------------------------------------------------------------
def _interp1_linear_zero(x, y, xq):
    """MATLAB interp1(x, y, xq, 'linear', 0) along the first dimension of y (columns interpolated)."""
    x, xq = np.asarray(x, dtype=float).ravel(), np.asarray(xq, dtype=float).ravel()
    out = np.zeros((xq.size, y.shape[1]), dtype=y.dtype)
    inside = (xq >= x[0]) & (xq <= x[-1])
    q = xq[inside]
    k = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    # MATLAB interp1 on single data: (1-t).*y(k) + t.*y(k+1) with t rounded to single (checked bit for bit
    # against MATLAB R2024a); a query a hair off a grid point then returns the grid value exactly
    t = ((q - x[k]) / (x[k + 1] - x[k])).astype(y.real.dtype)[:, None]
    one = np.asarray(1, dtype=y.real.dtype)
    out[inside] = (one - t) * y[k] + t * y[k + 1]
    return out


def img_combine(param, mode, layers, out_dir, frm, return_bins=False):
    """Port of img_combine.m lines 87-260 (no data_in, no weights mode 'auto'). Reads Data_img_XX files of
    frame frm from out_dir; layers: dict with gps_time and twtt (surface). Returns (Data, Time), and with
    return_bins the first row of img_bins of each join (MATLAB 1-based last row taken from the earlier image)."""
    joins = []
    q = param[mode]
    imgs = _img_list(q["imgs"])
    num_imgs = 1 if (len(imgs) == 1 or _isempty(q["img_comb"])) else len(imgs)
    img_comb = np.asarray(q["img_comb"], dtype=float).ravel()
    trim = np.asarray(q["img_comb_trim"], dtype=float).ravel()
    Time = None
    Data = None
    for img in range(1, num_imgs + 1):
        if len(imgs) == 1:
            fn = os.path.join(out_dir, f"Data_{param['day_seg']}_{frm:03d}.mat")
        else:
            fn = os.path.join(out_dir, f"Data_img_{img:02d}_{param['day_seg']}_{frm:03d}.mat")
        if Time is None or Time.size == 0:
            m = matfile.loadmat(fn, ["Data", "Time", "GPS_time"])
            Data, Time, GPS_time = m["Data"], np.asarray(m["Time"], dtype=float).reshape(-1, 1), m["GPS_time"]
            if Time.size == 1:
                Time, Data = np.zeros((0, 1)), Data[0:0, :]
            if not _isempty(q["img_comb_weights"]):
                raise NotImplementedError("img_comb_weights")
            Time1 = Time[0, 0] if Time.size else np.nan
            idx = np.flatnonzero((Time.ravel() >= Time1 + trim[0]) & (Time.ravel() >= trim[2]))
            if idx.size:
                Time, Data = Time[idx[0]:], Data[idx[0]:, :]
            else:
                Time, Data = np.zeros((0, 1)), Data[0:0, :]
            if img == num_imgs:
                TimeE = Time[-1, 0] if Time.size else np.nan
                last = np.flatnonzero((Time.ravel() <= TimeE + trim[1]) & (Time.ravel() <= trim[3]))
                if last.size:
                    Time, Data = Time[:last[-1] + 1], Data[:last[-1] + 1, :]
                else:
                    Time, Data = np.zeros((0, 1)), Data[0:0, :]
            gps = np.asarray(GPS_time, dtype=float).ravel()
            Surface = np.zeros(gps.shape)
            if layers is not None:
                lg, lt = np.asarray(layers["gps_time"], dtype=float).ravel(), np.asarray(layers["twtt"], dtype=float).ravel()
                if np.all(np.isfinite(lg)):
                    Surface = lt[0] * np.ones(gps.shape) if lg.size == 1 else np.interp(gps, lg, lt, left=np.nan, right=np.nan)
                Surface = interp_finite(Surface, 0)
        else:
            m = matfile.loadmat(fn, ["Data", "Time"])
            aTime = np.asarray(m["Time"], dtype=float).reshape(-1, 1)
            aData = m["Data"]
            if aTime.size < 2:
                continue
            if img == num_imgs:
                TimeE = aTime[-1, 0]
                last = np.flatnonzero((aTime.ravel() <= TimeE + trim[1]) & (aTime.ravel() <= trim[3]))
                if not last.size:
                    raise ValueError("Zero range bin length images not supported.")
                aTime, aData = aTime[:last[-1] + 1], aData[:last[-1] + 1, :]
            dt = Time[1, 0] - Time[0, 0]
            from .mfuncs import colon
            newTime = colon(Time[0, 0], dt, aTime[-1, 0]).reshape(-1, 1)  # MATLAB (Time(1):dt:appended.Time(end)).'
            aData = _interp1_linear_zero(aTime, aData, newTime)
            blend_bins = int(_s(q["img_comb_bins"]))
            guard_bins = 1 + int(np.floor(img_comb[(img - 2) * 3 + 2] / dt + 0.5))  # MATLAB round
            max_good_time = Time.shape[0] * np.ones(Data.shape[1])
            mult = _s(q["img_comb_mult"])
            # MATLAB max/min ignore NaN (e.g. 0*Inf): numpy fmax/fmin
            with np.errstate(invalid="ignore"):
                req = np.fmax(np.fmin(np.fmax(0, Surface) * mult, Surface + img_comb[(img - 2) * 3 + 0]),
                              img_comb[(img - 2) * 3 + 1])
            # MATLAB round(interp1(newTime, 1:length(newTime), req, 'linear', 'extrap')) (1-based bins)
            pos = _interp1_linear_extrap(newTime.ravel(), np.arange(1, newTime.size + 1, dtype=float), req)
            img_bins0 = np.sign(pos) * np.floor(np.abs(pos) + 0.5)
            invalid = np.isnan(img_bins0) | (img_bins0 > max_good_time - guard_bins - blend_bins)
            img_bins0[invalid] = (max_good_time - guard_bins - blend_bins)[invalid]
            img_bins0[img_bins0 < 1] = 1
            joins.append(img_bins0.copy())
            img_bins1 = img_bins0 + 1 + blend_bins
            img_bins1[img_bins1 > newTime.size] = newTime.size
            if q["img_comb_weights_mode"] == "auto":
                raise NotImplementedError("img_comb_weights_mode auto")
            difference = 10 ** (-0 / 10)
            newData = np.zeros(aData.shape, dtype=np.complex64 if np.iscomplexobj(aData) or np.iscomplexobj(Data) else np.float32)
            for rl in range(newData.shape[1]):
                b0, b1 = int(img_bins0[rl]), int(img_bins1[rl])
                tb = np.arange(b0 + 1, b1 + 1)  # MATLAB trans_bins = img_bins(1,rline)+1 : img_bins(2,rline)
                lw = np.linspace(0, 1, tb.size) if tb.size > 1 else np.ones(tb.size)  # MATLAB linspace(0,1,1) = 1
                w = (0.5 + 0.5 * np.cos(np.pi * lw)).astype(np.float32)
                if np.all(tb <= aData.shape[0]):
                    col = np.concatenate([Data[:b0, rl], w * Data[tb - 1, rl] + np.float32(difference) * (1 - w) * aData[tb - 1, rl],
                                          np.float32(difference) * aData[b1:, rl]])
                    newData[:, rl] = col
                else:
                    newData[:, rl] = Data[:newData.shape[0], rl]
            Time, Data = newTime, newData
    if return_bins:
        return Data, Time, joins
    return Data, Time


def qlook_combine_task(param, frms):
    """Port of qlook_combine_task.m lines 1-375 (surf.en false, pulsed radar): join the blocks of each frame
    into Data_img_XX files and combine the images into Data_<segment>_<frame>.mat."""
    from .matwrite import savemat
    q = param["qlook"]
    frames = frames_load(param)
    records, _ = records_load(param, "gps_time")
    n_records = records["gps_time"].size
    out_dir = opr_filename_out(param, q["out_path"])
    tmp_dir = opr_filename_out(param, q["out_path"], "qlook_tmp")
    rad = _s(q["radiometric_corr_dB"])
    _, radar_type, _ = opr_output_dir(param["radar_name"])
    imgs = np.asarray(q["imgs"], dtype=object).ravel(order="F")
    if bool(_s(q["surf"]["en"])):
        raise NotImplementedError("surface tracking (qlook.surf.en)")
    for frm in frms:
        blocks = frame_blocks(frames, n_records, frm, int(_s(q["block_size"])))
        in_dir = os.path.join(tmp_dir, f"ql_data_{frm:03d}_01_01")
        for img in range(1, len(imgs) + 1):
            parts = {k: [] for k in ("Latitude", "Longitude", "Elevation", "Roll", "Pitch", "Heading", "Surface", "GPS_time")}
            Data, Time = None, None
            for bi, (r0, r1) in enumerate(blocks):
                tmp = matfile.loadmat(os.path.join(in_dir, f"qlook_img_{img:02d}_{r0}_{r1}.mat"))
                tT = np.asarray(tmp["Time"], dtype=float).reshape(-1, 1)
                tD = tmp["Data"]
                if tT.size == 1:
                    tT, tD = np.zeros((0, 1)), tD[0:0, :]
                if bi == 0:
                    Time = tT
                elif not np.array_equal(Time, tT):
                    raise NotImplementedError("time axis changing between blocks (qlook_combine_task.m lines 98-117)")
                for k in parts:
                    v = np.asarray(tmp[k])
                    parts[k].append(v.astype(float) if k != "GPS_time" else v)
                param_records, param_qlook = tmp["param_records"], tmp["param_qlook"]
                if tD.shape[0] == 0:
                    tD = np.full((Data.shape[0] if Data is not None else 0, tD.shape[1]), np.nan)
                Data = tD if Data is None else np.concatenate([Data, tD], axis=1)
            vals = {k: np.concatenate(v, axis=1) for k, v in parts.items()}
            out_fn = os.path.join(out_dir, f"Data_{param['day_seg']}_{frm:03d}.mat" if len(imgs) == 1 else
                                  f"Data_img_{img:02d}_{param['day_seg']}_{frm:03d}.mat")
            print(f"  Writing output to {out_fn}")
            if (len(imgs) == 1 or (img == 1 and _isempty(q["img_comb"]))) and Time.size and Time[0, 0] < 0 and radar_type == "deramp":
                raise NotImplementedError("deramp time trimming")
            if (len(imgs) == 1 or (img == 1 and _isempty(q["img_comb"]))) and (bool(_s(q["surf"]["en"])) or radar_type != "deramp"):
                file_version = "1D"
            elif bool(_s(param.get("opr_file_lock", mat(0.0)))):
                file_version = "1L"
            else:
                file_version = "1"
            D = Data.astype(np.complex64 if np.iscomplexobj(Data) else np.float32) if math.isnan(rad) else \
                (Data * 10 ** (rad / 10)).astype(np.complex64 if np.iscomplexobj(Data) else np.float32)
            savemat(out_fn, {"Time": Time, "Latitude": vals["Latitude"], "Longitude": vals["Longitude"],
                             "radiometric_corr_dB": mat(rad), "Elevation": vals["Elevation"], "Roll": vals["Roll"],
                             "Pitch": vals["Pitch"], "Heading": vals["Heading"], "GPS_time": vals["GPS_time"], "Data": D,
                             "Surface": vals["Surface"], "param_qlook": param_qlook, "param_records": param_records,
                             "file_version": file_version, "file_type": "qlook"})
        # Combined image (lines 293-337)
        if len(imgs) == 1 or not _isempty(q["img_comb"]):
            out_fn = os.path.join(out_dir, f"Data_{param['day_seg']}_{frm:03d}.mat")
            print(f"  Writing output to {out_fn}")
            file_version = "1L" if bool(_s(param.get("opr_file_lock", mat(0.0)))) else "1"
            surf_layer = {"gps_time": vals["GPS_time"], "twtt": vals["Surface"]}
            CData, CTime = img_combine(param, "qlook", surf_layer, out_dir, frm)  # img_combine_param = param
            savemat(out_fn, {"Time": CTime, "Latitude": vals["Latitude"], "Longitude": vals["Longitude"],
                             "radiometric_corr_dB": mat(rad), "Elevation": vals["Elevation"], "Roll": vals["Roll"],
                             "Pitch": vals["Pitch"], "Heading": vals["Heading"], "GPS_time": vals["GPS_time"], "Data": CData,
                             "Surface": vals["Surface"], "param_qlook": param_qlook, "param_records": param_records,
                             "file_version": file_version, "file_type": "qlook"})
    return True


def _run_block(args):
    param, frm, recs = args
    p = copy.deepcopy(param)
    p["load"] = dict(p["load"])
    p["load"]["frm"] = mat(frm)
    p["load"]["recs"] = mat(list(recs))
    return qlook_task(p)


def qlook(param, frms, workers=1):
    """qlook.m for single records: defaults, waveforms, blocks of each frame (qlook_task, run in `workers`
    processes instead of OPR's cluster), then qlook_combine_task."""
    param = qlook_defaults(param)
    records, _ = records_load(param)
    p_w = dict(param)
    p_w["load"] = {"imgs": param["qlook"]["imgs"]}
    wfs, _ = data_load_wfs(p_w, records)
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    param["load"] = {"imgs": param["qlook"]["imgs"]}
    frames = frames_load(param)
    n_records = records["gps_time"].size
    del records
    tasks = []
    for frm in frms:
        for recs in frame_blocks(frames, n_records, frm, int(_s(param["qlook"]["block_size"]))):
            tasks.append((param, frm, recs))
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_block, tasks))
    else:
        for t in tasks:
            _run_block(t)
    return qlook_combine_task(param, frms)
