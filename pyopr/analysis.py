"""OPR's analysis step, coherent-noise method ('coh_noise').

Port of (OPR commit cae962a):
- opr/matlab/processing/analysis.m, lines 40-125 (defaults), 261-314 (coh_noise defaults), 437-485 (bit_mask,
  records), 613-797 (blocks and tasks; OPR's cluster tasks become function calls)
- opr/matlab/processing/analysis_task.m, lines 27-99 (records, surface, waveforms, data_load per image), 505-752
  (coh_noise: pulse compression without coherent-noise removal, Doppler spectrum, coherent averages, block files)
- opr/matlab/display/lp.m; opr/matlab/utility/nansum.m

Not ported (NotImplementedError): every other analysis method (burst_noise, specular, saturation, statistics, waveform,
qlook, stationary); presums > 1; analysis.resample other than [1 1; 1 1]; coh_noise with threshold_removeDC,
threshold_coh_ave > 1, distance_weight, a threshold read from a coh_noise_simp file; deramp radars.

As in OPR (decision 2026-11-12): records excluded by bit_mask stay in the data as zeros and
count as good samples (lp(0) = -Inf is below any threshold); bad_rec per column reads only the image's first wf-adc
pair (analysis_task.m 714, linear indexing); tmp_hdr and tmp_param carry over from one wf-adc pair to the next
(analysis_task.m 510-514, 552), as in OPR.

Precision: data are single complex; coh_ave, coh_ave_mag, coh_ave_samples and doppler are single, as MATLAB's
single([]) arrays and single arithmetic make them; weights and positions are double.

Index notes: record numbers (load.recs, task_recs) are MATLAB 1-based; arrays are 0-based NumPy arrays.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import math
import os

import numpy as np

from . import fft as pfft
from .data_load import data_load
from .mvalue import mat
from .pulse_compress import data_pulse_compress
from .qlook import _isempty, _s, data_merge_combine, interp1_gps_time, interp_finite, load_layer, merge_structs
from .records import frames_load, records_load
from .sar_coord import geodetic_to_along_track
from .wfs import data_load_wfs


def _vec(v):
    return np.asarray(v, dtype=float).ravel()


def _imgs(v):
    """param.analysis.imgs (cell array) as a list of [wf adc] row arrays."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [np.asarray(x, dtype=float).reshape(-1, 2) for x in v.ravel(order="F")]
    if isinstance(v, (list, tuple)):
        return [np.asarray(x, dtype=float).reshape(-1, 2) for x in v]
    return [np.asarray(v, dtype=float).reshape(-1, 2)]


def _cmds(v):
    """param.analysis.cmd (cell array of structs, or a struct array from the sheet) as a list of dicts."""
    if isinstance(v, dict):
        return [v]
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [x for x in v.ravel(order="F")]
    return list(v)


def lp(x):
    """Port of opr/matlab/display/lp.m (method chosen as OPR does): 10 log10|x| for real non-negative data,
    20 log10|x| otherwise."""
    x = np.asarray(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        if not np.iscomplexobj(x) and np.all(x[~np.isnan(x)] >= 0):
            return 10 * np.log10(np.abs(x))
        return 20 * np.log10(np.abs(x))


def nansum(A, axis):
    """Port of opr/matlab/utility/nansum.m: A(isnan(A)) = 0; sum(A, dim), in A's precision."""
    A = np.array(A, copy=True)
    A[np.isnan(A)] = 0
    return np.sum(A, axis=axis, dtype=A.dtype)


def analysis_defaults(param):
    """Port of analysis.m lines 48-125, 261-314 and 437-461 for the coh_noise method: defaults of param.analysis
    and of each command. Returns the updated param (a copy)."""
    param = copy.deepcopy(param)
    a = param.get("analysis")
    if _isempty(a):
        raise ValueError("The analysis field (worksheet) is missing.")
    if _isempty(a.get("block_size")):
        a["block_size"] = 6000
    if _isempty(a.get("cmd")):
        return param
    if _isempty(a.get("imgs")):
        a["imgs"] = [np.array([[1.0, 1.0]])]
    a["imgs"] = _imgs(a["imgs"])
    if _isempty(a.get("out_path")):
        a["out_path"] = "analysis"
    if _isempty(a.get("presums")):
        a["presums"] = 1
    if int(_vec(a["presums"])[0]) != 1:
        raise NotImplementedError("analysis.presums > 1 (analysis.m 472-480)")
    if _isempty(a.get("resample")):
        a["resample"] = np.array([[1.0, 1.0], [1.0, 1.0]])
    if not np.array_equal(np.asarray(a["resample"], dtype=float), [[1, 1], [1, 1]]):
        raise NotImplementedError("analysis.resample other than [1 1; 1 1]")
    if _isempty(a.get("surf_layer")):
        a["surf_layer"] = {"name": "surface", "source": "layerdata"}
    a["surf_layer"]["existence_check"] = False
    cmds, enabled = [], []
    for cmd in _cmds(a["cmd"]):
        cmd = dict(cmd)
        if _isempty(cmd.get("en")):
            cmd["en"] = True
        if not bool(_vec(cmd["en"])[0]):
            cmds.append(cmd)
            continue
        if _isempty(cmd.get("out_path")):
            cmd["out_path"] = a["out_path"]
        if _isempty(cmd.get("wf_adcs")) or len(cmd["wf_adcs"]) < len(a["imgs"]):
            cmd["wf_adcs"] = [np.arange(1, img.shape[0] + 1) for img in a["imgs"]]
        # Lines 119-170: general command defaults (stored as OPR stores them; not used by coh_noise)
        for f, dflt in (("start_time", -np.inf), ("stop_time", np.inf)):
            if _isempty(cmd.get(f)):
                cmd[f] = dflt
            if isinstance(cmd[f], dict):
                cmd[f].setdefault("name", "surface")
                cmd[f].setdefault("source", "layerData")
        if _isempty(cmd.get("dec")):
            cmd["dec"] = 1
        if _isempty(cmd.get("B_filter")):
            cmd["B_filter"] = 1 if float(_vec(cmd["dec"])[0]) == 1 else np.ones(int(_vec(cmd["dec"])[0]))
        bf = _vec(cmd["B_filter"])
        if bf.size % 2 == 0 and float(_vec(cmd["dec"])[0]) != bf.size:
            raise ValueError("cmd.B_filter must be odd length if cmd.dec ~= length(cmd.B_filter).")
        if abs(bf.sum() - 1) > 1e4 * np.finfo(float).eps:
            bf = bf / bf.sum()
        cmd["B_filter"] = bf.reshape(1, -1)
        if _isempty(cmd.get("trim")):
            cmd["trim"] = np.array([[0.0, 0.0]])
        if "num_sam_hint" not in cmd or _isempty(cmd.get("num_sam_hint")):
            cmd["num_sam_hint"] = np.zeros((0, 0))
        if _isempty(cmd.get("method")):
            raise ValueError("cmd.method must be defined in param.analysis.cmd cell array")
        cmd["method"] = str(cmd["method"]).lower()
        method = cmd["method"]
        if method != "coh_noise":
            raise NotImplementedError(f"analysis method {method} (only coh_noise is ported)")
        if _isempty(cmd.get("block_ave")):
            cmd["block_ave"] = 2000
        if int(_vec(a["block_size"])[0]) % int(_vec(cmd["block_ave"])[0]):
            raise ValueError("The param.analysis.block_size must be a multiple of cmd.block_ave.")
        if _isempty(cmd.get("distance_weight")):
            cmd["distance_weight"] = False
        if _isempty(cmd.get("mag_en")):
            cmd["mag_en"] = True
        if _isempty(cmd.get("pulse_comp")):
            cmd["pulse_comp"] = True
        if "threshold" not in cmd:
            cmd["threshold"] = np.zeros((0, 0))
        if _isempty(cmd["threshold"]):
            cmd["threshold"] = "analysis" if isinstance(cmd["threshold"], str) else np.inf
        if "threshold_coh_ave" not in cmd:
            cmd["threshold_coh_ave"] = 1
        elif not _isempty(cmd["threshold_coh_ave"]) and (int(_vec(cmd["threshold_coh_ave"])[0]) - 1) % 2:
            raise ValueError("cmd.threshold_coh_ave must be odd")
        if _isempty(cmd.get("threshold_removeDC")):
            cmd["threshold_removeDC"] = False
        cmds.append(cmd)
        enabled.append(method)
    a["cmd"] = cmds
    if not enabled:
        return param
    if _isempty(a.get("bit_mask")):                                  # lines 446-461
        a["bit_mask"] = 1 + 2 + 4 if all(m == "coh_noise" for m in enabled) else 1 + 4
    a["pulse_comp"] = True                                             # lines 484-485 (never read)
    a["ft_wind"] = np.zeros((0, 0))
    return param


def analysis_blocks(n_records, block_size):
    """analysis.m lines 613-632: record ranges [start, stop] (MATLAB 1-based) of the blocks; a last block shorter
    than half the block size is merged into the previous one."""
    breaks = list(range(1, n_records + 1, block_size))
    if n_records - breaks[-1] < block_size / 2 and len(breaks) > 1:
        breaks = breaks[:-1]
    out = []
    for i, b in enumerate(breaks):
        stop = n_records if i == len(breaks) - 1 else b + block_size - 1
        out.append((b, stop))
    return out


def _coh_noise(cmd, data, hdr, tmp_hdr, wf_adc, img=0):
    """analysis_task.m lines 566-738 for one wf-adc pair: Doppler spectrum and coherent averages of the block."""
    Nt, Nx = data.shape
    # Doppler spectrum and statistics, one range bin at a time (lines 568-582)
    doppler = np.zeros(Nx, dtype=np.float32)
    num_bins = 0
    for rbin in range(Nt):
        tmp = np.abs(pfft.fft(data[rbin, :])) ** 2                  # single
        if not np.any(np.isnan(tmp)):
            doppler = doppler + tmp
            num_bins += 1
    doppler = (doppler / np.float32(num_bins)).astype(np.float32)
    if cmd["threshold_removeDC"] and bool(_vec(cmd["threshold_removeDC"])[0]):
        raise NotImplementedError("coh_noise threshold_removeDC (analysis_task.m 578-582, 612)")
    if isinstance(cmd["threshold"], str):
        raise NotImplementedError("coh_noise threshold from a coh_noise_simp file (analysis_task.m 586-596)")
    threshold = float(_vec(cmd["threshold"])[0])
    block_ave = int(_vec(cmd["block_ave"])[0])
    if int(_vec(cmd["threshold_coh_ave"])[0]) != 1:
        raise NotImplementedError("coh_noise threshold_coh_ave > 1 (nan_fir_dec)")
    rec = hdr["records"][img][wf_adc] if isinstance(hdr["records"], list) else hdr["records"][img, wf_adc]
    starts = list(range(0, Nx, block_ave))                            # rline0_list, 0-based
    ncol = len(starts)
    out = {k: [] for k in ("gps_time", "surface", "lat", "lon", "elev", "roll", "pitch", "heading", "along_track",
                           "bad_rec", "DDC_dec", "DDC_freq_min", "DDC_freq_max", "raw_or_DDC", "nyquist_zone")}
    coh_ave = np.zeros((Nt, ncol), dtype=np.complex64)
    coh_ave_mag = np.zeros((Nt, ncol), dtype=np.float32)
    coh_ave_samples = np.zeros((Nt, ncol), dtype=np.float32)
    lat_all, lon_all = _vec(rec["lat"]), _vec(rec["lon"])
    for c, r0 in enumerate(starts):
        rl = np.arange(r0, r0 + min(block_ave - 1, Nx - 1 - r0) + 1)
        good = lp(data[:, rl]) < threshold                            # lines 611-619 (threshold_coh_ave 1)
        tmp_at = np.asarray(geodetic_to_along_track(lat_all[rl], lon_all[rl]), dtype=float).ravel()
        coh_ave_samples[:, c] = np.sum(good, axis=1)                  # double count stored in single
        if bool(_vec(cmd["distance_weight"])[0]) and tmp_at[-1] >= 10:
            raise NotImplementedError("coh_noise distance_weight (analysis_task.m 673-677)")
        w = good.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = w * (1.0 / np.sum(w, axis=1))[:, None]
        # data(:,rlines) .* sum_weight: single .* double -> single in MATLAB
        coh_ave[:, c] = nansum((data[:, rl] * w.astype(np.float32)).astype(np.complex64), axis=1)
        if bool(_vec(cmd["mag_en"])[0]):
            coh_ave_mag[:, c] = nansum((np.abs(data[:, rl]) * w.astype(np.float32)).astype(np.float32), axis=1)
        out["nyquist_zone"].append(1.0)                               # pulsed radars (line 701)
        out["gps_time"].append(np.mean(_vec(hdr["gps_time"])[rl]))
        out["surface"].append(np.mean(_vec(hdr["surface"])[rl]))
        for k in ("lat", "lon", "elev", "roll", "pitch", "heading"):
            out[k].append(np.mean(_vec(rec[k])[rl]))
        out["along_track"].append(tmp_at[-1])
        out["bad_rec"].append(np.mean(np.asarray(hdr["bad_rec"][0], dtype=float)[0, rl, 0]))   # line 714
        dd = np.unique(_vec(hdr["DDC_dec"][0])[rl])
        out["DDC_dec"].append(dd[0] if dd.size == 1 else np.nan)
        df = _vec(hdr["DDC_freq"][0])[rl]
        out["DDC_freq_min"].append(np.min(df))
        out["DDC_freq_max"].append(np.max(df))
        out["raw_or_DDC"].append(float(out["DDC_dec"][-1] == 1))
    if not bool(_vec(cmd["mag_en"])[0]):
        coh_ave_mag = np.zeros((0, 0))
    t = _vec(tmp_hdr["time"][0])
    f = _vec(tmp_hdr["freq"][0])
    res = {"coh_ave": coh_ave, "coh_ave_samples": coh_ave_samples, "coh_ave_mag": coh_ave_mag,
           "doppler": doppler.reshape(1, -1), "Nt": float(t.size),
           "fc": f[0] if f.size else np.nan, "t0": t[0] if f.size else np.nan,
           "dt": (t[1] - t[0]) if f.size else np.nan}
    for k, v in out.items():
        res[k] = np.asarray(v, dtype=float).reshape(1, -1)
    return res


def analysis_task(param, write=True, on_data=None):
    """Port of analysis_task.m lines 27-99 and 505-752 (coh_noise): one block (param.load.recs, MATLAB 1-based
    [start stop]); every image and wf-adc pair. Writes the block files coh_noise_wf_W_adc_A_R0_R1.mat in
    CSARP_analysis_tmp/CSARP_<out_path>/<segment>/ (opr_save's variables) and returns {file name: variables}.
    on_data: optional callable (wf, adc, data, tmp_hdr) called with each pair's pulse-compressed data (for the
    comparison with MATLAB captures)."""
    from .matwrite import savemat
    from .qlook import opr_filename_out
    task_recs = [int(x) for x in _vec(param["load"]["recs"])]
    records, _ = records_load(param, np.array(task_recs, dtype=float))
    param_records = dict(records["param_records"])
    param_records["gps_source"] = records["gps_source"]
    # Surface (lines 47-61): layer of the frames around the block
    frames = frames_load(param)
    fidx = _vec(frames["frame_idxs"])
    f0 = int(np.flatnonzero(task_recs[0] >= fidx)[-1]) + 1
    f1 = int(np.flatnonzero(task_recs[1] >= fidx)[-1]) + 1
    a = param["analysis"]
    sl = a["surf_layer"]
    if str(sl.get("source", "")).lower() != "layerdata":
        raise NotImplementedError(f"surface layer source {sl.get('source')}")
    g, tw = load_layer(param, range(max(1, f0 - 1), min(fidx.size, f1 + 1) + 1), sl.get("name", "surface"),
                       sl.get("layerdata_source", "layer") or "layer")
    rgps = np.asarray(records["gps_time"], dtype=float)
    if g.size == 0 or not np.all(np.isfinite(g)):
        records["surface"] = np.zeros(rgps.shape)
    elif g.size == 1:
        records["surface"] = np.full(rgps.shape, tw[0])
    else:
        records["surface"] = interp_finite(interp1_gps_time(g, tw, rgps), 0)
    if int(_s(param["records"]["file"]["version"])) == 500:
        raise NotImplementedError("spliced segments")
    store_param = param
    outputs = {}
    for cmd_img, img_rows in enumerate(a["imgs"]):
        param = copy.deepcopy(store_param)
        param["load"]["raw_data"] = np.array([[False]])
        param["load"]["presums"] = a["presums"]
        param["load"]["bit_mask"] = a["bit_mask"]
        param["load"]["imgs"] = _cellrow([img_rows])
        wfs, states = data_load_wfs(param, records)
        param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
        hdr, raw_data = data_load(param, records, states)
        for cmd in a["cmd"]:
            if not bool(_vec(cmd["en"])[0]):
                continue
            tmp_dir = opr_filename_out(param, cmd["out_path"], "analysis_tmp")
            # lines 510-514: tmp_param and tmp_hdr are set once and carried over the wf-adc pairs, as in OPR
            tmp_param = copy.deepcopy(param)
            tmp_param["load"]["pulse_comp"] = np.array([[bool(_vec(cmd["pulse_comp"])[0])]])
            tmp_param["load"]["motion_comp"] = np.array([[False]])
            tmp_param["load"]["combine_rx"] = np.array([[False]])
            tmp_hdr = dict(hdr)
            for wf_adc in [int(x) for x in _vec(cmd["wf_adcs"][cmd_img])]:
                k = wf_adc - 1
                tmp_param["load"]["imgs"] = _cellrow([img_rows[k:k + 1, :]])
                tmp_hdr["records"] = _records_cell(hdr, k)
                wf, adc = int(img_rows[k, 0]), int(img_rows[k, 1])
                w = tmp_param["radar"]["wfs"][wf - 1]
                w["coh_noise_method"] = ""
                w.setdefault("deconv", {})
                if isinstance(w["deconv"], dict):
                    w["deconv"]["en"] = np.array([[False]])
                w["nz_trim"] = np.empty((0, 0), dtype=object)
                tmp_hdr["nyquist_zone_signal"] = [np.asarray(hdr["nyquist_zone_hw"][0], dtype=float)]
                tmp_hdr, data, tmp_param = data_pulse_compress(tmp_param, tmp_hdr, [raw_data[0][:, :, k:k + 1]])
                tmp_hdr, data = data_merge_combine(tmp_param, tmp_hdr, data)
                data = np.asarray(data[0])
                if data.ndim == 3:
                    data = data[:, :, 0]
                if on_data is not None:
                    on_data(wf, adc, data, tmp_hdr)
                res = _coh_noise(cmd, data, hdr, tmp_hdr, k)
                fn = os.path.join(tmp_dir, f"coh_noise_wf_{wf}_adc_{adc}_{task_recs[0]}_{task_recs[1]}.mat")
                file_version = "1L" if bool(_vec(param.get("opr_file_lock", 0))[0]) else "1"
                v = dict(res)
                from .array import _to_mat               # lists saved as MATLAB cells (imgs, cmd, wf_adcs)
                v.update({"param_analysis": _to_mat(tmp_param), "param_records": param_records,
                          "file_type": "analysis_noise_tmp", "file_version": file_version})
                order = ("coh_ave", "coh_ave_samples", "coh_ave_mag", "doppler", "Nt", "fc", "t0", "dt", "gps_time",
                         "surface", "lat", "lon", "elev", "roll", "pitch", "heading", "along_track",
                         "param_analysis", "param_records", "nyquist_zone", "file_type", "file_version", "bad_rec",
                         "DDC_dec", "DDC_freq_min", "DDC_freq_max", "raw_or_DDC")
                v = {key: v[key] for key in order}
                if write:
                    savemat(fn, v)
                outputs[fn] = v
    return outputs


def _cellrow(lst):
    out = np.empty((1, len(lst)), dtype=object)
    for i, x in enumerate(lst):
        out[0, i] = x
    return out


def _records_cell(hdr, k):
    """{hdr.records{1,wf_adc}} as the one-entry cell data_pulse_compress and data_merge_combine expect."""
    r = hdr["records"]
    one = r[0][k] if isinstance(r, list) else r[0, k]
    out = np.empty((1, 1), dtype=object)
    out[0, 0] = one
    return out


def analysis(param, workers=1, blocks=None):
    """Port of analysis.m (coh_noise): defaults, the blocks of the whole segment (lines 613-632) and one task
    per block (OPR's cluster tasks as Python processes). blocks: optional list of 1-based block numbers to run
    (a test subset; OPR always runs every block). The combine step is analysis_combine_task. Returns the file
    names written."""
    param = analysis_defaults(param)
    a = param["analysis"]
    records, _ = records_load(param, "gps_time")
    n = np.asarray(records["gps_time"]).size
    bl = analysis_blocks(n, int(_vec(a["block_size"])[0]))
    sel = range(1, len(bl) + 1) if blocks is None else blocks
    jobs = []
    for b in sel:
        p = copy.deepcopy(param)
        p.setdefault("load", {})
        p["load"]["recs"] = mat(list(bl[b - 1]))
        p["load"]["imgs"] = _cellrow(a["imgs"])
        jobs.append(p)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(analysis_task, jobs)
    else:
        res = [analysis_task(j) for j in jobs]
    return [fn for r in res for fn in r]


def _cell_row(lst):
    out = np.empty((1, len(lst)), dtype=object)
    for i, x in enumerate(lst):
        out[0, i] = x
    return out


def analysis_combine_task(param, load=None):
    """Port of analysis_combine_task.m lines 1-60 and 279-424 (coh_noise, presums 1): the block files of the whole
    segment joined into CSARP_<out_path>/coh_noise_<segment>_wf_W_adc_A.mat. The saved struct is the last block's,
    with the per-column fields concatenated, coh_ave, coh_ave_mag and coh_ave_samples as one cell per block, Nt and
    t0 per block, and doppler as columns (a block of different length linearly interpolated onto the first block's
    length, lines 362-376). Returns the file names written."""
    from .matfile import loadmat
    from .matwrite import savemat
    from .qlook import opr_filename_out
    if load is None:
        load = loadmat
    param = analysis_defaults(param)
    a = param["analysis"]
    records, _ = records_load(param, "gps_time")
    n = np.asarray(records["gps_time"]).size
    blocks = analysis_blocks(n, int(_vec(a["block_size"])[0]))
    fns = []
    for cmd in a["cmd"]:
        if not bool(_vec(cmd["en"])[0]):
            continue
        tmp_dir = opr_filename_out(param, cmd["out_path"], "analysis_tmp")
        out_dir = os.path.dirname(opr_filename_out(param, cmd["out_path"]))
        for img, rows in enumerate(a["imgs"]):
            for wf_adc in [int(x) for x in _vec(cmd["wf_adcs"][img])]:
                wf, adc = int(rows[wf_adc - 1, 0]), int(rows[wf_adc - 1, 1])
                cat = {k: [] for k in ("gps_time", "lat", "lon", "elev", "roll", "pitch", "heading", "along_track",
                                       "surface", "nyquist_zone", "bad_rec", "DDC_dec", "raw_or_DDC", "DDC_freq_min",
                                       "DDC_freq_max")}
                Nt, t0, fc, dt = [], [], np.nan, np.nan
                coh_ave, coh_ave_mag, coh_ave_samples = [], [], []
                doppler = None
                noise = None
                for (r0, r1) in blocks:
                    noise = load(os.path.join(tmp_dir, f"coh_noise_wf_{wf}_adc_{adc}_{r0}_{r1}.mat"))
                    Nt.append(float(_vec(noise["Nt"])[0]))
                    t0.append(float(_vec(noise["t0"])[0]))
                    if not np.isnan(_vec(noise["fc"])[0]):
                        fc = float(_vec(noise["fc"])[0])
                    if not np.isnan(_vec(noise["dt"])[0]):
                        dt = float(_vec(noise["dt"])[0])
                    for k in cat:
                        cat[k].append(_vec(noise[k]))
                    coh_ave.append(noise["coh_ave"])
                    coh_ave_mag.append(noise["coh_ave_mag"])
                    coh_ave_samples.append(noise["coh_ave_samples"])
                    d = np.asarray(noise["doppler"], dtype=np.float32).reshape(-1, order="F")
                    if doppler is None:
                        doppler = d.reshape(-1, 1)
                    else:
                        if d.size != doppler.shape[0]:
                            # interp1(0:numel-1, doppler, linspace(0, numel-1, size(doppler_concat,1)).')
                            xq = np.linspace(0, d.size - 1, doppler.shape[0])
                            d = np.interp(xq, np.arange(d.size, dtype=float), d.astype(np.float64)).astype(np.float32)
                        doppler = np.hstack([doppler, d.reshape(-1, 1)])
                noise = dict(noise)
                noise["fc"] = np.array([[fc]])
                noise["dt"] = np.array([[dt]])
                noise["Nt"] = np.asarray(Nt, dtype=float).reshape(1, -1)
                noise["t0"] = np.asarray(t0, dtype=float).reshape(1, -1)
                for k, v in cat.items():
                    noise[k] = np.concatenate(v).reshape(1, -1)
                noise["coh_ave"] = _cell_row(coh_ave)
                noise["coh_ave_mag"] = _cell_row(coh_ave_mag)
                noise["coh_ave_samples"] = _cell_row(coh_ave_samples)
                noise["doppler"] = doppler
                noise["file_version"] = "1L" if bool(_vec(param.get("opr_file_lock", 0))[0]) else "1"
                noise["file_type"] = "analysis_noise"
                fn = os.path.join(out_dir, f"coh_noise_{param['day_seg']}_wf_{wf}_adc_{adc}.mat")
                savemat(fn, noise)
                fns.append(fn)
    return fns


def nanmean(A, axis):
    """Port of opr/matlab/utility/nanmean.m: sum of the non-NaN values over their count (NaN if none)."""
    A = np.array(A, copy=True)
    nn = np.sum(~np.isnan(A), axis=axis).astype(float)
    nn[nn == 0] = np.nan
    A[np.isnan(A)] = 0
    return np.sum(A, axis=axis) / nn


def collate_coh_noise(param, img_list=None):
    """Port of collate_coh_noise.m lines 18-300 and 315-665 for its defaults: method 'dft' with dft_corr_time inf
    (one complex constant per range bin), distance_weight from the analysis command (false here), min_samples 0.5 of
    block_ave, threshold_en true (OPR's default debug_plots include 'threshold_plot', which turns it on, lines 74-84,
    159-166). Writes CSARP_<out_path>/coh_noise_simp_<segment>_wf_W_adc_A.mat. Not ported: method 'firdec', reuse
    files, threshold_eval, the debug plots and JPEG files. Returns the file names written."""
    from .matfile import loadmat
    from .matwrite import savemat
    from .qlook import opr_filename_out
    from .array import _to_mat
    from .data_load import fir_dec_simple
    param = copy.deepcopy(param)
    a = param["analysis"]
    imgs = _imgs(a["imgs"]) if not _isempty(a.get("imgs")) else [np.array([[1.0, 1.0]])]
    c = param.setdefault("collate_coh_noise", {}) or {}
    param["collate_coh_noise"] = c
    if _isempty(c.get("imgs")):
        c["imgs"] = np.arange(1, len(imgs) + 1)
    if _isempty(c.get("cmd_idx")):
        c["cmd_idx"] = 1
    if _isempty(c.get("debug_plots")):
        c["debug_plots"] = ["cn_plot", "threshold_plot"]
    if not _isempty(c.get("method")) and any(str(m).lower() != "dft" for m in c["method"]):
        raise NotImplementedError("collate_coh_noise method other than 'dft'")
    c["method"] = ["dft"] * len(imgs)
    dct = c.get("dft_corr_time")
    if not _isempty(dct) and any(np.isfinite(_vec(x)[0]) for x in (dct if isinstance(dct, list) else [dct])):
        raise NotImplementedError("collate_coh_noise dft_corr_time other than inf")
    c["dft_corr_time"] = [np.inf] * len(imgs)
    if _isempty(c.get("in_path")):
        c["in_path"] = "analysis"
    if _isempty(c.get("min_samples")):
        c["min_samples"] = 0.5
    if _isempty(c.get("out_path")):
        c["out_path"] = c["in_path"]
    if _isempty(c.get("threshold_en")):
        c["threshold_en"] = False
    if "threshold_plot" in c["debug_plots"]:
        c["threshold_en"] = True
    if not _isempty(c.get("threshold_eval")):
        raise NotImplementedError("collate_coh_noise threshold_eval")
    if _isempty(c.get("threshold_fir_dec")):
        c["threshold_fir_dec"] = 10
    enable_threshold = bool(c["threshold_en"])
    in_dir = os.path.dirname(opr_filename_out(param, c["in_path"]))
    out_dir = os.path.dirname(opr_filename_out(param, c["out_path"], ""))
    fns = []
    for img in [int(x) for x in _vec(c["imgs"])]:
        for wf_adc in range(1, imgs[img - 1].shape[0] + 1):
            wf, adc = int(imgs[img - 1][wf_adc - 1, 0]), int(imgs[img - 1][wf_adc - 1, 1])
            noise = loadmat(os.path.join(in_dir, f"coh_noise_{param['day_seg']}_wf_{wf}_adc_{adc}.mat"))
            cmds = _cmds(noise["param_analysis"]["analysis"]["cmd"])
            cmd = cmds[int(_vec(c["cmd_idx"])[0]) - 1]
            min_samples = float(_vec(c["min_samples"])[0]) * float(_vec(cmd["block_ave"])[0])
            t0, Ntb, dt = _vec(noise["t0"]), _vec(noise["Nt"]), float(_vec(noise["dt"])[0])
            start_bins = np.sign(t0 / dt) * np.floor(np.abs(t0 / dt) + 0.5)       # MATLAB round
            stop_bins = start_bins + Ntb - 1
            start_bin, stop_bin = int(np.min(start_bins)), int(np.max(stop_bins))
            Nt = stop_bin - start_bin + 1
            ca = list(np.asarray(noise["coh_ave"], dtype=object).ravel(order="F"))
            cs = list(np.asarray(noise["coh_ave_samples"], dtype=object).ravel(order="F"))
            cm = list(np.asarray(noise["coh_ave_mag"], dtype=object).ravel(order="F"))
            bsz = [np.asarray(x).shape[1] if np.asarray(x).ndim == 2 else 1 for x in ca]
            bstart = np.concatenate([[0], np.cumsum(bsz[:-1])]).astype(int)        # 0-based
            gps = _vec(noise["gps_time"])
            Nx = gps.size
            bs = float(_vec(noise["param_analysis"]["analysis"]["block_size"])[0])
            recs = bs / 2 + bs * np.arange(Nx)                                      # line 283 (block_size, as OPR)
            Nx_dft = max(1, int(np.floor(Nx / np.inf + 0.5)))
            dft_freqs = np.fft.ifftshift(np.arange(-(Nx_dft // 2), (Nx_dft - 1) // 2 + 1))
            dft_freqs = dft_freqs[np.argsort(np.abs(dft_freqs), kind="stable")]
            dft_noise = np.zeros((Nt, Nx_dft), dtype=np.complex64)
            dw = c.get("distance_weight")
            if _isempty(dw) or (isinstance(dw, list) and len(dw) < img) or _isempty(dw[img - 1] if isinstance(dw, list) else dw):
                dw_img = bool(_vec(cmd.get("distance_weight", False))[0]) if not _isempty(cmd.get("distance_weight")) else False
            else:
                dw_img = bool(_vec(dw[img - 1] if isinstance(dw, list) else dw)[0])
            if enable_threshold:
                threshold = np.zeros(Nt)                              # line 306: zeros(Nt,1), per pair
            at = _vec(noise["along_track"])
            for b in range(start_bin, stop_bin + 1):
                bi = b - start_bin
                coh_bin = np.full(Nx, np.nan, dtype=np.complex128)
                coh_mag = np.full(Nx, np.nan)
                for k in range(len(ca)):
                    if start_bins[k] <= b <= stop_bins[k]:
                        r = b - int(start_bins[k])
                        sl = slice(bstart[k], bstart[k] + bsz[k])
                        if np.asarray(cs[k]).shape[0] == 0:
                            coh_bin[sl] = np.nan
                            coh_mag[sl] = np.nan
                        else:
                            tmp = np.asarray(ca[k])[r, :].astype(np.complex128)
                            tmp[np.asarray(cs[k])[r, :] < min_samples] = np.nan
                            coh_bin[sl] = tmp
                            coh_mag[sl] = np.asarray(cm[k], dtype=float)[r, :]
                if enable_threshold:
                    p2 = np.abs(coh_mag) ** 2
                    if Nx < int(_vec(c["threshold_fir_dec"])[0]):
                        threshold[bi] = lp(nanmean(p2.reshape(1, -1), axis=1))[0]
                    else:
                        fd = fir_dec_simple(p2.reshape(1, -1), int(_vec(c["threshold_fir_dec"])[0]))
                        threshold[bi] = np.min(lp(fd), axis=1)[0]
                for di, f in enumerate(dft_freqs):
                    mf = np.exp(1j * 2 * np.pi / Nx * f * np.arange(Nx))
                    if not dw_img or np.sum(at) < 10:
                        val = nanmean((np.conj(mf) * coh_bin).reshape(1, -1), axis=1)[0]
                    else:
                        raise NotImplementedError("collate_coh_noise distance_weight (lines 379-381)")
                    dft_noise[bi, di] = val
                    coh_bin = coh_bin - complex(dft_noise[bi, di]) * mf
            time = start_bin * dt + dt * np.arange(Nt).reshape(-1, 1)
            simp = {"gps_time": noise["gps_time"], "dt": noise["dt"], "fc": noise["fc"],
                    "recs": recs.reshape(1, -1), "start_bin": np.array([[float(start_bin)]]),
                    "param_collate_coh_noise": _to_mat(param), "dft_freqs": dft_freqs.astype(float).reshape(1, -1),
                    "dft_noise": dft_noise, "param_records": noise["param_records"],
                    "param_analysis": noise["param_analysis"]}
            if enable_threshold:
                simp["threshold"] = threshold.reshape(-1, 1)
                simp["threshold_time"] = time
            simp["file_version"] = "1L" if bool(_vec(param.get("opr_file_lock", 0))[0]) else "1"
            simp["file_type"] = "collate_coh_noise_simp"
            fn = os.path.join(out_dir, f"coh_noise_simp_{param['day_seg']}_wf_{wf}_adc_{adc}.mat")
            savemat(fn, simp)
            fns.append(fn)
    return fns
