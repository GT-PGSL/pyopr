"""Pulse compression: port of OPR's data_pulse_compress for pulsed radars, and MATLAB's resample.

Port of (OPR commit cae962a):
- opr/matlab/processing/data_pulse_compress.m, lines 1-20 and 389-440 (pulsed: digital down-conversion,
  matched filter, resampling), 1402-1418 (no pulse compression), 1669-1680 (truncation to wfs(wf).Nt),
  187-285 and 1446-1462 (coherent-noise removal 'analysis' with a 'dft' estimate, pulsed radars)
- opr/matlab/processing/collate_coh_noise_load.m (current file format only)

Branches not ported (NotImplementedError): deramp and stepped radars, pre-pulse-compression filters,
coherent-noise removal 'estimated', 'analysis' with a 'firdec' estimate or without pulse compression (the raw-
domain subtraction, lines 289-322), deconvolution, Doppler spike nulling.
As in OPR: the subtraction starts at bin 1, without noise.start_bin (line 1459).

MATLAB's resample(x, p, q) (Signal Processing Toolbox, R2024a/R2025b uniform path) is reproduced:
filter firls(L-1, [0 2fc 2fc 1], [1 1 0 0]) .* kaiser(L, 5), normalised to sum p, with L = 2*10*max(p,q)+1
and fc = 1/(2*max(p,q)); zero padding and delay as signal.internal.resample.ResampleParser; upfirdn.
For this filter design firls has the closed form 2*fc*sinc(2*fc*n) (bands touch, constant weights).

Precision: MATLAB multiplies single-precision data by double-precision factors in single precision, and its
FFTs of single data are single precision; the port does the same (complex64). resample works in double.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import math

import numpy as np
from scipy.signal import upfirdn
from scipy.special import i0

from . import fft as pfft
from .mfuncs import rat
from .records import opr_output_dir


def _s(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


def kaiser(n, beta):
    """MATLAB kaiser(n, beta) as a column."""
    bes = abs(i0(beta))
    odd = n % 2
    xind = (n - 1) ** 2
    m = (n + 1) // 2
    xi = np.arange(m) + 0.5 * (1 - odd)
    xi = 4 * xi ** 2
    w = i0(beta * np.sqrt(1 - xi / xind)) / bes
    w = np.abs(np.concatenate([w[m - 1:odd - 1 if odd else None:-1] if odd else w[::-1], w]))
    return w.reshape(-1, 1)


def _firls_lowpass(order, fc):
    """firls(order, [0 2fc 2fc 1], [1 1 0 0]) for even order, following MATLAB's firls computation."""
    if order % 2:
        raise NotImplementedError("odd firls order")
    Lh = order // 2
    k = np.arange(1, Lh + 1, dtype=float)
    F1 = fc  # MATLAB firls halves the band edges: 2*fc/2
    b0 = F1 * 1.0
    b = F1 * np.sinc(2 * k * F1)
    a = 4 * np.concatenate([[b0], b])
    a[0] = a[0] / 2
    return np.concatenate([a[Lh:0:-1] / 2, [a[0]], a[1:Lh + 1] / 2])


def resample_filter(p, q, n=10, beta=5.0):
    """Filter of MATLAB resample(x, p, q) with default N = 10, beta = 5, before padding (column)."""
    pqmax = max(p, q)
    fc = 1 / 2 / pqmax
    L = 2 * n * pqmax + 1
    h1 = _firls_lowpass(L - 1, fc).reshape(-1, 1) * kaiser(L, beta)
    return (p * h1 / np.sum(h1)).ravel()


def resample(x, p, q):
    """MATLAB resample(x, p, q) along the first dimension of x (double precision)."""
    p, q = rat(p / q, 1e-12)
    p, q = int(p), int(q)
    if p == 1 and q == 1:
        return np.array(x, copy=True)
    h0 = resample_filter(p, q)
    L = h0.size
    Lhalf = (L - 1) / 2
    nZeroBegin = int(math.floor(q - (Lhalf % q)))
    Lhalf = Lhalf + nZeroBegin
    delay = int(math.floor(math.ceil(Lhalf) / q))
    Lx = x.shape[0]
    lenH = L + nZeroBegin
    nZeroEnd = 0
    while math.ceil(((Lx - 1) * p + lenH + nZeroEnd) / q) - delay < math.ceil(Lx * p / q):
        nZeroEnd += 1
    h = np.zeros(nZeroBegin + L + nZeroEnd)
    h[nZeroBegin:nZeroBegin + L] = h0
    y = upfirdn(h, x, up=p, down=q, axis=0)
    lenY = int(math.ceil(Lx * p / q))
    return y[delay:delay + lenY]


def _coh_noise_load(param, hdr, wf, adc, w, pulse_comp):
    """Lines 187-285 with collate_coh_noise_load.m: the collated estimate of wf-adc (coh_noise_simp file in
    fileparts(opr_filename_out(param, coh_noise_arg.fn, ''))), rescaled for changes of ADC gain, system gain,
    channel equalisation and system delay since the analysis, and the record numbers of the loaded records
    (interp1 of the estimate's recs at hdr.gps_time, linear with extrapolation). Single precision as MATLAB."""
    import os
    from .matfile import loadmat
    from .qlook import opr_filename_out
    d = os.path.dirname(opr_filename_out(param, w["coh_noise_arg"]["fn"], ""))
    fn = os.path.join(d, f"coh_noise_simp_{param['day_seg']}_wf_{wf}_adc_{adc}.mat")
    print(f"  Loading coherent noise: {fn}")
    noise = loadmat(fn)
    pc = noise["param_collate_coh_noise"]["collate_coh_noise"]
    for key in ("method",):
        if isinstance(pc.get(key), str):
            raise NotImplementedError("old collate_coh_noise file format (collate_coh_noise_load.m update branch)")
    pa = noise["param_analysis"]
    cmds = pa["analysis"]["cmd"]
    cmds = list(np.asarray(cmds, dtype=object).ravel(order="F")) if isinstance(cmds, np.ndarray) else (cmds if isinstance(cmds, list) else [cmds])
    cmd = cmds[int(_s(pc["cmd_idx"])) - 1]
    gps = np.asarray(noise["gps_time"], dtype=float).ravel()
    imgs = pa["analysis"]["imgs"]
    imgs = [np.asarray(x, dtype=float).reshape(-1, 2) for x in (np.asarray(imgs, dtype=object).ravel(order="F") if isinstance(imgs, np.ndarray) and imgs.dtype == object else imgs)]
    img_idx = next((j for j, im in enumerate(imgs) if np.any((im[:, 0] == wf) & (im[:, 1] == adc))), None)
    if img_idx is None:
        raise ValueError("Could not find matching wf-adc pair in noise.param_analysis.analysis.imgs and therefore the collate_coh_noise.method cannot be verified.")
    methods = pc["method"]
    methods = [str(x) for x in (np.asarray(methods, dtype=object).ravel(order="F") if isinstance(methods, np.ndarray) else methods)]
    if methods[img_idx].lower() != "dft":
        raise NotImplementedError(f"collate_coh_noise method {methods[img_idx]} in the subtraction")
    if not pulse_comp or not bool(_s(cmd.get("pulse_comp", True))):
        raise NotImplementedError("coherent-noise subtraction in the raw domain (data_pulse_compress.m 289-322)")
    cn = np.array(noise["dft_noise"], dtype=np.complex64)
    if cn.ndim == 1:
        cn = cn.reshape(-1, 1)
    cn[~np.isfinite(cn)] = 0
    nw = pa["radar"]["wfs"][wf - 1]
    rx = int(np.asarray(param["radar"]["wfs"][wf - 1]["rx_paths"], dtype=float).ravel()[adc - 1])
    def v(x, i=None):
        a = np.asarray(x, dtype=float).ravel()
        return float(a[0] if a.size == 1 or i is None else a[i - 1])
    cn = cn * np.float32(10 ** ((v(nw["adc_gains_dB"], adc) - v(w["adc_gains_dB"], adc)) / 20))      # line 230
    sys_new = v(w["system_dB"]) if np.asarray(w["system_dB"]).size == 1 else v(w["system_dB"], rx)
    sys_old = v(nw["system_dB"]) if np.asarray(nw["system_dB"]).size == 1 else v(nw["system_dB"], rx)
    cn = cn * np.float32(10 ** ((sys_old - sys_new) / 20))                                            # line 249
    Nt = cn.shape[0]
    dt, fc = float(_s(noise["dt"])), float(_s(noise["fc"]))
    k = np.fft.ifftshift(np.arange(-(Nt // 2), (Nt - 1) // 2 + 1)).astype(float)
    freq = fc + 1 / (dt * Nt) * k
    pw = param["radar"]["wfs"][wf - 1]
    ce = 10 ** ((v(nw["chan_equal_dB"], rx) - v(pw["chan_equal_dB"], rx)) / 20) \
        * np.exp(1j * (v(nw["chan_equal_deg"], rx) - v(pw["chan_equal_deg"], rx)) / 180 * np.pi)       # lines 257-262
    cn = (cn * np.complex64(ce)).astype(np.complex64)
    dT = v(pw["Tsys"], rx) - v(nw["Tsys"], rx) + v(pw["time_correction"]) - v(nw["time_correction"])
    if dT != 0:                                                                                        # lines 268-281
        cn = pfft.ifft(pfft.fft(cn, axis=0) * np.exp(1j * 2 * np.pi * freq * dT).reshape(-1, 1).astype(np.complex64), axis=0)
    from .qlook import _interp1_linear_extrap
    recs = _interp1_linear_extrap(gps, np.asarray(noise["recs"], dtype=float).ravel(), np.asarray(hdr["gps_time"], dtype=float).ravel())
    return {"coh_noise": cn.astype(np.complex64), "dft_freqs": np.asarray(noise["dft_freqs"], dtype=float).ravel(),
            "Nx": gps.size, "recs": recs}


def data_pulse_compress(param, hdr, data):
    """Port of data_pulse_compress.m for pulsed radars. param.radar.wfs holds the merged waveform settings
    (with ref, time_raw, fc ...). data: list of (Nt, Nx, Nc) arrays. Returns (hdr, data, param)."""
    wfs = param["radar"]["wfs"]
    load = param["load"]
    if bool(_s(load["raw_data"])) and bool(_s(load["pulse_comp"])):
        raise ValueError("Pulse compression (param.load.pulse_comp) cannot be enabled with raw data loading (param.load.raw_data).")
    _, radar_type, _ = opr_output_dir(param["radar_name"])
    if radar_type != "pulsed":
        raise NotImplementedError(f"data_pulse_compress for {radar_type} radars")
    imgs = [np.asarray(x, dtype=float) for x in np.asarray(load["imgs"], dtype=object).ravel(order="F")]
    hdr.setdefault("time", [None] * len(imgs))
    hdr.setdefault("freq", [None] * len(imgs))
    pulse_comp = bool(_s(load["pulse_comp"]))
    for i, img in enumerate(imgs):
        wf = None
        for wf_adc in range(img.shape[0]):
            wf, adc = int(img[wf_adc, 0]), int(img[wf_adc, 1])
            w = wfs[wf - 1]
            noise = None
            if w["coh_noise_method"] == "analysis":
                noise = _coh_noise_load(param, hdr, wf, adc, w, pulse_comp)
            elif w["coh_noise_method"] == "estimated":
                raise NotImplementedError("coherent-noise removal 'estimated'")
            if bool(_s(w["deconv"]["en"])):
                raise NotImplementedError("deconvolution")
            if "DSN" in w and isinstance(w["DSN"], dict) and bool(_s(w["DSN"].get("en", 0))):
                raise NotImplementedError("Doppler spike nulling")
            if pulse_comp:
                bad = np.asarray(hdr["bad_rec"][i])[0, :, wf_adc]
                if np.any(bad == 0):
                    Nt_raw = int(_s(w["Nt_raw"]))
                    Nt_pc = int(_s(w["Nt_pc"]))
                    Nt = int(_s(w["Nt"]))
                    pad_length = int(_s(w["pad_length"]))
                    fc, DDC_freq = _s(w["fc"]), _s(w["DDC_freq"])
                    time_raw = np.asarray(w["time_raw"], dtype=float).reshape(-1, 1)
                    ref = np.asarray(w["ref"][0, adc - 1]).reshape(-1, 1)  # MATLAB wfs(wf).ref{adc}
                    ft_dec = np.asarray(w["ft_dec"], dtype=float).ravel()
                    if not np.iscomplexobj(data[i]):
                        data[i] = data[i].astype(np.complex64)
                    # MATLAB: single .* double is computed in single
                    ddc = np.exp(-1j * 2 * np.pi * (fc - DDC_freq) * time_raw).astype(np.complex64)
                    ref32 = ref.astype(np.complex64)
                    Nx = data[i].shape[1]
                    # blocks = unique(round(linspace(1, Nx+1, 8))) (MATLAB 1-based column boundaries)
                    edges = np.unique(np.floor(np.linspace(1, Nx + 1, 8) + 0.5).astype(int))
                    for b in range(len(edges) - 1):
                        cols = slice(edges[b] - 1, edges[b + 1] - 1)
                        blk = data[i][:Nt_raw, cols, wf_adc] * ddc
                        data[i][:Nt_raw, cols, wf_adc] = blk
                        tmp = blk.copy()
                        badc = bad[cols]
                        tmp[(~np.isfinite(tmp)) & (badc == 0)[None, :]] = 0
                        spec = pfft.fft(tmp, Nt_pc, axis=0) * ref32
                        tmp = np.roll(pfft.ifft(spec, axis=0), pad_length, axis=0)
                        data[i][:Nt, cols, wf_adc] = resample(tmp.astype(np.complex128), ft_dec[0], ft_dec[1]).astype(np.complex64)
                if wf_adc == 0:
                    hdr["time"][i] = w["time"]
                    hdr["freq"][i] = w["freq"]
            else:
                if wf_adc == 0:
                    hdr["time"][i] = w["time_raw"]
                    hdr["freq"][i] = w["freq_raw"]
            if noise is not None:
                # Lines 1452-1462: data(bin,:) - coh_noise(bin,k) * mf for bin = 1:Nt of the estimate
                if not np.iscomplexobj(data[i]):
                    data[i] = data[i].astype(np.complex64)
                cn = noise["coh_noise"]
                for k, f in enumerate(noise["dft_freqs"]):
                    mf = np.exp(1j * 2 * np.pi / noise["Nx"] * f * noise["recs"]).astype(np.complex64)
                    for b in range(cn.shape[0]):
                        data[i][b, :, wf_adc] = data[i][b, :, wf_adc] - cn[b, k] * mf
        if pulse_comp:
            any_good = any(np.any(np.asarray(hdr["bad_rec"][i])[0, :, k] == 0) for k in range(img.shape[0]))
            if any_good:
                data[i] = data[i][:int(_s(wfs[wf - 1]["Nt"])), :, :]
    return hdr, data, param
