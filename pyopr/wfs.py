"""Waveform set-up: port of OPR's data_load_wfs and wf_adc_to_board.

Port of (OPR commit cae962a):
- opr/matlab/processing/data_load_wfs.m, lines 8-826 (states and wfs) and 861-1173 (waveform offsets in each
  record), branches for file version 403 (MCoRDS3) and pulsed radars
- opr/matlab/processing/wf_adc_to_board.m, branch for file versions 402 and 403

Python conventions: `wf` and `adc` stay MATLAB's 1-based numbers (they are names of waveforms and ADCs, as in
the parameter sheet); list positions are wf-1 and adc-1 and every such conversion is marked. Column vectors are
numpy arrays of shape (n, 1), rows (1, n), as in MATLAB. The output follows pyopr's MATLAB value model
(pyopr.mvalue): wfs and states are StructArrays of dicts with OPR's field order.

Not ported (NotImplementedError): file versions other than 402/403 where they change the result (acords,
mcrds, snow/accum, Arena, UTIG, LDEO and others), deramp radars, reference functions from files (ref_fn),
time-domain windows (ft_wind_time), Doppler spike nulling (DSN), the global pc_hack.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import math

import numpy as np

from . import fft as pfft
from .mfuncs import FUNCTIONS, colon, mmod, rat, tukeywin_cont
from .mvalue import FunctionHandle, StructArray, empty, mat
from .records import opr_output_dir


def _has(d, name):
    """MATLAB isfield(d, name) && ~isempty(d.(name))."""
    if not isinstance(d, dict) or name not in d:
        return False
    v = d[name]
    if isinstance(v, np.ndarray):
        return v.size > 0
    if isinstance(v, (str, list)):
        return len(v) > 0
    return v is not None


def _scalar(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


def _fh(v):
    """The Python function for a MATLAB function handle from the parameter sheet."""
    if not isinstance(v, FunctionHandle):
        raise TypeError(f"expected a function handle, got {v!r}")
    if v.name not in FUNCTIONS:
        raise NotImplementedError(f"function @{v.name} is not ported")
    return FUNCTIONS[v.name]


def wf_adc_to_board(param, wf_adc_list):
    """Port of wf_adc_to_board.m, file versions 402/403: board = unique(floor((adc-1)/4)), board_idx = board+1.
    wf_adc_list: rows [wf adc] (MATLAB numbers). Returns (board, board_idx, profile) with board a list."""
    ver = int(_scalar(param["records"]["file"]["version"]))
    if ver not in (402, 403):
        raise NotImplementedError(f"wf_adc_to_board for file version {ver}")
    adcs = np.asarray(wf_adc_list, dtype=float).reshape(-1, 2)[:, 1]
    board = sorted(set(int(math.floor((a - 1) / 4)) for a in adcs))
    return board, [b + 1 for b in board], []


def _imgs_cells(imgs):
    """param.load.imgs as a list of images, each a list of multilook arrays (rows [wf adc]); MATLAB
    data_load_wfs.m lines 11-19 converts the non-multilook syntax the same way."""
    out = []
    for img in np.asarray(imgs, dtype=object).ravel(order="F"):
        if isinstance(img, np.ndarray) and img.dtype == object:
            out.append([np.asarray(x, dtype=float) for x in img.ravel(order="F")])
        else:
            out.append([np.asarray(img, dtype=float)])
    return out


def _new_state(board, board_idx):
    return {"board": mat(board), "board_idx": mat(board_idx), "adc": empty(), "wf": empty(),
            "mode": np.empty((0, 0), dtype=object), "subchannel": np.empty((0, 0), dtype=object),
            "wf_adc": empty(), "img": empty(), "ml_idx": empty(), "weight": empty(), "next": empty(),
            "reset_sum": empty()}


def _append(arr, value, dtype=float):
    """MATLAB x(end+1) = value on a row vector (an empty [] takes the class of the value)."""
    v = np.array([[value]], dtype=dtype)
    if arr.size == 0:
        return v
    return np.hstack([arr.astype(np.result_type(arr.dtype, dtype)), v])


def _append_cell(arr, value):
    """MATLAB c{end+1} = value on a row cell array."""
    out = np.empty((1, arr.size + 1), dtype=object)
    for i, x in enumerate(arr.ravel()):
        out[0, i] = x
    out[0, -1] = value
    return out


def _build_states(param, imgs):
    """data_load_wfs.m lines 21-165: boards to load and the per-board loading states."""
    wfs_p = param["radar"]["wfs"]
    ver = int(_scalar(param["records"]["file"]["version"]))
    board_list, board_idxs = [], []
    nxt = {}  # (wf, adc) -> next [wf adc] or None; MATLAB param.radar.wfs(wf).next(adc,1:2)
    for img in imgs:
        for ml in img:
            for row in ml:
                wf, adc = int(row[0]), int(row[1])
                b, bi, _ = wf_adc_to_board(param, row.reshape(1, 2))
                board_list += b
                board_idxs += bi
                p = wfs_p[wf - 1]  # MATLAB wfs(wf), 1-based
                if _has(p, "next"):
                    raise NotImplementedError("param.radar.wfs(wf).next chains (data_load_wfs.m lines 29-54)")
                nxt[(wf, adc)] = None
    # MATLAB [boards, unique_idxs] = unique(board_list): sorted, first occurrence of each
    boards = sorted(set(board_list))
    board_idx_of = {}
    for b, bi in zip(board_list, board_idxs):
        board_idx_of.setdefault(b, bi)
    # MATLAB unique returns the LAST occurrence index by default in old versions and the FIRST in newer
    # ones; board_idx is a function of board for versions 402/403, so the choice does not matter here.
    weight = {}  # MATLAB param.radar.wfs(wf).weight(adc)
    states = StructArray()
    for state_idx, b in enumerate(boards):
        st = _new_state(b, board_idx_of[b])
        for img_i, img in enumerate(imgs):
            for ml_i, ml in enumerate(img):
                for wf_adc_i, row in enumerate(ml):
                    wf, adc = int(row[0]), int(row[1])
                    board, _, _ = wf_adc_to_board(param, row.reshape(1, 2))
                    if board[0] != b:
                        continue
                    if ver in (9, 10, 103, 412):
                        raise NotImplementedError("Arena/data_map profiles")
                    mode_latch, subchannel = 0.0, 0.0
                    p = wfs_p[wf - 1]
                    if _has(p, "weight"):
                        raise NotImplementedError("param.radar.wfs(wf).weight from the sheet")
                    weight[(wf, adc)] = 1.0  # weight not specified: weight of one (lines 98-104)
                    st["adc"] = _append(st["adc"], adc)
                    st["wf"] = _append(st["wf"], wf)
                    st["mode"] = _append_cell(st["mode"], mat(mode_latch))
                    st["subchannel"] = _append_cell(st["subchannel"], mat(subchannel))
                    st["wf_adc"] = _append(st["wf_adc"], wf_adc_i + 1)  # MATLAB 1-based wf_adc
                    st["img"] = _append(st["img"], img_i + 1)
                    st["ml_idx"] = _append(st["ml_idx"], ml_i + 1)
                    st["weight"] = _append(st["weight"], weight[(wf, adc)])
                    st["reset_sum"] = _append(st["reset_sum"], 1.0)  # MATLAB: [] stays double when assigned true
        states.append(st)
    return states


def data_load_wfs(param, records):
    """Port of data_load_wfs.m: returns (wfs, states) for param (sheet + gRadar fields, param.load.imgs set)
    and records (records_load output)."""
    imgs = _imgs_cells(param["load"]["imgs"])
    states = _build_states(param, imgs)

    output_dir, radar_type, radar_name = opr_output_dir(param["radar_name"])
    radar = param["radar"]
    ver = int(_scalar(param["records"]["file"]["version"]))
    if ver in (405, 406, 410, 415, 425, 417, 12):
        raise NotImplementedError(f"data_load_wfs for file version {ver}")
    if radar_type != "pulsed":
        raise NotImplementedError(f"data_load_wfs for {radar_type} radars")
    rset = records["settings"]["wfs"]  # records.settings.wfs (struct array)
    rset = rset if isinstance(rset, StructArray) else StructArray([rset])

    adc_bits = _scalar(radar["adc_bits"]) if _has(radar, "adc_bits") else 0.0
    Vpp_scale = _scalar(radar["Vpp_scale"]) if _has(radar, "Vpp_scale") else 1.0
    if not _has(radar, "fs"):
        raise ValueError("param.radar.fs must be defined.")
    fs_radar = _scalar(radar["fs"])

    wfs = StructArray()
    for wf_i, p in enumerate(radar["wfs"]):
        wf = wf_i + 1  # MATLAB waveform number
        w = {}
        w["rx_paths"] = p["rx_paths"] if _has(p, "rx_paths") else mat(1.0)
        if _has(p, "adcs"):
            adcs = [int(a) for a in np.asarray(p["adcs"]).ravel()]
        else:
            # MATLAB adcs = find(~isnan(rx_paths)): 1-based positions
            adcs = [i + 1 for i, v in enumerate(np.asarray(w["rx_paths"], dtype=float).ravel()) if not np.isnan(v)]

        w["bad_value"] = p["bad_value"] if _has(p, "bad_value") else mat(0.0)
        w["DDC_dec"] = p["DDC_dec"] if _has(p, "DDC_dec") else mat(1.0)
        if _has(p, "DDC_dec_max"):
            w["DDC_dec_max"] = p["DDC_dec_max"]
            v = _scalar(w["DDC_dec_max"])
            if v % 1 != 0 or v < 1:
                raise ValueError(f"Invalid DDC_dec_max {v:g}.")
        else:
            w["DDC_dec_max"] = w["DDC_dec"]
        DDC_dec = _scalar(w["DDC_dec"])
        w["fs_raw"] = mat(fs_radar / DDC_dec)
        fs_raw = fs_radar / DDC_dec
        w["td_mean"] = p["td_mean"] if _has(p, "td_mean") else mat(3e-6)
        if not _has(p, "Tpd"):
            raise NotImplementedError("Tpd from the records file (data_load_wfs.m line 236-237)")
        w["Tpd"] = p["Tpd"]
        w["fLO"] = p["fLO"] if _has(p, "fLO") else mat(0.0)
        w["fmult"] = p["fmult"] if _has(p, "fmult") else mat(1.0)
        if not _has(p, "f0") or not _has(p, "f1"):
            raise NotImplementedError("f0/f1 from the records file")
        w["f0"] = p["f0"] * w["fmult"] + w["fLO"]
        w["f1"] = p["f1"] * w["fmult"] + w["fLO"]
        w["fmult"] = mat(1.0)
        w["fLO"] = mat(0.0)
        w["time_raw_trim"] = p["time_raw_trim"] if _has(p, "time_raw_trim") else (mat([0, 2]) if ver == 402 else mat([0, 0]))
        w["Tadc_adjust"] = p["Tadc_adjust"] if _has(p, "Tadc_adjust") else mat(0.0)
        trim0 = _scalar(w["time_raw_trim"][0, 0])
        if _has(p, "Tadc"):
            w["t0_raw"] = p["Tadc"] + w["Tadc_adjust"] + trim0 / fs_raw
        elif "t0" in rset[0]:
            src = rset[wf - 1] if len(rset) >= wf else rset[0]
            w["t0_raw"] = src["t0"] + w["Tadc_adjust"] + trim0 / fs_raw
        else:
            w["t0_raw"] = 0 + w["Tadc_adjust"] + trim0 / fs_raw
        w["t_ref"] = p["t_ref"] if _has(p, "t_ref") else mat(0.0)
        blank = p["blank"] if _has(p, "blank") else empty()
        if blank.size == 0:
            blank = mat([-np.inf, -np.inf])
        elif blank.size == 1:
            blank = np.hstack([blank.reshape(1, 1), mat(-np.inf)])
        w["blank"] = blank
        w["zero_pad"] = p["zero_pad"] if _has(p, "zero_pad") else mat(0.0)
        if _has(p, "ft_dec"):
            w["ft_dec"] = p["ft_dec"]
        else:
            num, den = rat(abs(_scalar(w["f1"]) - _scalar(w["f0"])) / fs_raw)
            w["ft_dec"] = mat([num, den])
        w["DDC_freq"] = p["DDC_freq"] if _has(p, "DDC_freq") else mat(0.0)
        w["DDC_NCO_delay"] = p["DDC_NCO_delay"] if _has(p, "DDC_NCO_delay") else mat(2.4e-6 - 2.88e-6)
        if _has(p, "presums"):
            w["presums"] = p["presums"]
        elif "presums" in rset[0]:
            w["presums"] = rset[wf - 1]["presums"]
        else:
            w["presums"] = mat(1.0)
        w["presum_threshold"] = p["presum_threshold"] if _has(p, "presum_threshold") else mat(0.5)
        if _has(p, "BW_window"):
            w["BW_window"] = p["BW_window"].reshape(1, -1)[:, 0:2]
        else:
            f0, f1 = _scalar(w["f0"]), _scalar(w["f1"])
            w["BW_window"] = mat([min(f0, f1), max(f0, f1)])
        trim_sum = float(np.sum(w["time_raw_trim"]))
        if "num_sam" in rset[0]:
            src = rset[wf - 1] if len(rset) >= wf else rset[0]
            w["Nt_raw"] = mat(_scalar(src["num_sam"]) - trim_sum)
        else:
            w["Nt_raw"] = mat(0.0)
        w["conjugate_on_load"] = p["conjugate"] if _has(p, "conjugate") else mat(0.0)
        w["ft_wind_time"] = p["ft_wind_time"] if _has(p, "ft_wind_time") else empty()
        w["ft_wind"] = p["ft_wind"] if _has(p, "ft_wind") else FunctionHandle("hanning")
        w["tukey"] = p["tukey"] if _has(p, "tukey") else mat(0.0)
        w["gain_en"] = p["gain_en"] if _has(p, "gain_en") else np.array([[False]])
        w["gain_dir"] = p["gain_dir"] if _has(p, "gain_dir") else ""
        w["nz_complex"] = p["nz_complex"] if _has(p, "nz_complex") else np.array([[False]])
        w["nz_trim"] = p["nz_trim"] if _has(p, "nz_trim") else np.empty((0, 0), dtype=object)
        ph = p.get("prepulse_H") if _has(p, "prepulse_H") else empty()
        ph = copy.deepcopy(ph) if isinstance(ph, dict) else {}
        out_ph = dict(ph)
        out_ph["type"] = ph["type"] if _has(ph, "type") else ""
        out_ph["dir"] = ph["dir"] if _has(ph, "dir") else "analysis"
        out_ph["fn"] = ph["fn"] if _has(ph, "fn") else "prepulse_H"
        w["prepulse_H"] = out_ph
        w["wf_ID_best"] = p["wf_ID_best"] if _has(p, "wf_ID_best") else np.array([[True]])
        w["coh_noise_method"] = p["coh_noise_method"] if _has(p, "coh_noise_method") else ""
        if w["coh_noise_method"] == "analysis":                # data_load_wfs.m lines 463-473
            arg = copy.deepcopy(p["coh_noise_arg"]) if (isinstance(p, dict) and "coh_noise_arg" in p) else {}
            if not isinstance(arg, dict):
                arg = {}
            if not _has(arg, "fn"):
                arg["fn"] = "analysis"
            w["coh_noise_arg"] = arg
        elif w["coh_noise_method"] == "estimated":
            raise NotImplementedError("coh_noise_method 'estimated' (data_load_wfs.m lines 474-490)")
        burst = copy.deepcopy(p["burst"]) if _has(p, "burst") else {}
        if not _has(burst, "en"):
            burst["en"] = np.array([[False]])
        if not _has(burst, "fn"):
            burst["fn"] = "analysis"
        w["burst"] = burst
        deconv = copy.deepcopy(p["deconv"]) if _has(p, "deconv") else {}
        if not _has(deconv, "en"):
            deconv["en"] = np.array([[False]])
        if not _has(deconv, "fn"):
            deconv["fn"] = "analysis"
        w["deconv"] = deconv
        for nm in ("chan_equal_dB", "chan_equal_deg", "Tsys"):
            if _has(p, nm):
                w[nm] = p[nm]
            else:
                v = np.zeros((1, max(adcs)))  # MATLAB x(adcs) = 0 on a new variable
                w[nm] = v
        w["chan_equal"] = p["chan_equal"] if _has(p, "chan_equal") else ""
        w["ref_fn"] = p["ref_fn"] if _has(p, "ref_fn") else ""
        w["tx_weights"] = p["tx_weights"] if _has(p, "tx_weights") else mat(1.0)
        w["system_dB"] = p["system_dB"] if _has(p, "system_dB") else mat(0.0)
        w["adc_gains_dB"] = p["adc_gains_dB"] if _has(p, "adc_gains_dB") else mat(0.0)
        if "DSN" in p and isinstance(p["DSN"], dict) and bool(np.asarray(p["DSN"].get("en", False)).ravel()[0]):
            raise NotImplementedError("Doppler spike nulling (DSN)")

        # Supporting variables (lines 578-581)
        f0, f1, Tpd = _scalar(w["f0"]), _scalar(w["f1"]), _scalar(w["Tpd"])
        w["chirp_rate"] = mat((f1 - f0) / Tpd)
        w["fc"] = mat((f1 + f0) / 2)

        # Quantization to voltage (lines 583-613)
        if _has(p, "bit_shifts"):
            bs = p["bit_shifts"]
            if bs.size == 1 and bs.size < max(adcs):
                bs = bs * np.ones((1, max(adcs)))
            w["bit_shifts"] = bs
        elif "bit_shifts" in rset[0]:
            src = rset[wf - 1] if len(rset) >= wf else rset[0]
            w["bit_shifts"] = src["bit_shifts"] * np.ones((1, max(adcs)))
        else:
            w["bit_shifts"] = 0 * np.ones((1, max(adcs)))
        if not _has(p, "quantization_to_V_dynamic"):
            dyn = ver in (3, 4, 5, 7, 8, 11, 407, 408) and not _has(p, "bit_shifts")
            w["quantization_to_V_dynamic"] = np.array([[dyn]])
        else:
            w["quantization_to_V_dynamic"] = p["quantization_to_V_dynamic"]
        w["quantization_to_V"] = Vpp_scale * 2.0 ** w["bit_shifts"] / (2 ** adc_bits * w["presums"])

        # Pulsed: time and frequency axes (lines 644-751)
        Nt_raw = int(_scalar(w["Nt_raw"]))
        t0_raw = _scalar(w["t0_raw"])
        DDC_freq = _scalar(w["DDC_freq"])
        dt = 1 / fs_raw
        w["time_raw"] = t0_raw + dt * np.arange(Nt_raw, dtype=float).reshape(-1, 1)
        nz0 = math.floor((f0 - DDC_freq) / fs_raw * 2)
        nz1 = math.floor((f1 - DDC_freq) / fs_raw * 2)
        df = fs_raw / Nt_raw
        if _has(p, "complex"):
            w["complex"] = p["complex"]
        else:
            w["complex"] = mat(0.0) if (nz0 == nz1 and DDC_dec == 1 and DDC_freq == 0) else mat(1.0)
        if not bool(_scalar(w["complex"])):
            fr = math.floor(nz0 / 2) * fs_raw + df * np.arange(Nt_raw, dtype=float).reshape(-1, 1)
            h = Nt_raw // 2
            if nz0 % 2:
                # Negative frequencies first (odd Nyquist zone): MATLAB freq_raw(1:floor(Nt/2))
                fr[:h] = fr[:h] - math.floor(nz0 / 2) * fs_raw - math.ceil(nz0 / 2) * fs_raw
            else:
                # MATLAB freq_raw(end-floor(Nt/2)+1:end)
                fr[Nt_raw - h:] = fr[Nt_raw - h:] - (nz0 / 2 + 1) * fs_raw - nz0 / 2 * fs_raw
            w["freq_raw"] = fr
        else:
            raise NotImplementedError("complex raw sampling (data_load_wfs.m lines 688-714)")

        Nt_ref = math.floor(Tpd * fs_raw) + 1
        pad_length = Nt_ref + int(_scalar(w["zero_pad"])) - 1
        Nt_pc = Nt_raw + pad_length
        fs_pc = fs_raw
        w["Nt_ref"] = mat(Nt_ref)
        w["pad_length"] = mat(pad_length)
        w["Nt_pc"] = mat(Nt_pc)
        w["fs_pc"] = mat(fs_pc)
        df = fs_pc / Nt_pc
        freq_bb = pfft.ifftshift(colon(-math.floor(Nt_pc / 2) * df, df, math.floor((Nt_pc - 1) / 2) * df).ravel()).reshape(-1, 1)
        fc = (f1 + f0) / 2
        w["freq_pc"] = fc + freq_bb
        dt = 1 / fs_pc
        w["time_pc"] = t0_raw - dt * pad_length + dt * np.arange(Nt_pc, dtype=float).reshape(-1, 1)

        ft_dec = np.asarray(w["ft_dec"], dtype=float).ravel()
        fs = fs_raw * ft_dec[0] / ft_dec[1]
        Nt = math.ceil(Nt_pc * ft_dec[0] / ft_dec[1])
        w["fs"] = mat(fs)
        w["Nt"] = mat(Nt)
        df = fs / Nt
        w["freq"] = fc + pfft.ifftshift(colon(-math.floor(Nt / 2) * df, df, math.floor((Nt - 1) / 2) * df).ravel()).reshape(-1, 1)
        dt = 1 / fs
        time = w["time_pc"][0, 0] + dt * np.arange(Nt, dtype=float).reshape(-1, 1)
        w["time"] = time  # MATLAB assigns wfs(wf).time before time_correction (field order)
        time_correction = dt - mmod(time[0, 0], dt)
        w["time_correction"] = mat(time_correction)
        w["time"] = time + time_correction

        # Pulsed: reference function (lines 753-824)
        BW = f1 - f0
        dt = 1 / fs_pc
        t = colon(0, dt, (Nt_pc - 1) * dt).reshape(-1, 1)
        ref = tukeywin_cont(t / Tpd - 0.5, _scalar(w["tukey"])) * np.exp(1j * 2 * np.pi * -BW / 2 * t + 1j * np.pi * _scalar(w["chirp_rate"]) * t ** 2)
        if not (isinstance(w["ft_wind_time"], np.ndarray) and w["ft_wind_time"].size == 0):
            raise NotImplementedError("ft_wind_time (data_load_wfs.m lines 759-761)")
        if w["ref_fn"]:
            raise NotImplementedError("reference functions from file (ref_fn, data_load_wfs.m lines 775-793)")
        ft_wind = _fh(w["ft_wind"])
        rx_paths = np.asarray(w["rx_paths"], dtype=float).ravel()
        Tsys = np.asarray(w["Tsys"], dtype=float).ravel()
        refs = np.empty((1, max(adcs)), dtype=object)
        for i in range(max(adcs)):
            refs[0, i] = empty()
        ref_windowed = np.zeros((1, max(adcs)), dtype=bool)
        freq_pc = w["freq_pc"]
        for adc in adcs:
            # MATLAB Tsys(rx_paths(adc)): rx_paths(adc) is a 1-based index into Tsys
            tsys = Tsys[int(rx_paths[adc - 1]) - 1]
            r = np.conj(pfft.fft(ref, Nt_pc, axis=0) * np.exp(-1j * 2 * np.pi * freq_pc * tsys))
            ref_windowed[0, adc - 1] = False
            if not ref_windowed[0, adc - 1]:
                freq = pfft.fftshift(freq_pc, axes=0)
                mask = pfft.ifftshift((freq >= w["BW_window"][0, 0]) & (freq <= w["BW_window"][0, 1]), axes=0).ravel()
                sub = r[mask, :]
                r[mask, :] = pfft.ifftshift(pfft.fftshift(sub, axes=0) * ft_wind(int(mask.sum())), axes=0)
                r[~mask, :] = 0
            r = r * np.exp(1j * 2 * np.pi * (freq_pc - freq_pc[0, 0]) * time_correction)
            tdr = pfft.ifft(r, axis=0)
            r = r / np.sum(np.conj(tdr) * tdr)  # MATLAB dot(a, a) for complex a
            refs[0, adc - 1] = r
        w["ref"] = refs
        w["ref_windowed"] = ref_windowed
        wfs.append(w)

    # Waveform offsets in each record (lines 861-1173), file versions 402/403
    rnum = [rset[i]["num_sam"] for i in range(len(rset))]
    for wf_i, w in enumerate(wfs):
        HEADER_SIZE, WF_HEADER_SIZE = 32, 8
        w["record_mode"] = mat(0.0)
        w["complex"] = mat(0.0)
        w["interleaved"] = mat(1.0)
        w["sample_size"] = mat(2.0)
        w["adc_per_board"] = mat(4.0)
        w["sample_type"] = "int16"
        if wf_i == 0:
            w["offset"] = mat(HEADER_SIZE + WF_HEADER_SIZE)
        else:
            prev = wfs[wf_i - 1]
            # MATLAB records.settings.wfs(wf-1).num_sam
            w["offset"] = prev["offset"] + (1 + w["complex"]) * w["sample_size"] * w["adc_per_board"] * rnum[wf_i - 1] + WF_HEADER_SIZE
    return wfs, states
