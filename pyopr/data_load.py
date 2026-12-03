"""Raw-data loading: port of OPR's data_load and the file-list and record-index helpers it uses.

Port of (OPR commit cae962a):
- opr/matlab/processing/data_load.m, lines 8-942 (read records, presum, store; `load_raw`), lines 944-1091
  (corrections: counts to volts at the receiver input; `corrections`), lines 1093-1097 (record information).
  Lines 1099-1139 (trajectories) are task 01.06 (pyopr.trajectory).
- opr/matlab/opr_support/get_segment_file_list.m, lines computing base_dir (the folder of a board's files, line 219)
- opr/matlab/opr_support/opr_filename_data.m (relative base_dir branch)
- opr/matlab/processing/relative_rec_num_to_file_idx_vector.m (whole file)
- opr/matlab/utility/fir_dec.m, lines 34-63 (the simple averaging branch: fir_dec(data, dec))

Ported branch: file versions 402/403 (record_mode 0: fixed records, big-endian int16, four interleaved ADCs
per board), no dynamic quantization, no fast-time gain, no time-varying channel equalisation, no burst noise.
Others raise NotImplementedError.

Index notes: `rec` runs over MATLAB record positions 1..total_rec within the loaded block; records.offset is
(boards, records) as in MATLAB, so MATLAB records.offset(board_idx, rec) is records["offset"][board_idx-1,
rec-1]. Byte positions follow MATLAB's 1-based file_data indexing and are converted where bytes are sliced.
data{img} is a numpy array (Nt, Nx, Nc), float32 or complex64, with MATLAB's index order.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import math
import os
import sys

import numpy as np

from .mfuncs import fullfile
from .records import opr_output_dir


def _s(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


def fir_dec_simple(data, dec):
    """Port of fir_dec.m lines 34-63 for fir_dec(data, dec) with a scalar dec (mean of each dec samples)."""
    data = np.asarray(data)
    if dec < 1:
        return data
    dec = int(dec)
    if data.shape[0] == 1:
        n = data.shape[1] // dec
        return data[:, :n * dec].reshape(1, n, dec).mean(axis=2) if dec > 1 else data[:, :n].copy()
    raise NotImplementedError("fir_dec on matrices or columns")


def relative_rec_num_to_file_idx_vector(recs, relative_rec_num):
    """Port of relative_rec_num_to_file_idx_vector.m: 1-based file index of each record (records and
    relative_rec_num are MATLAB 1-based record numbers)."""
    rrn = np.asarray(relative_rec_num, dtype=float).ravel()
    recs = np.asarray(recs, dtype=float).ravel()
    # Same result as OPR's loop: the last file whose first record is <= rec (and at least file 1)
    idx = np.searchsorted(rrn[1:], recs, side="right") + 1
    return idx.astype(np.int64)


def opr_filename_data(param, base_fn):
    """Port of opr_filename_data.m for one file name (param holds data_path)."""
    if not base_fn:
        output_dir, _, _ = opr_output_dir(param["radar_name"])
        return os.path.join(param["data_path"], output_dir, param["season_name"], param["day_seg"][:8], "")
    if base_fn.startswith(os.sep):
        return os.path.join(base_fn, "")
    return os.path.join(param["data_path"], base_fn, "")


def segment_base_dir(param, board_idx):
    """base_dir of get_segment_file_list.m (folder of the board's raw files); board_idx is MATLAB 1-based."""
    f = param["records"]["file"]
    base_dir = f.get("base_dir", "") or ""
    bfn = f.get("board_folder_name", "") or ""
    if not isinstance(bfn, str):
        raise NotImplementedError("board_folder_name given as a cell array")
    boards = f.get("boards")
    boards = [""] if boards is None or (isinstance(boards, np.ndarray) and boards.size == 0) else \
        [str(b) for b in np.asarray(boards, dtype=object).ravel(order="F")]
    bfn = bfn.replace("%b", boards[board_idx - 1])
    # get_segment_file_list.m 219: MATLAB fullfile, so a board_folder_name with a leading '/' (as in many sheets
    # from 2013 on, e.g. '/20180422/%b') stays below base_dir
    d = fullfile(opr_filename_data(param, base_dir), bfn)
    return d.replace("\\", os.sep).replace("/", os.sep)


def _imgs_list(imgs):
    return [np.asarray(x, dtype=float) for x in np.asarray(imgs, dtype=object).ravel(order="F")]


def load_raw(param, records, states):
    """data_load.m lines 8-942: read every wf-adc pair of the block, presum, and store as single precision.
    Returns (hdr, data, wfs) before the corrections; hdr holds the fields of lines 19-33."""
    wfs = param["radar"]["wfs"]
    ver = int(_s(param["records"]["file"]["version"]))
    if ver not in (402, 403):
        raise NotImplementedError(f"data_load for file version {ver}")
    imgs = _imgs_list(param["load"]["imgs"])
    recs = np.asarray(param["load"]["recs"], dtype=float).ravel()
    presums = int(_s(param["load"]["presums"]))
    total_rec = int(recs[-1] - recs[0] + 1)
    Nx = total_rec // presums

    hdr = {"bad_rec": [], "nyquist_zone_hw": [], "nyquist_zone_signal": [], "DDC_dec": [], "DDC_freq": [],
           "Nt": [], "t0_raw": [], "t_ref": []}
    data, Nt, t0, t_ref, nz_hw, nz_sig, DDC_dec, DDC_freq = [], [], [], [], [], [], [], []
    for img in imgs:
        wf = int(abs(img[0, 0]))
        Nc = img.shape[0]
        data.append(None)  # MATLAB zeros(0,Nx,Nc,'single'); allocated when the first good record arrives
        hdr["bad_rec"].append(np.zeros((1, Nx, Nc), dtype=np.uint8))
        hdr["nyquist_zone_hw"].append(np.zeros((1, Nx), dtype=np.uint8))
        hdr["nyquist_zone_signal"].append(np.full((1, Nx), np.nan))
        hdr["DDC_dec"].append(np.ones((1, Nx)))
        hdr["DDC_freq"].append(np.zeros((1, Nx)))
        hdr["Nt"].append(np.zeros((1, Nx)))
        hdr["t0_raw"].append(np.zeros((1, Nx)))
        hdr["t_ref"].append(np.zeros((1, Nx)))
        nz_hw.append(np.zeros(presums))
        nz_sig.append(np.full(presums, np.nan))
        DDC_dec.append(np.ones(presums))
        DDC_freq.append(np.zeros(presums))
        Nt.append(_s(wfs[wf - 1]["Nt_raw"]) * np.ones(presums))  # wfs(wf).Nt_raw
        t0.append(np.zeros(presums))
        t_ref.append(np.zeros(presums))
    rows = [0] * len(imgs)  # current number of rows of data{img}

    # Endian mode (lines 59-88): file versions 402/403 are big endian
    endian = param["records"]["file"].get("endian", "")
    if endian not in ("big", "little"):
        endian = "big"
    dtype_s = np.dtype(">i2" if endian == "big" else "<i2")  # wfs(wf).sample_type 'int16' with byte order

    bit_mask = int(_s(param["load"]["bit_mask"]))
    raw_data = bool(_s(param["load"]["raw_data"]))
    offset = np.asarray(records["offset"], dtype=float)
    if offset.ndim == 3:
        raise NotImplementedError("records.offset with an ADC dimension")
    rbit = np.asarray(records["bit_mask"]).astype(np.int64)
    rnz_hw = np.asarray(records.get("nyquist_zone_hw", np.full((1, total_rec), np.nan)), dtype=float).ravel()
    rnz_sig = np.asarray(records.get("nyquist_zone_sig", np.full((1, total_rec), np.nan)), dtype=float).ravel()
    BAD = -2.0 ** 31

    for st in states:
        board_idx = int(_s(st["board_idx"]))
        sadc = np.asarray(st["adc"], dtype=float).ravel().astype(int)
        swf = np.asarray(st["wf"], dtype=float).ravel().astype(int)
        simg = np.asarray(st["img"], dtype=float).ravel().astype(int)
        swfadc = np.asarray(st["wf_adc"], dtype=float).ravel().astype(int)
        sweight = np.asarray(st["weight"], dtype=float).ravel()
        sreset = np.asarray(st["reset_sum"], dtype=float).ravel()
        n_ai = len(swf)
        sdata = [None] * n_ai
        file_data_last_file = None
        out_rec = 0
        num_accum = np.zeros(n_ai, dtype=int)
        num_presum_records = 0
        bo = offset[board_idx - 1]  # MATLAB records.offset(board_idx, :)
        bb = rbit[board_idx - 1]
        rrn = np.asarray(records["relative_rec_num"][0, board_idx - 1], dtype=float).ravel()
        rfn = records["relative_filename"][0, board_idx - 1]
        # tmp_recs = param.load.recs + [0 size(records.offset,2)-(1+diff(param.load.recs))]
        tmp_last = recs[-1] + (offset.shape[1] - (1 + (recs[-1] - recs[0])))
        file_idxs = relative_rec_num_to_file_idx_vector(np.arange(recs[0], tmp_last + 1), rrn)
        file_data = None
        file_data_offset = 0
        rec = 1
        while rec <= total_rec:
            # Load in a file (lines 175-241)
            file_idx = int(file_idxs[rec - 1])
            o = bo[rec - 1]
            if o == BAD or (bit_mask & int(bb[rec - 1])) or (file_idx < 2 and o < 0):
                file_idx = -1
            else:
                if file_data_last_file is not None:
                    pass  # part of the current record was loaded from the previous file
                elif o < 0:
                    file_idx = file_idx - 1
                fn_name = rfn[0, file_idx - 1] if isinstance(rfn, np.ndarray) else rfn[file_idx - 1]
                fn = os.path.join(segment_base_dir(param, board_idx), fn_name)
                print(f"  Open {fn}", file=sys.stderr)
                with open(fn, "rb") as fid:
                    if file_data_last_file is not None:
                        file_data_offset = o
                    elif o < 0:
                        file_data_offset = os.path.getsize(fn) + o
                        fid.seek(int(file_data_offset))
                    else:
                        file_data_offset = o
                        fid.seek(int(file_data_offset))
                    rest = np.frombuffer(fid.read(), dtype=np.uint8)
                file_data = rest if file_data_last_file is None else np.concatenate([file_data_last_file, rest])

            # Pull out records from this file (lines 243-935)
            while rec <= total_rec:
                o = bo[rec - 1]
                if o == BAD or (bit_mask & int(bb[rec - 1])) or (file_idx < 2 and o < 0):
                    pass  # bad record: nothing accumulated
                else:
                    if o < 0:
                        if file_data_last_file is None:
                            # record bridges into the next file: keep the end of this file (line 304)
                            n_keep = int(min(len(file_data), -o))
                            file_data_last_file = file_data[len(file_data) - n_keep:].copy()
                            break
                        else:
                            file_data_last_file = None
                    if file_idxs[rec - 1] > file_idx:
                        break
                    rec_offset = o - file_data_offset
                    for ai in range(n_ai):
                        adc, wf, img = sadc[ai], swf[ai], simg[ai]
                        w = wfs[wf - 1]
                        if bool(_s(w["quantization_to_V_dynamic"])):
                            raise NotImplementedError("dynamic quantization (file versions 407 etc.)")
                        if ver in (2, 3, 4, 5, 7, 8, 11, 415, 425, 417, 12):
                            raise NotImplementedError("record headers of this file version")
                        k = num_accum[ai]  # MATLAB num_accum(ai)+1, 1-based -> k 0-based
                        if not math.isnan(rnz_hw[rec - 1]):
                            nz_hw[img - 1][k] = rnz_hw[rec - 1]
                        nz_hw[img - 1][k] = nz_hw[img - 1][k] % 4
                        nz_sig[img - 1][k] = nz_hw[img - 1][0]
                        if not math.isnan(rnz_sig[rec - 1]):
                            nz_sig[img - 1][k] = rnz_sig[rec - 1]
                        if int(_s(w["record_mode"])) != 0:
                            raise NotImplementedError("record_mode other than 0")
                        adc_per_board = int(_s(w["adc_per_board"]))
                        sample_size = int(_s(w["sample_size"]))
                        cplx = int(_s(w["complex"]))
                        trim0 = int(_s(np.asarray(w["time_raw_trim"]).ravel()[0]))
                        # MATLAB start_bin is 1-based into file_data
                        start_bin = 1 + rec_offset + _s(w["offset"]) + trim0 * adc_per_board * sample_size
                        n_bytes = (1 + cplx) * int(Nt[img - 1][0]) * adc_per_board * sample_size
                        b0 = int(start_bin) - 1  # 0-based byte position
                        if b0 + n_bytes > len(file_data):
                            raise IndexError("record extends beyond the loaded file data")
                        tmp = np.frombuffer(file_data[b0:b0 + n_bytes].tobytes(), dtype=dtype_s).astype(np.float32)
                        if cplx:
                            raise NotImplementedError("complex samples")
                        adc_offset = (adc - 1) % adc_per_board
                        tmp = tmp[adc_offset::adc_per_board]  # MATLAB tmp(1+adc_offset : adc_per_board : end)
                        if ver == 408:
                            raise NotImplementedError("408 sample interleave")
                        if num_accum[ai] == 0:
                            sdata[ai] = tmp
                        else:
                            sdata[ai] = sdata[ai] + tmp
                        num_accum[ai] += 1
                num_presum_records += 1
                if num_presum_records >= presums:
                    out_rec += 1
                    for ai in range(n_ai):
                        wf, img, wf_adc = swf[ai], simg[ai], swfadc[ai]
                        w = wfs[wf - 1]
                        i = img - 1
                        na = num_accum[ai]
                        thr = _s(w["presum_threshold"])
                        bad = (na < num_presum_records * thr
                               or np.any(nz_hw[i][:na] != nz_hw[i][0])
                               or not np.array_equal(nz_sig[i][:na], nz_sig[i][0] * np.ones(na), equal_nan=True)
                               or np.any(DDC_dec[i][:na] != DDC_dec[i][0])
                               or np.any(DDC_freq[i][:na] != DDC_freq[i][0])
                               or Nt[i][0] <= 0
                               or np.any(Nt[i][:na] != Nt[i][0])
                               or np.any(t0[i][:na] != t0[i][0])
                               or np.any(t_ref[i][:na] != t_ref[i][0]))
                        bad_value = np.float32(_s(w["bad_value"]))
                        if bad:
                            hdr["Nt"][i][0, out_rec - 1] = 0
                            hdr["bad_rec"][i][0, out_rec - 1, wf_adc - 1] = 1
                            if data[i] is not None:
                                data[i][:, out_rec - 1, wf_adc - 1] = bad_value
                        else:
                            nt = int(Nt[i][0])
                            if data[i] is None:
                                data[i] = np.full((nt, Nx, imgs[i].shape[0]), bad_value, dtype=np.float32)
                                data[i][:, :, :] = bad_value
                                rows[i] = nt
                            elif rows[i] < nt:
                                pad = np.full((nt - rows[i], Nx, imgs[i].shape[0]), bad_value, dtype=np.float32)
                                data[i] = np.concatenate([data[i], pad], axis=0)
                                rows[i] = nt
                            val = np.float32(sweight[ai]) * sdata[ai] / np.float32(na)
                            if sreset[ai]:
                                data[i][:nt, out_rec - 1, wf_adc - 1] = val
                            else:
                                data[i][:nt, out_rec - 1, wf_adc - 1] += val
                            data[i][nt:, out_rec - 1, wf_adc - 1] = bad_value
                            hdr["nyquist_zone_hw"][i][0, out_rec - 1] = nz_hw[i][0]
                            hdr["nyquist_zone_signal"][i][0, out_rec - 1] = nz_sig[i][0]
                            hdr["DDC_dec"][i][0, out_rec - 1] = DDC_dec[i][0]
                            dfreq = _s(w["DDC_freq"])
                            hdr["DDC_freq"][i][0, out_rec - 1] = dfreq if math.isfinite(dfreq) else DDC_freq[i][0]
                            hdr["Nt"][i][0, out_rec - 1] = Nt[i][0]
                            hdr["t0_raw"][i][0, out_rec - 1] = t0[i][0]
                            hdr["t_ref"][i][0, out_rec - 1] = t_ref[i][0]
                            if np.any(np.isfinite(np.asarray(w["blank"], dtype=float))):
                                raise NotImplementedError("blanking (data_load.m lines 918-926)")
                    num_presum_records = 0
                    num_accum[:] = 0
                rec += 1
    for i, img in enumerate(imgs):
        if data[i] is None:
            data[i] = np.zeros((0, Nx, img.shape[0]), dtype=np.float32)
    return hdr, data, wfs


def corrections(param, hdr, data, wfs):
    """data_load.m lines 944-1091: counts to volts at the receiver input for each wf-adc pair."""
    if bool(_s(param["load"]["raw_data"])):
        return data
    _, radar_type, _ = opr_output_dir(param["radar_name"])
    imgs = _imgs_list(param["load"]["imgs"])
    pw = param["radar"]["wfs"]
    for i, img in enumerate(imgs):
        out = None
        for wf_adc in range(data[i].shape[2]):
            wf, adc = int(img[wf_adc, 0]), int(img[wf_adc, 1])
            p = pw[wf - 1]
            w = wfs[wf - 1]
            rx = np.asarray(p["rx_paths"], dtype=float).ravel()
            rxp = int(rx[adc - 1])  # MATLAB rx_paths(adc), itself a 1-based index
            if radar_type == "deramp":
                chan_equal = 1.0
            else:
                ce_dB = np.asarray(p["chan_equal_dB"], dtype=float).ravel()[rxp - 1]
                ce_deg = np.asarray(p["chan_equal_deg"], dtype=float).ravel()[rxp - 1]
                chan_equal = 10.0 ** (ce_dB / 20) * np.exp(1j * ce_deg / 180 * np.pi)
            q = np.asarray(w["quantization_to_V"], dtype=float).ravel()[adc - 1]
            g = np.asarray(w["adc_gains_dB"], dtype=float).ravel()[adc - 1]
            sysdb = np.asarray(w["system_dB"], dtype=float).ravel()
            sd = sysdb[0] if sysdb.size == 1 else sysdb[rxp - 1]
            mult = q / (10.0 ** (g / 20) * chan_equal * 10.0 ** (sd / 20))
            mult = np.complex64(mult) if np.iscomplexobj(mult) else np.float32(mult)  # MATLAB single(...)
            col = mult * data[i][:, :, wf_adc]
            if out is None:
                out = np.empty(data[i].shape, dtype=col.dtype)
            out[:, :, wf_adc] = col
            if bool(_s(w["gain_en"])):
                raise NotImplementedError("fast-time gain compensation (gain_en)")
            if w["chan_equal"]:
                raise NotImplementedError("time-varying channel equalisation (chan_equal)")
            if bool(_s(w["burst"]["en"])):
                raise NotImplementedError("burst noise removal")
        data[i] = out if out is not None else data[i]
    return data


def record_info(param, hdr, records):
    """data_load.m lines 1093-1097."""
    presums = int(_s(param["load"]["presums"]))
    hdr["gps_source"] = records["gps_source"]
    hdr["gps_time"] = fir_dec_simple(records["gps_time"], presums)
    hdr["surface"] = fir_dec_simple(records["surface"], presums)
    return hdr


def data_load(param, records, states):
    """Port of data_load.m: (hdr, data). param.radar.wfs must be the merged waveform settings
    (qlook_task.m line 285)."""
    hdr, data, wfs = load_raw(param, records, states)
    data = corrections(param, hdr, data, wfs)
    hdr = record_info(param, hdr, records)
    from .trajectory import data_load_trajectories  # task 01.06
    hdr = data_load_trajectories(param, hdr, records, wfs)
    return hdr, data
