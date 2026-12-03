"""Array processing: receivers combined after SAR (standard and standardphase methods).

Port of (OPR commit cae962a):
- opr/matlab/processing/array_proc_methods.m, lines 1-40 (method integers)
- opr/matlab/processing/array_proc_method_str.m, lines 1-45
- opr/matlab/processing/array_proc.m, lines 173-640 (defaults, the nargin == 1 path), 649-829 (output bins and
  lines, channel equalisation, receiver window), 904-916 and 998-1063 (beams kept in Data, steering vectors per
  output line, snapshot lines at the data edges), 1140-1149 and 1268-1315 (standard and standardphase), 3569-3583
  and 3669 (output)
- opr/matlab/processing/array_proc_sv.m, lines 60-110 (ideal steering vectors; the LUT correction is not ported)
- opr/matlab/utility/boxcar.m

Phase-preserving methods (decision 2026-11-09): array_proc.m lines 276, 296 and 306 hold the rules for
phase-preserving methods (method integers from 2^8 to 2^16): a blank line_rng defaults to 0, and a non-zero bin_rng or
line_rng stops with an error. pyopr applies these rules as the comments in array_proc.m describe, with the test
`any(method_integer >= 2^8 & method_integer < 2^16)` and OPR's own error messages; MATLAB OPR cae962a, whose test reads
`any(method_integer) >= 2^8 && any(method_integer) < 2^16`, goes on in these cases. Outputs for CReSIS's settings
(line_rng 0, bin_rng 0) are the same.

- opr/matlab/processing/array_proc.m, lines 396-412 (DCM defaults), 1034-1042 and 1279-1287 (covariance window at the
  data edges), 1317-1366 (MVDR, one multilook entry)

Not ported (NotImplementedError): every method other than standard, standardphase and mvdr; MVDR with more than one
multilook entry (1333-1345, 1367-1385); Nsubband > 1, sv_model
'lookup_table', bin_restriction, layerData_folder / layer_name, doa_seq, moe_en, surf_sar surface angles,
ignored_img_idx.

Precision: as MATLAB, the combination runs in double precision (array_task loads the SAR step's complex double
fk_data; the window and steering vectors are double); the per-line result is held in a double array (739) and
stored into the single output arrays (718-721, 743-744).

Index notes: param.array_proc.lines and .bins hold MATLAB 1-based numbers; arrays are 0-based NumPy arrays.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import os
import re

import numpy as np

from .mfuncs import hanning
from .mvalue import FunctionHandle
from .qlook import _isempty, _mround, merge_structs

# array_proc_methods.m
STANDARD_METHOD = 0
MVDR_METHOD = 1
MVDR_ROBUST_METHOD = 2
MUSIC_METHOD = 3
EIG_METHOD = 4
RISR_METHOD = 5
GEONULL_METHOD = 6
GSLC_METHOD = 7
STANDARDPHASE_METHOD = 2 ** 8 + STANDARD_METHOD
GEONULLPHASE_METHOD = 2 ** 8 + GEONULL_METHOD
DOA_METHOD_THRESHOLD = 2 ** 16
MUSIC_DOA_METHOD = 2 ** 16 + 3
MLE_METHOD = 2 ** 16 + 7
DCM_METHOD = 2 ** 16 + 8
PF_METHOD = 2 ** 16 + 9
WBMLE_METHOD = 2 ** 16 + 10
SNAPSHOT_METHOD_THRESHOLD = 2 ** 17
SNAPSHOT_METHOD = 2 ** 17 + 1

_METHOD_STR = {STANDARD_METHOD: "standard", STANDARDPHASE_METHOD: "standardphase", MVDR_METHOD: "mvdr",
               MVDR_ROBUST_METHOD: "mvdr_robust", MUSIC_METHOD: "music", EIG_METHOD: "eig", RISR_METHOD: "risr",
               GEONULL_METHOD: "geonull", GEONULLPHASE_METHOD: "geonullphase", GSLC_METHOD: "gslc",
               MUSIC_DOA_METHOD: "music_doa", MLE_METHOD: "mle", DCM_METHOD: "dcm", PF_METHOD: "pf",
               SNAPSHOT_METHOD: "snapshot"}
_PORTED = (STANDARD_METHOD, STANDARDPHASE_METHOD, MVDR_METHOD)

C_LIGHT_SV = 2.997924580003452e+08    # array_proc_sv.m line 73 (not physical_constants)

ERR_BIN_RNG = ("Array processing method param.array.method includes a phase preserving method. No multilooking is "
               "allowed so param.array.bin_rng must be [0].")
ERR_LINE_RNG = ("Array processing method param.array.method includes a phase preserving method. No multilooking is "
                "allowed so param.array.line_rng must be [0].")


def array_proc_method_str(method_int):
    """Port of array_proc_method_str.m."""
    if method_int not in _METHOD_STR:
        raise ValueError(f"Invalid method integer ({method_int})")
    return _METHOD_STR[method_int]


def boxcar(n):
    """Port of opr/matlab/utility/boxcar.m: ones(N,1)."""
    return np.ones((int(n), 1))


WINDOWS = {"hanning": hanning, "boxcar": boxcar}


def _vec(v):
    return np.asarray(v, dtype=float).ravel()


def _method_integers(method):
    """array_proc.m lines 176-243: method names (regexpi, in OPR's order) or integers, then intersect(..., 'stable')
    with the known methods."""
    if _isempty(method):
        ints = [STANDARD_METHOD]
    elif isinstance(method, str):
        ints = []
        tests = [(r"^standard$|period", STANDARD_METHOD), ("standardphase", STANDARDPHASE_METHOD),
                 ("mvdr", MVDR_METHOD), ("mvdr_robust", MVDR_ROBUST_METHOD), ("music", MUSIC_METHOD),
                 ("eig", EIG_METHOD), ("risr", RISR_METHOD), ("geonull", GEONULL_METHOD),
                 ("geonullphase", GEONULLPHASE_METHOD), ("gslc", GSLC_METHOD), ("music_doa", MUSIC_DOA_METHOD),
                 ("mle", MLE_METHOD), ("dcm", DCM_METHOD), ("pf", PF_METHOD), ("snapshot", SNAPSHOT_METHOD)]
        for pat, val in tests:
            if re.search(pat, method, flags=re.IGNORECASE):
                ints.append(val)
    else:
        ints = [int(x) for x in _vec(method)]
    known = set(_METHOD_STR)
    out = []
    for m in ints:                                   # intersect(..., 'stable'): first occurrences, unique
        if m in known and m not in out:
            out.append(m)
    if not out:
        raise ValueError("No valid method selected in param.array.method")
    return ints, out


def _phase_preserving(method_integer):
    """The phase-preserving test of array_proc.m 276, 296, 306, as its comments describe (see the module
    docstring): any(method_integer >= 2^8 & method_integer < 2^16)."""
    return any(2 ** 8 <= m < 2 ** 16 for m in method_integer)


def array_proc_sv(fc, yAnt, zAnt, sv_arg):
    """Port of array_proc_sv.m lines 60-110 (sv_model 'ideal'; LUT empty). sv_arg is a dict with 'theta'
    (radians) or an integer Nsv. Returns (theta, sv) with theta a row (1, Nsv) and sv (Nc, Nsv); with yAnt None
    only theta is returned (nargout < 2)."""
    k = 4 * np.pi * fc / C_LIGHT_SV
    if isinstance(sv_arg, dict):
        theta = _vec(sv_arg["theta"]).reshape(1, -1)
        ky = k * np.sin(theta)
        kz = k * np.cos(theta)
    else:
        Nsv = int(sv_arg)
        dNsv = 2 / Nsv
        m = np.concatenate([np.arange(0, (Nsv - 1) // 2 + 1), np.arange(-(Nsv // 2), 0)]).astype(float)
        ky = dNsv * k * m.reshape(1, -1)
        kz = np.sqrt(k ** 2 - ky ** 2)
        theta = np.arctan2(ky, kz)
    if yAnt is None:
        return theta
    yAnt = _vec(yAnt).reshape(-1, 1)
    zAnt = _vec(zAnt).reshape(-1, 1)
    sv = np.sqrt(1 / yAnt.shape[0]) * np.exp(1j * (-zAnt @ kz + yAnt @ ky))
    return theta, sv


def array_proc_defaults(param):
    """Port of array_proc.m lines 173-640 (array_proc(param) with one argument): fills param['array'] defaults.
    Returns (param, theta) with theta the steering angles in radians (row). The phase-preserving rules are applied
    as array_proc.m's comments describe (see the module docstring)."""
    param = copy.deepcopy(param)
    a = param.setdefault("array", {})
    method_integer, a["method"] = _method_integers(a.get("method"))
    for m in a["method"]:
        if m not in _PORTED:
            raise NotImplementedError(f"array_proc method {array_proc_method_str(m)} (array_proc.m; only standard, "
                                      "standardphase and mvdr are ported)")
    if isinstance(a.get("method_str"), str) and "snapshot" in a.get("method_str"):
        raise NotImplementedError("snapshot method (array_proc.m 229-235)")
    if _isempty(a.get("Nsrc")):
        a["Nsrc"] = 1
    if _isempty(a.get("bin_restriction")):
        a["bin_restriction"] = np.zeros((0, 0))
    # .bin_rng (270-281)
    if _isempty(a.get("bin_rng")):
        a["bin_rng"] = 0
    br = _vec(a["bin_rng"])
    if np.max(br) % 1 != 0:
        raise ValueError("param.array.bin_rng must only contain integers.")
    if _phase_preserving(method_integer) and np.any(br != 0):
        raise ValueError(ERR_BIN_RNG)
    a["bin_rng"] = np.arange(-np.max(br), np.max(br) + 1)
    if _isempty(a.get("dbin")):
        a["dbin"] = 1
    # .line_rng (295-310)
    if _isempty(a.get("line_rng")):
        a["line_rng"] = 0 if _phase_preserving(method_integer) else np.arange(-5, 6)
    lr = _vec(a["line_rng"])
    if np.max(lr) % 1 != 0:
        raise ValueError("param.array.line_rng must only contain integers.")
    if _phase_preserving(method_integer) and np.any(lr != 0):
        raise ValueError(ERR_LINE_RNG)
    a["line_rng"] = np.arange(-np.max(lr), np.max(lr) + 1)
    # .dline (315-317): round(length/2), as OPR computes (its comment says (N-1)/2)
    if _isempty(a.get("dline")):
        a["dline"] = int(_mround(len(a["line_rng"]) / 2))
    if _isempty(a.get("diag_load")):
        a["diag_load"] = 0
    # Lines 343-387: DOA defaults (stored as OPR stores them; not used by standard, standardphase, mvdr)
    if _isempty(a.get("doa_constraints")):
        from .mvalue import StructArray
        a["doa_constraints"] = StructArray({"method": "fixed", "init_src_limits": np.array([[-90.0, 90.0]]),
                                            "src_limits": np.array([[-90.0, 90.0]])}
                                           for _ in range(int(_vec(a["Nsrc"])[0])))
    if _isempty(a.get("doa_init")):
        a["doa_init"] = "grid"
    if _isempty(a.get("doa_seq")):
        a["doa_seq"] = False
    if _isempty(a.get("doa_theta_guard")):
        a["doa_theta_guard"] = 1.5
    if bool(_vec(a["doa_seq"])[0]):
        raise NotImplementedError("param.array.doa_seq (array_proc.m 362-379, 1130-1138)")
    if _isempty(a.get("last_fprintf_time_delay")):
        a["last_fprintf_time_delay"] = 60
    if _isempty(a.get("DCM")):
        a["DCM"] = {}
    if _isempty(a["DCM"].get("bin_rng")):
        a["DCM"]["bin_rng"] = a["bin_rng"]
    if _isempty(a["DCM"].get("line_rng")):
        a["DCM"]["line_rng"] = a["line_rng"]

    for f, v in (("moe_en", False), ("moe_simulator_en", False)):
        if _isempty(a.get(f)):
            a[f] = v
    if a["moe_simulator_en"] or a["moe_en"]:
        raise NotImplementedError("model-order estimation (array_proc.m 417-429, 756-810)")
    # .sv_dielectric, .sv_fh, .theta / .Nsv (450-470)
    if _isempty(a.get("sv_dielectric")):
        a["sv_dielectric"] = 1
    if _isempty(a.get("sv_fh")):
        a["sv_fh"] = FunctionHandle("array_proc_sv")
    if a["sv_fh"].name != "array_proc_sv":
        raise NotImplementedError(f"steering-vector function {a['sv_fh'].name}")
    if not _isempty(a.get("theta")):
        a["Nsv"] = _vec(a["theta"]).size
        theta = _vec(a["theta"]).reshape(1, -1) / 180 * np.pi
    else:
        if _isempty(a.get("Nsv")):
            a["Nsv"] = 1
        a["Nsv"] = int(_vec(a["Nsv"])[0])
        theta = np.fft.fftshift(array_proc_sv(1, None, None, a["Nsv"]), axes=1)
    if _isempty(a.get("Nsubband")):
        a["Nsubband"] = 1
    if int(_vec(a["Nsubband"])[0]) != 1:
        raise NotImplementedError("param.array.Nsubband > 1 (array_proc.m 896-898)")
    if _isempty(a.get("theta_rng")):
        a["theta_rng"] = np.array([0.0, 0.0])
    # .tomo_en (492-498): param.array.method >= threshold on a vector is true only if all elements are
    if _isempty(a.get("tomo_en")):
        a["tomo_en"] = bool(all(m >= DOA_METHOD_THRESHOLD for m in a["method"]) or a["Nsv"] > 1)
    # .window (503-505): boxcar by default (the comment in OPR says hanning)
    if _isempty(a.get("window")):
        a["window"] = FunctionHandle("boxcar")
    if a["window"].name not in WINDOWS:
        raise NotImplementedError(f"receiver window {a['window'].name}")
    if "ignored_img_idx" not in a:                                     # lines 510-512
        a["ignored_img_idx"] = np.zeros((0, 0))
    if not _isempty(a.get("ignored_img_idx")):
        raise NotImplementedError("param.array.ignored_img_idx (array_proc.m 922-926)")
    if _isempty(a.get("debug_plots")):                                 # lines 521-531
        a["debug_plots"] = 0
    for f in ("layerData_folder", "layer_name"):
        if _isempty(a.get(f)):
            a[f] = ""
        if not _isempty(a.get(f)):
            raise NotImplementedError(f"param.array.{f} (array_proc.m 929-962)")
    if _isempty(a.get("sv_model")):
        a["sv_model"] = "ideal"
    if _isempty(a.get("process_training_override_flag")):              # lines 537-539
        a["process_training_override_flag"] = False
    if a["sv_model"].lower() != "ideal":
        raise NotImplementedError("sv_model 'lookup_table' (array_proc.m 542-638)")
    return param, theta


def _max_nan(S, cols):
    """MATLAB [m, i] = max(S(:, cols), [], 2) row by row: NaN ignored unless the whole row is NaN (then NaN, index
    1); complex compared by abs (ties by angle, which do not occur in practice). Returns (m, i) with i 0-based in
    cols."""
    sub = S[:, cols]
    key = np.abs(sub) if np.iscomplexobj(sub) else sub.astype(float)
    key = np.where(np.isnan(key), -np.inf, key)
    idx = np.argmax(key, axis=1)
    m = sub[np.arange(sub.shape[0]), idx]
    allnan = np.all(np.isnan(np.abs(sub)), axis=1)
    idx[allnan] = 0
    return m, idx


def _dcm_ml_match(a):
    """array_proc.m lines 407-412: does the covariance use the multilook snapshots? (DCM ranges are used as given,
    not made symmetric.)"""
    dbr, dlr = _vec(a["DCM"]["bin_rng"]), _vec(a["DCM"]["line_rng"])
    return bool(dbr.size == _vec(a["bin_rng"]).size and np.all(dbr == _vec(a["bin_rng"]))
                and dlr.size == _vec(a["line_rng"]).size and np.all(dlr == _vec(a["line_rng"])))


def _snapshots(d, rows, cols):
    """MATLAB double(din(rows, cols, :, :, :)) reshaped [numel(rows)*numel(cols)*Na*Nb, Nc] (column-major), for a
    batch of bins: rows (Nbin_out, Nr) data rows (0-based), cols the data lines (0-based). Returns (Nbin_out, K, Nc)."""
    blk = d[:, cols][rows]                                         # (Nbin_out, Nr, Nl, Na, Nb, Nc)
    nb = blk.shape[0]
    return np.transpose(blk, (0, 5, 1, 2, 3, 4)).reshape(nb, blk.shape[-1], -1, order="F").transpose(0, 2, 1)


def _mvdr_line(d, sv, bins0, bin_rng, line_rng, rline, DCM_line_rng, DCM_bin_rng, diag_load, match):
    """Port of array_proc.m lines 1317-1366 for one output line and one multilook entry: MVDR power of every output
    bin and steering vector, (Nsv, Nt_out) double. bins0: 0-based data rows of the output bins."""
    Nt, Nc = d.shape[0], d.shape[-1]
    Nsv = sv.shape[1]
    Nt_out = bins0.size
    S = np.zeros((Nsv, Nt_out))
    cols = (rline - 1 + line_rng).astype(int)
    if match:
        # Lines 1319-1347: dataSample [K, Nc]; Rxx = 1/K * (dataSample' * dataSample); P = 1/(s.' Rinv conj(s)), the
        # sum rounded to single per term (single(real(...))) and stored in the double Sarray.
        X = _snapshots(d, bins0[:, None] + bin_rng[None, :].astype(int), cols)            # (Nt_out, K, Nc)
        R = np.einsum("bkc,bkd->bcd", np.conj(X), X) / X.shape[1]
        R = R + diag_load * (np.sqrt(np.mean(np.abs(R) ** 2, axis=(1, 2)))[:, None, None] * np.eye(Nc))
        Rinv = np.linalg.inv(R)
        for f in range(Nsv):
            q = np.einsum("c,bcd,d->b", sv[:, f], Rinv, np.conj(sv[:, f]))
            S[f, :] = np.real(q).astype(np.float32).astype(np.float64)
        return 1.0 / S
    # Lines 1348-1366: covariance from the DCM snapshots, bins clipped at the fast-time edges (1279-1287)
    dcols = (rline - 1 + DCM_line_rng).astype(int)
    Xo = _snapshots(d, bins0[:, None] + bin_rng[None, :].astype(int), cols)              # (Nt_out, K, Nc)
    groups = {}
    for i, b in enumerate(bins0 + 1):                                                    # MATLAB 1-based bin
        if b + DCM_bin_rng[0] < 1:
            r = tuple(range(1 - b, DCM_bin_rng[-1] + 1))
        elif b + DCM_bin_rng[-1] > Nt:
            r = tuple(range(DCM_bin_rng[0], Nt - b + 1))
        else:
            r = tuple(DCM_bin_rng)
        groups.setdefault(r, []).append(i)
    for r, idx in groups.items():
        idx = np.asarray(idx)
        rows = bins0[idx][:, None] + np.asarray(r, dtype=int)[None, :]
        Y = _snapshots(d, rows, dcols)                                                   # (n, K_D, Nc)
        # dataSample.' is (Nc, K_D); Rxx = 1/K_D * (dataSample * dataSample')
        R = np.einsum("bkc,bkd->bcd", Y, np.conj(Y)) / Y.shape[1]
        R = R + diag_load * (np.sqrt(np.mean(np.abs(R) ** 2, axis=(1, 2)))[:, None, None] * np.eye(Nc))
        Rinv = np.linalg.inv(R)
        for f in range(Nsv):
            w = np.einsum("c,bcd->bd", np.conj(sv[:, f]), Rinv)                        # sv' * Rxx_inv
            num = np.mean(np.abs(np.einsum("bd,bkd->bk", w, Xo[idx])) ** 2, axis=1)
            S[f, idx] = num / np.abs(w @ sv[:, f]) ** 2
    return S


def array_proc(param, din):
    """Port of array_proc.m (two-argument call) for the standard and standardphase methods.

    din: list over multilook entries of arrays (Nt, Nx, Na, Nb, Nc), complex128 (array_task's data from the SAR
    step's complex double fk_data).
    param['array_proc'] holds: 'bin0', 'chan_equal' (list per multilook entry, length Nc), 'fcs' (list per multilook
    entry of lists per wf-adc of dicts with 'pos' (3, Nx) and 'roll'), 'wfs' (dict with 'fc'), and optional 'lines'
    (MATLAB 1-based [first, last]).
    Returns (param, dout) with dout = {'img': (Nt_out, Nx_out) single, 'theta': (Nt_out, Nx_out) single, and
    'tomo': {'img': (Nt_out, Nsv, Nx_out), 'theta': (Nsv, 1)} when tomo_en}, the first method's output (line 3669).
    """
    param, theta = array_proc_defaults(param)
    Nt, Nx, Na, Nb, Nc = din[0].shape
    ap = param.setdefault("array_proc", {})
    if not _isempty(ap.get("bin_restriction")):
        raise NotImplementedError("param.array_proc.bin_restriction (array_proc.m 670-678)")
    if _isempty(ap.get("chan_equal")):
        ap["chan_equal"] = [np.ones(Nc) for _ in din]
    a = param["array"]
    bin_rng = a["bin_rng"]
    dbin = int(_vec(a["dbin"])[0])
    # Output bins (694-697); MATLAB 1-based. The offset can reach dbin (here 1) and drop the first bin, as OPR.
    bin_dt_align_offset = _mround(np.mod(float(_vec(ap["bin0"])[0]) - np.min(bin_rng), dbin))
    ap["bins"] = np.arange(bin_dt_align_offset + 1 - np.min(bin_rng), Nt - np.max(bin_rng) + 1, dbin)
    Nt_out = ap["bins"].size
    # Output lines (702-709); MATLAB 1-based
    dline = int(_vec(a["dline"])[0])
    if _isempty(ap.get("lines")):
        ap["lines"] = np.arange(1 - np.min(a["line_rng"]), Nx - np.max(a["line_rng"]) + 1, dline)
    else:
        lines = _vec(ap["lines"])
        ap["lines"] = np.arange(lines[0], lines[-1] + 1, dline)
    Nx_out = ap["lines"].size
    cfg = merge_structs(a, ap)
    methods = a["method"]
    Nsv = a["Nsv"]
    tout = {}
    for m_int in methods:
        m = array_proc_method_str(m_int)
        tout[m] = {"img": np.full((Nt_out, Nx_out), np.nan, dtype=np.float32),
                   "theta": np.full((Nt_out, Nx_out), np.nan, dtype=np.float32)}
        if cfg["tomo_en"]:
            tout[m]["tomo"] = {"img": np.full((Nt_out, Nsv, Nx_out), np.nan, dtype=np.float32),
                               "theta": theta.reshape(-1, 1).copy(),
                               "surf_theta": np.full((Nt_out, 0, Nx_out), np.nan, dtype=np.float32),
                               "surf_ice_mask": np.full((Nt_out, 0, Nx_out), np.nan, dtype=np.float32)}
    # Channel equalisation (821-826)
    din = [np.array(d, dtype=np.complex128) for d in din]
    for ml, d in enumerate(din):
        ce = np.asarray(cfg["chan_equal"][ml]).ravel()
        for chan in range(Nc):
            d[..., chan] = d[..., chan] / ce[chan]
    # Receiver window (828-829), double
    w = WINDOWS[cfg["window"].name](Nc).ravel()
    Hwindow = w / w.sum()
    # Beams kept in Data (904-909)
    trng = _vec(cfg["theta_rng"])
    th = theta.ravel()
    dout_val_sv_idxs = np.flatnonzero((th >= trng[0]) & (th <= trng[1]))
    if dout_val_sv_idxs.size == 0:
        dout_val_sv_idxs = np.array([int(np.argmin(np.abs(th - trng.mean())))])
    fc_sv = float(_vec(cfg["wfs"]["fc"])[0]) * np.sqrt(float(_vec(cfg["sv_dielectric"])[0]))
    bins0 = (ap["bins"] - 1).astype(int)
    line_rng_cfg = a["line_rng"]
    for line_idx in range(Nx_out):
        rline = int(ap["lines"][line_idx])                 # MATLAB 1-based
        # Snapshot lines at the data edges (1027-1033)
        if rline + line_rng_cfg[0] < 1:
            line_rng = np.arange(1 - rline, line_rng_cfg[-1] + 1)
        elif rline + line_rng_cfg[-1] > Nx:
            line_rng = np.arange(line_rng_cfg[0], Nx - rline + 1)
        else:
            line_rng = line_rng_cfg
        dlr = _vec(a["DCM"]["line_rng"]).astype(int)          # lines 1034-1042 (only used when not matched)
        if rline + dlr[0] < 1:
            DCM_line_rng = np.arange(1 - rline, dlr[-1] + 1)
        elif rline + dlr[-1] > Nx:
            DCM_line_rng = np.arange(dlr[0], Nx - rline + 1)
        else:
            DCM_line_rng = dlr
        # Steering vectors (1045-1063)
        sv = []
        for ml in range(len(cfg["fcs"])):
            y_pos = np.array([f["pos"][1, rline - 1] for f in cfg["fcs"][ml]])
            z_pos = np.array([f["pos"][2, rline - 1] for f in cfg["fcs"][ml]])
            sv.append(array_proc_sv(fc_sv, y_pos, z_pos, {"theta": theta})[1])
        cols = (rline - 1 + line_rng).astype(int)
        for m_int in methods:
            m = array_proc_method_str(m_int)
            S = np.zeros((Nsv, Nt_out), dtype=np.complex128 if m_int == STANDARDPHASE_METHOD else np.float64)
            if m_int == MVDR_METHOD:
                if len(din) > 1:
                    raise NotImplementedError("MVDR with more than one multilook entry (array_proc.m 1333-1345, 1367-1385)")
                S = _mvdr_line(din[0], sv[0], bins0, bin_rng, line_rng, rline, DCM_line_rng,
                               _vec(a["DCM"]["bin_rng"]).astype(int), float(_vec(a["diag_load"])[0]),
                               _dcm_ml_match(a))
            for ml, d in enumerate(din if m_int != MVDR_METHOD else []):
                # dataSample: din(bin+bin_rng, rline+line_rng, :, :, :) reshaped [Nbin*Nline*Na*Nb, Nc] in MATLAB's
                # column-major order; with bin_rng the outer loop over bins is vectorised here.
                rows = (bins0[:, None] + bin_rng[None, :].astype(int))          # (Nt_out, Nbin)
                blk = d[:, cols][rows]                                            # (Nt_out, Nbin, Nline, Na, Nb, Nc)
                X = np.transpose(blk, (0, 5, 1, 2, 3, 4)).reshape(Nt_out, Nc, -1, order="F")  # (Nt_out, Nc, K)
                Y = np.einsum("cs,bck->bsk", np.conj(sv[ml]), Hwindow[None, :, None] * X)   # (Nt_out, Nsv, K)
                if m_int == STANDARD_METHOD:
                    r = np.mean(np.abs(Y) ** 2, axis=2)
                else:
                    r = np.mean(Y, axis=2)
                S = S + r.T.astype(S.dtype)                                        # (Nsv, Nt_out), double
            if m_int != MVDR_METHOD:
                S = S / len(din)
            # Output (3569-3583): Sarray.' then the strongest beam within theta_rng
            St = S.T
            img, iidx = _max_nan(St, dout_val_sv_idxs)
            if np.iscomplexobj(img) and not np.iscomplexobj(tout[m]["img"]):
                tout[m]["img"] = tout[m]["img"].astype(np.complex64)
            tout[m]["img"][:, line_idx] = img
            tout[m]["theta"][:, line_idx] = th[dout_val_sv_idxs[iidx]]
            if cfg["tomo_en"]:
                if np.iscomplexobj(St) and not np.iscomplexobj(tout[m]["tomo"]["img"]):
                    tout[m]["tomo"]["img"] = tout[m]["tomo"]["img"].astype(np.complex64)
                tout[m]["tomo"]["img"][:, :, line_idx] = St
    return param, tout[array_proc_method_str(methods[0])]


# ---------------------------------------------------------------------------------------------------------
# array.m defaults and array_task.m (one chunk)
# ---------------------------------------------------------------------------------------------------------
def array_imgs(v):
    """param.array.imgs in array.m's multilook form (lines 59-61, 81-89): a list over images of lists over multilook
    entries of [wf adc] row arrays. Accepts the sheet's cell array (object array or list) of matrices, or of cells."""
    if _isempty(v):
        return [[np.array([[1.0, 1.0]])]]
    items = list(v.ravel(order="F")) if isinstance(v, np.ndarray) and v.dtype == object else \
        (list(v) if isinstance(v, (list, tuple)) else [v])
    first = items[0]
    if isinstance(first, np.ndarray) and first.dtype == object or isinstance(first, (list, tuple)):
        out = []
        for it in items:
            sub = list(it.ravel(order="F")) if isinstance(it, np.ndarray) else list(it)
            out.append([np.asarray(m, dtype=float).reshape(-1, 2) for m in sub])
        return out
    return [[np.asarray(m, dtype=float).reshape(-1, 2)] for m in items]


def _nested_cells(v):
    """A MATLAB cell of cells (object arrays from loadmat, or lists) as a list of lists of float vectors."""
    outer = list(v.ravel(order="F")) if isinstance(v, np.ndarray) and v.dtype == object else list(v)
    out = []
    for it in outer:
        inner = list(it.ravel(order="F")) if isinstance(it, np.ndarray) and it.dtype == object else list(it)
        out.append([np.asarray(x, dtype=float).ravel() for x in inner])
    return out


def array_defaults(param):
    """Port of array.m lines 57-200 (no cluster or frame-list checks): defaults of param.array, then array_proc's
    defaults (line 200), which turn method names into integers. out_path takes the method name before that
    conversion (lines 141-143)."""
    param = copy.deepcopy(param)
    a = param["array"]
    a["imgs"] = array_imgs(a.get("imgs"))
    s = param.setdefault("sar", {})
    if _isempty(s.get("sigma_x")):
        raise ValueError("The param.sar.sigma_x field must be set to calculate cpu time and memory requirements.")
    if _isempty(a.get("chunk_len")):
        if _isempty(s.get("chunk_len")):
            raise ValueError("param.array.chunk_len or param.sar.chunk_len must be defined")
        a["chunk_len"] = s["chunk_len"]
    if _isempty(a.get("fcs_pos_averaged")):
        a["fcs_pos_averaged"] = True
    if _isempty(a.get("frm_types")):
        a["frm_types"] = [0, -1, -1, -1, -1]
    if _isempty(a.get("ft_over_sample")):
        a["ft_over_sample"] = 1
    if float(_vec(a["ft_over_sample"])[0]) != 1:
        raise NotImplementedError("param.array.ft_over_sample != 1 (array_task.m 411-426)")
    if _isempty(a.get("img_comb")):
        a["img_comb"] = np.zeros((0, 0))
    if _vec(a["img_comb"]).size and _vec(a["img_comb"]).size != 3 * (len(a["imgs"]) - 1):
        raise ValueError("param.array.img_comb not the right length.")
    if _isempty(a.get("in_path")):
        a["in_path"] = "sar"
    if _isempty(a.get("out_path")):
        if not isinstance(a.get("method"), str):
            raise NotImplementedError("numeric param.array.method with a blank out_path (array.m 141-143)")
        a["out_path"] = a["method"]
    if _isempty(s.get("presums")):
        s["presums"] = 1
    if _isempty(a.get("presums")):
        a["presums"] = s["presums"]
    if int(_vec(s["presums"])[0]) != 1:
        raise NotImplementedError("sar.presums > 1 (array.m 234-243)")
    if _isempty(a.get("radiometric_corr_dB")):
        a["radiometric_corr_dB"] = np.nan
    if _isempty(a.get("sar_type")):
        a["sar_type"] = s.get("sar_type") if not _isempty(s.get("sar_type")) else "fk"
    if str(a["sar_type"]).lower() == "f-k":
        raise ValueError("Deprecated sar_type name. Change param.array.sar_type from 'f-k' to 'fk'.")
    for f in ("subaps", "subbnds"):
        if _isempty(a.get(f)):
            a[f] = [[np.array([1.0]) for _ in img] for img in a["imgs"]]
        else:
            a[f] = _nested_cells(a[f])
    if _isempty(a.get("surf_layer")):
        a["surf_layer"] = {"name": "surface", "source": "layerData"}
    a["surf_layer"]["existence_check"] = False
    if str(a["surf_layer"].get("source", "")).lower() == "surf_sar":
        raise NotImplementedError("param.array.surf_layer.source 'surf_sar' (array_task.m 41-45, 626-638)")
    from .qlook import img_combine_input_check
    param = img_combine_input_check(param, "array")                # array.m line 135
    param, _ = array_proc_defaults(param)
    if _isempty(param["array"].get("sv_lut_path")):
        param["array"]["sv_lut_path"] = "analysis"
    return param


def _rx(wfs_list, wf, field, adc):
    """param.radar.wfs(wf).(field)(param.radar.wfs(wf).rx_paths(adc)) with MATLAB 1-based wf and adc."""
    w = wfs_list[wf - 1]
    rx = int(_vec(w["rx_paths"])[adc - 1])
    return float(_vec(w[field])[rx - 1])


_FCS_2D = ("origin", "x", "y", "z", "pos")
_FCS_1D = ("roll", "pitch", "heading", "gps_time", "surface", "bottom")


def _regrid(nb_data, nb_time, Time, dt, cols):
    """array_task.m 191-196 and 341-346: a neighbouring chunk's lines on the current chunk's fast-time axis,
    NaN where it has no samples. rbins = round((time - Time(1))/dt)."""
    rbins = _mround((np.asarray(nb_time, dtype=float).ravel() - Time[0]) / dt).astype(int)
    offset = max(0, -rbins[0])
    length = rbins.size - offset - max(rbins[-1] - Time.size + 1, 0)
    out = np.full((Time.size, len(cols)), np.nan + 0j)
    sel = offset + np.arange(length)
    out[rbins[sel], :] = nb_data[sel][:, cols]
    return out


def array_task_load(param, img, n_frames, load=None):
    """Port of array_task.m lines 53-429 for one image (img 0-based): the chunk's SAR files of every multilook
    entry, wf-adc pair, sub-aperture and sub-band, with round(max(-line_rng)) lines from the previous chunk and
    round(max(line_rng)) from the next (regridded onto the chunk's fast-time axis; dropped if any file is missing
    or short), the change of channel equalisation and system delay since the SAR step, and the output lines.
    load: optional function fn -> dict of variables (default pyopr.matfile.loadmat).

    Returns a dict: data (list per multilook entry, (Nt, Nlines, Nsubap, Nsubbnd, Nwfadc) complex128), fcs, lat,
    lon, elev, chan_equal, Time, dt, sar_out_rlines, num_prev_chunk_rlines, wfs (MATLAB's sar_data.wfs(wf) of the
    last file loaded), param_records, param_sar, rlines (MATLAB 1-based output lines)."""
    from . import fft as pfft
    from .matfile import loadmat
    from .qlook import opr_filename_out
    if load is None:
        load = loadmat
    a = param["array"]
    L = param["load"]
    frm, chunk_idx = int(_vec(L["frm"])[0]), int(_vec(L["chunk_idx"])[0])
    num_chunks, prev_frm_num_chunks = int(_vec(L["num_chunks"])[0]), int(_vec(L["prev_frm_num_chunks"])[0])
    sar_type = str(a["sar_type"])
    data_field = f"{sar_type}_data"
    in_base = opr_filename_out(param, a["in_path"])
    ml_list = a["imgs"][img]
    wf_base = int(ml_list[0][0, 0])
    num_prev = int(_mround(np.max(-a["line_rng"])))
    num_next_req = int(_mround(np.max(a["line_rng"])))
    prev_failed = next_failed = False
    num_next = 0
    radar_wfs = param["radar"]["wfs"]

    def fname(f, sub, sb, wf, adc, chk):
        return os.path.join(in_base, f"{sar_type}_data_{f:03d}_{sub:02d}_{sb:02d}",
                            f"wf_{wf:02d}_adc_{adc:02d}_chk_{chk:03d}.mat")

    def dtsys_fix(sd, wf, adc, x):
        dT = _rx(radar_wfs, wf, "Tsys", adc) - _rx(sd["param_sar"]["radar"]["wfs"], wf, "Tsys", adc)
        if dT != 0:
            freq = _vec(sd["wfs"][wf - 1]["freq"]).reshape(-1, 1)
            x = pfft.ifft(pfft.fft(x, axis=0) * np.exp(1j * 2 * np.pi * freq * dT), axis=0)
        return x

    pieces, fcs, chan_equal = [], [], []
    lat = lon = elev = None
    Time = dt = sar_out_rlines = None
    param_records = param_sar = None
    last = None
    for ml_idx, wf_adc_list in enumerate(ml_list):
        fcs.append([]); chan_equal.append(np.zeros(wf_adc_list.shape[0], dtype=complex))
        pieces.append({})
        subaps = [int(x) for x in _vec(a["subaps"][img][ml_idx])]
        subbnds = [int(x) for x in _vec(a["subbnds"][img][ml_idx])]
        for k in range(wf_adc_list.shape[0]):
            wf, adc = int(wf_adc_list[k, 0]), int(wf_adc_list[k, 1])
            f = {}
            fcs[ml_idx].append(f)
            for subap in subaps:
                for subbnd in subbnds:
                    first = subap == subaps[0] and subbnd == subbnds[0]
                    if ml_idx == 0 and first:                                   # lines 101-129
                        fn = fname(frm, subap, subbnd, wf, adc, chunk_idx)
                        if not os.path.exists(fn):
                            raise FileNotFoundError(f"No match for input sar file: {fn[:-4]}*.mat")
                        sd0 = load(fn)
                        Time = _vec(sd0["wfs"][wf_base - 1]["time"])
                        dt = Time[1] - Time[0]
                        param_records, param_sar = sd0["param_records"], sd0["param_sar"]
                    # Previous chunk (lines 138-204)
                    pf, pc = (frm - 1, prev_frm_num_chunks) if chunk_idx == 1 else (frm, chunk_idx - 1)
                    fn = fname(pf, subap, subbnd, wf, adc, pc)
                    prev = None
                    if not prev_failed and os.path.exists(fn):
                        sd = load(fn); last = (sd, wf)
                        nb = np.asarray(sd[data_field])
                        if nb.shape[1] >= num_prev:
                            sl = slice(nb.shape[1] - num_prev, nb.shape[1])
                            if first:
                                for q in _FCS_2D:
                                    f.setdefault("prev_" + q, np.asarray(sd["fcs"][q])[:, sl])
                                for q in _FCS_1D:
                                    f.setdefault("prev_" + q, _vec(sd["fcs"][q])[sl])
                                lat_p, lon_p, elev_p = (_vec(sd[v])[sl] for v in ("lat", "lon", "elev"))
                            nbd = dtsys_fix(sd, wf, adc, nb)
                            prev = _regrid(nbd, sd["wfs"][wf_base - 1]["time"], Time, dt, list(range(sl.start, sl.stop)))
                        else:
                            prev_failed = True
                    else:
                        prev_failed = True
                    # Current chunk (lines 208-275)
                    fn = fname(frm, subap, subbnd, wf, adc, chunk_idx)
                    if not os.path.exists(fn):
                        raise FileNotFoundError(f"No match for input sar file: {fn[:-4]}*.mat")
                    sd = load(fn); last = (sd, wf)
                    cur = np.asarray(sd[data_field])
                    if first:
                        for q in ("Lsar", "gps_source", "squint"):
                            f[q] = sd["fcs"][q]
                        for q in _FCS_2D:
                            f["cur_" + q] = np.asarray(sd["fcs"][q])
                        for q in _FCS_1D:
                            f["cur_" + q] = _vec(sd["fcs"][q])
                        f["type"] = sd["fcs"].get("type", np.zeros((0, 0)))
                        f["filter"] = sd["fcs"].get("filter", np.zeros((0, 0)))
                        lat_c, lon_c, elev_c = (_vec(sd[v]) for v in ("lat", "lon", "elev"))
                        sar_out_rlines = _vec(sd["out_rlines"])
                        chan_equal[ml_idx][k] = 10 ** ((_rx(radar_wfs, wf, "chan_equal_dB", adc)
                                                        - _rx(sd["param_sar"]["radar"]["wfs"], wf, "chan_equal_dB", adc)) / 20) \
                            * np.exp(1j * (_rx(radar_wfs, wf, "chan_equal_deg", adc)
                                           - _rx(sd["param_sar"]["radar"]["wfs"], wf, "chan_equal_deg", adc)) / 180 * np.pi)
                    cur = dtsys_fix(sd, wf, adc, cur)
                    # Next chunk (lines 282-354)
                    nf, nc = (frm + 1, 1) if chunk_idx == num_chunks else (frm, chunk_idx + 1)
                    fn = fname(nf, subap, subbnd, wf, adc, nc)
                    nxt = None
                    if not next_failed and os.path.exists(fn) and nf <= n_frames:
                        sd = load(fn); last = (sd, wf)
                        num_next = num_next_req
                        nb = np.asarray(sd[data_field])
                        if nb.shape[1] >= num_next:
                            if first:
                                for q in _FCS_2D:
                                    f.setdefault("next_" + q, np.asarray(sd["fcs"][q])[:, :num_next])
                                for q in _FCS_1D:
                                    f.setdefault("next_" + q, _vec(sd["fcs"][q])[:num_next])
                                lat_n, lon_n, elev_n = (_vec(sd[v])[:num_next] for v in ("lat", "lon", "elev"))
                            nbd = dtsys_fix(sd, wf, adc, nb)
                            nxt = _regrid(nbd, sd["wfs"][wf_base - 1]["time"], Time, dt, list(range(num_next)))
                        else:
                            next_failed = True
                    else:
                        next_failed = True
                    pieces[ml_idx][(k, subap, subbnd)] = (prev, cur, nxt)
    # Lines 361-407: drop the neighbouring lines if any file failed. The array keeps the counts loaded so far.
    if prev_failed:
        num_prev = 0
    if next_failed:
        num_next = 0
    data = []
    for ml_idx, wf_adc_list in enumerate(ml_list):
        subaps = [int(x) for x in _vec(a["subaps"][img][ml_idx])]
        subbnds = [int(x) for x in _vec(a["subbnds"][img][ml_idx])]
        ncur = next(iter(pieces[ml_idx].values()))[1].shape[1]
        d = np.zeros((Time.size, num_prev + ncur + num_next, max(subaps), max(subbnds), wf_adc_list.shape[0]),
                     dtype=np.complex128)
        for (k, subap, subbnd), (prev, cur, nxt) in pieces[ml_idx].items():
            if num_prev:
                d[:, :num_prev, subap - 1, subbnd - 1, k] = prev
            d[:, num_prev:num_prev + ncur, subap - 1, subbnd - 1, k] = cur
            if num_next:
                d[:, num_prev + ncur:, subap - 1, subbnd - 1, k] = nxt
        data.append(d)
        for f in fcs[ml_idx]:
            for q in _FCS_2D + _FCS_1D:
                parts = ([f["prev_" + q]] if num_prev else []) + [f["cur_" + q]] + ([f["next_" + q]] if num_next else [])
                f[q] = np.concatenate(parts, axis=-1)
                for pre in ("prev_", "cur_", "next_"):
                    f.pop(pre + q, None)
    lat = np.concatenate(([lat_p] if num_prev else []) + [lat_c] + ([lat_n] if num_next else []))
    lon = np.concatenate(([lon_p] if num_prev else []) + [lon_c] + ([lon_n] if num_next else []))
    elev = np.concatenate(([elev_p] if num_prev else []) + [elev_c] + ([elev_n] if num_next else []))
    # Output lines (lines 611-613), MATLAB 1-based
    dline = int(_vec(a["dline"])[0])
    first_rline = int(np.flatnonzero(np.mod(sar_out_rlines - 1, dline) == 0)[0]) + 1
    rlines = num_prev + np.arange(first_rline, sar_out_rlines.size + 1, dline)
    sd_last, wf_last = last
    return {"data": data, "fcs": fcs, "lat": lat, "lon": lon, "elev": elev, "chan_equal": chan_equal,
            "Time": Time, "dt": dt, "sar_out_rlines": sar_out_rlines, "num_prev_chunk_rlines": num_prev,
            "wfs": sd_last["wfs"][wf_last - 1], "param_records": param_records, "param_sar": param_sar,
            "rlines": rlines}


def array_task_img(param, img, n_frames, surf_gps, surf_twtt, load=None):
    """Port of array_task.m lines 53-765 for one image (img 0-based; the wbdcm and combine_rx branches are dead
    code for numeric methods and not ported): load the chunk (array_task_load), the surface at the output lines
    (lines 620-644: interp_finite(interp1(layer gps_time, twtt, gps_time(rlines)), 0)), array_proc, and the
    variables of the array_tmp file (lines 755-765). Returns (param, out) with out holding Data, Latitude,
    Longitude, Elevation, GPS_time, Surface, Bottom, Roll, Pitch, Heading, Time (rows), param_records, param_sar,
    and Tomo when tomo_en."""
    from .qlook import interp_finite
    param = copy.deepcopy(param)
    r = array_task_load(param, img, n_frames, load=load)
    ap = param.setdefault("array_proc", {})
    ap["chan_equal"] = r["chan_equal"]
    ap["fcs"] = r["fcs"]
    ap["wfs"] = r["wfs"]
    ap["imgs"] = param["array"]["imgs"][img]
    rlines = r["rlines"]
    ap["lines"] = rlines[[0, -1]]
    ap["bin0"] = r["Time"][0] / r["dt"]
    g = _vec(surf_gps)
    gps_c = r["fcs"][0][0]["gps_time"]
    if g.size == 0:
        ap["surface"] = np.zeros(rlines.size)
    elif g.size == 1:
        ap["surface"] = float(_vec(surf_twtt)[0]) * np.ones(rlines.size)
    else:
        q = gps_c[rlines - 1]
        ap["surface"] = interp_finite(np.interp(q, g, _vec(surf_twtt), left=np.nan, right=np.nan), 0)
        ap["surface_theta"] = 0
    ap["lut"] = np.zeros((0, 0))
    param, dout = array_proc(param, r["data"])
    lines0 = (param["array_proc"]["lines"] - 1).astype(int)
    f0 = r["fcs"][0][0]
    out = {"Latitude": r["lat"][lines0].reshape(1, -1), "Longitude": r["lon"][lines0].reshape(1, -1),
           "Elevation": r["elev"][lines0].reshape(1, -1), "GPS_time": f0["gps_time"][lines0].reshape(1, -1),
           "Surface": np.asarray(ap["surface"], dtype=float).reshape(1, -1),
           "Bottom": f0["bottom"][lines0].reshape(1, -1), "Roll": f0["roll"][lines0].reshape(1, -1),
           "Pitch": f0["pitch"][lines0].reshape(1, -1), "Heading": f0["heading"][lines0].reshape(1, -1),
           "Data": dout["img"], "Time": r["Time"][(param["array_proc"]["bins"] - 1).astype(int)].reshape(-1, 1),
           "param_records": r["param_records"], "param_sar": r["param_sar"]}
    if param["array"]["tomo_en"]:
        out["Tomo"] = dout["tomo"]
    return param, out


def _frame_num_chunks(frames, at_approx, n_records, frm, chunk_len):
    """array.m lines 383-420 / array_combine_task.m 105-120 (presums 1): chunks of frame frm (1-based)."""
    idxs = np.asarray(frames["frame_idxs"], dtype=float).ravel()
    start = int(idxs[frm - 1])
    stop = int(idxs[frm]) - 1 if frm < idxs.size else n_records
    n = int(_mround((at_approx[stop - 1] - at_approx[start - 1]) / chunk_len))
    return max(n, 1)


def array_task(param, n_frames, surf_gps, surf_twtt, load=None):
    """Port of array_task.m (one chunk, every image): array_tmp files img_II_chk_CCC.mat (lines 748-784) in
    CSARP_array_tmp/CSARP_<out_path>/<segment>/array_FFF/. Returns the file names."""
    from .matwrite import savemat
    from .qlook import opr_filename_out
    a = param["array"]
    frm, chunk = int(_vec(param["load"]["frm"])[0]), int(_vec(param["load"]["chunk_idx"])[0])
    d = os.path.join(opr_filename_out(param, a["out_path"], "array_tmp"), f"array_{frm:03d}")
    fns = []
    for img in range(len(a["imgs"])):
        p, out = array_task_img(param, img, n_frames, surf_gps, surf_twtt, load=load)
        param_array = p
        file_version = "1L" if bool(_vec(param.get("opr_file_lock", 0))[0]) else "1"
        v = {k: out[k] for k in ("Data", "Latitude", "Longitude", "Elevation", "GPS_time", "Surface", "Bottom", "Time")}
        v.update({"param_array": _param_array_tmp(param_array), "param_records": out["param_records"],
                  "param_sar": out["param_sar"], "Roll": out["Roll"], "Pitch": out["Pitch"],
                  "Heading": out["Heading"], "file_type": "array_tmp", "file_version": file_version})
        if param["array"]["tomo_en"]:
            v = {"Tomo": out["Tomo"], **v}
        fn = os.path.join(d, f"img_{img + 1:02d}_chk_{chunk:03d}.mat")
        savemat(fn, v)
        fns.append(fn)
    return fns


def _param_array_tmp(p):
    """param as array_task saves it (param_array): pyopr keeps the processing fields and the reduced fcs that
    array_combine_task stores (lines 193-214), not every per-receiver position array."""
    p = copy.deepcopy(p)
    ap = p.get("array_proc", {})
    fcs = ap.get("fcs")
    if fcs:
        lines0 = (np.asarray(ap["lines"]) - 1).astype(int)
        f0 = fcs[0][0]
        pos = sum(f["pos"][:, lines0] for fl in fcs for f in fl) / sum(len(fl) for fl in fcs)
        ap["fcs"] = {"Lsar": f0["Lsar"], "gps_source": f0["gps_source"], "squint": f0["squint"], "type": f0["type"],
                     "filter": f0["filter"], "x": f0["x"][:, lines0], "y": f0["y"][:, lines0],
                     "z": f0["z"][:, lines0], "origin": f0["origin"][:, lines0], "pos": pos}
    ap["chan_equal"] = [np.asarray(c).reshape(-1, 1) for c in ap.get("chan_equal", [])]
    return _to_mat(p)


def _to_mat(v):
    """Python containers as MATLAB values for saving: lists become cell rows (object arrays built element by
    element, so nested cells stay cells), None becomes []."""
    if v is None:
        return np.zeros((0, 0))
    if isinstance(v, dict):
        return {k: _to_mat(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if v and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
            return np.asarray(v, dtype=float).reshape(1, -1)
        out = np.empty((1, len(v)), dtype=object)
        for i, x in enumerate(v):
            out[0, i] = _to_mat(x)
        return out
    return v


def _matlab_grow_cat(A, B):
    """array_combine_task.m 295-297 for one Tomo field: A(1,1,end+size(B,ndims(B))) = 0, then
    A(numel(A_old) + (1:numel(B))) = B, in MATLAB's column-major order. Arrays are in MATLAB dimension order."""
    A = np.asarray(A)
    B = np.asarray(B)
    sa = A.shape + (1,) * (3 - A.ndim)
    nb = B.shape[-1] if B.ndim >= 2 else 1
    new_shape = (max(sa[0], 1), max(sa[1], 1), sa[2] + nb)
    out = np.zeros(new_shape, dtype=np.result_type(A, B))
    if A.size:
        out[:sa[0], :sa[1], :sa[2]] = A.reshape(sa)
    flat = out.reshape(-1, order="F")
    flat[A.size:A.size + B.size] = B.reshape(-1, order="F")
    return flat.reshape(new_shape, order="F")


def array_combine_task(param, frms, load=None):
    """Port of array_combine_task.m lines 31-391 (presums 1, pulsed radar): the chunks of each frame joined into
    Data_img_II_<segment>_<frame>.mat (Data_<segment>_<frame>.mat for a single image without Tomo), single
    precision, then the images joined by img_combine into Data_<segment>_<frame>.mat when img_comb is set and
    tomo_en is false. Returns the file names written."""
    from .matfile import loadmat
    from .matwrite import savemat
    from .qlook import img_combine, img_combine_input_check, opr_filename_out
    from .records import frames_load, records_load
    from .sar_coord import geodetic_to_along_track, opr_proc_frame
    if load is None:
        load = loadmat
    a = param["array"]
    out_dir = opr_filename_out(param, a["out_path"])
    frames = frames_load(param)
    records, _ = records_load(param, "lat", "lon", "elev", "gps_time")
    at_approx = np.asarray(geodetic_to_along_track(records["lat"], records["lon"], records["elev"]), dtype=float).ravel()
    n_records = np.asarray(records["gps_time"]).size
    rad = float(_vec(a["radiometric_corr_dB"])[0])
    tomo_en = bool(np.asarray(a["tomo_en"]).ravel()[0])
    nimg = len(a["imgs"])
    has_comb = _vec(a["img_comb"]).size > 0
    fns = []
    for frm in frms:
        if not opr_proc_frame(np.asarray(frames["proc_mode"]).ravel()[frm - 1], a["frm_types"]):
            continue
        tmp_dir = os.path.join(opr_filename_out(param, a["out_path"], "array_tmp"), f"array_{frm:03d}")
        num_chunks = _frame_num_chunks(frames, at_approx, n_records, frm, float(_vec(a["chunk_len"])[0]))
        for img in range(1, nimg + 1):
            acc = {k: [] for k in ("Latitude", "Longitude", "Elevation", "Roll", "Pitch", "Heading", "GPS_time",
                                   "Surface", "Bottom")}
            Data = Time = Tomo = param_array = None
            for chunk in range(1, num_chunks + 1):
                tmp = load(os.path.join(tmp_dir, f"img_{img:02d}_chk_{chunk:03d}.mat"))
                tT = np.asarray(tmp["Time"], dtype=float).reshape(-1, 1)
                tD = np.asarray(tmp["Data"])
                if tT.size == 1:
                    tT, tD = np.zeros((0, 1)), tD[0:0, :]
                changed = False
                if chunk == 1:
                    Time = tT
                elif Time.shape != tT.shape or np.any(Time != tT):
                    changed = True
                    if Time.size == 0:
                        Time, sd, ed = tT, tT.shape[0], 0
                    elif tT.size == 0:
                        sd, ed = -Time.shape[0], 0
                    else:
                        dt = Time[1, 0] - Time[0, 0]
                        sd = int(_mround((Time[0, 0] - tT[0, 0]) / dt))
                        ed = int(_mround((tT[-1, 0] - Time[-1, 0]) / dt))
                        if sd > 0:
                            Time = np.vstack([Time[0, 0] + dt * np.arange(-sd, 0).reshape(-1, 1), Time])
                        if ed > 0:
                            Time = np.vstack([Time, Time[-1, 0] + dt * np.arange(1, ed + 1).reshape(-1, 1)])
                for k in acc:
                    acc[k].append(np.asarray(tmp[k], dtype=float).reshape(1, -1))
                if Data is None:
                    Data = tD
                elif changed:
                    z = lambda n, c, dt_: np.zeros((max(n, 0), c), dtype=dt_)
                    left = np.vstack([z(sd, Data.shape[1], Data.dtype), Data, z(ed, Data.shape[1], Data.dtype)])
                    right = np.vstack([z(-sd, tD.shape[1], tD.dtype), tD, z(-ed, tD.shape[1], tD.dtype)])
                    Data = np.hstack([left, right])
                else:
                    Data = np.hstack([Data, tD])
                param_records, param_sar = tmp["param_records"], tmp["param_sar"]
                if chunk == 1:
                    param_array = tmp["param_array"]
                if tomo_en:
                    if changed:
                        raise ValueError("Support for chunks with different time vectors not added yet.")
                    if chunk == 1:
                        Tomo = dict(tmp["Tomo"])
                    else:
                        for f, val in tmp["Tomo"].items():
                            Tomo[f] = _matlab_grow_cat(Tomo[f], val)
            v = {k: np.hstack(x) for k, x in acc.items()}
            Data = Data.astype(np.complex64 if np.iscomplexobj(Data) else np.float32) if np.isnan(rad) else \
                (Data * 10 ** (rad / 10)).astype(np.complex64 if np.iscomplexobj(Data) else np.float32)
            param_sar = dict(param_sar)
            param_sar["radar"] = np.zeros((0, 0))
            file_version = "1L" if bool(_vec(param.get("opr_file_lock", 0))[0]) else "1"
            if nimg == 1 and not tomo_en:
                fn = os.path.join(out_dir, f"Data_{param['day_seg']}_{frm:03d}.mat")
            else:
                fn = os.path.join(out_dir, f"Data_img_{img:02d}_{param['day_seg']}_{frm:03d}.mat")
            outv = {"Time": Time, "Latitude": v["Latitude"], "Longitude": v["Longitude"],
                    "radiometric_corr_dB": np.array([[rad]]), "Elevation": v["Elevation"], "GPS_time": v["GPS_time"],
                    "Data": Data, "Surface": v["Surface"], "Bottom": v["Bottom"], "param_array": param_array,
                    "param_records": param_records, "param_sar": param_sar, "Roll": v["Roll"], "Pitch": v["Pitch"],
                    "Heading": v["Heading"], "file_type": "array", "file_version": file_version}
            if tomo_en:
                outv = {"Tomo": Tomo, **outv}
            savemat(fn, outv)
            fns.append(fn)
        # Images joined (lines 364-391); the positions, param_* and Surface are those of the last image
        if not tomo_en and (has_comb or nimg == 1):
            p = copy.deepcopy(param)
            p["load"] = {"frm": frm}
            p = img_combine_input_check(p, "array")
            CData, CTime = img_combine(p, "array", {"gps_time": v["GPS_time"], "twtt": v["Surface"]}, out_dir, frm)
            fn = os.path.join(out_dir, f"Data_{param['day_seg']}_{frm:03d}.mat")
            outv["Data"], outv["Time"] = CData, CTime
            savemat(fn, outv)
            fns.append(fn)
    return fns


def array(param, frms, workers=1):
    """Port of array.m (presums 1, pulsed radar) as a driver: defaults, the chunks of each frame (lines 383-420),
    one array_task per chunk (OPR's cluster tasks as Python processes), then array_combine_task. Returns the
    frame files written."""
    from .qlook import load_layer
    from .records import frames_load, records_load
    from .sar_coord import geodetic_to_along_track, opr_proc_frame
    param = array_defaults(param)
    a = param["array"]
    frames = frames_load(param)
    n_frames = np.asarray(frames["frame_idxs"]).size
    records, _ = records_load(param)
    at_approx = np.asarray(geodetic_to_along_track(records["lat"], records["lon"], records["elev"]), dtype=float).ravel()
    n_records = np.asarray(records["gps_time"]).size
    # array.m lines 250-251: waveforms of the SAR images merged into param.radar.wfs
    from .wfs import data_load_wfs
    p_w = dict(param)
    p_w["load"] = {"imgs": param["sar"]["imgs"]}
    wfs, _ = data_load_wfs(p_w, records)
    param["radar"]["wfs"] = merge_structs(param["radar"]["wfs"], wfs)
    chunk_len = float(_vec(a["chunk_len"])[0])
    jobs = []
    for frm in frms:
        if not opr_proc_frame(np.asarray(frames["proc_mode"]).ravel()[frm - 1], a["frm_types"]):
            continue
        nch = _frame_num_chunks(frames, at_approx, n_records, frm, chunk_len)
        prev = 0 if frm == 1 else _frame_num_chunks(frames, at_approx, n_records, frm - 1, chunk_len)
        sl = a["surf_layer"]
        g, tw = load_layer(param, range(max(1, frm - 1), min(n_frames, frm + 1) + 1), sl.get("name", "surface"),
                           "layer")
        for chunk in range(1, nch + 1):
            p = dict(param)
            p["load"] = {"frm": frm, "chunk_idx": chunk, "num_chunks": nch, "prev_frm_num_chunks": prev}
            jobs.append((p, n_frames, g, tw))
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            pool.starmap(array_task, jobs)
    else:
        for j in jobs:
            array_task(*j)
    return array_combine_task(param, list(frms))
