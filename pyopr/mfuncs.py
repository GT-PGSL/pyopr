"""MATLAB built-in functions and small OPR utilities that the ported code needs, reproduced numerically.

- rat: MATLAB rat (two outputs), continued-fraction expansion with MATLAB's default tolerance.
- hanning: MATLAB hanning(n) (symmetric; Signal Processing Toolbox), computed on one half and mirrored as MATLAB does.
- colon: MATLAB a:d:b for non-integer steps (element count and symmetric evaluation from both ends).
- mmod: MATLAB mod(x, y) = x - floor(x./y).*y.
- rowsum: MATLAB sum of a real double row vector, in MATLAB's order (four interleaved partial sums).
- sgolay, sgolayfilt: MATLAB's Savitzky-Golay filter (Signal Processing Toolbox), including its edge handling.
- spline_pp: MATLAB spline(x, y) as a pp structure (not-a-knot end conditions).
- butter: MATLAB butter(n, Wn) low-pass transfer function (Signal Processing Toolbox).
- filtfilt: MATLAB filtfilt(b, a, x) for a vector x (transfer function form), with MATLAB's edge reflection and
  initial conditions.
- sinc: MATLAB sinc(x) = sin(pi x)/(pi x), 1 at 0 (Signal Processing Toolbox).
- fullfile: MATLAB fullfile for Linux and macOS (empty parts skipped, parts joined with '/', repeated '/' and
  '/./' collapsed), as OPR builds raw-file folders.
- tukeywin_cont: port of opr/matlab/utility/tukeywin_cont.m (OPR commit cae962a), whole file.
- tukeywin: port of opr/matlab/utility/tukeywin.m (OPR commit cae962a), lines 1-58 (the active branches), which
  OPR's path puts ahead of MATLAB's own tukeywin.
- FUNCTIONS: the functions that parameter-sheet handles (e.g. @hanning) may name, by name.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR, tukeywin_cont); MIT licence, see LICENSE.
"""
import math
import re

import numpy as np


def _mround(x):
    """MATLAB round: halves away from zero."""
    return math.floor(abs(x) + 0.5) * (1 if x >= 0 else -1)


def rat(x, tol=None):
    """MATLAB [N, D] = rat(x) for a finite real scalar x: N/D approximates x within tol
    (default 1e-6 * norm(x, 1))."""
    x = float(x)
    if tol is None:
        tol = 1e-6 * abs(x)
    if not math.isfinite(x):
        raise NotImplementedError("rat of a non-finite value")
    y = x
    lastn, lastd = 1.0, 0.0
    n = float(_mround(y))
    d = 1.0
    frac = y - n
    while abs(x - n / d) >= tol:
        flip = 1.0 / frac
        step = float(_mround(flip))
        frac = flip - step
        saven, saved = n, d
        n = n * step + lastn
        d = d * step + lastd
        lastn, lastd = saven, saved
    sgn = 1.0 if d >= 0 else -1.0
    return n * sgn, abs(d)


def hanning(n):
    """MATLAB hanning(n), symmetric, as a column (n, 1): 0.5*(1 - cos(2*pi*k/(n+1))), k = 1..n, computed for
    the first half and mirrored."""
    n = int(n)
    if n == 1:
        return np.ones((1, 1))
    if n % 2 == 0:
        half = n // 2
        w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, half + 1) / (n + 1)))
        w = np.concatenate([w, w[::-1]])
    else:
        half = (n + 1) // 2
        w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(1, half + 1) / (n + 1)))
        w = np.concatenate([w, w[-2::-1]])
    return w.reshape(-1, 1)


def tukeywin(N, R=0.5):
    """Port of opr/matlab/utility/tukeywin.m (OPR commit cae962a, the active "if 1" branches): tail length
    T = N*R, taper .5*(1 - cos(2*pi*k/(T+1))) for k = 1:T/2 (MATLAB colon: k up to floor(T/2)) on each end, ones in
    between. Even N evaluates 2*pi/(T+1)*k, odd N 2*pi*k/(T+1), as OPR does. Column (N, 1)."""
    N = int(N)
    T = N * float(R)
    k = colon(1.0, 1.0, T / 2).ravel()                       # MATLAB (1:T/2)'
    if N % 2 == 0:
        H = 0.5 * (1 - np.cos(2 * np.pi / (T + 1) * k))
    else:
        H = 0.5 * (1 - np.cos(2 * np.pi * k / (T + 1)))
    return np.concatenate([H, np.ones(N - 2 * H.size), H[::-1]]).reshape(-1, 1)


FUNCTIONS = {"hanning": hanning}


def colon(a, d, b):
    """MATLAB a:d:b as a row (1, n). The count is floor((b-a)/d) with a relative tolerance as MATLAB uses;
    the first half is a + k*d, the second half b' - (n-1-k)*d with b' = a + (n-1)*d, as MATLAB evaluates."""
    a, d, b = float(a), float(d), float(b)
    if d == 0 or (d > 0 and a > b) or (d < 0 and a < b):
        return np.zeros((1, 0))
    q = (b - a) / d
    tol = 2.0 * np.finfo(float).eps * max(abs(a), abs(b)) / abs(d)
    m = math.floor(q + tol)
    n = m + 1
    k = np.arange(n, dtype=float)
    out = np.empty(n)
    half = n // 2
    bp = a + m * d
    if abs(bp - b) <= tol * abs(d) * 2:
        bp = b
    out[:half] = a + k[:half] * d
    out[half:] = bp - (m - k[half:]) * d
    return out.reshape(1, -1)


def rowsum(v):
    """MATLAB sum(v) for a real double row vector, in the order MATLAB R2025b uses on an x86-64 Linux server: rows of
    up to 43 elements are summed in order; longer rows as four interleaved partial sums s_l = v(l) + v(l+4) + ...,
    each accumulated in order, then ((s_1 + s_2) + s_3) + s_4. Measured on random rows of 1-200 elements (every
    length bit-identical to one rule) and on fir_dec's GPS time and surface in the stage 02 (qlook) captures
    (2026-11-06); numpy's pairwise sum differs by up to 4 units in the last place."""
    v = np.asarray(v, dtype=float).ravel()
    if v.size <= 43:
        return float(np.cumsum(v)[-1]) if v.size else 0.0
    s = [float(np.cumsum(v[k::4])[-1]) if v[k::4].size else 0.0 for k in range(4)]
    return ((s[0] + s[1]) + s[2]) + s[3]


def mmod(x, y):
    """MATLAB mod(x, y) for real y != 0."""
    return x - np.floor(x / y) * y


def tukeywin_cont(L, r=0.5):
    """Port of opr/matlab/utility/tukeywin_cont.m (whole file, OPR commit cae962a)."""
    L = np.asarray(L, dtype=float) + 0.5
    r = r / 2
    H = np.zeros(L.shape)
    m = (0 <= L) & (L <= r)
    H[m] = 0.5 * (1 + np.cos(np.pi * (L[m] / r - 1)))
    m = (1 - r <= L) & (L <= 1)
    H[m] = 0.5 * (1 + np.cos(np.pi * (L[m] - (1 - r)) / r))
    m = (r <= L) & (L <= 1 - r)
    H[m] = 1
    return H


def sgolay(order, frame_len):
    """MATLAB sgolay(order, frameLen) without weights: B = Q*Q' from the economy QR of the Vandermonde matrix
    S = (-(F-1)/2:(F-1)/2)' .^ (0:order). B does not depend on the QR's sign convention."""
    order, F = int(order), int(frame_len)
    if F % 2 == 0 or order > F - 1:
        raise ValueError("sgolay: frame length must be odd and larger than the order")
    S = np.arange(-(F - 1) / 2, (F - 1) / 2 + 1).reshape(-1, 1) ** np.arange(order + 1).reshape(1, -1)
    Q, _ = np.linalg.qr(S, mode="reduced")
    return Q @ Q.T


def sgolayfilt(x, order, frame_len):
    """MATLAB sgolayfilt(x, order, framelen) for a vector x, including its edge handling:
    ybegin = B(end:-1:(F-1)/2+2,:) * x(F:-1:1); ycenter = filter(B((F-1)/2+1,:), 1, x), samples F:end;
    yend = B((F-1)/2:-1:1,:) * x(end:-1:end-(F-1)). Returns the same orientation as x."""
    from scipy.signal import lfilter
    x0 = np.asarray(x, dtype=float)
    xv = x0.ravel()
    F = int(frame_len)
    if xv.size < F:
        raise ValueError("sgolayfilt: the input must have at least framelen samples")
    B = sgolay(order, F)
    m = (F - 1) // 2
    ybegin = B[F - 1:m:-1, :] @ xv[F - 1::-1]          # MATLAB rows end:-1:m+2 (1-based) = 0-based F-1 down to m+1
    ycenter = lfilter(B[m, :], [1.0], xv)              # MATLAB filter (direct form II transposed, as lfilter)
    yend = B[m - 1::-1, :] @ xv[:-F - 1:-1]            # rows m:-1:1 (1-based); x(end:-1:end-(F-1))
    y = np.concatenate([ybegin, ycenter[F - 1:], yend])
    return y.reshape(x0.shape)


def spline_pp(x, y):
    """MATLAB pp = spline(x, y) for vectors with at least 4 points (not-a-knot end conditions): a dict with
    form 'pp', breaks (1 x n), coefs ((n-1) x 4, highest power first), pieces, order 4, dim 1."""
    from scipy.interpolate import CubicSpline
    xv, yv = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if xv.size < 4:
        raise NotImplementedError("spline with fewer than 4 points (MATLAB uses a lower-order fit)")
    cs = CubicSpline(xv, yv, bc_type="not-a-knot")
    return {"form": "pp", "breaks": xv.reshape(1, -1), "coefs": cs.c.T.copy(),
            "pieces": np.array([[float(xv.size - 1)]]), "order": np.array([[4.0]]), "dim": np.array([[1.0]])}


def butter(n, Wn):
    """MATLAB [b, a] = butter(n, Wn) for a digital low-pass filter (Wn normalised to the Nyquist frequency):
    analogue prototype poles, frequency pre-warping and the bilinear transform, as scipy.signal.butter (same
    algorithm as MATLAB's buttap, bilinear and zp2tf). Returns (b, a) as 1-D arrays."""
    from scipy.signal import butter as _butter
    b, a = _butter(int(n), float(Wn), btype="low", analog=False, output="ba")
    return np.asarray(b, dtype=float), np.asarray(a, dtype=float)


def filtfilt(b, a, x):
    """MATLAB filtfilt(b, a, x) for a real double vector x and transfer-function coefficients (R2024a
    toolbox/signal/signal/filtfilt.m, efiltfilt, getCoeffsAndInitialConditions, ffOneChanCat / ffOneChan):
    nfact = 3 (nfilt - 1) samples reflected about each end point; initial conditions zi solved from
    (I - [-a(2:end), [I; 0]]) zi = b(2:end) - b(1) a(2:end); forward and reverse filter() with zi scaled by
    the first sample of each pass. Returns the same orientation as x."""
    from scipy.signal import lfilter
    b = np.asarray(b, dtype=float).ravel()
    a = np.asarray(a, dtype=float).ravel()
    x0 = np.asarray(x, dtype=float)
    xc = x0.ravel()
    nfilt = max(b.size, a.size)
    nfact = max(1, 3 * (nfilt - 1))
    if xc.size <= nfact:
        raise ValueError("filtfilt: data must be longer than 3 times the filter order")
    b1, a1 = b / a[0], a / a[0]
    b1 = np.concatenate([b1, np.zeros(nfilt - b1.size)])
    a1 = np.concatenate([a1, np.zeros(nfilt - a1.size)])
    if nfilt > 1:
        M = np.eye(nfilt - 1)
        M[:, 0] += a1[1:]                                  # 1 + a1(2) on the diagonal, a1(3:end) below it
        for k in range(1, nfilt - 1):
            M[k - 1, k] = -1.0
        zi = np.linalg.solve(M, b1[1:] - b1[0] * a1[1:])
    else:
        zi = np.zeros(0)
    if xc.size < 10000:
        # ffOneChanCat: one reflected sequence, filter, reverse, filter, reverse
        y = np.concatenate([2 * xc[0] - xc[nfact:0:-1], xc, 2 * xc[-1] - xc[-2:-nfact - 2:-1]])
        y, _ = lfilter(b1, a1, y, zi=zi * y[0])
        y = y[::-1]
        y, _ = lfilter(b1, a1, y, zi=zi * y[0])
        out = y[::-1][nfact:nfact + xc.size]               # MATLAB ytemp(end-nfact:-1:nfact+1)
    else:
        # ffOneChan: the reflected ends filtered as separate pieces, with the filter state carried over
        xt = -xc[nfact:0:-1] + 2 * xc[0]
        _, zo = lfilter(b1, a1, xt, zi=zi * xt[0])
        yc2, zo = lfilter(b1, a1, xc, zi=zo)
        xt = -xc[-2:-nfact - 2:-1] + 2 * xc[-1]
        yc3, _ = lfilter(b1, a1, xt, zi=zo)
        _, zo = lfilter(b1, a1, yc3[::-1], zi=zi * yc3[-1])
        yc5, _ = lfilter(b1, a1, yc2[::-1], zi=zo)
        out = yc5[::-1]
    return out.reshape(x0.shape)


def sinc(x):
    """MATLAB sinc(x): sin(pi x)./(pi x), with 1 where x == 0."""
    x = np.asarray(x, dtype=float)
    z = x == 0
    xs = np.where(z, 1.0, x)
    y = np.sin(np.pi * xs) / (np.pi * xs)
    return np.where(z, 1.0, y)



def fullfile(*parts):
    """MATLAB fullfile on Linux and macOS: a leading '/' on a later part does not discard the earlier parts
    (fullfile('/a/', '/b') is '/a/b'; Python's os.path.join would give '/b')."""
    parts = [str(x) for x in parts if x is not None and str(x) != ""]
    if not parts:
        return ""
    s = re.sub(r"/+", "/", "/".join(parts))
    while "/./" in s:
        s = s.replace("/./", "/")
    return s
