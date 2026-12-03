"""The single entry point for discrete Fourier transforms in pyopr (decision 2026-11-06).

A thin layer over NumPy's FFT (pocketfft), with MATLAB's calling convention where pyopr needs it: `fft(x, n,
axis)` pads or truncates to n points along `axis`, as MATLAB's fft(x, n, dim). NumPy (2.0 and later) computes
single-precision inputs in single precision, as MATLAB does; the results can differ from MATLAB's (FFTW) at the
rounding level. Routing every transform through this module lets a different library (for example pyFFTW) be
tried in one place if FFT rounding trips an acceptance criterion. Not a port of OPR code.
"""
import numpy as np


def fft(x, n=None, axis=0):
    """MATLAB fft(x, n, dim) with dim = axis + 1."""
    return np.fft.fft(x, n, axis=axis)


def ifft(x, n=None, axis=0):
    """MATLAB ifft(x, n, dim) with dim = axis + 1."""
    return np.fft.ifft(x, n, axis=axis)


def fftshift(x, axes=None):
    """MATLAB fftshift (axes=None: all axes, as MATLAB fftshift(x) for vectors)."""
    return np.fft.fftshift(x, axes=axes)


def ifftshift(x, axes=None):
    """MATLAB ifftshift."""
    return np.fft.ifftshift(x, axes=axes)
