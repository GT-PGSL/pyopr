"""Task 04.02: array_proc defaults, including the phase-preserving rules of array_proc.m 276, 296, 306, applied as
its comments describe (decision 2026-11-09). MATLAB OPR cae962a goes on in these cases: with line_rng -5:5 its
standardphase averages 11 lines coherently."""
import numpy as np
import pytest

from pyopr.array import (ERR_BIN_RNG, ERR_LINE_RNG, STANDARD_METHOD, STANDARDPHASE_METHOD, array_proc,
                         array_proc_defaults, array_proc_sv)
from pyopr.mvalue import FunctionHandle


def test_standardphase_with_line_rng_stops_where_opr_averages():
    with pytest.raises(ValueError, match=r"line_rng must be \[0\]") as e:
        array_proc_defaults({"array": {"method": "standardphase", "line_rng": np.arange(-5, 6)}})
    assert str(e.value) == ERR_LINE_RNG


def test_standardphase_with_bin_rng_stops():
    with pytest.raises(ValueError) as e:
        array_proc_defaults({"array": {"method": "standardphase", "bin_rng": np.array([-1, 0, 1])}})
    assert str(e.value) == ERR_BIN_RNG


def test_blank_line_rng_defaults_to_zero_for_standardphase():
    p, theta = array_proc_defaults({"array": {"method": "standardphase"}})
    a = p["array"]
    assert a["method"] == [STANDARDPHASE_METHOD]
    assert list(a["line_rng"]) == [0] and a["dline"] == 1
    assert list(a["bin_rng"]) == [0] and a["tomo_en"] is False
    assert theta.shape == (1, 1) and theta[0, 0] == 0


def test_standard_defaults_as_opr():
    p, _ = array_proc_defaults({"array": {"method": "standard"}})
    a = p["array"]
    assert a["method"] == [STANDARD_METHOD]
    assert list(a["line_rng"]) == list(range(-5, 6)) and a["dline"] == 6
    assert a["window"] == FunctionHandle("boxcar")


def test_cresis_standardphase_settings_accepted():
    p, _ = array_proc_defaults({"array": {"method": "standardphase", "line_rng": 0, "dline": 1, "bin_rng": 0}})
    assert list(p["array"]["line_rng"]) == [0]


def test_music_not_ported():
    with pytest.raises(NotImplementedError):
        array_proc_defaults({"array": {"method": "music"}})


def test_mvdr_distortionless_and_matches_formula():
    """MVDR (array_proc.m 1348-1366): unit gain toward nadir; equals the closed form on random data."""
    rng = np.random.default_rng(2)
    Nt, Nx, Nc = 12, 40, 6
    din = (rng.standard_normal((Nt, Nx, 1, 1, Nc)) + 1j * rng.standard_normal((Nt, Nx, 1, 1, Nc)))
    fcs = [[{"pos": np.vstack([np.zeros(Nx), np.full(Nx, 0.37 * c), np.zeros(Nx)]), "roll": np.zeros(Nx)} for c in range(Nc)]]
    param = {"array": {"method": "mvdr", "line_rng": np.arange(-2, 3), "dline": 1,
                       "DCM": {"bin_rng": np.arange(-1, 2), "line_rng": np.arange(-6, 7)}},
             "array_proc": {"bin0": 0, "fcs": fcs, "wfs": {"fc": 195e6}}}
    _, dout = array_proc(param, [din])
    from pyopr.array import array_proc_sv
    _, sv = array_proc_sv(195e6, [0.37 * c for c in range(Nc)], [0.0] * Nc, {"theta": [0.0]})
    s = sv[:, 0]
    b, rl = 5, 20                                   # 0-based bin and line, interior
    Y = din[b - 1:b + 2, rl - 6:rl + 7, 0, 0, :].reshape(-1, Nc, order="F").T      # (Nc, K_D)
    R = Y @ Y.conj().T / Y.shape[1]
    w = s.conj() @ np.linalg.inv(R)
    X = din[b, rl - 2:rl + 3, 0, 0, :].T
    ref = np.mean(np.abs(w @ X) ** 2) / np.abs(w @ s) ** 2
    j = rl - 2                                      # output lines start at MATLAB line 3 (1 - min(line_rng))
    assert abs(dout["img"][b, j] - ref) <= 1e-5 * ref


def test_steered_beams_enable_tomo():
    p, theta = array_proc_defaults({"array": {"method": "standardphase", "theta": np.arange(-10, 11, 5)}})
    assert p["array"]["Nsv"] == 5 and p["array"]["tomo_en"] is True
    assert np.allclose(theta.ravel(), np.deg2rad(np.arange(-10, 11, 5)))


def test_sv_grid_nsv1_is_nadir():
    theta = array_proc_sv(1, None, None, 1)
    assert theta.shape == (1, 1) and theta[0, 0] == 0


def test_standardphase_is_windowed_delay_and_sum():
    rng = np.random.default_rng(1)
    Nt, Nx, Nc = 8, 5, 6
    din = (rng.standard_normal((Nt, Nx, 1, 1, Nc)) + 1j * rng.standard_normal((Nt, Nx, 1, 1, Nc))).astype(np.complex64)
    pos = np.zeros((3, Nx))
    fcs = [[{"pos": pos + np.array([[0], [0.5 * c], [0.1 * c]]), "roll": np.zeros(Nx)} for c in range(Nc)]]
    param = {"array": {"method": "standardphase", "line_rng": 0, "dline": 1, "window": FunctionHandle("hanning")},
             "array_proc": {"bin0": 0, "fcs": fcs, "wfs": {"fc": 195e6}}}
    _, dout = array_proc(param, [din])
    assert dout["img"].dtype == np.complex64 and dout["img"].shape == (Nt, Nx)
    _, sv = array_proc_sv(195e6, [0.5 * c for c in range(Nc)], [0.1 * c for c in range(Nc)], {"theta": [0.0]})
    from pyopr.mfuncs import hanning
    w = hanning(Nc).ravel(); w = w / w.sum()
    ref = np.einsum("c,btc->bt", np.conj(sv[:, 0]) * w, din[:, :, 0, 0, :])
    assert np.max(np.abs(dout["img"] - ref)) < 1e-5 * np.max(np.abs(ref))
    param["array"]["method"] = "standard"
    param["array"]["line_rng"] = np.arange(-1, 2)
    param["array"]["dline"] = 1
    _, dpow = array_proc(param, [din])
    # interior line 3 (MATLAB 1-based lines 2..4 -> rline 3 uses lines 2, 3, 4)
    j = 1                                                        # second output line = rline 3
    assert np.allclose(dpow["img"][:, j], np.mean(np.abs(ref[:, 1:4]) ** 2, axis=1), rtol=1e-5)
