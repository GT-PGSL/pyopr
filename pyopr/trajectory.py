"""Record positions: port of the trajectory part of data_load and the lever-arm functions it calls.

Port of (OPR commit cae962a):
- opr/matlab/processing/data_load.m, lines 1099-1139 (reference and per wf-adc trajectories)
- opr/matlab/processing/trajectory_with_leverarm.m (whole function)
- opr/matlab/processing/lever_arm.m, lines 75-99 (set-up), 626-653 (GPS antenna: 2017_Greenland_P3 with
  ATM, NMEA or DMS GPS), 971-973, 2481-2532 (RDS antenna elements on the P-3, 2010-2019 seasons) and
  3477-3507 (phase centres)
- opr/matlab/general/physical_constants.m, line 54 (WGS84.spheroid = wgs84Ellipsoid('meter'))

MATLAB Mapping Toolbox functions used by OPR are reproduced: geodetic2ecef and enu2ecef (closed form) and
ecef2geodetic (Bowring's method with the same iteration rule), with angles in degrees as OPR calls them.

Seasons, GPS sources and radars other than those listed raise NotImplementedError.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy

import numpy as np

from .mvalue import FunctionHandle
from .records import opr_output_dir

# WGS84 (physical_constants.m line 54: wgs84Ellipsoid('meter'))
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


def _sind(x):
    return np.sin(np.deg2rad(x))


def _cosd(x):
    return np.cos(np.deg2rad(x))


def geodetic2ecef(lat, lon, h, a=WGS84_A, e2=WGS84_E2):
    """MATLAB geodetic2ecef(spheroid, lat, lon, h), degrees."""
    sinphi, cosphi = _sind(lat), _cosd(lat)
    N = a / np.sqrt(1 - e2 * sinphi ** 2)
    rho = (N + h) * cosphi
    z = (N * (1 - e2) + h) * sinphi
    return rho * _cosd(lon), rho * _sind(lon), z


def enu2ecef(xEast, yNorth, zUp, lat0, lon0, h0):
    """MATLAB enu2ecef(xEast, yNorth, zUp, lat0, lon0, h0, spheroid), degrees."""
    x0, y0, z0 = geodetic2ecef(lat0, lon0, h0)
    cosPhi, sinPhi = _cosd(lat0), _sind(lat0)
    cosLambda, sinLambda = _cosd(lon0), _sind(lon0)
    t = cosPhi * zUp - sinPhi * yNorth
    w = sinPhi * zUp + cosPhi * yNorth
    u = cosLambda * t - sinLambda * xEast
    v = sinLambda * t + cosLambda * xEast
    return x0 + u, y0 + v, z0 + w


def ecef2geodetic(x, y, z, a=WGS84_A, f=WGS84_F):
    """MATLAB ecef2geodetic(spheroid, x, y, z): lat, lon (degrees), h; Bowring's method, iterated while any
    reduced latitude changes (at most 5 more times)."""
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    b = (1 - f) * a
    e2 = f * (2 - f)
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
    sinphi = np.sin(phi)
    N = a / np.sqrt(1 - e2 * sinphi ** 2)
    h = rho * np.cos(phi) + (z + e2 * N * sinphi) * sinphi - N
    lam = np.arctan2(y, x)
    return np.rad2deg(phi), np.rad2deg(lam), h


def lever_arm(param, tx_weights, rxchannel):
    """Port of lever_arm.m for the 2017 Greenland P-3 RDS with ATM/NMEA/DMS GPS: phase centre (3, 1) in metres
    relative to the GPS antenna (x forward, y right, z down)."""
    if param["gps_source"].lower() == "na":
        raise ValueError("Cannot call lever arm function with gps source of NA (no GPS data).")
    i = param["gps_source"].find("-")
    gps_source = param["gps_source"][:i] if i >= 0 else param["gps_source"]
    radar_name, _, _ = opr_output_dir(param["radar_name"])
    season = param["season_name"]
    if season.lower().endswith("sim"):
        season = season[:-3]
    p3_gps = {"2019_greenland_p3": ("atm", "nmea", "dms", "novatel"), "2018_greenland_p3": ("atm", "nmea", "dms"),
              "2017_antarctica_p3": ("atm", "nmea", "dms"), "2017_greenland_p3": ("atm", "nmea", "dms")}
    if season.lower() not in p3_gps or gps_source.lower() not in p3_gps[season.lower()]:
        raise NotImplementedError(f"lever arm for season {season} with GPS source {gps_source}")
    # lever_arm.m lines 650-652 (inches to metres)
    gps = {"x": -752.75 * 0.0254, "y": 0 * 0.0254, "z": -217.4 * 0.0254}
    if radar_name != "rds":
        raise NotImplementedError(f"lever arm for radar {radar_name}")
    # lever_arm.m lines 2481-2532: offsets from the ground plane and element positions (inches)
    XYZ_offset = np.array([
        [0] * 15,
        [1.8, 0.4, 1.5, 0, -1.5, -0.4, -1.8, 2, 2, 2.1, 2.1, -2.1, -2.1, -2, -2],
        [-15.4, -14.8, -16.5, -13.3, -16.5, -14.8, -15.4, -16.7, -16.7, -16.7, -16.7, -16.7, -16.7, -16.7, -16.7]],
        dtype=float)
    LArx = np.array([
        [-587.7, -88.6, -72.8], [-587.7, -58.7, -71], [-587.7, -30.4, -69.2], [-587.7, 0, -68.1],
        [-587.7, 30.4, -69.2], [-587.7, 58.7, -71], [-587.7, 88.6, -72.8],
        [-586.3, -549.2, -128.7], [-586.3, -520.6, -125.2], [-586.3, -491.2, -121.6], [-586.3, -462.2, -118.1],
        [-586.3, 462.2, -118.1], [-586.3, 491.2, -121.6], [-586.3, 520.6, -125.2], [-586.3, 549.2, -128.7]],
        dtype=float).T
    LArx = LArx + XYZ_offset
    LArx[0, :] = LArx[0, :] * 0.0254 - gps["x"]
    LArx[1, :] = LArx[1, :] * 0.0254 - gps["y"]
    LArx[2, :] = LArx[2, :] * 0.0254 - gps["z"]
    LAtx = LArx[:, 0:7]
    rx = np.asarray(rxchannel, dtype=float).ravel()
    tw = np.asarray(tx_weights, dtype=float).ravel() if tx_weights is not None else np.zeros(0)
    if rx.size == 1 and rx[0] == 0:
        rx = np.array([4.0])
        tw = np.ones(LAtx.shape[1])
    # Phase centres (lever_arm.m lines 3477-3507)
    A = tw[~np.isnan(tw)]
    magsum = np.sum(A)
    if magsum == 0:
        LAtx_pc = LAtx.mean(axis=1, keepdims=True)
    else:
        LAtx_pc = (LAtx @ A / magsum).reshape(3, 1)  # MATLAB dot(LAtx(k,:), A)/magsum
    rx_cols = LArx[:, rx.astype(int) - 1]  # MATLAB LArx(:, rxchannel), 1-based
    return (rx_cols.mean(axis=1, keepdims=True) + LAtx_pc) / 2


LEVER_ARM_FUNCTIONS = {"lever_arm": lever_arm}


def trajectory_with_leverarm(gps, param):
    """Port of trajectory_with_leverarm.m: gps (records) with lat, lon, elev moved to the phase centre."""
    gps = copy.copy(gps)
    fh = param["lever_arm_fh"]
    if fh is None or (isinstance(fh, np.ndarray) and fh.size == 0):
        return gps
    if isinstance(fh, np.ndarray):
        la = fh
    else:
        if not isinstance(fh, FunctionHandle) or fh.name not in LEVER_ARM_FUNCTIONS:
            raise NotImplementedError(f"lever arm function {fh!r}")
        la = LEVER_ARM_FUNCTIONS[fh.name](param, param["tx_weights"], param["rx_path"])
        la = la.mean(axis=1, keepdims=True)
    roll = np.asarray(gps["roll"], dtype=float).ravel()
    pitch = np.asarray(gps["pitch"], dtype=float).ravel()
    heading = np.asarray(gps["heading"], dtype=float).ravel()
    lat = np.asarray(gps["lat"], dtype=float).ravel()
    lon = np.asarray(gps["lon"], dtype=float).ravel()
    elev = np.asarray(gps["elev"], dtype=float).ravel()
    n = roll.size
    pc = np.zeros((3, n))
    lav = la.ravel()
    for r in range(n):
        ch, sh = np.cos(heading[r]), np.sin(heading[r])
        cp, sp = np.cos(pitch[r]), np.sin(pitch[r])
        cr, sr = np.cos(roll[r]), np.sin(roll[r])
        R = (np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
             @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
             @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
        v = R @ lav
        # MATLAB enu2ecef(phase_center(2), phase_center(1), -phase_center(3), lat, lon, elev, spheroid)
        pc[0, r], pc[1, r], pc[2, r] = enu2ecef(v[1], v[0], -v[2], lat[r], lon[r], elev[r])
    la_, lo_, el_ = ecef2geodetic(pc[0, :], pc[1, :], pc[2, :])
    gps["lat"], gps["lon"], gps["elev"] = la_.reshape(1, -1), lo_.reshape(1, -1), el_.reshape(1, -1)
    return gps


def _fir1(x, presums):
    from .data_load import fir_dec_simple
    return fir_dec_simple(x, presums)


def data_load_trajectories(param, hdr, records, wfs):
    """data_load.m lines 1099-1139: hdr.ref (reference trajectory) and hdr.records{img, wf_adc}."""
    presums = int(np.asarray(param["load"]["presums"]).ravel()[0])
    lever_arm_fh = param["radar"]["lever_arm_fh"]
    tp = {"gps_source": records["gps_source"], "season_name": param["season_name"],
          "radar_name": param["radar_name"], "rx_path": np.array([[0.0]]), "tx_weights": None,
          "lever_arm_fh": lever_arm_fh}
    hdr["ref"] = trajectory_with_leverarm(records, tp)
    imgs = [np.asarray(x, dtype=float) for x in np.asarray(param["load"]["imgs"], dtype=object).ravel(order="F")]
    nw = max(img.shape[0] for img in imgs)
    out = np.empty((len(imgs), nw), dtype=object)
    for i, img in enumerate(imgs):
        for wa in range(img.shape[0]):
            wf, adc = int(img[wa, 0]), int(img[wa, 1])
            if lever_arm_fh is None or (isinstance(lever_arm_fh, np.ndarray) and lever_arm_fh.size == 0):
                r = copy.copy(records)
                for k in ("lat", "lon", "elev", "roll", "pitch", "heading"):
                    r[k] = _fir1(records[k], presums)
            else:
                rx = np.asarray(wfs[wf - 1]["rx_paths"], dtype=float).ravel()[adc - 1]  # wfs(wf).rx_paths(adc)
                tp = {"gps_source": records["gps_source"], "season_name": param["season_name"],
                      "radar_name": param["radar_name"], "rx_path": np.array([[rx]]),
                      "tx_weights": wfs[wf - 1]["tx_weights"], "lever_arm_fh": lever_arm_fh}
                r = trajectory_with_leverarm(records, tp)
                for k in ("lat", "lon", "elev", "roll", "pitch", "heading"):
                    r[k] = _fir1(r[k], presums)
            r["offset"] = np.asarray(r["offset"])[:, 0:r["offset"].shape[1] - presums + 1:presums]
            r = {k: v for k, v in r.items() if k not in ("gps_time", "surface")}
            out[i, wa] = r
    hdr["records"] = out
    return hdr
