"""Value-by-value comparison of pyopr output with MATLAB OPR output (stage note, acceptance criteria).

compare(py, ml) walks both values in pyopr's MATLAB value model and records every difference with its path.
Criterion S3 for intermediate outputs: integers and text identical; for doubles the relative difference
epsilon = ||py - ml||_2 / ||ml||_2 <= 1e-6 (1e-5 where MATLAB stores single precision). NaN and Inf must
sit at the same places with the same sign. Not a port of OPR code.
"""
from dataclasses import dataclass, field

import numpy as np

from .mvalue import FunctionHandle, StructArray


@dataclass
class Report:
    differences: list = field(default_factory=list)  # (path, description)
    n_compared: int = 0
    max_eps: float = 0.0
    max_eps_path: str = ""
    order_notes: list = field(default_factory=list)  # field order differs (not a value difference)

    @property
    def passed(self):
        return not self.differences

    def add(self, path, what):
        self.differences.append((path, what))

    def summary(self):
        return (f"compared {self.n_compared} values; differences {len(self.differences)}; "
                f"largest epsilon {self.max_eps:.3e} at {self.max_eps_path or '-'}")


def _kind(v):
    if isinstance(v, StructArray):
        return "struct array"
    if isinstance(v, dict):
        return "struct"
    if isinstance(v, str):
        return "char"
    if isinstance(v, FunctionHandle):
        return "function_handle"
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return "cell"
        if v.dtype == bool:
            return "logical"
        if np.iscomplexobj(v):
            return "complex"
        return "numeric"
    return type(v).__name__


def compare(py, ml, path="", report=None, tol=1e-6, skip=()):
    """Compare a pyopr value with a MATLAB value; returns a Report. `skip`: paths not compared."""
    r = report if report is not None else Report()
    if path in skip:
        return r
    kp, km = _kind(py), _kind(ml)
    # a 1x1 struct array and a scalar struct are the same in MATLAB
    if kp == "struct array" and km == "struct" and len(py) == 1:
        py, kp = py[0], "struct"
    if km == "struct array" and kp == "struct" and len(ml) == 1:
        ml, km = ml[0], "struct"
    if kp != km:
        r.add(path, f"type {kp} vs MATLAB {km}")
        return r
    if kp == "struct":
        if list(py.keys()) != list(ml.keys()):
            if set(py.keys()) != set(ml.keys()):
                r.add(path, f"fields only in pyopr {sorted(set(py) - set(ml))}, only in MATLAB {sorted(set(ml) - set(py))}")
            else:
                r.order_notes.append(path)
        for k in ml:
            if k in py:
                compare(py[k], ml[k], f"{path}.{k}" if path else k, r, tol, skip)
        return r
    if kp == "struct array":
        if len(py) != len(ml):
            r.add(path, f"struct array length {len(py)} vs MATLAB {len(ml)}")
            return r
        for i, (a, b) in enumerate(zip(py, ml)):
            compare(a, b, f"{path}({i + 1})", r, tol, skip)
        return r
    if kp == "cell":
        if py.shape != ml.shape:
            r.add(path, f"cell size {py.shape} vs MATLAB {ml.shape}")
            return r
        for idx in np.ndindex(ml.shape):
            compare(py[idx], ml[idx], f"{path}{{{','.join(str(i + 1) for i in idx)}}}", r, tol, skip)
        return r
    r.n_compared += 1
    if kp in ("char", "function_handle"):
        if py != ml:
            r.add(path, f"{py!r} vs MATLAB {ml!r}")
        return r
    if py.shape != ml.shape:
        # MATLAB empties: 0x0 and 1x0 are both "empty"; record but compare as empty
        if py.size == 0 and ml.size == 0:
            r.add(path, f"empty size {py.shape} vs MATLAB {ml.shape}")
        else:
            r.add(path, f"size {py.shape} vs MATLAB {ml.shape}")
        return r
    if kp == "logical":
        if not np.array_equal(py, ml):
            r.add(path, f"logical values differ at {int(np.sum(py != ml))} places")
        return r
    a = np.asarray(py, dtype=np.complex128 if kp == "complex" else np.float64)
    b = np.asarray(ml, dtype=a.dtype)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        r.add(path, "NaN at different places")
        return r
    inf_a, inf_b = np.isinf(a), np.isinf(b)
    if not np.array_equal(inf_a, inf_b) or not np.array_equal(a[inf_a], b[inf_b]):
        r.add(path, "Inf at different places or signs")
        return r
    fin = np.isfinite(b)
    if kp != "complex" and np.all(b[fin] == np.round(b[fin])) and not np.array_equal(a[fin], b[fin]):
        r.add(path, f"integer values differ at {int(np.sum(a[fin] != b[fin]))} places")
        return r
    nb = np.linalg.norm(b[fin])
    d = np.linalg.norm(a[fin] - b[fin])
    eps = d / nb if nb > 0 else d
    if eps > r.max_eps:
        r.max_eps, r.max_eps_path = eps, path
    if eps > tol:
        r.add(path, f"epsilon {eps:.3e} > {tol:g}")
    return r
