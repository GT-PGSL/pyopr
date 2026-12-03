"""Read MATLAB -v7.3 .mat files (HDF5) into pyopr's MATLAB value model (pyopr.mvalue).

Used to read MATLAB OPR reference outputs. Not a port of OPR code.

HDF5 stores MATLAB arrays with their dimensions reversed (MATLAB is column-major), so every array is
transposed back to MATLAB's (row, column) layout here. Function handles are returned as FunctionHandle:
simple handles as MATLAB stores them, anonymous ones as their func2str text (for example in the param_* fields of
CReSIS's products), and struct('pyopr_function_handle', func2str(f)) as written by
scripts/01_single_records/mat_sanitize.m.
"""
import h5py
import numpy as np

from .mvalue import FunctionHandle, StructArray

_NUMERIC = {"double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}


def _cls(obj):
    c = obj.attrs.get("MATLAB_class")
    return c.decode() if isinstance(c, bytes) else c


def _field_names(group):
    raw = group.attrs.get("MATLAB_fields")
    if raw is None:
        return list(group.keys())
    out = []
    for v in raw:
        a = np.asarray(v).ravel()
        out.append(b"".join(a).decode() if a.dtype.kind == "S" else "".join(chr(c) for c in a))
    return out


def _empty(obj, cls):
    dims = tuple(int(x) for x in np.asarray(obj[()]).ravel())
    if cls == "char":
        return ""
    if cls == "cell":
        return np.empty(dims[:2] if len(dims) >= 2 else (0, 0), dtype=object)
    if cls == "struct":
        return StructArray()
    if cls == "logical":
        return np.zeros(dims[:2], dtype=bool)
    return np.zeros(dims[:2], dtype=np.float64)


def _value(f, obj):
    cls = _cls(obj)
    if isinstance(obj, h5py.Group):
        if cls == "function_handle":
            # MATLAB stores a function handle as a group whose 'function_handle' struct holds the
            # function name and the handle type; simple (named) and anonymous handles are supported
            g = obj["function_handle"]
            ftype = _value(f, g["type"])
            if ftype == "anonymous":
                # MATLAB stores the text as 'sf%<n>@(...)...'; func2str gives the part from '@'. The captured
                # workspace (an object in #subsystem#) is not read.
                text = _value(f, g["function"])
                return FunctionHandle(text[text.index("@"):])
            if ftype != "simple":
                raise NotImplementedError(f"function handle of type {ftype!r}")
            return FunctionHandle(_value(f, g["function"]))
        if cls != "struct":
            raise NotImplementedError(f"group of class {cls}")
        names = _field_names(obj)
        # struct array: fields are reference datasets without a MATLAB class of their own
        first = obj[names[0]] if names else None
        if first is not None and isinstance(first, h5py.Dataset) and first.dtype == h5py.ref_dtype \
                and _cls(first) is None:
            refs = {n: np.asarray(obj[n][()]).T for n in names}
            shape = refs[names[0]].shape
            if shape[0] != 1 and shape[1] != 1:
                raise NotImplementedError("2-D struct arrays")
            n_el = refs[names[0]].size
            out = StructArray()
            for i in range(n_el):
                out.append({n: _value(f, f[refs[n].ravel(order="F")[i]]) for n in names})
            return out
        d = {n: _value(f, obj[n]) for n in names}
        if list(d.keys()) == ["pyopr_function_handle"]:
            return FunctionHandle(d["pyopr_function_handle"])
        return d
    if obj.attrs.get("MATLAB_empty", 0):
        return _empty(obj, cls)
    a = obj[()]
    if cls == "cell":
        refs = np.asarray(a).T
        out = np.empty(refs.shape, dtype=object)
        for idx in np.ndindex(refs.shape):
            out[idx] = _value(f, f[refs[idx]])
        return out
    if cls == "char":
        arr = np.asarray(a).T
        if arr.shape[0] != 1:
            raise NotImplementedError("multi-row char arrays")
        return "".join(chr(c) for c in arr.ravel())
    if cls == "logical":
        return np.asarray(a).T.astype(bool)
    if cls in _NUMERIC:
        arr = np.asarray(a)
        if arr.dtype.names and "real" in arr.dtype.names:
            arr = arr["real"] + 1j * arr["imag"]
        return arr.T
    if cls == "struct":
        raise NotImplementedError("struct stored as a dataset")
    raise NotImplementedError(f"MATLAB class {cls}")


def _v5_value(x):
    """scipy.io.loadmat value (struct_as_record, squeeze_me False) to pyopr's MATLAB value model."""
    import scipy.io.matlab as sm
    if isinstance(x, np.ndarray) and x.dtype.names:
        els = [{k: _v5_value(e[k]) for k in x.dtype.names} for e in x.ravel(order="F")]
        if len(els) == 1:
            return els[0]
        return StructArray(els)
    if isinstance(x, np.ndarray) and x.dtype == object:
        out = np.empty(x.shape, dtype=object)
        for idx in np.ndindex(x.shape):
            out[idx] = _v5_value(x[idx])
        return out
    if isinstance(x, sm.MatlabFunction):
        raise NotImplementedError("function handles in -v7 files")
    if isinstance(x, np.ndarray) and x.dtype.kind == "U":
        return "".join(x.ravel().tolist()) if x.size else ""
    return np.asarray(x)


def loadmat(fn, names=None):
    """Variables of a MATLAB .mat file (-v7.3 HDF5; older -v7 files through scipy) as a dict, in pyopr's
    MATLAB value model."""
    if not h5py.is_hdf5(fn):
        import scipy.io
        m = scipy.io.loadmat(fn, variable_names=names, squeeze_me=False, struct_as_record=True, chars_as_strings=True)
        return {k: _v5_value(v) for k, v in m.items() if not k.startswith("__")}
    with h5py.File(fn, "r") as f:
        # MATLAB's internal groups (#refs#, #subsystem# for objects such as string or datetime) are not variables
        keys = [k for k in f.keys() if not k.startswith("#") and (names is None or k in names)]
        return {k: _value(f, f[k]) for k in keys}


def variables(fn):
    """Names and MATLAB sizes of the variables in a -v7.3 file (MATLAB whos('-file', fn))."""
    out = {}
    with h5py.File(fn, "r") as f:
        for k in f.keys():
            if k.startswith("#"):
                continue
            o = f[k]
            if isinstance(o, h5py.Dataset):
                if o.attrs.get("MATLAB_empty", 0):
                    size = tuple(int(x) for x in np.asarray(o[()]).ravel())
                else:
                    size = tuple(reversed(o.shape))
            else:
                size = (1, 1)
            out[k] = size
    return out


def load_columns(fn, name, c0, c1):
    """MATLAB x(:, c0:c1) (or x(:, c0:c1, :)) of variable `name`, columns 1-based inclusive, read without
    loading the whole variable (MATLAB matfile partial loading). HDF5 holds the variable with reversed
    dimensions, so MATLAB column c is HDF5 row c-1."""
    with h5py.File(fn, "r") as f:
        d = f[name]
        cls = _cls(d)
        if d.ndim == 2:
            a = d[c0 - 1:c1, :]  # HDF5 (columns, rows) -> rows c0-1 .. c1-1
            a = a.T
        elif d.ndim == 3:
            a = d[:, c0 - 1:c1, :]  # HDF5 (pages, columns, rows)
            a = np.transpose(a, (2, 1, 0))
        else:
            raise NotImplementedError(f"{d.ndim}-D variable {name}")
        if cls == "logical":
            a = a.astype(bool)
        return a
