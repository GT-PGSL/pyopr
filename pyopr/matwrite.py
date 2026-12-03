"""Write MATLAB -v7.3 .mat files (HDF5) from pyopr's MATLAB value model; counterpart of pyopr.matfile.

pyopr's products use OPR's file layout (decision 2026-11-05, output file format): the variables OPR saves, with
OPR's names and MATLAB classes, in files MATLAB loads with `load`. Not a port of OPR code.

MATLAB's conventions reproduced: 512-byte MATLAB header (user block); MATLAB_class attribute on every
variable; dimensions reversed (MATLAB is column-major); char as uint16 (MATLAB_int_decode 2); logical as
uint8 (MATLAB_int_decode 1); empty arrays as their dimensions with MATLAB_empty; complex as a compound of
real and imag; structs as groups with MATLAB_fields; struct arrays and cell arrays through object references
into /#refs#; simple function handles in MATLAB's function_handle layout.
"""
import datetime
import os

import h5py
import numpy as np

from .mvalue import FunctionHandle, StructArray

_CLASS = {np.dtype(np.float64): "double", np.dtype(np.float32): "single", np.dtype(np.int8): "int8",
          np.dtype(np.uint8): "uint8", np.dtype(np.int16): "int16", np.dtype(np.uint16): "uint16",
          np.dtype(np.int32): "int32", np.dtype(np.uint32): "uint32", np.dtype(np.int64): "int64",
          np.dtype(np.uint64): "uint64", np.dtype(np.complex128): "double", np.dtype(np.complex64): "single"}
_VLEN_S1 = h5py.vlen_dtype(np.dtype("S1"))


def _attrs(obj, cls, **extra):
    obj.attrs.create("MATLAB_class", np.bytes_(cls))
    for k, v in extra.items():
        obj.attrs.create(k, v)


def _fields_attr(obj, names):
    arr = np.empty(len(names), dtype=object)
    for i, n in enumerate(names):
        arr[i] = np.frombuffer(n.encode(), dtype="S1")
    obj.attrs.create("MATLAB_fields", arr, dtype=_VLEN_S1)


class _Writer:
    def __init__(self, f):
        self.f = f
        self.refs = f.require_group("#refs#")
        self.n = 0

    def _ref_name(self):
        # MATLAB names references a, b, ..., z, ba, bb, ...; any unique name is valid
        self.n += 1
        k, s = self.n, ""
        while k:
            k, r = divmod(k, 26)
            s = chr(ord("a") + r) + s
        return s

    def write(self, parent, name, v):
        """Write value v as parent[name]; returns the created object."""
        if isinstance(v, FunctionHandle):
            return self._fh(parent, name, v)
        if isinstance(v, StructArray):
            if len(v) == 1:
                return self._struct(parent, name, v[0])
            return self._struct_array(parent, name, v)
        if isinstance(v, dict):
            return self._struct(parent, name, v)
        if isinstance(v, str):
            if v == "":
                return self._empty(parent, name, "char", (0, 0))
            d = parent.create_dataset(name, data=np.array([[ord(c) for c in v]], dtype=np.uint16).T)
            _attrs(d, "char", MATLAB_int_decode=np.int32(2))
            return d
        if isinstance(v, (bool, np.bool_)):
            v = np.array([[v]])
        if isinstance(v, (int, float)):
            v = np.array([[float(v)]])
        a = np.asarray(v)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        if a.dtype == object:
            return self._cell(parent, name, a)
        if a.dtype == bool:
            if a.size == 0:
                return self._empty(parent, name, "logical", a.shape)
            d = parent.create_dataset(name, data=np.ascontiguousarray(a.T).astype(np.uint8))
            _attrs(d, "logical", MATLAB_int_decode=np.int32(1))
            return d
        cls = _CLASS.get(a.dtype)
        if cls is None:
            raise NotImplementedError(f"MATLAB class for dtype {a.dtype}")
        if a.size == 0:
            return self._empty(parent, name, cls, a.shape)
        data = np.ascontiguousarray(a.T)  # MATLAB column-major: reversed dimensions in HDF5
        if np.iscomplexobj(data):
            base = np.float32 if data.dtype == np.complex64 else np.float64
            ct = np.dtype([("real", base), ("imag", base)])
            out = np.empty(data.shape, dtype=ct)
            out["real"], out["imag"] = data.real, data.imag
            data = out
        d = parent.create_dataset(name, data=data)
        _attrs(d, cls)
        return d

    def _empty(self, parent, name, cls, shape):
        dims = np.array(list(shape) if len(shape) >= 2 else [0, 0], dtype=np.uint64)
        d = parent.create_dataset(name, data=dims)
        _attrs(d, cls, MATLAB_empty=np.uint8(1))
        return d

    def _struct(self, parent, name, d):
        g = parent.create_group(name)
        _attrs(g, "struct")
        _fields_attr(g, list(d.keys()))
        for k, v in d.items():
            self.write(g, k, v)
        return g

    def _ref(self, v):
        nm = self._ref_name()
        obj = self.write(self.refs, nm, v)
        return obj.ref

    def _struct_array(self, parent, name, sa):
        g = parent.create_group(name)
        _attrs(g, "struct")
        names = list(sa[0].keys()) if len(sa) else []
        _fields_attr(g, names)
        for k in names:
            refs = np.array([[self._ref(e[k])] for e in sa], dtype=h5py.ref_dtype)  # MATLAB (1, N) -> HDF5 (N, 1)
            g.create_dataset(k, data=refs, dtype=h5py.ref_dtype)
        return g

    def _cell(self, parent, name, a):
        if a.size == 0:
            return self._empty(parent, name, "cell", a.shape)
        refs = np.empty(a.T.shape, dtype=h5py.ref_dtype)
        for idx in np.ndindex(a.shape):
            refs[idx[::-1]] = self._ref(a[idx])
        d = parent.create_dataset(name, data=refs, dtype=h5py.ref_dtype)
        _attrs(d, "cell")
        return d

    def _fh(self, parent, name, fh):
        """A simple function handle as MATLAB stores it (group of class function_handle)."""
        if fh.name.startswith("@"):
            raise NotImplementedError(f"writing an anonymous function handle ({fh.name})")
        g = parent.create_group(name)
        _attrs(g, "function_handle", MATLAB_object_decode=np.int32(1))
        _fields_attr(g, ["matlabroot", "separator", "sentinel", "function_handle"])
        self.write(g, "matlabroot", "/")
        self.write(g, "separator", "/")
        self.write(g, "sentinel", "@")
        self.write(g, "function_handle", {"function": fh.name, "type": "simple", "file": ""})
        return g


def _header():
    now = datetime.datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    text = f"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: {now} HDF5 schema 1.00 .".encode()
    hdr = bytearray(b" " * 512)
    hdr[:len(text)] = text
    hdr[116:124] = b"\x00" * 8  # subsystem data offset
    hdr[124:126] = (0x0200).to_bytes(2, "little")  # version
    hdr[126:128] = b"IM"  # endian indicator as MATLAB writes it on little-endian machines
    return bytes(hdr)


def savemat(fn, variables):
    """Write variables (dict name -> value in pyopr's MATLAB value model) to a MATLAB -v7.3 file."""
    d = os.path.dirname(fn)
    if d:
        os.makedirs(d, exist_ok=True)
    with h5py.File(fn, "w", userblock_size=512, libver="earliest") as f:
        w = _Writer(f)
        for k, v in variables.items():
            w.write(f, k, v)
    with open(fn, "r+b") as fh:
        fh.write(_header())
