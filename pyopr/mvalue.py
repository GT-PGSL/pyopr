"""MATLAB values in Python, and a safe evaluator for the MATLAB expressions found in OPR parameter sheets.

OPR's sheet readers call MATLAB's `eval` on cell text (opr/matlab/opr_support/read_param_xls_general.m,
lines 24 and 32; read_param_xls_boolean.m, line 29; OPR commit cae962a). pyopr never executes text. This
module parses the subset of MATLAB that occurs in the parameter sheets in use and raises NotImplementedError,
naming the construct, for anything else.

Value model (kept close to MATLAB so that results can be compared with MATLAB output value by value):
- numeric (double): numpy.ndarray, float64, always 2-D (a MATLAB scalar is shape (1, 1));
- logical: numpy.ndarray, bool, 2-D;
- char row vector: str;
- cell array: numpy.ndarray of dtype object, 2-D;
- scalar struct: dict (insertion order = MATLAB field order); struct array: StructArray (a list of dicts);
- function handle: FunctionHandle.
MATLAB arrays are column-major; these arrays hold the same element at the same (row, column) index, and
reshapes in this module say which order they use.

Supported syntax: numbers (with exponents), Inf, NaN, pi, true, false; '...' text; [ ] matrices with
',', ';', whitespace and newline separators (including MATLAB's rule that "[1 -2]" has two elements);
{ } cell arrays; ( ); unary + and -; binary + - * / .* ./ with MATLAB scalar expansion; ranges a:b and
a:b:c with integer values; postfix .' and '; ones(...), zeros(...); struct('name', value, ...) without cell
values; @name function handles.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
from dataclasses import dataclass
import math
import re

import numpy as np


@dataclass(frozen=True)
class FunctionHandle:
    """A MATLAB function handle such as @hanning; `name` is MATLAB's func2str without the '@'. For an anonymous
    function, `name` is func2str's whole text, starting with '@(' (read only; matwrite does not write it)."""
    name: str


class StructArray(list):
    """A MATLAB 1xN struct array: a list of dicts that all have the same fields in the same order."""


def mat(x):
    """MATLAB double from a Python number or nested list, 2-D."""
    a = np.array(x, dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(1, -1)
    return a


def empty():
    """MATLAB []: a 0x0 double."""
    return np.zeros((0, 0), dtype=np.float64)


# ---------------------------------------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------------------------------------
_NUM = re.compile(r"(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


@dataclass
class _Tok:
    kind: str  # num, str, name, op, end
    value: object
    pos: int


def _ends_operand(tok):
    return tok is not None and (tok.kind in ("num", "str", "name") or tok.value in (")", "]", "}", "'", ".'"))


def _tokenize(s):
    """Tokens of a MATLAB expression. Inside [ ] and { }, whitespace or a newline between two operands
    becomes ',' or ';' as MATLAB does, and "a -b" splits into two elements while "a - b" does not."""
    toks = []
    depth = []  # stack of '(' '[' '{'
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        in_mat = bool(depth) and depth[-1] in "[{"
        prev = toks[-1] if toks else None
        if c in " \t\r\n":
            j = i
            newline = False
            while j < n and s[j] in " \t\r\n":
                newline |= s[j] in "\r\n"
                j += 1
            if in_mat and j < n and _ends_operand(prev):
                nxt = s[j]
                if newline and nxt not in "]}":
                    toks.append(_Tok("op", ";", i))
                elif not newline:
                    starts = nxt.isalnum() or nxt in "([{@." or nxt == "'"
                    unary = nxt in "+-" and j + 1 < n and s[j + 1] not in " \t"
                    if starts or unary:
                        toks.append(_Tok("op", ",", i))
            i = j
            continue
        m = _NUM.match(s, i)
        if m and (c.isdigit() or (c == "." and i + 1 < n and s[i + 1].isdigit())):
            toks.append(_Tok("num", float(m.group(0)), i))
            i = m.end()
            continue
        m = _NAME.match(s, i)
        if m:
            toks.append(_Tok("name", m.group(0), i))
            i = m.end()
            continue
        if c == "'":
            if _ends_operand(prev) and (i > 0 and s[i - 1] not in " \t"):
                toks.append(_Tok("op", "'", i))  # complex-conjugate transpose
                i += 1
                continue
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise ValueError(f"unterminated text in {s!r}")
                if s[j] == "'":
                    if j + 1 < n and s[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    break
                buf.append(s[j])
                j += 1
            toks.append(_Tok("str", "".join(buf), i))
            i = j + 1
            continue
        two = s[i:i + 2]
        if two in (".'", ".*", "./", ".^"):
            toks.append(_Tok("op", two, i))
            i += 2
            continue
        if c in "([{":
            depth.append(c)
        elif c in ")]}":
            if not depth:
                raise ValueError(f"unbalanced {c!r} in {s!r}")
            depth.pop()
        if c in "()[]{},;:+-*/^@=":
            toks.append(_Tok("op", c, i))
            i += 1
            continue
        raise NotImplementedError(f"character {c!r} at {i} in sheet expression {s!r}")
    toks.append(_Tok("end", None, n))
    return toks


# ---------------------------------------------------------------------------------------------------------
# Parser and evaluator
# ---------------------------------------------------------------------------------------------------------
class _Parser:
    def __init__(self, text):
        self.text = text
        self.toks = _tokenize(text)
        self.k = 0

    def peek(self):
        return self.toks[self.k]

    def take(self, value=None):
        t = self.toks[self.k]
        if value is not None and t.value != value:
            raise ValueError(f"expected {value!r} at {t.pos} in {self.text!r}")
        self.k += 1
        return t

    def is_op(self, *values):
        t = self.peek()
        return t.kind == "op" and t.value in values

    def parse(self):
        v = self.expr()
        if self.peek().kind != "end":
            raise NotImplementedError(f"unsupported syntax at {self.peek().pos} in sheet expression {self.text!r}")
        return v

    # expr: range
    def expr(self):
        a = self.additive()
        if self.is_op(":"):
            self.take()
            b = self.additive()
            if self.is_op(":"):
                self.take()
                c = self.additive()
                return _colon(a, b, c, self.text)
            return _colon(a, mat(1.0), b, self.text)
        return a

    def additive(self):
        a = self.term()
        while self.is_op("+", "-"):
            op = self.take().value
            b = self.term()
            a = _arith(op, a, b, self.text)
        return a

    def term(self):
        a = self.unary()
        while self.is_op("*", "/", ".*", "./"):
            op = self.take().value
            b = self.unary()
            a = _arith(op, a, b, self.text)
        return a

    def unary(self):
        if self.is_op("-"):
            self.take()
            return _arith("-", mat(0.0), self.unary(), self.text, unary=True)
        if self.is_op("+"):
            self.take()
            return self.unary()
        return self.postfix()

    def postfix(self):
        v = self.primary()
        while True:
            if self.is_op("^", ".^"):
                raise NotImplementedError(f"power operator in sheet expression {self.text!r}")
            if self.is_op(".'", "'"):
                self.take()
                v = _transpose(v, self.text)
                continue
            return v

    def primary(self):
        t = self.peek()
        if t.kind == "num":
            self.take()
            return mat(t.value)
        if t.kind == "str":
            self.take()
            return t.value
        if t.kind == "name":
            self.take()
            return self.name(t.value)
        if self.is_op("("):
            self.take()
            v = self.expr()
            self.take(")")
            return v
        if self.is_op("["):
            self.take()
            rows = self.rows("]")
            self.take("]")
            return _vcat([_hcat(r, self.text) for r in rows], self.text)
        if self.is_op("{"):
            self.take()
            rows = self.rows("}")
            self.take("}")
            return _cell(rows, self.text)
        if self.is_op("@"):
            self.take()
            nm = self.take()
            if nm.kind != "name":
                raise NotImplementedError(f"anonymous function in sheet expression {self.text!r}")
            return FunctionHandle(nm.value)
        raise NotImplementedError(f"unsupported syntax at {t.pos} in sheet expression {self.text!r}")

    def rows(self, close):
        """Elements of [ ] or { }: a list of rows, each a list of values."""
        rows, row = [], []
        while not self.is_op(close):
            if self.is_op(","):
                self.take()
                continue
            if self.is_op(";"):
                self.take()
                rows.append(row)
                row = []
                continue
            row.append(self.expr())
        rows.append(row)
        return rows

    def args(self):
        self.take("(")
        out = []
        while not self.is_op(")"):
            out.append(self.expr())
            if self.is_op(","):
                self.take()
        self.take(")")
        return out

    def name(self, nm):
        consts = {"true": np.array([[True]]), "false": np.array([[False]]), "pi": mat(math.pi),
                  "inf": mat(np.inf), "Inf": mat(np.inf), "nan": mat(np.nan), "NaN": mat(np.nan)}
        if nm in consts and not self.is_op("("):
            return consts[nm].copy()
        if nm in ("ones", "zeros") and self.is_op("("):
            dims = _dims(self.args(), self.text)
            return (np.ones if nm == "ones" else np.zeros)(dims, dtype=np.float64)
        if nm == "struct" and self.is_op("("):
            a = self.args()
            if len(a) % 2:
                raise ValueError(f"struct needs name-value pairs in {self.text!r}")
            out = {}
            for k in range(0, len(a), 2):
                if not isinstance(a[k], str):
                    raise ValueError(f"struct field name must be text in {self.text!r}")
                if isinstance(a[k + 1], np.ndarray) and a[k + 1].dtype == object:
                    raise NotImplementedError(f"struct with a cell value (struct array) in {self.text!r}")
                out[a[k]] = a[k + 1]
            return out
        raise NotImplementedError(f"name {nm!r} in sheet expression {self.text!r}")


def _num(v, text):
    if isinstance(v, np.ndarray) and v.dtype != object:
        return v.astype(np.float64) if v.dtype == bool else v
    raise NotImplementedError(f"arithmetic on a non-numeric value in sheet expression {text!r}")


def _arith(op, a, b, text, unary=False):
    a, b = _num(a, text), _num(b, text)
    if op == "+":
        return a + b
    if op == "-":
        return -b if unary else a - b
    if op in (".*", "./"):
        return a * b if op == ".*" else a / b
    if op == "*":
        if a.size == 1 or b.size == 1:
            return a * b
        return a @ b  # MATLAB matrix product
    if op == "/":
        if b.size == 1:
            return a / b
        raise NotImplementedError(f"matrix right division in sheet expression {text!r}")
    raise NotImplementedError(op)


def _transpose(v, text):
    if isinstance(v, np.ndarray):
        return v.T.copy()
    raise NotImplementedError(f"transpose of a non-array in sheet expression {text!r}")


def _colon(a, step, b, text):
    """MATLAB a:step:b for integer values (the only ranges in the sheets in use)."""
    a, step, b = (float(_num(x, text).ravel()[0]) for x in (a, step, b))
    if not all(x == int(x) for x in (a, step, b)) or step == 0:
        raise NotImplementedError(f"non-integer or zero-step range in sheet expression {text!r}")
    n = int(math.floor((b - a) / step)) + 1
    if n <= 0:
        return np.zeros((1, 0), dtype=np.float64)
    return (a + step * np.arange(n, dtype=np.float64)).reshape(1, -1)


def _dims(args, text):
    v = [_num(x, text) for x in args]
    if len(v) == 1:
        d = v[0].ravel()
        dims = (int(d[0]), int(d[0])) if d.size == 1 else tuple(int(x) for x in d)
    else:
        dims = tuple(int(x.ravel()[0]) for x in v)
    if len(dims) != 2:
        raise NotImplementedError(f"arrays with more than 2 dimensions in sheet expression {text!r}")
    return tuple(max(0, d) for d in dims)


def _is_empty(v):
    return isinstance(v, np.ndarray) and v.size == 0


def _hcat(vals, text):
    """MATLAB [a, b, ...]: empty [] elements are skipped; logical with double gives double."""
    vals = [v for v in vals if not (_is_empty(v) and v.shape == (0, 0))]
    if not vals:
        return empty()
    if all(isinstance(v, str) for v in vals):
        return "".join(vals)
    arrs = [_num(v, text) if not (isinstance(v, np.ndarray) and v.dtype == bool) else v for v in vals]
    if all(a.dtype == bool for a in arrs):
        return np.hstack(arrs)
    return np.hstack([a.astype(np.float64) for a in arrs])


def _vcat(rows, text):
    rows = [r for r in rows if not (isinstance(r, np.ndarray) and r.size == 0 and r.shape == (0, 0))]
    if not rows:
        return empty()
    if len(rows) == 1:
        return rows[0]
    if any(isinstance(r, str) for r in rows):
        raise NotImplementedError(f"vertical concatenation of text in sheet expression {text!r}")
    if all(r.dtype == bool for r in rows):
        return np.vstack(rows)
    return np.vstack([r.astype(np.float64) for r in rows])


def _cell(rows, text):
    """MATLAB { }: each element becomes one cell (cells inside braces are not expanded here)."""
    rows = [r for r in rows if r]
    if not rows:
        return np.empty((0, 0), dtype=object)
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError(f"cell rows of different length in {text!r}")
    out = np.empty((len(rows), width), dtype=object)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            if isinstance(v, np.ndarray) and v.dtype == object:
                raise NotImplementedError(f"cell inside a cell literal in sheet expression {text!r}")
            out[i, j] = v
    return out


def eval_sheet_expr(text):
    """Value of one parameter-sheet cell's MATLAB expression (replaces MATLAB eval(text))."""
    return _Parser(text).parse()
