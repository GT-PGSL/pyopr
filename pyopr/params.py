"""Parameter-sheet reader: port of OPR's read_param_xls and its worksheet and cell readers.

Port of (OPR commit cae962a):
- opr/matlab/opr_support/read_param_xls.m, lines 41-82 (read_param_xls)
- opr/matlab/opr_support/read_param_xls_radar.m, lines 21-191 (read_param_xls_radar)
- opr/matlab/opr_support/read_param_xls_generic.m, lines 27-303 (read_param_xls_generic)
- opr/matlab/opr_support/read_param_xls_general.m, lines 22-36; read_param_xls_boolean.m, lines 25-33;
  read_param_xls_text.m, lines 20-27 (cell readers)
- opr/matlab/utility/struct_add_field.m, lines 40-80, as far as read_param_xls_generic uses it

Worksheets are read as OPR does for .xlsx files with MATLAB >= 9.10 (the `use_read_table` branch,
read_param_xls_generic.m lines 77-92): every cell as text, then str2double; a cell whose text is a number
becomes that number and its text becomes ''. MATLAB's readtable behaviour is reproduced as observed on the
2017 sheet: the table spans A1 to the last non-empty row and column; text loses leading and trailing
spaces, tabs and backspaces (MATLAB's default whitespace), not newlines; formula cells give their cached
value.

Index notes: MATLAB rows and columns are 1-based. Here `num` and `txt` are 0-based numpy/list grids with
the same layout, so MATLAB txt{r,c} is txt[r-1][c-1]; every place that converts says so.

Ported branches: field types 'b', 't' and general ('r'), with dotted names; struct-array fields 'a?:name'
(size column) and 'a?:name(k)' without dots in the field name. Other branches (old sheet versions < 4,
dotted struct-array fields, cell-array fields with two periods
given as a list with new names) raise NotImplementedError.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import getpass
import math
import re

import numpy as np
import openpyxl

from .mvalue import StructArray, empty, eval_sheet_expr, mat

# MATLAB readtable's default whitespace for trimming text: space, backspace, tab
_MATLAB_WHITESPACE = " \b\t"
_STR2DOUBLE = re.compile(r"^[+-]?((\d+(,\d{3})*(\.\d*)?|\.\d+)([eEdD][+-]?\d+)?|inf|Inf|INF|nan|NaN|NAN)$")


def _str2double(text):
    """MATLAB str2double for real numbers (complex forms are not used in the sheets)."""
    t = text.strip(" \t\n\r\f\v")
    if not t:
        return math.nan
    if not _STR2DOUBLE.match(t):
        if re.search(r"\d\s*[ij]$", t):
            raise NotImplementedError(f"complex number text {text!r}")
        return math.nan
    t = t.replace(",", "").replace("d", "e").replace("D", "e")
    return float(t)


def read_sheet_cells(param_fn, sheet_name):
    """num and txt of one worksheet as OPR forms them for .xlsx files.

    Port of read_param_xls_generic.m lines 77-92 (identical to read_param_xls_radar.m lines 52-66):
    readtable with every variable as char, then num = str2double(txt) and txt = '' where num is a number.
    Returns (num, txt): num a float64 array (NaN where not a number), txt a list of lists of str.
    """
    wb = openpyxl.load_workbook(param_fn, read_only=True, data_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            return None
        rows = [list(r) for r in wb[sheet_name].iter_rows(values_only=True)]
    finally:
        wb.close()
    # readtable range: A1 to the last non-empty row and column
    def nonempty(v):
        return v is not None and not (isinstance(v, str) and v.strip(_MATLAB_WHITESPACE) == "")
    last_row = max((i for i, r in enumerate(rows) if any(nonempty(v) for v in r)), default=-1)
    last_col = max((j for r in rows for j, v in enumerate(r) if nonempty(v)), default=-1)
    nr, nc = last_row + 1, last_col + 1
    num = np.full((nr, nc), np.nan)
    txt = [["" for _ in range(nc)] for _ in range(nr)]
    for i in range(nr):
        for j in range(nc):
            v = rows[i][j] if j < len(rows[i]) else None
            if v is None:
                continue
            if isinstance(v, bool):
                raise NotImplementedError(f"Excel boolean cell in sheet {sheet_name} at row {i + 1}, column {j + 1}")
            if isinstance(v, (int, float)):
                num[i, j] = float(v)
            elif isinstance(v, str):
                t = v.strip(_MATLAB_WHITESPACE)
                x = _str2double(t)
                if math.isnan(x) and t.strip().lower() != "nan":
                    txt[i][j] = t
                else:
                    num[i, j] = x
            else:
                raise NotImplementedError(f"cell type {type(v).__name__} in sheet {sheet_name} at row {i + 1}, column {j + 1}")
    return num, txt


def _raw_text(param_fn, sheet_name, row0, col0):
    """readtable's text of one cell before str2double (read_param_xls_radar.m line 68 uses it for the version)."""
    wb = openpyxl.load_workbook(param_fn, read_only=True, data_only=True)
    try:
        v = list(wb[sheet_name].iter_rows(min_row=row0 + 1, max_row=row0 + 1, values_only=True))[0][col0]
    finally:
        wb.close()
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip(_MATLAB_WHITESPACE)
    raise NotImplementedError(f"non-text version cell in sheet {sheet_name}")


# ---------------------------------------------------------------------------------------------------------
# Cell readers. row and col are MATLAB 1-based indices, as in OPR.
# ---------------------------------------------------------------------------------------------------------
def _txt_at(txt, row, col):
    return txt[row - 1][col - 1]


def _txt_size(txt):
    return (len(txt), len(txt[0]) if txt else 0)


def read_param_xls_general(row, col, num, txt):
    """Port of read_param_xls_general.m lines 22-36 (eval replaced by eval_sheet_expr)."""
    tr, tc = _txt_size(txt)
    if num.shape[0] < row or num.shape[1] < col:
        if tr >= row and tc >= col and _txt_at(txt, row, col) != "":
            return eval_sheet_expr(_txt_at(txt, row, col))
        return empty()
    if math.isnan(num[row - 1, col - 1]):
        if tr < row or tc < col or _txt_at(txt, row, col) == "":
            return empty()
        return eval_sheet_expr(_txt_at(txt, row, col))
    return mat(num[row - 1, col - 1])


def read_param_xls_boolean(row, col, num, txt):
    """Port of read_param_xls_boolean.m lines 25-33: logical(eval(text)) or logical(number)."""
    tr, tc = _txt_size(txt)
    if num.shape[0] < row or num.shape[1] < col or math.isnan(num[row - 1, col - 1]):
        if tr < row or tc < col or _txt_at(txt, row, col) == "":
            return np.array([[False]])
        v = eval_sheet_expr(_txt_at(txt, row, col))
        if isinstance(v, str) or (isinstance(v, np.ndarray) and v.dtype == object):
            raise NotImplementedError(f"logical() of non-numeric cell text {_txt_at(txt, row, col)!r}")
        if np.any(np.isnan(np.asarray(v, dtype=float))):
            raise ValueError(f"NaN's cannot be converted to logicals (cell {row},{col})")
        return np.asarray(v) != 0
    v = num[row - 1, col - 1]
    return np.array([[v != 0]])


def read_param_xls_text(row, col, num, txt):
    """Port of read_param_xls_text.m lines 20-27."""
    if num.shape[0] >= row and num.shape[1] >= col and not math.isnan(num[row - 1, col - 1]):
        raise ValueError(f"Cell ({row},{col})/({row},{chr(ord('A') + col - 1)}) must be text (use ' before the number)")
    tr, tc = _txt_size(txt)
    if tr < row or tc < col:
        return ""
    return _txt_at(txt, row, col)


# ---------------------------------------------------------------------------------------------------------
# MATLAB struct semantics used by read_param_xls_generic
# ---------------------------------------------------------------------------------------------------------
def _is_struct(v):
    return isinstance(v, dict)


def _as_struct(v):
    """MATLAB s.f = x where s is [] turns s into a struct; returns the dict to assign into."""
    if _is_struct(v):
        return v
    if isinstance(v, np.ndarray) and v.size == 0 and v.dtype != object:
        return {}
    raise TypeError("field assignment to a non-struct value")


def _params_add_field(params, name):
    """Adding a field to one element of a MATLAB struct array adds it, as [], to every element."""
    for p in params:
        if name not in p:
            p[name] = empty()


def _assign_path(container, names, val):
    """MATLAB container.a.b.c = val, creating structs from [] along the path."""
    d = container
    for nm in names[:-1]:
        nxt = d.get(nm, empty())
        nxt = _as_struct(nxt)
        d[nm] = nxt
        d = nxt
    d[names[-1]] = val


def _struct_array_set(sa, k, field, val):
    """MATLAB sa(k).(field) = val on a 1xN struct array (k 1-based): grows the array and adds the field to
    every element as [] where needed (all elements of a struct array share their fields)."""
    fields = list(sa[0].keys()) if len(sa) else []
    while len(sa) < k:
        sa.append({f: empty() for f in fields})
    if field not in fields:
        for e in sa:
            e[field] = empty()
    sa[k - 1][field] = val


def _mlength(v):
    """MATLAB length(v) for the values used here."""
    if isinstance(v, (StructArray, str)):
        return len(v)
    if isinstance(v, dict):
        return 1
    if isinstance(v, np.ndarray):
        return 0 if v.size == 0 else max(v.shape)
    raise TypeError(type(v))


def _misempty(v):
    """MATLAB isempty(v) for the values used here."""
    if isinstance(v, (StructArray, str)):
        return len(v) == 0
    if isinstance(v, dict):
        return False
    if isinstance(v, np.ndarray):
        return v.size == 0
    return False


def _struct_add_field(d, names):
    """struct_add_field(d, 'a.b.c', {[]}) on a scalar struct, as read_param_xls_generic calls it (no
    overwrite of existing fields): adds missing nested fields with value []."""
    nm = names[0]
    if len(names) == 1:
        if nm not in d:
            d[nm] = empty()
        return
    if nm not in d or not isinstance(d[nm], dict):
        d[nm] = {}
    _struct_add_field(d[nm], names[1:])


def _parse_field_type(ft):
    """('0', type) for 'b', 't', 'r'...; ('a' or 'c', type) for array fields (read_param_xls_generic.m 127-138)."""
    if ft[0] in "btr":
        return "0", ft
    if ft[0] == "a":
        return "a", ft[1]
    if ft[0] == "c":
        return "c", ft[1]
    raise ValueError(f"Unsupported field type ({ft})")


def _array_spec(ft):
    """For 'a?:name' or 'a?:name(k)': (name, k or None). MATLAB field_types{col}(4:end) is ft[3:]."""
    rest = ft[3:]
    p = rest.find("(")
    if p < 0:
        return rest, None
    return rest[:p], int(float(rest[p + 1:-1]))


def read_param_xls_generic(param_fn, generic_ws, params, read_param=None):
    """Port of read_param_xls_generic.m lines 27-303 (a worksheet name, or a cell array of names as rows, with an
    optional second column naming the field that receives the worksheet's struct)."""
    update_existing_only = bool(read_param and read_param.get("update_existing_only"))
    if not isinstance(generic_ws, str):
        # Lines 27-38: a cell array of worksheet names, one row per worksheet; with a second column the worksheet's
        # struct is stored under that field name (MATLAB {'analysis_noise','analysis'} reads the worksheet
        # analysis_noise into params.analysis). A flat list of strings is one MATLAB row (1xN cell).
        rows = [list(generic_ws)] if all(isinstance(x, str) for x in generic_ws) else [list(r) for r in generic_ws]
        for row in rows:
            tmp = read_param_xls_generic(param_fn, row[0], params, read_param)
            if len(row) > 1:
                # [params.(ws{idx,2})] = tmp.(ws{idx,1}): only the renamed field is added; the worksheet's own name
                # does not stay in params
                for prm in tmp:
                    prm[row[1]] = prm.pop(row[0])
                params = tmp
            else:
                params = tmp
        return params
    sheet_name = generic_ws
    print(f"Reading sheet {sheet_name} of xls file: {param_fn}")
    cells = read_sheet_cells(param_fn, sheet_name)
    if cells is None:
        print("  Sheet not found")
        return params
    num, txt = cells

    # MATLAB: num_header_rows = find(strcmp('Date', txt(1:end,1))) + 1 (1-based row of 'Date' plus one)
    date_rows = [i for i in range(len(txt)) if txt[i][0] == "Date"]
    if not date_rows:
        raise ValueError('Could not find required "Date" field in first column.')
    if len(date_rows) > 1:
        raise NotImplementedError("more than one 'Date' row")
    num_header_rows = date_rows[0] + 1 + 1
    rows = max(num.shape[0], len(txt)) - num_header_rows
    field_names = txt[num_header_rows - 2]  # MATLAB txt(num_header_rows-1,:)
    field_types = txt[num_header_rows - 1]  # MATLAB txt(num_header_rows,:)
    ncols = len(field_names)

    missing = [c for c in range(ncols) if field_types[c] == "" and field_names[c] != ""]
    if missing:
        for c in missing:
            print(f"  Field {field_names[c]} (column {chr(65 + c % 26)}/{c + 1}) is missing type definition in row 2")
        raise ValueError("Type definitions are missing")

    # Empty struct for the worksheet (lines 116-166). params(1).(generic_ws) = struct([]) adds the field to
    # every element ([] elsewhere). struct_add_field(s, name, {[]}) on an empty struct returns
    # struct(name, []), a 1x1 struct, and adds later fields as [] (struct_add_field.m lines 59-80); a dotted
    # name creates the nested structs. So params(1).(generic_ws) becomes a 1x1 struct with every field [].
    if params is None:
        params = StructArray([{"day_seg": empty()}])
    _params_add_field(params, generic_ws)
    ws0 = {}
    for col in range(2, ncols):  # MATLAB col = 3:length(field_names)
        name = field_names[col]
        if name == "":
            continue
        array_type, _ = _parse_field_type(field_types[col])
        if array_type == "0":
            _struct_add_field(ws0, name.split("."))
        elif array_type == "a":
            aname, k = _array_spec(field_types[col])
            if k is not None:
                if aname not in ws0:
                    ws0[aname] = empty()
                sub = ws0[aname] if isinstance(ws0[aname], dict) else {}
                _struct_add_field(sub, name.split("."))
                ws0[aname] = sub
        else:
            # Lines 151-160: params(1).(generic_ws).(array_field_name) = {} for the fields of a cell array
            aname, k = _array_spec(field_types[col])
            if k is not None and aname not in ws0:
                ws0[aname] = np.empty((0, 0), dtype=object)
    params[0][generic_ws] = ws0

    # Rows (lines 168-303)
    for idx in range(1, rows + 1):
        row = idx + num_header_rows  # MATLAB 1-based row
        if row > num.shape[0]:
            raise ValueError(f"xls row {row} error: There is content on this or a later row, but there is no day segment. No content should be placed below the last day segment row.")
        if num.shape[1] < 2 or (not np.isfinite(num[row - 1, 0]) and txt[row - 1][0] == "") or not np.isfinite(num[row - 1, 1]):
            raise ValueError(f"xls row {row} error: The day segment is not formed properly on this row.")
        if np.isfinite(num[row - 1, 0]):
            day_seg = f"{num[row - 1, 0]:08.0f}_{num[row - 1, 1]:02.0f}"
        else:
            day_seg = txt[row - 1][0]
        if generic_ws.lower() == "cmd":
            if idx > len(params):
                fields = list(params[0].keys())
                params.append({f: empty() for f in fields})
            params[idx - 1]["day_seg"] = day_seg
        elif idx > len(params) or params[idx - 1]["day_seg"].lower() != day_seg.lower():
            if update_existing_only:
                # Lines 188-197: idx = strmatch(day_seg, {params.day_seg}) (entries beginning with day_seg)
                match = [k for k, q in enumerate(params) if str(q["day_seg"]).startswith(day_seg)]
                if not match:
                    continue
                if len(match) > 1:
                    raise ValueError(f'xls row {row} error: More than one matching segment to "{day_seg}" found in input params.')
                idx = match[0] + 1
            else:
                raise ValueError(f"The date segment order of sheets cmd and {sheet_name} do not match at row {row} in the excel spreadsheet. Each sheet must have the same date and segment list.")
        p = params[idx - 1]
        for col in range(3, ncols + 1):  # MATLAB 1-based col = 3:length(field_names)
            name = field_names[col - 1]
            if name == "":
                continue
            ft = field_types[col - 1]
            try:
                array_type, field_type = _parse_field_type(ft)
                if field_type == "b":
                    val = read_param_xls_boolean(row, col, num, txt)
                elif field_type == "t":
                    val = read_param_xls_text(row, col, num, txt)
                else:
                    val = read_param_xls_general(row, col, num, txt)
                ws = _as_struct(p[generic_ws])
                p[generic_ws] = ws
                if array_type == "0":
                    # eval(sprintf('params(idx).(generic_ws).%s = val;', field_names{col}))
                    _assign_path(ws, name.split("."), val)
                elif array_type == "a":
                    aname, k = _array_spec(ft)
                    if k is None:
                        # rmfield(struct('size',cell(1,val)),'size'): 1 x val struct array with no fields
                        n = int(np.asarray(val).ravel()[0])
                        ws[aname] = StructArray({} for _ in range(n))
                    else:
                        if "." in name:
                            raise NotImplementedError("dotted field names in struct arrays (read_param_xls_generic.m lines 246-253)")
                        # MATLAB: ~isfield(..., aname) || length(...(aname)) >= array_field_idx
                        exists = aname in ws
                        if not exists or _mlength(ws[aname]) >= k:
                            cur = ws.get(aname, empty())
                            if isinstance(cur, dict):
                                cur = StructArray([cur])
                            elif isinstance(cur, np.ndarray) and cur.size == 0:
                                cur = StructArray()
                            elif not isinstance(cur, StructArray):
                                raise TypeError(f"{aname} is not a struct array")
                            ws[aname] = cur
                            _struct_array_set(cur, k, name, val)
                        elif not _misempty(val):
                            print(f"  Warning in row {row}, column {chr(65 + (col - 1) % 26)}/{col} (field {name})")
                            print(f"    Struct array {aname} should have {_mlength(ws[aname])} elements, but has more (ignoring)")
                else:
                    # Lines 261-292: a cell array of structs; the size column (no index) makes cell(1,val)
                    aname, k = _array_spec(ft)
                    if k is None:
                        n = int(np.asarray(val).ravel()[0])
                        cell = np.empty((1, n), dtype=object)
                        for j in range(n):
                            cell[0, j] = empty()
                        ws[aname] = cell
                    else:
                        cur = ws.get(aname)
                        if cur is None or _mlength(cur) >= k:
                            if cur is None or (isinstance(cur, np.ndarray) and cur.size == 0):
                                cur = np.empty((1, 0), dtype=object)
                            if cur.size < k:                  # c{k} = ... grows the cell (new cells [])
                                grown = np.empty((1, k), dtype=object)
                                for j in range(k):
                                    grown[0, j] = cur.ravel()[j] if j < cur.size else empty()
                                cur = grown
                            ws[aname] = cur
                            elem = cur.ravel()[k - 1]
                            if not isinstance(elem, dict):
                                elem = {}
                            parts = name.split(".")
                            if len(parts) > 2:
                                # OPR uses (idx) paren indexing on the cell here (line 278), which fails in MATLAB
                                raise NotImplementedError("cell-array fields with two periods (read_param_xls_generic.m 277-279)")
                            _assign_path(elem, parts, val)
                            cur[0, k - 1] = elem
                        elif not _misempty(val):
                            print(f"  Warning in row {row}, column {chr(65 + (col - 1) % 26)}/{col} (field {name})")
                            print(f"    Cell array {aname} should have {_mlength(ws[aname])} elements, but has more (ignoring)")
            except Exception:
                print(f"  Error in row {row}, column {chr(65 + (col - 1) % 26)}/{col} (field {name})")
                raise
    return params


def current_software_version():
    """sw_version as OPR's current_software_version.m sets it (lines 6-8, git branch lines 26-35).

    `ver` and `date_time` are OPR constants; `cur_date_time` is the processing time; `rev` is the OPR commit.
    These fields describe the run, not the sheet.
    """
    import datetime
    from . import OPR_COMMIT_FULL
    return {"ver": "2.0", "date_time": "20130102_120000",
            "cur_date_time": datetime.datetime.now().strftime("%d-%b-%Y %H:%M:%S"),
            "rev": OPR_COMMIT_FULL, "URL": ""}


def read_param_xls_radar(param_fn):
    """Port of read_param_xls_radar.m lines 21-191 (sheet version >= 4)."""
    print(f"Reading command/cmd of xls file: {param_fn}")
    cmd_sheet_name = "cmd"
    cells = read_sheet_cells(param_fn, cmd_sheet_name)
    if cells is None:
        cmd_sheet_name = "command"
        cells = read_sheet_cells(param_fn, cmd_sheet_name)
        if cells is None:
            raise ValueError("  Command/cmd sheet not found.")
    num, txt = cells
    # read_param_xls_radar only correction to param_file_version (lines 67-69): MATLAB txt{1,2}, num(1,2)
    txt[0][1] = _raw_text(param_fn, cmd_sheet_name, 0, 1)
    num[0, 1] = np.nan

    param_file_version = read_param_xls_text(1, 2, num, txt)
    radar_name = read_param_xls_text(2, 2, num, txt)
    season_name = read_param_xls_text(3, 2, num, txt)
    sw_version = current_software_version()
    user_name = getpass.getuser()

    version = _str2double(param_file_version)
    if math.isnan(version):
        raise ValueError("Could not find version field text in row 1, column 2 of the first worksheet.")
    if version < 4:
        raise NotImplementedError("parameter sheet version < 4 (read_param_xls_radar.m lines 93-139)")

    params = read_param_xls_generic(param_fn, "cmd", None)
    for p in params:
        generic = p["cmd"]["generic"]  # MATLAB errors too if the cmd sheet has no 'generic' column
        if isinstance(generic, np.ndarray) and generic.size == 0:
            p["cmd"]["generic"] = mat(0.0)
    for name, value in [("fn", param_fn), ("user_name", user_name), ("radar_name", radar_name),
                        ("season_name", season_name), ("sw_version", sw_version),
                        ("param_file_version", param_file_version)]:
        _params_add_field(params, name)
        for p in params:
            p[name] = value if not isinstance(value, dict) else dict(value)

    for sheet_name in ["records", "qlook", "sar", "array", "radar", "post"]:
        params = read_param_xls_generic(param_fn, sheet_name, params)
    return params


def read_param_xls(param_fn, day_seg_filter=None, generic_ws=None):
    """Port of read_param_xls.m lines 41-82: every segment's parameters, or those matching day_seg_filter
    (a regular expression, as MATLAB regexp). Returns a StructArray of dicts (one dict per segment)."""
    if isinstance(param_fn, dict):
        raise NotImplementedError("param struct input (read_param_xls.m lines 41-52)")
    params = read_param_xls_radar(str(param_fn))
    if not params or params[0].get("day_seg") in (None, "") or (isinstance(params[0]["day_seg"], np.ndarray)):
        print("Warning: Parameter spreadsheet file is empty")
    if generic_ws:
        params = read_param_xls_generic(str(param_fn), generic_ws, params)
    if day_seg_filter:
        params = StructArray(p for p in params if re.search(day_seg_filter, p["day_seg"]))
        if not params:
            print(f"Warning: No segment day_seg matched regexp {day_seg_filter} .")
    return params
