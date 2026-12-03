"""OPR's driver layer: running pyopr from a parameter sheet as a user runs OPR.

Port of (OPR commit cae962a):
- opr/matlab/processing/master.m, lines 30-140 (step order per segment: qlook, sar, array, generic; the generic
  dispatch; one chain per segment)
- opr/matlab/processing/run_master.m, lines 20-47, and the one-step scripts run_qlook.m, run_sar.m, run_array.m,
  run_analysis.m, run_collate_coh_noise.m (their selection rules)
- opr/matlab/opr_support/opr_set_params.m (bulk setting of parameters with an optional regexp filter)
- opr/matlab/opr_support/frames_param_cmd_frms.m (the frame list of a step)
- opr/matlab/general/example_startup.m, lines 521-652 (gRadar): replaced by a JSON start-up profile with the same
  field names (decision 2026-11-12), found through the environment variable PYOPR_STARTUP
- opr/matlab/cluster/cluster_run.m, lines 76-136 (only its order and stop rules: stages of a segment run in order,
  a failed stage stops its segment, other segments go on). OPR's cluster types, chain files, rerun_only, file
  locking and the deletion or 'D' marking of existing outputs at task creation are not ported.

Differences from OPR's driver (decision 2026-11-12):
- run_master builds the chain and runs it (OPR's run_master.m saves it and leaves the run to cluster_run); with
  dry_run=True it only returns the chain and prints, per segment, the frames and for each step its key settings, output
  folder and raw-file folders (describe_chain).
- A numeric-true cmd.generic (the value a boolean sheet column gives, as in the 2017 sheet) stops run_master with a
  message; OPR's master.m (line 97) runs generic steps only when cmd.generic is text or a cell.
- Every step and option that pyopr does not port stops the run before any file is written (the whole chain is built
  and checked first). In OPR, generic functions other than 'analysis' run while the chain is being built.

Copyright (c) 2021 The Center for Remote Sensing of Ice and Snow (OPR); MIT licence, see LICENSE.
"""
import copy
import json
import os
import re
import traceback

import numpy as np

from .mvalue import StructArray
from .qlook import _isempty, merge_structs

STARTUP_FIELDS = ("param_path", "data_path", "data_support_path", "support_path", "out_path", "tmp_path",
                  "opr_tmp_path", "gis_path", "opr_file_lock")

ERR_GENERIC_NUMERIC = ("param.cmd.generic is a numeric true for segment {seg}. OPR's master runs generic steps only "
                       "when cmd.generic is text or a cell (master.m line 97), so no analysis would run. "
                       "Run the analysis with "
                       "run_analysis (OPR's run_analysis.m), or set cmd.generic to the cell form, for example "
                       "opr_set_params(params, 'cmd.generic', [['analysis', ['analysis_noise', 'analysis']]], "
                       "'day_seg', '{seg}').")


def load_startup(path=None):
    """The start-up profile (OPR's gRadar): a JSON file with OPR's field names (param_path, data_path,
    data_support_path, support_path, out_path, tmp_path, opr_tmp_path, gis_path, opr_file_lock). path, or the file
    named by the environment variable PYOPR_STARTUP. Returns a dict."""
    path = path or os.environ.get("PYOPR_STARTUP")
    if not path:
        raise ValueError("No start-up profile: pass its path or set the environment variable PYOPR_STARTUP "
                         "(see pyopr_startup.example.json).")
    with open(path) as f:
        g = json.load(f)
    unknown = [k for k in g if k not in STARTUP_FIELDS and not k.startswith("_")]
    if unknown:
        raise ValueError(f"Unknown fields in the start-up profile {path}: {unknown}")
    g = {k: v for k, v in g.items() if not k.startswith("_")}       # comments ("_note") stay out of the parameters
    for k in ("out_path", "support_path", "data_path"):
        if not g.get(k):
            raise ValueError(f"The start-up profile {path} must set {k}.")
    g.setdefault("opr_file_lock", False)
    g.setdefault("tmp_path", os.path.join(g["out_path"], "tmp"))
    g.setdefault("opr_tmp_path", os.path.join(g["out_path"], "opr_tmp"))
    g["opr_file_lock"] = np.array([[bool(g["opr_file_lock"])]])
    return g


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _set(d, path, value):
    keys = path.split(".")
    for k in keys[:-1]:
        if not isinstance(d.get(k), dict):
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def opr_set_params(params, field, value, filter_field=None, filter_regexp=None):
    """Port of opr_set_params.m: params(i).<field> = value for every segment, or only where params(i).<filter_field>
    matches filter_regexp (text: case-insensitive regexp search, as MATLAB regexpi; numbers: equality).
    Returns a copy."""
    params = StructArray(copy.deepcopy(list(params)))
    for p in params:
        if filter_field:
            fv = _get(p, filter_field)
            if isinstance(fv, str) and isinstance(filter_regexp, str):
                ok = re.search(filter_regexp, fv, flags=re.IGNORECASE) is not None
            elif fv is not None and not isinstance(fv, str) and not isinstance(filter_regexp, str):
                ok = np.array_equal(np.asarray(fv, dtype=float).ravel(), np.asarray(filter_regexp, dtype=float).ravel())
            else:
                ok = False
            if not ok:
                continue
        _set(p, field, copy.deepcopy(value))
    return params


def frames_param_cmd_frms(param, n_frames):
    """Port of frames_param_cmd_frms.m: param.cmd.frms, all frames when empty; frames that do not exist are removed
    (with OPR's warning; the remaining list is then sorted, as MATLAB's intersect sorts)."""
    frms = _get(param, "cmd.frms")
    frms = list(range(1, n_frames + 1)) if _isempty(frms) else [int(x) for x in np.asarray(frms, dtype=float).ravel()]
    valid = [f for f in frms if 1 <= f <= n_frames]
    if len(valid) != len(frms):
        bad = next(f for f in frms if not 1 <= f <= n_frames)
        print(f"Warning: Nonexistent frames specified in param.cmd.frms (e.g. frame \"{bad}\" is invalid), removing these")
        frms = sorted(set(valid))
    return frms


def _truthy(v):
    if _isempty(v):
        return False
    if isinstance(v, (str, list, tuple)) or (isinstance(v, np.ndarray) and v.dtype == object):
        return True
    return bool(np.asarray(v, dtype=float).ravel()[0])


def _generic_entries(g):
    """param.cmd.generic as a list of entries (master.m lines 97-102): text becomes one entry; a cell (list or object
    array) its elements. A numeric value returns None."""
    if isinstance(g, str):
        return [g]
    if isinstance(g, np.ndarray) and g.dtype == object:
        return list(g.ravel(order="F"))
    if isinstance(g, (list, tuple)):
        return list(g)
    return None


def _as_list(x):
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _check_param(step, param):
    """Fail-fast checks for one step (run before any file is written): OPR settings pyopr does not port."""
    from .array import array_defaults
    from .analysis import analysis_defaults
    from .qlook import qlook_defaults
    cl = param.get("cluster") or {}
    if _truthy(cl.get("rerun_only")) if isinstance(cl, dict) else False:
        raise NotImplementedError("param.cluster.rerun_only (OPR's cluster layer; pyopr reruns every task)")
    if _truthy(param.get("opr_file_lock")):
        raise NotImplementedError("param.opr_file_lock (OPR's file locking, opr_file_lock_check.m)")
    if step == "qlook":
        qlook_defaults(copy.deepcopy(param))
    elif step == "sar":
        st = str(_get(param, "sar.sar_type") or "fk").lower()
        if st != "fk":
            raise NotImplementedError(f"sar.sar_type '{st}' (sar_task.m lines 743-1200; only 'fk' is ported)")
    elif step == "array":
        array_defaults(copy.deepcopy(param))
    elif step == "analysis":
        analysis_defaults(copy.deepcopy(param))


def _merge_override(param, param_override):
    """Each OPR step: param = merge_structs(param, param_override), param_override already merged over gRadar."""
    return merge_structs(copy.deepcopy(param), copy.deepcopy(param_override))


def build_chain(params, param_override):
    """Port of master.m lines 40-140: for each segment, the stages it runs, in OPR's order (records, qlook, sar,
    array, generic). Returns a list of (day_seg, [(step, param), ...]). Raises before anything runs for every
    step or option pyopr does not port."""
    from .params import read_param_xls_generic
    chain = []
    for param in params:
        param = copy.deepcopy(param)
        cmd = param.setdefault("cmd", {})
        for f in ("records", "qlook", "sar", "array", "generic"):
            if _isempty(cmd.get(f)):
                cmd[f] = 0
        seg = param["day_seg"]
        stages = []
        if _truthy(cmd["records"]) and not isinstance(cmd["records"], str):
            raise NotImplementedError(f"{seg}: param.cmd.records (records_create.m; OPR's preprocessing is not "
                                      "ported, pyopr starts from CReSIS's records and frames files)")
        for step in ("qlook", "sar", "array"):
            if _truthy(cmd[step]):
                p = _merge_override(param, param_override)
                _check_param(step, p)
                stages.append((step, p))
        entries = _generic_entries(cmd["generic"])
        if entries is None:
            if _truthy(cmd["generic"]):
                raise ValueError(ERR_GENERIC_NUMERIC.format(seg=seg))
            entries = []
        for e in entries:
            if isinstance(e, str):
                func, tmp = e, param
            elif isinstance(e, (list, tuple, np.ndarray)):
                e = _as_list(e)
                func = str(e[0])
                ws = e[1]
                ws = ws if isinstance(ws, str) else [str(x) for x in _as_list(ws)]
                tmp = read_param_xls_generic(param["fn"], ws, StructArray([copy.deepcopy(param)]),
                                             {"update_existing_only": True})[0]
            else:
                raise ValueError(f"{seg} param.cmd.generic entries must be cell or string.")
            if func != "analysis":
                raise NotImplementedError(f"{seg}: generic step '{func}' (master.m line 130 calls it directly; only "
                                          "'analysis' is ported)")
            p = _merge_override(tmp, param_override)
            _check_param("analysis", p)
            stages.append(("analysis", p))
        if stages:
            chain.append((seg, stages))
    return chain


def _n_frames(param):
    from .records import frames_load
    return np.asarray(frames_load(param)["frame_idxs"]).size


def run_step(step, param, workers=1):
    """One stage of a segment: OPR's step function with its frame list."""
    from .analysis import analysis, analysis_combine_task
    from .array import array
    from .qlook import qlook
    from .sar import sar
    if step == "analysis":
        analysis(param, workers=workers)            # analysis.m: every frame (cmd.frms is ignored, lines 40-43)
        return analysis_combine_task(param)
    frms = frames_param_cmd_frms(param, _n_frames(param))
    return {"qlook": qlook, "sar": sar, "array": array}[step](param, frms, workers=workers)


def _img_rows(imgs):
    """All [wf adc] rows of an imgs setting (cell of images, each an array or a cell of multilook arrays)."""
    rows = []
    # a Python list of images (array_defaults, analysis_defaults) stays a list: np.asarray would split it into numbers
    for img in imgs if isinstance(imgs, (list, tuple)) else np.asarray(imgs, dtype=object).ravel(order="F"):
        parts = img.ravel(order="F") if isinstance(img, np.ndarray) and img.dtype == object else [img]
        rows += [r for x in parts for r in np.asarray(x, dtype=float).reshape(-1, 2)]
    return rows


def _n_imgs(imgs):
    return len(imgs) if isinstance(imgs, (list, tuple)) else np.asarray(imgs, dtype=object).size


def _raw_lines(param, imgs):
    """Boards an imgs setting reads (wf_adc_to_board.m) and the raw-file folder of each (get_segment_file_list.m
    line 219, through segment_base_dir)."""
    from .data_load import segment_base_dir
    from .wfs import wf_adc_to_board
    board_idxs = sorted({bi for r in _img_rows(imgs) for bi in wf_adc_to_board(param, r.reshape(1, 2))[1]})
    boards = [str(b) for b in np.asarray(param["records"]["file"]["boards"], dtype=object).ravel(order="F")]
    return [f"      raw {boards[bi - 1]}: {segment_base_dir(param, bi)}" for bi in board_idxs]


def _num(v):
    a = np.asarray(v, dtype=float).ravel()
    return " ".join(f"{x:g}" for x in a)


def describe_chain(chain):
    """Lines of the dry-run printout: for each segment its frames, and for each step its key settings, output
    folder and (for steps that read raw data) the boards and raw-file folders. Printing only; OPR's run_master.m
    saves the chain instead of printing it."""
    from .analysis import analysis_defaults
    from .array import array_defaults
    from .qlook import opr_filename_out, qlook_defaults
    from .sar_coord import sar_defaults
    lines = []
    for seg, stages in chain:
        lines.append(f"  {seg}: " + " -> ".join(s for s, _ in stages))
        p0 = stages[0][1]
        try:   # analysis runs every frame whatever cmd.frms says (analysis.m lines 40-43); its line says so
            lines.append(f"    frames: {' '.join(str(f) for f in frames_param_cmd_frms(p0, _n_frames(p0)))}")
        except Exception as exc:  # the frames file is missing or unreadable: say so, the dry run goes on
            lines.append(f"    frames: cannot read the frames file ({exc})")
        for step, p in stages:
            if step == "qlook":
                q = qlook_defaults(copy.deepcopy(p))["qlook"]
                lines.append(f"    qlook: {_n_imgs(q['imgs'])} images, dec {_num(q['dec'])}, inc_dec "
                             f"{_num(q['inc_dec'])}, motion_comp {_num(q['motion_comp'])}, surf.en "
                             f"{_num(q['surf'].get('en', False))}")
                lines.append(f"      output: {opr_filename_out(p, q['out_path'])}")
                lines += _raw_lines(p, q["imgs"])
            elif step == "sar":
                s = sar_defaults(copy.deepcopy(p))["sar"]
                lines.append(f"    sar: {s['sar_type']}, {_n_imgs(s['imgs'])} images, sigma_x {_num(s['sigma_x'])}, "
                             f"chunk_len {_num(s['chunk_len'])}")
                lines.append(f"      output: {opr_filename_out(p, s['out_path'])}")
                lines += _raw_lines(p, s["imgs"])
            elif step == "array":
                method = p["array"].get("method")                  # the name, before array_proc's integer code
                a = array_defaults(copy.deepcopy(p))["array"]
                lines.append(f"    array: method {method if isinstance(method, str) else _num(method)}, "
                             f"{_n_imgs(a['imgs'])} images")
                lines.append(f"      input: {opr_filename_out(p, a['in_path'])}")
                lines.append(f"      output: {opr_filename_out(p, a['out_path'])}")
            elif step == "analysis":
                a = analysis_defaults(p)["analysis"]
                cmds = [c for c in _as_list(a.get("cmd")) if isinstance(c, dict) and _truthy(c.get("en", True))]
                lines.append(f"    analysis: {', '.join(str(c.get('method')) for c in cmds)}, "
                             f"{_n_imgs(a['imgs'])} images, every frame")
                for out in dict.fromkeys(str(c["out_path"]) for c in cmds):
                    lines.append(f"      output: {opr_filename_out(p, out)}")
                lines += _raw_lines(p, a["imgs"])
    return lines


def run_master(params, param_override=None, startup=None, workers=1, dry_run=False):
    """Port of run_master.m and master.m with the chain run (cluster_run's order): params from read_param_xls
    (selected with opr_set_params), param_override merged over the start-up profile (master.m line 32), then for
    each segment the stages in OPR's order. A failed stage stops its segment; other segments go on. Returns a dict
    day_seg -> 'done' or the error text; raises after running if any segment failed."""
    g = startup if isinstance(startup, dict) else load_startup(startup)
    override = merge_structs(copy.deepcopy(g), copy.deepcopy(param_override or {}))
    chain = build_chain(params, override)
    print("Chain:")
    if dry_run:
        print("\n".join(describe_chain(chain)))
        return {seg: [s for s, _ in stages] for seg, stages in chain}
    for seg, stages in chain:
        print(f"  {seg}: " + " -> ".join(s for s, _ in stages))
    status = {}
    for seg, stages in chain:
        try:
            for step, p in stages:
                print(f"{seg}: {step}")
                run_step(step, p, workers=workers)
            status[seg] = "done"
        except Exception as exc:  # a failed stage stops its segment only (cluster_run.m 76-136)
            traceback.print_exc()
            status[seg] = f"failed: {exc}"
    failed = {k: v for k, v in status.items() if v != "done"}
    if failed:
        raise RuntimeError(f"Segments failed: {failed}")
    return status


def _run_one(step, params, param_override, startup, workers, selected):
    g = startup if isinstance(startup, dict) else load_startup(startup)
    override = merge_structs(copy.deepcopy(g), copy.deepcopy(param_override or {}))
    todo = []
    for param in params:
        if selected(param):
            p = _merge_override(param, override)
            _check_param(step, p)
            todo.append(p)
    for p in todo:
        print(f"{p['day_seg']}: {step}")
        run_step(step, p, workers=workers)
    return [p["day_seg"] for p in todo]


def run_qlook(params, param_override=None, startup=None, workers=1):
    """Port of run_qlook.m: qlook for every segment with cmd.qlook set."""
    return _run_one("qlook", params, param_override, startup, workers, lambda p: _truthy(_get(p, "cmd.qlook")))


def run_sar(params, param_override=None, startup=None, workers=1):
    """Port of run_sar.m: sar for every segment with cmd.sar set."""
    return _run_one("sar", params, param_override, startup, workers, lambda p: _truthy(_get(p, "cmd.sar")))


def run_array(params, param_override=None, startup=None, workers=1):
    """Port of run_array.m: array for every segment with cmd.array set."""
    return _run_one("array", params, param_override, startup, workers, lambda p: _truthy(_get(p, "cmd.array")))


def _numeric_generic(p):
    g = _get(p, "cmd.generic")
    return _generic_entries(g) is None and _truthy(g)


def run_analysis(params, param_override=None, startup=None, workers=1):
    """Port of run_analysis.m: analysis (and its combine step) for every segment whose cmd.generic is a numeric
    true (run_analysis.m line 49; params read with the generic worksheets {'analysis_noise','analysis'})."""
    return _run_one("analysis", params, param_override, startup, workers, _numeric_generic)


def run_collate_coh_noise(params, param_override=None, startup=None):
    """Port of run_collate_coh_noise.m with collate_coh_noise's own defaults (method 'dft', infinite correlation
    time): every segment whose cmd.generic is a numeric true. OPR's shipped driver sets 'firdec' for another
    radar; pyopr's collate ports the 'dft' defaults only, and other settings stop with NotImplementedError."""
    from .analysis import analysis_defaults, collate_coh_noise
    g = startup if isinstance(startup, dict) else load_startup(startup)
    override = merge_structs(copy.deepcopy(g), copy.deepcopy(param_override or {}))
    done = []
    for param in params:
        if _numeric_generic(param):
            p = _merge_override(param, override)
            collate_coh_noise(analysis_defaults(p))
            done.append(p["day_seg"])
    return done
