"""pyopr-run: the command line for the common case of OPR's run_master.m (read the sheet, select segments, frames and
steps, override settings, run). Every option maps to an opr_set_params call or a param_override field.

Example: pyopr-run rds_param_2017_Greenland_P3.xlsx --segments 20170502_01 --frms 70 --steps qlook sar array \\
         --set array.method=standard --workers 8
"""
import argparse
import ast
import os

from .driver import load_startup, opr_set_params, run_master
from .params import read_param_xls


def _value(text):
    """A --set value: a Python literal (number, list, True/False, quoted text), else the text itself."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pyopr-run", description="Run pyopr steps from a CReSIS parameter sheet "
                                 "(as OPR's run_master.m and master.m).")
    ap.add_argument("sheet", help="parameter sheet (.xlsx); a bare name is looked up in the profile's param_path")
    ap.add_argument("--segments", required=True, help="day_seg regular expression (as opr_set_params' filter)")
    ap.add_argument("--steps", nargs="+", default=[], choices=["qlook", "sar", "array", "analysis"],
                    help="steps to run; analysis sets cmd.generic to {{'analysis',{'analysis_noise','analysis'}}}")
    ap.add_argument("--frms", type=int, nargs="+", default=None, help="frames (cmd.frms); all frames if omitted")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                    help="param_override field, e.g. array.method=standard or records.file.base_dir=/data/raw")
    ap.add_argument("--startup", default=None, help="start-up profile (default: $PYOPR_STARTUP)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="print the chain only (OPR's run_master.m): frames, "
                    "each step's settings, output and raw-file folders")
    a = ap.parse_args(argv)
    g = load_startup(a.startup)
    sheet = a.sheet if os.path.sep in a.sheet or os.path.exists(a.sheet) else os.path.join(g["param_path"], a.sheet)
    params = read_param_xls(sheet)
    if a.frms is not None:
        params = opr_set_params(params, "cmd.frms", a.frms, "day_seg", a.segments)
    for step in a.steps:
        if step == "analysis":
            params = opr_set_params(params, "cmd.generic", [["analysis", ["analysis_noise", "analysis"]]],
                                    "day_seg", a.segments)
        else:
            params = opr_set_params(params, f"cmd.{step}", 1, "day_seg", a.segments)
    override = {}
    for item in a.set:
        field, _, text = item.partition("=")
        d = override
        keys = field.split(".")
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = _value(text)
    run_master(params, override, startup=g, workers=a.workers, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
