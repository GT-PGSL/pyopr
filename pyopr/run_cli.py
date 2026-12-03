"""The `pyopr` command (stage 08): `pyopr run my_project.toml [--check | --fetch-only]`. pyopr's own; see
pyopr/project.py. Each worker uses 2 BLAS threads unless the environment already sets them (set before NumPy loads).
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="pyopr", description="Process CReSIS radar depth-sounder data with pyopr.")
    ap.add_argument("--version", action="store_true", help="print pyopr's version and exit")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run a project file: check, download what is missing, process",
                       description="Run a pyopr project file: check it, download what is missing over your open "
                                   "CReSIS connection, and process the steps.")
    r.add_argument("project", nargs="?", help="the project file (.toml)")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="print the plan; download and process nothing")
    g.add_argument("--fetch-only", action="store_true", help="download what the plan needs, then stop (cluster "
                                                             "login nodes)")
    r.add_argument("--version", action="store_true", help="print pyopr's version and exit")
    a = ap.parse_args(argv)
    from .project import ProjectError, _pyopr_version, environment_note, run_project
    note = environment_note()
    if a.version or (a.cmd == "run" and a.version):
        from . import OPR_COMMIT
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        print(f"pyopr {_pyopr_version()}, port of OPR {OPR_COMMIT}; Python {sys.version.split()[0]} "
              f"({sys.executable}); installed in {here}")
        if note:
            print(f"Note: {note}")
        return 0
    if note:
        print(f"pyopr: note: {note}", file=sys.stderr)
    if a.cmd != "run" or not a.project:
        ap.print_help() if a.cmd != "run" else r.print_help()
        return 2
    mode = "check" if a.check else "fetch" if a.fetch_only else "run"
    try:
        run_project(a.project, mode, log=True)
    except ProjectError as exc:
        if not getattr(exc, "shown", False):     # an error shown on a task line is not repeated
            print(f"pyopr: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt as exc:
        if not getattr(exc, "shown", False):     # a row already says it was stopped
            print("pyopr: stopped; run the same command again to continue (fetched files are kept)", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
