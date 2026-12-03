"""Stage 08, screen scenario S21: pyopr's screen inside a Jupyter notebook, as the Python call and as a `!` shell
command, run in a real kernel (nbclient, ipykernel): clean plain text, no control codes, no repeated frames.
Skipped when nbclient or ipykernel is not installed (they are not pyopr dependencies)."""
import os
import re
import sys

import pytest

nbclient = pytest.importorskip("nbclient")
nbformat = pytest.importorskip("nbformat")
pytest.importorskip("ipykernel")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = f"""
import sys; sys.path.insert(0, {ROOT!r})
from pyopr.display import Screen
s = Screen()
s.announce(["settings", "raw-file list"])
s.start("settings", "p.toml").done("p.toml · parameter sheet x.xlsx")
t = s.start("raw-file list", "SAR tasks")
for k in range(241):
    t.progress(k, 240)
t.done("420 raw files")
s.plan("pyopr · plan for p.toml", [" What     2018_Greenland_P3"], " Next:    pyopr run p.toml")
s.close()
"""


def _run_cells(cells):
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    nbclient.NotebookClient(nb, timeout=120, kernel_name="python3").execute()
    out = []
    for cell in nb.cells:
        for o in cell.outputs:
            out.append(o.get("text", "") if o.output_type == "stream" else str(o.get("data", {})))
    return "".join(out)


@pytest.mark.parametrize("how", ["python", "shell"])
def test_notebook_output_is_clean_plain_text(how, tmp_path):
    if how == "python":
        text = _run_cells([RUN])
    else:
        script = tmp_path / "screen_demo.py"
        script.write_text(RUN)
        text = _run_cells([f"!{sys.executable} {script}"])
    assert not re.search(r"\033[\[\]]", text), repr(text[:300])             # no control codes
    lines = [l for l in text.splitlines() if l.strip()]
    assert " ✓ settings        p.toml · parameter sheet x.xlsx" in lines
    assert sum(1 for l in lines if "raw-file list" in l) <= 14              # ~10 % steps, not a wall of frames
    assert "pyopr · plan for p.toml" in lines and " Next:    pyopr run p.toml" in lines
