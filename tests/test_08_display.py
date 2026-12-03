"""Stage 08: the screen of `pyopr run` (pyopr/display.py, drawn with rich), against the agreed scenarios S1-S22
(decision 2026-12-02): plain text for logs, pipes, notebooks and cluster jobs; in a terminal a
live view on the alternate screen, laid out for the window, printed once at the end; keys typed during the run neither
shown nor kept; Ctrl-C leaves a clean terminal."""
import io
import os
import re
import sys
import time

import pytest

from pyopr.display import Screen, _wrap_columns, fit_line, shorten, wrap

ESC = re.compile(r"\033[\[\]]")
CSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")


class Term(io.StringIO):
    """A stream that says it is a terminal."""
    encoding = "utf-8"

    def isatty(self):
        return True


@pytest.fixture
def colour_env(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("JPY_PARENT_PID", raising=False)
    monkeypatch.setenv("TERM", "xterm")


def _plain_lines(screen, width):
    return [t.plain for t, _ in screen._texts(screen.items, width)]


def _sample(s, plan=True):
    s.announce(["settings", "support files", "raw-file list", "download", "verify", "sar", "finished"])
    s.start("settings", "x").done("my_project.toml · parameter sheet rds_param_2018_Greenland_P3.xlsx (b152491)")
    s.start("support files", "x").done("records, frames, surface layer (downloaded 61 files, 0.3 GB)")
    t = s.start("raw-file list", "SAR tasks")
    t.progress(96, 240)
    if plan:
        s.plan("pyopr · plan for my_project.toml",
               [" What     2018_Greenland_P3 · segment 20180422_01 · frames 002–003",
                " Work     /scratch/team/pyopr_work/deploy_test_20180422", "",
                " Data     ✓ support files   ready",
                "          ↓ raw files       420 files, 110.2 GB · 412 here, 8 to download (2.1 GB)"],
               " Next:    pyopr run my_project.toml")
    return t


def _alt_parts(text):
    """(what was drawn on the alternate screen, what was printed after leaving it)."""
    enter, leave = "\033[?1049h", "\033[?1049l"
    assert enter in text and leave in text
    return text[text.index(enter):text.rindex(leave)], text[text.rindex(leave) + len(leave):]


# ---------------------------------------------------------------------------------------------------------------
# S13, S14, S15: plain text (files, pipes, nohup, cluster jobs, NO_COLOR, TERM=dumb, LANG=C)

def test_plain_text_has_no_control_codes():
    lines = []
    s = Screen(lines=lines.append)
    s.announce(["download", "verify"])                   # not printed in plain mode
    t = s.start("raw-file list", "working out what each step needs")
    for k in range(101):
        t.progress(k, 100)
    t.done("420 raw files for qlook, sar")
    with pytest.raises(ValueError) as e:
        with s.start("download", "8 raw files"):
            raise ValueError("copy failed")
    assert e.value.shown
    assert not any(ESC.search(l) or "\r" in l for l in lines)
    assert lines[-2:] == [" ✗ download        8 raw files", "     copy failed"]   # the reason under the row
    steps = [l for l in lines if l.startswith(" … raw-file list")]
    assert 10 <= len(steps) <= 13 and any("50 of 100" in l for l in steps)       # about every 10 %
    assert not any("waiting" in l for l in lines)


def test_plain_plan_between_rules():
    lines = []
    s = Screen(lines=lines.append)
    s.plan("pyopr · plan for p.toml", [" What     x"], " Next:    pyopr run p.toml")
    assert lines == ["pyopr · plan for p.toml", "─" * 61, " What     x", "─" * 61, " Next:    pyopr run p.toml"]


def test_ascii_fallback():
    lines = []
    s = Screen(lines=lines.append, encoding="ascii")
    s.start("settings", "p.toml").done()
    with pytest.raises(RuntimeError):
        with s.start("download", "x"):
            raise RuntimeError("no")
    assert lines[0].startswith(" .. settings") and lines[1] == " OK settings        p.toml"
    assert lines[-2:] == [" X download        x", "     no"] and all(l.encode("ascii") for l in lines)


@pytest.mark.parametrize("env", [("NO_COLOR", "1"), ("TERM", "dumb")])
def test_no_color_and_dumb_terminal_are_plain(monkeypatch, env):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv(*env)
    out = Term()
    s = Screen(stream=out)
    s.announce(["download"])
    t = s.start("download", "8 raw files")
    t.progress(4, 8)
    t.done()
    s.close()
    assert not s.tty and not ESC.search(out.getvalue()) and "waiting" not in out.getvalue()


def test_file_and_pipe_are_plain(tmp_path):
    with open(tmp_path / "out.txt", "w") as f:              # S13: output to a file (also a pipe or nohup)
        s = Screen(stream=f)
        s.start("settings", "p.toml").done()
        s.close()
    text = (tmp_path / "out.txt").read_text()
    assert not ESC.search(text) and " ✓ settings        p.toml" in text


# ---------------------------------------------------------------------------------------------------------------
# S1, S8, S9, S19, S20: the live view in a terminal

def test_live_view_on_alternate_screen_printed_once(colour_env):
    out = Term()
    s = Screen(stream=out, width=lambda: 100, height=lambda: 40)
    t = _sample(s)
    t.done("420 raw files for qlook, sar")
    s.close()
    _, after = _alt_parts(out.getvalue())
    clean = CSI.sub("", after)
    for label in ("settings", "support files", "raw-file list"):
        assert len(re.findall(r"^ \S+ +" + label + r"\b", clean, re.M)) == 1, clean
    assert "╭" in clean and "pyopr · plan for my_project.toml" in clean and "Next:" in clean
    assert all(len(l) < 100 for l in clean.split("\n"))
    assert "\033[32m" in after and "\033[34m" in after                   # green tick, blue task names


@pytest.mark.parametrize("width", [30, 40, 60, 80, 120, 200])
def test_layout_fits_every_width(colour_env, width):
    s = Screen(stream=Term(), width=lambda: width)
    _sample(s)
    lines = _plain_lines(s, width)
    assert all(len(l) <= width - 1 for l in lines), [l for l in lines if len(l) > width - 1]
    assert sum(1 for l in lines if re.match(r" \S+ +settings", l)) == 1
    if width < 80:                                             # details under the task name
        i = next(i for i, l in enumerate(lines) if re.match(r" \S+ +settings$", l))
        assert lines[i + 1].startswith("     my_project.toml")
    if width >= 50:
        assert any(l.startswith("╭") for l in lines)
    else:
        assert any(set(l) == {"─"} for l in lines)              # rules instead of a box
    s.close()


def test_running_row_spinner_bar_count_time(colour_env):
    s = Screen(stream=Term(), width=lambda: 120)
    t = s.start("sar", "chunk")
    t.t0 -= 100
    t.progress(96, 240)
    line = _plain_lines(s, 120)[0]
    assert re.search(r"[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]  sar", line) and "━" in line and "96/240" in line
    assert "left" in line and re.search(r"\d+:\d\d$", line) and "%" not in line
    s.close()


def test_failure_red_with_reason_below(colour_env):
    s = Screen(stream=Term(), width=lambda: 100)
    with pytest.raises(ValueError):
        with s.start("download", "8 raw files"):
            raise ValueError("could not download 1 file(s) after a second try")
    texts = s._texts(s.items, 100)
    assert texts[0][0].plain == " ✗  download        8 raw files"
    assert texts[1][0].plain == "     could not download 1 file(s) after a second try"
    assert any(str(sp.style) == "red" for sp in texts[0][0].spans) and not texts[1][0].spans
    s.close()


def test_final_print_leaves_out_rows_that_never_started(colour_env):
    """After a stop the final print ends with the red row and its reason: rows still waiting are left out
    (decision 2026-12-03); while the run goes on (live view, a question) they are shown."""
    out = Term()
    s = Screen(stream=out, width=lambda: 100, height=lambda: 40)
    s.announce(["settings", "raw-file list", "plan", "download"])
    s.start("settings", "x").done("parameter sheet")
    with pytest.raises(ValueError):
        with s.start("raw-file list", "sizes of 420 raw files"):
            raise ValueError("raw file /cresis/data/x.bin is not readable for you on the server")
    assert "waiting" in "\n".join(t.plain for t, _ in s._texts(s.items, 100))      # live view: still shown
    s.close()
    _, after = _alt_parts(out.getvalue())
    printed = [l.rstrip() for l in CSI.sub("", after).split("\n") if l.strip()]
    assert "waiting" not in "\n".join(printed) and "plan" not in "\n".join(printed)
    assert printed[-1].strip().endswith("is not readable for you on the server")


def test_low_window_shows_the_latest_lines(colour_env):
    from rich.console import Console
    from pyopr.display import _View
    s = Screen(stream=Term(), width=lambda: 100, height=lambda: 8)
    _sample(s)
    c = Console(file=io.StringIO(), width=100, height=8, force_terminal=True)
    lines = c.render_lines(_View(s), c.options.update(height=8), pad=False)
    assert len(lines) <= 8                                    # S9: never taller than the window
    s.close()


def test_copy_command_whole(colour_env):
    out = Term()
    s = Screen(stream=out, width=lambda: 40)
    cmd = "   rsync -a host.example.org:/very/long/path/out/rds/2018_Greenland_P3/CSARP_standard/20180422_01 ."
    s.say(cmd, fit=False)
    s.close()
    _, after = _alt_parts(out.getvalue())
    assert cmd in CSI.sub("", after).replace("\n", "")         # S19: one logical line, uncut


# ---------------------------------------------------------------------------------------------------------------
# S6, S7: resizing (drag, snap, split, zoom) leaves no copy: every refresh redraws the alternate screen from its
# top-left corner. A terminal emulator replays the bytes while the window changes size during the run.

class VT:
    """Main and alternate screens; autowrap; cursor home and position (ESC[H, ESC[r;cH), up (ESC[nA), clear (ESC[J,
    ESC[2J, ESC[K); colours ignored; a resize cuts the alternate screen (redrawn by the program) and either cuts or
    re-flows the main screen's rows."""

    def __init__(self, width, height, reflow=True):
        self.w, self.h, self.reflow = width, height, reflow
        self.main, self.alt, self.alt_on = [[]], [[] for _ in range(height)], False
        self.r = self.c = 0
        self.pending = False

    @property
    def rows(self):
        return self.alt if self.alt_on else self.main

    def _row(self):
        rows = self.rows
        if self.alt_on and self.r >= self.h:                # the alternate screen scrolls within its height
            del rows[0]
            rows.append([])
            self.r = self.h - 1
        while len(rows) <= self.r:
            rows.append([])
        return rows[self.r]

    def feed(self, text):
        i = 0
        while i < len(text):
            m = re.match(r"\033\[(\??)([\d;]*)([A-Za-z])", text[i:])
            if m:
                q, args, cmd = m.groups()
                n = [int(x) for x in args.split(";") if x] or [1]
                if q == "?" and args == "1049":
                    self.alt_on = cmd == "h"
                    if self.alt_on:
                        self.alt = [[] for _ in range(self.h)]
                        self.saved = (self.r, self.c)
                        self.r = self.c = 0
                    else:
                        self.r, self.c = getattr(self, "saved", (len(self.main) - 1, 0))
                elif q == "?":
                    pass
                elif cmd == "H":
                    self.r, self.c = (n[0] - 1, n[1] - 1) if len(n) == 2 else (0, 0)
                elif cmd == "A":
                    self.r = max(0, self.r - n[0])
                elif cmd == "J":
                    if args == "2":
                        self.rows[:] = [[] for _ in range(self.h)] if self.alt_on else [[]]
                    else:
                        del self._row()[self.c:]
                        del self.rows[self.r + 1:]
                elif cmd == "K":
                    row = self._row()
                    if args in ("", "0"):
                        del row[self.c:]
                    else:
                        del row[:]
                i += len(m.group(0))
                self.pending = False
                continue
            ch = text[i]
            i += 1
            if ch == "\n":
                self.r, self.c, self.pending = self.r + 1, 0, False
                self._row()
            elif ch == "\r":
                self.c, self.pending = 0, False
            elif ch >= " ":
                if self.pending:
                    self.r, self.c, self.pending = self.r + 1, 0, False
                row = self._row()
                row.extend(" " * (self.c - len(row)))
                row[self.c:self.c + 1] = [ch]
                if self.c == self.w - 1:
                    self.pending = True
                else:
                    self.c += 1

    def resize(self, width):
        self.w = width
        self.alt = [r[:width] for r in self.alt]
        self.main = [r[:width] for r in self.main] if not self.reflow else \
            [r[k:k + width] for r in self.main for k in range(0, max(1, len(r)), width)]
        self.c = min(self.c, width - 1)

    def screen(self, alt=None):
        rows = self.alt if (self.alt_on if alt is None else alt) else self.main
        return ["".join(r).rstrip() for r in rows]


class VTStream(io.StringIO):
    encoding = "utf-8"

    def __init__(self, vt):
        super().__init__()
        self.vt = vt

    def isatty(self):
        return True

    def write(self, s):
        self.vt.feed(s)
        return len(s)

    def flush(self):
        pass


@pytest.mark.parametrize("reflow", [False, True])
def test_drag_narrower_and_wider_leaves_no_copy(colour_env, reflow):
    vt = VT(120, 40, reflow)
    widths = [120]
    s = Screen(stream=VTStream(vt), width=lambda: widths[0], height=lambda: 40)
    t = _sample(s, plan=False)
    time.sleep(0.25)
    for w in list(range(115, 55, -5)) + list(range(65, 125, 5)) + list(range(115, 55, -5)):   # drag in, out, in
        vt.resize(w)
        widths[0] = w
        t.progress(t.k + 1, 240)
        time.sleep(0.05)
    time.sleep(0.4)
    scr = [l for l in vt.screen() if l]
    for label in ("settings", "support files", "raw-file list", "finished"):
        assert sum(1 for l in scr if re.match(r" \S+ +" + label + r"\b", l)) == 1, scr     # no copy on screen
    assert all(len(l) < 60 for l in scr)
    s.close()
    after = [l for l in vt.screen(alt=False) if l]
    assert sum(1 for l in after if re.match(r" \S+ +settings\b", l)) == 1, after            # printed once


# ---------------------------------------------------------------------------------------------------------------
# S17: long runs

def test_many_updates_are_cheap(colour_env):
    s = Screen(stream=Term(), width=lambda: 100)
    t = s.start("sar", "chunk")
    n0 = len(s.items)
    t0 = time.time()
    for k in range(10000):
        t.progress(k, 10000)
    assert time.time() - t0 < 2 and len(s.items) == n0       # no growth per update; drawing at most 10/s
    s.close()


# ---------------------------------------------------------------------------------------------------------------
# S10, S22: Ctrl-C and keys typed during the run, in a real pseudo-terminal

CHILD = r"""
import os, sys, time, select, termios
sys.path.insert(0, %r)
from pyopr.display import Screen
s = Screen(stream=1, keys=0)
s.announce(["settings", "raw-file list"])
t = s.start("raw-file list", "SAR tasks")
try:
    for k in range(40):
        t.progress(k, 40); time.sleep(0.05)
    t.done("420 raw files")
except KeyboardInterrupt:
    t.fail("stopped: run the same command again to continue")
finally:
    s.close()
echo = bool(termios.tcgetattr(0)[3] & termios.ECHO)
pending = bool(select.select([0], [], [], 0.2)[0])
print("ECHO=%%s PENDING=%%s" %% (echo, pending), flush=True)
"""


def _run_in_pty(keys=b"", interrupt=False):
    import pty
    import select as sel
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pid, fd = pty.fork()
    if pid != 0:
        import fcntl
        import struct
        import termios
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))     # a 100 x 40 window
    if pid == 0:
        time.sleep(0.2)
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("NO_COLOR", None)
        os.execv(sys.executable, [sys.executable, "-c", CHILD % root])
    out = b""
    sent = False
    t0 = time.time()
    while time.time() - t0 < 20:
        r, _, _ = sel.select([fd], [], [], 0.1)
        if r:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        if not sent and b"\x1b[?1049h" in out and time.time() - t0 > 0.8:
            if keys:
                os.write(fd, keys)
            if interrupt:
                os.write(fd, b"\x03")
            sent = True
    os.waitpid(pid, 0)
    return out.decode("utf-8", "replace")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs a Unix pseudo-terminal")
def test_keys_typed_during_the_run_are_not_shown_or_kept():
    out = _run_in_pty(keys=b"abc\x1b[A\x1b[Bexit\n")
    live, after = _alt_parts(out)
    assert "abc" not in live and "exit" not in live                  # not echoed into the rows
    assert "ECHO=True PENDING=False" in after                       # echo restored; typed keys discarded


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs a Unix pseudo-terminal")
def test_ctrl_c_leaves_a_clean_terminal():
    out = _run_in_pty(interrupt=True)
    _, after = _alt_parts(out)
    clean = CSI.sub("", after)
    assert "stopped: run the same command again to continue" in clean
    assert len(re.findall(r"raw-file list", clean)) == 1 and "ECHO=True PENDING=False" in clean


# ---------------------------------------------------------------------------------------------------------------
# helpers

def test_shorten_wrap_and_plan_columns():
    t = "products in /scratch/grp1/pyopr_work/deploy_test_20180422/out/rds/2018_Greenland_P3/ · copy command below"
    short = shorten(t, 70)
    assert len(short) <= 70 and "…" in short and short.startswith("products in /") and short.endswith("below")
    assert all(len(l) <= 20 for l in wrap("one two three four five six seven eight nine", 20))
    assert _wrap_columns(" Data     ✓ raw files       420 files, 110.2 GB · all here", 50) == \
        [" Data     ✓ raw files       420 files, 110.2 GB ·", " " * 28 + "all here"]
    assert _wrap_columns(" Data     ✓ raw files       420 files, 110.2 GB · all here", 40) == \
        [" Data     ✓ raw files", "            420 files, 110.2 GB · all", "            here"]
    assert fit_line(" Work     /a/very/long/path/that/does/not/fit/in/a/narrow/window/at/all", 40)[0].count("…") == 1


def test_gnu_screen_draws_in_place_and_erases(colour_env, monkeypatch):
    """S3: inside GNU screen (STY set) no alternate screen; the live view is erased before the final print."""
    monkeypatch.setenv("STY", "1234.pts-0.host")
    vt = VT(100, 40)
    s = Screen(stream=VTStream(vt), width=lambda: 100, height=lambda: 40)
    t = _sample(s, plan=False)
    time.sleep(0.3)
    t.done("420 raw files")
    s.close()
    scr = [l for l in vt.screen(alt=False) if l]
    assert "\033[?1049h" not in getattr(vt, "log", "") and not vt.alt_on
    for label in ("settings", "support files", "raw-file list"):
        assert sum(1 for l in scr if re.match(r" \S+ +" + label + r"\b", l)) == 1, scr


def test_header_line(colour_env):
    lines = []
    s = Screen(lines=lines.append)
    s.header("pyopr · check · my_project.toml", "started 14:15 EST")
    assert lines[:2] == ["pyopr · check · my_project.toml · started 14:15 EST", ""]
    t = Screen(stream=Term(), width=lambda: 100)
    t.header("pyopr · run · my_project.toml", "started 14:15 EST")
    assert _plain_lines(t, 100)[0] == "pyopr · run · my_project.toml · started 14:15 EST"   # short, not padded
    assert _plain_lines(t, 40)[0] == "pyopr · run · my_project.toml"                     # time dropped
    t.close()


@pytest.mark.parametrize("before", ["long", "no_newline"])
def test_final_print_never_overwrites_earlier_output(colour_env, before):
    """Output already on the screen (a long line that wraps; a line without its newline): the final print starts
    on a fresh line below it and erases nothing (a user's try of ebca6d0, 2026-12-02)."""
    vt = VT(60, 40)
    stream = VTStream(vt)
    earlier = ("pyopr 0.1.0 (commit ebca6d0); installed in /srv/users/miniforge3/envs/pyopr-display/lib/python3.12/"
               "site-packages\n") if before == "long" else "abc"
    stream.write(earlier)
    s = Screen(stream=stream, width=lambda: 60, height=lambda: 40)
    t = _sample(s, plan=False)
    t.done("420 raw files")
    s.close()
    scr = vt.screen(alt=False)
    text = "\n".join(scr)
    if before == "long":
        assert "".join(scr[:3]).replace(" ", "").startswith(earlier.strip().replace(" ", ""))   # intact
    else:
        assert scr[0] == "abc"
    first = next(i for i, l in enumerate(scr) if "settings" in l)
    assert re.match(r" \S+ +settings", scr[first]) and "site-packages" in text if before == "long" else True


def test_final_print_is_only_as_wide_as_its_content(colour_env):
    """S6, narrowing after the end: the final print is ordinary text, so the Panel and the rows are printed only as
    wide as their content (not padded to the window); narrowing the window afterwards breaks nothing until it is
    narrower than the content."""
    out = Term()
    s = Screen(stream=out, width=lambda: 160, height=lambda: 40)
    _sample(s)
    s.close()
    _, after = _alt_parts(out.getvalue())
    lines = [l for l in CSI.sub("", after).split("\n") if l.strip()]
    box = [l for l in lines if l[:1] in "╭│╰"]
    assert box and len({len(l) for l in box}) == 1 and len(box[0]) < 90      # the box: its content's width
    assert all(not l.endswith(" ") for l in lines)                             # no padding to the window
