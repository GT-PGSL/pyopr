"""The screen of `pyopr run` (stage 08; pyopr's own, no OPR counterpart): one row per task, "what pyopr is doing ·
which step · how far" (decision 2026-12-02), drawn with `rich` in a terminal.

Style (decision 2026-12-02, option A): minimal task rows, no boxes: state symbol · task name · details, aligned; the
running task shows a spinner (dots) and a thin bar, its count (`96/240`), the time left and a small dim elapsed time
(no percentage). The plan is the only framed element: a `rich` Panel with a thin rounded border titled `pyopr · plan
for <file>`, holding What / Work / Steps / Data / Checks / Output and `Next:`; in narrow windows, or where box
characters cannot be drawn, rules above and below instead. Colours: the 16 basic colours only; data tasks blue,
processing steps cyan, `finished` bold green; `✓` green, running yellow, `✗` red with the reason under it in normal
text; numbers bold, separators and times dim.

In a terminal the run is shown as a live view on the terminal's alternate screen (`rich.live.Live`, screen=True,
refreshed up to 10 times a second), laid out for the window width at every refresh (80 columns or more: aligned
columns; narrower: details under the task name, wrapped; long paths shortened in the middle; nothing past the right
edge). Every refresh redraws the whole alternate screen from its top-left corner, so resizing the window (dragging,
snapping, splitting, zooming) never leaves copies of the rows behind, whatever the terminal does with its own text.
When the view has more lines than the window, the latest lines are shown. When the run ends, is stopped (Ctrl-C,
SIGTERM) or must ask a question, the alternate screen is left and the view is printed once on the normal screen, where
it stays in the scrollback. Inside GNU screen, which ignores the alternate screen by default and cuts lines on a
resize, the view is drawn in place on the normal screen and erased before the final print. Keys typed during the run are neither echoed nor collected, and are discarded at the end
and before any question.

When the output is not a terminal (log files, pipes, cluster jobs, notebooks and their `!` commands, IDE run panes),
or NO_COLOR is set, or TERM is dumb: plain text without control codes, one line when a task starts, about every 10 % of its progress (or
every minute when the total is unknown) and one when it ends; tasks announced ahead are not printed. Symbols fall
back to ASCII (`OK`, `..`, `X`, `-`) when the output's encoding cannot show them.
"""
import os
import re
import shutil
import signal
import sys
import threading
import time

SYMBOLS = {"run": "…", "ok": "✓", "down": "↓", "fail": "✗", "wait": "·", "rule": "─", "dash": "–"}
ASCII = {"run": "..", "ok": "OK", "down": "->", "fail": "X", "wait": "-", "rule": "-", "dash": "-"}
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"            # rich's "dots" spinner, one frame per 80 ms
STATE_STYLE = {"ok": "green", "run": "yellow", "fail": "red", "down": "yellow", "wait": "dim"}
PROCESSING = ("qlook", "sar", "array", "analysis")
LABEL = 15                       # task-name column width
NARROW = 80                      # below this width the details go on the next line
PANEL_MIN = 50                   # below this width the plan has rules instead of a box
DIM_WORDS = ("·", "of", "about", "left", "so", "far", "s", "min", "h", "GB", "MB", "TB")


def _can_show(text, encoding):
    try:
        text.encode(encoding or "ascii")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _strip(text):
    return re.sub(r"\033\[[0-9;]*[A-Za-z]", "", text)


def _dur(sec):
    sec = max(0, int(round(sec)))
    if sec < 60:
        return f"{sec} s"
    if sec < 3600:
        return f"{(sec + 30) // 60} min"
    return f"{sec // 3600} h {(sec % 3600) // 60:02d} min"


def _clock(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def shorten(text, width):
    """Shorten the longest path-like words (with '/') in the middle until the text fits in width (or no path is
    left to shorten)."""
    while len(text) > width:
        words = text.split(" ")
        paths = [(len(w), i) for i, w in enumerate(words) if "/" in w and len(w) > 12]
        if not paths:
            return text
        n, i = max(paths)
        keep = max(10, n - (len(text) - width) - 1)
        if keep >= n - 1:
            return text
        head = keep // 2
        words[i] = words[i][:head] + "…" + words[i][n - (keep - head):]
        text = " ".join(words)
    return text


def wrap(text, width):
    """Word wrap; a single word longer than the width is cut."""
    lines, cur = [], ""
    for w in text.split(" "):
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
        while len(cur) > width:
            lines.append(cur[:width])
            cur = cur[width:]
    lines.append(cur)
    return lines


def _wrap_columns(text, width):
    """A plan line (label · [symbol item] · details, columns separated by 2+ spaces) wrapped to width - 1: the
    details continue under the details column; if that column leaves fewer than 20 characters, the details go on
    their own lines under the item, indented, as the task rows do."""
    lead = len(text) - len(text.lstrip(" "))
    gaps = [m.end() for m in re.finditer(r"\S\s{2,}", text)]
    if not gaps:
        return [text[:lead] + l if i == 0 else " " * lead + l
                for i, l in enumerate(wrap(text[lead:], max(10, width - 1 - lead)))]
    col = gaps[-1]
    head, details = text[:col], text[col:]
    if width - 1 - col >= 20:
        body = wrap(details, width - 1 - col)
        return [head + body[0]] + [" " * col + b for b in body[1:]]
    item = (gaps[-2] if len(gaps) > 1 else lead)                 # where the item (symbol, name) starts
    ind = item + 2
    out = [head.rstrip()] if len(head.rstrip()) <= width - 1 else wrap(head.rstrip(), width - 1)
    return out + [" " * ind + b for b in wrap(details, max(10, width - 1 - ind))]


def fit_line(text, width):
    """A line of text laid out for the width: paths shortened in the middle, then wrapped (plan columns kept)."""
    text = shorten(text, width - 1)
    return _wrap_columns(text, width) if len(text) > width - 1 else [text]


def _term_size(fd):
    """The window size; a terminal that reports none (0 x 0) counts as 80 x 24."""
    try:
        size = os.get_terminal_size(fd)
    except OSError:
        size = shutil.get_terminal_size((80, 24))
    return os.terminal_size((size.columns or 80, size.lines or 24))


def _sigterm(signum, frame):
    raise SystemExit(128 + signum)                      # so the view is closed and the keyboard restored


class Row:
    def __init__(self, label, state="wait", text="waiting"):
        self.label, self.state, self.text, self.reason = label, state, text, None
        self.task = None


class Screen:
    """lines: a function taking one finished line (plain text; tests, logs). Otherwise stream (default sys.stdout,
    or a file descriptor number): the live view in a terminal, plain lines otherwise. log: a function receiving every
    finished line as plain text. width, height: functions giving the window size (tests; default: the terminal's).
    keys: the terminal's input file descriptor, whose echo is switched off during the live view (default: stdin when
    it is a terminal)."""

    def __init__(self, lines=None, stream=None, log=None, encoding=None, width=None, height=None, keys=None):
        self._lines, self._file = lines, None
        if lines is not None:
            self.tty = False
            encoding = encoding or "utf-8"
        else:
            if stream is None:
                stream = sys.stdout
            if isinstance(stream, int):
                fd = stream
                self._file = os.fdopen(os.dup(fd), "w", encoding=encoding or "utf-8", errors="replace",
                                       buffering=1)
                tty = os.isatty(fd)
                width = width or (lambda: _term_size(fd).columns)
                height = height or (lambda: _term_size(fd).lines)
                encoding = encoding or "utf-8"
            else:
                self._file = stream
                tty = stream.isatty()
                encoding = encoding or getattr(stream, "encoding", None)
            # a notebook's `!` commands run in a pseudo-terminal whose output lands in the notebook, not on a screen:
            # Jupyter marks processes started from a kernel with JPY_PARENT_PID (its own terminals have no such mark)
            self.tty = bool(tty) and not os.environ.get("NO_COLOR") and os.environ.get("TERM", "") != "dumb" \
                and not os.environ.get("JPY_PARENT_PID")
        self.sym = SYMBOLS if _can_show("".join(SYMBOLS.values()) + SPINNER, encoding or "ascii") else ASCII
        self.log = log
        self._width = width or (lambda: shutil.get_terminal_size((100, 24)).columns)
        self._height = height or (lambda: shutil.get_terminal_size((100, 24)).lines)
        self._lock = threading.RLock()
        self.items = []                 # ("row", Row) | ("text", text, fit) | ("plan", title, lines, next), in order
        self._flushed = 0               # items already printed on the normal screen
        self._live = None
        self._keys = keys
        self._term_attrs = None
        self._old_term = None

    # -- helpers for the caller -----------------------------------------------------------------------------------
    def sym_of(self, state):
        return self.sym[state]

    def dash(self):
        return self.sym["dash"]

    def rule(self, n=61):
        return self.sym["rule"] * n

    # -- plain mode -----------------------------------------------------------------------------------------------
    def _plain(self, state, label, text):
        return f" {self.sym[state]} {label:<{LABEL}} {text}"

    def _emit_plain(self, line):
        if self._lines is not None:
            self._lines(line)
        else:
            self._file.write(line + "\n")
            self._file.flush()

    # -- terminal: layout -----------------------------------------------------------------------------------------
    def _console(self):
        from rich.console import Console
        return Console(file=self._file, force_terminal=True, color_system="standard", highlight=False, emoji=False,
                       markup=False, width=max(20, self._width()), height=max(5, self._height()),
                       legacy_windows=False)

    def _details(self, text, state):
        """Details: numbers bold; separators, units and times dim."""
        from rich.text import Text
        if state == "wait":
            return Text(text, style="dim")
        t = Text()
        for w in re.split(r"( )", text):
            if re.fullmatch(r"\d[\d.,]*", w):
                t.append(w, style="bold")
            elif w in DIM_WORDS:
                t.append(w, style="dim")
            else:
                t.append(w)
        return t

    def _progress(self, task, width):
        """The running task's progress columns: thin bar, count, time left, dim elapsed time."""
        from rich.text import Text
        t = Text()
        if task.total:
            n = 16 if width >= 100 else 10 if width >= NARROW else 6
            full = int(round(min(1.0, task.k / task.total) * n))
            line = "━" if self.sym is SYMBOLS else "#"
            rest = "━" if self.sym is SYMBOLS else "-"
            t.append(line * full, style="yellow")
            t.append(rest * (n - full), style="dim")
            t.append("  ")
            t.append(f"{task.k}/{task.total}", style="bold")
            left = task._left()
            if left:
                t.append("  " + left.replace("about ", "about ").replace(" left", " left"), style="dim")
        t.append(("  " if task.total else "") + _clock(time.time() - task.t0), style="dim")
        return t

    def _row_texts(self, row, width):
        from rich.text import Text
        running = row.state == "run" and row.task is not None and not row.task._finished
        if running and self.sym is SYMBOLS:
            sym = SPINNER[int(time.time() / 0.08) % len(SPINNER)]
        else:
            sym = self.sym[row.state]
        lab = row.label
        lab_style = "bold green" if lab == "finished" else "dim" if row.state == "wait" else \
            "cyan" if lab in PROCESSING else "blue"
        head = Text(" ") + Text(sym, style=STATE_STYLE.get(row.state, "dim")) + Text(" " * max(1, 3 - len(sym)))
        head.append(lab, style=lab_style)
        text = ("  ".join(p for p in (row.task.text, row.task.extra) if p)) if running else (row.text or "")
        prog = self._progress(row.task, width) if running else None
        indent = 5
        out = []
        if width >= NARROW:
            room = width - 1 - (1 + max(len(sym), 2) + 1) - LABEL - 1
            plen = len(prog.plain) + 2 if prog is not None else 0
            if prog is not None and plen > room - 12:
                prog, plen = None, 0                         # too narrow for both: details first
            text = shorten(text, room - plen)
            if len(text) > room - plen:
                text = text[:max(0, room - plen - 1)] + "…"
            line = head + Text(" " * max(1, LABEL - len(lab) + 1)) + self._details(text, row.state)
            if prog is not None:
                line += Text("  ") + prog
            out.append(line)
        else:
            out.append(head)
            room = max(10, width - 1 - indent)
            for part in wrap(shorten(text, room), room):
                if part:
                    out.append(Text(" " * indent) + self._details(part, row.state))
            if prog is not None:
                p = prog
                if len(p.plain) > room:
                    p.truncate(room)
                out.append(Text(" " * indent) + p)
        if row.reason:
            for part in wrap(row.reason, max(10, width - 1 - indent)):
                out.append(Text(" " * indent + part))
        return out

    def _styled(self, line):
        """A plan line with its state symbols coloured."""
        from rich.text import Text
        t = Text(line)
        for sym, style in ((self.sym["ok"], "green"), (self.sym["down"], "yellow"), (self.sym["fail"], "red")):
            for m in re.finditer(r"(?<= )" + re.escape(sym) + r"(?= )", line):
                t.stylize(style, m.start(), m.end())
        for m in re.finditer(r"^( \w+:?)(?=\s)", line):          # group labels (What, Steps, Next:)
            t.stylize("bold", m.start(1), m.end(1))
        return t

    def _plan_texts(self, title, lines, nxt, width):
        """The plan: a rounded Panel, or rules above and below in narrow windows or without box characters."""
        from rich.text import Text
        if width >= PANEL_MIN and self.sym is SYMBOLS:
            from rich import box
            from rich.console import Console, Group
            from rich.panel import Panel
            inner = width - 4
            body = [self._styled(p) for l in lines for p in (fit_line(l, inner) if l else [""])]
            if nxt:
                body += [Text("")] + [self._styled(p) for p in fit_line(nxt, inner)]
            for t in body:
                t.rstrip()
            # only as wide as its content (and its title), never wider than the window: text printed at the end is
            # not redrawn, so a box padded to the window would break when the window is narrowed afterwards
            content = max([len(t.plain) for t in body] + [len(title) + 4])
            panel = Panel(Group(*body), box=box.ROUNDED, title=Text(f" {title} ", style="bold"), title_align="left",
                          padding=(0, 1), width=min(width - 1, content + 4), border_style="dim")
            import io
            c = Console(width=width - 1, color_system="standard", force_terminal=True, file=io.StringIO(),
                        legacy_windows=False)
            return [Text.from_ansi(seg) for seg in _render_lines(c, panel)]
        rule = Text(self.sym["rule"] * min(61, width - 1), style="dim")
        out = [Text(p, style="bold") for p in fit_line(title, width)] + [rule]
        out += [self._styled(p) for l in lines for p in (fit_line(l, width) if l else [""])]
        out.append(rule)
        if nxt:
            out += [self._styled(p) for p in fit_line(nxt, width)]
        return out

    def _texts(self, items, width):
        """Lines of the items for the width: (Text, fit)."""
        from rich.text import Text
        out = []
        for it in items:
            if it[0] == "row":
                out += [(t, True) for t in self._row_texts(it[1], width)]
            elif it[0] == "header":                       # one short line, never padded to the window
                full = f"{it[1]} · {it[2]}" if it[2] else it[1]
                line = full if len(full) <= width - 1 else shorten(it[1], width - 1)
                out.append((Text(line[:width - 1], style="dim"), True))
            elif it[0] == "plan":
                out += [(t, True) for t in self._plan_texts(it[1], it[2], it[3], width)]
            elif not it[2]:
                out.append((Text(it[1]), False))                     # a command: whole, never cut or wrapped
            else:
                out += [(self._styled(p), True) for p in (fit_line(_strip(it[1]), width) if it[1] else [""])]
        return out

    # -- terminal: the live view ----------------------------------------------------------------------------------
    def _start_live(self):
        if self._live is not None or not self.tty:
            return
        from rich.live import Live
        self._quiet_keys(True)
        # start from the beginning of a line, whatever was printed before (a line without its newline, a cursor left
        # mid-line): width - 1 spaces and a carriage return leave a cursor at column 0 where it is, and move one in
        # the middle of a line to the start of the next, erasing nothing (zsh's PROMPT_SP). The final print comes
        # back to this point when the alternate screen is left.
        self._file.write(" " * (max(20, self._width()) - 1) + "\r")
        self._file.flush()
        # GNU screen (STY set) ignores the alternate screen unless "altscreen on" is set; it cuts rather than re-flows
        # lines on a resize, so there the view is drawn in place on the normal screen and erased at the end
        alt = not os.environ.get("STY")
        self._live = Live(_View(self), console=_FollowingConsole(self), screen=alt, auto_refresh=True,
                          refresh_per_second=10, redirect_stdout=False, redirect_stderr=False, transient=not alt)
        self._live.start()
        if threading.current_thread() is threading.main_thread():
            old = signal.getsignal(signal.SIGTERM)
            if old in (signal.SIG_DFL, None):
                self._old_term = old
                signal.signal(signal.SIGTERM, _sigterm)

    def _final_items(self, items, end):
        """What the final print shows: at the end of the run (end=True), rows that never started are left out, so
        after a stop the red row and its reason are the last lines (decision 2026-12-03)."""
        if not end:
            return items
        return [it for it in items if not (it[0] == "row" and it[1].state == "wait")]

    def _stop_live(self, end=False):
        """Leave the alternate screen and print what it showed, once, on the normal screen (end: the run is over)."""
        if self._live is None:
            return
        live, self._live = self._live, None
        live.stop()
        if self._old_term is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self._old_term)
            self._old_term = None
        console = self._console()
        for t, fit in self._texts(self._final_items(self.items[self._flushed:], end), console.width):
            if fit:
                console.print(t, no_wrap=True, overflow="crop")
            else:
                console.print(t, soft_wrap=True)            # a command stays one line for copying
        self._flushed = len(self.items)
        self._file.flush()
        self._quiet_keys(False)

    def _quiet_keys(self, on):
        """Keys typed during the live view are neither echoed nor collected into lines; when it ends, whatever was
        typed is discarded (so nothing lands on the shell prompt) and the terminal is restored."""
        try:
            import termios
        except ImportError:
            return
        fd = self._keys
        if fd is None:
            try:
                fd = sys.stdin.fileno() if sys.stdin is not None and sys.stdin.isatty() else None
            except (ValueError, OSError):
                fd = None
        if fd is None or not os.isatty(fd):
            return
        try:
            if on and self._term_attrs is None:
                self._term_attrs = (fd, termios.tcgetattr(fd))
                attrs = termios.tcgetattr(fd)
                attrs[3] &= ~(termios.ECHO | termios.ICANON)       # Ctrl-C (ISIG) still works
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
            elif not on and self._term_attrs is not None:
                fd, attrs = self._term_attrs
                termios.tcflush(fd, termios.TCIFLUSH)
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
                self._term_attrs = None
        except termios.error:
            pass

    def pause(self):
        """Before a question: leave the live view (printing it), restore the keyboard and discard typed keys."""
        with self._lock:
            self._stop_live()

    def close(self):
        """At the end (also after an error or Ctrl-C): leave the live view, print it once, restore the keyboard."""
        with self._lock:
            self._stop_live(end=True)

    # -- output ---------------------------------------------------------------------------------------------------
    def say(self, text="", fit=True):
        """A line outside the task rows. fit: shorten long paths and wrap to the window (never for a command the
        user copies)."""
        with self._lock:
            if self.tty:
                self.items.append(("text", text, fit))
                self._start_live()
            else:
                self._emit_plain(_strip(text))
        if self.log:
            self.log(_strip(text))

    def blank(self):
        self.say("")

    def header(self, left, right=""):
        """The dim header line above the task rows, `pyopr · check · my_project.toml · started 14:15 EST` (the time
        dropped when the window is narrower than the line), then a blank line; printed once in plain text."""
        full = f"{left} · {right}" if right else left
        with self._lock:
            if self.tty:
                self.items += [("header", left, right), ("text", "", True)]
                self._start_live()
            else:
                self._emit_plain(full)
                self._emit_plain("")
        if self.log:
            self.log(full)

    def plan(self, title, lines, nxt=None):
        """The plan block: framed in a terminal, between rules otherwise."""
        with self._lock:
            if self.tty:
                self.items.append(("plan", title, list(lines), nxt))
                self._start_live()
            else:
                for l in [title, self.sym["rule"] * 61] + list(lines) + [self.sym["rule"] * 61] + ([nxt] if nxt else []):
                    self._emit_plain(_strip(l))
        if self.log:
            for l in [title, self.sym["rule"] * 61] + list(lines) + [self.sym["rule"] * 61] + ([nxt] if nxt else []):
                self.log(_strip(l))

    def announce(self, labels):
        """Tasks to come, shown as waiting rows (terminal only)."""
        if not self.tty:
            return
        with self._lock:
            for lab in labels:
                if not any(it[0] == "row" and it[1].label == lab and it[1].state in ("wait", "run")
                           for it in self.items[self._flushed:]):
                    self.items.append(("row", Row(lab)))
            self._start_live()

    def start(self, label, text):
        """A task begins; returns a Task whose progress() and done()/fail() update its row. As a context manager it
        fails the row with the error's message when an error leaves the block (and marks the error as shown)."""
        return Task(self, label, text)

    def _row(self, label):
        for it in self.items[self._flushed:]:
            if it[0] == "row" and it[1].label == label and it[1].state in ("wait", "run"):
                return it[1]
        r = Row(label, "run", "")
        self.items.append(("row", r))
        return r

    def _show(self, task, state, text, reason=None, final=False):
        with self._lock:
            if self.tty:
                r = task.row
                r.state, r.text, r.reason = state, text, reason
                self._start_live()
            else:
                self._emit_plain(self._plain(state, task.label, text))
                if reason:
                    self._emit_plain(" " * 5 + reason)
        if final and self.log:
            self.log(self._plain(state, task.label, text) + (f"\n     {reason}" if reason else ""))


def _render_lines(console, renderable):
    """A renderable as lines of text with ANSI styles."""
    with console.capture() as cap:
        console.print(renderable)
    return cap.get().rstrip("\n").split("\n")


class _FollowingConsole:
    """A rich Console that follows the window size at every refresh."""

    def __new__(cls, screen):
        from rich.console import Console

        class C(Console):
            @property
            def size(self):
                from rich.console import ConsoleDimensions
                return ConsoleDimensions(max(20, screen._width()), max(5, screen._height()))

            @size.setter
            def size(self, value):
                pass
        return C(file=screen._file, force_terminal=True, color_system="standard", highlight=False, emoji=False,
                 markup=False, legacy_windows=False)


class _View:
    """The live view's renderable, laid out again at every refresh: the items not yet printed on the normal screen;
    the latest lines when they do not all fit in the window."""

    def __init__(self, screen):
        self.s = screen

    def __rich_console__(self, console, options):
        from rich.segment import Segment
        with self.s._lock:
            width = options.max_width
            lines = [t for t, _ in self.s._texts(self.s.items[self.s._flushed:], width)]
        height = options.height or console.height
        for t in lines[-max(1, height - 1):]:
            t.no_wrap, t.overflow, t.end = True, "crop", ""
            yield t
            yield Segment.line()


class Task:
    """One row: started, updated with progress, finished with done() or fail()."""

    def __init__(self, screen, label, text):
        self.s, self.label, self.text = screen, label, text
        self.t0 = time.time()
        self.total = None
        self.k = 0
        self.extra = ""
        self._last_plain = -1.0
        self._last_plain_t = self.t0
        self._finished = False
        self._stop = threading.Event()
        with screen._lock:
            self.row = screen._row(label) if screen.tty else None
            if self.row is not None:
                self.row.task = self
        self._update(first=True)

    def _left(self):
        if not self.total or self.k <= 0 or self.k >= self.total:
            return ""
        el = time.time() - self.t0
        return f"about {_dur(el * (self.total - self.k) / self.k)} left"

    def body(self):
        """Plain text of the task's progress: text  extra  k of n · about m left (or the elapsed time)."""
        head = "  ".join(p for p in (self.text, self.extra) if p)
        tail = [f"{self.k} of {self.total}"] if self.total else []
        left = self._left()
        if left:
            tail.append(left)
        elif not self.total and time.time() - self.t0 > 5:
            tail.append(f"{_dur(time.time() - self.t0)} so far")
        return head + ("  " + " · ".join(tail) if tail else "")

    def _update(self, first=False):
        if self._finished:
            return
        s = self.s
        if s.tty:
            s._show(self, "run", self.text)
            return
        now = time.time()
        frac = self.k / self.total if self.total else None
        due = first or (frac is not None and frac - self._last_plain >= 0.1 - 1e-9) or \
            (frac is None and now - self._last_plain_t >= 60)
        if due:
            s._show(self, "run", self.body())
            self._last_plain = frac if frac is not None else self._last_plain
            self._last_plain_t = now

    def progress(self, k, total=None, extra=None, text=None):
        """Report k units done of total (and an optional extra text, such as bytes); a new text starts a sub-step
        with its own total. In a terminal the live view reads the task at every refresh."""
        self.k = k
        if total is not None or text is not None:
            self.total = total
        if extra is not None:
            self.extra = extra
        if text is not None and text != self.text:
            self.text = text
            self._last_plain = -1.0
            self.t0 = time.time() if self.s.tty else self.t0
            if not self.s.tty:
                self._update(first=True)
                return
        if not self.s.tty:
            self._update()

    def _finish(self, state, text, reason=None):
        self._stop.set()
        self._finished = True
        self.s._show(self, state, text, reason, final=True)

    def done(self, text=None):
        if not self._finished:
            self._finish("ok", text if text is not None else self.text)

    def fail(self, reason, text=None):
        """The row turns red; the reason goes under it in normal text."""
        if not self._finished:
            self._finish("fail", text if text is not None else self.text, reason)

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        if exc is not None and not self._finished:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                self.fail("stopped: run the same command again to continue (files already fetched are kept)")
            else:
                self.fail(str(exc).splitlines()[0] if str(exc) else kind.__name__)
            try:
                exc.shown = True
            except Exception:
                pass
        elif not self._finished:
            self.done()
        return False
