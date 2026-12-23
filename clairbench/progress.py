"""Terminal progress display: a live bar with the current activity, and plain lines when not on a terminal.

Display only. Nothing here changes what is run or how it is scored.

On a terminal, one line at the bottom is redrawn in place:

  [#########...........]  9/24  37%  1m02s  eta 1m48s  |   12s  gemma3:4b > tools > tc-find [tool_choice] (step 2/8, called find)

Result lines are printed above it with `log()`. When stdout is not a terminal (piped to a file, CI),
or NO_COLOR / CLAIRBENCH_PLAIN is set, the bar is off and `log()` is a plain print, so logs stay clean.
"""
import os
import shutil
import sys
import threading
import time

SPIN = "|/-\\"


def fmt_secs(s):
    if s is None:
        return "--"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def _live(stream):
    if os.environ.get("CLAIRBENCH_PLAIN") or os.environ.get("TERM") == "dumb":
        return False
    return hasattr(stream, "isatty") and stream.isatty()


class Progress:
    """A progress bar over `total` units of work.

    advance(n, text)  mark n units done (and optionally set the activity text)
    status(text)      set the activity text without advancing
    detail(text)      a short suffix for the current activity (e.g. "step 2/8, called find")
    log(line)         print a line above the bar
    close()           remove the bar; safe to call twice
    """

    def __init__(self, total, label="", stream=None, live=None):
        self.total = max(int(total), 1)
        self.done = 0
        self.label = label
        self.text = ""
        self._detail = ""
        self.stream = stream or sys.stdout
        self.live = _live(self.stream) if live is None else live
        self.t0 = time.time()
        self.step_t0 = self.t0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._tick = 0
        self._drawn = False
        self._thread = None
        if self.live:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    # -- public ---------------------------------------------------------------
    def status(self, text):
        with self._lock:
            self.text = text
            self._detail = ""
            self.step_t0 = time.time()
            self._draw()

    def detail(self, text):
        with self._lock:
            self._detail = text
            self._draw()

    def advance(self, n=1, text=None):
        with self._lock:
            self.done = min(self.total, self.done + n)
            if text is not None:
                self.text = text
                self._detail = ""
                self.step_t0 = time.time()
            self._draw()

    def log(self, line=""):
        with self._lock:
            self._clear()
            print(line, file=self.stream, flush=True)
            self._draw()

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        with self._lock:
            self._clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- drawing --------------------------------------------------------------
    def _loop(self):
        while not self._stop.wait(0.2):
            with self._lock:
                self._tick += 1
                self._draw()

    def _clear(self):
        if self.live and self._drawn:
            self.stream.write("\r\033[2K")
            self.stream.flush()
            self._drawn = False

    def _draw(self):
        if not self.live or self._stop.is_set():
            return
        width = shutil.get_terminal_size((100, 20)).columns
        elapsed = time.time() - self.t0
        frac = self.done / self.total
        eta = elapsed / self.done * (self.total - self.done) if self.done else None
        barw = max(10, min(30, width // 5))
        fill = int(frac * barw)
        bar = "#" * fill + "." * (barw - fill)
        head = f"{self.label} " if self.label else ""
        left = f"{head}[{bar}] {self.done:>{len(str(self.total))}}/{self.total} {frac * 100:3.0f}%  {fmt_secs(elapsed)}  eta {fmt_secs(eta)}"
        act = self.text
        if act:
            act = f"{SPIN[self._tick % len(SPIN)]} {fmt_secs(time.time() - self.step_t0):>5}  {act}"
            if self._detail:
                act += f" ({self._detail})"
        line = f"{left}  {act}" if act else left
        if len(line) > width - 1:
            line = line[: max(0, width - 2)] + "~"
        self.stream.write("\r\033[2K" + line)
        self.stream.flush()
        self._drawn = True


def byte_bar(done, total, width=24):
    """A one-off bar string for downloads: [#####.....]  1.2/4.7 GB  25%"""
    frac = done / total if total else 0
    fill = int(frac * width)
    return f"[{'#' * fill}{'.' * (width - fill)}] {done / 1e9:5.2f}/{total / 1e9:.2f} GB {frac * 100:3.0f}%"
