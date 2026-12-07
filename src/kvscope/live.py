"""Interactive full-screen loop: alternate screen, single-key commands, resize-aware redraws."""

from __future__ import annotations

import os
import select
import shutil
import sys
import time
from typing import Callable, Optional

KEYS_HELP = "q quit · p pause · r reset history · ? help"
HELP_TEXT = (
    "q / Ctrl-C  quit            p  pause or resume refreshing\n"
    "r           clear history (trend, rates)       ?  close this help"
)


class KeyReader:
    """Non-blocking single-key reader for POSIX terminals and Windows consoles."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old = None
        self._win = os.name == "nt"

    def __enter__(self) -> KeyReader:
        if not self._win and sys.stdin.isatty():
            import termios
            import tty

            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None and self._old is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read(self, timeout: float) -> Optional[str]:
        """Wait up to `timeout` seconds for a key press; return it or None."""
        if self._win:
            import msvcrt  # type: ignore[import-not-found]

            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if msvcrt.kbhit():  # type: ignore[attr-defined]
                    return msvcrt.getwch()  # type: ignore[attr-defined,no-any-return]
                time.sleep(0.02)
            return None
        if self._fd is None:
            time.sleep(timeout)
            return None
        ready, _, _ = select.select([self._fd], [], [], timeout)
        if ready:
            return os.read(self._fd, 1).decode(errors="ignore")
        return None


def run_live(
    tick: Callable[[], None],
    render: Callable[[int, str], str],
    reset: Callable[[], None],
    interval: float,
) -> int:
    """Drive the dashboard until the user quits.

    tick()            fetch one new sample (errors are the caller's to record)
    render(w, footer) return the frame for terminal width w
    reset()           drop history
    """
    out = sys.stdout
    out.write("\033[?1049h\033[?25l")  # alternate screen, hide cursor
    paused, show_help = False, False
    try:
        with KeyReader() as keys:
            next_tick = 0.0
            while True:
                now = time.monotonic()
                if not paused and now >= next_tick:
                    tick()
                    next_tick = now + interval
                size = shutil.get_terminal_size((100, 40))
                state = "PAUSED · " if paused else ""
                footer = f"{KEYS_HELP}    {state}{time.strftime('%H:%M:%S')} · every {interval:g}s"
                frame = render(size.columns, footer)
                if show_help:
                    frame += "\n" + HELP_TEXT + "\n"
                rows = frame.rstrip("\n").split("\n")[: max(1, size.lines - 1)]
                out.write("\033[H" + "\n".join(r + "\033[K" for r in rows) + "\n\033[J")
                out.flush()

                key = keys.read(max(0.05, min(0.25, next_tick - time.monotonic())) if not paused else 0.25)
                if key in ("q", "Q", "\x03"):
                    return 0
                if key in ("p", "P", " "):
                    paused = not paused
                    next_tick = 0.0
                elif key in ("r", "R"):
                    reset()
                elif key == "?":
                    show_help = not show_help
    except KeyboardInterrupt:
        return 0
    finally:
        out.write("\033[?25h\033[?1049l")  # show cursor, leave alternate screen
        out.flush()
