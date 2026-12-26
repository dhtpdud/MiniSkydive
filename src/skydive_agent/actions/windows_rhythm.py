"""Eyes and hands for `rhythm.py` on Windows. `WindowsExecutor` runs this file as a process of its own.

It reads one line of JSON from stdin, plays until the song is over or stdin is closed, and prints `done` or what went wrong.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from contextlib import suppress
from typing import Any

import numpy as np

from .rhythm import play_lanes
from .windows_executor import (
    _BITMAPINFO,
    _BITMAPINFOHEADER,
    BI_RGB,
    DIB_RGB_COLORS,
    SRCCOPY,
    WindowsExecutor,
    enable_windows_dpi_awareness,
)


class ScreenRegion:
    """One rectangle of the screen, for looking at it again and again: about once per refresh, however small it is."""

    def __init__(self, x: int, y: int, w: int, h: int, *, hwnd: int = 0) -> None:
        self.at = (x, y, w, h)
        self._hwnd = hwnd
        self._screen = ctypes.windll.user32.GetDC(hwnd)  # type: ignore[attr-defined]
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
        self.hz = gdi32.GetDeviceCaps(self._screen, 116)  # VREFRESH
        self._memory = gdi32.CreateCompatibleDC(self._screen)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # negative = top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        bits = ctypes.c_void_p()
        self._bitmap = gdi32.CreateDIBSection(self._memory, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits), None, 0)
        if not self._bitmap or not bits.value:
            self.close()
            raise RuntimeError("Win32 CreateDIBSection failed")
        gdi32.SelectObject(self._memory, self._bitmap)
        self._pixels = np.ctypeslib.as_array((ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)).reshape(h, w, 4)

    def read(self) -> np.ndarray:
        """The pixels (rows, columns, BGRX). The next call writes over them."""
        x, y, w, h = self.at
        if not ctypes.windll.gdi32.BitBlt(self._memory, 0, 0, w, h, self._screen, x, y, SRCCOPY):  # type: ignore[attr-defined]
            raise RuntimeError("Win32 BitBlt failed")
        return self._pixels

    def close(self) -> None:
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
        gdi32.DeleteDC(self._memory)
        gdi32.DeleteObject(self._bitmap)
        ctypes.windll.user32.ReleaseDC(self._hwnd, self._screen)  # type: ignore[attr-defined]


def play(song: dict[str, Any], stop: threading.Event) -> None:
    enable_windows_dpi_awareness()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    hands = WindowsExecutor()
    xs, vks, start, line = song["xs"], song["vks"], song["from"], song["line"]
    rows = abs(line - start)
    if rows < 100:
        raise RuntimeError("FROM_Y (where notes appear) and LINE_Y (where they must be hit) are too close together")
    left = max(0, min(xs) - 2)
    columns = [[max(0, x + side - left) for side in range(-2, 3)] for x in xs]
    order = -1 if line > start else 1  # the row next to the line comes first
    region = ScreenRegion(left, min(start, line), max(xs) + 3 - left, rows)
    try:
        play_lanes(
            len(xs),
            rows,
            lambda: region.read()[::order][:, columns, :3].mean(axis=2),
            lambda keys: hands._send_inputs([hands._vk_input(vks[lane], up=not press) for lane, press in keys]),
            lambda: not stop.is_set() and user32.GetForegroundWindow() == song["game"],  # or it would type elsewhere
            # What is on the screen is one or two refreshes old, and the game reads the keys once per picture
            lead_s=1.5 / max(30, region.hz) - song["offset"] / 1000.0,
        )
    finally:
        region.close()
    if not stop.is_set() and user32.GetForegroundWindow() != song["game"]:
        raise RuntimeError("stopped playing: another window came to the front")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    song = json.loads(sys.stdin.readline())
    stop = threading.Event()

    def wait_for_end() -> None:
        sys.stdin.read()
        stop.set()

    threading.Thread(target=wait_for_end, daemon=True).start()
    try:
        play(song, stop)
        said = "done"
    except Exception as exc:
        said = str(exc) or type(exc).__name__
    with suppress(OSError):  # The app may be gone
        print(said, flush=True)
    os._exit(0)  # Python would complain about the thread that still reads stdin


if __name__ == "__main__":
    main()
