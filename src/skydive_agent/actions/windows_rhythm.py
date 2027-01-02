"""Eyes, ears and hands for `rhythm.py`, `osu.py`, `track.py`, `bridge.py`, `tune.py` and `cues.py` on Windows. `WindowsExecutor` runs this file as a process of its own.

It reads one line of JSON from stdin, plays until the song or game is over or stdin is closed, and prints `done` or what went wrong.
By hand: `python -m skydive_agent.actions.windows_rhythm bridge "PART OF THE WINDOW'S TITLE"`, or `track`. It waits until that
window is in front, and stops as soon as another one is.
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np

from .bridge import Player
from .cue_questions import Asker
from .cues import Player as CuePlayer
from .osu import find_beatmap, play_osu, read_beatmap
from .rhythm import play_lanes
from .track import WIDTH, Box, play_shells
from .tune import play_tune
from .windows_executor import (
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    _BITMAPINFO,
    _BITMAPINFOHEADER,
    BI_RGB,
    DIB_RGB_COLORS,
    SRCCOPY,
    WindowsExecutor,
    enable_windows_dpi_awareness,
    get_windows_virtual_bounds,
    normalize_to_win32_absolute,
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

    def alive() -> bool:
        return not stop.is_set() and user32.GetForegroundWindow() == song["game"]  # or it would type elsewhere

    (_play_circles if "map" in song else _play_shells if "track" in song else _play_bridges if "bridge" in song
     else _play_tune if "tune" in song else _play_cues if "cues" in song else _play_lanes)(song, alive)
    if not stop.is_set() and user32.GetForegroundWindow() != song["game"]:
        raise RuntimeError("stopped playing: another window came to the front")


def _lead_s(region: ScreenRegion, song: dict[str, Any]) -> float:
    # What is on the screen is one or two refreshes old, and the game reads the keys once per picture
    return 1.5 / max(30, region.hz) - song["offset"] / 1000.0


def _play_lanes(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    hands = WindowsExecutor()
    xs, vks, start, line = song["xs"], song["vks"], song["from"], song["line"]
    rows = abs(line - start)
    if rows < 100:
        raise RuntimeError("FROM_Y (where notes appear) and LINE_Y (where they must be hit) are too close together")
    left = max(get_windows_virtual_bounds()[0], min(xs) - 2)
    columns = [[max(0, x + side - left) for side in range(-2, 3)] for x in xs]
    order = -1 if line > start else 1  # the row next to the line comes first
    region = ScreenRegion(left, min(start, line), max(xs) + 3 - left, rows)
    try:
        play_lanes(
            len(xs),
            rows,
            lambda: region.read()[::order][:, columns, 2::-1].mean(axis=2),  # the screen gives BGR
            lambda keys: hands._send_inputs([hands._vk_input(vks[lane], up=not press) for lane, press in keys]),
            alive,
            lead_s=_lead_s(region, song),
            skip=tuple(song["skip"]) if song.get("skip") else None,
        )
    finally:
        region.close()


def _inside(window: int) -> tuple[wintypes.POINT, tuple[int, int]]:
    """Corner and size of what a window shows."""
    inside, corner = wintypes.RECT(), wintypes.POINT()
    ctypes.windll.user32.GetClientRect(wintypes.HWND(window), ctypes.byref(inside))  # type: ignore[attr-defined]
    ctypes.windll.user32.ClientToScreen(wintypes.HWND(window), ctypes.byref(corner))  # type: ignore[attr-defined]
    if min(inside.right, inside.bottom) < 200:
        raise RuntimeError("the window in front is too small to be the game")
    return corner, (inside.right, inside.bottom)


class _Window:
    """What a window shows, or a part of it that is looked at again and again. Places are pixels in it."""

    def __init__(self, window: int, area: tuple[int, int, int, int] | None = None) -> None:
        """`area`: that rectangle of the screen instead (left, top, width, height)."""
        self.corner, self.size = (wintypes.POINT(*area[:2]), area[2:]) if area else _inside(window)
        self._box: Box | None = None
        self._region: ScreenRegion | None = None

    def look(self, box: Box | None, step: int) -> np.ndarray:
        box = box or (0, 0, *self.size)
        if self._region is None or box != self._box:
            self.close()
            left, top, right, bottom = self._box = box
            self._region = ScreenRegion(self.corner.x + left, self.corner.y + top, right - left, bottom - top)
        return self._region.read()[::step, ::step, :3]

    def close(self) -> None:
        if self._region is not None:
            self._region.close()
            self._region = None


def _play_shells(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    hands, window = WindowsExecutor(), _Window(song["game"])
    corner, step = window.corner, max(1, round(window.size[0] / WIDTH))

    def click(spot: tuple[int, int]) -> None:
        hands._move_abs(corner.x + spot[0] * step, corner.y + spot[1] * step)
        time.sleep(0.01)
        hands._send_inputs([hands._mouse_input(MOUSEEVENTF_LEFTDOWN), hands._mouse_input(MOUSEEVENTF_LEFTUP)])

    try:
        play_shells(lambda box: window.look(tuple(n * step for n in box) if box else None, step), click, alive)  # type: ignore[arg-type]
    finally:
        window.close()


class _Pen:
    def __init__(self, corner: wintypes.POINT) -> None:
        self._hands, self._corner = WindowsExecutor(), corner

    def move(self, x: float, y: float) -> None:
        self._hands._move_abs(self._corner.x + round(x), self._corner.y + round(y))

    def down(self, x: float, y: float) -> None:
        self.move(x, y)
        self._hands._send_inputs([self._hands._mouse_input(MOUSEEVENTF_LEFTDOWN)])

    def up(self) -> None:
        self._hands._send_inputs([self._hands._mouse_input(MOUSEEVENTF_LEFTUP)])


def _play_bridges(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    window = _Window(song["game"])
    try:
        Player(window.look, _Pen(window.corner), alive).play()
    finally:
        window.close()


def _play_circles(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    beatmap = read_beatmap(find_beatmap(song["map"]).read_text("utf-8-sig", "replace"))
    hands, screens = WindowsExecutor(), get_windows_virtual_bounds()
    corner, size = _inside(song["game"])

    def send(spot: tuple[float, float] | None, keys: list[tuple[int, bool]]) -> None:
        inputs = []
        if spot is not None:
            at = normalize_to_win32_absolute(corner.x + spot[0], corner.y + spot[1], screens)
            inputs.append(hands._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, *at))
        # shortcut: the keys osu! comes with, read them from the command when someone has changed them
        inputs += [hands._vk_input(ord("ZX"[key]), up=not press) for key, press in keys]
        hands._send_inputs(inputs)

    region = ScreenRegion(corner.x, corner.y, *size)
    try:
        play_osu(beatmap, size, region.read, send, alive, lead_s=_lead_s(region, song))
    finally:
        region.close()


def _play_tune(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    sys.path.append(str(Path(__file__).parents[3]))
    from windows.played_sound import PlayedSound

    hands, pieces = WindowsExecutor(), queue.SimpleQueue()

    def read() -> list[tuple[float, bytes]]:
        return [pieces.get() for _ in range(pieces.qsize())]

    def press() -> None:
        hands._send_inputs([hands._vk_input(song["tune"])])
        time.sleep(0.035)
        hands._send_inputs([hands._vk_input(song["tune"], up=True)])

    sound = PlayedSound(lambda at, pcm: pieces.put((at, pcm)))
    try:
        if not sound.open.wait(3.0):
            raise RuntimeError("what this PC plays cannot be heard now")
        _start(hands, song, alive)  # only now, as the first note may follow at once
        play_tune(read, press, alive)
    finally:
        sound.close()


def _start(hands: WindowsExecutor, song: dict[str, Any], alive: Callable[[], bool]) -> None:
    """The click that starts the game, if the command has one."""
    if "start" not in song:
        return
    hands._move_abs(*song["start"])
    time.sleep(0.01)
    hands._send_inputs([hands._mouse_input(MOUSEEVENTF_LEFTDOWN), hands._mouse_input(MOUSEEVENTF_LEFTUP)])
    until = time.monotonic() + 1.0
    while not alive() and time.monotonic() < until:
        time.sleep(0.01)


def _play_cues(song: dict[str, Any], alive: Callable[[], bool]) -> None:
    hands, window, ask = WindowsExecutor(), _Window(song["game"]), Asker(song["ask"])

    def press(key: str) -> None:
        vk = song["cues"][key]
        hands._send_inputs([hands._vk_input(vk)])
        threading.Timer(0.035, hands._send_inputs, ([hands._vk_input(vk, up=True)],)).start()  # the next moment may come meanwhile

    player = CuePlayer(list(song["cues"]), lambda: window.look(None, 1), press, ask, alive)
    try:
        _start(hands, song, alive)
        player.play()
    finally:
        window.close()
        time.sleep(0.05)  # until the last key is up
    if ask.error and not player.presses:
        raise RuntimeError(f"no key was pressed: {ask.error}")


def _by_hand(what: str, title: str) -> None:
    user32, said = ctypes.windll.user32, ctypes.create_unicode_buffer(300)  # type: ignore[attr-defined]
    print(f"waiting for a window with {title!r} in its title to come to the front")
    while user32.GetWindowTextW(front := user32.GetForegroundWindow(), said, 300) == 0 or title.lower() not in said.value.lower():
        time.sleep(0.05)
    print("playing until the last level is over. Click another window to stop it")
    try:
        play({"game": front, "offset": 0.0, what: True}, threading.Event())
        print("done")
    except RuntimeError as exc:
        print(exc)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    # At normal priority other programs held it up for 0.1 s and more. Set here, as the python.exe of a venv does not pass on what it was started with
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.SetPriorityClass(wintypes.HANDLE(-1), 0x8000)  # this process, ABOVE_NORMAL_PRIORITY_CLASS
    if len(sys.argv) == 3 and sys.argv[1] in ("track", "bridge"):
        with suppress(KeyboardInterrupt):
            _by_hand(*sys.argv[1:])
        return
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
