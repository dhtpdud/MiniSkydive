"""The controls of the window that a task works in, so that the acting model can press them by number or name, not only by coordinates.

The names come from apps and web pages: they are data, one quoted line each.
"""
from __future__ import annotations

import itertools
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from ..actions import uia
from ..actions import windows_executor as win
from ..actions.uia import Control, Part
from ..types import ScreenFrame

_Rect = tuple[int, int, int, int]  # x, y, width, height
_MOST, _LONGEST = 60, 40  # lines of a list, letters of a name
_WRAPPERS = {"listitem", "row", "treeitem", "header"}
_IN_A_ROW = {"text", "field", "row"}  # Its own parts: the cells of a table, the columns of a file in Explorer
_KEPT = 5000  # controls with a number, about 3 MB: those not listed for longest are forgotten
_STRAIGHT = str.maketrans(dict.fromkeys('"“”„‘’', "'"))  # as the names in a command are read
_FRAME_PX = 20  # So far a maximized window reaches over the edges of its monitor
_MEMORY_RE = re.compile(r" - [^-]+ - [\d.,]+\s?[KMG]B$")  # Chrome ends the name of a tab with the memory it uses, which never stays the same
_LOOK_S = 0.05  # Chrome answers the first question about a place from memory, and only then looks: 20 to 30 ms
READ_S = 0.5  # An ordinary page takes a quarter of a second, beside the screenshot
SILENT = "its app does not answer, so its place is not known: use `click X Y`"


def label(name: str) -> str:
    """A name as the model gets to see it."""
    name = _MEMORY_RE.sub("", " ".join("".join(c for c in name if c.isprintable()).translate(_STRAIGHT).split()))
    return name if len(name) <= _LONGEST else name[:_LONGEST - 1] + "…"


def _line(number: int, control: Control) -> str:
    return f'#{number} {control.kind} "{label(control.name)}"' if control.name else f"#{number} {control.kind}"


def named(found: Iterable[Control], name: str) -> list[Control]:
    """Those that a command means by a name."""
    wanted = label(name).casefold()
    return [c for c in found if wanted and label(c.name).casefold() == wanted]


def _is_in(control: Control, area: _Rect) -> bool:
    (x, y), (left, top, w, h) = control.center, area
    return left <= x < left + w and top <= y < top + h


def _title_buttons(controls: list[Control], windows: dict[int, _Rect]) -> set[int]:
    """Minimize, maximize and close: buttons side by side in the upper right corner of a window. An X on its own belongs to a dialog."""
    found: set[int] = set()
    for window, (left, top, width, _) in windows.items():
        edge, row = left + width, []
        for c in sorted((c for c in controls if c.window == window and c.kind == "button" and abs(c.bounds[1] - top) <= _FRAME_PX),
                        key=lambda c: -c.bounds[0]):
            if len(row) == 3 or abs(edge - c.bounds[0] - c.bounds[2]) > (4 if row else _FRAME_PX):
                break
            edge = c.bounds[0]
            row.append(id(c))
        found |= set(row) if len(row) > 1 else set()
    return found


def useful(controls: list[Control], windows: dict[int, _Rect]) -> list[Control]:
    """Without what nobody presses by its name: greyed out, too small to be seen, nameless, of the window frame or a tab, or only around a link."""
    frame = _title_buttons(controls, windows)
    tabs = [c for c in controls if c.kind == "tab"]
    # Else the X of a tab is the only "Close" there is, and it closes the page
    frame |= {id(c) for c in controls if c.kind == "button" and any(c.window == tab.window and _is_in(c, tab.bounds) for tab in tabs)}

    def wraps(n: int) -> bool:
        for m in range(n + 1, min(n + 50, len(controls))):  # what is in it follows it
            if not _is_in(controls[m], controls[n].bounds):
                return False
            if controls[m].kind not in _WRAPPERS and controls[m].name and controls[m].name in controls[n].name:
                return True
        return False

    return [c for n, c in enumerate(controls) if c.enabled and min(c.bounds[2:]) > 4 and (c.name or c.kind == "field")
            and id(c) not in frame and not (c.kind in _WRAPPERS and wraps(n))]


def read_controls(window: int, is_own: Callable[[int], bool]) -> list[Control] | None:
    """What can be pressed in a window and its open menus. None = it does not tell, or not in time. `is_own`: whether a window belongs to the task."""
    win.enable_windows_dpi_awareness()  # or the first places are not those of the screenshot
    found = uia.read(window, budget_s=READ_S)
    return found and useful([c for c in found if is_own(c.window)], {w.handle: w.bounds for w in uia.visible_windows()})


def _runs(numbers: Iterable[int]) -> str:
    """`#3 #5-#9`"""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and runs[-1][1] == n - 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return " ".join(f"#{a}" if a == b else f"#{a}-#{b}" for a, b in runs)


class Controls:
    """Which number each control has, for good, and what the model has been told of them."""

    def __init__(self) -> None:
        self._found: list[Control] = []  # by the last reading
        self._numbers: dict[tuple[int, str, str], int] = {}  # the last one listed at the end
        self._unused = itertools.count(1)
        self._numbered: dict[str, Control] = {}  # by number, named as the model was last told
        # The last whole list and the changes since then: the mark, the window, and every line that holds from there on
        self._told: list[tuple[str, int, dict[int, str]]] = []
        self._count = 0

    def note(self, found: list[Control], shown: _Rect | None, said: Callable[[str], bool]) -> str:
        """For the next message: the whole list, or only what has changed since. `shown`: the monitor on the screenshot.
        `said`: whether the conversation still has a text."""
        self._found = found = [c for c in found if shown is None or _is_in(c, shown)]
        window = found[-1].window if found else 0  # its open menus and dialogs come before it
        while self._told and not said(self._told[-1][0]):  # that message was not kept
            self._told.pop()
        # All of them, or what is missing was dropped from a long conversation
        holds = bool(self._told) and self._told[-1][1] == window and all(said(mark) for mark, *_ in self._told)
        known = self._told[-1][2] if holds else {}

        alike = Counter((c.kind, label(c.name)) for c in found)  # shortcut: none of these is listed, as the model could not tell them apart
        listed = sorted((c for c in found if alike[c.kind, label(c.name)] == 1),
                        key=lambda c: c.window == window and c.kind not in ("field", "menuitem"))[:_MOST]
        for c in listed:
            key = (c.window, c.id, c.kind)
            self._numbers[key] = self._numbers.pop(key, 0) or next(self._unused)
        while len(self._numbers) > _KEPT:
            self._numbered.pop(str(self._numbers.pop(next(iter(self._numbers)))), None)
        here = {number: c for c in found if (number := self._numbers.get((c.window, c.id, c.kind)))}
        lines = {number: _line(number, here[number]) for c in listed if (number := self._numbers[c.window, c.id, c.kind])}
        new = {n: line for n in [*lines, *(known.keys() & here.keys() - lines.keys())] if known.get(n) != (line := _line(n, here[n]))}
        gone = known.keys() - here.keys()
        self._numbered |= {str(n): here[n] for n in {*lines, *known} & here.keys()}
        if not new and not gone and (holds or not self._told):
            return ""
        self._count += 1
        mark = f"[controls {self._count}]"
        whole = "\n".join(["Controls of the active window, instead of any earlier list:", *lines.values()] if lines
                          else ["None are known in the active window."])
        since = "\n".join([*(["New or renamed:", *new.values()] if new else []), *([f"Gone: {_runs(gone)}"] if gone else [])])
        if holds and len(since) < len(whole):
            self._told.append(("\n" + mark, window, {n: line for n, line in (known | new).items() if n not in gone}))
            return f"{mark} {since}\n"
        self._told = [("\n" + mark, window, lines)]
        return f"{mark} {whole}\n"

    def is_new(self, args: dict[str, Any]) -> bool:
        """Whether a command names a control that was not there when the model looked."""
        return "name" in args and not named(self._found, str(args["name"]))

    def pick(self, args: dict[str, Any]) -> Control | str:
        """The control that a command means, or why it is not clear."""
        if "control" in args:
            number = str(args["control"]).lstrip("#")
            return self._numbered.get(number) or f"no list has a #{number}"
        alike = named(self._found, str(args.get("name", "")))
        if len(alike) == 1:
            return alike[0]
        if not alike:
            return "no control of the active window is known by that name: use `click X Y`"
        numbers = [n for c in alike if (n := self._numbers.get((c.window, c.id, c.kind)))]
        return f"{len(alike)} controls have that name: use `click X Y`" + (f" or {_runs(numbers)}" if numbers else "")

    def called(self, control: Control) -> str:
        """`#12 "Send"`"""
        number = self._numbers.get((control.window, control.id, control.kind))
        return " ".join([f"#{number}"] * bool(number) + [f'"{label(control.name)}"'] * bool(control.name))


def find(control: Control, is_own: Callable[[int], bool]) -> Control | str:
    """The control where it is now, or why it cannot be clicked. `is_own`: whether a window belongs to the task."""
    uia.at(*control.center)
    time.sleep(_LOOK_S)
    here = uia.now(control, budget_s=READ_S)
    if here is None:
        everything = uia.read(control.window, budget_s=READ_S)
        if everything is None:
            return SILENT
        here = next((c for c in everything if c.id == control.id), None)
        if here is None:
            return "it is gone, or far down in a long list: use `click X Y`" if isinstance(everything, Part) else "it is gone"
        # A window of another task steps aside when it is this one's turn
        again = uia.now(here, budget_s=READ_S)
        if again is None and ((over := uia.at(*here.center)) is None or is_own(over.window)):
            return "something else lies over the middle of it: use `click X Y`, or close that first"
        here = again or here  # it may just have moved
    if label(here.name) != label(control.name):
        return f'it is called "{label(here.name)}" now'
    if not here.enabled:
        return "it is greyed out"
    over = uia.at(*here.center)
    if (over and over.id != here.id and over.window == here.window and over.name and over.kind not in _IN_A_ROW
            and label(over.name) != label(here.name) and not (over.kind == "link" and here.kind in _WRAPPERS)):  # that link opens the row
        return f'{over.kind} "{label(over.name)}" lies in the middle of it: use `click X Y` beside that'
    return here


def on_desktop(args: dict[str, Any], frame: ScreenFrame | None, coord_space: str) -> tuple[int, int]:
    """The pixel that an X Y of the model means."""
    return win.map_windows_coords(args["x"], args["y"], frame=frame, primary_bounds=win.get_windows_primary_bounds(), coord_space=coord_space)


def under(point: tuple[int, int], found: Iterable[Control]) -> Control | None:
    """The innermost control at a pixel, where they were when they were read."""
    there = [c for c in found if _is_in(Control("", "", "", (*point, 1, 1)), c.bounds)]
    return min(there, key=lambda c: c.bounds[2] * c.bounds[3], default=None)


def in_picture(control: Control, frame: ScreenFrame | None, coord_space: str) -> tuple[int, int] | str:
    """The middle of a control as the model would say it (`map_windows_coords` the other way round), or why there is no such point."""
    if frame is None:
        return "there is no screenshot yet"
    left, top, w, h = frame.bounds or win.get_windows_primary_bounds()
    x, y = control.center
    if not _is_in(control, (left, top, w, h)):
        number = next((n for n, m in enumerate(win.get_windows_monitors(), 1) if _is_in(control, m.bounds)), None)
        return f"it is on another monitor than the screenshot: `monitor {number}` shows it" if number else "it is outside the screen"
    wide, high = (frame.width, frame.height) if coord_space == "pixel" else (1001, 1001)
    return round((x - left) * (wide - 1) / max(1, w - 1)), round((y - top) * (high - 1) / max(1, h - 1))
