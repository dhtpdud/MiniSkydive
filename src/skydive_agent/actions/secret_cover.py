"""Paints over passwords and card numbers in a screenshot: the fields that Windows knows of (`uia.py`), in every window in sight.

A picture and the places of the fields are never from the same moment. Worst are Chrome and Edge, which tell where a field is only
every half second while a page is scrolled (measured: up to 0.33 s after it has stopped). So two equal answers in a row prove
nothing. A place counts if the page looks as it did when the field was surely there, or if it is still told half a second later.
"""
from __future__ import annotations

import ctypes
import math
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

from . import uia
from .uia import Control, Window

Box = tuple[int, int, int, int]  # left, top, right, bottom

_READ_S = 0.3  # for the fields of all windows together
_LATE_S = 0.65  # so old may be what a browser says about places, with some reserve for a slow machine
_WAKE_S = 0.4  # until a browser tells what is in its page when it is asked for the first time
_BROWSERS = ("Chrome_WidgetWin_", "MozillaWindowClass")  # Edge and Electron apps too
_MARGIN = 6  # pixels of the desktop. A page that has moved by no more is not noticed
_CLEAR = 16  # of 255
_MOVED = 0.3  # so many of the rows with something in them look different once a page was scrolled


@dataclass(frozen=True)
class _Seen:
    """The secret fields of a window and its web pages. `picture`: a screenshot that surely shows them there, None = there is none."""

    bounds: tuple[int, int, int, int]
    picture: Image.Image | None
    fields: list[Control]


_seen: dict[tuple[int, int, int, int], dict[int, _Seen]] = {}  # by display and window
_slow: dict[int, tuple[float, float]] = {}  # windows that did not answer in time: until when they are left alone, and for how long the next time
_pageless: set[int] = set()  # of a browser, but without a web page


def cover(take: Callable[[], Image.Image], display: tuple[int, int, int, int]) -> Image.Image:
    """`take` a picture of the display, of any size, and paint over what is secret. Where Windows cannot tell, it stays as it is."""
    pictures: list[Image.Image] = []

    def shot() -> Image.Image:
        pictures.append(take())
        return pictures[-1]

    try:
        return _covered(shot, display)
    except Exception as exc:
        print(f"[SECRETS] Nothing was hidden in a screenshot: {type(exc).__name__}: {exc}", flush=True)
        return pictures[0] if pictures else take()


def _covered(take: Callable[[], Image.Image], display: tuple[int, int, int, int]) -> Image.Image:
    known = _seen.get(display, {})
    for attempt in range(3):
        windows = _windows(display)
        picture = take()
        taken = time.monotonic()
        if not windows:
            return picture
        kx, ky = picture.width / display[2], picture.height / display[3]

        def area(bounds: tuple[int, int, int, int], margin: int = 0) -> Box:
            x, y, w, h = bounds[0] - display[0], bounds[1] - display[1], bounds[2], bounds[3]
            return (max(0, math.floor((x - margin) * kx)), max(0, math.floor((y - margin) * ky)),
                    min(picture.width, math.ceil((x + w + margin) * kx)), min(picture.height, math.ceil((y + h + margin) * ky)))

        found: dict[int, list[Control]] = {}
        silent: set[int] = set()
        lost = False
        for w in sorted(windows, key=lambda w: w.handle in _slow):
            old = known.get(w.handle)
            if old and old.picture and old.bounds == w.bounds and _same(old.picture, picture, area(w.bounds)):
                found[w.handle] = old.fields
            elif (fields := _read(w, taken + _READ_S - time.monotonic())) is not None:
                there = {c.id for c in fields}
                missing = [c for c in old.fields if c.password and c.shown and c.id not in there] if old else []
                lost = lost or bool(missing)
                # A page that has been left just now is still in the picture
                found[w.handle] = fields + [c for c in missing if old and old.picture and old.bounds == w.bounds
                                            and _same(old.picture, picture, area(c.bounds))]
            else:
                found[w.handle] = old.fields if old else []
                silent.add(w.handle)
        if attempt < 2 and _wake(windows, found) or lost and attempt == 0:
            continue
        after = _windows(display)
        if after == windows:
            break

    def secrets(window: Window) -> list[Control]:
        return [c for c in found[window.handle] if c.password]

    def frame(window: Window, field: Control) -> Box:
        """The part of a window in which a field is moved when it is scrolled."""
        pages = [area(c.bounds) for c in found[window.handle] if not c.password]
        page = max(pages, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
        return page if page and (not field.shown or _both(page, area(field.bounds))) else area(window.bounds)

    def column(window: Window, field: Control) -> Box:
        (left, _, right, _), (l, t, r, b) = area(field.bounds, _MARGIN), frame(window, field)
        return max(left, l), t, min(right, r), b

    def doubtful(window: Window, field: Control) -> bool:
        """Whether the page may have been scrolled since the place of the field was sure, and Windows not know it yet."""
        old = known.get(window.handle)
        before = next((c for c in old.fields if c.id == field.id), None) if old else None
        if before is None:  # What is new on a page is told at once, with its place
            return False
        if old.picture is None or old.picture.size != picture.size or (old.bounds, before.bounds) != (window.bounds, field.bounds):
            return True
        x, y, w, h = field.bounds
        near = _both(area((x, y - 2 * h, w, 5 * h), _MARGIN), frame(window, field))
        if field.shown and (_same(old.picture, picture, area(field.bounds)) or not near):
            return False
        return any(_moved(old.picture, picture, part, area(field.bounds, _MARGIN)) for part in (near, column(window, field)) if part)

    restless = [w for w in windows if w not in after]
    unsure = {w.handle: {c.id for c in secrets(w) if doubtful(w, c)} for w in windows if w not in restless}
    late: dict[int, list[Control] | None] = {}
    still: Image.Image | None = None
    over = not any(unsure.values())
    while not over:
        time.sleep(max(0.0, min(0.1, taken + _LATE_S - time.monotonic())))
        over = time.monotonic() >= taken + _LATE_S
        late = {w.handle: _read(w, _READ_S) for w in windows if unsure.get(w.handle)}
        # Other places than at first have been told after the picture was taken
        over = over or all(now is not None and _places(now) != _places(found[h]) for h, now in late.items())

    boxes: dict[int, list[Box]] = {}
    for w in windows:
        old, now = known.get(w.handle), late.get(w.handle)
        places = {c.id: c for c in now or [] if c.password}
        sure_of_all = w not in restless
        if not sure_of_all and secrets(w):  # It is being moved: all of it, from where it was to where it is
            boxes[w.handle] = [_around(*(area(x.bounds) for x in (w, *after) if x.handle == w.handle))]
            continue
        parts: list[Box | None] = []
        for c in secrets(w):
            if c.id in unsure.get(w.handle, ()):
                there = places.get(c.id)
                if there and old and (old.bounds, next(b.bounds for b in old.fields if b.id == c.id)) == (w.bounds, there.bounds):
                    c = there  # In the same place before the picture and after it
                else:
                    still = still or take()
                    if there and still.size == picture.size and not _moved(picture, still, column(w, there), (0, 0, 0, 0)):
                        c = there  # It had come to rest before the picture was taken
                    else:
                        parts.append(_around(column(w, c), column(w, there or c)))
                        sure_of_all = False
                        continue
            elif c.id in places and places[c.id].bounds != c.bounds:
                sure_of_all = False  # It has moved since
            if c.shown:
                parts.append(_both(area(c.bounds, _MARGIN), frame(w, c)))
        boxes[w.handle] = [p for p in parts if p]
        if now is not None or w.handle not in silent:  # or a window would count as one without secrets until its picture changes
            known = {**known, w.handle: _Seen(w.bounds, picture if sure_of_all else None, found[w.handle] if now is None else now)}
    # Those of windows that are hidden just now are kept, or a place would count as new when they come up
    _seen[display] = {h: s for h, s in known.items() if h in boxes or s.fields and ctypes.windll.user32.IsWindow(wintypes.HWND(h))}  # type: ignore[attr-defined]
    return _paint(picture, [(area(w.bounds) if w not in restless and _solid(w.handle) else None, boxes[w.handle]) for w in windows])


def _paint(picture: Image.Image, windows: list[tuple[Box | None, list[Box]]]) -> Image.Image:
    """`windows`, the topmost first: where one hides what is behind it (None = it does not), and what is secret in it."""
    if not any(boxes for _, boxes in windows):
        return picture
    mask = Image.new("L", picture.size, 0)
    draw = ImageDraw.Draw(mask)
    for hides, boxes in reversed(windows):
        for (left, top, right, bottom), ink in [*([(hides, 0)] if hides else []), *((b, 255) for b in boxes)]:
            if left < right and top < bottom:
                draw.rectangle((left, top, right - 1, bottom - 1), fill=ink)
    picture = picture.copy()  # The other one is kept to compare with
    picture.paste((0, 0, 0), (0, 0), mask)
    return picture


def _both(a: Box, b: Box) -> Box | None:
    """Where two areas overlap."""
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


def _around(*areas: Box) -> Box:
    lefts, tops, rights, bottoms = zip(*areas)
    return min(lefts), min(tops), max(rights), max(bottoms)


def _same(a: Image.Image, b: Image.Image, area: Box) -> bool:
    if area[0] >= area[2] or area[1] >= area[3]:
        return True
    return a.size == b.size and a.crop(area).tobytes() == b.crop(area).tobytes()


def _moved(a: Image.Image, b: Image.Image, area: Box, field: Box) -> bool:
    """Whether what `area` shows has moved. Something typed into the `field` itself does not count, nor do a few changed rows."""
    if area[0] >= area[2] or area[1] >= area[3]:
        return False
    one, two = (np.asarray(p.crop(area).convert("L"), dtype=np.int16) for p in (a, b))
    filled = (np.ptp(one, axis=1) > _CLEAR) | (np.ptp(two, axis=1) > _CLEAR)
    filled[max(0, field[1] - area[1]):max(0, field[3] - area[1])] = False
    return bool(filled.any()) and bool((np.abs(one - two) > _CLEAR).any(axis=1)[filled].mean() > _MOVED)


def _places(fields: list[Control]) -> dict[str, tuple[int, int, int, int]]:
    return {c.id: c.bounds for c in fields if c.password}


def _read(window: Window, budget_s: float) -> list[Control] | None:
    """The secret fields of a window and its web pages. None = it does not tell."""
    if _class(window).startswith("Shell_"):  # the taskbar
        return []
    until = time.monotonic() + budget_s
    again, pause = _slow.get(window.handle, (0.0, 0.25))
    if budget_s <= 0 or time.monotonic() < again or ctypes.windll.user32.IsHungAppWindow(wintypes.HWND(window.handle)):  # type: ignore[attr-defined]
        return None
    while (found := uia.typed(window.handle, budget_s=until - time.monotonic())) is None:
        if time.monotonic() >= until - 0.02:
            _slow[window.handle] = time.monotonic() + pause, min(8.0, 2 * pause)
            return None
        time.sleep(0.02)  # `uia` is still busy with somebody else's question
    _slow.pop(window.handle, None)
    return [c for c in found if c.password or c.kind == "text"]


def _class(window: Window) -> str:
    name = ctypes.create_unicode_buffer(32)
    ctypes.windll.user32.GetClassNameW(wintypes.HWND(window.handle), name, 32)  # type: ignore[attr-defined]
    return name.value


def _wake(windows: list[Window], found: dict[int, list[Control]]) -> bool:
    """A browser builds the list of what is in a page only once somebody asks. Wait for it: the picture has to be taken again then."""
    asleep = [w for w in windows if all(c.password for c in found[w.handle]) and w.handle not in _pageless and _class(w).startswith(_BROWSERS)
              and ctypes.windll.user32.GetWindowLongW(wintypes.HWND(w.handle), -16) & 0x80C00000 != 0x80000000]  # type: ignore[attr-defined]  # not its menus: POPUP without CAPTION
    until = time.monotonic() + _WAKE_S
    for w in asleep:
        while all(c.password for c in _read(w, _READ_S) or []):
            if time.monotonic() >= until:
                _pageless.add(w.handle)
                break
            time.sleep(0.05)
    return bool(asleep)


def _windows(display: tuple[int, int, int, int]) -> list[Window]:
    """The windows that can be seen on a display, the topmost first, without those that lie behind a single other one."""
    seen: list[Window] = []
    covers: list[Box] = []
    x, y, w, h = display
    for window in uia.visible_windows():
        rect = wintypes.RECT()  # without the invisible border that `GetWindowRect` counts in, as what is behind that can be seen
        if not ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(window.handle), 9, ctypes.byref(rect), ctypes.sizeof(rect)):  # type: ignore[attr-defined]
            window = replace(window, bounds=(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
        left, top, wide, high = window.bounds
        here = _both((left, top, left + wide, top + high), (x, y, x + w, y + h))
        if here and not any(_both(here, c) == here for c in covers):
            seen.append(window)
            if _solid(window.handle):
                covers.append(here)
    return seen


def _solid(handle: int) -> bool:
    """Whether nothing shines through a window, as it does through the overlays of other programs."""
    user32, window = ctypes.windll.user32, wintypes.HWND(handle)  # type: ignore[attr-defined]
    style, alpha, flags = user32.GetWindowLongW(window, -20), ctypes.c_ubyte(), wintypes.DWORD()
    if style & 0x20 or style & 0x08000008 == 0x08000008:  # TRANSPARENT for clicks; NOACTIVATE and TOPMOST, like the one that shows Caps Lock
        return False
    if not style & 0x80000:  # LAYERED
        return True
    return bool(user32.GetLayeredWindowAttributes(window, None, ctypes.byref(alpha), ctypes.byref(flags))
                and flags.value & 3 == 2 and alpha.value == 255)  # LWA_COLORKEY | LWA_ALPHA
