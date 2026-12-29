"""Paints over passwords and card numbers in a screenshot: the fields that Windows knows of (`uia.py`), in every window in sight.

A picture and the places of the fields are never from the same moment. Worst are Chrome and Edge, which tell where a field is only
every half second while a page is scrolled, and later still on a slow PC. So what they tell is held against the pixels: how far has
the page gone since the picture in which the places were right? Only where the pixels do not say, time has to.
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
from . import windows_executor as win
from .uia import Control, Window

Box = tuple[int, int, int, int]  # left, top, right, bottom

_READ_S = 0.3  # for the fields of all windows together
_OWN_S = 0.5  # for what MiniSkydive itself is just asking about the controls, or the questions about secrets would have to wait
_LATE_S = 0.65  # so old may be what a browser says about places
_SURE_S = 4.0  # and on a slow PC. Until then the pixels count more
_WAKE_S = 0.4  # until a browser tells what is in its page when it is asked for the first time
_MARGIN = 6  # pixels of the desktop


@dataclass(frozen=True)
class _Seen:
    """The secret fields of a window, with their places in a screenshot, and its web pages."""

    bounds: tuple[int, int, int, int]
    small: Image.Image
    full: Image.Image
    fields: list[Control]
    told: dict[str, tuple[int, int, int, int]]  # the places that Windows told, which may have been late
    proven: set[str]  # fields whose place comes from the pixels instead
    covered: set[str]  # fields that lie under something that stays where it is while they are scrolled, such as a header
    since: float  # when a place changed last
    looks_so: float  # since when the window has looked like this
    sure: bool  # whether Windows was asked long enough after that, so that nothing it tells late is missing
    whole: bool  # whether the window has told everything


_seen: dict[tuple[int, int, int, int], dict[int, _Seen]] = {}  # by display and window
_slow: dict[int, tuple[float, float]] = {}  # windows that did not answer in time: until when they are left alone, and for how long the next time
_pageless: set[int] = set()  # of a browser, but without a web page


def cover(take: Callable[[], Image.Image], shrink: Callable[[Image.Image], Image.Image], display: tuple[int, int, int, int]) -> Image.Image:
    """`take` a picture of the display, `shrink` it and paint over what is secret. Where Windows cannot tell, it stays as it is."""
    first: list[Image.Image] = []

    def shot() -> tuple[Image.Image, Image.Image]:
        full = take()
        small = shrink(full)
        first.append(small)
        return full, small

    try:
        return _covered(shot, display)
    except Exception as exc:
        print(f"[SECRETS] Nothing was hidden in a screenshot: {type(exc).__name__}: {exc}", flush=True)
        _seen.pop(display, None)  # or the next one may fail in the same way
        return first[0] if first else shrink(take())


def _covered(take: Callable[[], tuple[Image.Image, Image.Image]], display: tuple[int, int, int, int]) -> Image.Image:
    known = _seen.get(display, {})
    if not uia.busy():
        uia.settle(_OWN_S)
    for attempt in range(3):
        windows = _windows(display)
        full, small = take()
        taken = time.monotonic()
        if not windows:
            return small

        def area(bounds: tuple[int, int, int, int], margin: int = 0, on: Image.Image = small) -> Box:
            kx, ky = on.width / display[2], on.height / display[3]
            x, y, w, h = bounds[0] - display[0], bounds[1] - display[1], bounds[2], bounds[3]
            return (max(0, math.floor((x - margin) * kx)), max(0, math.floor((y - margin) * ky)),
                    min(on.width, math.ceil((x + w + margin) * kx)), min(on.height, math.ceil((y + h + margin) * ky)))

        def in_front(window: Window, part: Box, on: Image.Image = full) -> list[Box]:
            """What other windows hide of a part of a picture, counted from its corner."""
            hidden = (_both(part, area(x.bounds, on=on)) for x in windows[:windows.index(window)] if _solid(x.handle))
            return [(x[0] - part[0], x[1] - part[1], x[2] - part[0], x[3] - part[1]) for x in hidden if x]

        def as_before(window: Window, bounds: tuple[int, int, int, int]) -> bool:
            """Whether a part of a window that has not been moved looks the same as in the last picture."""
            old, part = known.get(window.handle), area(bounds)
            return old is not None and old.bounds == window.bounds and _same(old.small, small, part, in_front(window, part, small))

        found: dict[int, list[Control]] = {}
        silent: set[int] = set()
        cut: set[int] = set()  # They have told only a part
        lost = False
        for w in sorted(windows, key=lambda w: (w.handle in _slow, w.handle in known and known[w.handle].whole)):  # The pixels follow what is known, so that can wait
            old = known.get(w.handle)
            # What is out of sight may have come in without Windows telling it yet
            if old and old.sure and all(c.shown for c in old.fields) and as_before(w, w.bounds):
                found[w.handle] = old.fields
            elif (fields := _read(w, taken + _READ_S - time.monotonic())) is not None:
                there = {c.id for c in fields}
                missing = [c for c in old.fields if c.id not in there] if old else []
                if isinstance(fields, uia.Late):
                    cut.add(w.handle)
                else:
                    missing = [c for c in missing if c.password and c.shown]
                    lost = lost or bool(missing)
                    # A page that has been left just now is still in the picture
                    missing = [c for c in missing if as_before(w, c.bounds)]
                found[w.handle] = [*fields, *missing]
            else:
                found[w.handle] = old.fields if old else []
                silent.add(w.handle)
        if attempt < 2 and _wake(windows, found) or lost and attempt == 0:
            continue
        after = _windows(display)
        if after == windows:
            break

    def frame(window: Window, field: Control, on: Image.Image = small) -> Box:
        """The part of a window that is scrolled with a field."""
        pages = [area(c.bounds, on=on) for c in found[window.handle] if not c.password]
        page = max(pages, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
        return page if page and (not field.shown or _both(page, area(field.bounds, on=on))) else area(window.bounds, on=on)

    def column(window: Window, field: Control, on: Image.Image = small) -> Box:
        """Where a field can be when its page is scrolled."""
        (left, top, right, bottom), box = frame(window, field, on), area(field.bounds, _MARGIN, on)
        return max(left, box[0]), top, min(right, box[2]), bottom

    def place(window: Window, field: Control) -> Control | None:
        """The field where it is in the picture. None = the pixels do not say."""
        old = known.get(window.handle)
        before = next((c for c in old.fields if c.id == field.id), None) if old else None
        if old is None or before is None:  # What is new on a page is told at once
            return field
        dx, dy = window.bounds[0] - old.bounds[0], window.bounds[1] - old.bounds[1]
        here = replace(before, bounds=_moved(before.bounds, dx, dy))
        same, covered = _close(field.bounds, here.bounds), field.id in old.covered
        if same and field.shown and not before.shown:  # That is new too: what it is in has been opened
            return field
        if {full.size, old.full.size} != {tuple(display[2:])}:
            return None

        def untouched(part: Box) -> bool:
            return window.bounds == old.bounds and _same(old.full, full, part, in_front(window, part))

        spot = area(before.bounds, on=full)
        inside = _both(spot, frame(window, before, full)) == spot  # and not half behind the edge of the page
        if field.shown and before.shown and inside and not covered and not any(
                _both(area(field.bounds), area(x.bounds)) for x in windows[:windows.index(window)]):
            look = old.full.crop(spot)
            for now in [here] if same else [replace(field, bounds=_moved(field.bounds, 0, off)) for off in (0, -1, 1)]:  # Windows rounds
                there = area(now.bounds, on=full)
                if (same or look.getcolors(1) is None) and _both(there, there) and _alike(look, full.crop(there)):
                    return now
        if window.bounds[2:] != old.bounds[2:] or abs(field.bounds[0] - here.bounds[0]) > 2:
            return None
        left, top, right, bottom = frame(window, here, full)
        # Where a field that is out of sight can slide in or be opened, if not by scrolling
        row = None if before.shown else _both((left, spot[1], right, spot[3]), (left, top, right, bottom))
        if row and same and untouched(row):
            return here
        x, edge = here.bounds[0] - display[0], min(10, here.bounds[2] // 4)
        # The field's own column without the sides of boxes, which change their color for the cursor. Then all but the scroll bar
        for part in ((max(left, x + edge), top, min(right, x + here.bounds[2] - edge), bottom), (left, top, right - 24, bottom)):
            if part[0] >= part[2] or part[1] >= part[3]:
                continue
            y = here.bounds[1] - display[1] - top
            then = (part[0] - dx, part[1] - dy, part[2] - dx, part[3] - dy)
            down = _scrolled(old.full.crop(then), full.crop(part), y, y + here.bounds[3], in_front(window, part))
            if down is not None:
                now = replace(here, bounds=_moved(here.bounds, 0, down))
                now = replace(now, shown=(field if same else before).shown if not down else _both(area(now.bounds), column(window, now)) is not None)
                if row and (now.shown or not down) and not untouched(row) or covered and not down and not untouched(part):
                    break
                recent = taken - old.since < _SURE_S
                told = [here.bounds, now.bounds, *([_moved(old.told.get(field.id, before.bounds), dx, dy)] if recent else [])]
                if (before.shown and (down or recent and field.id in old.proven)) or any(_close(field.bounds, t) for t in told):
                    return now
                break  # Windows tells something new about a page that looks the same, or about a field that was out of sight
        return None

    restless = [w for w in windows if w not in after]
    places = {w.handle: {c.id: place(w, c) for c in found[w.handle] if c.password} for w in windows if w not in restless}
    unsure = [w for w in windows if None in places.get(w.handle, {}).values()]
    late: dict[int, list[Control] | None] = {}
    over = not unsure
    while not over:
        time.sleep(max(0.0, min(0.1, taken + _LATE_S - time.monotonic())))
        over = time.monotonic() >= taken + _LATE_S
        late = {w.handle: _read(w, _READ_S) for w in unsure}
        # Other places than at first have been told after the picture was taken
        over = over or all(now is not None and _bounds(now) != _bounds(found[h]) for h, now in late.items())
    still = take()[0] if unsure else full

    def stays(window: Window, field: Control, now: Control) -> bool:
        """Whether a field has not moved since the picture, whatever else does on its page: neither does Windows say so, nor do the pixels.

        Of one that is not on the display there are none. Without this, a page on which something always moves would stay black.
        """
        spot = _both(area(field.bounds, on=full), column(window, field, full))
        return _close(field.bounds, now.bounds) and (spot is None and not field.shown and not now.shown or spot is not None and not in_front(window, spot)
                                                     and full.crop(spot).getcolors(1) is None and _alike(full.crop(spot), still.crop(spot)))

    boxes: dict[int, list[Box]] = {}
    for w in windows:
        secrets = [c for c in found[w.handle] if c.password]
        if w in restless:  # It is being moved: all of it, from where it was to where it is
            boxes[w.handle] = [_around(*(area(x.bounds) for x in (w, *after) if x.handle == w.handle))] if secrets else []
            continue
        old, parts, columns = known.get(w.handle), [], []
        told = {c.id: c for c in late.get(w.handle) or []}
        fields = [c for c in found[w.handle] if not c.password]
        before = {c.id: c for c in old.fields} if old else {}
        changed, proven, covered = False, set(), set()
        for c in secrets:
            now = places[w.handle][c.id]
            if now is not None and c.id in before and (now.bounds != before[c.id].bounds or old and c.id in old.proven):
                proven.add(c.id)
            if now is None:
                changed = True
                now = told.get(c.id)
                part = _around(column(w, c, full), column(w, now or c, full))
                if not _both(part, part):  # Neither was nor is it on this display
                    fields.append(now or c)
                    continue
                if now is None or not stays(w, c, now) and not _same(full, still, part, in_front(w, part)):
                    columns.append(_around(column(w, c), column(w, now or c)))
                    continue
            changed = changed or c.id not in before or now.bounds != before[c.id].bounds
            fields.append(now)
            if old and c.id in before:
                was = _moved(now.bounds, old.bounds[0] - w.bounds[0], old.bounds[1] - w.bounds[1])
                here, there = area(now.bounds, on=full), area(was, on=full)
                if c.id in old.covered if _close(was, before[c.id].bounds) else (
                        _both(here, here) and _both(there, there) and _alike(old.full.crop(there), full.crop(here))):
                    covered.add(c.id)  # It has come to where nothing has changed
            if now.shown and (part := _both(area(now.bounds, _MARGIN), column(w, now))):
                parts.append(part)
        boxes[w.handle] = parts + columns
        if not columns and w.handle not in silent:  # or a window would count as one without secrets until its picture changes
            since = taken if changed else old.since if old else 0.0
            looks_so = old.looks_so if old and as_before(w, w.bounds) else taken
            known = {**known, w.handle: _Seen(w.bounds, small, full, fields, _bounds(late.get(w.handle) or found[w.handle]), proven, covered, since,
                                              looks_so, w.handle not in cut and taken - looks_so > _SURE_S, w.handle not in cut)}
    for gone in set(_seen) - {m.bounds for m in win.get_windows_monitors()}:
        _seen.pop(gone, None)
    # Those of windows that are hidden just now are kept, or a place would count as new when they come up
    _seen[display] = {h: s for h, s in known.items() if h in boxes or s.told and ctypes.windll.user32.IsWindow(wintypes.HWND(h))}  # type: ignore[attr-defined]
    return _paint(small, [(area(w.bounds) if w not in restless and _solid(w.handle) else None, boxes[w.handle]) for w in windows])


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


def _same(a: Image.Image, b: Image.Image, area: Box, in_front: list[Box]) -> bool:
    """Whether a part of two pictures is the same but for what lies `in_front` of it."""
    if area[0] >= area[2] or area[1] >= area[3]:
        return True
    if a.size != b.size:
        return False
    one, two = a.crop(area), b.crop(area)
    for box in in_front:
        one.paste((0, 0, 0), box)
        two.paste((0, 0, 0), box)
    return one.tobytes() == two.tobytes()


def _alike(a: Image.Image, b: Image.Image) -> bool:
    """Whether what stands out from the background is the same, but for a few pixels: browsers draw round corners a little differently each time."""
    if a.size != b.size:
        return False
    one, two = np.asarray(a), np.asarray(b)
    background = max(a.getcolors(a.width * a.height) or [(0, (0, 0, 0))])[1]
    return bool((one != two).any(axis=2).sum() * 10 <= (one != background).any(axis=2).sum())


def _rows(picture: Image.Image) -> np.ndarray:
    """A number for each row of pixels, the same for equal ones."""
    data, wide = picture.tobytes(), 3 * picture.width
    return np.array([hash(data[i:i + wide]) for i in range(0, len(data), wide)])


def _scrolled(old: Image.Image, new: Image.Image, top: int, bottom: int, in_front: list[Box]) -> int | None:
    """How many rows down everything has gone from one picture of a page to the other. None = they do not say.

    `top`, `bottom`: the field in the old one. What is typed into it does not count, nor does what lies `in_front` of the page.
    """
    height, rows = old.height, np.arange(old.height)
    clear = np.ones(height, bool)
    for box in in_front:
        old.paste((0, 0, 0), box)
        new.paste((0, 0, 0), box)
        clear[box[1]:box[3] + 1] = False
    one, two = _rows(old), _rows(new)
    was, now = (clear & (np.diff(r, prepend=r[:1]) != 0) for r in (one, two))  # rows unlike the one above them
    field = (rows >= top - _MARGIN) & (rows < bottom + _MARGIN)
    if (one == two)[~field].all():
        return 0 if now[field].any() or (one == two).all() else None  # None: it has gone, and nothing else tells where
    # Of the field only its edges
    was &= (rows < top + 3) | (rows >= bottom - 3)
    a, b = np.nonzero(one[was][:, None] == two[now])
    down = np.arange(1 - height, height)
    hits = np.bincount(rows[now][b] - rows[was][a] + height - 1, minlength=len(down))
    misses = np.correlate(clear.astype(int), was.astype(int), "full") - hits
    good = np.flatnonzero((hits >= 10) & (misses <= hits / 2))  # a header may stay where it is
    if not len(good):
        return None
    best = good[misses[good].argmin()]
    if (misses[good] < misses[best] + 8).sum() > 1:  # as in a list of equal lines
        return None
    way, around = int(down[best]), 2 * (bottom - top)
    if not way and np.ptp(np.percentile(rows[was & (one == two)], (10, 90))) < height / 2:  # Perhaps only a header has stayed
        return None
    near = rows[was & (rows >= max(top - around, -way)) & (rows < min(bottom + around, height - way))]
    near = near[clear[near + way]]
    # The field is in a part that moves by itself, or there is too little around it to tell
    if 0 < bottom and top < height and (len(near) and (one[near] == two[near + way]).mean() <= 0.75 or not way and len(near) < 10):
        return None
    return way


def _moved(bounds: tuple[int, int, int, int], dx: int, dy: int) -> tuple[int, int, int, int]:
    return bounds[0] + dx, bounds[1] + dy, bounds[2], bounds[3]


def _close(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return all(abs(m - n) <= 2 for m, n in zip(a, b))


def _bounds(fields: list[Control]) -> dict[str, tuple[int, int, int, int]]:
    return {c.id: c.bounds for c in fields if c.password}


def _read(window: Window, budget_s: float) -> list[Control] | None:
    """The secret fields of a window and its web pages. None = it does not tell."""
    if _class(window).startswith("Shell_"):  # the taskbar
        return []
    until = time.monotonic() + budget_s
    again, pause = _slow.get(window.handle, (0.0, 0.25))
    if budget_s <= 0 or time.monotonic() < again or ctypes.windll.user32.IsHungAppWindow(wintypes.HWND(window.handle)):  # type: ignore[attr-defined]
        return None
    late: dict[str, Control] = {}  # what all tries together have told, as the last one may have had hardly any time
    while True:
        others = uia.busy()  # with a question about another window, which is not the fault of this one
        found = uia.typed(window.handle, budget_s=until - time.monotonic())
        if found is not None and not isinstance(found, uia.Late):
            _slow.pop(window.handle, None)
        else:
            late |= {c.id: c for c in found or []}
            if time.monotonic() < until - 0.02:  # Such as a page that was replaced meanwhile
                time.sleep(0.02)
                continue
            if not others and budget_s > _READ_S / 2:  # and not only because the windows before it have used up the time
                _slow[window.handle] = time.monotonic() + pause, min(8.0, 2 * pause)
            found = uia.Late(late.values()) if late else found
        return found and type(found)(c for c in found if c.password or c.kind == "text")


def _class(window: Window) -> str:
    return uia._class(window.handle)


def _wake(windows: list[Window], found: dict[int, list[Control]]) -> bool:
    """A browser builds the list of what is in a page only once somebody asks. Wait for it: the picture has to be taken again then."""
    asleep = [w for w in windows if all(c.password for c in found[w.handle]) and w.handle not in _pageless and _class(w).startswith(uia.BROWSERS)
              and ctypes.windll.user32.GetWindowLongW(wintypes.HWND(w.handle), -16) & 0x80C00000 != 0x80000000]  # type: ignore[attr-defined]  # not its menus: POPUP without CAPTION
    until = time.monotonic() + _WAKE_S
    for w in asleep:
        while all(c.password for c in _read(w, _READ_S) or []):
            if time.monotonic() >= until:
                if uia.busy():  # with a program that is slow to answer, which may be this one. Nobody gets an answer meanwhile
                    return False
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
    """Whether nothing behind a window can be seen in a picture, as it can through the overlays of other programs."""
    user32, window = ctypes.windll.user32, wintypes.HWND(handle)  # type: ignore[attr-defined]
    style, alpha, flags, affinity = user32.GetWindowLongW(window, -20), ctypes.c_ubyte(), wintypes.DWORD(), wintypes.DWORD()
    if user32.GetWindowDisplayAffinity(window, ctypes.byref(affinity)) and affinity.value:  # A password manager, for example, is left out of pictures
        return False
    if style & 0x20 or style & 0x08000008 == 0x08000008:  # TRANSPARENT for clicks; NOACTIVATE and TOPMOST, like the one that shows Caps Lock
        return False
    if not style & 0x80000:  # LAYERED
        return True
    return bool(user32.GetLayeredWindowAttributes(window, None, ctypes.byref(alpha), ctypes.byref(flags))
                and flags.value & 3 == 2 and alpha.value == 255)  # LWA_COLORKEY | LWA_ALPHA
