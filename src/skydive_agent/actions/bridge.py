"""Draws the way for a walker in a world that runs to the left: bridges over the gaps, roofs against what falls.

A model needs seconds from a screenshot to a stroke, and by then the banks are somewhere else. This looks at the screen about
60 times a second and only at its pixels. `see` names what a picture shows, `Scroll` measures how far the world has run,
`plan` decides on one stroke, and `Player` draws it: it looks again before every point, so the stroke stays on its banks.
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .rhythm import MAX_PLAY_S
from .track import Box, blobs

Spot = tuple[float, float]

WIDTH = 800  # about as many columns of the game are looked at. All lengths below are in these
# What a colour can be part of, as measured in "Draw a Way Home" of Skydive-Arena: a bit for each
_SNOW, _ICE, _COAT, _ORANGE, _BROWN = (1 << bit for bit in range(5))
_BRIGHT = 40  # of 255: the page around the game is darker, even than its night sky. The bars of a browser may be as bright as the game
_SOLID = 0.8  # the game fills so much of its box. The bars around a page are connected too, but they leave out its middle
_SKY, _SEA = 0.25, 0.84  # shares of the height: above are numbers, hints and ice that hangs, below are water, floes and buttons
_INK = 0.068, 0.064, 0.254  # where the bar with the ink is: its row, and from which column to which, as shares
_WAY = 0.064, 0.41, 0.65  # and the one that gets white as he comes nearer to the end
_MARK = 0.025  # the mark for him on it hides so much of the white
_BODY, _TALL = 28, 34  # the walker, of whom only the dark back is looked for
_REACH = 7  # the ground goes up or down so much from one column to the next
_HOLE = 5  # so many columns without ground do not stop him
_COVERED = 30  # a bank may be hidden for so long. Gaps are wider
_OVERLAP = 16  # a bridge lies on each bank for so long
_CAP = 6  # the snow hangs over the edge of a bank: what ends below it is a wall for him
_UP, _DOWN = 0.8, 1.2  # steepness. He was seen to climb 1.1 and to go down 1.5
_AHEAD = 6  # what begins nearer to him than this comes too late
_NEAR_S = 1.2  # he will be at the edge so soon: first the bridge, and do not wait for the other bank to come into view
_EARLY_S, _BEHIND = 2.5, 120  # before this there is time to wait until so much is to be seen behind the gap
_FISH_AT, _FISH_COSTS = 60, 80  # so far from the gap, and for so much more line each
_NEEDED = 0.95  # of the ink, for the whole way with flat bridges and roofs, where ink is scarcest. Only what is left over is for fish
_GLOW = 14  # the light around a fish reaches so far
_POINT = 14  # from one point of a stroke to the next
_PEN = 480.0  # columns/s. The game lays about 600: with a faster mouse the line comes later, when the world has moved on
_LAG_S = 0.025  # what is on the screen is so old when the game gets the mouse
_SETTLES_S = 0.3  # a stroke is on the screen after this
_CALM_S = 0.15  # the game has been running for so long before anything is drawn
_SURE_S = 0.3  # and so long the same place has needed it: in a single picture light or snow can hide a part of a line that is there
_PAGE_STEP = 4  # pixels: how exactly the whole window is looked at
_TRIES = 3  # a stroke that does not come, as when the ink is used up
_START_S = 30.0  # for the game to begin
_OVER_S = 10.0  # no play for this long: these were the last results. Between two levels it is about 6 s


class Pen(Protocol):
    def down(self, x: float, y: float) -> None: ...
    def move(self, x: float, y: float) -> None: ...
    def up(self) -> None: ...


@dataclass
class Scene:
    """What a picture of the game shows. Places are (column, row) in it."""

    banks: np.ndarray  # per column: the row of the bank's top, or the height of the picture where there is none
    lines: np.ndarray  # where something has been drawn
    walker: Box | None = None
    fish: list[Box] = field(default_factory=list)
    guides: list[Box] = field(default_factory=list)  # the orange bars: a line along them stops the ice that will fall
    lifts: list[Box] = field(default_factory=list)
    ink: float = 1.0  # the share that is left
    ahead: float = 1.0  # the share of the way that is

    @property
    def playing(self) -> bool:
        """Between two levels the picture is darker or gone, and then no snow is found."""
        return bool((self.banks < len(self.lines)).any())


def _table() -> np.ndarray:
    """What each colour can be, with 32 steps of blue, green and red."""
    b, g, r = (shade * 8 + 4 for shade in np.indices((32, 32, 32)))
    ink = (b > 232) & (r < 110) & (g > 150)  # what MiniSkydive itself has drawn over the screen
    kinds = {
        _SNOW: np.minimum(np.minimum(b, g), r) >= 220,
        _ICE: (g - r >= 36) & (b - r >= 50) & ~ink,
        _COAT: (np.maximum(np.maximum(b, g), r) < 80) & (b - r > 12),
        _ORANGE: (r >= 228) & (g >= 116) & (g <= 205) & (r - b > 110),
        _BROWN: (r - g > 28) & (r < 112) & (b < 64),
    }
    return sum(fits.astype(np.uint8) * bit for bit, fits in kinds.items()).ravel()


def sort_colours(picture: np.ndarray) -> np.ndarray:
    """The bits of `_table` per pixel: one look at each, where comparing with every colour takes 15 ms."""
    shades = picture[..., :3].astype(np.uint16) >> 3
    return _TABLE[shades[..., 0] << 10 | shades[..., 1] << 5 | shades[..., 2]]


_TABLE = _table()


def _pieces(mask: np.ndarray, least: int) -> list[Box]:
    """Boxes around what is set in `mask`, without what is smaller than `least` both ways."""
    return [box for box in blobs(mask) if max(box[2] - box[0], box[3] - box[1]) >= least]


def find_game(page: np.ndarray) -> Box | None:
    """Where the game is in a picture of its window: the largest solid bright part of a dark page."""
    h, w = page.shape[:2]
    bright = page.max(axis=2) > _BRIGHT
    boxes = blobs(bright, _SOLID)
    if not boxes:
        return None
    left, top, right, bottom = max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    wide, high = right - left, bottom - top
    if wide * high < 0.1 * w * h or not 1.2 < wide / high < 2.6:
        return None
    left, top = max(0, left - 4), max(0, top - 4)  # `blobs` leaves out a cell that is only half in it, and the bars of the game are thin
    columns = left + np.flatnonzero(bright[top:bottom + 4, left:right + 4].mean(axis=0) > 0.5)  # without the rounded corners
    rows = top + np.flatnonzero(bright[top:bottom + 4, left:right + 4].mean(axis=1) > 0.5)
    return (int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1])) if len(columns) and len(rows) else None


def _runs(columns: np.ndarray, hole: int) -> list[tuple[int, int]]:
    """First and last of the columns that follow each other with at most `hole` missing."""
    cuts = np.flatnonzero(np.diff(columns) > hole + 1)
    return list(zip(columns[[0, *(cuts + 1)]].tolist(), columns[[*cuts, -1]].tolist())) if len(columns) else []


def bank_tops(colours: np.ndarray) -> np.ndarray:
    """Snow with much ice below it."""
    h, w = colours.shape
    first, last, deep = int(_SKY * h), int(_SEA * h), h // 15
    ice, snow = colours[first:last + deep] & _ICE > 0, colours[first:last + deep] & _SNOW > 0
    below, rows = np.cumsum(ice, axis=0), last - first
    found, under_snow = np.zeros((rows, w), bool), np.zeros((rows, w), bool)
    found[1:] = below[deep:deep + rows - 1] - below[:rows - 1] >= 0.8 * deep
    for by in (1, 2, 3, 4):
        under_snow[by:] |= snow[:rows - by]
    found &= under_snow & ~snow[:rows]
    edge = np.where(found.any(axis=0), found.argmax(axis=0), rows)
    tops, columns = edge.copy(), np.arange(w)
    for by in range(1, h // 18):
        up = np.maximum(edge - by, 0)
        tops = np.where((edge < rows) & snow[up, columns] & (tops - up <= 4), up, tops)
    banks = np.full(w, h)
    for left, right in _runs(np.flatnonzero(edge < rows), _COVERED):
        if right - left > _COVERED or right > w - 3:  # a bank is level, whatever lies on it or stands behind it
            seen = edge[left:right + 1] < rows
            banks[left:right + 1] = first + int(np.median(tops[left:right + 1][seen]))
    return banks


def _guides(brown: np.ndarray) -> list[Box]:
    """Bars with a brown rim. A white dot runs along them and hides a part."""
    found = []
    for top, bottom in _runs(np.flatnonzero(brown.sum(axis=1) > 25), 8):
        for left, right in _runs(np.flatnonzero(brown[top:bottom + 1].any(axis=0)), _COVERED):
            if right - left >= 60:
                found.append((left, top, right + 1, bottom + 1))
    return found


def see(picture: np.ndarray) -> Scene:
    colours = sort_colours(picture)
    h, w = colours.shape
    first, last = int(_SKY * h), int(_SEA * h)
    scene = Scene(bank_tops(colours), np.zeros((h, w), bool))
    if not scene.playing:
        return scene
    ice, snow = colours & _ICE > 0, colours & _SNOW > 0
    for by in (2, 3, 4, 5):  # a stroke is white, with a thin blue shade below it
        scene.lines[first:last] |= snow[first:last] & ice[first + by:last + by]
    scene.lines &= np.arange(h)[:, None] < scene.banks - 2
    ys, xs = np.nonzero(scene.lines)
    plate = sum(ice[ys + by, xs].astype(int) for by in range(1, 13)) >= 7
    ys, xs = ys[plate], xs[plate]  # blue for so long below the white: ice that goes up and down in a gap, not a stroke
    for left, right in _runs(np.unique(xs), _HOLE):
        here = (xs >= left) & (xs <= right)
        rows = ys[here]
        if right - left > _COVERED and np.ptp(rows) < _COVERED / 2:  # it is level. A steep stroke has as much blue straight below it
            scene.lines[rows, xs[here]] = False
            scene.lifts.append((left, int(rows.min()), right + 1, int(rows.max()) + 13))
    colours[:first] = colours[last:] = 0
    coats = [box for box in _pieces(colours & _COAT > 0, 9) if box[2] - box[0] < w // 16 and box[3] - box[1] < h // 9]
    if coats:  # another one waits at the end of the way. There nothing is drawn, so it does no harm while the walker is under water
        left = min(coats)[0]
        bottom = max(box[3] for box in coats if box[0] < left + _BODY)  # his head is a piece of its own
        scene.walker = left, bottom - _TALL, left + _BODY, bottom
    scene.guides = _guides(colours & _BROWN > 0)
    orange = colours & _ORANGE > 0
    for left, top, right, bottom in scene.guides:
        orange[top - 8:bottom + 8, max(0, left - 12):right + 12] = False
    scene.fish = [box for box in _pieces(orange, w // 70) if box[3] - box[1] < h // 18]
    ink, way = (picture[int(row * h) - 3:int(row * h) + 4, int(left * w):int(right * w)].max(axis=(0, 2)) > 200 for row, left, right in (_INK, _WAY))
    scene.ink = float(ink.mean())
    from_ = int(way.argmax())  # the corner of the game is only known to a few pixels
    done = from_ + int(way[from_:].argmin()) if from_ < len(way) / 20 else 0  # where the white ends first: ice may hang behind the rest
    scene.ahead = 1 - _MARK - done / len(way)
    return scene


class Scroll:
    """How far the world has run to the left, told by the banks and the strokes: what is behind them may run more slowly."""

    def __init__(self) -> None:
        self.at = self.speed = 0.0
        self.lost = 0  # how often the picture jumped, as when the walker is put back
        self._key: tuple[np.ndarray, np.ndarray] | None = None
        self._key_at = self._now = 0.0
        self._seen: deque[tuple[float, float]] = deque(maxlen=16)

    def see(self, now: float, scene: Scene) -> None:
        tops, lines = scene.banks, np.where(scene.lines.any(axis=0), scene.lines.argmax(axis=0), -99)
        guess = self.at + self.speed * (now - self._now)
        if self._key is None:
            self._key, self._key_at = (tops, lines), self.at
        else:
            w = len(tops)
            old_tops, old_lines = self._key
            by = int(np.clip(guess - self._key_at, -w // 2, w // 2))
            shifts = sorted(range(max(by - 40, 2 * w // -3), min(by + 41, 2 * w // 3)), key=lambda d: abs(d - by))
            unlike, far = [], []
            for d in shifts:
                old, new = np.s_[max(0, d):w + min(0, d)], np.s_[max(0, -d):w - max(0, d)]
                moved = np.abs(old_tops[old] - tops[new]) > 5  # the picture shakes when ice has hit, and it follows him up and down
                # A stroke may have come or gone since then, so only those that are in both tell something
                far.append(moved.mean())
                unlike.append(np.mean(moved | (np.minimum(old_lines[old], lines[new]) >= 0) & (np.abs(old_lines[old] - lines[new]) > 2)))
            best = int(np.argmin(unlike))
            if (far if (tops < len(scene.lines)).any() else unlike)[best] > 0.1:
                self.lost += 1
                self._key, self._key_at, self.speed = (tops, lines), self.at, 0.0
                self._seen.clear()
            else:
                self.at = self._key_at + shifts[best]
                if abs(shifts[best]) > w / 20:
                    self._key, self._key_at = (tops, lines), self.at
        self._now = now
        self._seen.append((now, self.at))
        first = next((then, at) for then, at in self._seen if now - then < 0.3)
        if now - first[0] > 0.05:
            self.speed = (self.at - first[1]) / (now - first[0])

    def when(self, now: float) -> float:
        """Where the world will be as the game gets the mouse."""
        return self.at + self.speed * (now - self._now + _LAG_S)


def _hidden(scene: Scene, x: float, y: float) -> bool:
    """Whether fish are before the line that goes along them, or a lift just passes it."""
    return any(box[0] - _GLOW < x < box[2] + _GLOW and box[1] - _GLOW < y < box[3] + _GLOW for box in (*scene.fish, *scene.lifts))


def _floor(scene: Scene) -> float | None:
    """The row of the ground beside the walker, before him if there is some. None while he falls."""
    assert scene.walker is not None
    left, _, right, bottom = scene.walker
    h, w = scene.lines.shape
    from_, to = max(0, int(bottom - _UP * _BODY - _REACH)), min(h, int(bottom + _DOWN * _BODY + _REACH))
    for column in (right + 3, left - 3, right + _REACH, left - _REACH):
        if 0 <= column < w:
            rows = np.flatnonzero(scene.lines[from_:to, column])
            here = [from_ + int(rows[0])] if len(rows) else []
            if from_ <= scene.banks[column] < to:
                here.append(int(scene.banks[column]))
            if here:
                return float(min(here))
            if _hidden(scene, column, bottom):
                return float(bottom)
    return None


def follow(scene: Scene, x: int, y: float) -> tuple[np.ndarray, int]:
    """The ground from (x, y) to the right, as rows per column, and the column after which there is none."""
    h, w = scene.lines.shape
    way, last = np.full(w, np.nan), x
    for column in range(x, w):
        top = scene.banks[column]
        reach = int(_REACH + _DOWN * max(0, column - last - 1))
        from_, to = max(0, int(y) - reach), min(h, int(y) + reach + 1)
        rows = scene.lines[from_:to, column]
        here = [from_ + int(rows.argmax())] if rows.any() else []
        if top < h and abs(top - y) <= reach:
            here.append(int(top))
        elif not here and y < top <= y + _TALL:
            here = [int(top)]  # a line that ends above a bank: he drops onto it
        if here:
            way[column] = y = min(here)
            last = column
        elif column - last > _HOLE and not _hidden(scene, column, y):
            break
    return way, last


def _next_ground(scene: Scene, x: int, y: float, roofs: list[Spot]) -> tuple[int, float] | None:
    """Where the ground goes on after it ended at (x, y)."""
    h, w = scene.lines.shape
    for column in range(x + 1, w - _HOLE):
        if scene.banks[column] < h:
            return column, float(scene.banks[column])
        rows = np.flatnonzero(scene.lines[:, column])
        rows = rows[np.abs(rows - y) <= _UP * (column - x) + _REACH]
        if len(rows) and column > x + _HOLE and not any(abs(column - at) < _BEHIND / 2 and abs(rows[0] - up) < 2 * _REACH for at, up in roofs):
            if scene.lines[max(0, rows[0] - _REACH):rows[0] + _REACH, column:column + _POINT].any(axis=0).all():
                return column, float(rows[0])
    return None


@dataclass
class Budget:
    """What drawing costs in this level, as far as it is known."""

    cost: float = 0.0  # the share of the ink that a column of line takes, as the last stroke has shown
    way: float = math.inf  # the columns from the start to the end, as the walker has shown


@dataclass
class Stroke:
    points: list[Spot]
    at: float = 0.0  # the column of the edge or of the ice it is for
    roof: bool = False

    @property
    def long(self) -> float:
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())


def _arch(corners: list[Spot]) -> Stroke:
    """The shortest way from the first to the last corner that goes below none of the others."""
    kept: list[Spot] = []
    for x, y in sorted(corners):
        while len(kept) > 1 and kept[-1][1] >= kept[-2][1] + (y - kept[-2][1]) * (kept[-1][0] - kept[-2][0]) / (x - kept[-2][0]):
            kept.pop()
        kept.append((x, y))
    xs, ys = zip(*kept)
    columns = np.unique([*np.arange(xs[0], xs[-1], _POINT), *xs])
    return Stroke([(float(x), float(y)) for x, y in zip(columns, np.interp(columns, xs, ys))])


def plan(scene: Scene, *, speed: float, roofs: list[Spot], budget: Budget, skip: Callable[[float], bool] = lambda _x: False) -> Stroke | None:
    """The stroke that is needed first. `roofs`: those that are there already. `skip`: columns where drawing does not help."""
    if scene.walker is None or (floor := _floor(scene)) is None:
        return None
    w = len(scene.banks)
    left, _, right, _ = scene.walker
    way, end = follow(scene, min(right + 3, w - 1), floor)
    way[max(0, left - 3):right + 3] = floor
    near = end - right < _NEAR_S * max(speed, 40.0)
    bridge = None
    known = not budget.cost or budget.way < math.inf  # after the first stroke he has to walk a little until it shows what is left over for fish
    if end < w - _HOLE - 1 and not skip(end) and (near or known):
        ground = float(way[~np.isnan(way)][-1])
        goes_on = _next_ground(scene, end, ground, roofs)
        if goes_on is None and near:
            goes_on = w - _OVERLAP - 3, ground  # better a bridge into nowhere than none: it is mended when more is to be seen
        if goes_on and (goes_on[0] < w - _BEHIND or end - right < _EARLY_S * max(speed, 40.0)):
            bridge = _bridge(scene, way, end, goes_on, right + _AHEAD, budget)
    for from_, top, to, bottom in scene.guides:
        at, row = (from_ + to) / 2, (top + bottom) / 2
        if at > left and not (bridge and near) and not skip(at) and not any(abs(at - x) < _OVERLAP for x, _y in roofs):
            return Stroke([(float(x), row) for x in (*range(from_, to - 1, _POINT), to - 1)], at, roof=True)
    if bridge:
        bridge.at = end
    return bridge


def _bridge(scene: Scene, way: np.ndarray, end: int, goes_on: tuple[int, float], start: int, budget: Budget) -> Stroke:
    """From bank to bank, or only what is missing, and just below the fish that can be reached without a steeper climb."""
    h, w = scene.lines.shape
    to, there = goes_on
    known = np.flatnonzero(~np.isnan(way))
    here = float(way[known[-1]])

    def ground(x: float) -> float:
        return float(np.interp(x, known, way[known])) + 2  # the middle of a line is below its upper edge, and feet sink into the snow

    first = max(min(end - _OVERLAP, to - _CAP - max(0.0, here - there) / _UP), start)
    first = min(first, end - 1)  # he is at the edge already
    last = min(to + _OVERLAP, w - 3)
    corners = [(first, ground(first)), (end, here + 1), (max(to - _CAP, end + 1), there + 1), (last, there + 2)]
    best = _arch(corners)
    if scene.banks[to] == h:
        return best
    flat, spare = best.long, scene.ink - _NEEDED * (scene.ahead - (to - start) / budget.way)  # the rest is for what comes behind this gap
    near = [box for box in sorted(scene.fish) if end - _FISH_AT < box[0] and box[2] < to + _FISH_AT and box[3] < min(here, there) - _REACH]
    gain = 0.0
    for some in (near[i:j] for i in range(len(near)) for j in range(i + 1, len(near) + 1)):
        tops = [(x, box[3] + 3.0) for box in some for x in (box[0] + 4, box[2] - 4)]
        before = min(first, *(x - (here + 2 - y) / _UP for x, y in tops))
        behind = max(last, *(x + (there + 2 - y) / _DOWN for x, y in tops))
        if before < start or abs(ground(before) - here - 2) > _REACH or behind > w - 3 or scene.banks[int(behind)] != there:
            continue
        arch = _arch([(before, ground(before)), *corners[1:-1], *tops, (behind, there + 2)])
        pays = _FISH_COSTS * sum(max(1, round((box[2] - box[0]) / 18)) for box in some) - arch.long + flat
        if pays > gain and arch.long * budget.cost < spare:
            best, gain = arch, pays
    return best


class Player:
    """Plays level after level. `look(box, step)` returns every `step`th pixel of a box of the window, or of all of it."""

    def __init__(self, look: Callable[[Box | None, int], np.ndarray], pen: Pen, alive: Callable[[], bool]) -> None:
        self._eyes, self._pen, self._alive = look, pen, alive
        self.game: Box | None = None
        self._step = 1
        self.scroll = Scroll()
        self.strokes = 0
        self._roofs: list[Spot] = []  # places in the world, as all that is remembered
        self._tries: dict[int, tuple[int, float]] = {}
        self._needed: tuple[float, float] | None = None  # the place that the next stroke is for, and since when it has needed one
        self._budget, self._from = Budget(), 0.0
        self._lost = 0

    def _find(self) -> None:
        page = self._eyes(None, _PAGE_STEP)
        box = find_game(page)
        self.game = tuple(n * _PAGE_STEP for n in box) if box else None  # type: ignore[assignment]
        self._step = max(1, round((self.game[2] - self.game[0]) / WIDTH)) if self.game else 1

    def _look(self) -> np.ndarray:
        assert self.game is not None
        return self._eyes(self.game, self._step)

    def _place(self, x: float, y: float) -> Spot:
        assert self.game is not None
        return self.game[0] + x * self._step, self.game[1] + y * self._step

    def play(self) -> int:
        """Until no more levels come or `alive` says stop. Returns how many strokes were drawn."""
        began = time.perf_counter()
        played_at: float | None = None
        calm_since = drawn_at = 0.0
        running, found_at = False, float("-inf")
        drawn: tuple[float, float] | None = None  # how long the last stroke is, and the ink before it
        while self._alive() and (now := time.perf_counter()) - began < MAX_PLAY_S:
            if not running and now - found_at > 0.3:
                self._find()  # it may have another place in the next level
                found_at = now
            scene = see(self._look()) if self.game else None
            now = time.perf_counter()
            if scene is None or not scene.playing:
                running = False
                if now - (played_at or began) > (_OVER_S if played_at else _START_S):
                    break
                time.sleep(0.05)
                continue
            self.scroll.see(now, scene)
            if not running or self.scroll.lost != self._lost:
                running, calm_since, self._lost = True, now, self.scroll.lost
                self._roofs, self._tries, drawn = [], {}, None
                if scene.walker and scene.ahead > 0.9:  # a new level, not a jump within one
                    self._budget, self._from = Budget(), self.scroll.at + scene.walker[0]
            played_at = now
            if now - calm_since < _CALM_S or now - drawn_at < _SETTLES_S:
                continue
            if drawn:
                self._budget.cost, drawn = max(0.0, drawn[1] - scene.ink) / drawn[0], None
            at = self.scroll.at
            if scene.walker and scene.ahead < 0.9:
                self._budget.way = max(1.0, at + scene.walker[0] - self._from) / (1 - scene.ahead)
            stroke = plan(scene, speed=self.scroll.speed, roofs=[(x - at, y) for x, y in self._roofs], budget=self._budget, skip=lambda x: self._in_vain(x + at, now))
            if stroke is None:
                self._needed = None
                continue
            about = stroke.at + at
            if self._needed is None or abs(about - self._needed[0]) > _OVERLAP:
                self._needed = about, now
            if now - self._needed[1] < _SURE_S:
                continue
            if self._draw([(x + at, y) for x, y in stroke.points]):
                drawn = stroke.long, scene.ink
                if stroke.roof:
                    self._roofs.append((about, stroke.points[0][1]))
            drawn_at = time.perf_counter()
            key = round(about / _OVERLAP)
            self._tries[key] = self._tries.get(key, (0, 0.0))[0] + 1, drawn_at
        if played_at is None and self._alive():
            raise RuntimeError("no game was seen: `bridge` needs the whole picture of the game in view, with the walker and a bank in it")
        return self.strokes

    def _in_vain(self, x: float, now: float) -> bool:
        """Whether drawing about here has failed so often that it can wait: the ink may be used up."""
        key = round(x / _OVERLAP)
        count, last = max((self._tries.get(near, (0, 0.0)) for near in (key - 1, key, key + 1)), default=(0, 0.0))
        return count >= _TRIES and now - last < 1.0

    def _draw(self, points: list[Spot]) -> bool:
        """Draw through these places of the world. Whether the whole stroke was drawn."""
        down, before, sent = False, points[0], 0.0
        try:
            for x, y in points:
                scene = see(self._look())
                now = time.perf_counter()
                h, w = scene.lines.shape
                if not scene.playing:
                    return False  # the level is over
                self.scroll.see(now, scene)
                if self.scroll.lost != self._lost:
                    return False
                if down:
                    time.sleep(max(0.0, sent + math.dist(before, (x, y)) / _PEN - now))
                if not self._alive():
                    return False
                at = x - self.scroll.when(time.perf_counter()), y
                if not (1 <= at[0] < w - 1 and _SKY * h <= at[1] < _SEA * h):  # the buttons of the game are below
                    if down:
                        return False
                    continue  # it has left the picture already
                if down:
                    self._pen.move(*self._place(*at))
                else:
                    self._pen.down(*self._place(*at))
                    down = True
                before, sent = (x, y), time.perf_counter()
            return down
        finally:
            if down:
                self.strokes += 1
                with suppress(OSError):
                    self._pen.up()
