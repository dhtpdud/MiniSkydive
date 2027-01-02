"""Finds what counts down to a moment on the screen: bars that fill up or run empty, in any direction, and rings that close.

Nothing is known beforehand of how they look. `Bars` finds those that go one way, by comparing two pictures, and `Rings` the rings.
`Countdowns` looks for all of them at once until one of them has told a few moments, and then only for that one.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Lengths are in looked-at pixels
_PAIR_S = 0.12  # what has changed in this time shows which bars grow
_GROWS = 3  # at least so much in that time, or it is no bar that fills up for one moment, but for instance the progress of a film
_THICK = 16
_SHORTEST = 3
_SAME = 40  # of 255: so much may a colour differ
_LATE_S = 0.1  # so much later than another one a picture may come
_STOPPED_S = 0.15  # not longer since, so it is full
_FROZEN_S = 0.3  # a busy PC shows the same picture for so long, without anything having stopped
_GONE = 2  # looks without it, before a bar counts as gone
_NEARLY = 0.8  # of its full length
_SLOW = 0.4  # of the usual speed: what grows slower than that is no bar for one moment, but for instance the progress of the game
_LONGEST_S = 6.0  # what runs empty more slowly is for instance the time for a whole level
_LEAST = 24  # shorter than that, or done sooner, nobody could tell the moment by it
_SOONEST_S = 0.6
_WIDE = 0.8  # of the picture: so long is a bar that begins at the very edge of it. What is shorter there comes into view or leaves it
_SETTLED = 3  # moments, and then the other ways are not looked for any more
_UNSETTLED_S = 12.0  # ... unless nothing came for so long

# --- rings
_SMALLEST, _LARGEST = 8, 0.5  # radius, the larger one as a share of the picture's shorter side
_CLOSES = 8  # at least so much smaller in a second
_LEAST_CLOSED = 8  # by so much, or it was none
_LINE = 4  # so far the points of a ring may be from its middle line
_RAYS = 48  # ways from the centre in which it is looked at
_MOST = 0.7  # of these it must be seen, as something may be in front of it
_ROUND_S = 0.2  # so long it is watched before it counts
_CIRCLES_S = 0.03  # not in every picture, as it takes the longest
_BESIDE = 6  # so far from a line its surroundings begin
_TRIES = 300  # circles through three points taken at random
_POINTS = 20000  # of the picture at most, for that

Box = tuple[int, int, int, int]  # left, top, right, bottom

# How the picture is turned, so that a bar that goes this way goes to the right
_WAYS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "right": lambda p: p, "left": lambda p: p[:, ::-1], "down": lambda p: p.swapaxes(0, 1), "up": lambda p: p[::-1].swapaxes(0, 1),
}


@dataclass(eq=False)  # each is itself: two may be at the same place for a moment, and their colours cannot be compared with ==
class Bar:
    """`length` is how much of it is done: how long it is, or how much of it has gone if it runs empty."""

    row: int
    left: int
    colour: np.ndarray
    seen: list[tuple[float, float]]  # when how much of it was done
    of: Bars
    base: float = 0.0  # its length at first, if it runs empty
    at: float = 0.0
    length: float = 0.0
    first: float = 0.0  # the length at which it was found
    began: float = 0.0
    speed: float = 0.0
    missing: int = 0
    full_at: float = 0.0
    beside: list[tuple[int, int]] = field(default_factory=list)  # what else of its colour was there last: from, to
    asked: Any = None  # for the player

    def __post_init__(self) -> None:
        self.at, self.length = self.seen[-1]
        self.first, self.looks, self.came = self.length, self.colour, self.left
        self._fit()

    def grows(self, now: float, length: float) -> None:
        self.at = now
        if length > self.length:
            self.length = length
            self.seen.append((now, length))
            self._fit()

    def _fit(self) -> None:
        """It grows evenly, so all pictures together tell its speed, also if single ones came late."""
        at, length = np.array(self.seen).T
        middle = at.mean()
        self.speed = float(((at - middle) * length).sum() / ((at - middle) ** 2).sum())
        self.began = float(middle - length.mean() / self.speed)

    def due(self, now: float) -> float:
        return self.speed * (now - self.began)

    def share(self, now: float) -> float | None:
        """How much of it is done by now, 1 = the moment has come. None as long as nothing tells how long such a bar becomes."""
        whole = self.of.whole(self)
        return self.due(now) / whole if whole else None

    @property
    def box(self) -> Box:
        """Where it is in the picture as it was, from one end to the other."""
        start, end, (rows, columns) = self.left, self.left + int(self.base or self.length), self.of.size
        if self.of.way in ("left", "up"):
            start, end = columns - end, columns - start
        return (start, self.row, end, self.row) if self.of.way in ("left", "right") else (self.row, start, self.row, end)

    @property
    def parts(self) -> list[Box]:
        """Where it was seen to change shortly before its end."""
        return [self.box]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Where a row of it is True: from, to."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


class Bars:
    """Thin bars that go one way. In the picture turned by it, their left end stays where it is, and the right one moves to the right,
    or to the left if they run empty. `follow` returns those that are done, each with the time of it."""

    def __init__(self, way: str, empties: bool) -> None:
        self.way, self.empties = way, empties
        self.size = (0, 0)
        self.all: list[Bar] = []
        self._colours: deque[np.ndarray] = deque(maxlen=8)  # of the last ones that became full
        self._speeds: deque[float] = deque(maxlen=8)
        self._rows: deque[tuple[int, float]] = deque(maxlen=8)  # of those that were bars for a moment, and their length at first
        self._lengths: deque[float] = deque(maxlen=5)  # at which the last ones were gone, or the share of their length at first
        self._maybe: dict[tuple[int, int], tuple[float, int, int]] = {}  # row and left end: when, how long, and how long before

    @property
    def bars(self) -> list[Bar]:
        """Those that are growing now."""
        return [bar for bar in self.all if not self._odd(bar) and not self._passes(bar)]

    def _passes(self, bar: Bar) -> bool:
        """Whether it is something that comes into the picture or leaves it."""
        return bar.came <= _SHORTEST and max(bar.base, bar.length, self.whole(bar)) < _WIDE * self.size[1]

    def _odd(self, bar: Bar) -> bool:
        """Whether it looks or grows unlike the others. Scenery that goes by can be much like a bar, but it has not their colour."""
        # The faster ones, as slow ones may have come first
        usual = np.percentile(self._speeds, 75) if len(self._speeds) > 2 else max([*self._speeds, *(b.speed for b in self.all)], default=0.0)
        return bar.speed < _SLOW * usual or len(self._colours) > 1 and not self._usual(bar.looks)

    def _usual(self, colour: np.ndarray) -> bool:
        return sum((np.abs(c - colour) < _SAME).all() for c in self._colours) * 3 >= len(self._colours)

    @property
    def _full(self) -> float:
        return float(np.median(self._lengths)) if self._lengths else float(self.empties)

    def whole(self, bar: Bar) -> float:
        return self._full * (bar.base or 1)

    def follow(self, now: float, picture: np.ndarray, *, frozen: bool) -> list[Bar]:
        picture, full, rows = _WAYS[self.way](picture), [], {}
        self.size = picture.shape[:2]
        for bar in self.all:
            key = bar.row, bar.colour.tobytes()
            if key not in rows:
                line = picture[bar.row].astype(np.int16)
                rows[key] = [run for run in _runs((np.abs(line - bar.colour) < _SAME).all(axis=1)) if run[1] - run[0] >= _SHORTEST]
        for bar in sorted(self.all, key=lambda b: -b.length):
            whole = self.whole(bar)
            ends = bar.began + whole / bar.speed if whole else 0.0
            there, due = rows[bar.row, bar.colour.tobytes()], bar.due(now)
            # Pictures may come late. A bar may also jump to another place when a second one comes, but its length goes on
            late = _LATE_S * bar.speed
            done = {run: bar.base - (run[1] - run[0]) if self.empties else run[1] - run[0] for run in there}
            near = [r for r in there if abs(r[0] - bar.left) <= 2 and bar.length - 3 <= done[r] <= due + late + 3]
            if not near:
                unsure = (now - bar.at) * bar.speed / 4  # the longer it was not seen
                near = [r for r in there if max(bar.length, due - late) - 2 <= done[r] <= due + late / 2 + 3 + unsure
                        and not any(abs(r[0] - b[0]) <= 2 and abs(r[1] - b[1]) <= 2 for b in bar.beside)]
                if not near and not frozen and whole and due < 0.9 * whole and self._turned(bar, picture[bar.row], now):
                    continue
            if near:
                best = min(near, key=lambda r: abs(done[r] - due))
                there.remove(best)
                bar.beside = list(there)
                if frozen:
                    continue
                bar.missing, bar.left = 0, best[0]
                bar.grows(now, done[best])
                if now - bar.seen[-1][0] < max(_STOPPED_S, 4 / bar.speed):
                    continue
                bar.full_at, length = bar.seen[-1][0], bar.length  # it stays there, but does not grow any more
            else:
                if not bar.missing:
                    bar.full_at = now
                bar.missing += 1
                # The last bit of what runs empty is too short to be seen, and its end is known anyway
                if now < ends if self.empties and bar.length >= _NEARLY * whole else bar.missing < _GONE and not (ends and now >= ends):
                    continue
                if self.empties and bar.length >= _NEARLY * whole:
                    bar.full_at = ends
                length = (bar.length + bar.due(bar.full_at)) / 2  # it became full at some time between the two pictures
                if ends:
                    bar.full_at = min(bar.full_at, max(ends, bar.at))
            if self._counts(bar, max(_LEAST, 1.3 * bar.first)):
                self._lengths.append(length / (bar.base or 1))
                if length >= _NEARLY * self.whole(bar):  # or it was taken away before its time
                    self._rows.append((bar.row, bar.base))
                    full.append(bar)
        return full

    def _counts(self, bar: Bar, least: float) -> bool:
        """It is over. Whether it was one of those that tell the moments of the game."""
        odd = self._odd(bar)
        self.all.remove(bar)
        if bar.length < least or bar.full_at - bar.began < _SOONEST_S or self._passes(bar):
            return False  # something that only came into view
        self._speeds.append(bar.speed)
        self._colours.append(bar.looks)
        return not odd

    def _turned(self, bar: Bar, line: np.ndarray, now: float) -> bool:
        """Whether it goes on in another colour, as many do shortly before the end."""
        colour = line[bar.left + 1].astype(np.int16)
        other = np.flatnonzero((np.abs(line[bar.left + 1 :].astype(np.int16) - colour) >= _SAME).any(axis=1))
        length = 1 + int(other[0]) if len(other) else 0
        done = bar.base - length if self.empties else length
        if length < _SHORTEST or done < bar.length or abs(done - bar.due(now)) > _LATE_S * bar.speed / 2 + 3:
            return False
        bar.colour, bar.missing = colour, 0
        bar.grows(now, done)
        return True

    def find(self, now: float, picture: np.ndarray, then: float, before: np.ndarray, new: np.ndarray) -> list[Bar]:
        """Those that were not known yet. `new` is where the two pictures differ."""
        picture, before, new = (_WAYS[self.way](x) for x in (picture, before, new))
        found = []
        # What has become shorter was longer before
        for (row, left), (length, grown, colour) in _growing(*((before, picture) if self.empties else (picture, before)), new).items():
            is_, was_ = (length - grown, length) if self.empties else (length, length - grown)
            if any(abs(bar.row - row) <= _THICK and abs(bar.due(now) - (bar.base - is_ if self.empties else is_)) < 6 + 0.08 * self.whole(bar) for bar in self.all):
                continue
            was = next((v for k, v in self._maybe.items() if abs(k[0] - row) <= 2 and abs(k[1] - left) <= 2), None)
            # Several before had its place and colour. Then it is a bar at first sight, and needs not be watched for a while
            bases = [base for r, base in self._rows if abs(r - row) <= 2]
            base = max([*bases, was_]) if self.empties else 0
            done, did = (base - is_, base - was_) if self.empties else (is_, was_)
            if len(bases) > 1 and self._usual(colour) and grown >= 1 and did >= 2 * (not self.empties) and done < _NEARLY * self._full * (base or 1):
                found.append(Bar(row, left, colour, [(then, did), (now, done)], self, base))
            elif was is None:
                self._maybe[row, left] = now, is_, was_
            elif now - was[0] >= _PAIR_S:
                # It grows as fast as before, and began only now: it was not there all the time
                speed, lately = abs(is_ - was[1]) / (now - was[0]), grown / (now - then)
                steady = 0.6 * lately < speed < 1.8 * lately
                if steady and self.empties and _LEAST <= was[2] < _LONGEST_S * speed:
                    found.append(Bar(row, left, colour, [(was[0], was[2] - was[1]), (now, was[2] - is_)], self, was[2]))
                elif steady and not self.empties and is_ < 6 * _PAIR_S * speed:
                    found.append(Bar(row, left, colour, [(was[0], was[1]), (now, is_)], self))
                self._maybe = {k: v for k, v in self._maybe.items() if abs(k[0] - row) > _THICK}
        self._maybe = {k: v for k, v in self._maybe.items() if now - v[0] < 4 * _PAIR_S}
        return found


def _growing(picture: np.ndarray, before: np.ndarray, new: np.ndarray) -> dict[tuple[int, int], tuple[int, int, np.ndarray]]:
    """Each thin bar that is longer than before: its row and left end, and its length, how much of it is new, and its colour."""
    flat = new.ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1  # nothing counts as new at the borders, so each stretch has both its ends
    starts, stops = edges[::2], edges[1::2] - 1
    long = stops - starts + 1 >= _GROWS
    (rows, first), last = np.divmod(starts[long], new.shape[1]), stops[long] % new.shape[1]

    def same(one: np.ndarray, other: np.ndarray) -> np.ndarray:
        return (np.abs(one.astype(np.int16) - other) < _SAME).all(axis=1)

    # The new stretch goes on from what was there, in the same colour, and ends there
    old = picture[rows, first - 2].astype(np.int16)
    good = (same(before[rows, first - 2], old) & same(picture[rows, first], old) & same(picture[rows, (first + last) // 2], old)
            & same(picture[rows, last - 1], old) & ~same(picture[rows, last + 2], old))
    ends: dict[int, list[tuple[int, int]]] = {}
    for row, start, end in zip(rows[good].tolist(), first[good].tolist(), last[good].tolist()):
        ends.setdefault(end, []).append((row, start))
    found = []
    for end, stretches in ends.items():
        at = np.array([row for row, _ in stretches])
        for group in np.split(np.arange(len(at)), np.flatnonzero(np.diff(at) > 1) + 1):
            if len(group) > _THICK:
                continue  # the edge of something that moves
            row, start = stretches[int(group[len(group) // 2])]
            colour = picture[row, end - 1].astype(np.int16)
            left = _left_end(picture[row], colour, end - 1)
            if left >= start - 1 or abs(left - _left_end(before[row], colour, start - 1)) > 1:
                continue  # its other end does not stay where it is
            across = picture[max(0, row - _THICK) : row + _THICK + 1, start - 2].astype(np.int16)
            thick = next(to - from_ for from_, to in _runs((np.abs(across - colour) < _SAME).all(axis=1)) if from_ <= min(row, _THICK) < to)
            if thick <= _THICK:  # or it is the background, where something thin has gone by
                found.append((int(np.abs(picture[row, end + 2] - colour).sum()), row, left, end + 1 - left, end + 1 - start, colour))
    best: list[list[tuple[int, int, int, int, int, np.ndarray]]] = []  # for each bar its longest row, and the clearest of those about as long
    # Its upper and lower edge are often paler, and shorter if it is round, or a little longer if it shines
    for one in sorted(found, key=lambda f: (-f[3], -f[0])):
        clear, row, left, length, *_ = one
        of = next((b for b in best if abs(row - b[0][1]) <= _THICK and left < b[0][2] + b[0][3] and b[0][2] < left + length), None)
        if of is None:
            best.append([one, one])
        elif clear > of[1][0] and length >= 0.85 * of[0][3] - 2:
            of[1] = one
    return {(row, left): (length, grown, colour) for _, (_, row, left, length, grown, colour) in best}


def _left_end(line: np.ndarray, colour: np.ndarray, at: int) -> int:
    other = np.flatnonzero((np.abs(line[:at].astype(np.int16) - colour) >= _SAME).any(axis=1))
    return int(other[-1]) + 1 if len(other) else 0


class Ring(Bar):
    """`row` and `left` are its centre, `base` is its radius at first, and `length` how much of that has gone."""

    target: float = 0.0  # the radius of what it closes around, if that is seen

    @property
    def box(self) -> Box:
        far = int(self.base)
        return self.left - far, self.row - far, self.left + far, self.row + far

    @property
    def parts(self) -> list[Box]:
        """Not what is in it: that may be just what the game is about."""
        inner = self.base - self.length
        found = []
        for way in np.arange(_RAYS) * (2 * np.pi / _RAYS):
            (top, bottom), (left, right) = (sorted(at + r * to for r in (inner, inner + self.speed / 2)) for at, to in ((self.row, np.sin(way)), (self.left, np.cos(way))))
            found.append((int(left), int(top), int(right), int(bottom)))
        return found


class Rings(Bars):
    """Rings that become smaller around a place that stays. The moment is when they meet what they close around, or are gone."""

    # shortcut: a ring or disc that fills up like the hand of a clock goes round is not seen. Unroll it around its centre, and it is a bar

    def __init__(self) -> None:
        super().__init__("ring", True)
        self._watched: list[list[tuple[float, ...]]] = []  # when, centre, radius, and how thick the line is
        self._looked = 0.0
        self._closed: deque[Bar] = deque(maxlen=4)
        self._met = 0  # how many closed around something that was seen. Then it tells the end of the others as well

    def _passes(self, bar: Bar) -> bool:
        return False

    def _odd(self, bar: Bar) -> bool:
        return False  # nothing else closes evenly around a place, and in many games their colours change

    def whole(self, bar: Bar) -> float:
        ends = bar.target or (float(np.median(self._lengths)) if self._lengths else 0.0)
        return bar.base - ends if ends else 0.0

    def follow(self, now: float, picture: np.ndarray, *, frozen: bool) -> list[Bar]:
        full = []
        self.size = picture.shape[:2]
        for ring in list(self.all):
            whole = self.whole(ring)
            ends = ring.began + whole / ring.speed if whole else 0.0
            meets = ends and (ring.target or self._met > 1)
            if meets and whole - _LINE < ring.due(now) and now < ends and not ring.missing:
                continue  # so near to what it closes around that the two lines cannot be told apart. Its speed is known by now
            if frozen and not (meets and now >= ends):
                continue
            radius = self._radius(ring, picture, ring.base - ring.due(now))
            if radius is not None and not (meets and now >= ends):
                ring.missing = 0
                ring.grows(now, max(ring.base - radius, ring.length if ring.base - radius < ring.length + 0.5 else 0.0))
                if now - ring.seen[-1][0] < max(_STOPPED_S, 4 / ring.speed):
                    continue
                ring.full_at = ring.seen[-1][0]  # it stays there, but does not close any more
            else:
                if not ring.missing:
                    ring.full_at = now
                ring.missing += 1
                if ring.missing < _GONE and not (ends and now >= ends):
                    continue
                if ends:
                    ring.full_at = ends if meets else min(ring.full_at, max(ends, ring.seen[-1][0]))
            length = min(ring.due(ring.full_at), whole or ring.base)
            if self._counts(ring, _LEAST_CLOSED):
                self._lengths.append(ring.base - length)
                self._met += bool(ring.target)
                if length >= _NEARLY * self.whole(ring):  # or it was only lost from sight, and will be found again
                    self._closed.append(ring)
                    full.append(ring)
        return full

    @staticmethod
    def _around(picture: np.ndarray, row: float, column: float, radii: np.ndarray) -> np.ndarray:
        """The colours at these distances from the centre: for each of them, those in all ways. Outside of the picture it is its edge."""
        way = np.arange(_RAYS) * (2 * np.pi / _RAYS)
        rows = np.clip(np.rint(row + radii[:, None] * np.sin(way)).astype(int), 0, picture.shape[0] - 1)
        columns = np.clip(np.rint(column + radii[:, None] * np.cos(way)).astype(int), 0, picture.shape[1] - 1)
        return picture[rows, columns].astype(np.int16)

    def _radius(self, ring: Bar, picture: np.ndarray, due: float) -> float | None:
        """Where a line goes round now, None if there is none near `due`. Its colour does not matter, as many fade in."""
        late = 2 + int(_LATE_S * ring.speed)
        radii = np.arange(max(1, int(due) - 2 - late // 2), max(int(due) + late, int(ring.base - ring.length)) + 3)  # it may have stopped
        if not len(radii):
            return None
        seen = self._around(picture, ring.row, ring.left, np.arange(radii[0] - _BESIDE, radii[-1] + _BESIDE + 1))
        here = seen[_BESIDE:-_BESIDE]
        line = np.minimum(np.abs(here - seen[: -2 * _BESIDE]).max(axis=2), np.abs(here - seen[2 * _BESIDE :]).max(axis=2))
        # The gap between it and what it closes around is a thin line as well, but more like its surroundings than like the ring
        line = np.where(1.25 * np.abs(here - ring.colour).max(axis=2) < line, line, 0)
        clear = np.where((line >= _SAME) & (line >= line.max(axis=0) / 2), line, 0)
        ways = clear.any(axis=0)
        if ways.mean() < _MOST:
            return None
        at = (radii[:, None] * clear).sum(axis=0)[ways] / clear.sum(axis=0)[ways]
        radius = float(np.median(at))
        if (np.abs(at - radius) <= 2).sum() < _MOST * _RAYS:
            return None
        ring.colour = np.median(here[line.argmax(axis=0), np.arange(_RAYS)][ways], axis=0).astype(np.int16)  # many become clearer
        return radius

    def find(self, now: float, picture: np.ndarray, then: float, before: np.ndarray, new: np.ndarray) -> list[Bar]:
        found = []
        if now - self._looked < _CIRCLES_S:
            return found
        self._looked = now
        for row, column, radius, line, colour in self._circles(now, picture, new):
            of = next((w for w in self._watched if abs(w[-1][1] - row) <= 2 and abs(w[-1][2] - column) <= 2 and abs(w[-1][3] - radius) <= 12), None)
            if of is None:
                self._watched.append(of := [])
            of.append((now, row, column, radius, line))
            at, radii = np.array([w[0] for w in of]), np.array([w[3] for w in of])
            if at[-1] - at[0] < _ROUND_S or len(of) < 4:
                continue
            speed, start = np.polyfit(at - at[0], radii, 1)
            if speed > -_CLOSES or np.abs(radii - start - speed * (at - at[0])).max() > 1.5:
                del of[0]
                continue
            self._watched.remove(of)
            row, column, line = (float(np.median([w[n] for w in of])) for n in (1, 2, 4))
            base = float(max(start, radii[0]))
            ring = Ring(round(row), round(column), colour, [(t, base - r) for t, r in zip(at.tolist(), radii.tolist())], self, base)
            ring.target = self._target(picture, row, column, radius, line)
            found.append(ring)
        self._watched = [w for w in self._watched if now - w[-1][0] < 2 * _PAIR_S]
        return found

    def _target(self, picture: np.ndarray, row: float, column: float, radius: float, line: float) -> float:
        """How large it is when it meets the disc or ring in the middle, 0 if there is none."""
        radii = np.arange(3, int(radius) - _LINE)
        if len(radii) < _LINE:
            return 0.0
        seen = self._around(picture, row, column, radii)
        # All around, something of about one colour ends at once. A thin line may be a little off the circle, so three radii are looked at
        three = np.stack([seen[n : n + len(radii) - 3] for n in range(3)])
        edge = np.abs(three - seen[3:]).max(axis=3)
        best = np.take_along_axis(three, edge.argmax(axis=0)[None, :, :, None], axis=0)[0]
        colour = np.median(best, axis=1).astype(np.int16)
        share = ((np.abs(best - colour[:, None]) < 2 * _SAME).all(axis=2) & (edge.max(axis=0) >= _SAME)).mean(axis=1)
        if share.max() < _MOST:
            return 0.0
        at = int(np.flatnonzero(share >= _MOST)[-1])
        at = max(range(max(0, at - 2), at + 1), key=lambda n: share[n])
        of = (np.abs(seen[: at + 3] - colour[at]) < 2 * _SAME).all(axis=2)[::-1]
        ways = of.any(axis=0)
        end = of.argmax(axis=0)
        last = radii[at + 2] - end  # the outermost one of its colour in each way
        thick = [int(np.flatnonzero(~np.append(of[e:, w], False))[0]) for w, e in enumerate(end.tolist()) if ways[w]]
        thick = float(np.median(thick))
        # Some games let the outer edges meet, others the middle of the lines, so it is taken to be between the two
        return float(np.median(last[ways])) + 0.5 - ((min(thick, line) + line) / 4 if thick <= _LINE else line / 4)

    def _circles(self, now: float, picture: np.ndarray, new: np.ndarray) -> list[tuple[float, float, float, float, np.ndarray]]:
        """Each thin circle of one colour that was not there before: centre, radius, how thick its line is, and its colour."""
        rows, columns = np.nonzero(new)
        for ring in [*self.all, *(r for r in self._closed if now - r.full_at < r.full_at - r.began)]:  # these are known
            away = np.hypot(rows - ring.row, columns - ring.left)
            far = ring.base - (ring.length if ring.full_at else ring.due(now - 2 * _PAIR_S)) + _LINE
            kept = (away > far) | (not ring.full_at) & (away < ring.base - ring.due(now) - _LINE)
            rows, columns = rows[kept], columns[kept]
        if len(rows) > _POINTS:
            rows, columns = (x[:: len(x) // _POINTS + 1] for x in (rows, columns))
        # Of what has changed only thin lines are of interest: what is beside them, on both sides, looks different
        here = picture[rows, columns].astype(np.int16)

        def other(down: int, right: int) -> np.ndarray:
            there = picture[np.clip(rows + down, 0, picture.shape[0] - 1), np.clip(columns + right, 0, picture.shape[1] - 1)]
            return (np.abs(here - there) >= _SAME).any(axis=1)

        thin = other(-_BESIDE, 0) & other(_BESIDE, 0) | other(0, -_BESIDE) & other(0, _BESIDE)
        y, x, found = rows[thin].astype(float), columns[thin].astype(float), []
        while len(found) < 3 and (circle := _circle(y, x, _LARGEST * min(picture.shape[:2]))):
            off = np.abs(np.hypot(y - circle[0], x - circle[1]) - circle[2])
            found.append((*circle, np.median(here[thin][off <= 2], axis=0).astype(np.int16)))
            here, thin = here[thin][off > _LINE], slice(None)
            y, x = y[off > _LINE], x[off > _LINE]
        return found


def _circle(y: np.ndarray, x: np.ndarray, largest: float) -> tuple[float, float, float, float] | None:
    """Centre, radius and thickness of the circle on which the most of these points are, if it goes nearly all the way round."""
    if len(y) < 3 * _SMALLEST:
        return None
    (y1, y2, y3), (x1, x2, x3) = (v[np.random.default_rng(0).integers(len(y), size=(3, _TRIES))] for v in (y, x))
    a, b, c = y1**2 + x1**2, y2**2 + x2**2, y3**2 + x3**2
    twice = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    some = np.abs(twice) > 1
    column = (a * (y2 - y3) + b * (y3 - y1) + c * (y1 - y2))[some] / twice[some]
    row = (a * (x3 - x2) + b * (x1 - x3) + c * (x2 - x1))[some] / twice[some]
    radius = np.hypot(y1[some] - row, x1[some] - column)
    fits = (radius >= _SMALLEST) & (radius <= largest)
    if not fits.any():
        return None
    row, column, radius = row[fits], column[fits], radius[fits]
    few = slice(None, None, len(y) // 500 + 1)
    off = np.abs(np.hypot(y[few] - row[:, None], x[few] - column[:, None]) - radius[:, None])
    # A line has nothing beside it, while in a crowd of points some are at any distance
    best = int((2 * (off <= 1.5).sum(axis=1) - (off <= 6).sum(axis=1)).argmax())
    row, column, radius = row[best], column[best], radius[best]
    for _ in range(3):
        on = np.abs(np.hypot(y - row, x - column) - radius) <= 2.5
        if on.sum() < 3 * _SMALLEST:
            return None
        down, right = y[on] - row, x[on] - column
        (p, q, rest), *_ = np.linalg.lstsq(np.stack([2 * down, 2 * right, np.ones_like(down)], axis=1), down**2 + right**2, rcond=None)
        row, column, radius = row + p, column + q, float(np.sqrt(max(0.0, rest + p**2 + q**2)))
    off = np.hypot(y - row, x - column) - radius
    on = np.abs(off) <= 2.5
    ways = np.bincount(((np.arctan2(y[on] - row, x[on] - column) / (2 * np.pi) + 1) * 24).astype(int) % 24, minlength=24)
    if (ways > 0).mean() < _MOST or 2 * on.sum() < (np.abs(off) <= 6).sum():
        return None
    return float(row), float(column), radius, float(off[on].std()) * 12**0.5


def _touch(one: Box, other: Box) -> bool:
    return all(one[n] <= other[n + 2] + _THICK and other[n] <= one[n + 2] + _THICK for n in (0, 1))


def _goes_back(bar: Bar, done: Bar) -> bool:
    """Whether it is only what was just done, on its way back. It may have changed its place, but is then as long as it was."""
    if bar.of is done.of or not bar.began < 2 * done.full_at - done.began:
        return False
    along = {bar.of.way, done.of.way} in ({"left", "right"}, {"up", "down"}, {bar.of.way})
    return _touch(bar.box, done.box) or along and bar.of.empties != done.of.empties and abs(
        bar.due(done.full_at) - (bar.base and bar.base - done.length)) < 3 + 0.15 * done.length


class Countdowns:
    """`look` returns what has just come to its end, each with the time of it. `bars` are those that are still under way."""

    def __init__(self) -> None:
        self._finders = [Bars(way, empties) for empties in (False, True) for way in _WAYS] + [Rings()]
        self._only: list[Bars] = []  # the one that tells the moments of this game, once it is known
        self._told: Counter[Bars] = Counter()
        self._last = 0.0  # when anything was under way
        self._done: deque[Bar] = deque(maxlen=4)  # the last ones
        self._before: deque[tuple[float, np.ndarray]] = deque()

    @property
    def bars(self) -> list[Bar]:
        return [bar for finder in self._only or self._finders for bar in finder.bars]

    def look(self, now: float, picture: np.ndarray) -> list[Bar]:
        frozen = bool(self._before) and np.array_equal(picture, self._before[-1][1])
        still = frozen and now - self._before[-1][0] < _FROZEN_S
        full = [bar for finder in self._only or self._finders for bar in finder.follow(now, picture, frozen=still)]
        if not frozen:
            self._before.append((now, picture))
            while len(self._before) > 1 and now - self._before[1][0] >= _PAIR_S:
                self._before.popleft()
            if _PAIR_S <= now - self._before[0][0] < 3 * _PAIR_S:
                self._find(now, picture, *self._before[0])
        self._done.extend(full)
        self._told.update(bar.of for bar in full)
        if self.bars:
            self._last = now
        elif self._only and now - self._last > _UNSETTLED_S:
            self._only, self._told = [], Counter()
        if not self._only and self._told:
            (finder, times), = self._told.most_common(1)
            if times >= _SETTLED and 3 * times >= 2 * self._told.total():
                self._only = [finder]
                for other in self._finders:
                    if other is not finder:
                        other.all.clear()  # nobody follows them any more
        return full

    def _find(self, now: float, picture: np.ndarray, then: float, before: np.ndarray) -> None:
        new = np.zeros(picture.shape[:2], bool)
        for c in range(3):
            new |= np.maximum(picture[..., c], before[..., c]) - np.minimum(picture[..., c], before[..., c]) > _SAME
        new[:, :_SHORTEST] = new[:, -_SHORTEST:] = new[:_SHORTEST] = new[-_SHORTEST:] = False
        # Where the rest of a bar is seen too, that one runs empty while the bar fills up. Of such two the one counts that did so before,
        # or else the bar itself, as round ends make the rest longer.
        # And what has just filled up often goes back again: that is no new one either
        for finder in sorted(self._only or self._finders, key=lambda f: -self._told[f]):
            for bar in finder.find(now, picture, then, before, new):
                if isinstance(bar, Ring):  # nothing else looks like that, but parts of it look like bars
                    for other in self._finders[:-1]:
                        other.all = [b for b in other.all if not _touch(b.box, bar.box)]
                    finder.all.append(bar)
                    continue
                if any(_goes_back(bar, done) for done in self._done):
                    continue
                twins = [other for other in self._all() if other.of is not finder and _touch(bar.box, other.box)]
                if all(other.of.empties and not finder.empties and self._told[other.of] <= self._told[finder] for other in twins):
                    for other in twins:
                        other.of.all.remove(other)
                        bar.asked = bar.asked or other.asked
                    finder.all.append(bar)

    def _all(self) -> list[Bar]:
        return [bar for finder in self._finders for bar in finder.all]
