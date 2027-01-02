"""Finds what counts down to a moment on the screen: bars that fill up or run empty, in any direction.

Nothing is known beforehand of how they look. `Bars` finds those that go one way, by comparing two pictures. `Countdowns` looks for
all ways at once until one of them has told a few moments, and then only for that one.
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
            if not near and not frozen and whole and due < 0.9 * whole and self._turned(bar, picture[bar.row], now):
                continue
            near = near or [r for r in there if max(bar.length, due - late) - 2 <= done[r] <= due + late / 2 + 3]
            if near:
                best = min(near, key=lambda r: abs(done[r] - due))
                there.remove(best)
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
            odd = self._odd(bar)
            self.all.remove(bar)
            if bar.length < max(_LEAST, 1.3 * bar.first) or bar.full_at - bar.began < _SOONEST_S or self._passes(bar):
                continue  # something that only came into view
            self._speeds.append(bar.speed)
            self._colours.append(bar.looks)
            if odd:
                continue
            self._lengths.append(length / (bar.base or 1))
            if length >= _NEARLY * self.whole(bar):  # or it was taken away before its time
                self._rows.append((bar.row, bar.base))
                full.append(bar)
        return full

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
                if steady and self.empties and was[2] < _LONGEST_S * speed:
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
    best: dict[tuple[int, int], tuple[int, int, np.ndarray]] = {}
    # Its upper and lower edge are often paler, and shorter if it is round
    for _, row, left, length, grown, colour in sorted(found, key=lambda f: (-(f[3] // 3), -f[0])):
        if not any(abs(row - r) <= _THICK and left < x + long and x < left + length for (r, x), (long, *_) in best.items()):
            best[row, left] = length, grown, colour
    return best


def _left_end(line: np.ndarray, colour: np.ndarray, at: int) -> int:
    other = np.flatnonzero((np.abs(line[:at].astype(np.int16) - colour) >= _SAME).any(axis=1))
    return int(other[-1]) + 1 if len(other) else 0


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
        self._finders = [Bars(way, empties) for empties in (False, True) for way in _WAYS]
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
        return full

    def _find(self, now: float, picture: np.ndarray, then: float, before: np.ndarray) -> None:
        new = np.zeros(picture.shape[:2], bool)
        for c in range(3):
            new |= np.maximum(picture[..., c], before[..., c]) - np.minimum(picture[..., c], before[..., c]) > _SAME
        new[:, :_SHORTEST] = new[:, -_SHORTEST:] = new[:_SHORTEST] = new[-_SHORTEST:] = False
        # Where the rest of a bar is seen too, that one runs empty while the bar fills up. Of such two the one counts that did so before.
        # And what has just filled up often goes back again: that is no new one either
        for finder in sorted(self._only or self._finders, key=lambda f: -self._told[f]):
            for bar in finder.find(now, picture, then, before, new):
                twin = any(other.of is not finder and _touch(bar.box, other.box) for other in self._all())
                if not twin and not any(_goes_back(bar, done) for done in self._done):
                    finder.all.append(bar)

    def _all(self) -> list[Bar]:
        return [bar for finder in self._finders for bar in finder.all]
