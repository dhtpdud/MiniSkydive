"""Plays games in which a bar fills up before each moment that counts, and which key is right depends on what happens then.

A model sees what happens, but answers a second or more too late. So the moments are found here, from the bars alone: `Bars` tells
when one is full. What happens then is recognised by `Kinds`, which compares it with what happened at earlier moments. The model is
asked during each bar what it leads up to, for what is not surely recognised, and afterwards for what is still to be learned.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .rhythm import MAX_PLAY_S

IDLE_S = 20.0  # no bar for this long: the game is over
_START_S = 40.0  # ... or has not begun
_STEP = 2  # every so many pixels of the window are looked at for bars
_SHARP = 1920  # so wide are the pictures for the model at most
NOBODY_KNOWS = "?"

# --- bars. Lengths are in looked-at pixels
_PAIR_S = 0.12  # what has changed in this time shows which bars grow
_GROWS = 3  # at least so much in that time, or it is no bar that fills up for one moment, but for instance the progress of a film
_THICK = 8
_SHORTEST = 3
_SAME = 40  # of 255: so much may a colour differ
_LATE_S = 0.1  # so much later than another one a picture may come
_STOPPED_S = 0.15  # not longer since, so it is full
_FROZEN_S = 0.3  # a busy PC shows the same picture for so long, without anything having stopped
_GONE = 2  # looks without it, before a bar counts as gone
_NEARLY = 0.8  # of its full length
_SLOW = 0.4  # of the usual speed: what grows slower than that is no bar for one moment, but for instance the progress of the game

# --- what happens. Times are seconds from the moment
_BEFORE = (-0.4, -0.03)
_AFTER = (0.02, 0.11)
_ACROSS = 150  # places across the picture at which it is compared
_NOISE = 4.0  # of 255: what every place changes by anyway
_LIKE = 0.2  # how much alike it must be to a known kind ...
_CLEARER = 0.1  # ... and how much more than to any other
_RATHER_LIKE = 0.5  # so much alike is sure, and pressed at once
_VERY_LIKE = 0.7  # ... but so much while some keys have not been needed yet, as what is new can look a bit like something known
_KEEPS = 6  # of each kind, the last ones
_SURE = 2  # times that a kind was seen, before nobody is asked about it any more
MAX_QUESTIONS = 100  # in one game: one or two for each moment
_EARLY = 0.15  # of the time a bar takes: then the model is asked what is about to happen, as its answer takes a second or more
_LATE = 0.8  # of the same time: what is pressed later than that after the moment would count for nothing, or for something else
_WAITS = 0.55  # of the same time: so long the model may still answer, when it is not sure here. A late key is worth more than a wrong one
_AROUND = (-0.3, -0.03, 0.25)  # the pictures from which the model tells what has happened


@dataclass
class Bar:
    row: int
    left: int
    colour: np.ndarray
    seen: list[tuple[float, float]]  # when it was how long
    at: float
    length: float
    first: float  # the length at which it was found
    began: float = 0.0
    speed: float = 0.0
    missing: int = 0
    full_at: float = 0.0
    asked: bool = False

    def __post_init__(self) -> None:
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


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Where a row of it is True: from, to."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


class Bars:
    """Finds thin bars that grow to the right. `look` returns those that have just become full, each with the time of it."""

    # shortcut: bars that grow in another direction, and rings, are not seen. Turn the picture around for them when a game has such ones

    def __init__(self) -> None:
        self._all: list[Bar] = []
        self._colours: deque[np.ndarray] = deque(maxlen=8)  # of the last ones that became full
        self._speeds: deque[float] = deque(maxlen=8)
        self._rows: deque[int] = deque(maxlen=8)  # of those that were bars for a moment
        self._lengths: deque[float] = deque(maxlen=5)  # at which the last ones were gone
        self._before: deque[tuple[float, np.ndarray]] = deque()
        self._maybe: dict[tuple[int, int], tuple[float, int]] = {}  # row and left end: when, and how long

    @property
    def bars(self) -> list[Bar]:
        """Those that are growing now."""
        return [bar for bar in self._all if not self._odd(bar)]

    def _odd(self, bar: Bar) -> bool:
        """Whether it looks or grows unlike the others. Scenery that goes by can be much like a bar, but it has not their colour."""
        # The faster ones, as slow ones may have come first
        usual = np.percentile(self._speeds, 75) if len(self._speeds) > 2 else max([*self._speeds, *(b.speed for b in self._all)], default=0.0)
        return bar.speed < _SLOW * usual or len(self._colours) > 1 and not self._usual(bar.colour)

    def _usual(self, colour: np.ndarray) -> bool:
        return sum((np.abs(c - colour) < _SAME).all() for c in self._colours) * 3 >= len(self._colours)

    def _known(self, row: int, colour: np.ndarray, length: float) -> bool:
        """Whether several before had its place and colour. Then it is a bar at first sight, and needs not be watched for a while."""
        return sum(abs(r - row) <= 2 for r in self._rows) > 1 and self._usual(colour) and length < _NEARLY * self.full

    @property
    def full(self) -> float:
        return float(np.median(self._lengths)) if self._lengths else 0.0

    def look(self, now: float, picture: np.ndarray) -> list[Bar]:
        if self._before and np.array_equal(picture, self._before[-1][1]):
            return self._follow(now, picture, frozen=now - self._before[-1][0] < _FROZEN_S)
        full = self._follow(now, picture)
        self._before.append((now, picture))
        while len(self._before) > 1 and now - self._before[1][0] >= _PAIR_S:
            self._before.popleft()
        if _PAIR_S <= now - self._before[0][0] < 3 * _PAIR_S:
            self._find(now, picture, *self._before[0])
        return full

    def _follow(self, now: float, picture: np.ndarray, *, frozen: bool = False) -> list[Bar]:
        full, rows = [], {}
        for bar in self._all:
            key = bar.row, bar.colour.tobytes()
            if key not in rows:
                line = picture[bar.row].astype(np.int16)
                rows[key] = [run for run in _runs((np.abs(line - bar.colour) < _SAME).all(axis=1)) if run[1] - run[0] >= _SHORTEST]
        for bar in sorted(self._all, key=lambda b: -b.length):
            ends = bar.began + self.full / bar.speed if self._lengths else 0.0
            there, due = rows[bar.row, bar.colour.tobytes()], bar.due(now)
            # Pictures may come late. A bar may also jump to another place when a second one comes, but its length goes on
            late = _LATE_S * bar.speed
            near = [r for r in there if abs(r[0] - bar.left) <= 2 and bar.length - 3 <= r[1] - r[0] <= due + late + 3]
            near = near or [r for r in there if max(bar.length, due - late) - 2 <= r[1] - r[0] <= due + late / 2 + 3]
            if near:
                best = min(near, key=lambda r: abs(r[1] - r[0] - due))
                there.remove(best)
                if frozen:
                    continue
                bar.missing, bar.left = 0, best[0]
                bar.grows(now, best[1] - best[0])
                if now - bar.seen[-1][0] < max(_STOPPED_S, 4 / bar.speed):
                    continue
                bar.full_at, length = bar.seen[-1][0], bar.length  # it stays there, but does not grow any more
            else:
                if not bar.missing:
                    bar.full_at = now
                bar.missing += 1
                if bar.missing < _GONE and not (ends and now >= ends):
                    continue
                length = (bar.length + bar.due(bar.full_at)) / 2  # it became full at some time between the two pictures
                if ends and bar.at < ends:
                    bar.full_at = min(bar.full_at, ends)
            odd = self._odd(bar)
            self._all.remove(bar)
            if bar.length < 1.3 * bar.first:
                continue  # something that only came into view
            self._speeds.append(bar.speed)
            self._colours.append(bar.colour)
            if odd:
                continue
            self._lengths.append(length)
            if length >= _NEARLY * self.full:  # or it was taken away before its time
                self._rows.append(bar.row)
                full.append(bar)
        return full

    def _find(self, now: float, picture: np.ndarray, then: float, before: np.ndarray) -> None:
        for (row, left), (length, grown, colour) in self._growing(picture, before).items():
            if any(abs(bar.row - row) <= _THICK and abs(bar.due(now) - length) < 6 + 0.08 * self.full for bar in self._all):
                continue
            was = next((v for k, v in self._maybe.items() if abs(k[0] - row) <= 2 and abs(k[1] - left) <= 2), None)
            if length - grown >= 2 and self._known(row, colour, length):
                self._all.append(Bar(row, left, colour, [(then, length - grown), (now, length)], now, length, length))
            elif was is None:
                self._maybe[row, left] = now, length
            elif now - was[0] >= _PAIR_S:
                # It grows as fast as before, and began only now: it was not there all the time
                speed, lately = (length - was[1]) / (now - was[0]), grown / (now - then)
                if 0.6 * lately < speed < 1.8 * lately and length < 6 * _PAIR_S * speed:
                    self._all.append(Bar(row, left, colour, [was, (now, length)], now, length, length))
                self._maybe = {k: v for k, v in self._maybe.items() if abs(k[0] - row) > _THICK}
        self._maybe = {k: v for k, v in self._maybe.items() if now - v[0] < 4 * _PAIR_S}

    def _growing(self, picture: np.ndarray, before: np.ndarray) -> dict[tuple[int, int], tuple[int, int, np.ndarray]]:
        """Each thin bar that is longer than before: its row and left end, and its length, how much of it is new, and its colour."""
        new = np.zeros(picture.shape[:2], bool)
        for c in range(3):
            new |= np.maximum(picture[..., c], before[..., c]) - np.minimum(picture[..., c], before[..., c]) > _SAME
        new[:, :_SHORTEST] = new[:, -2:] = False
        x = np.arange(new.shape[1], dtype=np.int32)
        since = np.maximum.accumulate(np.where(new, 0, x), axis=1)  # the last place to the left that is as before
        rows, last = np.nonzero(new[:, :-1] & ~new[:, 1:] & (x[:-1] - since[:, :-1] >= _GROWS))
        first = since[rows, last] + 1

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
                around = picture[[max(0, at[group[0]] - 2), min(len(picture) - 1, at[group[-1]] + 2)], end - 1].astype(np.int16)
                if (np.abs(around - colour) < _SAME).all(axis=1).any():
                    continue  # the background, where something thin has gone by
                left = self._left_end(picture[row], colour, end - 1)
                if left < start - 1 and abs(left - self._left_end(before[row], colour, start - 1)) <= 1:  # its other end stays where it is
                    found.append((int(np.abs(picture[row, end + 2] - colour).sum()), row, left, end + 1 - left, end + 1 - start, colour))
        best: dict[tuple[int, int], tuple[int, int, np.ndarray]] = {}
        for _, row, left, length, grown, colour in sorted(found, key=lambda f: -f[0]):  # its upper and lower edge are often paler
            if not any(abs(row - r) <= _THICK and abs(left - x) <= 3 for r, x in best):
                best[row, left] = length, grown, colour
        return best

    @staticmethod
    def _left_end(line: np.ndarray, colour: np.ndarray, at: int) -> int:
        other = np.flatnonzero((np.abs(line[:at].astype(np.int16) - colour) >= _SAME).any(axis=1))
        return int(other[-1]) + 1 if len(other) else 0


def _blur(x: np.ndarray, times: int) -> np.ndarray:
    for _ in range(times):
        for axis in (-3, -2):
            x = (np.roll(x, 1, axis) + 2 * x + np.roll(x, -1, axis)) / 4
    return x


class Kinds:
    """Remembers what changed at earlier moments. Places that change all the time count little, those that do so at the moments much."""

    def __init__(self) -> None:
        self._seen: list[tuple[str, np.ndarray]] = []
        self._noise: deque[np.ndarray] = deque(maxlen=120)

    def quiet(self, change: np.ndarray) -> None:
        """This changed while nothing happened."""
        self._noise.append(change ** 2)

    def learn(self, key: str, change: np.ndarray) -> None:
        same = [n for n, (k, _) in enumerate(self._seen) if k == key]
        if len(same) >= _KEEPS:
            del self._seen[same[0]]
        self._seen.append((key, change))

    def times(self, key: str) -> int:
        return sum(k == key for k, _ in self._seen)

    def like(self, change: np.ndarray) -> list[tuple[float, str]]:
        """How much alike it is to each known kind, the most alike first."""
        if not self._seen:
            return []
        noise = np.sqrt(np.mean(self._noise, axis=0)) if self._noise else 0.0
        z = np.clip(np.stack([c for _, c in self._seen] + [change]) / (noise + _NOISE), -8, 8)
        where = _blur((z ** 2).sum(axis=3, keepdims=True), 3).mean(axis=0)
        z = (z * np.sqrt(np.clip(where / (np.median(where) + 1e-6) - 1.3, 0, None))).reshape(len(z), -1)
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-6
        known = {}
        for key in {k for k, _ in self._seen}:
            mean = z[[i for i, (k, _) in enumerate(self._seen) if k == key]].mean(axis=0)
            known[key] = float(z[-1] @ mean / (np.linalg.norm(mean) + 1e-6))
        return sorted(((alike, key) for key, alike in known.items()), reverse=True)


@dataclass
class Moment:
    at: float
    took: float  # how long its bar took to fill up
    early: Callable[[], str | None] | None = None
    crowded: bool = False  # another one came just before, and the model may have meant that one
    after: Callable[[], str | None] | None = None
    change: np.ndarray | None = None
    guess: str | None = None
    alike: float = 0.0
    pressed: str | None = None
    done: bool = False


# Asks the model about one picture, what is about to happen, or about three, what has happened in them. What it returns tells the key
# once it is known, and until then None
Ask = Callable[[list[np.ndarray]], Callable[[], "str | None"]]


class Player:
    """`look` returns what the window shows now (rows, columns, 3 colours). It may be written over by the next call."""

    def __init__(self, keys: list[str], look: Callable[[], np.ndarray], press: Callable[[str], None], ask: Ask, alive: Callable[[], bool]) -> None:
        self._keys, self._look, self._press, self._ask, self._alive = keys, look, press, ask, alive
        self._bars, self._kinds = Bars(), Kinds()
        self._small: deque[tuple[float, np.ndarray]] = deque()
        self._shown: deque[tuple[float, np.ndarray]] = deque()  # some whole pictures, for the questions
        self._picture: np.ndarray | None = None
        self._moments: list[Moment] = []
        self._early: list[tuple[Bar, Callable[[], str | None]]] = []
        self._questions = 0
        self._quiet_at = 0.0
        self._last_at = 0.0  # when the last moment was
        self.presses = 0
        self.log: list[tuple[float, str | None, str]] = []  # the moment, what was pressed, and why

    def play(self) -> None:
        begun = time.time()
        last, any_bar = begun + _START_S - IDLE_S, False
        while self._alive() and time.time() - begun < MAX_PLAY_S and time.time() - last < IDLE_S:
            now = time.time()
            self.see(now, self._look())
            if self._bars.bars:
                last, any_bar = now, True
            time.sleep(max(0.001, 0.012 - (time.time() - now)))
        if self._alive() and not any_bar:
            raise RuntimeError("no bar that fills up was seen: this works only where one shows when each moment comes")

    def see(self, now: float, shown: np.ndarray) -> None:
        picture = shown[::_STEP, ::_STEP].copy()
        # On a busy PC the same picture is there again, and says nothing about this moment
        if self._picture is None or not np.array_equal(picture, self._picture):
            self._picture = picture
            pool = max(1, round(picture.shape[1] / _ACROSS))
            rows, columns = picture.shape[0] // pool, picture.shape[1] // pool
            part = picture[: rows * pool, : columns * pool]
            self._small.append((now, part.reshape(rows, pool, columns, pool, 3).mean(axis=(1, 3), dtype=np.float32)))
            if not self._shown or now - self._shown[-1][0] > 0.04:
                thin = -(-shown.shape[1] // _SHARP)
                self._shown.append((now, shown[::thin, ::thin].copy()))
        for kept in (self._small, self._shown):
            while len(kept) > 1 and now - kept[1][0] > 1.0:
                kept.popleft()
        for bar in self._bars.look(now, picture):
            early = next((answer for b, answer in self._early if b is bar), None)
            self._early = [e for e in self._early if e[0] is not bar]
            self._moments.append(Moment(bar.full_at, bar.full_at - bar.began, early, crowded=bar.began < self._last_at))
            self._last_at = bar.full_at
        self._ask_early(now)
        self._learn_noise(now)
        for moment in self._moments:
            self._step(moment, now)
        self._moments = [m for m in self._moments if not m.done]

    def _change(self, at: float, now: float) -> np.ndarray | None:
        """What a moment has changed. None as long as no picture shows it."""
        before = [(t, p) for t, p in self._small if t <= at + _BEFORE[1]]
        after = [(t, p) for t, p in self._small if t >= at + _AFTER[0]]
        if not after and now - at > _FROZEN_S:  # nothing moves there
            after = [self._small[-1]]
        if not before or not after:
            return None
        before = [p for t, p in before if t >= at + _BEFORE[0]] or [before[-1][1]]
        after = [p for t, p in after if t <= at + _AFTER[1] + 0.02] or [after[0][1]]
        return np.mean(after, axis=0) - np.mean(before, axis=0)

    def _learn_noise(self, now: float) -> None:
        at = now - _AFTER[1]
        # Only while a game is going on, and not around a moment, which shows some time later
        if now - self._quiet_at < 0.1 or not self._bars.full or not self._bars.bars:
            return
        if any(b.due(now) > 0.7 * self._bars.full or b.missing for b in self._bars.bars) or any(at - m.at < 0.3 for m in self._moments):
            return
        if (change := self._change(at, now)) is not None:
            self._kinds.quiet(change)
            self._quiet_at = now

    def _question(self, pictures: list[np.ndarray]) -> Callable[[], str | None] | None:
        if self._questions >= MAX_QUESTIONS:
            return None
        self._questions += 1
        return self._ask(pictures)

    def _unknown(self) -> bool:
        """Whether something may still come that nobody has seen yet. Once nobody can be asked any more, what is known has to do."""
        return self._questions < MAX_QUESTIONS and any(not self._kinds.times(key) for key in self._keys)

    def _ask_early(self, now: float) -> None:
        bars = self._bars.bars
        if len(bars) != 1 or bars[0].asked:  # of two, nobody could tell which one is meant
            return
        bar = bars[0]
        if not self._bars.full or bar.due(now) >= _EARLY * self._bars.full:
            bar.asked = True
            if (answer := self._question([self._shown[-1][1]])) is not None:
                self._early.append((bar, answer))

    def _step(self, moment: Moment, now: float) -> None:
        since = now - moment.at
        if since < _AFTER[1]:
            return
        if moment.change is None:
            moment.change = self._change(moment.at, now)
            if moment.change is not None:
                self._compare(moment)
        early = moment.early() if moment.early else None
        if moment.pressed is None:
            self._decide(moment, early, since / moment.took)
        if moment.change is None:
            moment.done = since > moment.took
            return
        if moment.after is None:
            if since < _AROUND[-1] or self._shown[-1][0] < moment.at + _AROUND[-1] / 2 and since < _AROUND[-1] + _FROZEN_S:
                return
            sure = moment.alike >= _RATHER_LIKE and moment.guess and self._kinds.times(moment.guess) >= _SURE and not self._unknown()
            if moment.guess is not None and (moment.guess == early or sure and early not in self._keys):
                self._kinds.learn(moment.guess, moment.change)
                moment.done = True
                return
            moment.after = self._question([min(self._shown, key=lambda p: abs(p[0] - moment.at - at))[1] for at in _AROUND])
            if moment.after is None:
                moment.done = True
            return
        answer = moment.after()
        if answer is None:
            moment.done = now - moment.at > 15.0
            return
        if answer != NOBODY_KNOWS:
            self._kinds.learn(answer, moment.change)
            if moment.pressed is None and now - moment.at < _LATE * moment.took:
                self._hit(moment, answer, "told after")
        if moment.pressed is None:
            self.log.append((moment.at, None, f"not pressed: {answer}"))
        moment.done = True

    def _compare(self, moment: Moment) -> None:
        assert moment.change is not None
        (moment.alike, key), (other, _) = [*self._kinds.like(moment.change), (0.0, ""), (0.0, "")][:2]
        if moment.alike >= _LIKE and moment.alike - other >= _CLEARER:
            moment.guess = key

    def _decide(self, moment: Moment, told: str | None, late: float) -> None:
        """`told`: what the model said before. `late`: since the moment, as a part of the time that its bar took."""
        if late > _LATE:
            return
        perhaps, sure = (_RATHER_LIKE, _VERY_LIKE) if self._unknown() else (_LIKE, _RATHER_LIKE)
        if moment.guess and moment.alike >= sure:
            self._hit(moment, moment.guess, f"like {moment.alike:.2f}")
        elif told in self._keys and not moment.crowded:
            self._hit(moment, told, f"told before, looks like {moment.guess} {moment.alike:.2f}")
        elif moment.guess and moment.alike >= perhaps and (late > _WAITS or moment.early is None or told):
            self._hit(moment, moment.guess, f"perhaps like {moment.alike:.2f}")
        elif told in self._keys and late > _WAITS:
            self._hit(moment, told, "told before, if that one was meant")

    def _hit(self, moment: Moment, key: str, why: str) -> None:
        self._press(key)
        moment.pressed = key
        self.presses += 1
        self.log.append((moment.at, key, why))
