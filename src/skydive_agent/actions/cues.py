"""Plays games in which something counts down to each moment that counts, and which key is right depends on what happens then.

A model sees what happens, but answers a second or more too late. So the moments are found here, from the bars and rings alone:
`Countdowns` tells when one is done. What happens then is recognised by `Kinds`, which compares it with what happened at earlier moments. The model is
asked during each bar what it leads up to, for what is not surely recognised, and afterwards for what is still to be learned.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .countdowns import _FROZEN_S, Box, Countdowns
from .rhythm import MAX_PLAY_S

IDLE_S = 20.0  # no bar for this long: the game is over
_START_S = 40.0  # ... or has not begun
_STEP = 2  # every so many pixels of the window are looked at for what counts down
_SHARP = 1920  # so wide are the pictures for the model at most
NOBODY_KNOWS = "?"

# --- what happens. Times are seconds from the moment
_BEFORE = ((-0.5, -0.35), (-0.33, -0.18), (-0.14, -0.02))
_AFTER = ((-0.005, 0.06), (0.06, 0.11), (0.11, 0.16), (0.16, 0.22), (0.22, 0.3))
_SPANS = _BEFORE + _AFTER
# What is compared: how each span differs from earlier ones. What only stands there, or is different in every level, says nothing
_PAIRS = ((1, 0), (2, 1), (2, 0), *((after, before) for after in range(3, len(_SPANS)) for before in (2, 0)))
_ACROSS = 80  # places across the picture at which it is compared
_WIDE = 960  # pixels across are enough to see edges
_EVERY_S = 0.035  # so often at most a picture is worked out for it
_MIXED = (1, 4)  # times each place is mixed with those around it: small things are lost by it, and the same thing is never at quite the same place
_ANYWAY = np.array(([6.0] * 3 + [2.0] * 4) * len(_MIXED), np.float32) ** 2  # every place changes by so much anyway: 3 colours, edges in 4 directions
_CLEARLY = 3.0  # times more than usual
_ENOUGH = 4.0  # one place alone may not decide more than this
_USUAL_OF = 120  # quiet times, each 0.1 s apart
_BESIDE = 12  # what changes often at one place may do so this many places beside it: what goes on in a picture mostly moves sideways
_OTHERS = 2.0  # what also changes at the moments of other kinds counts so much more than what changes anyway

# --- which key. How much alike: 1 is just like the known ones, 0 and less like none of them
_SURE = (0.5, 0.3)  # so much alike, and so much more than any other: pressed at once
_RATHER = (-0.5, 0.4)  # ... and this after a closer look. What was never seen before is mostly at -0.9
_LOOKS_S = 0.15  # so long after the moment it is looked at more closely before a key is pressed that is not sure
_PATIENCE = 0.76  # of the time a bar takes: so long after the moment the later answer is waited for
_NEW = -0.65  # less alike than that it is none of the known ones
_SAID = 0.2  # how much more alike a kind is taken to be because the model names it
_OFTEN = 2  # times a key was needed: then the picture alone tells it
_LATE = 0.8  # of the time a bar takes: what is pressed later than that after the moment would count for nothing, or for something else
MAX_QUESTIONS = 150  # in one game. About 50 moments with 5 keys took up to 100 before the last ones came
_ASK_AT = (0.3, 0.45)  # of the time a bar takes: then the model is asked what is about to happen, as its answer takes a second or more
_AROUND = (-0.3, -0.03, 0.25)  # the pictures from which the model tells what has happened


@dataclass
class Asked:
    """What the model says is about to happen when a bar is full."""

    times: int = 0
    told: list[Callable[[], str | None]] = field(default_factory=list)  # the later one saw more
    told_new: Callable[[], str | None] = lambda: None  # which one of those that were never needed yet


def _pooled(x: np.ndarray, size: int) -> np.ndarray:
    rows, columns = x.shape[0] // size, x.shape[1] // size
    lines = np.add.reduce(x[: rows * size, : columns * size].reshape(rows, size, -1), axis=1, dtype=np.int32)
    return np.add.reduce(lines.reshape(rows, columns, size), axis=2).astype(np.float32) / size**2


def places(picture: np.ndarray) -> np.ndarray:
    """What the picture shows at each of some places: the colour, and how strong the edges are in 4 directions, which tells thin things too."""
    thin = -(-picture.shape[1] // _WIDE)
    picture = picture[::thin, ::thin]
    size = max(1, round(picture.shape[1] / _ACROSS))
    grey = picture[..., 1].astype(np.int16)
    here, right, below, across = grey[:-1, :-1], grey[:-1, 1:], grey[1:, :-1], grey[1:, 1:]
    edges = (np.abs(one - other) for one, other in ((here, right), (here, below), (here, across), (right, below)))
    shown = np.stack([*(_pooled(picture[:-1, :-1, c], size) for c in range(3)), *(_pooled(edge, size) for edge in edges)], axis=2)
    both = []
    for times in range(1, max(_MIXED) + 1):
        for axis in (0, 1):
            shown = (np.roll(shown, 1, axis) + 2 * shown + np.roll(shown, -1, axis)) / 4
        if times in _MIXED:
            both.append(shown)
    return np.concatenate(both, axis=2)


def _around(x: np.ndarray) -> np.ndarray:
    """The mean of the places beside each place."""
    rows = np.pad(x, ((1, 1), (_BESIDE + 1, _BESIDE), (0, 0)), mode="edge")
    rows = (rows[:-2] + rows[1:-1] + rows[2:]) / 3
    sums = np.cumsum(rows, axis=1, dtype=np.float64)
    return ((sums[:, 2 * _BESIDE + 1 :] - sums[:, : -2 * _BESIDE - 1]) / (2 * _BESIDE + 1)).astype(np.float32)


Changes = dict[tuple[int, int], np.ndarray]


class Kinds:
    """Remembers what changed at earlier moments, and tells which of them a new one is like.

    Every place has its say alone, so what else goes on at the same time does not hide what it looks for. Only those places count that
    changed clearly more than they usually do. What also changes at the moments of other kinds counts as usual.
    """

    def __init__(self) -> None:
        self._usual: dict[tuple[int, int], list] = {}  # how often it was seen, and the mean of its squares
        self._seen: dict[str, dict[tuple[int, int], list]] = {}  # of each kind: how often, the sum, and the sum of the squares
        self._times: dict[str, int] = {}
        self._bars: set[tuple[float, ...]] = set()

    def bar(self, box: Box, rows: int, columns: int) -> None:
        """Here was a bar in a picture of this size. What changes there says nothing: a second bar comes along with whatever happens then."""
        self._bars.add(tuple(round(at / size, 2) for at, size in zip(box, (columns, rows, columns, rows))))

    def _free(self, rows: int, columns: int) -> np.ndarray:
        """The places where no bar was."""
        free = np.ones((rows, columns, 1), bool)
        edge = max(_MIXED) // 2  # so far it is mixed with the places around it. Further around it may be what the game is about
        for left, top, right, bottom in self._bars:
            free[max(0, int(top * rows) - edge) : int(bottom * rows) + edge + 1, max(0, int(left * columns) - edge) : int(right * columns) + edge + 1] = False
        return free

    def quiet(self, changes: Changes) -> None:
        """This changed while nothing happened."""
        for pair, change in changes.items():
            had = self._usual.setdefault(pair, [0, np.zeros_like(change)])
            had[0] = min(had[0] + 1, _USUAL_OF)
            had[1] += (change**2 - had[1]) / had[0]

    def learn(self, key: str, changes: Changes) -> None:
        self._times[key] = self.times(key) + 1
        for pair, change in changes.items():
            had = self._seen.setdefault(key, {}).setdefault(pair, [0, 0.0, 0.0])
            had[:] = had[0] + 1, had[1] + change, had[2] + change**2

    def times(self, key: str) -> int:
        return self._times.get(key, 0)

    @property
    def known(self) -> bool:
        return bool(self._seen)

    def like(self, changes: Changes) -> list[tuple[float, str]]:
        """How much alike it is to each known kind, the most alike first: 1 is just like it, 0 and less is not like it."""
        if not any(after >= len(_BEFORE) for after, _ in changes):
            return []  # nothing yet from after the moment
        found = {key: np.zeros((2, len(_MIXED))) for key in self._seen}
        free = self._free(*next(iter(changes.values())).shape[:2])
        for pair, change in changes.items():
            quiet = self._usual.get(pair) or self._usual.get((len(_BEFORE) + 1, pair[1]))  # the later spans are like the second one
            usual = (np.maximum(quiet[1], _around(quiet[1])) if quiet else 0.0) + _ANYWAY
            known = {key: seen[pair] for key, seen in self._seen.items() if pair in seen}
            for key, (times, total, _) in known.items():
                others = [had for other, had in known.items() if other != key]
                spread = usual + sum(had[2] for had in others) * (_OTHERS / (sum(had[0] for had in others) + 1))
                then = total / times
                # How much likelier it is that this is such a moment again than that it is a quiet one
                most = then**2 / (2 * spread)
                clear = (most * times > _CLEARLY**2 / 2) & free
                fits = np.where(clear, then * change / spread - most, 0)
                most = np.where(clear, most, 0)
                for n in range(len(_MIXED)):
                    best = np.minimum(most[..., 7 * n : 7 * n + 7].sum(axis=2), _ENOUGH)
                    found[key][:, n] += np.clip(fits[..., 7 * n : 7 * n + 7].sum(axis=2), -_ENOUGH, best).sum(), best.sum()
        alike = {key: fits[most > _ENOUGH] / most[most > _ENOUGH] for key, (fits, most) in found.items()}
        return sorted(((float(each.mean()), key) for key, each in alike.items() if len(each)), reverse=True)


@dataclass
class Moment:
    at: float
    took: float  # how long its bar took to fill up
    asked: Asked
    after: Callable[[], str | None] | None = None
    like: list[tuple[float, str]] = field(default_factory=list)
    compared: float = 0.0  # when
    changes: Changes = field(default_factory=dict)  # all of them, once it is over
    pressed: str | None = None
    done: bool = False


# Asks the model about one picture, which of these keys is about to fit, or about three, which one has just fitted. What it returns
# tells the key once it is known, and until then None
Ask = Callable[[list[np.ndarray], list[str]], Callable[[], "str | None"]]


class Player:
    """`look` returns what the window shows now (rows, columns, 3 colours). It may be written over by the next call."""

    def __init__(self, keys: list[str], look: Callable[[], np.ndarray], press: Callable[[str], None], ask: Ask, alive: Callable[[], bool]) -> None:
        self._keys, self._look, self._press, self._ask, self._alive = keys, look, press, ask, alive
        self._bars, self._kinds = Countdowns(), Kinds()
        self._places: deque[tuple[float, np.ndarray]] = deque()
        self._shown: deque[tuple[float, np.ndarray]] = deque()  # some whole pictures, for the questions
        self._picture: np.ndarray | None = None
        self._moments: list[Moment] = []
        self._questions = 0
        self._unsure: set[str] = set()  # those that were not recognised when they came last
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
            raise RuntimeError("no bar that fills up or runs empty and no closing ring was seen: this works only where one shows when each moment comes")

    def see(self, now: float, shown: np.ndarray) -> None:
        picture = shown[::_STEP, ::_STEP].copy()
        # On a busy PC the same picture is there again, and says nothing about this moment. After a while it does: nothing moves
        new = self._picture is None or not np.array_equal(picture, self._picture)
        if new and (not self._places or now - self._places[-1][0] >= _EVERY_S):
            self._places.append((now, places(picture)))
            thin = -(-shown.shape[1] // _SHARP)
            self._shown.append((now, shown[::thin, ::thin].copy()))
        elif not new and now - self._places[-1][0] >= _FROZEN_S:
            self._places.append((now, self._places[-1][1]))
        self._picture = picture
        for kept in (self._places, self._shown):
            while len(kept) > 1 and now - kept[1][0] > 1.2:
                kept.popleft()
        for bar in self._bars.look(now, picture):
            self._moments.append(Moment(bar.full_at, bar.full_at - bar.began, bar.asked or Asked()))
            self._last_at = bar.full_at
            for box in bar.parts:
                self._kinds.bar(box, *picture.shape[:2])
        self._ask_early(now)
        self._learn_usual(now)
        for moment in self._moments:
            self._step(moment, now)
        self._moments = [m for m in self._moments if not m.done]

    def _changes(self, at: float) -> Changes:
        """What a moment has changed, as far as it was seen yet."""
        spans = []
        for start, end in _SPANS:
            there = [shown for seen, shown in self._places if at + start <= seen <= at + end]
            spans.append(np.mean(there, axis=0) if there else None)
        return {(one, other): spans[one] - spans[other] for one, other in _PAIRS if spans[one] is not None and spans[other] is not None}

    def _learn_usual(self, now: float) -> None:
        # Only while a game is going on, and not around a moment, which shows before it and some time later
        bars = self._bars.bars
        if now - self._quiet_at < 0.1 or not self._last_at or now - self._last_at < 0.5 or not bars and now - self._last_at > 3:
            return
        if any((bar.share(now) or 1.0) > 0.65 or bar.missing for bar in bars):
            return
        self._kinds.quiet(self._changes(now - _AFTER[1][1]))
        self._quiet_at = now

    def _question(self, pictures: list[np.ndarray], keys: list[str]) -> Callable[[], str | None] | None:
        if self._questions >= MAX_QUESTIONS:
            return None
        self._questions += 1
        return self._ask(pictures, keys)

    def _never_needed(self) -> list[str]:
        return [key for key in self._keys if not self._kinds.times(key)]

    def _ask_early(self, now: float) -> None:
        if len(self._keys) == 1 or all(self._kinds.times(key) >= _OFTEN for key in self._keys) and not self._unsure:
            return
        for bar in self._bars.bars:
            bar.asked = asked = bar.asked or Asked()
            share = bar.share(now)
            if asked.times == len(_ASK_AT) or share is not None and share < _ASK_AT[asked.times]:
                continue
            asked.times = asked.times + 1 if share is not None else len(_ASK_AT)  # how long the first one takes is not known yet
            if (answer := self._question([self._shown[-1][1]], self._keys)) is not None:
                asked.told.append(answer)
            new = self._never_needed()
            if asked.times == len(_ASK_AT) and 1 < len(new) < len(self._keys):
                asked.told_new = self._question([self._shown[-1][1]], new) or asked.told_new

    def _step(self, moment: Moment, now: float) -> None:
        since = now - moment.at
        if len(self._keys) == 1:  # there is nothing to tell apart: only the time counts
            self._hit(moment, self._keys[0], "the only key")
            moment.done = True
            return
        if moment.after is None and self._places[-1][0] > moment.compared and since <= _AFTER[-1][1] + 0.1:
            moment.compared = self._places[-1][0]
            moment.like = self._kinds.like(self._changes(moment.at)) or moment.like
        if moment.pressed is None and since / moment.took <= _LATE:
            self._decide(moment, since)
        if moment.after is None:
            if since < _AFTER[-1][1]:
                return
            moment.changes = self._changes(moment.at)
            (alike, key), (other, _) = [*moment.like, (-1.0, ""), (-1.0, "")][:2]
            if alike >= _SURE[0] and alike - other >= _SURE[1] and self._kinds.times(key) >= _OFTEN:
                self._learn(moment, key)
                return
            moment.after = self._question([min(self._shown, key=lambda p: abs(p[0] - moment.at - at))[1] for at in _AROUND], self._keys)
            if moment.after is None:
                moment.done = True
            return
        answer = moment.after()
        if answer is None:
            moment.done = since > 15.0
        elif answer == NOBODY_KNOWS:
            moment.done = True
        else:
            if moment.pressed is None and since / moment.took <= _LATE:
                self._hit(moment, answer, "told after")
            self._learn(moment, answer)

    def _decide(self, moment: Moment, since: float) -> None:
        (alike, key), (other, _) = [*moment.like, (-1.0, ""), (-1.0, "")][:2]
        # With only one known kind, nothing tells what belongs to it and what happens at every moment
        told_apart = len(moment.like) > 1
        if told_apart and alike >= _SURE[0] and alike - other >= _SURE[1]:
            self._hit(moment, key, f"like {alike:.2f}")
        elif since < _LOOKS_S:
            return
        elif told_apart and alike >= _RATHER[0] and alike - other >= _RATHER[1]:
            self._hit(moment, key, f"rather like {alike:.2f}")
        else:
            told = [answer() for answer in moment.asked.told]
            late = since >= _PATIENCE * moment.took
            if not late and (told and told[-1] is None or self._kinds.known and not moment.like) or since < _AFTER[-2][1] and not told:
                return
            said = next((answer for answer in reversed(told) if answer in self._keys), "")
            new = self._never_needed()
            if told_apart and alike < _NEW and new and said not in new:
                # Not even what the model says is like it. Then it is the one that the model says when it may only choose from the new ones
                other = moment.asked.told_new() if len(new) > 1 else said
                if other is None and not late:
                    return
                # Nobody knows: new things mostly come in the order in which a game, and so the command, lists them
                said = other if other in self._keys else said or new[0]
            best, closest = max(((alike + _SAID * (key == said), key) for alike, key in moment.like), default=(0.0, ""))
            if said and (not moment.like or self._kinds.times(said) < (_OFTEN if alike < _NEW else 1)):
                self._hit(moment, said, f"told before, and like nothing known ({key} {alike:.2f})")
            elif moment.like:
                self._hit(moment, closest, f"most like {best:.2f}, told {said}")

    def _hit(self, moment: Moment, key: str, why: str) -> None:
        self._press(key)
        moment.pressed = key
        self.presses += 1
        self.log.append((moment.at, key, why))

    def _learn(self, moment: Moment, key: str) -> None:
        recognised = moment.like and moment.like[0][1] == key and moment.like[0][0] >= _RATHER[0]
        (self._unsure.discard if recognised else self._unsure.add)(key)
        self._kinds.learn(key, moment.changes)
        if moment.pressed != key:
            self.log.append((moment.at, None, f"it was {key}"))
        moment.done = True
