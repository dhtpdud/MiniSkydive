"""Plays shell games: one of several objects that look alike is shown to be the right one, they change places far faster
than a model could answer, and then the right one must be clicked.

It needs no word about the game and only looks at the screen. `Finder` waits until one object of a row has left its place
and holds still, which shows that it is the right one, and learns the row from that. `Row` then watches the places:
two that are empty at the same time are changing with each other. So it does not matter who passes in front of whom.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .rhythm import MAX_PLAY_S

Box = tuple[int, int, int, int]  # left, top, right, bottom

WIDTH = 800  # about as many columns of the window are looked at
_DIFFERS = 40  # of 255: another thing, not only another light on it
_HOLDS_S = 0.2  # an object that is being shown stays so long. Between two changes of places it is on its way
_STILL_S = 0.3  # and so long nothing moves once the objects can be picked, or longer in a slow game
_ANSWERS_S = 0.8  # the game does something with a click within this time, or it is clicked again
_CLICKS = 3
_NEXT_ROUND_S = 12.0  # no new round for this long: the game is over, once the window has also been still for `_QUIET_S`
_QUIET_S = 5.0
IDLE_S = 40.0  # or whatever else still moves in the window
_CELL = 4  # pixels: changes are put together in steps of this


def differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    apart = (np.maximum(a, b) - np.minimum(a, b)) > _DIFFERS
    return apart[..., 0] | apart[..., 1] | apart[..., 2]


class Row:
    """Objects in a row that look alike, one of them the right one. `see` takes the picture of `box`."""

    def __init__(self, picture: np.ndarray, places: list[int], width: int, rows: tuple[int, int], right: int) -> None:
        """`picture`: with every object in its place. `places`: their left edges. `right`: which of them is the right one."""
        self.places, self.width, self.right = places, width, right
        self.box: Box = (places[0], rows[0], places[-1] + width, rows[1])
        row = picture[rows[0]:rows[1]]
        between = [(a + b + width) // 2 for a, b in zip(places, places[1:])]
        table = [row[:, between[min(i, len(between) - 1)]][:, None] for i in range(len(places))]
        # From a neighbour: what was under the right one can have left something of itself in the picture
        looks = [row[:, x:x + width] for x in places]
        looks[right] = looks[right - 1 if right else 1]
        self.shape = differs(looks[right], table[right - 1 if right else 1])  # the object without the table around it
        self._full = [look[self.shape] for look in looks]
        self._empty = [np.broadcast_to(bare, (*self.shape.shape, 3))[self.shape] for bare in table]
        self.changes = 0
        self.over = False  # nothing more to follow: the right one has been shown again, or it is not known any more which it is
        self.seen_at: float | None = None  # when all of them were last to be seen
        self._covered = False  # what was shown is hidden again
        self._pair: set[int] | None = None
        self._pair_at = 0.0
        self._took = self._pause = 0.0  # the longest change of places, and the longest rest between two
        self._rest: list[np.ndarray] | None = None
        self._rest_at = 0.0
        self._alone_at: float | None = None  # since when only the right one is out of its place

    @property
    def busy(self) -> bool:
        return bool(self.changes or self._pair)

    def shown_in(self, picture: np.ndarray) -> bool:
        """Whether the right one, and no other, has left its place."""
        if self.shape.mean() < 0.1:
            return False  # not an object, only a piece of the table
        looks = self._looks(picture[self.box[1]:self.box[3], self.box[0]:self.box[2]])
        return [i for i, look in enumerate(looks) if differs(look, self._empty[i]).mean() < 0.5] == [self.right]

    def _looks(self, picture: np.ndarray) -> list[np.ndarray]:
        lefts = [x - self.places[0] for x in self.places]
        return [picture[:, x:x + self.width][self.shape] for x in lefts]

    def spot(self) -> tuple[int, int]:
        """The middle of the right one."""
        ys, xs = np.nonzero(self.shape)
        return self.places[self.right] + int(np.median(xs)), self.box[1] + int(np.median(ys))

    def see(self, now: float, picture: np.ndarray) -> bool:
        """Whether it is time to pick."""
        here = self._looks(picture)
        bare = [1 - differs(look, table).mean() for look, table in zip(here, self._empty)]
        # One that passes in front hides an object, but never bares the table. Two next to each other hardly bare it while they cross
        empty = {i for i, share in enumerate(bare) if share > 0.1}
        if self._rest is None or max(differs(look, was).mean() for look, was in zip(here, self._rest)) > 0.03:
            if self.changes:
                self._pause = max(self._pause, now - self._rest_at)
            self._rest, self._rest_at = here, now
        if max(differs(look, was).mean() for look, was in zip(here, self._full)) < 0.3:
            self._covered, self.seen_at = True, now
        if not self._covered:
            return False
        self._alone_at = None if empty != {self.right} or bare[self.right] < 0.5 else self._alone_at or now
        # shortcut: only two change places at a time, tell the pairs apart by their ways once a game needs it
        self.over = (len(empty) > 2 or self._pair is not None and now - self._rest_at > 3 * _HOLDS_S
                     or self.changes > 0 and self._alone_at is not None and now - self._alone_at > _HOLDS_S)
        if self.over:
            return False
        # Under the mouse an object may light up and come up a little as soon as it can be picked. So one that rests is in its place too
        rests = now - self._rest_at > _STILL_S
        if self._pair and (len(empty) == 2 and empty != self._pair or all(bare[i] < (0.3 if rests else 0.05) for i in self._pair)):
            if self.right in self._pair:
                self.right = next(iter(self._pair - {self.right}))
            self.changes += 1
            self._took = max(self._took, now - self._pair_at)
            self._pair = None
        if len(empty) == 2 and self._pair is None and not rests:
            self._pair, self._pair_at = empty, now
        return (self.changes > 0 and self._pair is None and bare[self.right] < 0.3
                and now - self._rest_at > max(_STILL_S, 3 * self._pause or self._took, 0.6 * self._took))


class Finder:
    """Looks at the whole window until one object of a row is shown to be the right one."""

    def __init__(self) -> None:
        self.changed_at = float("-inf")
        self._held: np.ndarray | None = None

    def see(self, now: float, picture: np.ndarray) -> Row | None:
        if self._held is None or self._held.shape != picture.shape:
            self._held, self._before = picture.copy(), picture.copy()
            self._since = np.full(picture.shape[:2], now)
            self._look_at = self._told_at = now
            return None
        changed = differs(picture, self._held)
        if changed.any():
            self.changed_at = now
            steady = changed & (now - self._since > _HOLDS_S)
            self._before[steady] = self._held[steady]  # what was to be seen there before, unless it only passed
            self._held[changed] = picture[changed]
            self._since[changed] = now
        if now < self._look_at:
            return None
        self._look_at = now + 0.05
        age = now - self._since
        settled = age > _HOLDS_S / 2
        np.copyto(self._held, picture, where=settled[..., None])  # without what is left of something that faded out
        # Up to so long: one takes 0.3 s to come up. With more, a title that has just gone would be part of what is shown
        shown = (age > _HOLDS_S) & (age < 0.75) & (self._since > self._told_at)
        if not (shown & (age < 1.5 * _HOLDS_S)).any():
            return None  # nothing that has not been looked at already
        shown &= differs(self._held, self._before)
        for box in blobs(shown):
            left, top, right, bottom = box
            high = bottom - top
            if min(right - left, high) < WIDTH // 80 or right - left > picture.shape[1] / 3:
                continue  # three of them would not fit in
            if (age[max(0, top - high):bottom + high] <= _HOLDS_S).sum() > 0.02 * (right - left) * high:
                continue  # something is still on its way in this row
            place, there = np.s_[top:bottom, left:right], self._held.copy()
            there[place][shown[place]] = self._before[place][shown[place]]  # only here: a title may have covered the others
            row = find_row(there, box)
            if row is not None and row.shown_in(self._held):
                self._told_at = now
                return row
        return None


def blobs(mask: np.ndarray, solid: float = 0.0) -> list[Box]:
    """Where `mask` is set, piece by piece. `solid`: only pieces that fill so much of their box, so not what goes around something."""
    h, w = (n // _CELL for n in mask.shape)
    cells = mask[:h * _CELL, :w * _CELL].reshape(h, _CELL, w, _CELL).mean(axis=(1, 3)) > 0.25
    left = {(int(y), int(x)) for y, x in np.argwhere(cells)}
    boxes = []
    while left:
        todo = [left.pop()]
        piece = list(todo)
        while todo:
            y, x = todo.pop()
            near = {(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)} & left
            left -= near
            todo += near
            piece += near
        ys, xs = zip(*piece)
        x, y, to_x, to_y = min(xs), min(ys), max(xs) + 1, max(ys) + 1
        if len(piece) >= solid * (to_x - x) * (to_y - y):
            boxes.append((x * _CELL, y * _CELL, to_x * _CELL, to_y * _CELL))
    return boxes


def find_row(picture: np.ndarray, box: Box) -> Row | None:
    """The row that the object in `box` belongs to. `picture`: with that object in its place."""
    left, top, right, bottom = box
    row, width = picture[top:bottom:4], right - left  # every fourth line will do, and objects may soon change places
    one = row[:, left:right]
    unlike = np.array([differs(row[:, x:x + width], one).mean() for x in range(row.shape[1] - width + 1)])
    places: list[int] = []
    for x in np.argsort(unlike, kind="stable"):
        if unlike[x] > 0.2 * unlike.max():
            break
        if all(abs(int(x) - other) >= 0.8 * width for other in places):
            places.append(int(x))
    if len(places) < 3 or unlike.max() < 0.1:
        return None
    places.sort()
    return Row(picture, places, width, (top, bottom), min(range(len(places)), key=lambda i: abs(places[i] - left)))


def play_shells(
    look: Callable[[Box | None], np.ndarray],
    click: Callable[[tuple[int, int]], None],
    alive: Callable[[], bool],
) -> int:
    """Play every round until no more come or `alive` says stop. Returns how many were picked.

    `look` returns the window, or only a box of it, which is faster. `click` clicks a point of that picture.
    """
    finder, row, picked, clicks, clicked_at = Finder(), None, 0, 0, 0.0
    started = shown_at = time.perf_counter()
    while alive() and (now := time.perf_counter()) - started < MAX_PLAY_S:
        if row is None or not row.busy:
            picture = look(None)
            now = time.perf_counter()
            if (found := finder.see(now, picture)) is not None:
                row, shown_at = found, now
            left, top, right, bottom = row.box if row else (0, 0, 0, 0)
            band = picture[top:bottom, left:right]
            waited = now - shown_at
            if waited > IDLE_S or waited > _NEXT_ROUND_S and now - finder.changed_at > _QUIET_S:
                break
        else:
            band = look(row.box)
            now = time.perf_counter()
            shown_at = now
        if row is None:
            continue
        # A click that came too early is ignored by the game, so the row is followed until the game answers
        if row.see(now, band) and now - clicked_at > _ANSWERS_S and clicks < _CLICKS:
            click(row.spot())
            clicks, clicked_at = clicks + 1, now
        gone = row.busy and now - (row.seen_at or now) > _QUIET_S  # something else is on the screen now
        if row.over or gone or clicks == _CLICKS and now - clicked_at > _ANSWERS_S:
            picked += clicks > 0
            row, clicks, finder = None, 0, Finder()  # what it remembers is from before the objects changed places
        time.sleep(0.0005)
    if not picked and alive():
        raise RuntimeError(
            "no round was played: `track` needs a row of at least three objects that look alike, all in full view, of which "
            "two at a time change places, and must already run when the right one is shown"
        )
    return picked
