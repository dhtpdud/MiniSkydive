"""Holds the mouse on one thing that moves, until it is told to stop: to cover it, to drag it or to keep it under the mouse.

The model named the thing on an older screenshot, so `Search` first finds it again by its looks. What has gone from there and has
come here is the thing, and the rest is what it moves over. From then on `Thing` knows it by some hundred of its pixels. They are
not learned anew while the button is down: what an app draws at the mouse would be learned too, and then followed.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from contextlib import suppress
from copy import copy

import numpy as np

from .bridge import Pen
from .track import Box

Look = Callable[[Box | None, int], np.ndarray]

_COLUMNS = 640  # the whole screen is searched in about so many columns: a thing of 16 pixels still has several of them
_REACH = 4  # the thing ends at most a quarter of the screen's height from the spot
_ALIKE = 40  # of 255: the same colour, though one of the pictures was pressed into a JPEG
_CRISP = 24  # the same between two pictures that were not, where only the edges are drawn a little differently as it moves
_STILL = 10  # a place differs no more than this from an earlier picture if nothing has come there
_GAP = 4  # cells of the search: parts that are no further apart than twice this belong together
_NEAR = 16  # pixels: what is so near to the spot surely counts
_POINTS = 600  # pixels that stand for the thing
_FOUND = 0.6  # so much of it is to be seen where it is found: no more than a part is covered
_BARE = 0.5  # a pixel that shows what is behind the thing speaks against a place, half as much as one that is alike speaks for it
_STAYED = 0.03  # as long as its edge is not known: what has been there all the time hardly speaks for a place
_AS_GOOD = 0.01  # a thing of few colours looks as good some pixels further on: the middle of these places is taken
_STIRS = 3  # cells: only when it has moved so far its edge can be told
_WHOLE = 25  # and after so far all of it is known
_LOOKS_S = 1 / 60
_SEEN = 0.05  # so much of it can be told from what is behind it, even if an app draws something over nearly all of it
_HIDDEN = 0.4  # less than so much of what is usually to be seen of it: it has gone or is hidden
_GROWS, _SIZED_S = 0.02, 0.05  # so much larger or smaller is tried each time, and so often
_BETTER = 0.01  # so much more of it must be seen at another size
_COVERED = 0.3  # so much of what is behind it instead of it: it goes behind something or out of its window, and does not change its size
_PULL, _STEER = 0.7, 0.25  # how much of the distance from where it was expected goes into place and speed: a turn is followed in four looks, one pixel more or less is not
_LAG_S = 0.03  # until the app has drawn the mouse at its new place
_DRAWN_S = 0.15  # so soon after the press it has drawn what it draws at the mouse
_FAST = 600  # pixels a second: nothing that a hand could follow is faster
_AGAIN_S = 0.15  # so often the whole screen is searched while it is lost
_FIND_S = 1.0
_LOST_S = 1.5  # hidden for longer than this, it may be anywhere


def _around(picture: np.ndarray, pick: Callable[..., np.ndarray]) -> np.ndarray:
    """`pick`, the least or the most, of every pixel and the eight around it."""
    for _ in range(2):  # the rows, then the columns
        out = picture.copy()
        pick(out[1:], picture[:-1], out=out[1:])
        pick(out[:-1], picture[1:], out=out[:-1])
        picture = out.swapaxes(0, 1)
    return picture


def _flood(piece: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """All of `allowed` that is connected with `piece`."""
    count = 0
    while (now := int(np.count_nonzero(piece))) != count:
        count = now
        piece = _around(piece, np.maximum) & allowed
    return piece


def _piece(mask: np.ndarray, row: int, column: int) -> np.ndarray:
    """What is set nearest to a place, and everything that is connected with it over small gaps."""
    ys, xs = np.nonzero(mask)
    near = np.argsort(np.hypot(ys - row, xs - column))[:8]
    first = np.zeros_like(mask)
    first[ys[near], xs[near]] = True
    wide = mask
    for _ in range(_GAP):
        wide = _around(wide, np.maximum)
    return mask & _flood(first, wide)


def _packed(picture: np.ndarray) -> np.ndarray:
    """A copy with one number for each pixel, which is faster to pick from."""
    out = np.zeros((*picture.shape[:2], 4), np.uint8)
    out[..., :3] = picture
    return out.view(np.uint32)[..., 0]


def _colours(packed: np.ndarray) -> np.ndarray:
    """The same memory as blue, green, red and a fourth byte."""
    return packed.view(np.uint8).reshape(*packed.shape, 4)


def _resized(screen: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """As large as the screenshot: small writing that was scaled down has other colours than on the screen."""
    total = np.zeros((rows, columns, 4), np.uint16)
    for down in (0.25, 0.75):
        for right in (0.25, 0.75):  # of four places in every new pixel
            ys, xs = ((np.arange(most) + part) * old / most for most, part, old in ((rows, down, screen.shape[0]), (columns, right, screen.shape[1])))
            total += _colours(screen[ys.astype(int)[:, None], xs.astype(int)])
    return _packed(total[..., :3] >> 2)


def _differs(rough: np.ndarray) -> np.ndarray:
    """How far a JPEG may be from a colour: it spoils most what has edges. Told by the contrast around each pixel."""
    return np.minimum(_STILL + rough * 0.75, _ALIKE).astype(np.uint8)


def _band(low: np.ndarray, high: np.ndarray, differs: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All colours that are no further than `differs` from these, as the least and how much more."""
    least, more = np.zeros((2, *low.shape[:-1], 4), np.uint8)
    least[..., :3] = np.maximum(low, differs) - differs
    more[..., :3] = np.minimum(high, 255 - differs) + differs - least[..., :3]
    return least, more


def _within(colours: np.ndarray, band: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return (colours - band[0] <= band[1]).view(np.uint32)[..., 0] == 0x01010101  # all four bytes


def _tiles(reach: int, apart: int = 1) -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(-(reach // apart) * apart, reach + 1, apart)
    down, right = np.meshgrid(steps, steps, indexing="ij")
    return right.ravel(), down.ravel()


class Thing:
    """Pixels of the thing: how far they are from the spot, their colours, and how much each of them counts."""

    def __init__(self, right: np.ndarray, down: np.ndarray, colours: np.ndarray, weight: np.ndarray, differs: np.ndarray, sure: bool = True) -> None:
        self.right, self.down, self.colours, self.weight = right, down, colours, (weight / weight.sum()).astype(np.float32)
        self.sure = sure  # its edge is known
        self.at_first, self.size = (right, down), 1.0
        self.differs = differs  # how far each colour may be off
        self._band = _band(colours, colours, differs[:, None])
        self._band[1][:, 3] = 1  # both with and without the mark of `_Eyes`
        # What a pixel says that is not alike, one that is, and the same two where nothing has changed
        self._says = np.array([0, 1, -_BARE, 1] if sure else [0, 1, 0, _STAYED], np.float32)
        self.box = int(right.min()), int(down.min()), int(right.max()) + 1, int(down.max()) + 1
        self.area = (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])

    def sized(self, by: float) -> Thing:
        """The same, as large as `by` times what it was when it was learned."""
        thing = copy(self)
        thing.size = by
        thing.right, thing.down = (np.rint(at * by).astype(int) for at in self.at_first)
        thing.box = int(thing.right.min()), int(thing.down.min()), int(thing.right.max()) + 1, int(thing.down.max()) + 1
        return thing

    def find(self, screen: np.ndarray, x: float, y: float, tiles: tuple[np.ndarray, np.ndarray], stays: float = 0.0) -> tuple[float, float, float, float]:
        """The best of the places around (x, y), how much of the thing is to be seen there, and for how much of it what is behind it. `stays` is for the nearer one of two."""
        x, y = round(x), round(y)
        rows, columns = screen.shape
        right, down = tiles
        places = ((y + down) * columns + x + right)[:, None] + (self.down * columns + self.right)
        got = screen.take(places, mode="clip").view(np.uint8).reshape(*places.shape, 4)
        shows = _within(got, self._band) + 2 * got[..., 3]
        left, top, to_right, bottom = self.box
        if x + right[0] + left < 0 or y + down[0] + top < 0 or x + right[-1] + to_right > columns or y + down[-1] + bottom > rows:
            at_x, at_y = (x + right)[:, None] + self.right, (y + down)[:, None] + self.down
            shows[(at_x < 0) | (at_x >= columns) | (at_y < 0) | (at_y >= rows)] = 0
        says = self._says.take(shows) @ self.weight - stays * np.hypot(right, down)
        best = int(says.argmax())
        good = (says > says[best] - _AS_GOOD) & (np.abs(right - right[best]) < 5) & (np.abs(down - down[best]) < 5)
        return x + float(right[good].mean()), y + float(down[good].mean()), float((shows[best] & 1) @ self.weight), float((shows[best] == 2) @ self.weight)

    def pressed(self, screen: np.ndarray, x: float, y: float) -> Thing:
        """The same thing lighter or darker, as many are while the mouse is down on them, if that is what is to be seen at (x, y)."""
        got = screen.take((round(y) + self.down) * screen.shape[1] + round(x) + self.right, mode="clip")
        got = _colours(got)[:, :3].astype(float)
        much, more = np.linalg.lstsq(np.stack([self.colours.ravel(), np.ones(self.colours.size)], axis=1), got.ravel(), rcond=None)[0]
        looks = (self.colours * much + more).clip(0, 255)
        alike = np.abs(looks - got).max(axis=1) <= self.differs
        # What an app draws over it has another pattern
        return Thing(*self.at_first, looks.astype(np.uint8), self.weight, self.differs).sized(self.size) if much > 0.5 and alike @ self.weight > _FOUND else self


class Search:
    """Knows the picture on which the thing was at `spot`, and tells from a later one of the same size where it is now."""

    def __init__(self, seen: np.ndarray, spot: tuple[float, float]) -> None:
        rows, columns = seen.shape[:2]
        self.step = max(1, round(columns / _COLUMNS))
        self.x, self.y = (min(max(round(at), 0), most - 1) for at, most in zip(spot, (columns, rows)))
        self._random = np.random.default_rng(0)
        self._was = seen[self.step // 2::self.step, self.step // 2::self.step]
        low, high = _around(self._was, np.minimum), _around(self._was, np.maximum)
        self.behind = _band(low, high, _STILL)
        self._rough = (high - low).max(axis=2)
        self._old = _band(low, high, np.minimum(_differs(self._rough), _CRISP)[..., None])
        shades = self._was >> 5
        self._shades = shades[..., 2].astype(np.intp) * 64 + shades[..., 1] * 8 + shades[..., 0]
        # The patch around the spot
        reach = rows // _REACH
        self._reach = reach // self.step
        down, right = (np.arange(max(-reach, -at), min(reach + 1, most - at)) for at, most in ((self.y, rows), (self.x, columns)))
        self._corner = right[0], down[0]
        self._patch = seen[down[0] + self.y:down[-1] + self.y + 1, right[0] + self.x:right[-1] + self.x + 1]
        far = np.hypot(down[:, None], right)
        edges = (_around(self._patch, np.maximum) - _around(self._patch, np.minimum)).max(axis=2)
        self._differs = _differs(edges)
        odds = 1 / (_NEAR + far.ravel()) ** 2
        ys, xs = np.divmod(self._random.choice(far.size, 2 * _POINTS, p=odds / odds.sum()), len(right))
        self.whole = self._thing(xs + right[0], ys + down[0], sure=False)
        ys, xs = np.nonzero(edges > _ALIKE)
        near = np.argsort(far[ys, xs])[:60]
        self.edges = self._thing(xs[near] + right[0], ys[near] + down[0]) if len(near) else None

    def _thing(self, right: np.ndarray, down: np.ndarray, sure: bool = True) -> Thing:
        at = down - self._corner[1], right - self._corner[0]
        return Thing(right, down, self._patch[at], np.ones(len(right)), self._differs[at], sure)

    def _cells(self, screen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every `step`th pixel, and which of them have changed."""
        small = _colours(screen[self.step // 2::self.step, self.step // 2::self.step].copy())
        return small, ~_within(small, self._old)

    def _rare(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """How much these cells tell about the thing: a colour that is to be seen elsewhere too tells less."""
        mine = self._shades[rows, columns]
        return (np.bincount(mine, minlength=512) / np.maximum(np.bincount(self._shades.ravel(), minlength=512), 1))[mine]

    def find(self, screen: np.ndarray) -> tuple[int, int] | None:
        """Where the thing is now: still near its old place, or where the changed pixels have gone to."""
        if self.edges is None:
            return self._moved(screen)

        def looks(x: float, y: float) -> float:
            return self.edges.find(screen, x, y, _tiles(2))[2] + self.whole.find(screen, x, y, _tiles(1))[2]

        x, y, share, _ = self.edges.find(screen, self.x, self.y, _tiles(32), 0.0005)
        near, good = (round(x), round(y)), looks(x, y)
        # Nine of ten edges and most of what is around them are there only if it has stayed: on a photo some edges are found anywhere. But
        # a JPEG can take more of them away: then the better place of both, and if they are equally good rather the one that the changed
        # pixels have gone to
        if share > 0.85 and good > 1.7:
            return near
        found = self._moved(screen)
        return near if share > 0.5 and good > (looks(*found) + 0.1 if found else 1.55) else found

    def _moved(self, screen: np.ndarray) -> tuple[int, int] | None:
        g = self.step
        _, new = self._cells(screen)
        # What has gone from around the spot
        reach = self._reach
        top, left = max(0, self.y // g - reach), max(0, self.x // g - reach)
        gone = new[top:self.y // g + reach, left:self.x // g + reach]
        if np.count_nonzero(gone) < 4:
            return None
        rows, columns = np.nonzero(_piece(gone, self.y // g - top, self.x // g - left))
        rows, columns = rows + top, columns + left
        down, right = rows * g + g // 2 - self.y, columns * g + g // 2 - self.x
        far = np.hypot(down, right)
        odds = self._rare(rows, columns) * np.maximum(self._rough[rows, columns], _CRISP) / (_NEAR + far) ** 2
        # If nearly everything has changed, what is behind the thing moves too, and nothing tells how large the thing is
        # shortcut: three sizes are tried one after the other, 40 ms each; find the size from how it moves if that is too slow
        for within in (np.inf, *((80, 32, 12) if len(rows) > 0.6 * gone.size else ())):
            odds = np.where(far <= within, odds, 0)
            if not odds.any():
                break
            some = self._random.choice(len(rows), 300, p=odds / odds.sum())
            if found := self.look_for(self._thing(right[some], down[some]), screen):
                return found
        return None

    def look_for(self, thing: Thing, screen: np.ndarray) -> tuple[int, int] | None:
        """The place on the whole screen that looks most like it."""
        g = self.step
        small, new = self._cells(screen)
        votes = self._vote(thing, small, new)
        best, found = 0.0, None
        for _ in range(12):  # a large thing of one colour has high votes all along its way
            row, column = divmod(int(votes.argmax()), votes.shape[1])
            x, y, share, _ = thing.find(screen, self.x % g + column * g, self.y % g + row * g, _tiles(g))
            # Of two that look the same rather the one with the same things around it, which is worth less than what is missing of a wrong one
            score = share + 0.3 * self.whole.find(screen, x, y, _tiles(0))[2]
            if share > _FOUND and score > best:
                best, found = score, (x, y)
            votes[max(0, row - 3):row + 4, max(0, column - 3):column + 4] = 0
        if found:
            x, y, _, _ = thing.find(screen, *found, _tiles(_NEAR), 0.0005)
            return round(x), round(y)
        return None

    def _vote(self, thing: Thing, small: np.ndarray, new: np.ndarray) -> np.ndarray:
        """How many pixels of the thing are to be seen for each place of the spot. Those that are new there count more."""
        h, w = new.shape
        g = self.step
        down, right = (self.y + thing.down) // g - self.y // g, (self.x + thing.right) // g - self.x // g
        rough = self._rough[np.clip(self.y // g + down, 0, h - 1), np.clip(self.x // g + right, 0, w - 1)]
        odds = thing.weight / np.maximum(rough, _CRISP)  # every `step`th pixel shows little of what is smaller
        some = self._random.choice(len(odds), 80, p=odds / odds.sum())
        down, right, wanted = down[some], right[some], thing.colours[some].astype(int)
        votes = np.zeros((h, w), np.uint8)
        planes = [small[..., at].copy() for at in range(3)]  # one after the other is several times as fast as all at once
        left = np.ones(len(wanted), bool)
        for _ in range(30):  # enough of them if it has many colours, and each one costs a millisecond
            if not left.any():
                break
            colour = wanted[left.argmax()]
            group = left & (np.abs(wanted - colour).max(axis=1) <= 12)
            left &= ~group
            low, more = _band(colour.astype(np.uint8), colour.astype(np.uint8), min(_ALIKE, 12 + int(thing.differs[some][group].max())))
            alike = np.logical_and.reduce([plane - least <= much for plane, least, much in zip(planes, low, more)])
            alike = alike.view(np.uint8) + alike + (alike & new)
            for dy, dx in zip(down[group].tolist(), right[group].tolist()):
                votes[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] += alike[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
        return votes

    def learn(self, screen: np.ndarray, x: int, y: int, again: bool = True) -> tuple[Thing, int, int] | None:
        """What has come with the spot to (x, y), and that place more exactly. None: it has not moved far enough to tell.

        shortcut: what touches it and has moved in just the same way is taken for a part of it; forget what stays behind later on if that happens.
        """
        if math.hypot(x - self.x, y - self.y) < _STIRS * self.step:
            return None
        g = self.step
        small, new = self._cells(screen)
        h, w = new.shape
        reach = self._reach
        rows, columns = np.arange(-reach, reach + 1) + self.y // g, np.arange(-reach, reach + 1) + self.x // g
        to_rows, to_columns = (rows * g + g // 2 + y - self.y) // g, (columns * g + g // 2 + x - self.x) // g
        ok_rows, ok_columns = (rows >= 0) & (rows < h) & (to_rows >= 0) & (to_rows < h), (columns >= 0) & (columns < w) & (to_columns >= 0) & (to_columns < w)
        rows, columns = rows[ok_rows], columns[ok_columns]
        here, there = np.ix_(rows, columns), np.ix_(to_rows[ok_rows], to_columns[ok_columns])
        plain = self._rough[here] < _ALIKE
        same = np.abs(small[there][..., :3].astype(int) - self._was[here]).max(axis=2) <= _differs(self._rough[here])
        came = same & new[there] & new[here]
        if np.count_nonzero(came) < 8:
            return None
        # Its parts, together with what is between them and has not changed because it has one colour
        came = _piece(_flood(came, came | same & plain & (new[there] | new[here])), np.searchsorted(rows, self.y // g), np.searchsorted(columns, self.x // g))
        ys, xs = np.nonzero(came)
        between = np.zeros_like(came)
        between[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        came = _flood(came, came | same & plain & between)
        # Half of the pixels along its edge, as what an app draws at the mouse hides the middle
        edge = _around(_around(~came, np.maximum), np.maximum)
        ys, xs = np.nonzero(came)
        some = np.concatenate([self._random.choice(pick, _POINTS // 2) for pick in (len(ys), np.flatnonzero(edge[ys, xs])) if np.size(pick)])
        ys, xs = rows[ys[some]], columns[xs[some]]
        down, right = (at * g + self._random.integers(0, g, len(at)) - middle for at, middle in ((ys, self.y), (xs, self.x)))
        left, top = self._corner
        ok = (down >= top) & (down < top + self._patch.shape[0]) & (right >= left) & (right < left + self._patch.shape[1])
        ok &= (y + down >= 0) & (y + down < screen.shape[0]) & (x + right >= 0) & (x + right < screen.shape[1])
        down, right = down[ok], right[ok]
        weight = self._rare(ys, xs)[ok] / (4 * _NEAR + np.hypot(down, right))
        was, colours, differs = self._patch[down - top, right - left], _colours(screen[y + down, x + right])[:, :3], self._differs[down - top, right - left]
        ok = np.abs(colours.astype(int) - was).max(axis=1) <= differs
        if np.count_nonzero(ok) < 8:
            return None
        down, right, was, colours, weight, differs = down[ok], right[ok], was[ok], colours[ok], weight[ok], differs[ok]
        if again:
            thing = Thing(right, down, was, weight, differs)
            to_x, to_y, _, _ = thing.find(screen, x, y, _tiles(_NEAR, 2), 0.0005)
            to_x, to_y = map(round, thing.find(screen, to_x, to_y, _tiles(3))[:2])
            if (to_x, to_y) != (x, y):
                return self.learn(screen, to_x, to_y, False)
        return Thing(right, down, colours, weight, np.minimum(differs, _CRISP)), x, y


class _Eyes:
    """Looks at the thing, and marks every pixel that shows what was there earlier."""

    def __init__(self, look: Look, rows: int, columns: int) -> None:
        self._look, self._rows, self._columns = look, rows, columns
        self._earlier: list[tuple[np.ndarray, np.ndarray]] = []
        self.box: Box = (0, 0, 0, 0)

    def remember(self, behind: tuple[np.ndarray, np.ndarray]) -> None:
        self._earlier.append(behind)
        self.box = (0, 0, 0, 0)

    def see(self, thing: Thing, x: float, y: float, reach: int) -> np.ndarray:
        x, y = round(x), round(y)
        left, top, right, bottom = thing.box
        left, right = min(max(0, x + left - reach), self._columns - 50), max(50, min(self._columns, x + right + reach))
        top, bottom = min(max(0, y + top - reach), self._rows - 50), max(50, min(self._rows, y + bottom + reach))
        b = self.box
        if left < b[0] or top < b[1] or right > b[2] or bottom > b[3]:
            # Wider than needed, as it costs time to look at another place than before
            self.box = b = max(0, left - 40), max(0, top - 40), min(self._columns, right + 40), min(self._rows, bottom + 40)
            down, right = np.arange(b[1], b[3]), np.arange(b[0], b[2])
            self._behind = []
            for low, more in self._earlier:  # of every pixel, or of every cell of some
                h, w = low.shape[:2]
                at = np.ix_(down * h // self._rows, right * w // self._columns)
                self._behind.append((low[at], more[at]))
        part = _packed(self._look(b, 1))
        colours = _colours(part)
        colours[..., 3] = np.any([_within(colours, band) for band in self._behind], axis=0)
        return part

    def find(self, thing: Thing, x: float, y: float, tiles: tuple[np.ndarray, np.ndarray], part: np.ndarray, stays: float = 0.0) -> tuple[float, float, float, float]:
        left, top = self.box[:2]
        x, y, *shows = thing.find(part, x - left, y - top, tiles, stays)
        return x + left, y + top, *shows


def follow(look: Look, pen: Pen, seen: np.ndarray, spot: tuple[float, float], alive: Callable[[], bool]) -> None:
    """Hold the button on what was at `spot` of `seen`, and go along with it until `alive` says stop.

    shortcut: of a thing of one colour that is half outside of its window the middle of what is left is followed; use its edge if that matters.
    shortcut: what sticks to the mouse as soon as it is pressed is carried on at its speed; tell it by the thing being ahead of time if that is needed.
    """
    began = time.perf_counter()
    search: Search | None = None
    found = None
    while found is None:
        if not alive():
            return
        if time.perf_counter() - began > _FIND_S:
            raise RuntimeError("what was at that place of the screenshot is not on the screen any more")
        screen = _packed(look(None, 1))
        at = time.perf_counter()
        small = screen if screen.shape == seen.shape[:2] else _resized(screen, *seen.shape[:2])
        search = search or Search(seen, spot)
        found = search.find(small)
    rows, columns = screen.shape
    corner = columns - 1, rows - 1
    zoom = max(1, round(columns / _COLUMNS / 2))  # on a larger screen everything is larger and faster, and need not be told to the pixel
    eyes = _Eyes(look, rows, columns)
    eyes.remember(search.behind)
    thing, x, y = search.learn(small, *found) or (None, *found)
    by, moved = columns / seen.shape[1], 0.0
    if thing:
        moved = by * math.hypot(x - search.x, y - search.y)
        down, right = ((by * (place + 0.5)).astype(int).clip(0, most - 1) for place, most in ((y + thing.down, rows), (x + thing.right, columns)))
    x, y = int(by * (x + 0.5)), int(by * (y + 0.5))
    place, speed, now = np.array([x, y], float), np.zeros(2), at
    if thing:
        thing = Thing(right - x, down - y, _colours(screen[down, right])[:, :3], thing.weight, thing.differs)
        part = eyes.see(thing, x, y, 60 * zoom)  # a tenth of a second later
        now = time.perf_counter()
        to_x, to_y, _, _ = eyes.find(thing, x, y, _tiles(60 * zoom, 4 * zoom), part)
        place[:] = eyes.find(thing, to_x, to_y, _tiles(4 * zoom, zoom), part)[:2]
        speed = (place - (x, y)) / (now - at)
    if not alive():
        return
    try:
        mouse = np.clip(place + speed * (time.perf_counter() - now + _LAG_S), 0, corner)
        pen.down(*mouse)
        down_at = good_at = searched_at = looks_at = time.perf_counter()
        seen_at, usual, sized_at = now, 1.0, now
        clean = Search(_colours(screen)[..., :3], (x, y))
        eyes.remember(clean.behind)
        if not thing:
            whole, edges = clean.whole, clean.edges
            thing = Thing(whole.right, whole.down, whole.colours, whole.weight, np.minimum(whole.differs, _CRISP), False)
            if edges:  # as long as it stands still they have the very same colours
                edges = Thing(edges.right, edges.down, edges.colours, edges.weight, np.full_like(edges.differs, _STILL))
            # What the app draws at the mouse has not come with the thing either
            time.sleep(_DRAWN_S)
            now_there = screen.copy()
            part = eyes.see(thing, x, y, 12 * zoom)
            usual = eyes.find(edges, x, y, _tiles(zoom, zoom), part & 0xFFFFFF)[2] if edges else 0.0
            left, top, right, bottom = eyes.box
            now_there[top:bottom, left:right] = part & 0xFFFFFF
            colours = _colours(now_there)[..., :3]
            eyes.remember(_band(colours, colours, _STILL))
            seen_at = time.perf_counter()
        while alive():
            time.sleep(max(0.0, looks_at + _LOOKS_S - time.perf_counter()))
            looks_at = time.perf_counter()
            part = eyes.see(thing, *(place + speed * (looks_at - seen_at)), 12 * zoom)
            now = time.perf_counter()
            dt, seen_at = now - seen_at, now
            ahead = place + speed * dt
            x, y, share, bare = eyes.find(thing, *ahead, *((_tiles(12 * zoom, zoom), part, 0.002 / zoom) if thing.sure else (_tiles(8 * zoom, zoom), part, 0.0006 / zoom)))
            if thing.sure and bare > _COVERED:  # what is left of it may look as good at many places: it has hardly left its way
                x, y, share, bare = eyes.find(thing, *ahead, _tiles(12 * zoom, zoom), part, 0.01 / zoom)
            if not thing.sure and edges:  # most of the pixels are of what is around it: whether it is there, only the nearest edges tell
                share = eyes.find(edges, x, y, _tiles(zoom, zoom), part & 0xFFFFFF)[2]
            # What an app draws at the mouse may hide nearly all of it, but then what is behind it is not to be seen there either
            least = max(_SEEN, min(_HIDDEN * usual - _SEEN, bare + _SEEN)) if thing.sure else _HIDDEN * usual - _SEEN
            if thing.sure and share < _FOUND and now - down_at < 0.5:
                thing = thing.pressed(part, ahead[0] - eyes.box[0], ahead[1] - eyes.box[1])
            if share < least:
                if thing.sure:
                    # It has turned while it was hidden, or faster than was looked for
                    to_x, to_y, _, _ = eyes.find(thing, *ahead, _tiles(36 * zoom, 3 * zoom), part, 0.001 / zoom)
                    to_x, to_y, more, _ = eyes.find(thing, to_x, to_y, _tiles(3 * zoom, zoom), part, 0.002 / zoom)
                    if more > share + 0.2:  # more than chance finds among so many places
                        x, y, share = to_x, to_y, more
                if share < least and now - max(good_at, searched_at) > _AGAIN_S:
                    searched_at = now
                    later = _packed(look(None, 1))
                    found = clean.look_for(thing, later) if thing.sure else clean.find(later)
                    if found and math.hypot(*(ahead - found)) < _FAST * zoom * (now - good_at):
                        place, speed, good_at, mouse = np.array(found, float), np.zeros(2), now, np.clip(found, 0, corner)
                        pen.move(*mouse)
                        continue
            if share >= least:
                off = (x, y) - ahead
                place = ahead + _PULL * off
                speed = speed + _STEER * off / dt
                usual += 0.02 * (share - usual)
                good_at = now
                if thing.sure and bare < _COVERED and now - sized_at > _SIZED_S:  # it comes nearer or goes away, or the page is zoomed
                    sized_at = now
                    for other in (thing.sized(thing.size * (1 + _GROWS)), thing.sized(thing.size / (1 + _GROWS))):
                        to_x, to_y, more, _ = eyes.find(other, x, y, _tiles(2), part)
                        if more > share + _BETTER:
                            thing, share, place = other, more, place + (to_x - x, to_y - y)
            elif now - good_at > _LOST_S:
                raise RuntimeError("what was followed has been hidden for too long, so the button was released")
            else:
                place = ahead
            target = np.clip(place + speed * (time.perf_counter() - now + _LAG_S), 0, corner)
            if abs(target - mouse).max() > (0.75 if thing.sure else 3):  # no trembling
                mouse = target
                pen.move(*mouse)
            # The further it moves, the more of it can be told from what is behind it
            gone = math.hypot(*(place - (clean.x, clean.y)))
            if moved < _WHOLE * clean.step and gone >= max(_STIRS * clean.step, 2 * moved) and good_at == now:
                moved = gone
                whole = screen.copy()
                left, top, right, bottom = eyes.box
                whole[top:bottom, left:right] = part & 0xFFFFFF
                known = clean.learn(whole, round(x), round(y))
                if known and (not thing.sure or known[0].area > thing.area):
                    thing, usual = known[0], 1.0
    finally:
        with suppress(OSError):
            pen.up()
