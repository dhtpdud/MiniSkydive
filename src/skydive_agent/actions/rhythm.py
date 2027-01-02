"""Plays rhythm games whose notes run down (or up) fixed lanes, far faster than a model could answer.

The model names the lanes once. From then on `LaneReader` finds the notes in one column of pixels per lane, measures how
fast they run, and predicts when each reaches the line. It only looks at the screen: no game file, no game memory.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

MAX_PLAY_S = 600.0
IDLE_S = 12.0  # no note for this long: the song is over
_LEARN_S = 0.4  # how long the empty lanes are watched
_PAST_S = 0.25  # between the looks at lanes that are never empty: 8 s in all, a long note covers a place for less than half
_CONTRAST = 30.0  # of 255: a note's edge stands out at least this much
_TAP_S = 0.035  # a game that reads the keys 60 times a second must see each press and each gap
_GAP_S = 0.018
_LATE_S = 0.08
_BASE_S = 0.04  # speed is measured over this long: shorter than two notes in one lane are apart
_BASE_PX = 20.0  # and over this way, as an edge is known to a pixel: slow notes need longer
_VOTES = 40
# What games call orange or green lies up to 25 degrees of hue from what CSS calls so, the next name 32 or more
_SAME_HUE = np.cos(np.radians(30))
_GREY = 0.04  # less colour than this has no hue: white of games is under 0.02, pink 0.07


@dataclass(eq=False)
class _Note:
    y: float  # pixels from the line to the edge that arrives first, when last seen
    at: float
    first_y: float
    first_at: float
    due: float
    end: float | None = None  # when the other edge arrives. None = not in sight yet
    back: float = 0.0  # where that edge was at `back_at`: the speed may change before it arrives
    back_at: float = 0.0
    moving: bool = False  # seen running with the others, unlike a light or a line that stands still
    pressed: bool = False
    missed: int = 0  # pictures in a row in which it was not where it should be
    unseen: int = 0  # all pictures in which it was not found
    look: Any = 0.0  # a note: how much of it has the partner's colour. A line: all its light, as a place between two pixels only spreads it
    looks: int = 0
    heard: bool = False  # the partner has played it, or the line has been answered


def _lab(rgb: Any) -> np.ndarray:
    """OKLab, in which hues are as far apart as they look."""
    cones = (np.asarray(rgb, float) / 255) ** 2.2 @ [[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0515, 0.1074, 0.63]]
    return np.cbrt(cones) @ [[0.2105, 1.978, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]]


def like(colours: np.ndarray, name: tuple[int, int, int], lane: np.ndarray) -> float:
    """Which part of these RGB colours somebody would call by the colour `name`. `lane` is what they are drawn on."""
    lab, want = _lab(colours), _lab(name)
    chroma, wanted = np.hypot(lab[:, 1], lab[:, 2]), np.hypot(want[1], want[2])
    if wanted < _GREY:  # White, grey or black: 0.2 is half the way from white to grey. What is dimmed is nearer to the lane
        way = _lab(lane)[:, 0] - want[0]
        off = (lab[:, 0] - want[0]) * np.sign(way)
        return float(np.mean((chroma < _GREY) & (off > -0.2) & (off < np.maximum(0.2, np.abs(way) / 2))))
    return float(np.mean((chroma >= _GREY) & (lab[:, 1:] @ want[1:] >= _SAME_HUE * chroma * wanted)))


class LaneReader:
    """`see` takes what the lanes look like now, `due` says which keys go down or up by now. Times are in seconds.

    Notes of the colour `skip` are a partner's. They are not played but remembered, and every line that then comes down
    across all lanes asks for the next key of what the partner played last.
    """

    def __init__(self, lanes: int, rows: int, skip: tuple[int, int, int] | None = None) -> None:
        self.skip = skip
        self.blind = max(8, round(rows * 0.12))  # next to the line, where the game flashes on every hit
        self.edge = max(3, round(rows * 0.004))  # an edge may be this soft
        self.thin = max(4, round(rows * 0.007))  # thinner than any note: a bar line
        self.speed: float | None = None  # pixels per second
        self.last_note_at: float | None = None
        self.notes: list[list[_Note]] = [[] for _ in range(lanes + 1)]  # the last one holds the lines across all lanes
        self._empty: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._edge_at: Any = np.inf  # since when there is an edge in each place
        self._seen: deque[tuple[float, np.ndarray]] = deque(maxlen=13)
        self._past: list[deque[np.ndarray]] = [deque(maxlen=32) for _ in range(lanes)]  # one look every _PAST_S
        self._past_at = float("-inf")
        self._lit_at = [float("-inf")] * lanes
        self._unsure: set[int] = set()  # lanes whose empty look may be wrong: a note stood in it, or it has changed since
        self._turn = 0
        self._busy_at = float("-inf")
        self._playing = False
        self._heads: deque[tuple[float, list[list[float]]]] = deque(maxlen=64)
        self._speeds: deque[tuple[float, float]] = deque(maxlen=64)
        self._fit_at = float("-inf")  # when notes last ran about as fast as `speed` says
        self._down: list[_Note | None] = [None] * (lanes + 1)
        self._down_at = [0.0] * lanes
        self._last_due = [float("-inf")] * lanes
        self._least: float | None = None  # height of the smallest note so far
        self._phrase: deque[tuple[int, _Note]] = deque()  # what the partner played and nobody has repeated yet
        self._echo: tuple[float, float] | None = None  # the last line that was answered, and when he had played what it asked for
        self._since = 0.0  # when he began with it
        self._answered = True  # since then it was the player's turn
        self._asked: list[list[_Note]] = [[] for _ in range(lanes)]  # presses that a line has asked for
        self._came: deque[tuple[float, np.ndarray, bool]] = deque(maxlen=64)  # when a line came, its light, whether it asked for a key

    def see(self, now: float, strip: np.ndarray) -> None:
        """`strip[i, lane]` is the RGB colour `i` pixels before the line."""
        strip = strip[self.blind:].astype(np.float32)
        self._learn(now, strip)
        if self._empty is None or self._last is not None and np.array_equal(strip, self._last):
            return  # The game draws less often than the screen is read: notes would seem to stop and jump
        self._last = strip
        light = strip - self._empty
        step = np.abs(light[self.edge:] - light[:-self.edge]).max(axis=2)
        self._edge_at = np.where(step > _CONTRAST, np.minimum(self._edge_at, now), np.inf)
        step[now - self._edge_at > _LEARN_S] = 0  # It stands still: part of the lane, whatever `_empty` says
        found = [
            self._find(light[:, lane], step[:, lane], self._passing(lane, now), now, strip[:, lane], now - lit_at < _PAST_S)
            for lane, lit_at in enumerate(self._lit_at)
        ]
        glare = np.abs(light).max(axis=2)
        lines = self._lines(glare.min(axis=1)) if self.skip is not None else []
        found = [
            [(head, back) for head, back in notes if not any(
                back is not None and abs(head - low) <= self.edge and back - head < high - low + self.thin for low, high in lines)]
            for notes in found
        ]
        if self.skip is not None:
            found.append(lines)  # type: ignore[arg-type]
        self._measure(now, [[head for head, _ in notes] for notes in found])
        if self.speed is None:
            return
        for lane, notes in enumerate(found):
            looks = [self._look(strip, light, lane, int(head), len(strip) if back is None else int(back)) for head, back in notes]
            self._follow(lane, now, notes, looks, glare[:, lane] if lane < light.shape[1] else glare.min(axis=1))

    def _look(self, strip: np.ndarray, light: np.ndarray, lane: int, low: int, high: int) -> Any:
        """See `_Note.look`."""
        if self.skip is None:
            return 0.0
        if lane == light.shape[1]:
            sums = light[max(0, low - self.edge):high + self.edge].sum(axis=0)
            return sums[np.abs(sums).max(axis=1).argmin()]  # of the lane that has nothing else there
        body = np.s_[min(low + self.edge, high - 1):max(low + self.edge, high - self.edge) + 1, lane]
        glow = np.abs(light[body]).max(axis=1)
        lit = glow >= 0.2 * glow.max()  # as in `_find`: where the back is not known, this reaches over empty lane
        return like(strip[body][lit], self.skip, (strip[body] - light[body])[lit])

    def _lines(self, glare: np.ndarray) -> list[tuple[float, float]]:
        """Front and back of everything that is lit in all lanes at once and thinner than a note."""
        ends = np.flatnonzero(np.diff(np.r_[False, glare > _CONTRAST, False]))
        thin = self.thin if self._least is None else max(self.thin, self._least / 2)
        return [(float(low), float(high)) for low, high in ends.reshape(-1, 2) if high - low < thin]

    def _learn(self, now: float, strip: np.ndarray) -> None:
        """What the lanes look like without notes: again whenever there are none."""
        if any(self._down) or any(note.moving for notes in self.notes for note in notes):
            self._busy_at = now
        if self._seen and now - self._seen[-1][0] < _LEARN_S / 12:
            return
        self._seen.append((now, strip))
        lately = self._seen[max(0, len(self._seen) - 7)][1]
        if self._empty is not None and not self._playing and all(
            np.mean(np.abs(strip - other).max(axis=2) > 2 * _CONTRAST) > 0.5 for other in (lately, self._empty)
        ):  # All at once, not note by note: the menu that the song was started from has made way for the lanes
            self._empty = None
            self._seen.clear()
            for past in self._past:
                past.clear()
            self.notes = [[] for _ in self.notes]
        elif len(self._seen) == self._seen.maxlen and now - self._busy_at >= _LEARN_S:
            looks = np.stack([seen for _, seen in self._seen])
            self._empty = np.median(looks, axis=0)
            other = np.mean(np.abs(looks - self._empty).max(axis=3) > _CONTRAST, axis=0)
            self._unsure = {int(lane) for lane in np.flatnonzero(other.max(axis=0) > 0.3)}
            self._seen.clear()
        for lane, held in enumerate(self._down):
            if held:
                self._lit_at[lane] = now
        if now - self._past_at >= _PAST_S:
            self._past_at = now
            for lane, past in enumerate(self._past):
                if now - self._lit_at[lane] > _PAST_S:  # A pressed key lights its lane, and the light takes a while to go
                    past.append(strip[:, lane])
        self._turn = lane = (self._turn + 1) % len(self._past)  # one lane per picture, as a median takes its time
        if self._empty is not None and len(self._past[lane]) >= 8:
            looks = np.stack(self._past[lane])
            if lane not in self._unsure:
                still = np.ptp(looks[-8:], axis=0).max(axis=1) < _CONTRAST
                if np.any(still & (np.abs(looks[-1] - self._empty[:, lane]).max(axis=1) > _CONTRAST)):
                    self._unsure.add(lane)
            if lane in self._unsure:
                self._empty[:, lane] = np.median(looks, axis=0)

    def _passing(self, lane: int, now: float) -> _Note | None:
        """The note whose front has left the strip and whose rest is still in it."""
        for note in reversed(self.notes[lane]):
            if note.moving and self.speed and note.y - self.speed * (now - note.at) <= 0:
                return note if note.end is None or (note.end - now) * self.speed > self.blind - 4 * self.edge else None
        return None

    def _find(
        self, light: np.ndarray, step: np.ndarray, passing: _Note | None, now: float, colours: np.ndarray, lit_up: bool
    ) -> list[tuple[float, float | None]]:
        """Front and back of all notes that are whole or still coming, from the line outwards. Sets when `passing` ends."""
        pos = 0
        notes: list[tuple[float, float | None]] = []
        edges = np.flatnonzero(step > _CONTRAST)
        if passing is not None and self.speed:
            if passing.end is not None:
                back = passing.back - self.speed * (now - passing.back_at)
                pos = round(back)
                near = edges[np.abs(edges + self.edge - pos) < max(3 * self.edge, 0.03 * self.speed)]
                near = np.array([edge for edge in near if not self._rises(light, edge)]) + self.edge  # the next note may follow at once
                if len(near) and pos > self.edge:
                    # A little each time, or it would stay with a word that is drawn there
                    back += 0.25 * (float(near[np.argmin(np.abs(near - pos))]) - back)
                    pos = round(back)
                self._ends(passing, now, back)
            elif now < passing.due:
                return []  # Its bright front may look like the whole of it
            elif np.abs(light[:self.edge]).max() >= _CONTRAST / 2:
                lit = np.abs(light).max(axis=1) >= _CONTRAST / 2
                # A word may be drawn on the note, near the line. When all is lit, the note comes to an end far from there, or not yet
                ends = edges[edges > len(light) / 2] if lit.all() else edges
                if len(ends):
                    pos = int(next((edge for edge in ends if not lit[edge + self.edge:edge + 2 * self.edge].all()), ends[0])) + self.edge
                elif lit.all():
                    return []
            if passing.end is None:
                self._ends(passing, now, pos)
            pos = max(0, pos + self.edge)
        while True:
            i = int(np.searchsorted(edges, pos))
            if i == len(edges):
                return notes
            low = int(edges[i])
            if not self._rises(light, low):  # the rest of a note that has just passed
                pos = low + self.edge
                continue
            lane = np.median(light[max(0, low - 3):low + 1], axis=0)
            # As far as it goes on rising: a note may shine ahead, and its front is where the shine ends
            run = edges[i:][np.r_[True, np.diff(edges[i:]) <= 2 * self.edge].cumprod().astype(bool)]
            rise = np.abs(light[low:int(run[-1]) + self.edge + 1] - lane).max(axis=1)
            head = low + int(np.argmax(rise >= rise.max() / 2))
            # Behind the note the lane has the same light on it as before it, or less
            rest = light[head + 1:]
            share = np.clip(rest @ lane / max(1.0, float(lane @ lane)), 0, 1)
            faint = _CONTRAST / 2
            if not lit_up:  # The body of a long note may be dimmer than its head, but not so dim. In the light of its key it may
                faint = max(faint, 0.2 * float(rise.max()))
            dark = np.flatnonzero(np.abs(rest - share[:, None] * lane).max(axis=1) <= faint)
            seam = self._seam(light, edges[(edges > head + self.thin) & (edges < (head + dark[0] if len(dark) else len(light)))], colours)
            if seam is not None:
                notes.append((float(head), float(seam)))
                pos = seam
                continue
            if not len(dark):
                notes.append((float(head), None))
                return notes
            pos = head + 1 + int(dark[0])
            if pos - head < self.thin:
                continue
            # The body of a long note can look like the light of a pressed key, but only a note ends in an edge
            j = int(np.searchsorted(edges, pos))
            if j < len(edges) and not self._rises(light, int(edges[j])):
                pos = int(edges[j]) + self.edge
            elif j == len(edges) and np.abs(light[-1]).max() > _CONTRAST / 2:
                notes.append((float(head), None))
                return notes
            notes.append((float(head), float(pos)))

    def _ends(self, note: _Note, now: float, back: float) -> None:
        note.back, note.back_at = back, now
        note.end = now + (back + self.blind) / (self.speed or 1.0)

    def _seam(self, light: np.ndarray, edges: np.ndarray, colours: np.ndarray) -> int | None:
        """Where a note of one player begins right behind one of the other, with nothing but their shine between them."""
        part = 4 * self.edge
        for low in edges[edges >= part].tolist() if self.skip is not None else ():
            ahead = light[low - part:low]
            if self._rises(light, low) and np.abs(light[low]).max() < 0.6 * np.abs(ahead).max():
                next_one = colours[low + 2 * self.edge:low + 2 * self.edge + part]
                lane = (colours - light)[low - part:low]
                if len(next_one) and (like(colours[low - part:low - self.edge], self.skip, lane[self.edge:]) > 0.5) != (
                    like(next_one, self.skip, lane[:len(next_one)]) > 0.5
                ):
                    return low
        return None

    def _rises(self, light: np.ndarray, edge: int) -> bool:
        return bool(np.abs(light[edge + self.edge]).max() > np.abs(light[edge]).max() + _CONTRAST / 2)

    def _measure(self, now: float, heads: list[list[float]]) -> None:
        """Speed from the way each front made over a time too short for the next note to take its place."""
        usual = self.speed if now - self._fit_at < 1.0 else None
        base = min(max(_BASE_S, _BASE_PX / usual), 0.3) if usual else _BASE_S
        past = next((h for h in reversed(self._heads) if now - h[0] >= base), None)
        self._heads.append((now, heads))
        if past is None or now - past[0] > base + 0.03:
            return
        took = now - past[0]
        for lane, ys in enumerate(heads):
            before = past[1][lane]
            for y in ys:
                if any(abs(old - y) < 1.5 for old in before):
                    continue  # stands still
                ways = [old - y for old in before if old > y and (usual is None or 0.5 < (old - y) / (usual * took) < 2)]
                if ways:
                    self._speeds.append((now, min(ways) / took))
        recent = [speed for at, speed in self._speeds if now - at < 0.15][-_VOTES:]
        if len(recent) >= 4:
            speed = float(np.median(recent))
            if usual is not None or np.mean(np.abs(np.array(recent) / speed - 1) < 0.3) > 0.7:  # not a light that jumps about
                self.speed = speed

    def _follow(self, lane: int, now: float, found: list[tuple[float, float | None]], looks: list[Any], glare: np.ndarray) -> None:
        speed = self.speed or 1.0
        old = self.notes[lane]
        free = [note for note in old if not note.pressed]
        new: list[_Note] = []
        for (head, back), look in zip(found, looks):
            due = now + (head + self.blind) / speed
            note = min(free, key=lambda n: abs(n.y - speed * (now - n.at) - head), default=None)
            if note is not None and abs(note.y - speed * (now - note.at) - head) <= 4 + 0.5 * speed * min(now - note.at, 0.02):
                free.remove(note)
                note.missed = 0
                note.due = due if abs(due - note.due) > 0.015 else note.due + 0.4 * (due - note.due)
                note.y, note.at = head, now
            else:
                note = _Note(head, now, head, now, due)
                new.append(note)
            note.looks += 1
            note.look = note.look + (look - note.look) / note.looks
            if back is not None and (note.end is None or head >= self.edge):  # else no lane is left in front to compare it with
                self._ends(note, now, back)
            way, took = note.first_y - note.y, now - note.first_at
            far = 6 * self.edge
            # What comes up only right at the line is a word, a spark or the light of a hit, once there have been hits. A line is none
            late = lane < len(self._past) and note.first_y <= self.blind and (self._playing or self._phrase)
            if not note.moving and not late and note.looks >= 4 and way >= far and 0.6 < way / (speed * took) < 1.6:
                note.moving = True
            if note.moving:
                self._fit_at = now
            if note.moving and lane < len(self._past):
                self.last_note_at = now
                if back is not None and head >= self.edge:
                    self._least = min(self._least or back - head, back - head)
        for note in free:
            here = round(note.y - speed * (now - note.at))
            near = [n for n in old + new if n.at == now and abs(n.y - here) < 4 * self.edge]
            gone = 0 <= here < len(glare) - self.edge and (glare[here:here + self.edge].max() <= _CONTRAST / 2 or any(n.moving for n in near))
            note.missed = note.missed + 1 if gone else 0
            if note.moving and note.missed == 3:
                for one in near:  # the same note, which pictures at uneven times have put a little elsewhere
                    one.moving = True
            note.unseen += here >= 0
        # A note of the partner stays until its end is known
        keep = [n for n in old if n.missed < 3 and n.unseen < 3 + n.looks and (now - n.at < 0.06 or n.moving)
                and not (n.pressed and n is not self._down[lane])
                and now - (n.end or now if n.heard else n.due) < _LATE_S + (0 if not n.pressed else MAX_PLAY_S)]
        self.notes[lane] = sorted(keep + new, key=lambda n: n.due)  # one step, for `due` in the other thread

    def due(self, now: float) -> list[tuple[int, bool]]:
        """The keys to press (True) or let go (False). `now` already includes the delay of screen and game."""
        out: list[tuple[int, bool]] = []
        *lanes, lines = self.notes
        if self.skip is not None:
            self._listen(now, lanes, lines)
        for lane, notes in enumerate(lanes):
            coming = next((n for n in self._asked[lane] + notes if n.moving and not n.pressed and not self._partners(n)
                           and n.due > self._last_due[lane] + 0.03), None)
            held = self._down[lane]
            if held is not None:
                up_at = max(self._down_at[lane] + _TAP_S, held.end if held.end is not None else float("inf"))
                if coming is not None:
                    up_at = min(up_at, max(self._down_at[lane] + 0.012, coming.due - _GAP_S))
                if now >= up_at:
                    out.append((lane, False))
                    self._down[lane] = None
            elif coming is not None and coming.due <= now:
                coming.pressed = self._answered = True
                self._last_due[lane] = coming.due
                self._playing = True
                if now - coming.due <= _LATE_S:
                    out.append((lane, True))
                    self._down[lane], self._down_at[lane] = coming, now
        return out

    def _partners(self, note: _Note) -> bool:
        return self.skip is not None and note.look > 1 / 3  # a note may run from one colour into another

    def _listen(self, now: float, lanes: list[list[_Note]], lines: list[_Note]) -> None:
        """Remember what the partner plays, and turn the lines that ask for it into notes."""
        his = sorted(((lane, n) for lane, notes in enumerate(lanes) for n in notes if n.moving and not n.heard and self._partners(n)),
                     key=lambda one: one[1].due)
        for lane, note in his:
            if note.due <= now:
                note.heard = True
                if self._answered:
                    self._phrase.clear()
                    self._answered, self._since = False, note.due
                self._phrase.append((lane, note))
                self._echo = None
        more = next((n.due for _, n in his if not n.heard), float("inf"))
        for line in lines:
            if not line.moving or line.heard or line.due > now + _TAP_S + _GAP_S:  # early enough to let go of the same key
                continue
            line.heard = True
            light = 0.3 * np.abs(line.look).max()
            alike = [(at, asked) for at, look, asked in self._came if np.abs(look - line.look).max() < light]
            asks = bool(self._phrase)
            if self._phrase:
                first, last = self._phrase[0][1].due, self._phrase[-1][1].due
                # A bar line comes before he is done, or others like it came while he played
                asks = more >= line.due + last - first + 0.03 and not any(self._since - 0.03 < at < last + 0.03 for at, _ in alike)
                if len(alike) > 1 and last - self._since <= np.median(np.diff([at for at, _ in alike])):
                    # He played too little for a bar line to fall into it: then what lines like it mostly did
                    asks = asks and sum(asked for _, asked in alike) * 2 + 1 >= sum(not asked for _, asked in alike)
            self._came.append((line.due, line.look, asks))
            if not asks:
                continue
            self._answered = True
            self.last_note_at = now
            ahead = np.array([other.due - line.due for other in lines
                              if other.moving and other.due > line.due + 0.03 and np.abs(other.look - line.look).max() < light])
            played = self._which(line.due, np.array([note.due for _, note in self._phrase]), ahead)
            if played is None:
                continue
            self._echo = line.due, played
            while self._phrase and self._phrase[0][1].due < played + 0.03:  # one line for all he played at once
                lane, note = self._phrase.popleft()
                if note.due < played - 0.03:
                    continue
                end = line.due + (note.end - note.due if note.end else 0.0)
                self._asked[lane] = [_Note(0, now, 0, now, line.due, end, moving=True)]

    def _which(self, due: float, times: np.ndarray, ahead: np.ndarray) -> float | None:
        """When the partner played what a line asks for. `times`: what is left of his phrase, `ahead`: the lines behind this one.

        None: it is the line before once more, lost and found again.
        """
        # shortcut: lines are taken to come in the partner's own tempo, compare the ratios of the times if a game changes it
        # 0.03 s is two pictures, which uneven ones may be off by. What is off by less than `_LATE_S` is still a hit
        if self._echo:
            was, played = self._echo
            if due - was < 0.35 * (times[0] - played):  # nearer to the line before than to the next one, even if its time is a little off
                return None
            # What comes next, unless the time since then says clearly that a line was lost
            off = np.abs(times - played - (due - was))
            return float(times[off.argmin() if off.min() < off[0] / 3 and off[0] > _LATE_S else 0])
        ahead = ahead[ahead < times[-1] - times[0] + 0.1]  # what comes later asks for his next phrase
        if not len(ahead):
            return float(times[0])
        # The lines in sight have the rhythm of the phrase. It may begin later than thought, after what he played along with the player
        ways = ahead[:, None] * np.linspace(0.9, 1.1, 9)  # what is still far comes earlier or later if the speed is a little off
        off = np.array([np.abs(ways[..., None] - times + at).min(axis=2).clip(max=0.15).mean(axis=0).min() for at in times])
        return float(times[np.argmax(off <= off.min() + 0.03)])


def play_lanes(
    lanes: int,
    rows: int,
    look: Callable[[], np.ndarray],
    send: Callable[[list[tuple[int, bool]]], None],
    alive: Callable[[], bool],
    *,
    lead_s: float,
    skip: tuple[int, int, int] | None = None,
) -> None:
    """Play until the song is over or `alive` says stop. `look` returns a strip for `LaneReader.see`, `skip` is a partner's colour.

    `lead_s`: how much earlier than on the screen the keys go down, for the time the game and the screen take.
    """
    reader = LaneReader(lanes, rows, skip)
    down: set[int] = set()
    started = time.perf_counter()

    def act(now: float) -> bool:
        keys = reader.due(now + lead_s)
        if keys:
            down.update(lane for lane, press in keys if press)
            send(keys)
            down.difference_update(lane for lane, press in keys if not press)
        return now < (reader.last_note_at or started + IDLE_S) + IDLE_S  # the song may still have to load

    try:
        run(lambda: reader.see(time.perf_counter(), look()), act, alive)
    finally:
        for lane in down:
            with suppress(RuntimeError):  # The other keys must still come up
                send([(lane, False)])
    if reader.last_note_at is None and alive():
        raise RuntimeError(
            f"no notes came down these lanes for {2 * IDLE_S:g} s: check FROM_Y, LINE_Y and each lane's X against the screen, "
            "and run the game in a window or borderless window"
        )


def run(look: Callable[[], None], act: Callable[[float], bool], alive: Callable[[], bool]) -> None:
    """Call `look` in its own thread as often as the screen allows, and `act` here about every millisecond.

    Apart, because reading the screen waits for its next refresh, up to 17 ms. Ends when `act` returns False.
    """
    done = threading.Event()
    failed: list[Exception] = []

    def watch() -> None:
        try:
            while not done.is_set():
                look()
                time.sleep(0.0005)
        except Exception as exc:
            failed.append(exc)

    watcher = threading.Thread(target=watch, daemon=True)
    switch = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)  # or `act` would wait up to 5 ms for the other threads
    end = time.perf_counter() + MAX_PLAY_S
    watcher.start()
    try:
        # A song must not keep a closed app running
        while alive() and not failed and threading.main_thread().is_alive() and time.perf_counter() < end:
            if not act(time.perf_counter()):
                break
            time.sleep(0.001)
    finally:
        done.set()
        watcher.join(1.0)
        sys.setswitchinterval(switch)
    if failed:
        raise failed[0]
