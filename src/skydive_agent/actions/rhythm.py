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
from typing import Callable

import numpy as np

MAX_PLAY_S = 600.0
IDLE_S = 12.0  # no note for this long: the song is over
_LEARN_S = 0.4  # how long the empty lanes are watched
_CONTRAST = 30.0  # of 255: a note's edge stands out at least this much
_TAP_S = 0.035  # a game that reads the keys 60 times a second must see each press and each gap
_GAP_S = 0.018
_LATE_S = 0.08
_BASE_S = 0.04  # speed is measured over this long: shorter than two notes in one lane are apart
_VOTES = 40


@dataclass(eq=False)
class _Note:
    y: float  # pixels from the line to the edge that arrives first, when last seen
    at: float
    first_y: float
    first_at: float
    due: float
    end: float | None = None  # when the other edge arrives. None = not in sight yet
    moving: bool = False  # seen running with the others, unlike a light or a line that stands still
    pressed: bool = False


class LaneReader:
    """`see` takes what the lanes look like now, `due` says which keys go down or up by now. Times are in seconds."""

    def __init__(self, lanes: int, rows: int) -> None:
        self.blind = max(8, round(rows * 0.12))  # next to the line, where the game flashes on every hit
        self.edge = max(3, round(rows * 0.004))  # an edge may be this soft
        self.thin = max(4, round(rows * 0.007))  # thinner than any note: a bar line
        self.speed: float | None = None  # pixels per second
        self.last_note_at: float | None = None
        self.notes: list[list[_Note]] = [[] for _ in range(lanes)]
        self._empty: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self._seen: deque[tuple[float, np.ndarray]] = deque(maxlen=13)
        self._busy_at = float("-inf")
        self._playing = False
        self._heads: deque[tuple[float, list[list[float]]]] = deque(maxlen=64)
        self._speeds: deque[tuple[float, float]] = deque(maxlen=64)
        self._down: list[_Note | None] = [None] * lanes
        self._down_at = [0.0] * lanes
        self._last_due = [float("-inf")] * lanes

    def see(self, now: float, strip: np.ndarray) -> None:
        """`strip[i, lane]` is the RGB colour `i` pixels before the line."""
        strip = strip[self.blind:].astype(np.float32)
        self._learn(now, strip)
        if self._empty is None or self._last is not None and np.array_equal(strip, self._last):
            return  # The game draws less often than the screen is read: notes would seem to stop and jump
        self._last = strip
        light = strip - self._empty
        step = np.abs(light[self.edge:] - light[:-self.edge]).max(axis=2)
        found = [self._find(light[:, lane], step[:, lane], self._passing(lane, now), now) for lane in range(len(self.notes))]
        self._measure(now, [[head for head, _ in notes] for notes in found])
        if self.speed is not None:
            for lane, notes in enumerate(found):
                self._follow(lane, now, notes)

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
            self.notes = [[] for _ in self.notes]
        elif len(self._seen) == self._seen.maxlen and now - self._busy_at >= _LEARN_S:
            self._empty = np.median(np.stack([seen for _, seen in self._seen]), axis=0)
            self._seen.clear()

    def _passing(self, lane: int, now: float) -> _Note | None:
        """The note whose front has left the strip and whose rest is still in it."""
        for note in reversed(self.notes[lane]):
            if note.moving and self.speed and note.y - self.speed * (now - note.at) <= 0:
                return note if note.end is None or (note.end - now) * self.speed > self.blind - 4 * self.edge else None
        return None

    def _find(self, light: np.ndarray, step: np.ndarray, passing: _Note | None, now: float) -> list[tuple[float, float | None]]:
        """Front and back of all notes that are whole or still coming, from the line outwards. Sets when `passing` ends."""
        pos = 0
        notes: list[tuple[float, float | None]] = []
        edges = np.flatnonzero(step > _CONTRAST)
        if passing is not None and self.speed:
            if passing.end is not None:
                pos = round((passing.end - now) * self.speed - self.blind)
                near = edges[np.abs(edges + self.edge - pos) < max(3 * self.edge, 0.03 * self.speed)] + self.edge
                if len(near) and pos > self.edge:
                    pos = int(near[np.argmin(np.abs(near - pos))])
            elif now < passing.due:
                return []  # Its bright front may look like the whole of it
            elif np.abs(light[:self.edge]).max() >= _CONTRAST / 2:
                if len(edges):
                    pos = int(edges[0]) + self.edge
                elif np.abs(light).max(axis=1).min() >= _CONTRAST / 2:
                    return []  # The light of a pressed key fades out before the far end, a long note does not
            passing.end = now + (pos + self.blind) / self.speed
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
            rise = np.abs(light[low:low + 2 * self.edge + 1] - lane).max(axis=1)
            head = low + int(np.argmax(rise >= rise.max() / 2))
            # Behind the note the lane has the same light on it as before it, or less
            rest = light[head + 1:]
            share = np.clip(rest @ lane / max(1.0, float(lane @ lane)), 0, 1)
            back = np.flatnonzero(np.abs(rest - share[:, None] * lane).max(axis=1) <= _CONTRAST / 2)
            if not len(back):
                notes.append((float(head), None))
                return notes
            pos = head + 1 + int(back[0])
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

    def _rises(self, light: np.ndarray, edge: int) -> bool:
        return bool(np.abs(light[edge + self.edge]).max() > np.abs(light[edge]).max() + _CONTRAST / 2)

    def _measure(self, now: float, heads: list[list[float]]) -> None:
        """Speed from the way each front made over a time too short for the next note to take its place."""
        past = next((h for h in reversed(self._heads) if now - h[0] >= _BASE_S), None)
        self._heads.append((now, heads))
        if past is None or now - past[0] > 0.07:
            return
        for lane, ys in enumerate(heads):
            before = past[1][lane]
            for y in ys:
                if any(abs(old - y) < 1.5 for old in before):
                    continue  # stands still
                way = min((old - y for old in before if old > y), default=0.0)
                if way:
                    self._speeds.append((now, way / (now - past[0])))
        recent = [speed for at, speed in self._speeds if now - at < 0.15][-_VOTES:]
        if len(recent) >= 4:
            self.speed = float(np.median(recent))

    def _follow(self, lane: int, now: float, found: list[tuple[float, float | None]]) -> None:
        speed = self.speed or 1.0
        old = self.notes[lane]
        free = [note for note in old if not note.pressed]
        new: list[_Note] = []
        for head, back in found:
            due = now + (head + self.blind) / speed
            note = min(free, key=lambda n: abs(n.y - speed * (now - n.at) - head), default=None)
            if note is not None and abs(note.y - speed * (now - note.at) - head) <= 4 + 0.5 * speed * min(now - note.at, 0.02):
                free.remove(note)
                note.due = due if abs(due - note.due) > 0.015 else note.due + 0.4 * (due - note.due)
                note.y, note.at = head, now
            else:
                note = _Note(head, now, head, now, due)
                new.append(note)
            if back is not None:
                note.end = now + (back + self.blind) / speed
            way, took = note.first_y - note.y, now - note.first_at
            if not note.moving and way >= 6 and 0.6 < way / (speed * took) < 1.6:
                note.moving = True
            if note.moving:
                self.last_note_at = now
        keep = [n for n in old if (now - n.at < 0.06 or n.moving) and not (n.pressed and n is not self._down[lane])
                and now - n.due < _LATE_S + (0 if not n.pressed else MAX_PLAY_S)]
        self.notes[lane] = sorted(keep + new, key=lambda n: n.due)  # one step, for `due` in the other thread

    def due(self, now: float) -> list[tuple[int, bool]]:
        """The keys to press (True) or let go (False). `now` already includes the delay of screen and game."""
        out: list[tuple[int, bool]] = []
        for lane, notes in enumerate(self.notes):
            coming = next((n for n in notes if n.moving and not n.pressed and n.due > self._last_due[lane] + 0.03), None)
            held = self._down[lane]
            if held is not None:
                up_at = max(self._down_at[lane] + _TAP_S, held.end if held.end is not None else float("inf"))
                if coming is not None:
                    up_at = min(up_at, max(self._down_at[lane] + 0.012, coming.due - _GAP_S))
                if now >= up_at:
                    out.append((lane, False))
                    self._down[lane] = None
            elif coming is not None and coming.due <= now:
                coming.pressed = True
                self._last_due[lane] = coming.due
                self._playing = True
                if now - coming.due <= _LATE_S:
                    out.append((lane, True))
                    self._down[lane], self._down_at[lane] = coming, now
        return out


def play_lanes(
    lanes: int,
    rows: int,
    look: Callable[[], np.ndarray],
    send: Callable[[list[tuple[int, bool]]], None],
    alive: Callable[[], bool],
    *,
    lead_s: float,
) -> None:
    """Play until the song is over or `alive` says stop. `look` returns a strip for `LaneReader.see`.

    `lead_s`: how much earlier than on the screen the keys go down, for the time the game and the screen take.
    """
    reader = LaneReader(lanes, rows)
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
