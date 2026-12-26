"""Play osu! (the circle clicking mode): what to hit is in the beatmap file, when to hit it is on the screen.

Distances in a beatmap are in osu! pixels: the playfield is 512 x 384 of them, the whole window is 480 high.
"""

from __future__ import annotations

import difflib
import math
import os
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rhythm import run

_MAGIC = b"osu file format v"
_STACK_PX = 3.0
_WAIT_S = 30.0  # for the song to load, on top of how long it takes until its first hit


@dataclass
class Hit:
    kind: str  # "circle", "slider" or "spinner"
    start: float  # seconds into the song
    end: float
    path: np.ndarray  # the way the ball goes, (points, 2); one point for a circle
    spans: int = 1  # how many times it goes along it, there and back
    stack: int = 0  # hits on the same place are drawn as a pile

    def at(self, now: float) -> np.ndarray:
        """Where the cursor belongs while this is being hit."""
        if self.kind == "spinner":
            turn = 2 * math.pi * 7 * (now - self.start)
            return self.path[0] + 60 * np.array([math.cos(turn), math.sin(turn)])
        if len(self.path) == 1 or self.end <= self.start:
            return self.path[0]
        way = min(1.0, max(0.0, (now - self.start) / (self.end - self.start))) * self.spans
        way = way % 2 if way % 2 <= 1 else 2 - way % 2
        lengths = _lengths(self.path)
        return np.array([np.interp(way * lengths[-1], lengths, self.path[:, axis]) for axis in (0, 1)])


@dataclass
class Beatmap:
    name: str
    preempt: float  # seconds from when a hit appears to when it is due
    radius: float
    hits: list[Hit]


def _lengths(path: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])


# ---- the beatmap file ----


def beatmap_files() -> Iterator[Path]:
    """All files that may be beatmaps, of osu! (lazer) and of osu! (stable)."""
    lazer = Path(os.environ.get("APPDATA", "")) / "osu"
    with_path = lazer / "storage.ini"  # there when the user has moved the library
    if with_path.is_file():
        for line in with_path.read_text("utf-8", "replace").splitlines():
            if line.partition("=")[0].strip() == "FullPath":
                lazer = Path(line.partition("=")[2].strip())
    yield from (lazer / "files").glob("*/*/*")
    yield from (Path(os.environ.get("LOCALAPPDATA", "")) / "osu!" / "Songs").glob("*/*.osu")


def find_beatmap(name: str) -> Path:
    """The beatmap that `name` ("Title [Difficulty]", with the mapper if needed) is about."""

    def plain(text: str) -> str:
        return "".join(c for c in text.casefold() if c.isalnum())

    wanted = plain(name)
    found: list[tuple[int, str, float, Path]] = []
    known: dict[str, str] = {}
    # shortcut: opens every file of the library, keep an index when someone with tens of thousands of maps has to wait
    for path in beatmap_files():
        try:
            with open(path, "rb") as file:
                if _MAGIC not in (start := file.read(32)):
                    continue
                about = (start + file.read()).partition(b"[HitObjects]")[0].decode("utf-8", "replace")
        except OSError:
            continue
        fields = dict(line.split(":", 1) for line in about.splitlines() if ":" in line)
        value = {key: text.strip() for key, text in fields.items()}
        if value.get("Mode", "0") != "0":
            continue
        version, title = value.get("Version", ""), value.get("Title", "")
        known[plain(title + version)] = f"{title} [{version}]"
        names = (plain(title), plain(value.get("TitleUnicode", "")))
        # The difficulty's name must be there besides the title: a "Spice" of "SpiceTrousle" is not meant by its "Easy"
        titles = [t for t in names if t and t in wanted and plain(version) in wanted.replace(t, " ", 1)]
        if titles:
            creator = value.get("Creator", "")
            fit = 2 * len(plain(version)) + max(map(len, titles)) + 1000 * (plain(creator) in wanted)
            found.append((fit, creator, path.stat().st_mtime, path))
    if not found:
        near = [known[key] for key in difflib.get_close_matches(wanted, known, 5, 0.5)]
        raise RuntimeError(
            f"no osu! beatmap named {name!r} on this PC" + (f": did you mean {' or '.join(near)}?" if near else "")
        )
    best = [entry for entry in found if entry[0] == max(found)[0]]
    creators = sorted({creator for _, creator, _, _ in best})
    if len(creators) > 1:
        raise RuntimeError(f"several beatmaps are named {name!r}: add the mapper, one of {', '.join(creators)}")
    return max(best, key=lambda entry: entry[2])[3]  # osu! keeps the older versions of a map for a while


def read_beatmap(text: str) -> Beatmap:
    lines = [line.strip() for line in text.lstrip("\ufeff").splitlines()]
    sections: dict[str, list[str]] = {}
    for line in lines[1:]:
        if line.startswith("[") and line.endswith("]"):
            now = sections.setdefault(line[1:-1], [])
        elif line and sections and not line.startswith("//"):
            now.append(line)
    file_version = int("".join(c for c in lines[0].rpartition("v")[2] if c.isdigit()) or 14)

    def values(section: str) -> dict[str, str]:
        return {key.strip(): value.strip() for key, _, value in (line.partition(":") for line in sections.get(section, []))}

    general, difficulty, meta = values("General"), values("Difficulty"), values("Metadata")
    if general.get("Mode", "0") != "0":
        raise RuntimeError("this is not a beatmap for the circle clicking mode")
    rate = float(difficulty.get("ApproachRate", difficulty.get("OverallDifficulty", 5)))
    preempt = (1200 + 120 * (5 - rate) if rate < 5 else 1200 - 150 * (rate - 5)) / 1000
    radius = 32 * (1 - 0.7 * (float(difficulty.get("CircleSize", 5)) - 5) / 5)

    beats: list[tuple[float, float]] = []  # (ms, ms per beat)
    speeds: list[tuple[float, float]] = []  # (ms, times the usual slider speed)
    for line in sections.get("TimingPoints", []):
        part = line.split(",")
        at, beat = float(part[0]), float(part[1])
        inherited = len(part) > 6 and part[6].strip() == "0"
        if not inherited and beat > 0:
            beats.append((at, min(60000.0, max(6.0, beat))))
        speeds.append((at, min(10.0, max(0.1, -100 / beat)) if beat < 0 else 1.0))

    def current(points: list[tuple[float, float]], at: float, otherwise: float) -> float:
        return next((value for since, value in reversed(points) if since <= at), otherwise)

    hits: list[Hit] = []
    for line in sections.get("HitObjects", []):
        part = line.split(",")
        here = np.array([float(int(float(part[0]))), float(int(float(part[1])))])
        start, kind = float(part[2]), int(part[3])
        if kind & 2:
            spans = max(1, int(part[6]))
            length = float(part[7]) if len(part) > 7 else 0.0
            path = _slider_path(here, part[5], length if math.isfinite(length) else 0.0)
            beat = current(beats, start, beats[0][1] if beats else 1000.0)
            speed = 100 * float(difficulty.get("SliderMultiplier", 1.4)) * current(speeds, start, 1.0) / beat
            hits.append(Hit("slider", start, start + spans * _lengths(path)[-1] / speed, path, spans))
        elif kind & 8:
            hits.append(Hit("spinner", start, max(start, float(part[5])), np.array([[256.0, 192.0]])))
        elif kind & 1:
            hits.append(Hit("circle", start, start, here[None]))
    hits.sort(key=lambda hit: hit.start)
    if not hits:
        raise RuntimeError("this beatmap is empty")
    if file_version >= 6:  # shortcut: older maps pile up in another way, a few px off in the few that do so
        _pile_up(hits, int(preempt * 1000) * float(general.get("StackLeniency", 0.7)))
    for hit in hits:
        hit.path = hit.path - hit.stack * radius / 10
        hit.start, hit.end = hit.start / 1000, hit.end / 1000
    return Beatmap(f"{meta.get('Title', '?')} [{meta.get('Version', '?')}]", preempt, radius, hits)


def _slider_path(here: np.ndarray, text: str, length: float) -> np.ndarray:
    points, parts = [here], []
    for word in text.split("|"):
        if word[:1].isalpha():
            parts.append((word[0].upper(), 0 if len(points) == 1 else len(points)))
        else:
            x, _, y = word.partition(":")
            points.append(np.array([float(int(float(x))), float(int(float(y)))]))
    way: list[np.ndarray] = [here]
    for i, (kind, first) in enumerate(parts):
        until = parts[i + 1][1] + 1 if i + 1 < len(parts) else len(points)
        way.extend(_curve(kind, np.array(points[first:until])))
    path = np.array([p for i, p in enumerate(way) if i == 0 or not np.array_equal(p, way[i - 1])])
    lengths = _lengths(path)
    if length <= 0 or len(path) < 2:
        return path
    if length > lengths[-1]:  # goes on straight ahead
        step = path[-1] - path[-2]
        return np.vstack([path, path[-1] + step / np.hypot(*step) * (length - lengths[-1])])
    end = [np.interp(length, lengths, path[:, axis]) for axis in (0, 1)]
    return np.vstack([path[lengths < length], end])


def _curve(kind: str, points: np.ndarray) -> list[np.ndarray]:
    t = np.linspace(0, 1, 65)[:, None]
    if kind == "P" and len(points) == 3:
        arc = _arc(points)
        if arc is not None:
            return list(arc)
    if kind == "C":
        way = []
        for i in range(len(points) - 1):
            b, c = points[i], points[i + 1]
            a = points[i - 1] if i else b
            d = points[i + 2] if i + 2 < len(points) else 2 * c - b
            way.extend(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
        return way
    if kind == "L" or kind == "P" and len(points) == 3:
        return list(points)
    way, first = [], 0
    for i in range(1, len(points) + 1):
        if i < len(points) - 1 and not np.array_equal(points[i], points[i - 1]) or i == len(points) - 1:
            continue
        curve = [np.repeat(point[None], len(t), axis=0) for point in points[first:i]]  # a doubled point ends a curve
        while len(curve) > 1:
            curve = [a + (b - a) * t for a, b in zip(curve, curve[1:])]
        way.extend(curve[0])
        first = i
    return way


def _arc(points: np.ndarray) -> np.ndarray | None:
    """The part of a circle through three points, in their order. None: they are on one line."""
    a, b, c = points
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(cross) < 1e-3:
        return None
    ab, ac = b - a, c - a
    center = a + np.array([ac[1] * (ab @ ab) - ab[1] * (ac @ ac), ab[0] * (ac @ ac) - ac[0] * (ab @ ab)]) / (2 * cross)
    first, last = (math.atan2(*(p - center)[::-1]) for p in (a, c))
    turn = (last - first) % (2 * math.pi) if cross > 0 else -((first - last) % (2 * math.pi))
    angles = first + np.linspace(0, turn, 129)
    return center + np.hypot(*(a - center)) * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _pile_up(hits: list[Hit], threshold: float) -> None:
    """Like `OsuBeatmapProcessor.applyStacking` in ppy/osu. Times are still in ms."""

    def near(a: np.ndarray, b: np.ndarray) -> bool:
        return math.dist(a, b) < _STACK_PX

    def last(hit: Hit) -> np.ndarray:
        return hit.path[-1] if hit.spans % 2 else hit.path[0]

    for i in range(len(hits) - 1, 0, -1):
        top = hits[i]
        if top.stack or top.kind == "spinner":
            continue
        circle = top.kind == "circle"
        for n in range(i - 1, -1, -1):
            under = hits[n]
            if under.kind == "spinner":
                continue
            if int(top.start) - int(under.end if circle else under.start) > threshold:
                break
            if circle and under.kind == "slider" and near(last(under), top.path[0]):
                lower = top.stack - under.stack + 1
                for hit in hits[n + 1 : i + 1]:
                    if near(last(under), hit.path[0]):
                        hit.stack -= lower
                break
            if near(under.path[0] if circle else last(under), top.path[0]):
                under.stack = top.stack + 1
                top = under


# ---- the song's time, from the screen ----

_BIN = 1.02  # each step outwards in a picture of a ring is 2% further away
_BINS = 72  # up to 4 times the radius of a hit
_THICK = 4  # steps: more than the ring's thickness
_ANGLES = 40
_USUAL = 0.2
_SEEN = 12  # how much brighter than what is around it a ring is, of 255


_Fit = tuple[float, float, float, list[tuple[float, float]]]  # score, began, ring, (start - time, size) of rings


class RingWatch:
    """Finds the song's time from the rings that close in on the hits: they start at 4 times their size.

    The size of a ring differs a little between skins, so it is measured too.
    """

    def __init__(self, beatmap: Beatmap, width: int, height: int) -> None:
        self.map = beatmap
        self.scale = min(height / 480, width / 640)
        self.zero = np.array([width / 2 - 256 * self.scale, height / 2 - 184 * self.scale])
        self.size = (width, height)
        self.began: float | None = None  # when the song's time was 0; None until it is known
        self.ring = 1.0  # size of a ring that has closed, in radii of a hit
        self.unseen = 0  # hits in a row whose rings should have been there
        self._pixels: dict[int, np.ndarray] = {}
        first = next((hit.start for hit in beatmap.hits if hit.kind != "spinner"), None)
        if first is None:
            raise RuntimeError(f"{beatmap.name} has only spinners")
        # shortcut: only the start of a song is recognized, compare with all of it if songs must be joined later
        self._early = [i for i, hit in enumerate(beatmap.hits) if hit.kind != "spinner" and hit.start < first + 6][:40]
        self.first = first
        self._starts = np.array([beatmap.hits[i].start for i in self._early])
        self._past: deque[tuple[float, np.ndarray]] = deque(maxlen=40)
        self._sizes: deque[tuple[float, float]] = deque(maxlen=600)
        self._last: np.ndarray | None = None
        self._judged = 0
        self._found: set[int] = set()

    def _rings(self, picture: np.ndarray, hits: list[int]) -> np.ndarray:
        """For each hit and distance from it: how much a circle there stands out (`picture` is BGRX)."""
        width, height = self.size
        for i in hits:
            if i not in self._pixels:
                x, y = self.zero + self.map.hits[i].path[0] * self.scale
                far = self.map.radius * self.scale * _BIN ** np.arange(_BINS)
                angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
                edge = 3 * self.map.radius * self.scale  # rings go past the window's edges: use the angles that do not
                inside = [a for a in angles if 0 <= x + edge * np.cos(a) < width and 0 <= y + edge * np.sin(a) < height]
                chosen = np.array(inside or list(angles))[np.linspace(0, len(inside or angles) - 1, _ANGLES).astype(int)]
                column = np.clip(x + far * np.cos(chosen)[:, None], 0, width - 1).astype(np.intp)
                row = np.clip(y + far * np.sin(chosen)[:, None], 0, height - 1).astype(np.intp)
                self._pixels[i] = row * width + column
        seen = picture.reshape(-1, 4)[np.stack([self._pixels[i] for i in hits])][..., :3].max(axis=-1).astype(np.float32)
        out = np.zeros((len(hits), _BINS), np.float32)
        beside = np.maximum(seen[..., : -2 * _THICK], seen[..., 2 * _THICK :])
        out[:, _THICK:-_THICK] = np.median(seen[..., _THICK:-_THICK] - beside, axis=1)
        return out

    def _bin(self, start: float | np.ndarray, song: float | np.ndarray, ring: float) -> np.ndarray:
        """Where in `_rings` the ring of a hit is."""
        return np.log(np.maximum(0.1, ring * (1 + 3 * (start - song) / self.map.preempt))) / math.log(_BIN)

    def see(self, now: float, picture: np.ndarray) -> None:
        if self.began is None:
            self._search(now, picture)
        else:
            self._track(now, picture)

    def _search(self, now: float, picture: np.ndarray) -> None:
        rings = self._rings(picture, self._early)
        if self._past and np.array_equal(rings, self._past[-1][1]):
            return  # The game draws less often than the screen is read
        self._past.append((now, rings))
        while now - self._past[0][0] > 0.35:
            self._past.popleft()
        if now - self._past[0][0] < 0.15 or len(self._past) < 6:
            return
        times = np.array([at for at, _ in self._past])[:, None]
        past = np.stack([seen for _, seen in self._past])  # (pictures, hits, bins)
        best: _Fit | None = None
        peaks = rings[:, 12:58].argmax(axis=1) + 12
        clear = rings[np.arange(len(rings)), peaks]
        for hit in np.argsort(-clear)[:8]:
            peak = peaks[hit]
            if clear[hit] < _SEEN:
                break
            for ring in (0.92, 0.96, 1.0, 1.04, 1.08):
                began = now - self._starts[hit] + (_BIN**peak / ring - 1) * self.map.preempt / 3
                found = self._check(times, past, began, ring)
                if found and (best is None or found[0] > best[0]):
                    best = found
        if best is not None:
            _, self.began, self.ring, sizes = best
            self._sizes.extend(sizes)
            self._judged = int(np.searchsorted([hit.start for hit in self.map.hits], now - self.began))

    def _check(self, times: np.ndarray, past: np.ndarray, began: float, ring: float) -> _Fit | None:
        """How well the last pictures fit a song that `began` then, a better guess of it, and what it is based on."""
        score = 0.0
        for around in (3, 2):
            where = self._bin(self._starts, times - began, ring)  # (pictures, hits)
            due = (where > 12) & (where < 58)
            if not due.any():
                return None
            shot, hit = np.nonzero(due)
            middle = np.rint(where[due]).astype(int)
            near = past[shot, hit][np.arange(len(shot))[:, None], middle[:, None] + np.arange(-around, around + 1)]
            seen = near.max(axis=1) > _SEEN
            # Nearly all rings that belong there must be there, at two places, or the very first one for most of its way
            places = [i for i in np.unique(hit[seen]) if np.count_nonzero(seen & (hit == i)) >= 5]
            points = {tuple(np.rint(self.map.hits[self._early[i]].path[0] / 20)) for i in places}
            clear = where[due] < 46  # further out they are still fading in
            score = float(seen[clear].mean()) if np.count_nonzero(clear) >= 4 else 0.0
            first = times[shot[seen & (hit == 0)], 0]
            if score < 0.8 or len(points) < 2 and (not len(first) or np.ptp(first) < 0.3 * self.map.preempt):
                return None
            shot, hit = shot[seen], hit[seen]
            size = self._size(past[shot, hit], (middle + near.argmax(axis=1) - around)[seen])
            ahead = self._starts[hit] - times[shot, 0]
            ring, began = self._fit(ahead, size)
            if not 0.85 < ring < 1.15:
                return None
        return score * len(size), began, ring, list(zip(ahead, size))

    @staticmethod
    def _size(rings: np.ndarray, peak: np.ndarray) -> np.ndarray:
        """The exact size of the ring found at `peak` in each row, in radii of a hit."""
        a, b, c = (rings[np.arange(len(rings)), peak + side] for side in (-1, 0, 1))
        bend = np.minimum(a - 2 * b + c, -1e-3)
        return _BIN ** (peak + np.clip(0.5 * (a - c) / bend, -0.5, 0.5))

    def _fit(self, ahead: np.ndarray, size: np.ndarray) -> tuple[float, float]:
        """The size of a closed ring and when the song began, from rings of hits that start at `ahead` + when it began."""
        # size = ring * (1 + 3 * ahead / preempt) + (ring * began) * 3 / preempt
        slope = 3 / self.map.preempt
        rows = np.stack([1 + slope * ahead, np.full(len(ahead), slope)], axis=1) / size[:, None]
        # A few pictures of one ring do not tell its speed well: lean on the usual size, 1.03
        rows, ones = np.vstack([rows, [_USUAL, 0]]), np.append(np.ones(len(size)), _USUAL * 1.03)
        (ring, product), *_ = np.linalg.lstsq(rows, ones, rcond=None)
        return float(ring), float(product / ring)

    def _track(self, now: float, picture: np.ndarray) -> None:
        assert self.began is not None
        song, preempt = now - self.began, self.map.preempt
        hits = self.map.hits
        while self._judged < len(hits) and hits[self._judged].start < song:
            if hits[self._judged].kind != "spinner":
                self.unseen = 0 if self._judged in self._found else self.unseen + 1
            self._judged += 1
        near = []
        for i in range(self._judged, len(hits)):
            if hits[i].start - song > 0.65 * preempt:
                break
            if hits[i].kind != "spinner" and hits[i].start - song > 0.1 * preempt:
                near.append(i)
        if not near:
            return
        rings = self._rings(picture, near)
        if np.array_equal(rings, self._last):
            return
        self._last = rings
        for i, seen in zip(near, rings):
            middle = int(np.rint(self._bin(hits[i].start, song, self.ring)))
            peak = middle - 4 + int(seen[middle - 4 : middle + 5].argmax())
            if seen[peak] < _SEEN:
                continue
            self._found.add(i)
            self._sizes.append((hits[i].start - now, float(self._size(seen[None], np.array([peak]))[0])))
        ahead, size = np.array(self._sizes).T
        self.ring = min(1.15, max(0.85, self._fit(ahead, size)[0]))
        began = np.median((size[-60:] / self.ring - 1) * preempt / 3 - ahead[-60:])  # soon follows a game that got stuck
        self.began += 0.3 * (float(began) - self.began)


# ---- the hand ----


class Hand:
    """Where the cursor is and which of the two keys are down at each moment of the song."""

    def __init__(self, beatmap: Beatmap) -> None:
        self.hits = beatmap.hits
        self.keys: list[tuple[float, int, bool]] = []  # (song time, key, down)
        for i, hit in enumerate(self.hits):
            up = max(hit.start + 0.045, hit.end + 0.01)
            if i + 2 < len(self.hits):
                up = min(up, max(hit.start + 0.01, self.hits[i + 2].start - 0.02))  # that hit is for the same key
            self.keys += [(hit.start, i % 2, True), (up, i % 2, False)]
        self.keys.sort(key=lambda key: key[0])
        self._i = 0

    def at(self, song: float) -> np.ndarray:
        while self._i + 1 < len(self.hits) and song >= self._leave(self._i):
            self._i += 1
        hit = self.hits[self._i]
        if song >= hit.start or self._i == 0:
            return hit.at(max(song, hit.start))
        # Be there early: the game may take the key before the last step of the cursor
        left = self._leave(self._i - 1)
        way = min(1.0, max(0.0, (song - left) / max(0.001, min(0.15, 0.6 * (hit.start - left)))))
        last = self.hits[self._i - 1]
        old = last.at(min(left, max(last.start, last.end)))
        return old + (hit.at(hit.start) - old) * way * way * (3 - 2 * way)

    def _leave(self, i: int) -> float:
        """When the cursor goes on from a hit: a moment after it, for a game that is slow to read the key."""
        hit, following = self.hits[i], self.hits[i + 1].start
        return max(min(hit.end, following), min(hit.end + 0.02, hit.end + 0.3 * (following - hit.end)))


def play_osu(
    beatmap: Beatmap,
    size: tuple[int, int],
    look: Callable[[], np.ndarray],
    send: Callable[[tuple[float, float] | None, list[tuple[int, bool]]], None],
    alive: Callable[[], bool],
    *,
    lead_s: float,
) -> None:
    """Play until the map is over or `alive` says stop. `look` returns the inside of the game's window as BGRX.

    `send` moves the cursor to a point in it and presses (True) or lets go of the first or second key.
    """
    watch, hand = RingWatch(beatmap, *size), Hand(beatmap)
    started = time.perf_counter()
    down: set[int] = set()
    done, spot = 0, (0, 0)
    problem = ""

    def act(now: float) -> bool:
        nonlocal done, spot, problem
        if watch.began is None:
            if now - started > watch.first + _WAIT_S:
                problem = (
                    f"the circles of {beatmap.name} did not show up on the screen: check that this map and difficulty is "
                    "being played from its start, without mods (HD, DT, HR), and with osu! in a window or borderless"
                )
            return not problem
        if watch.unseen >= 12:
            problem = f"stopped playing {beatmap.name}: its circles are no longer on the screen (failed, paused or ended?)"
            return False
        song = now + lead_s - watch.began
        keys = []
        while done < len(hand.keys) and hand.keys[done][0] <= song:
            at, key, press = hand.keys[done]
            done += 1
            if press and song - at > 0.08:  # found out too late where the song is
                continue
            if press or key in down:
                keys.append((key, press))
                (down.add if press else down.discard)(key)
        x, y = watch.zero + hand.at(song) * watch.scale
        moved = (round(x), round(y)) != spot
        spot = (round(x), round(y))
        if moved or keys:
            send(spot if moved else None, keys)
        return done < len(hand.keys)

    try:
        run(lambda: watch.see(time.perf_counter(), look()), act, alive)
    finally:
        for key in down:
            with suppress(RuntimeError):  # The other key must still come up
                send(None, [(key, False)])
    if problem:
        raise RuntimeError(problem)
