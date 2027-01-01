"""Plays games in which a short tune is played first and a key must be pressed each time the same tune comes again.

Speech recognition makes nothing of a tune, and a model would answer seconds too late. So the notes are written down here,
from the sound alone: `Ear` turns it into notes, `Listener` remembers the tune and says when it has come again. It is the
same tune in any key, at about any speed, on any instrument, and with an accompaniment that is quieter than it.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median

import numpy as np

from .rhythm import MAX_PLAY_S

RATE = 16000  # mono PCM16
IDLE_S = 12.0  # no note for this long: the game is over
_START_S = 40.0  # ... or has not begun
_HOP = RATE // 100
_HOP_S = _HOP / RATE
_WINDOW = np.hanning(RATE // 10)  # 0.1 s: two notes next to each other are told apart down to about 130 Hz
_FFT = 8192
_PITCHES = np.arange(48, 100, 0.25)  # in semitones, 69 = 440 Hz
_PARTS = np.array([1, 2, 3, 4])  # a tone and its overtones, and how much each of them counts
_WEIGHTS = 1 / _PARTS
_BINS = (440 * 2 ** ((_PITCHES[:, None] - 69) / 12) * _PARTS * _FFT / RATE).round().astype(int).clip(max=_FFT // 2 - 1)
_HOLDS = 8  # hops: a note keeps its pitch so long. The pitch of a voice that speaks glides
_STEADY = 0.15  # semitones. With more, a crackle in the sound would hide no note, but what a voice says would often be taken for a tune
_SILENT = 1e-3  # of full scale
_QUIETER = 0.3  # of the loudest: what is below belongs to the accompaniment
_BREAK_S = 0.25  # after so much silence, what was loud before does not count any more
_STRUCK = 1.5  # times louder than `_RISE` hops before: the same note is played again
_RISE = 5

_FEWEST = 3  # notes that make a tune
_IN_TUNE = 0.12  # semitones
_ENDS_S = 0.9  # the tune to remember is over when nothing follows for so long, or longer if it is a slow one
_NEW_S = 3.0  # a pause up to this does not mean yet that another tune to remember comes
_TEMPO = (0.65, 1.5)  # the same tune can be faster or slower
_OFF_BEAT = 0.3  # of the time between two notes: so much too early or too late is still the same rhythm


@dataclass(frozen=True)
class Note:
    at: float  # seconds
    pitch: float  # semitones
    loud: float = 1.0


class Ear:
    """Writes down the melody: the loudest tone at each time, if it holds its pitch."""

    def __init__(self) -> None:
        self._sound = np.zeros(len(_WINDOW), np.float32)
        self._rest = np.zeros(0, np.float32)
        self._end: float | None = None  # of what was heard so far
        self._held: float | None = None  # the pitch of the note that sounds
        self._tones: deque[tuple[float, float]] = deque(maxlen=max(_HOLDS, _RISE + 1))  # pitch and loudness of the last hops
        self._since = 0  # hops since the note began
        self._loudest = 0.0
        self._quiet = 0  # hops

    def hear(self, at: float, pcm: bytes) -> list[Note]:
        """This was played from `at` on. Returns the notes that are sure by now."""
        sound = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        if self._end is not None and 0 < (missing := round((at - self._end) * RATE)) and missing > _HOP:
            sound = np.concatenate([np.zeros(min(missing, RATE), np.float32), sound])
        self._end = at + len(pcm) / 2 / RATE
        self._rest = np.concatenate([self._rest, sound])
        notes = []
        while len(self._rest) >= _HOP:
            self._sound = np.concatenate([self._sound[_HOP:], self._rest[:_HOP]])
            self._rest = self._rest[_HOP:]
            if (pitch := self._step(*self._tone())) is not None:
                notes.append(Note(self._end - len(self._rest) / RATE, pitch, self._tones[-1][1]))
        return notes

    def _tone(self) -> tuple[float, float]:
        """Pitch and loudness of the strongest tone at the moment."""
        heard = np.abs(np.fft.rfft(self._sound * _WINDOW, _FFT)) * (2 / _WINDOW.sum())
        parts = heard[_BINS] * _WEIGHTS
        best = int(parts.sum(axis=1).argmax())
        part = int(parts[best].argmax())  # the one that is heard best tells the pitch most exactly
        middle = _BINS[best, part]
        side = max(2, middle // 30)
        low = max(1, middle - side)
        peak = low + int(heard[low:middle + side + 1].argmax())
        before, there, after = np.log(heard[peak - 1:peak + 2] + 1e-9) if peak < len(heard) - 1 else (0.0, 1.0, 0.0)
        bend = before - 2 * there + after
        exact = peak + (max(-0.5, min(0.5, (before - after) / (2 * bend))) if bend < 0 else 0.0)
        return 69 + 12 * float(np.log2(exact * RATE / _FFT / _PARTS[part] / 440)), float(parts[best].sum())

    def _step(self, pitch: float, loud: float) -> float | None:
        """The next hop sounds like this. Returns the pitch of a note as soon as it is one."""
        self._quiet = self._quiet + 1 if loud < max(_SILENT, 0.05 * self._loudest) else 0
        if self._quiet * _HOP_S > _BREAK_S:
            self._loudest = 0.0
        self._loudest = max(self._loudest, loud)
        self._since += 1
        heard = loud > max(_SILENT, _QUIETER * self._loudest)
        if self._held is not None:
            again = self._since * _HOP > len(_WINDOW) and len(self._tones) > _RISE and loud > _STRUCK * self._tones[-_RISE][1]
            if heard and not again and abs(pitch - self._held) < 0.4:
                self._tones.append((pitch, loud))
                return None
            self._held = None
            self._tones.clear()
        if not heard:
            self._tones.clear()
            return None
        self._tones.append((pitch, loud))
        last = [tone[0] for tone in self._tones][-_HOLDS:]
        if len(last) < _HOLDS or max(last) - min(last) > _STEADY:
            return None
        self._held, self._since = median(last), 0
        return self._held


def _longest_step(notes: list[Note]) -> float:
    return max((b.at - a.at for a, b in zip(notes, notes[1:])), default=0.0)


class Listener:
    """Remembers the first tune, and after a longer pause the next one. `hear` tells when it has come again."""

    def __init__(self) -> None:
        self.tune: list[Note] = []
        self._notes: list[Note] = []
        self._last = deque([float("-inf")] * _FEWEST, maxlen=_FEWEST)  # when the last notes were
        self._music_at = 0.0  # the last time that notes followed each other, and were not just sounds of a voice

    def rest(self, now: float) -> None:
        """Nothing new was heard until `now`."""
        # shortcut: a note that is played twice on an instrument that does not fade, like an organ, counts once. Watch the loudness of each 10 ms if it matters
        # shortcut: music that begins without any pause after the tune is taken for a part of it. Let the command say how many notes it has if a game needs that
        if self.tune or not self._notes:
            return
        if now - self._last[-1] > max(_ENDS_S, 1.8 * _longest_step(self._notes)):
            # Notes are whole semitones apart. What sounds like a note in a voice is not
            last = self._notes[-1].pitch
            tune = [n for n in self._notes if abs((n.pitch - last + 0.5) % 1 - 0.5) < _IN_TUNE]
            self.tune, self._notes, self._music_at = tune if len(tune) >= _FEWEST else [], [], self._last[-1]

    def hear(self, note: Note) -> bool:
        """Whether the tune is complete again with this note."""
        self.rest(note.at)
        self._last.append(note.at)
        if self.tune:
            longest = _longest_step(self.tune)
            if note.at - self._last[0] < 3 * longest:
                self._music_at = note.at
            elif note.at - self._music_at > _NEW_S + 2 * longest:
                self.tune, self._notes = [], []
        self._notes.append(note)
        if not self.tune or not self._complete():
            return False
        self._notes = [note]  # no note but this one can belong to the next time as well
        return True

    def _complete(self) -> bool:
        *before, last = self.tune
        *heard, now = self._notes
        longest = _TEMPO[1] * (1 + _OFF_BEAT) * (last.at - before[0].at)
        while self._notes[0].at < now.at - longest:
            del self._notes[0]
        *heard, now = self._notes

        def played(tempo: float) -> bool:
            notes = [now]
            for note, after in zip(reversed(before), reversed(self.tune)):
                due, late = now.at - (last.at - note.at) * tempo, _OFF_BEAT * (after.at - note.at) * tempo
                right = [n for n in heard if abs(n.at - due) < late and abs((n.pitch - now.pitch) - (note.pitch - last.pitch)) < 0.5]
                if not right:
                    return False
                notes.append(min(right, key=lambda n: abs(n.at - due)))
            # What else was heard meanwhile is the accompaniment, or it is another tune
            others = [n.loud for n in heard if n.at > notes[-1].at and n not in notes]
            return max(others, default=0.0) < min(n.loud for n in notes)

        tempos = {(now.at - n.at) / (last.at - before[0].at) for n in heard}
        return any(played(tempo) for tempo in tempos if _TEMPO[0] < tempo < _TEMPO[1])


def play_tune(read: Callable[[], list[tuple[float, bytes]]], press: Callable[[], None], alive: Callable[[], bool]) -> None:
    """`read` returns what was played since the last call, each piece with its time as in `time.time()`. Returns when the game is over."""
    ear, listener = Ear(), Listener()
    begun = time.time()
    last, learned = begun + _START_S - IDLE_S, False
    while alive() and time.time() - begun < MAX_PLAY_S and time.time() - last < IDLE_S:
        for at, pcm in read():
            for note in ear.hear(at, pcm):
                last = time.time()
                if listener.hear(note):
                    press()
        listener.rest(time.time())
        learned = learned or bool(listener.tune)
        time.sleep(0.005)
    if alive() and not learned:
        raise RuntimeError("no tune was heard: is the sound of the game on?")
