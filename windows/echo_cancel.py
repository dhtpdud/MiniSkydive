"""The microphone without what this PC plays, so that a video which says the wake word does not wake the assistant.

For every output the user chose, the microphone is compared with what that output plays, and that is taken out: one
output after the other, because each has its own way through the room.
"""
from __future__ import annotations

import ctypes as ct
import threading
import time
from collections import deque
from typing import Any, Callable, Iterable, Iterator
from uuid import UUID

import numpy as np

if __package__:
    from .ui_glass import P, U, _invoke, _Refs
else:
    from ui_glass import P, U, _invoke, _Refs

RATE = 16000  # mono PCM16
DEFAULT_OUTPUT = "default"  # stands for the output that Windows uses at the moment
_BLOCK = RATE // 25 * 2  # 40 ms, in bytes
_FRAME = RATE // 100 * 2  # 10 ms, in bytes
_SAMPLE = 10_000_000 // RATE  # in the 100 ns units of Windows' audio clock
_FRAME_TIME = _FRAME // 2 * _SAMPLE
_LATE = 1_000_000  # 100 ms: what an output has not reported by then, it did not play
_SILENT_S = 3.0  # a microphone delivers all the time, also when nobody speaks: longer without anything is a fault
_CHECK_S = 2.0  # how often to look for other devices or another choice

Piece = tuple[int, bytes]  # when it was recorded or played, and the sound

# How the sound of an output is taken out. In samples:
_FIT = RATE  # the filter is fitted to the last second: a mixer's delay wanders too much for more
_TAPS = 512  # the length of the filter, 32 ms: the loudest part of the echo. A longer one follows the user's voice more
_LONGEST = RATE // 2  # the longest delay, through mixers, the speaker and the air
_LEAD = 80  # the filter begins this much before the loudest echo
_QUIET = 1e-3  # an output that stays below this plays nothing
_SURE = 12  # how far the right delay stands out from all others: 18 to 30, and by chance up to 7
_LEFT = 0.4  # what remains is speech in the room if it is louder than this share of the echo that was taken out
_PIECE = 4  # frames that are worked on at once: 40 ms, as they are delivered
_APART = 32  # 2 ms: the first times jitter as much, and to follow them would bend the sound. The filter evens it out
_FIT_FFT, _DELAY_FFT = 18432, 2 * _FIT  # longer than what is put in, and quick to compute
_BAND = np.abs(np.fft.rfftfreq(_DELAY_FFT, 1 / RATE) - 2600) < 2400  # 200 to 5000 Hz: speech
_TEXT = 31  # VT_LPWSTR


def _guid(text: str) -> Any:
    return (ct.c_ubyte * 16).from_buffer_copy(UUID(text).bytes_le)


class _PropertyKey(ct.Structure):
    _fields_ = [("format", ct.c_ubyte * 16), ("id", U)]


class _PropVariant(ct.Structure):
    _fields_ = [("type", ct.c_uint16), ("reserved", ct.c_uint16 * 3), ("value", ct.c_int64), ("more", P)]


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [("tag", ct.c_uint16), ("channels", ct.c_uint16), ("rate", U), ("bytes_per_s", U),
                ("block", ct.c_uint16), ("bits", ct.c_uint16), ("extra", ct.c_uint16)]


_WAVE = _WaveFormat(1, 1, RATE, RATE * 2, 2, 16, 0)


def _create(refs: _Refs, class_id: str, iid: str) -> P:
    out = refs.out()
    ct.oledll.ole32.CoCreateInstance(_guid(class_id), None, 1, _guid(iid), out)
    return out.contents


def _enumerator(refs: _Refs) -> P:
    return _create(refs, "bcde0395-e52f-467c-8e3d-c4579291692e", "a95664d2-9614-4f35-a746-de8db63617e6")


def _device(refs: _Refs, enumerator: P, ident: str) -> P:
    return refs.create(enumerator, 5, ct.c_wchar_p(ident))


def _ident(device: P) -> str:
    text = P()
    _invoke(device, 5, ct.pointer(text))
    try:
        return ct.wstring_at(text.value)
    finally:
        ct.windll.ole32.CoTaskMemFree(text)


def _default(enumerator: P, flow: int) -> str:
    """The id of Windows' default output (0) or microphone (1); "" if there is none."""
    refs = _Refs()
    try:
        return _ident(refs.create(enumerator, 4, U(flow), U(0)))
    except OSError:
        return ""
    finally:
        refs.close()


def _name(refs: _Refs, device: P) -> str:
    store, value = refs.create(device, 4, U(0)), _PropVariant()
    _invoke(store, 5, ct.pointer(_PropertyKey(_guid("a45c254e-df1c-4efd-8020-67d146a850e0"), 14)), ct.pointer(value))
    try:
        return ct.wstring_at(value.value) if value.type == _TEXT else ""
    finally:
        ct.windll.ole32.PropVariantClear(ct.pointer(value))


def list_outputs(chosen: Iterable[str] = ()) -> tuple[str, dict[str, str], dict[str, str]]:
    """The name of the default output, the outputs by id, and those of `chosen` that are not connected now."""
    refs, connected, missing = _Refs(), {}, {}
    initialized = ct.windll.ole32.CoInitializeEx(None, 0) >= 0  # fails harmlessly where this thread already uses COM
    try:
        enumerator, count = _enumerator(refs), U()
        devices = refs.create(enumerator, 3, U(0), U(1))
        _invoke(devices, 3, ct.pointer(count))
        for index in range(count.value):
            device = refs.create(devices, 4, U(index))
            connected[_ident(device)] = _name(refs, device)
        for ident in chosen:
            if ident != DEFAULT_OUTPUT and ident not in connected:
                try:
                    missing[ident] = _name(refs, _device(refs, enumerator, ident))
                except OSError:  # Windows forgot it
                    missing[ident] = ident
        return connected.get(_default(enumerator, 0), ""), connected, missing
    finally:
        refs.close()
        if initialized:
            ct.windll.ole32.CoUninitialize()


class _Capture:
    """What a microphone records or, with `playing`, what an output plays."""

    def __init__(self, refs: _Refs, device: P, *, playing: bool):
        client = refs.create(device, 3, ct.pointer(_guid("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2")), U(1), P())
        flags = 0x88000000 | (0x20000 if playing else 0)  # Windows converts to our format; loopback
        _invoke(client, 3, U(0), U(flags), ct.c_int64(10_000_000), ct.c_int64(0), ct.pointer(_WAVE), P())
        self._service = refs.create(client, 14, ct.pointer(_guid("c8adbd64-e71e-48a0-a4de-185c395cd317")))
        _invoke(client, 10)  # Start

    _end = _drift = _steady = 0

    def read(self) -> Iterator[Piece]:
        """What came in since the last call.

        Windows' times jitter by a millisecond or two, and no two devices run equally fast. This is the straight line
        through the times so far, updated with each one: where it is, and how much faster or slower the device runs.
        """
        for start, sound in self._packets():
            length, off = len(sound) // 2 * _SAMPLE, start - self._end
            if not self._steady or abs(off) > 2 * _FRAME_TIME:  # it was idle, or something got lost
                begin, self._drift, self._steady = start, 0, 1
            else:
                n = self._steady = min(self._steady + 1, 3000)
                begin = self._end + off * 2 * (2 * n - 1) / (n * (n + 1))
                limit = length * 0.0003  # real clocks differ less
                self._drift = max(-limit, min(limit, self._drift + off * 6 / (n * (n + 1))))
            self._end = begin + length + self._drift
            yield int(begin), sound

    def _packets(self) -> Iterator[Piece]:
        while True:
            count, data, flags, position, start = U(), P(), U(), ct.c_uint64(), ct.c_uint64()
            _invoke(self._service, 5, ct.pointer(count))
            if not count.value:
                return
            _invoke(self._service, 3, *map(ct.pointer, (data, count, flags, position, start)))
            sound = bytes(count.value * 2) if flags.value & 2 else ct.string_at(data.value, count.value * 2)
            _invoke(self._service, 4, count)
            yield self._end if flags.value & 4 and self._steady else start.value, sound  # 4: that time is wrong


class _Line:
    """Sound that waits to be used, and when it ends."""

    def __init__(self) -> None:
        self.sound, self.end = bytearray(), 0

    @property
    def begin(self) -> int:
        return self.end - len(self.sound) // 2 * _SAMPLE

    def add(self, begin: int, sound: bytes) -> None:
        missing = (begin - self.end) // _SAMPLE
        if missing > RATE:
            self.sound.clear()
        elif missing > _FRAME // 2:
            self.sound += bytes(missing * 2)
        self.sound += sound
        self.end = begin + len(sound) // 2 * _SAMPLE

    def frames(self) -> Iterator[Piece]:
        while len(self.sound) >= _FRAME:
            begin = self.begin
            yield begin, self.take()

    def take(self) -> bytes:
        frame = bytes(self.sound[:_FRAME])
        del self.sound[:_FRAME]
        return frame.ljust(_FRAME, b"\0")


class _Output:
    """One output, and the filter that takes its sound out of the microphone.

    Between the two lie mixers, the speaker and the room. Their delay jumps and wanders while a video plays, which a
    filter that learns bit by bit cannot follow. So this one is fitted to the last second again for every piece.
    """

    def __init__(self, enumerator: P, ident: str):
        self._refs = _Refs()
        self._played, self._in_step = _Line(), False
        self._heard: deque[Piece] = deque()  # until it is known what was played then
        self._pairs: list[tuple[int, bytes, bytes]] = []  # when, what was heard, what was played
        self._reference, self._microphone = np.zeros(_FIT + _LONGEST + _TAPS), np.zeros(_FIT)
        self._filter, self._delay, self._pieces = np.zeros(_TAPS), None, 0
        self._share: float | None = None  # how loud the echo is compared with what is played, once there was one
        self._remains = self._removed = 0.0  # loudness, over about 200 ms
        self._open = 0  # for so many pieces it lets through what remains
        self._playing_now = False
        try:
            self._playing = _Capture(self._refs, _device(self._refs, enumerator, ident), playing=True)
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        self._refs.close()

    def _played_at(self, begin: int) -> bytes:
        """The frame that was played at that time: silence while the output is idle."""
        line = self._played
        if not line.sound:
            self._in_step = False
            return bytes(_FRAME)
        behind = (begin - line.begin) // _SAMPLE
        if not self._in_step or abs(behind) > _FRAME // 2:
            if behind <= -_FRAME // 2:
                return bytes(_FRAME)  # it starts later
            self._in_step = True
            if behind < 0:
                line.sound[:0] = bytes(-behind * 2)
            else:
                del line.sound[: behind * 2]
        elif behind > _APART:  # the clocks drift apart: follow by one sample
            del line.sound[:2]
        elif behind < -_APART:
            line.sound[:0] = line.sound[:2]
        return line.take()

    def remove(self, heard: list[Piece], now: int) -> list[Piece]:
        """The frames of the microphone without what this output played, a little later. `now`: the newest one's time."""
        for piece in self._playing.read():
            self._played.add(*piece)
        self._heard += heard
        while self._heard and (self._heard[0][0] + _FRAME_TIME <= self._played.end or self._heard[0][0] < now - _LATE):
            begin, sound = self._heard.popleft()
            self._pairs.append((begin, sound, self._played_at(begin)))
        cleaned = []
        while len(self._pairs) >= (_PIECE if self._playing_now else 1):
            pairs, self._pairs = self._pairs[:_PIECE], self._pairs[_PIECE:]
            sound = b"".join(sound for _begin, sound, _played in pairs)
            self._reference = _append(self._reference, b"".join(played for _begin, _sound, played in pairs))
            self._microphone = _append(self._microphone, sound)
            before, self._playing_now = self._playing_now, bool(np.abs(self._reference).max() > _QUIET)
            if self._playing_now and not before:
                self._delay = None  # a mixer may start with another one each time
            if self._playing_now:
                sound = self._without_echo(len(sound) // 2)
            cleaned += [(begin, sound[i * _FRAME: (i + 1) * _FRAME]) for i, (begin, *_) in enumerate(pairs)]
        return cleaned

    def _without_echo(self, count: int) -> bytes:
        """The last `count` samples of the microphone without the echo, or silence if there was nothing else."""
        self._pieces += 1
        # Every 0.24 s, once it has played for most of a second: with less, a wrong delay stands out as much
        if self._pieces % 6 == 0 and np.abs(self._reference[-_FIT: -_FIT * 3 // 4]).max() > _QUIET:
            self._find_delay()
        sound = self._microphone[-count:]
        if self._delay is None:
            rest = sound
            if self._share is None:
                speech = self._pieces > 25  # not found within a second: it does not come back, as with headphones
            else:
                speech = np.abs(sound).max() > 3 * self._share * np.abs(self._reference[-_LONGEST:]).max()
        else:
            end = len(self._reference) - self._delay
            reference = self._reference[end - _FIT - _TAPS: end]
            self._fit(reference)
            reference = reference[-count - _TAPS + 1:]
            echo = np.convolve(reference, self._filter, "valid")
            rest = sound - echo
            self._share = max(0.999 * (self._share or 0), np.abs(echo).max() / max(np.abs(reference).max(), _QUIET))
            self._remains = 0.8 * self._remains + rest @ rest
            self._removed = 0.8 * self._removed + echo @ echo
            speech = self._remains >= _LEFT * self._removed
        # What is left of an echo is still words to the speech recognition, however soft
        self._open = 5 if speech else self._open - 1
        return np.clip(np.rint(rest * 32768), -32768, 32767).astype(np.int16).tobytes() if self._open > 0 else bytes(count * 2)

    def _find_delay(self) -> None:
        """Where the microphone resembles what was played (cross-correlation, every frequency counting the same)."""
        window = np.hanning(_FIT)
        played = np.fft.rfft(self._reference[-_FIT:] * window, _DELAY_FFT)
        both = np.fft.rfft(self._microphone * window, _DELAY_FFT) * np.conj(played)
        alike = np.abs(np.fft.irfft(both / (np.abs(both) + 1e-12) * _BAND))[:_LONGEST]
        best = int(alike.argmax())
        delay = max(0, best - _LEAD)
        if alike[best] > _SURE * np.sqrt(np.mean(alike**2)) and (self._delay is None or abs(delay - self._delay) > _LEAD):
            self._delay, self._filter, self._remains, self._removed = delay, np.zeros(_TAPS), 0.0, 0.0

    def _fit(self, reference: Any) -> None:
        """The filter that makes the last second of the microphone out of `reference`, as far as that is possible.

        Least squares by conjugate gradients. They start from the filter before, so a few steps are enough.
        """
        played = np.fft.rfft(reference, _FIT_FFT)
        heard = np.fft.rfft(np.r_[np.zeros(_TAPS), self._microphone], _FIT_FFT)
        own = np.fft.irfft(np.abs(played) ** 2, _FIT_FFT)[:_TAPS]
        spectrum = np.fft.rfft(np.r_[own, 0, own[:0:-1]]).real + 1e-3 * own[0] + 1e-9  # it stays small where nothing was played
        taps = self._filter

        def times(vector: Any) -> Any:
            return np.fft.irfft(spectrum * np.fft.rfft(vector, 2 * _TAPS))[:_TAPS]

        error = np.fft.irfft(heard * np.conj(played), _FIT_FFT)[:_TAPS] - times(taps)
        step, size = error, error @ error
        for _ in range(10):
            if size < 1e-18:
                break
            change = times(step)
            length = size / (step @ change)
            taps, error = taps + length * step, error - length * change
            before, size = size, error @ error
            step = error + size / before * step
        self._filter = taps


def _append(history: Any, sound: bytes) -> Any:
    return np.r_[history, np.frombuffer(sound, np.int16) / 32768][-len(history):]


class EchoCancelledMic:
    """Used like `sounddevice.RawInputStream`: calls `callback` with PCM16 from a thread of its own.

    `outputs` tells the ids of the outputs to take out (empty ones do not count), and may change at any time. Entering raises if this PC cannot do
    it. If it stops working later, `error` is set and nothing more arrives.
    """

    def __init__(self, callback: Callable[[bytes, int, Any, Any], None], outputs: Callable[[], Iterable[str]]):
        self.error: Exception | None = None
        self._callback = callback
        self._chosen = outputs
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._delivered = False
        self._thread = threading.Thread(target=self._run, name="echo-cancelled-mic", daemon=True)

    def __enter__(self) -> EchoCancelledMic:
        self._thread.start()
        if not self._ready.wait(_SILENT_S):
            self.error = TimeoutError("the microphone did not open")
        if self.error is not None:
            self._stop.set()
            raise self.error
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        self._thread.join(2.0)

    def _run(self) -> None:
        try:
            ct.oledll.ole32.CoInitializeEx(None, 0)
            try:
                while not self._stop.is_set():
                    self._delivered = False
                    try:
                        self._listen()
                    except OSError:
                        if not self._delivered:
                            raise
                        self._stop.wait(0.5)  # it did work: a device was unplugged or the PC slept, so open it again
            finally:
                ct.windll.ole32.CoUninitialize()
        except Exception as exc:
            self.error = exc
        finally:
            self._ready.set()

    def _devices(self, enumerator: P) -> tuple[str, list[str]]:
        """The microphone and the chosen outputs, each once."""
        chosen = (_default(enumerator, 0) if ident == DEFAULT_OUTPUT else ident for ident in self._chosen())
        return _default(enumerator, 1), [ident for ident in dict.fromkeys(chosen) if ident]

    def _listen(self) -> None:
        """Deliver audio until stopped, or until the devices or the choice are others."""
        refs, line, pending = _Refs(), _Line(), bytearray()
        outputs: dict[str, _Output | None] = {}
        failed: set[str] = set()
        try:
            enumerator = _enumerator(refs)
            devices = self._devices(enumerator)
            microphone = _Capture(refs, _device(refs, enumerator, devices[0]), playing=False)
            outputs = dict.fromkeys(devices[1])
            self._ready.set()
            heard_at, check_at = time.monotonic(), 0.0
            while not self._stop.wait(0.02):
                now = time.monotonic()
                if now >= check_at:
                    check_at = now + _CHECK_S
                    if self._devices(enumerator) != devices:
                        return
                    for ident in [ident for ident, output in outputs.items() if output is None]:
                        try:
                            outputs[ident] = _Output(enumerator, ident)
                        except OSError as exc:  # not connected, or a program has it for itself: tried again at the next check
                            if ident not in failed:
                                failed.add(ident)
                                print(f"[WIN-AUDIO] The sound of output {ident} cannot be taken out now: {exc}", flush=True)
                for piece in microphone.read():
                    line.add(*piece)
                heard, newest = list(line.frames()), line.begin
                for ident, output in outputs.items():
                    if output is not None:
                        try:
                            heard = output.remove(heard, newest)
                        except OSError:
                            output.close()
                            outputs[ident] = None
                for _begin, sound in heard:
                    pending += sound
                while len(pending) >= _BLOCK:
                    heard_at, self._delivered = now, True
                    self._callback(bytes(pending[:_BLOCK]), _BLOCK // 2, None, None)
                    del pending[:_BLOCK]
                if now - heard_at > _SILENT_S:
                    raise OSError("the microphone delivers no audio")
        finally:
            for output in outputs.values():
                if output is not None:
                    output.close()
            refs.close()
