"""The microphone without what this PC plays, so that a video which says the wake word does not wake the assistant.

For every output the user chose, Windows' own Voice Capture DSP compares the microphone with what that output plays
and takes it out: one after the other, because each has its own way through the room.
"""
from __future__ import annotations

import ctypes as ct
import threading
import time
from collections import deque
from typing import Any, Callable, Iterable, Iterator
from uuid import UUID

if __package__:
    from .ui_glass import P, U, _invoke, _Refs, _release
else:
    from ui_glass import P, U, _invoke, _Refs, _release

RATE = 16000  # mono PCM16
DEFAULT_OUTPUT = "default"  # stands for the output that Windows uses at the moment
_BLOCK = RATE // 25 * 2  # 40 ms, in bytes
_FRAME = RATE // 100 * 2  # 10 ms, in bytes: what the DSP works with
_SAMPLE = 10_000_000 // RATE  # in the 100 ns units of Windows' audio clock
_FRAME_TIME = _FRAME // 2 * _SAMPLE
_LATE = 1_000_000  # 100 ms: what an output has not reported by then, it did not play
_SILENT_S = 3.0  # a microphone delivers all the time, also when nobody speaks: longer without anything is a fault
_CHECK_S = 2.0  # how often to look for other devices or another choice

Piece = tuple[int, bytes]  # when it was recorded or played, and the sound

_IUNKNOWN = UUID("00000000-0000-0000-c000-000000000046")
_IMEDIABUFFER = UUID("59eff8b9-938c-4a26-82f2-95cb84cdc837")
_AUDIO, _PCM = "73647561-0000-0010-8000-00aa00389b71", "00000001-0000-0010-8000-00aa00389b71"
_WAVEFORMATEX = "05589f81-c356-11ce-bf01-00aa0055595a"
_I4, _BOOL, _TEXT = 3, 11, 31  # VARENUM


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


class _MediaType(ct.Structure):
    _fields_ = [("major", ct.c_ubyte * 16), ("sub", ct.c_ubyte * 16), ("fixed", ct.c_int), ("temporal", ct.c_int),
                ("sample_size", U), ("format_type", ct.c_ubyte * 16), ("unknown", P), ("size", U), ("format", P)]


class _Result(ct.Structure):
    _fields_ = [("buffer", P), ("status", U), ("time", ct.c_int64), ("length", ct.c_int64)]


_WAVE = _WaveFormat(1, 1, RATE, RATE * 2, 2, 16, 0)


class _Buffer:
    """An IMediaBuffer. The DSP may keep one after the call it was given in, so it lives until its last reference is gone."""

    _alive: dict[int, _Buffer] = {}
    _table: Any = None

    def __init__(self, sound: bytes = b"", size: int = 0) -> None:
        if _Buffer._table is None:
            _Buffer._table = _Buffer._methods()
        self._data = ct.create_string_buffer(sound, max(len(sound), size))
        self._length, self._references = len(sound), 1
        self._object = P(ct.addressof(self._table))
        self.pointer = P(ct.addressof(self._object))
        self._alive[self.pointer.value] = self

    def take(self) -> bytes:
        sound, self._length = self._data.raw[: self._length], 0
        return sound

    @staticmethod
    def _methods() -> Any:
        alive = _Buffer._alive

        def query(this: int, iid: Any, out: Any) -> int:
            if UUID(bytes_le=ct.string_at(iid, 16)) not in (_IUNKNOWN, _IMEDIABUFFER):
                out[0] = None
                return -2147467262  # E_NOINTERFACE
            out[0] = this
            add(this)
            return 0

        def add(this: int) -> int:
            alive[this]._references += 1
            return alive[this]._references

        def release(this: int) -> int:
            alive[this]._references -= 1
            return alive[this]._references or alive.pop(this)._references

        def set_length(this: int, length: int) -> int:
            alive[this]._length = length
            return 0

        def max_length(this: int, out: Any) -> int:
            out[0] = len(alive[this]._data)
            return 0

        def get(this: int, data: Any, length: Any) -> int:
            if data:
                data[0] = ct.addressof(alive[this]._data)
            if length:
                length[0] = alive[this]._length
            return 0

        hr, func = ct.c_int32, ct.WINFUNCTYPE
        methods = (
            func(hr, P, P, ct.POINTER(P))(query), func(U, P)(add), func(U, P)(release),
            func(hr, P, U)(set_length), func(hr, P, ct.POINTER(U))(max_length),
            func(hr, P, ct.POINTER(P), ct.POINTER(U))(get),
        )
        table = (P * len(methods))(*(ct.cast(method, P) for method in methods))
        table.methods = methods  # or Python would free them
        return table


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
    """One output, and the DSP that takes its sound out of the microphone.

    The DSP needs both in step to a fraction of a millisecond, and every device has a clock of its own.
    """

    def __init__(self, enumerator: P, ident: str):
        self._refs, self._result = _Refs(), _Buffer(size=RATE * 2)
        self._played, self._in_step = _Line(), False
        self._heard: deque[Piece] = deque()  # until it is known what was played then
        self._times: deque[int] = deque()  # of what the DSP has, for what it gives back
        self._cleaned, self._fed = bytearray(), 0
        try:
            self._dsp = _create(self._refs, "745057c7-f353-4f2d-a7ee-58434477730e", "d8ad0f58-5494-4102-97c5-ec798e59bcf4")
            self._configure()
            self._playing = _Capture(self._refs, _device(self._refs, enumerator, ident), playing=True)
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        self._refs.close()
        _release(self._result.pointer)

    def _configure(self) -> None:
        store = self._refs.query(self._dsp, "886d8eeb-8cf2-4446-8d02-cdba1dbdcf99")
        for key, kind, value in (
            (2, _I4, 0),  # echo cancellation for one microphone
            (3, _BOOL, 0),  # it gets the sound from us instead of opening devices, as it can open only one output
            (5, _BOOL, 0xFFFF),  # allow the settings below
            # Noise suppression and centre clipping also ate the wake word when it was said over a video
            (7, _I4, 1024),  # ms of echo: virtual mixers and Bluetooth play late
            (8, _I4, 0),  # noise suppression
            (12, _BOOL, 0),  # centre clipping
        ):
            name = _PropertyKey(_guid("6f52c567-0360-4bd2-9617-ccbf1421c939"), key)
            _invoke(store, 6, ct.pointer(name), ct.pointer(_PropVariant(type=kind, value=value)))
        media = _MediaType(_guid(_AUDIO), _guid(_PCM), 1, 0, 2, _guid(_WAVEFORMATEX), None, ct.sizeof(_WAVE), ct.addressof(_WAVE))
        for slot, stream in ((8, 0), (8, 1), (9, 0)):  # microphone, output, result
            _invoke(self._dsp, slot, U(stream), ct.pointer(media), U(0))
        _invoke(self._dsp, 18)  # AllocateStreamingResources

    def _feed(self, stream: int, sound: bytes) -> None:
        buffer = _Buffer(sound)
        try:
            _invoke(self._dsp, 21, U(stream), buffer.pointer, U(7), ct.c_int64(self._fed), ct.c_int64(_FRAME_TIME))
        finally:
            _release(buffer.pointer)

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
        elif behind > 2:  # the clocks drift apart: follow by one sample, too little to disturb the DSP
            del line.sound[:2]
        elif behind < -2:
            line.sound[:0] = line.sound[:2]
        return line.take()

    def remove(self, heard: list[Piece], now: int) -> list[Piece]:
        """The frames of the microphone without what this output played, a little later. `now`: the newest one's time."""
        for piece in self._playing.read():
            self._played.add(*piece)
        self._heard += heard
        cleaned = []
        while self._heard and (self._heard[0][0] + _FRAME_TIME <= self._played.end or self._heard[0][0] < now - _LATE):
            begin, sound = self._heard.popleft()
            self._feed(1, self._played_at(begin))
            self._feed(0, sound)
            self._fed += _FRAME_TIME
            self._times.append(begin)
            result, status, more = _Result(self._result.pointer), U(), True
            while more:
                _invoke(self._dsp, 22, U(0), U(1), ct.pointer(result), ct.pointer(status))
                self._cleaned += self._result.take()
                more = bool(result.status & 0x01000000)  # INCOMPLETE
            while len(self._cleaned) >= _FRAME:
                cleaned.append((self._times.popleft(), bytes(self._cleaned[:_FRAME])))
                del self._cleaned[:_FRAME]
        return cleaned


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
