"""What this PC plays, for the AI at work, and the screen at that time.

The microphone is kept free of it (`echo_cancel.py`), so a game or a video that speaks is heard here instead, straight from
Windows' default output. Sound and pictures carry times of the same clock, so that a word can be matched with what was shown.
"""
from __future__ import annotations

import ctypes as ct
import io
import threading
import time
from typing import Callable

import numpy as np
from PIL import Image

from skydive_agent.types import ScreenFrame

if __package__:
    from .echo_cancel import _CHECK_S, _LATE, _QUIET, _SAMPLE, _Capture, _default, _device, _enumerator, _guid
    from .ui_glass import P, U, _invoke, _Refs
else:
    from echo_cancel import _CHECK_S, _LATE, _QUIET, _SAMPLE, _Capture, _default, _device, _enumerator, _guid
    from ui_glass import P, U, _invoke, _Refs

_SECOND = 10_000_000  # of Windows' audio clock, which is the one of `time.perf_counter`
_LOOK_S = 0.1  # how often to look at the screen while something plays: a game may change it every 0.6 s
_IDLE_LOOK_S = 1.0  # and while nothing has played for `_RECENT_S`
_RECENT_S = 60.0
_CHANGED = 0.0013  # share of the screen that makes it worth keeping: 3 of the cells of `_small`, such as the face of who speaks now


def silence() -> None:
    """In the AI's own session: keep what it plays from the user's speakers. Who listens inside hears it all the same.

    Never returns, as a new connection brings a new output. Each is muted once, so that the user can turn it on in there.
    """
    ct.oledll.ole32.CoInitializeEx(None, 0)
    done = ""
    while True:
        refs = _Refs()
        try:
            enumerator = _enumerator(refs)
            if (ident := _default(enumerator, 0)) != done:
                if ident.startswith("{3."):  # an output over remote desktop: never one of the PC's own
                    volume = refs.create(_device(refs, enumerator, ident), 3, ct.pointer(_guid("5cdf2c82-841e-4546-9722-0cf74078229a")), U(1), P())
                    _invoke(volume, 14, ct.c_int(1), P())  # IAudioEndpointVolume.SetMute
                done = ident
        except OSError:  # it is just coming or going
            pass
        finally:
            refs.close()
        time.sleep(0.5)


def _small(picture: ScreenFrame) -> np.ndarray:
    with Image.open(io.BytesIO(picture.jpeg_bytes)) as image:
        return np.asarray(image.convert("L").resize((64, 36)), np.int16)


class PlayedSound:
    """Until it is closed, calls `on_sound(when, pcm16)` and `on_picture(when, frame)` from threads of its own.

    `when` is in seconds since 1970, to the millisecond: when the first sample was played, or the screen was first seen to look like that.
    `look` takes a picture of the screen; without it there are none. `open` is set once it can hear.
    """

    def __init__(self, on_sound: Callable[[float, bytes], None], on_picture: Callable[[float, ScreenFrame], None] | None = None,
                 look: Callable[[], ScreenFrame] | None = None, closely: bool = False):
        """`closely`: look as often while nothing plays."""
        self.open = threading.Event()
        self._on_sound, self._on_picture, self._look = on_sound, on_picture, look
        self._stop = threading.Event()
        self._closely = closely
        self._loud_at = -_RECENT_S  # when something was last heard
        self._epoch = time.time() - time.perf_counter()  # one for both, so that they keep their distance to the millisecond
        for run in (self._hear, self._watch) if look else (self._hear,):
            threading.Thread(target=run, name=f"played-{run.__name__}", daemon=True).start()

    def close(self) -> None:
        self._stop.set()

    def _hear(self) -> None:
        ct.oledll.ole32.CoInitializeEx(None, 0)
        try:
            told = False
            while not self._stop.is_set():
                try:
                    self._listen()
                except OSError as exc:  # unplugged, or a program has it for itself
                    if not told:
                        told = True
                        print(f"[WIN-AUDIO] What this PC plays cannot be heard now: {exc}", flush=True)
                self._stop.wait(0.5)
        finally:
            ct.windll.ole32.CoUninitialize()

    def _listen(self) -> None:
        """Deliver what the default output plays until stopped, or until another output is the default one."""
        # shortcut: only the default output. Let the user choose if a game's own output setting ever matters
        refs = _Refs()
        try:
            enumerator = _enumerator(refs)
            if not (ident := _default(enumerator, 0)):
                return
            output = _Capture(refs, _device(refs, enumerator, ident), playing=True)
            self.open.set()
            self._pass_on(output, lambda: _default(enumerator, 0) == ident)
        finally:
            refs.close()

    def _pass_on(self, output: _Capture, still_default: Callable[[], bool]) -> None:
        until = played = 0  # up to when sound was delivered, and up to when there was any, in Windows' audio clock
        check_at = time.monotonic() + _CHECK_S
        while not self._stop.wait(0.02):
            if time.monotonic() >= check_at:
                check_at = time.monotonic() + _CHECK_S
                if not still_default():
                    return
            for begin, sound in output.read():
                if np.abs(np.frombuffer(sound, np.int16).astype(np.int32)).max(initial=0) > _QUIET * 32768:
                    self._loud_at = time.perf_counter()
                self._on_sound(self._epoch + begin / _SECOND, sound)
                until = played = begin + len(sound) // 2 * _SAMPLE
            # An output that nothing uses reports nothing, but a sentence is over only once silence follows it
            silent = (int(time.perf_counter() * _SECOND) - _LATE - until) // _SAMPLE
            if until and silent > 0:
                self._on_sound(self._epoch + until / _SECOND, bytes(silent * 2))
                until += silent * _SAMPLE
                if until - played > _SECOND:
                    until = 0

    def _watch(self) -> None:
        seen = None
        at = -_IDLE_LOOK_S
        while not self._stop.is_set():
            every = _LOOK_S if self._closely or at - self._loud_at < _RECENT_S else _IDLE_LOOK_S
            # In short pieces, so that it begins at once when something starts to play
            if (wait := at + every - time.perf_counter()) > 0:
                self._stop.wait(min(wait, 0.05))
                continue
            at = time.perf_counter()
            try:
                picture = self._look()
                small = _small(picture)
            except Exception:  # the screen is locked, for example
                continue
            if seen is None or seen[0] != picture.bounds or np.mean(np.abs(small - seen[1]) >= 14) >= _CHANGED:
                seen = picture.bounds, small
                self._on_picture(self._epoch + at, picture)
