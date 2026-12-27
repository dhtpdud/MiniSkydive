"""The Windows microphone without the sound of the chosen outputs."""
from __future__ import annotations

import ctypes as ct
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from windows import echo_cancel  # noqa: E402

T0 = 10**12
FRAME, FRAME_TIME = echo_cancel._FRAME, echo_cancel._FRAME_TIME


class Capture(echo_cancel._Capture):
    """A device that has recorded or played `packets`, all of them at once."""

    def __init__(self, packets):
        self.packets = packets

    def _packets(self):
        packets, self.packets = self.packets, []
        return iter(packets)


@pytest.fixture
def mic(monkeypatch):
    """A microphone whose `_listen` or devices the test replaces: no COM, no real device."""
    com = SimpleNamespace(ole32=SimpleNamespace(CoInitializeEx=lambda *_a: 0, CoUninitialize=lambda: None))
    monkeypatch.setattr(ct, "oledll", com, raising=False)
    monkeypatch.setattr(ct, "windll", com, raising=False)
    heard = []
    mic = echo_cancel.EchoCancelledMic(lambda sound, *_a: heard.append(sound), lambda: ["a"])
    mic.heard = heard
    return mic


def test_entering_raises_when_the_pc_cannot_do_it(mic):
    def listen():
        raise OSError("no such class")

    mic._listen = listen
    with pytest.raises(OSError, match="no such class"), mic:
        pass
    assert not mic._thread.is_alive()


def test_it_opens_again_after_a_device_went_away_and_reports_when_that_fails(mic):
    opened, entered = [], threading.Event()

    def listen():
        opened.append(mic._delivered)
        mic._ready.set()
        entered.wait(3)
        if len(opened) == 3:
            raise OSError("no device left")
        mic._delivered = True
        raise OSError("device unplugged")

    mic._listen = listen
    mic._stop.wait = lambda _seconds: False  # no pause between the attempts
    with mic:
        entered.set()
        deadline = time.monotonic() + 3
        while mic.error is None and time.monotonic() < deadline:
            time.sleep(0.01)
    assert opened == [False, False, False]
    assert "no device left" in str(mic.error)


def test_an_output_that_fails_does_not_stop_the_others_or_the_microphone(mic, monkeypatch):
    closed = []

    class Output:
        def __init__(self, _enumerator, ident):
            self.ident = ident
            if ident == "disconnected":
                raise OSError("no such device")

        def remove(self, heard, _now):
            if self.ident == "unplugged":
                raise OSError("device lost")
            return [(begin, bytes(byte + 1 for byte in sound)) for begin, sound in heard]

        def close(self):
            closed.append(self.ident)

    recorded = Capture([(T0 + i * FRAME_TIME, b"\1" * FRAME) for i in range(8)])
    monkeypatch.setattr(echo_cancel, "_Output", Output)
    monkeypatch.setattr(echo_cancel, "_Capture", lambda *_a, **_kw: recorded)
    monkeypatch.setattr(echo_cancel, "_enumerator", lambda _refs: None)
    monkeypatch.setattr(echo_cancel, "_device", lambda *_a: None)
    monkeypatch.setattr(echo_cancel, "_default", lambda _enumerator, flow: "microphone" if flow else "a")
    mic._chosen = lambda: ["default", "a", "", "disconnected", "unplugged", "b"]  # the default output is "a"
    with mic:
        deadline = time.monotonic() + 3
        while not mic.heard and time.monotonic() < deadline:
            time.sleep(0.01)
    assert b"".join(mic.heard) == b"\3" * FRAME * 8  # through "a" and "b", each once
    assert closed == ["unplugged", "a", "b"] and mic.error is None


def test_times_are_evened_out_and_follow_a_clock_that_runs_differently():
    rng, tick = random.Random(1), FRAME_TIME * (1 + 100e-6)
    capture = Capture([(T0 + int(i * tick + rng.uniform(-16_000, 16_000)), bytes(FRAME)) for i in range(3000)])
    times = [begin for begin, _sound in capture.read()]
    assert max(abs(times[i] - T0 - i * tick) for i in range(500, 3000)) < 4000  # 0.4 ms, of the 1.6 it jitters
    after = T0 + 4000 * FRAME_TIME  # it was idle for a while
    capture.packets = [(after, bytes(FRAME))]
    assert [begin for begin, _sound in capture.read()] == [after]


def test_what_was_played_is_found_by_its_time():
    output = echo_cancel._Output.__new__(echo_cancel._Output)
    output._played, output._in_step = echo_cancel._Line(), False
    samples = np.arange(1, 1 + FRAME * 2, dtype=np.int16)  # four frames
    n = FRAME // 2

    def played_at(begin):
        return np.frombuffer(output._played_at(begin), np.int16).tolist()

    assert played_at(T0) == [0] * n  # idle
    output._played.add(T0 + FRAME_TIME * 5 // 2, samples.tobytes())
    assert played_at(T0 + FRAME_TIME) == [0] * n  # it starts later
    assert played_at(T0 + FRAME_TIME * 2) == [0] * (n // 2) + samples[: n // 2].tolist()  # in the middle of this frame
    assert played_at(T0 + FRAME_TIME * 3) == samples[n // 2: n // 2 + n].tolist()
    late = 3 * echo_cancel._SAMPLE  # the clocks drifted: one sample is left out, not three
    assert played_at(T0 + FRAME_TIME * 4 + late) == samples[n // 2 + n + 1: n // 2 + 2 * n + 1].tolist()
    assert played_at(T0 + FRAME_TIME * 9) == [0] * n  # what is too old is not taken for what plays now


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own DSP")
def test_the_sound_of_an_output_is_removed(monkeypatch):
    rng, seconds = np.random.default_rng(1), 16
    n = echo_cancel.RATE * seconds
    loudness = np.repeat(rng.uniform(0.02, 0.3, n // 1600), 1600)  # changes like speech does
    played = np.convolve(rng.normal(size=n), np.hanning(9) / 4, "same") * loudness * 0.5
    room = np.r_[np.zeros(640), rng.normal(size=2000) * np.exp(-np.arange(2000) / 400) * 0.1]
    echo = np.convolve(played, room)[:n]

    def packets(sound):
        pcm = (np.clip(sound, -1, 1) * 32767).astype(np.int16).tobytes()
        return [(T0 + i // FRAME * FRAME_TIME, pcm[i: i + FRAME]) for i in range(0, len(pcm), FRAME)]

    monkeypatch.setattr(echo_cancel, "_device", lambda *_a: None)
    monkeypatch.setattr(echo_cancel, "_Capture", lambda *_a, **_kw: Capture(packets(played)))
    ct.windll.ole32.CoInitializeEx(None, 0)
    try:
        try:
            output = echo_cancel._Output(None, "")
        except OSError as exc:
            pytest.skip(f"this Windows has no Voice Capture DSP: {exc}")
        heard = packets(echo)
        cleaned = np.frombuffer(b"".join(sound for _t, sound in output.remove(heard, heard[-1][0])), np.int16) / 32768
        output.close()
    finally:
        ct.windll.ole32.CoUninitialize()
    assert n - 800 < len(cleaned) <= n
    last = slice(n - 4 * echo_cancel.RATE, n - 1600)
    assert np.std(cleaned[last]) < np.std(echo[last]) / 2.5  # 8 dB; out of step it is none
    assert not echo_cancel._Buffer._alive


@pytest.mark.skipif(sys.platform != "win32", reason="COM calling convention")
def test_buffer_hands_over_what_was_written_once_and_lives_until_its_last_reference_is_gone():
    buffer = echo_cancel._Buffer(size=100)
    data, length = echo_cancel.P(), echo_cancel.U()
    echo_cancel._invoke(buffer.pointer, 4, ct.pointer(length))
    assert length.value == 100
    echo_cancel._invoke(buffer.pointer, 5, ct.pointer(data), ct.pointer(length))
    ct.memmove(data, b"abcd", 4)
    echo_cancel._invoke(buffer.pointer, 3, echo_cancel.U(4))
    assert buffer.take() == b"abcd"
    assert buffer.take() == b""

    out = echo_cancel.P()
    echo_cancel._invoke(buffer.pointer, 0, ct.pointer(echo_cancel._guid(str(echo_cancel._IMEDIABUFFER))), ct.pointer(out))
    assert out.value == buffer.pointer.value
    with pytest.raises(OSError):
        echo_cancel._invoke(buffer.pointer, 0, ct.pointer(echo_cancel._guid(echo_cancel._AUDIO)), ct.pointer(out))
    assert out.value is None
    echo_cancel._release(buffer.pointer)
    assert buffer.pointer.value in echo_cancel._Buffer._alive
    echo_cancel._release(buffer.pointer)
    assert buffer.pointer.value not in echo_cancel._Buffer._alive
