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
    late = (echo_cancel._APART + 3) * echo_cancel._SAMPLE  # the clocks drifted: one sample is left out, not all of them
    assert played_at(T0 + FRAME_TIME * 4 + late) == samples[n // 2 + n + 1: n // 2 + 2 * n + 1].tolist()
    assert played_at(T0 + FRAME_TIME * 9) == [0] * n  # what is too old is not taken for what plays now


RATE = echo_cancel.RATE


def _like_speech(seed, seconds, loudness):
    """Noise that changes every 0.1 s, as loud as `loudness` on average."""
    rng = np.random.default_rng(seed)
    sound = np.convolve(rng.normal(size=RATE * seconds), np.hanning(9) / 4, "same") * np.repeat(rng.uniform(0.02, 1, seconds * 10), RATE // 10)
    return sound * loudness / np.std(sound)


def _in_the_room(played, delay_ms):
    rng = np.random.default_rng(1)
    room = np.r_[np.zeros(delay_ms * RATE // 1000), 1, rng.normal(size=2000) * np.exp(-np.arange(2000) / 300) * 0.05]
    return np.convolve(played, room)[: len(played)] * 0.05


def _packets(sound):
    pcm = (np.clip(sound, -1, 1) * 32767).astype(np.int16).tobytes()
    return [(T0 + i // FRAME * FRAME_TIME, pcm[i: i + FRAME]) for i in range(0, len(pcm), FRAME)]


def _cleaned(monkeypatch, played, heard):
    monkeypatch.setattr(echo_cancel, "_device", lambda *_a: None)
    monkeypatch.setattr(echo_cancel, "_Capture", lambda *_a, **_kw: Capture(_packets(played)))
    output, heard = echo_cancel._Output(None, ""), _packets(heard)
    cleaned = output.remove(heard, heard[-1][0])
    output.close()
    assert [begin for begin, _sound in cleaned] == [begin for begin, _sound in heard]
    return np.frombuffer(b"".join(sound for _begin, sound in cleaned), np.int16) / 32768


def test_what_an_output_plays_is_silenced_also_when_its_delay_jumps(monkeypatch):
    played = _like_speech(1, 12, 0.2)
    echo = np.r_[_in_the_room(played, 300)[: 6 * RATE], _in_the_room(played, 230)[6 * RATE:]]  # as measured with a mixer
    echo += np.random.default_rng(2).normal(size=len(echo)) * 1e-4
    cleaned = _cleaned(monkeypatch, played, echo)
    assert not cleaned[: RATE // 2].any()  # the delay is not known yet
    assert not cleaned[2 * RATE: 6 * RATE].any() and not cleaned[8 * RATE:].any()


def test_a_video_that_goes_on_with_another_delay_is_silenced_from_the_start(monkeypatch):
    played = _like_speech(1, 14, 0.2)
    played[5 * RATE: 9 * RATE] = 0
    echo = np.r_[_in_the_room(played, 300)[: 7 * RATE], _in_the_room(played, 230)[7 * RATE:]]
    speech = np.zeros(len(played))
    speech[int(9.3 * RATE): int(9.7 * RATE)] = _like_speech(3, 1, 0.1)[: int(0.4 * RATE)]
    noise = np.random.default_rng(2).normal(size=len(echo)) * 1e-4
    after = _cleaned(monkeypatch, played, echo + noise)[9 * RATE:]
    assert np.std(after[RATE // 4:]) < np.std(echo[9 * RATE:]) / 30
    # Whoever speaks up clearly in that first second is heard
    said = _cleaned(monkeypatch, played, echo + noise + speech)[int(9.32 * RATE): int(9.68 * RATE)]
    assert np.std(said) > 0.05


def test_who_speaks_over_the_sound_of_an_output_is_heard(monkeypatch):
    played, speech = _like_speech(1, 10, 0.2), _like_speech(3, 10, 0.01)  # as loud as the echo
    speech[: 5 * RATE] = 0
    cleaned = _cleaned(monkeypatch, played, _in_the_room(played, 250) + speech)
    said = slice(int(5.2 * RATE), 10 * RATE)
    assert np.corrcoef(cleaned[said], speech[said])[0, 1] > 0.9
    assert np.std(cleaned[2 * RATE: 5 * RATE]) < 1e-3


def test_the_microphone_stays_as_it_is_without_an_echo(monkeypatch):
    speech = _like_speech(3, 4, 0.01)
    as_it_is = np.frombuffer(b"".join(sound for _begin, sound in _packets(speech)), np.int16) / 32768
    assert np.array_equal(_cleaned(monkeypatch, np.zeros(4 * RATE), speech), as_it_is)  # nothing plays
    with_headphones = _cleaned(monkeypatch, _like_speech(1, 4, 0.2), speech)
    assert np.array_equal(with_headphones[RATE:], as_it_is[RATE:])
