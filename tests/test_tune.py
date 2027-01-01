"""`tune`: a game plays a tune, and a key must be pressed each time it comes again (`actions/tune.py`). All sounds are made here."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from skydive_agent.actions import risky, tune, windows_executor, windows_rhythm
from skydive_agent.actions.parser import command_lines, parse_action_line
from skydive_agent.actions.tune import RATE, Ear, Listener, play_tune
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.types import ScreenFrame

TUNE = [60, 64, 62, 67, 65, 60]  # semitones, 69 = 440 Hz
BEAT = [0.3, 0.3, 0.6, 0.3, 0.3, 0.6]

TIMBRES = {  # overtones, and after how many seconds a note is down to a third. 0 = it stays as loud
    "music box": ([1, 0, 0.3], 0.12),
    "piano": ([1, 0.6, 0.4, 0.3, 0.2], 0.4),
    "organ": ([1, 1, 1, 0.5, 0.5, 0.3], 0),
    "clarinet": ([1, 0, 0.8, 0, 0.5], 0),
    "weak fundamental": ([0.3, 1, 0.8, 0.4], 0.3),
}


def note(pitch, seconds, timbre="piano", loud=0.2, **_):
    parts, fades = TIMBRES[timbre]
    t = np.arange(round(seconds * RATE)) / RATE
    wave = sum(a * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * (k + 1) * t) for k, a in enumerate(parts)) / sum(parts)
    shape = np.minimum(1, t / 0.005) * np.minimum(1, (seconds - t) / 0.02) * (np.exp(-1.1 * t / fades) if fades else 1)
    return loud * wave * shape


def play(pitches, beat=None, *, speed=1.0, key=0, **how):
    return np.concatenate([note(p + key, b / speed, **how) for p, b in zip(pitches, beat or [0.3] * len(pitches))])


def quiet(seconds):
    return np.zeros(round(seconds * RATE))


def voice(seconds, seed=1, loud=0.2):
    """Syllables whose pitch glides, with noise in between."""
    rng, out = np.random.default_rng(seed), []
    while sum(map(len, out)) < seconds * RATE:
        n = round(rng.uniform(0.1, 0.25) * RATE)
        pitch = np.linspace(rng.uniform(45, 57), rng.uniform(45, 57), n)
        phase = np.cumsum(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) / RATE)
        out += [loud * np.hanning(n) * sum(np.sin(k * phase) / k for k in range(1, 9)) / 2, loud * 0.2 * rng.normal(size=n // 3)]
    return np.concatenate(out)


def presses(*pieces):
    """In which of these pieces, played one after the other, the key was pressed."""
    sound, ends = np.concatenate(pieces), np.cumsum([len(p) for p in pieces]) / RATE
    pcm, ear, listener, pressed = (sound * 32767).clip(-32768, 32767).astype(np.int16), Ear(), Listener(), []
    for i in range(0, len(pcm), 320):
        for heard in ear.hear(i / RATE, pcm[i:i + 320].tobytes()):
            if listener.hear(heard):
                pressed.append(int(np.searchsorted(ends, (i + 320) / RATE)))
        listener.rest((i + 320) / RATE)
    return pressed


OTHER = [69, 62, 71, 57, 65, 62, 59, 66]


@pytest.mark.parametrize("timbre", TIMBRES)
def test_the_tune_is_known_again_in_any_key_and_speed(timbre):
    def again(**how):
        return play(TUNE, BEAT, timbre=timbre, **how)

    def wrong(at, by):
        return play([p + by * (n == at) for n, p in enumerate(TUNE)], BEAT, timbre=timbre, key=2)

    other = play(OTHER, timbre=timbre)
    assert presses(
        again(), quiet(2), other, again(), other, again(key=5), other, again(key=-3, speed=1.25), other, again(key=1, speed=0.8), other,
        wrong(2, 1), other, wrong(5, -1), other, wrong(4, 2), other, again(key=4)[:-round(0.6 * RATE)], other, again(loud=0.1),
    ) == [3, 5, 7, 9, 19]


def test_the_key_is_pressed_while_the_last_note_still_sounds():
    sound = [play(TUNE, BEAT), quiet(2), play(OTHER), play(TUNE[:-1], BEAT), note(60, 0.2)]
    assert presses(*sound) == [4]


def test_an_accompaniment_that_is_quieter_does_not_matter():
    def with_bass(pitches, beat, key):
        melody = play(pitches, beat, key=key)
        bass = np.concatenate([play([48, 55, 52, 55], [0.25] * 4, loud=0.05, timbre="organ")] * 9)
        return melody + bass[:len(melody)]

    other = with_bass(OTHER, None, 0)
    assert presses(with_bass(TUNE, BEAT, 0), quiet(2), other, with_bass(TUNE, BEAT, 3), other, with_bass([60, 64, 62, 67, 66, 60], BEAT, 0)) == [3]


@pytest.mark.parametrize("seed", range(6))
def test_who_speaks_sings_no_tune_and_after_it_another_one_is_learned(seed):
    new = [72, 69, 71, 66, 69]
    assert presses(
        voice(3, seed), quiet(1.2), play(TUNE, BEAT), quiet(1.5), play(OTHER), play(TUNE, BEAT, key=2), play(OTHER), quiet(0.5),
        voice(4, seed + 50), quiet(1.2), play(new), quiet(2), play(OTHER), play(TUNE, BEAT), play(OTHER), play(new, key=-4), play(OTHER),
    ) == [5, 15]


def test_a_crackle_in_the_sound_hides_no_note():
    again = play(TUNE, BEAT, timbre="music box")
    cut = round(0.35 * RATE)
    assert presses(play(TUNE, BEAT, timbre="music box"), quiet(2), play(OTHER), np.concatenate([again[:cut], again[cut + 40:]])) == [3]


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(at=1000.0)
    monkeypatch.setattr(tune, "time", SimpleNamespace(time=lambda: now.at, sleep=lambda s: setattr(now, "at", now.at + s)))
    return now


def _playing(clock, sound, begins):
    """What a loopback would deliver of `sound`, which begins after `begins` seconds. Without sound it delivers nothing."""
    pcm, done = (sound * 32767).astype(np.int16), [0]
    start = clock.at + begins

    def read():
        until = max(0, min(len(pcm), round((clock.at - start) * RATE)))
        piece, done[0] = (start + done[0] / RATE, pcm[done[0]:until].tobytes()), until
        return [piece] if piece[1] else []

    return read


def test_it_plays_until_nothing_more_comes(clock):
    pressed = []
    sound = np.concatenate([play(TUNE, BEAT), quiet(1.5), play(OTHER), play(TUNE, BEAT, key=1)])
    play_tune(_playing(clock, sound, 20), lambda: pressed.append(clock.at), lambda: True)
    ends = 1020 + len(sound) / RATE
    assert len(pressed) == 1 and ends - 0.6 < pressed[0] < ends and ends + 10 < clock.at < ends + 13


def test_it_says_when_there_was_no_tune_and_stops_when_told(clock):
    with pytest.raises(RuntimeError, match="no tune was heard"):
        play_tune(_playing(clock, voice(5), 1), lambda: pytest.fail("pressed"), lambda: True)
    assert clock.at < 1060
    begun = clock.at
    play_tune(lambda: [], lambda: None, lambda: clock.at < begun + 5)  # not an error: the user took over
    assert clock.at < begun + 5.1


def test_tune_line_reaches_the_player(monkeypatch):
    cmd = parse_action_line("tune Space 640 500  # the start button")
    assert cmd.verb == "rhythm" and cmd.args == {"tune": "space", "x": 640, "y": 500}  # so it can be stopped, and waits, as `rhythm` does
    assert parse_action_line("tune j").args == {"tune": "j"}
    assert [parse_action_line(said) for said in ("Tune the guitar", "tune", "tune space 640", "tune space 1.2.3 4")] == [None] * 4
    assert command_lines("tune space 640 500")[0].args == cmd.args
    frame = ScreenFrame(jpeg_bytes=b"", width=1000, height=500)
    assert translate_command_to_skydive(cmd, frame, coord_space="pixel")[0] == "tune space 640 499"
    assert translate_command_to_skydive(parse_action_line("tune j"), frame)[0] == "tune j"
    assert "\n     tune KEY [X Y]   (" in build_system_prompt("windows") and "tune KEY" not in build_system_prompt("macos")
    assert risky.matters(cmd) and not risky.matters(parse_action_line("tune j"))  # the first one also clicks

    songs = []

    class Player:
        returncode = 0

        def __init__(self, *_args, **_kw):
            self.stdin = self.stdout = self

        write = staticmethod(lambda text: songs.append(json.loads(text)))
        flush = close = wait = staticmethod(lambda *_a: None)
        poll = staticmethod(lambda: 0)
        read = staticmethod(lambda: "done\n")

    monkeypatch.setattr(windows_executor.ctypes, "windll", SimpleNamespace(user32=SimpleNamespace(
        GetForegroundWindow=lambda: 77, WindowFromPoint=lambda point: point.x + point.y, GetAncestor=lambda window, _: window + 1)), raising=False)
    monkeypatch.setattr(windows_executor.subprocess, "Popen", Player)
    hands = windows_executor.WindowsExecutor()
    for line in (cmd, parse_action_line("tune j")):
        hands._play_rhythm(line.args, lambda x, y: (2 * x, 2 * y), threading.Event())
    assert songs == [{"offset": 0.0, "game": 2281, "tune": 0x20, "start": [1280, 1000]}, {"offset": 0.0, "game": 77, "tune": ord("J")}]
    with pytest.raises(RuntimeError, match="unknown key 'guitar'"):
        hands._play_rhythm({"tune": "guitar"}, lambda x, y: (x, y), threading.Event())


@pytest.mark.parametrize("hears", [True, False])
def test_it_listens_before_it_starts_the_game(monkeypatch, hears):
    did = []

    class Sound:
        def __init__(self, on_sound):
            self.open = SimpleNamespace(wait=lambda _s: did.append("listens") or hears)
            on_sound(5.0, b"first")
            on_sound(6.0, b"second")

        close = staticmethod(lambda: did.append("closed"))

    class Hands:
        _move_abs = staticmethod(lambda x, y: did.append((x, y)))
        _mouse_input = staticmethod(lambda flag: flag)
        _vk_input = staticmethod(lambda vk, up=False: (vk, "up" if up else "down"))
        _send_inputs = staticmethod(did.extend)

    def game(read, press, alive):
        assert alive() and read() == [(5.0, b"first"), (6.0, b"second")] and read() == []
        press()

    import windows.played_sound

    monkeypatch.setattr(windows.played_sound, "PlayedSound", Sound)
    monkeypatch.setattr(windows_rhythm, "WindowsExecutor", Hands)
    monkeypatch.setattr(windows_rhythm, "play_tune", game)
    if not hears:
        with pytest.raises(RuntimeError, match="cannot be heard"):
            windows_rhythm._play_tune({"tune": 0x20, "start": [3, 4]}, lambda: True)
        assert did == ["listens", "closed"]
        return
    windows_rhythm._play_tune({"tune": 0x20, "start": [3, 4]}, lambda: True)
    down, up = windows_rhythm.MOUSEEVENTF_LEFTDOWN, windows_rhythm.MOUSEEVENTF_LEFTUP
    assert did == ["listens", (3, 4), down, up, (0x20, "down"), (0x20, "up"), "closed"]
