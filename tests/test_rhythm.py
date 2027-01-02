"""Rhythm games: a drawn song goes in as pixels, the keys that come out are judged as the game would."""
import asyncio
import ctypes
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from skydive_agent.actions import rhythm, windows_executor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.rhythm import LaneReader, play_lanes
from skydive_agent.actions.windows_executor import WindowsExecutor
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.types import ScreenFrame

ROWS, NOTE = 1000, 28
COLOURS = np.array([(240, 240, 240), (90, 170, 255), (255, 210, 60), (240, 240, 240)], float)


class Song:
    """What the lanes look like at a time, with the things that get in the way of finding the notes."""

    def __init__(self, notes, lanes, speeds):
        self.notes, self.lanes, self.speeds = notes, lanes, speeds
        self.down, self.up = [None] * lanes, [-9.0] * lanes
        self.noise = np.random.default_rng(0)

    def way(self, t):
        ends = [at for at, _ in self.speeds[1:]] + [1e9]
        return sum((min(t, end) - at) * speed for (at, speed), end in zip(self.speeds, ends) if t > at)

    def draw(self, t):
        if t < 1.0:  # the menu the song is started from
            return np.random.default_rng(3).integers(0, 255, (ROWS, self.lanes, 3), np.uint8)
        here = self.way(t)
        img = np.full((ROWS, self.lanes, 3), 18.0)
        for lane in range(self.lanes):  # the light of a pressed key, which fades out afterwards
            light = 1.0 if self.down[lane] is not None else max(0.0, 1 - (t - self.up[lane]) / 0.12)
            img[:, lane] += (light * 110 * np.clip(1 - np.arange(ROWS) / 600, 0, 1))[:, None] * (0.5, 0.8, 1.0)
        for beat in np.arange(0, 20, 0.5):  # bar lines run with the notes
            if 0 <= (y := int(self.way(beat) - here)) < ROWS:
                img[y:y + 2] = 130
        for lane, start, end in self.notes:
            front, back = int(self.way(start) - here), int(self.way(end) - here)
            if front < ROWS and back + NOTE > 0:
                if end > start:
                    img[max(0, front):back + NOTE, lane] = COLOURS[lane % 4] * 0.45
                img[max(0, front):max(0, front + NOTE), lane] = COLOURS[lane % 4]
        for lane, since in enumerate(self.down):
            if since is not None and t - since < 0.15:  # the flash of a hit
                img[:90, lane] = 255
        return np.clip(img + self.noise.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

    def key(self, t, lane, press):
        if press:
            self.down[lane] = t
        else:
            self.down[lane], self.up[lane] = None, t


def _hard_song(lanes, per_s, secs):
    rng = np.random.default_rng(1)
    notes, free, t = [], [0.0] * lanes, 2.2
    while t < 2.2 + secs:
        for lane in rng.permutation(lanes)[:max(1, min(lanes, rng.poisson(2.2)))]:
            if t >= free[lane]:
                end = t + (rng.uniform(0.15, 1.2) if rng.random() < 0.15 else 0)
                notes.append((int(lane), t, end))
                free[lane] = end + 0.075
        t += 2.2 / (per_s * 1.6)
    return notes


@pytest.mark.parametrize(
    ("lanes", "per_s", "speeds", "screen_hz", "game_hz", "delay"),
    [
        (7, 28, [(0, 1600)], 180, 180, 0.0),
        (4, 20, [(0, 1600)], 60, 60, 0.025),
        (6, 24, [(0, 3000)], 180, 60, 0.011),
        (4, 16, [(0, 1600), (4, 2200), (6, 1100)], 180, 180, 0.0),
    ],
)
def test_a_hard_song_is_played_from_the_pixels_alone(lanes, per_s, speeds, screen_hz, game_hz, delay):
    notes = _hard_song(lanes, per_s, 6)
    song, reader = Song(notes, lanes, speeds), LaneReader(lanes, ROWS)
    presses, ups = [[] for _ in range(lanes)], [[] for _ in range(lanes)]
    shown, picture, look_at = None, None, 0.0
    for ms in range(int((max(n[2] for n in notes) + 0.5) * 1000)):
        t = ms / 1000
        if t >= look_at:
            look_at += 1 / screen_hz
            if shown != (frame := int((t - delay) * game_hz)):
                shown, picture = frame, song.draw(frame / game_hz)
            reader.see(t, picture)
        for lane, press in reader.due(t + delay):
            song.key(t, lane, press)
            (presses if press else ups)[lane].append(t)

    errors, changes = [], [at for at, _ in speeds[1:]]
    for lane in range(lanes):
        mine = sorted(n[1:] for n in notes if n[0] == lane)
        assert len(presses[lane]) == len(mine)  # none missed, no key hit for a light or a bar line
        for (start, end), press, up in zip(mine, presses[lane], ups[lane]):
            if not any(at < start < at + 0.2 for at in changes):  # what was on its way when the speed changed comes late
                errors.append(press - start)
            assert end == start or not changes and abs(up - end) < 0.06 or changes and up > press + 0.1
    assert len(errors) > 60
    usual = np.median(errors)  # how old the picture is, which `offset` can make up for
    assert abs(usual) < 0.01 and np.percentile(np.abs(errors - usual), 99) < 0.012


def test_playing_ends_with_every_key_up(monkeypatch):
    song = Song([(0, 2.6, 9.0), (1, 2.6, 9.0)], 2, [(0, 1600)])
    start, keys = time.perf_counter(), []
    stop = threading.Event()

    def send(events):
        keys.extend(events)
        for lane, press in events:
            song.key(time.perf_counter() - start, lane, press)

    def play(**kw):
        play_lanes(2, ROWS, lambda: song.draw(time.perf_counter() - start), send, lambda: not stop.is_set(), lead_s=0.0, **kw)

    threading.Timer(3.2, stop.set).start()
    interval = sys.getswitchinterval()
    play()
    assert sorted(keys[:2]) == [(0, True), (1, True)] and sorted(keys[2:]) == [(0, False), (1, False)]
    assert sys.getswitchinterval() == interval

    monkeypatch.setattr(rhythm, "IDLE_S", 0.6)
    stop.clear()
    song.notes = []
    keys.clear()
    with pytest.raises(RuntimeError, match="no notes came down"):
        play()
    assert keys == []


def test_rhythm_line_reaches_the_player_in_screen_pixels(monkeypatch):
    cmd = parse_action_line("rhythm 100 900 D=400 ;=500 '=600 offset=-15")
    assert cmd.args == {"from": 100, "line": 900, "lanes": [["d", 400], [";", 500], ["'", 600]], "offset": -15}
    for bad in ("rhythm", "rhythm 100 900", "rhythm 100 900 d", "rhythm 100 900 =5", "rhythm top 900 d=5"):
        assert parse_action_line(bad) is None
    frame = ScreenFrame(jpeg_bytes=b"", width=1001, height=501)
    line = translate_command_to_skydive(cmd, frame)[0]
    assert line == "rhythm 50 450 d=400 ;=500 '=600 offset=-15"
    assert "rhythm FROM_Y" in build_system_prompt("windows") and "rhythm FROM_Y" not in build_system_prompt("macos")

    songs, closed = [], threading.Event()

    class Player:
        returncode = 0

        def __init__(self, args, **_kw):
            assert args[1:] == ["-m", "skydive_agent.actions.windows_rhythm"]
            self.stdin = self.stdout = self

        def write(self, text):
            songs.append(json.loads(text))

        def poll(self):
            return 0 if closed.is_set() else None

        def read(self):
            return Player.said

        def flush(self):
            pass

        def close(self):
            closed.set()

        def wait(self, _timeout):
            assert closed.is_set()

    class User32:
        def GetForegroundWindow(self):
            return 77

    monkeypatch.setattr(windows_executor, "sys", type("S", (), {"platform": "win32", "executable": "python"}))
    monkeypatch.setattr(ctypes, "windll", type("W", (), {"user32": User32()}), raising=False)
    monkeypatch.setattr(windows_executor, "enable_windows_dpi_awareness", lambda: None)
    monkeypatch.setattr(windows_executor, "get_windows_primary_bounds", lambda: (0, 0, 2002, 1002))
    monkeypatch.setattr(windows_executor, "get_windows_virtual_bounds", lambda: (0, 0, 2002, 1002))
    monkeypatch.setattr(windows_executor, "check_windows_uipi_target", lambda *_a: (True, ""))
    monkeypatch.setattr(windows_executor.subprocess, "Popen", Player)
    ex = WindowsExecutor(coord_space="pixel")

    async def stopped_by(end):
        closed.clear()
        task = asyncio.create_task(ex.execute(parse_action_line(line), frame))
        await asyncio.sleep(0.1)
        # Another command in between must not take the way to stop the song
        assert (await ex.execute(parse_action_line("wait 1"), frame)).ok and not closed.is_set()
        end(task)
        return (await asyncio.gather(task, return_exceptions=True))[0]

    Player.said = "done\n"
    assert asyncio.run(stopped_by(lambda _task: ex.let_go())).ok
    assert songs[0]["xs"] == [800, 1000, 1201] and (songs[0]["from"], songs[0]["line"]) == (100, 901)
    assert songs[0]["vks"] == [0x44, 0xBA, 0xDE] and songs[0]["game"] == 77 and songs[0]["offset"] == -15
    assert isinstance(asyncio.run(stopped_by(lambda task: task.cancel())), asyncio.CancelledError)
    Player.said = "stopped playing: another window came to the front\n"
    assert "another window" in asyncio.run(stopped_by(lambda _task: closed.set())).error
    Player.said, line = "done\n", 'rhythm osu "Song [Hard]" offset=5'
    assert asyncio.run(stopped_by(lambda _task: closed.set())).ok
    assert songs[-1] == {"map": "Song [Hard]", "offset": 5, "game": 77}


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 only")
def test_the_player_process_starts_and_reports_what_is_wrong(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    lanes = {"from": 5, "line": 50, "lanes": [["d", 10]], "offset": 0}  # refused before it looks or types
    with pytest.raises(RuntimeError, match="too close together"):
        WindowsExecutor()._play_rhythm(lanes, lambda x, y: (x, y), threading.Event())


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 only")
def test_the_player_itself_gets_its_turn_before_other_programs():
    code = (
        "import ctypes; from ctypes import wintypes; from skydive_agent.actions import windows_rhythm as player\n"
        "player.play = lambda song, stop: print(hex(ctypes.windll.kernel32.GetPriorityClass(wintypes.HANDLE(-1))))\n"
        "player.main()"
    )
    src = Path(windows_executor.__file__).parents[2]
    played = subprocess.run([sys.executable, "-c", code], cwd=src, input="{}\n", capture_output=True, text=True, timeout=60, creationflags=0x08000000)
    assert played.stdout.split() == ["0x8000", "done"], played.stderr
