"""osu! circles: the beatmap file says what to hit, the closing rings on the screen say when."""
import os
import sys
import threading

import numpy as np
import pytest

from skydive_agent.actions import osu
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import WindowsExecutor
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.api.skydive_session import translate_command_to_skydive

HEAD = """osu file format v14

[General]
StackLeniency: 0.7
Mode: 0

[Metadata]
Title:Test Song
TitleUnicode:테스트 노래
Artist:Nobody
Creator:{creator}
Version:{version}

[Difficulty]
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:2
SliderTickRate:1

[TimingPoints]
0,500,4,2,1,50,1,0
3000,-50,4,2,1,50,0,0

[HitObjects]
"""


def _map(*lines, creator="Me", version="Hard"):
    return HEAD.format(creator=creator, version=version) + "\n".join(lines)


def test_reading_a_beatmap():
    m = osu.read_beatmap("\ufeff" + _map(
        "100,100,1000,1,0,0:0:0:0:",
        "100,200,2000,2,0,L|200:200,2,100",  # 200 px per 500 ms, there and back
        "100,200,3000,6,0,L|150:200,1,100",  # twice as fast, and longer than its points
        "256,192,4000,12,0,5000,0:0:0:0:",
        "0,100,6000,2,0,P|100:0|200:100,1,314.159",
        "0,0,7000,2,0,B|100:0|100:0|100:100,1,150",  # a corner
        "300,300,9000,1,0", "300,300,9100,1,0", "300,300,9200,5,0",  # a pile
    ))
    assert m.name == "Test Song [Hard]" and m.preempt == pytest.approx(0.6) and m.radius == pytest.approx(36.48)
    there_and_back, fast, spinner, arc, corner = m.hits[1:6]
    assert (there_and_back.start, there_and_back.end) == pytest.approx((2.0, 2.5))
    assert there_and_back.at(2.125) == pytest.approx([150, 200]) and there_and_back.at(2.5) == pytest.approx([100, 200])
    assert fast.end == pytest.approx(3.125) and fast.at(9) == pytest.approx([200, 200])
    assert spinner.end == 5 and np.hypot(*(spinner.at(4.3) - (256, 192))) == pytest.approx(60)
    assert arc.at((arc.start + arc.end) / 2) == pytest.approx([100, 0], abs=0.5)
    assert corner.at(corner.start + (corner.end - corner.start) * 2 / 3) == pytest.approx([100, 0], abs=0.5)
    assert [hit.path[0][0] for hit in m.hits[6:]] == pytest.approx([300 - 2 * 3.648, 300 - 3.648, 300])
    with pytest.raises(RuntimeError, match="empty"):
        osu.read_beatmap(_map())


def test_finding_a_beatmap(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "none"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    folder = tmp_path / "osu!" / "Songs" / "1 Test"
    folder.mkdir(parents=True)

    def write(name, age=0, **about):
        path = folder / f"{name}.osu"
        path.write_text(_map("1,1,1,1,0", **about), "utf-8")
        os.utime(path, (1e9 - age, 1e9 - age))
        return path

    write("old", age=99)
    write("in the title", version="Song")
    hard, very_hard = write("hard"), write("very hard", version="Very Hard")
    assert osu.find_beatmap("test song [HARD]") == hard
    assert osu.find_beatmap("Nobody - 테스트 노래 [Very Hard]") == very_hard
    with pytest.raises(RuntimeError, match=r"did you mean Test Song \[Very Hard\]"):
        osu.find_beatmap("Test Sonq [Very Hard]")
    other = write("other", creator="You")
    with pytest.raises(RuntimeError, match="add the mapper, one of Me, You"):
        osu.find_beatmap("Test Song [Hard]")
    assert osu.find_beatmap("Test Song [Hard] by You") == other


SIZE = (640, 480)


class Game:
    """Draws the rings over noise, after a menu, and notes which hits are clicked when."""

    def __init__(self, beatmap, began, gone=1e9):
        self.map, self.began, self.gone = beatmap, began, gone
        self.noise = np.random.default_rng(1).integers(0, 60, (SIZE[1], SIZE[0], 4), np.uint8)
        self.y, self.x = np.mgrid[: SIZE[1], : SIZE[0]]
        self.cursor, self.down, self.clicks = (0.0, 0.0), set(), []

    def look(self, now):
        song, picture = now - self.began, self.noise.copy()
        if song > self.gone or now < 0.5:
            return self.noise * 3
        for hit in self.map.hits:
            left = (hit.start - song) / self.map.preempt
            if hit.kind != "spinner" and 0 < left < 1:
                x, y = hit.path[0] + (64, 56)
                size = 1.02 * self.map.radius * (1 + 3 * left)
                ring = np.abs(np.hypot(self.x - x, self.y - y) - size) < 0.035 * size
                picture[ring] = int(60 + 190 * min(1, 1.2 * (1 - left)))
        return picture

    def send(self, now, spot, keys):
        self.cursor = spot or self.cursor
        for key, press in keys:
            (self.down.add if press else self.down.remove)(key)
            if press:
                self.clicks.append((now - self.began, np.array(self.cursor) - (64, 56)))


def _play(monkeypatch, game, secs):
    now = [0.0]

    def run(look, act, alive):
        while now[0] < secs and alive() and act(now[0]):
            if round(now[0] * 1000) % 16 == 0:
                look()
            now[0] += 0.002

    monkeypatch.setattr(osu, "run", run)
    monkeypatch.setattr(osu, "time", type("T", (), {"perf_counter": staticmethod(lambda: now[0])}))
    osu.play_osu(
        game.map, SIZE, lambda: game.look(now[0]), lambda spot, keys: game.send(now[0], spot, keys), lambda: True, lead_s=0.0
    )


def test_a_map_is_played_by_its_rings(monkeypatch):
    rng = np.random.default_rng(2)
    lines = [f"{rng.integers(20, 490)},{rng.integers(20, 360)},{2000 + 140 * i},1,0" for i in range(12)]
    lines[:0] = ["256,192,0,12,0,1000"]  # over before the first ring shows where the song is
    lines += ["60,60,4000,2,0,L|260:60,2,200", "256,192,5400,12,0,6000", "300,200,6300,1,0"]
    game = Game(osu.read_beatmap(_map(*lines)), began=-0.6)
    _play(monkeypatch, game, 9.0)
    assert len(game.clicks) == len(lines) - 1 and not game.down
    for hit, (when, where) in zip(game.map.hits[1:], game.clicks):
        assert abs(when - hit.start) < 0.02
        assert hit.kind == "spinner" or np.hypot(*(where - hit.path[0])) < 5


def test_playing_stops_when_the_map_is_not_on_the_screen(monkeypatch):
    lines = [f"{50 + 30 * (i % 10)},{100 + 90 * (i % 3)},{1500 + 200 * i},1,0" for i in range(60)]
    game = Game(osu.read_beatmap(_map(*lines)), began=-0.3, gone=3.0)
    with pytest.raises(RuntimeError, match="no longer on the screen"):
        _play(monkeypatch, game, 12.0)
    assert not game.down and game.clicks[-1][0] < 6.5
    game = Game(osu.read_beatmap(_map(*lines)), began=-0.3, gone=0.0)
    monkeypatch.setattr(osu, "_WAIT_S", 2.0)
    with pytest.raises(RuntimeError, match="did not show up"):
        _play(monkeypatch, game, 12.0)
    assert not game.clicks


def test_the_command():
    cmd = parse_action_line('rhythm osu "Test Song [Very Hard]" offset=-8')
    assert cmd.verb == "rhythm" and cmd.args == {"map": "Test Song [Very Hard]", "offset": -8}
    assert parse_action_line(translate_command_to_skydive(cmd, None)[0]).args == cmd.args
    assert parse_action_line("rhythm osu ") is None and "rhythm osu " in build_system_prompt("windows")


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 only")
def test_the_player_process_names_the_maps_it_has(tmp_path, monkeypatch):
    folder = tmp_path / "osu" / "files" / "a" / "ab"
    folder.mkdir(parents=True)
    bookmarks = "[Editor]\nBookmarks: " + ",".join(map(str, range(9000))) + "\n\n[Metadata]"
    (folder / "ab12").write_text(_map("1,1,1,1,0").replace("[Metadata]", bookmarks), "utf-8")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match=r"did you mean Test Song \[Hard\]\?"):
        WindowsExecutor()._play_rhythm({"map": "Test Song [Hart]", "offset": 0}, lambda x, y: (x, y), threading.Event())
