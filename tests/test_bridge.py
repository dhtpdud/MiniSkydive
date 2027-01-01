"""Bridges and roofs: a drawn game goes in as pixels, and strokes that miss a bank let its walker fall."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from skydive_agent.actions import bridge, windows_rhythm
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import WindowsExecutor
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.types import ScreenFrame

W, H = 800, 450
LEFT, TOP, PAGE_W, PAGE_H = 60, 50, 920, 560
TALL, LAYS, ALOFT = 33, 600.0, 88  # the walker, how fast a line follows the mouse, and how high above the ground ice is stopped
SKY, WATER, NAVY, WHITE, RED = (110, 62, 72), (108, 63, 26), (61, 33, 20), (253, 248, 252), (90, 60, 235)
ORANGE, BROWN, SHADE, PAGE = (60, 150, 255), (34, 26, 73), (240, 211, 160), (24, 15, 10)


def level(speed, banks, fish=(), ice=(), ink=1300, breaks=(), ends=None, lift=None):
    return SimpleNamespace(lift=lift, speed=speed, banks=banks, fish=list(fish), ice=list(ice), ink=ink, breaks=list(breaks), ends=ends)


def scenery():
    """Dark sky that gets pink, snow that falls, and mountains with white tops. They are behind everything and run more slowly."""
    far = np.linspace(SKY, (150, 110, 200), H)[:, None].repeat(2 * W, axis=1).astype(np.uint8)
    xs, ys = np.arange(2 * W), np.arange(H)[:, None]
    for apart, top, steep, colour in ((267, 120, 1.0, (190, 145, 185)), (160, 235, 0.8, (150, 95, 100))):
        slope = top + steep * np.abs(xs % apart - apart / 2)
        far[ys > slope] = colour
        far[(ys > slope) & (ys < top + 22)] = (250, 225, 235)
    rng = np.random.default_rng(0)
    for x, y in zip(rng.integers(0, 2 * W, 150), rng.integers(0, H, 150)):
        far[y:y + 2, x:x + 2] = WHITE
    return far


SCENERY = scenery()
DEEP = np.linspace((244, 223, 178), (120, 70, 30), 130).astype(np.uint8)[:, None]


class Game:
    """Levels one after the other. Time passes only as it is looked at, and the mouse is checked all the time."""

    def __init__(self, levels, hz=20, lag=0.0):
        self.levels, self.hz, self.lag = levels, hz, lag
        self.now, self.number, self.state, self.since = 0.0, 0, "play", 0.0
        self.rng = np.random.default_rng(1)
        self.held, self.events, self.wrong = False, 0, []
        self.results = []
        self.enter()

    def enter(self):
        self.level, self.entered = self.levels[self.number], self.now
        self.drawn = np.zeros((H, self.level.banks[-1][1] + W), bool)
        self.used, self.falls, self.hits, self.stuck, self.eaten, self.fallen, self.broken = 0.0, 0, 0, 0.0, set(), set(), set()
        self.at, self.mouse, self.under = None, [], 0.0  # where the line has come to, and where it still has to go
        self.camera = 0.0
        self.put(116.0)

    def put(self, x):
        self.x, self.y = x, float(self.ground(x))

    def ground(self, x):
        return next((y for a, b, y in self.level.banks if a <= x < b), H)

    def step(self, dt):
        for _ in range(max(1, round(dt * 240))):
            self._step(dt / max(1, round(dt * 240)))

    def _step(self, dt):
        self.now += dt
        if self.state == "pause" and self.now - self.since > 5.0:
            self.number += 1
            if self.number == len(self.levels):
                self.state = "results"
            else:
                self.state = "play"
                self.enter()
        if self.state != "play":
            return
        self.lay(LAYS * dt)
        self.camera += float(np.clip(max(0.0, self.x - 260) - self.camera, -300 * dt, 300 * dt))
        if self.now - self.entered < 3.0 or self.now < self.under:
            return  # "3 seconds to go", or he is under water
        self.walk(self.level.speed * dt)
        for n, (x, y) in enumerate(self.level.fish):
            if abs(x - self.x) < 18 and self.y - TALL - 4 < y < self.y + 4:
                self.eaten.add(n)
        for n, x in enumerate(self.level.ice):
            if n not in self.fallen and x - self.x < 15:
                self.fallen.add(n)
                self.hits += not self.drawn[60:int(self.y) - TALL, x - 7:x + 8].any(axis=0).all()
        for n, x in enumerate(self.level.breaks):
            if n not in self.broken and x - self.x < 130:
                self.broken.add(n)
                self.drawn[:, x - 12:x + 12] = False
        if self.x > self.level.banks[-1][1] - 100 or self.level.ends and self.now - self.entered > self.level.ends:
            self.results.append(SimpleNamespace(falls=self.falls, hits=self.hits, fish=len(self.eaten), ink=self.used, stuck=self.stuck))
            self.state, self.since = "pause", self.now

    def walk(self, by):
        x = self.x + by
        rows = [int(y) for y in (*np.flatnonzero(self.drawn[:, int(x)]), self.ground(x)) if y < H]
        rows = [y for y in rows if y - 1 not in rows]  # the upper edge of each line
        if any(self.y - TALL < y < self.y - 5 for y in rows) or any(self.y - 5 > y for a, b, y in self.level.banks if a <= x < b):
            self.stuck += by / self.level.speed  # a line or a bank in his way is a wall
            return
        self.x = x
        below = [y for y in rows if self.y - 5 <= y <= self.y + 20]
        if below:
            self.y = float(min(below))
            return
        self.falls += 1
        self.under = self.now + 1.1
        self.put(max(a for a, b, _ in self.level.banks if a < self.x) + 30.0)

    def lay(self, far):
        """The line follows the mouse no faster than this, and through places on the screen: the world may have moved on."""
        while self.mouse and far > 0:
            x, y, new = self.mouse[0]
            to = x + self.camera, y
            if new or self.at is None:
                self.at = to
                self.mouse.pop(0)
                continue
            long = float(np.hypot(to[0] - self.at[0], to[1] - self.at[1]))
            share = min(1.0, far / max(long, 1e-9))
            end = tuple(a + (b - a) * share for a, b in zip(self.at, to))
            for t in np.linspace(0, 1, int(long * share) + 2):
                px, py = (int(a + (b - a) * t) for a, b in zip(self.at, end))
                if self.used < self.level.ink:
                    self.drawn[max(0, py - 2):py + 3, max(0, px - 2):px + 3] = True
            self.used += min(far, long)
            far -= long
            self.at = end
            if share == 1.0:
                self.mouse.pop(0)

    def picture(self):
        page = np.full((PAGE_H, PAGE_W, 3), PAGE, np.uint8)
        paused = self.now - self.since if self.state == "pause" else 0.0
        if self.state == "results" or paused > 1.5:
            page[60:440, 310:610] = (46, 30, 20)  # a dark card, with "Run again" on it or the seconds to the next level
            page[100:140, 330:430] = WHITE
            page[380:410, 330:400] = (255, 225, 130)
            return page
        cam = int(self.camera)
        game = SCENERY[:, cam // 3 % W:cam // 3 % W + W].copy()
        game[int(0.85 * H):] = WATER
        for a, b, y in self.level.banks:
            a, b = max(0, a - cam), W if b == self.level.banks[-1][1] else min(W, b - cam)
            if a < b:
                game[y:y + 130, a:b] = DEEP[:H - y]
                game[y:y + 11, max(0, a - 4):b + 4] = WHITE  # the snow hangs over
        home, y = self.level.banks[-1][1] - 80 - cam, self.level.banks[-1][2]
        if home < W:
            game[y - 50:y, home:home + 110] = (235, 225, 215)
            game[y - 33:y, home + 130:home + 156] = NAVY  # another one waits there
        line = self.drawn[:, cam:cam + W]
        below = np.zeros_like(line)
        below[2:] = line[:-2]
        game[below] = SHADE
        game[line] = WHITE
        if self.level.lift and 0 < self.level.lift - cam < W - 84:
            x, y = self.level.lift - cam, int(280 + 50 * np.sin(2 * self.now))
            game[y:y + 7, x:x + 84] = WHITE
            game[y + 7:y + 16, x:x + 84] = (240, 215, 155)
        for n, (x, y) in enumerate(self.level.fish):
            if n not in self.eaten and 14 < x - cam < W - 14:
                light = game[y - 14:y + 15, x - cam - 14:x - cam + 14]
                light[:] = (0.7 * light + 0.3 * np.array((60, 190, 255))).astype(np.uint8)
                game[y - 4:y + 5, x - cam - 8:x - cam + 9] = ORANGE
        for n, x in enumerate(self.level.ice):
            x, at = x - cam, x
            if n not in self.fallen and 50 < x < W - 50:
                game[:40, x - 6:x + 6] = WHITE
                if at - self.x < 330:
                    up = self.ground(at) - ALOFT
                    game[45:up - 10:6, x] = (150, 200, 250)
                    game[up - 4:up + 5, x - 42:x + 42] = BROWN
                    game[up - 2:up + 3, x - 40:x + 40] = ORANGE
                    dot = x - 36 + int(self.now * 60) % 72
                    game[up - 8:up + 9, dot - 8:dot + 8] = (200, 215, 235)
        if self.now >= self.under:
            x, y = int(self.x) - cam, int(self.y)
            game[y - TALL:y - 20, x - 9:x + 12] = NAVY
            game[y - 20:y - 16, x - 16:x + 12] = RED
            game[y - 16:y - 1, x - 13:x + 1] = NAVY
            game[y - 16:y - 2, x + 1:x + 12] = WHITE
            game[y - 3:y + 2, x - 7:x + 11] = ORANGE
        game[20:100, 250:550] = (60, 30, 35)  # what the game says
        left = max(0.0, 1 - self.used / max(1, self.level.ink))
        game[24:36, 55:206] = (90, 50, 50)
        game[24:36, 55:55 + int(151 * left)] = (255, 235, 170)
        done = np.clip((self.x - 116) / (self.level.banks[-1][1] - 216), 0, 1)
        game[27:31, 328:520] = (110, 80, 80)
        game[27:31, 328:328 + int(192 * done)] = WHITE
        for x in (702, 761):
            game[404:446, x - 21:x + 21] = (120, 80, 60)
        game = (game * (1 - min(0.5, paused))).astype(np.uint8)
        page[TOP:TOP + H, LEFT:LEFT + W] = game
        return page

    def look(self, box, step):
        shown = self.picture()
        self.step(self.rng.uniform(0.8, 1.2) / self.hz + (self.lag if self.rng.random() < 0.05 else 0))
        left, top, right, bottom = box or (0, 0, PAGE_W, PAGE_H)
        return shown[top:bottom:step, left:right:step]

    def _mouse(self, what, x=None, y=None):
        self.events += 1
        if self.state != "play" and what != "up" and self.now - self.since > 0.15 + 2 / self.hz:  # sooner it cannot be seen
            self.wrong.append((what, self.state))
        if x is not None:
            if not (LEFT <= x < LEFT + W and TOP <= y < TOP + 400):  # the buttons are below
                self.wrong.append((what, x, y))
            if self.state == "play":
                self.mouse.append((x - LEFT, y - TOP, what == "down"))
        self.held = what != "up"

    def down(self, x, y):
        assert not self.held
        self._mouse("down", x, y)

    def move(self, x, y):
        assert self.held
        self._mouse("move", x, y)

    def up(self):
        self._mouse("up")

    def play(self, monkeypatch, alive=lambda: True):
        monkeypatch.setattr(bridge, "time", SimpleNamespace(perf_counter=lambda: self.now, sleep=self.step))
        player = bridge.Player(self.look, self, lambda: self.now < 300 and alive())
        try:
            return player.play()
        finally:
            assert not self.held and self.wrong == []


def ladder(seed, gaps=2):
    """Wider gaps from level to level, banks of different heights, fish above each gap, and ice from the second level on."""
    rng, levels = np.random.default_rng(seed), []
    for n, speed in enumerate((60, 75, 90)):
        banks, fish, ice, x, y = [], [], [], 0, 312
        for k in range(gaps):
            long = int(rng.integers(170, 230)) + 100 * (k == 0)
            banks.append((x, x + long, y))
            gap, to = int(rng.integers(85, 120 + 70 * n)), int(np.clip(y + rng.integers(-35, 36), 290, 355))
            if n and rng.random() < 0.7:
                ice.append(x + long + gap + 90)
            fish += [(x + long + gap // 2 + at, min(y, to) - 55 - int(rng.integers(0, 6))) for at in ((-18, 0, 18) if n < 2 else (-50, 0, 50))]
            x, y = x + long + gap, to
        banks.append((x, x + 350, y))
        levels.append(level(speed, banks, fish, ice))
    return levels


def gaps(one):
    return sum(after[0] - before[1] for before, after in zip(one.banks, one.banks[1:]))


@pytest.mark.parametrize(("seed", "how"), [(1, {}), (2, {"hz": 35}), (3, {"lag": 0.08})])
def test_all_levels_are_walked_without_a_fall_and_with_every_fish(monkeypatch, seed, how):
    game = Game(ladder(seed)[bool(how):], **how)
    game.play(monkeypatch)
    assert game.state == "results" and len(game.results) == len(game.levels)
    assert [(r.falls, r.hits, round(r.stuck, 1)) for r in game.results] == [(0, 0, 0)] * len(game.levels)
    assert [r.fish for r in game.results] == [len(one.fish) for one in game.levels]
    assert any(one.ice for one in game.levels) and all(r.ink < 0.8 * one.ink for r, one in zip(game.results, game.levels))


def test_a_broken_bridge_is_mended_and_not_drawn_anew(monkeypatch):
    whole, broken = (Game([level(80, [(0, 300, 320), (450, 800, 320)], breaks=at)]) for at in ([], [375]))
    for game in (whole, broken):
        game.play(monkeypatch)
        assert game.results[0].falls == 0
    assert broken.broken == {0} and 15 < broken.results[0].ink - whole.results[0].ink < 90


def test_a_line_that_ends_below_the_edge_of_a_bank_gets_a_ramp(monkeypatch):
    game = Game([level(80, [(0, 300, 330), (420, 800, 310)])])
    game.drawn[328:333, 280:420] = True
    game.play(monkeypatch)
    assert game.results[0].falls == 0 and game.results[0].stuck == 0 and game.results[0].ink < 80


def test_a_gap_whose_other_side_is_not_in_view_yet(monkeypatch):
    game = Game([level(90, [(0, 300, 320), (1000, 1350, 310)])])
    game.play(monkeypatch)
    assert game.results[0].falls == 0 and game.results[0].ink < 1.25 * gaps(game.level)


def test_ice_that_goes_up_and_down_in_a_gap_is_neither_ground_nor_a_reason_to_begin_anew(monkeypatch):
    """Whether he can stand on it is not known: the bridge goes from bank to bank."""
    game = Game([level(90, [(0, 300, 320), (600, 950, 310)], lift=410)])
    game.play(monkeypatch)
    assert game.results[0].falls == 0 and game.results[0].ink < 1.25 * gaps(game.level)


@pytest.mark.parametrize("gray", [56, 148])
def test_the_bars_of_a_browser_around_the_page_are_not_the_game(gray):
    """They are as bright as the game and hang together: tabs on the left, an address bar above and a status bar below."""
    window = np.full((PAGE_H + 200, PAGE_W + 320, 3), PAGE, np.uint8)
    window[:120] = window[-50:] = window[:, :300] = gray
    window[120:-80, 310:-10] = Game(ladder(1)).picture()
    box = np.multiply(bridge.find_game(window[::4, ::4]), 4)
    edges = np.array([310 + LEFT, 120 + TOP, 310 + LEFT + W, 120 + TOP + H])
    assert (abs(box - edges) <= 4).all()  # its own bars are thin, so a few pixels more would miss them


def test_a_line_that_is_hidden_for_a_moment_is_not_drawn_again(monkeypatch):
    class Flickers(Game):
        def picture(self):
            line = self.drawn
            if int(self.now * 20) % 10 == 0:
                self.drawn = np.zeros_like(line)
            try:
                return super().picture()
            finally:
                self.drawn = line

    still, flickering = (kind([level(80, [(0, 300, 320), (450, 800, 320)])]) for kind in (Game, Flickers))
    for game in (still, flickering):
        game.play(monkeypatch)
        assert game.results[0].falls == 0
    assert abs(flickering.results[0].ink - still.results[0].ink) < 15


def test_a_steep_line_before_a_blue_mountain_is_a_line(monkeypatch):
    """Ice that goes up and down has blue below its white too, but it is level."""
    picture = Game([level(80, [(0, 300, 320), (600, 950, 320)])]).picture()[TOP:TOP + H, LEFT:LEFT + W]
    picture[200:340, 310:590] = (130, 85, 40)
    for x in range(300, 400):
        y = int(315 - 0.8 * (x - 300))
        picture[y:y + 5, x] = WHITE
    scene = bridge.see(picture)
    assert scene.lifts == [] and scene.lines[:, 315:395].any(axis=0).mean() > 0.95


def test_fish_wait_when_the_ink_is_needed_for_the_rest_of_the_way(monkeypatch):
    banks = [(0, 300, 320), (420, 650, 320), (790, 1020, 320), (1160, 1390, 320), (1530, 1900, 320)]
    fish = [(a[1] + (b[0] - a[1]) // 2 + at, 255) for a, b in zip(banks, banks[1:]) for at in (-18, 0, 18)]
    scarce, plenty = (Game([level(80, banks, fish, ink=ink)]) for ink in (800, 1600))
    for game in (scarce, plenty):
        game.play(monkeypatch)
        assert game.results[0].falls == 0 and game.results[0].ink < game.level.ink
    assert 0 < scarce.results[0].fish < plenty.results[0].fish == len(fish)


def test_nothing_is_touched_between_two_levels(monkeypatch):
    """The game stays in view for a while, darker, with the walker and a gap without a bridge in it. Then there is a card."""
    game = Game([level(30, [(0, 300, 320), (420, 900, 320)], ink=0, ends=6.0)] * 2)
    game.play(monkeypatch)
    assert game.events > 0 and len(game.results) == 2  # it tried while the game was running. `play` looks at the rest


def test_the_house_at_the_end_is_not_climbed(monkeypatch):
    game = Game([level(90, [(0, 700, 320)])])
    game.play(monkeypatch)
    assert game.events == 0 and len(game.results) == 1


def test_without_ink_it_does_not_scribble(monkeypatch):
    game = Game([level(60, [(0, 300, 320), (500, 850, 320)], ink=60)])
    game.play(monkeypatch, lambda: game.now < 20)
    assert game.events < 20 * 60 and game.falls > 1


def test_the_button_comes_up_when_it_is_stopped_within_a_stroke(monkeypatch):
    game = Game([level(80, [(0, 300, 320), (500, 850, 320)])])
    game.play(monkeypatch, lambda: game.events < 5)
    assert game.events in (5, 6) and not game.held


def test_a_page_without_the_game_is_left_alone(monkeypatch):
    game = Game([level(80, [(0, 300, 320), (500, 850, 320)])])
    game.state = "results"
    with pytest.raises(RuntimeError, match="no game was seen"):
        game.play(monkeypatch)
    assert game.events == 0 and game.now < 40


def test_bridge_line_reaches_the_player(monkeypatch):
    cmd = parse_action_line("bridge")
    assert cmd.verb == "rhythm" and cmd.args == {"bridge": True}  # so it can be stopped, and waits, as `rhythm` does
    assert parse_action_line("Bridge the gap between the banks") is None
    assert translate_command_to_skydive(cmd, ScreenFrame(jpeg_bytes=b"", width=1000, height=500))[0] == "bridge"
    assert "\n     bridge   (" in build_system_prompt("windows") and "draw-a-way" not in build_system_prompt("macos").lower()

    songs = []

    class Process:
        returncode = 0

        def __init__(self, *_args, **_kw):
            self.stdin = self.stdout = self

        write = staticmethod(lambda text: songs.append(json.loads(text)))
        flush = close = wait = staticmethod(lambda *_a: None)
        poll = staticmethod(lambda: 0)
        read = staticmethod(lambda: "done\n")

    from skydive_agent.actions import windows_executor

    monkeypatch.setattr(windows_executor.ctypes, "windll", SimpleNamespace(
        user32=SimpleNamespace(GetForegroundWindow=lambda: 77)), raising=False)
    monkeypatch.setattr(windows_executor.subprocess, "Popen", Process)
    WindowsExecutor()._play_rhythm(cmd.args, lambda x, y: (x, y), threading.Event())
    assert songs == [{"offset": 0.0, "game": 77, "bridge": True}]


def test_the_window_in_front_is_looked_at_and_drawn_in_its_own_pixels(monkeypatch):
    """A window at (100, 50) and twice as large: what is looked at and drawn must fit to the screen."""
    game = Game([level(80, [(0, 300, 320), (420, 800, 310)])])
    open_regions, spot = [], []

    class Region:
        def __init__(self, x, y, w, h):
            self.box = (x - 100, y - 50, w, h)
            open_regions.append(self)

        def read(self):
            x, y, w, h = self.box
            large = game.look(None, 1).repeat(2, axis=0).repeat(2, axis=1)[y:y + h, x:x + w]
            return np.concatenate([large, np.zeros_like(large[..., :1])], axis=2)

        def close(self):
            open_regions.remove(self)

    class Hands:
        _mouse_input = staticmethod(lambda flag: flag)

        @staticmethod
        def _move_abs(x, y):
            spot[:] = (x - 100) / 2, (y - 50) / 2
            if game.held:
                game.move(*spot)

        @staticmethod
        def _send_inputs(flags):
            game.down(*spot) if flags == [windows_rhythm.MOUSEEVENTF_LEFTDOWN] else game.up()

    monkeypatch.setattr(windows_rhythm, "ScreenRegion", Region)
    monkeypatch.setattr(windows_rhythm, "WindowsExecutor", Hands)
    monkeypatch.setattr(windows_rhythm, "_inside", lambda _w: (SimpleNamespace(x=100, y=50), (2 * PAGE_W, 2 * PAGE_H)))
    monkeypatch.setattr(bridge, "time", SimpleNamespace(perf_counter=lambda: game.now, sleep=game.step))
    windows_rhythm._play_bridges({"game": 77}, lambda: game.now < 60)
    assert game.results[0].falls == 0 and game.wrong == [] and open_regions == [] and not game.held
