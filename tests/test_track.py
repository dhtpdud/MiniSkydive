"""Shell games: a drawn game goes in as pixels, and it judges the clicks that come out."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from skydive_agent.actions import track, windows_rhythm
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import WindowsExecutor
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.types import ScreenFrame

H, W = 180, 480
SHADE = (1 - 0.12 * np.abs(np.linspace(-1, 1, W)))[None, :, None]
LOOKS = {  # table, object, its band, what it hides
    "cups": ((25, 80, 70), (190, 40, 35), (230, 190, 90), (250, 245, 220)),
    "cards": ((235, 235, 240), (40, 60, 150), (120, 140, 220), (200, 30, 40)),
}


class Game:
    """Rounds of (cups, right one, swaps, seconds per swap), one after the other. Time passes only as it is looked at."""

    def __init__(self, rounds, look="cups", hz=60, stalls=0.0, starts=0.0, hover=False):
        self.rounds, self.colours, self.hz, self.stalls, self.hover = rounds, LOOKS[look], hz, stalls, hover
        self.now, self.round, self.began, self.picks, self.early = starts, 0, 0.0, [], 0
        self.mouse, self.picked_at, self.shown = None, None, None
        self.rng = np.random.default_rng(1)
        self.frozen, self.state = 0.0, None

    lift = 3.0

    def places(self):
        n = self.rounds[self.round][0]
        return [int((i + 0.5) * W * 0.8 / n + W * 0.1) for i in range(n)]

    def when(self):
        _, _, swaps, took = self.rounds[self.round]
        shuffled = 2.6 + len(swaps) * (took + min(0.13, took / 8))
        return self.now - self.began, shuffled

    def answer(self):
        _, right, swaps, _ = self.rounds[self.round]
        for pair in swaps:
            right = sum(pair) - right if right in pair else right
        return right

    def objects(self):
        """(x, how far up, size) of each, the ones behind first."""
        n, right, swaps, took = self.rounds[self.round]
        t, shuffled = self.when()
        xs, still = self.places(), [[x, 0.0, 1.0] for x in self.places()]
        if self.picked_at is not None:
            up = min(1.0, (self.now - self.picked_at) / 0.2)
            for i in {self.picks[-1], self.answer()}:
                still[i][1] = 40 * up
        elif 0.7 < t < 2.0:
            still[right][1] = 40 * min(1.0, (t - 0.7) / 0.3, (2.0 - t) / 0.3)
        elif 2.6 <= t < shuffled:
            k, into = divmod(t - 2.6, took + min(0.13, took / 8))
            p = min(1.0, into / took)
            way, arc = p * p * (3 - 2 * p), np.sin(np.pi * p)
            for i, j, side in ((*swaps[int(k)], 1), (*swaps[int(k)][::-1], -1)):
                still[i] = [xs[i] + (xs[j] - xs[i]) * way, -side * 7 * arc, 1 + side * 0.12 * arc]
        elif t >= shuffled and self.hover and self.mouse is not None:
            for thing in still:
                if abs(self.mouse[0] - thing[0]) < 14:
                    thing[1] = self.lift
        return sorted(still, key=lambda thing: thing[2])

    def draw(self):
        t = self.when()[0]
        state = repr((self.round, t % 2 < 1, t < 0.3, 0.7 < t < 2.0, self.picked_at, self.round < len(self.rounds) and self.objects()))
        if state != self.state:
            self.state, self.drawn = state, self._draw(t)
        return self.drawn

    def _draw(self, t):
        table, body, band, hidden = self.colours
        img = np.empty((H, W, 3), float)
        img[:] = table
        img *= SHADE
        img[:12, 180:300] = (255, 200, 60) if t % 2 < 1 else (90, 200, 255)  # a banner
        if self.round >= len(self.rounds):
            return img.astype(np.uint8)
        right = self.answer() if self.picked_at is not None else self.rounds[self.round][1]
        if self.picked_at is not None or 0.7 < t < 2.0:
            x = self.places()[right]
            img[128:137, x - 4:x + 4] = hidden
        if t < 0.3:  # the title of the round covers the middle of the row
            img[100:128, 200:280] = 240
        for x, up, size in self.objects():
            wide, high = 14 * size, 40 * size
            foot = 140 - up
            top = foot - high
            for y in range(int(top), int(foot)):
                half = wide * (0.6 + 0.4 * (y - top) / high)
                img[y, int(x - half):int(x + half)] = band if y > foot - 8 else body
        return img.astype(np.uint8)

    def look(self, box=None):
        self.now += self.rng.uniform(0.8, 1.2) / self.hz
        if self.round < len(self.rounds):
            t, shuffled = self.when()
            if self.picked_at is not None and self.now - self.picked_at > 1.6 or t > shuffled + 6:
                self.round, self.began, self.picked_at = self.round + 1, self.now, None
        if self.round >= len(self.rounds):
            self.when = lambda: (0.0, 0.0)  # the results stand still
        if self.stalls and self.rng.random() < 1.0 / self.hz:
            self.frozen = self.now + self.rng.uniform(0, self.stalls)
        if self.shown is None or self.now >= self.frozen:
            self.shown = self.draw()
        left, top, right, bottom = box or (0, 0, W, H)
        return self.shown[top:bottom, left:right]

    def click(self, spot):
        self.mouse = spot
        t, shuffled = self.when()
        if self.picked_at is not None or t < shuffled:
            self.early += 1
            return
        self.picks.append(int(np.argmin([abs(x - spot[0]) for x in self.places()])))
        assert abs(self.places()[self.picks[-1]] - spot[0]) < 10 and 100 < spot[1] < 140
        self.picked_at = self.now

    def play(self, monkeypatch):
        monkeypatch.setattr(track, "time", SimpleNamespace(perf_counter=lambda: self.now, sleep=lambda _s: None))
        return track.play_shells(self.look, self.click, lambda: self.now < 500)


def _swaps(cups, count, seed):
    rng = np.random.default_rng(seed)
    return [tuple(int(i) for i in rng.choice(cups, 2, replace=False)) for _ in range(count)]


def _ladder(seed):
    """More and more cups and swaps in less and less time."""
    levels = [(3, 3, 1.0), (4, 5, 0.8), (5, 7, 0.6), (6, 10, 0.45), (7, 12, 0.3)]
    return [(cups, (seed + n) % cups, _swaps(cups, count, 10 * seed + n), took) for n, (cups, count, took) in enumerate(levels)]


@pytest.mark.parametrize(("seed", "how"), [
    (1, {"look": "cards"}),  # dark on a light table
    (2, {"hz": 40, "stalls": 0.08}),  # the browser stutters
    (3, {"hover": True}),  # the cup under the mouse comes up a little once they can be picked
])
def test_every_round_is_won_from_the_pixels_alone(monkeypatch, seed, how):
    rounds = _ladder(seed)
    game = Game(rounds, **how)
    assert game.play(monkeypatch) == len(rounds)
    assert game.picks == [Game([one]).answer() for one in rounds] and game.early == 0


@pytest.mark.parametrize("swaps", [
    [(2, 3), (2, 3)],  # the same two again: back where it was
    [(2, 3), (3, 4), (4, 2)],
    [(0, 6), (6, 0), (0, 6)],  # past all others, in front and behind
    [(0, 1), (5, 6)],  # the right one is never moved
])
def test_who_changes_with_whom(monkeypatch, swaps):
    rounds = [(7, 2 if swaps[0] != (0, 6) else 0, swaps, 0.3)]
    game = Game(rounds)
    assert game.play(monkeypatch) == 1 and game.picks == [Game(rounds).answer()]


def test_a_cup_that_comes_up_under_the_mouse_right_after_the_last_change_is_picked(monkeypatch):
    """The picture in which both were back in their places is lost: with so few of them a second it often is."""
    rounds = [(7, 2, [(2, 3)], 0.3), (7, 1, [(0, 1), (3, 4), (5, 3)], 0.3), (7, 6, [(3, 6), (2, 3), (3, 5)], 0.3)]
    game = Game(rounds, hover=True, hz=20)
    game.lift = 6.0
    assert game.play(monkeypatch) == 3 and game.picks == [Game([one]).answer() for one in rounds]


def test_a_round_whose_reveal_was_missed_is_not_guessed(monkeypatch):
    late = Game([(5, 1, _swaps(5, 7, 3), 0.6), (5, 3, _swaps(5, 7, 4), 0.6)], starts=1.8)
    assert late.play(monkeypatch) == 1
    assert late.picks == [Game(late.rounds[1:]).answer()] and late.early == 0


def test_two_pairs_at_once_are_not_guessed(monkeypatch):
    game = Game([(7, 0, [(0, 1)] * 3, 0.5)])
    single = game.objects

    def objects():
        things, (t, shuffled) = single(), game.when()
        if 2.6 <= t < shuffled:
            xs = game.places()
            shift = [thing[0] - xs[0] for thing in things if thing[0] < xs[1] + 1 and thing[2] != 1.0]
            for thing, x in zip([thing for thing in things if thing[0] in (xs[4], xs[5])], (xs[4], xs[5])):
                thing[0] = x + (1 if x == xs[4] else -1) * (min(shift) if shift else 0)
        return things

    game.objects = objects
    with pytest.raises(RuntimeError, match="no round was played"):
        game.play(monkeypatch)
    assert game.picks == [] and game.early == 0


def test_a_picture_of_a_shell_game_is_not_played(monkeypatch):
    menu = Game([(3, 1, [(0, 1)], 1.0)])
    menu.now = 1.5
    still = menu.draw()
    menu.look = lambda box=None: (setattr(menu, "now", menu.now + 0.02), still if box is None else still[box[1]:box[3], box[0]:box[2]])[1]
    with pytest.raises(RuntimeError, match="no round was played"):
        menu.play(monkeypatch)
    assert menu.picks == [] and menu.early == 0 and menu.now < 30


def test_a_game_that_does_not_answer_does_not_hold_the_app(monkeypatch):
    game = Game([(3, 1, [(0, 1)], 1.0)])
    clicks = []
    game.click = lambda spot: clicks.append(game.now)
    game.play(monkeypatch)
    assert len(clicks) == 3 and game.now < 60


def test_track_line_reaches_the_player(monkeypatch):
    cmd = parse_action_line("track")
    assert parse_action_line("track  # the cup with the pearl").args == cmd.args
    assert cmd.verb == "rhythm" and cmd.args == {"track": True}  # so it can be stopped, and waits, as `rhythm` does
    assert parse_action_line("Track the cup with the pearl") is None
    assert translate_command_to_skydive(cmd, ScreenFrame(jpeg_bytes=b"", width=1000, height=500))[0] == "track"
    assert "\n     track   (" in build_system_prompt("windows") and "shell game" not in build_system_prompt("macos").lower()

    songs = []

    class Player:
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
    monkeypatch.setattr(windows_executor.subprocess, "Popen", Player)
    WindowsExecutor()._play_rhythm(cmd.args, lambda x, y: (x, y), threading.Event())
    assert songs == [{"offset": 0.0, "game": 77, "track": True}]


def test_the_window_in_front_is_looked_at_and_clicked_in_its_own_pixels(monkeypatch):
    """A window at (100, 50) and three times as large: what is looked at and clicked must fit to the screen."""
    rounds = [(5, 2, [(2, 4), (4, 0), (1, 3)], 0.6)]
    game = Game(rounds)
    hands, open_regions = [], []

    class Region:
        def __init__(self, x, y, w, h):
            assert x >= 100 and y >= 50 and x + w <= 100 + 3 * W + 3 and y + h <= 50 + 3 * H + 3
            self.box = (x - 100, y - 50, w, h)
            open_regions.append(self)

        def read(self):
            x, y, w, h = self.box
            large = game.look().repeat(3, axis=0).repeat(3, axis=1)[y:y + h, x:x + w]
            return np.concatenate([large, np.zeros_like(large[..., :1])], axis=2)

        def close(self):
            open_regions.remove(self)

    class Hands:
        _move_abs = staticmethod(lambda x, y: hands.append((x, y)))
        _mouse_input = staticmethod(lambda flag: flag)

        @staticmethod
        def _send_inputs(flags):
            assert flags == [windows_rhythm.MOUSEEVENTF_LEFTDOWN, windows_rhythm.MOUSEEVENTF_LEFTUP]
            game.click(((hands[-1][0] - 100) // 3, (hands[-1][1] - 50) // 3))

    monkeypatch.setattr(windows_rhythm, "ScreenRegion", Region)
    monkeypatch.setattr(windows_rhythm, "WindowsExecutor", Hands)
    monkeypatch.setattr(windows_rhythm, "_inside", lambda _w: (SimpleNamespace(x=100, y=50), (3 * W, 3 * H)))
    monkeypatch.setattr(windows_rhythm, "time", SimpleNamespace(sleep=lambda _s: None))
    monkeypatch.setattr(track, "time", SimpleNamespace(perf_counter=lambda: game.now, sleep=lambda _s: None))
    windows_rhythm._play_shells({"game": 77}, lambda: game.now < 12)
    assert game.picks == [Game(rounds).answer()] and game.early == 0 and open_regions == []
