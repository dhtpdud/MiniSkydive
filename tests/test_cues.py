"""`cues`: a bar fills up before each moment, and the key depends on what happens then (`actions/cues.py`). All games are drawn here."""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from skydive_agent.actions import countdowns, cues, risky, windows_executor, windows_rhythm
from skydive_agent.actions.cue_questions import Asker, Questions, key_in
from skydive_agent.actions.countdowns import Countdowns
from skydive_agent.actions.cues import NOBODY_KNOWS, Asked, Moment, Player
from skydive_agent.actions.parser import command_lines, parse_action_line
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import translate_command_to_skydive
from skydive_agent.types import ActionResult, ScreenFrame

FPS = 40


TURNED = {"right": lambda p: p, "left": lambda p: p[:, ::-1], "down": lambda p: p.transpose(1, 0, 2), "up": lambda p: p.transpose(1, 0, 2)[::-1]}


def bars_found(draw, seconds, size=(200, 320), old=lambda t: 0.0, way="right"):
    """`draw(picture, t)` paints one look, which comes `old(t)` seconds late. Returns when each bar was full."""
    bars, full = Countdowns(), []
    for n in range(round(seconds * FPS)):
        picture = np.full((*size, 3), 30, np.uint8)
        draw(picture, n / FPS - old(n / FPS))
        full += [round(bar.full_at, 2) for bar in bars.look(n / FPS, TURNED[way](picture).copy())]
    return full


@pytest.mark.parametrize("way", TURNED)
@pytest.mark.parametrize("colour, back, thick, length, takes", [
    ((90, 220, 250), 30, 2, 104, 0.8), ((90, 220, 250), 30, 1, 60, 0.9), ((160, 60, 20), 240, 6, 200, 2.5), ((255, 255, 255), 90, 3, 150, 1.4),
])
@pytest.mark.parametrize("then", ["gone", "stays", "drains in another colour"])
def test_a_bar_is_full_at_the_right_time_however_it_looks(colour, back, thick, length, takes, then, way):
    def draw(picture, t):
        picture[:] = back
        if 1 <= t < 1 + takes or then == "stays" and 1 <= t < 3 + takes:
            picture[40:40 + thick, 70:70 + round(length * min(1, (t - 1) / takes))] = colour
        elif then.startswith("drains") and 0 <= t - 1 - takes < 1:
            picture[40:40 + thick, 70:70 + round(length * (2 + takes - t))] = (40, 130, 60)

    full = bars_found(draw, 4 + takes, way=way)
    assert len(full) == 1 and abs(full[0] - 1 - takes) <= 0.06


@pytest.mark.parametrize("way", TURNED)
@pytest.mark.parametrize("rest", [None, (90, 90, 90)])  # what is seen where the bar was
@pytest.mark.parametrize("thick, length, takes, red", [(2, 104, 0.9, 0), (14, 200, 1.6, 0), (5, 60, 1.2, 0.3)])
def test_a_bar_that_runs_empty_is_done_when_nothing_is_left_of_it(thick, length, takes, red, rest, way):
    def draw(picture, t):
        left = 1 - (t % 2.5) / takes
        if left > 0:
            picture[40:40 + thick, 70:70 + length] = rest or 30
            picture[40:40 + thick, 70:70 + round(length * left)] = (60, 60, 240) if left < red else (90, 220, 250)

    assert bars_found(draw, 10, way=way) == pytest.approx([takes + 2.5 * n for n in range(4)], abs=0.07)


def test_a_bar_that_moves_aside_for_a_second_one_goes_on_there():
    """From a real game of 2027-01-02: the second bar began just where the first one would have ended if it had only changed its colour."""
    def draw(picture, t):
        now = t % 3
        second = t > 6 and now >= 0.7
        if now < 1:
            left = 45 if second else 120
            picture[40:44, left:left + round(100 * now)] = (90, 220, 250)
        if second and now < 1.7:
            picture[40:44, 191:191 + round(100 * (now - 0.7))] = (90, 220, 250)

    assert bars_found(draw, 12) == pytest.approx([1, 4, 7, 7.7, 10, 10.7], abs=0.05)


def test_the_clear_row_of_a_shining_bar_is_followed_not_its_edge():
    """From a real game: the pale row beneath it was two pixels longer, and its colour like that of no other bar."""
    def draw(picture, t):
        now = t % 2
        if now < 1:
            picture[40:43, 72:72 + round(100 * now)] = (150, 220, 250)
            picture[43, 70:74 + round(100 * now)] = (70, 90, 110)

    bars = Countdowns()
    for n in range(round(0.8 * FPS)):
        picture = np.full((200, 320, 3), 30, np.uint8)
        draw(picture, n / FPS)
        bars.look(n / FPS, picture)
    assert [bar.looks.tolist() for bar in bars.bars] == [[150, 220, 250]]
    assert bars_found(draw, 6) == pytest.approx([1, 3, 5], abs=0.05)


def test_the_ground_on_which_a_bar_fills_up_is_no_bar_that_runs_empty():
    """From a real game: it was taken for one where a word stood above it, and it ends later than the bar."""
    def draw(picture, t):
        picture[20:60, 50:190] = (20, 15, 10)
        picture[28:46, 100:130] = (90, 220, 250)  # the word
        picture[48:51, 70:70 + round(100 * (t % 2))] = (90, 220, 250)

    bars = Countdowns()
    bars._finders = [finder for finder in bars._finders if finder.empties]  # as if the bar itself had not been seen yet
    for n in range(FPS):
        picture = np.full((200, 320, 3), 60, np.uint8)
        draw(picture, n / FPS)
        bars.look(n / FPS, picture)
        assert not bars.bars


def test_a_bar_that_jumps_while_no_picture_came_goes_on():
    bars, full = Countdowns(), []
    for n in range(4 * FPS):
        picture, t = np.full((200, 320, 3), 30, np.uint8), n / FPS
        now = t % 2
        if now < 1:
            left = 40 if t > 2.6 else 120
            # its first lengths came a little early, so it seems slower than it is
            picture[40:44, left:left + round(max(100 * now, 12 + 76 * now if now < 0.5 else 0))] = (90, 220, 250)
        if not 2.55 < t < 2.85:  # the PC was busy
            full += bars.look(t, picture)
    assert [bar.full_at for bar in full] == pytest.approx([1, 3], abs=0.05)


def test_once_it_is_known_what_counts_nothing_else_is_in_its_way():
    bars, full = Countdowns(), []
    other = bars._finders[4]
    for n in range(12 * FPS):
        picture, t = np.full((200, 320, 3), 30, np.uint8), n / FPS
        picture[40:44, 70:70 + round(120 * max(0, 1 - abs(t % 2 - 1)))] = (90, 220, 250)
        if len(full) == 2 and not other.all and not bars._only:  # something of another kind is still followed at the same place
            other.all.append(countdowns.Bar(42, 70, np.zeros(3, np.int16), [(t - 0.2, 10.0), (t, 20.0)], other, 90.0))
        full += bars.look(t, picture)
    assert len([bar for bar in full if bar.of is not other]) == 6


def ring(picture, row, column, radius, thick=2.0, colour=(90, 220, 250), clear=1.0):
    """Painted with soft edges, as games do it."""
    rows, columns = np.ogrid[: picture.shape[0], : picture.shape[1]]
    much = np.clip(thick / 2 + 0.5 - np.abs(np.hypot(rows - row, columns - column) - radius), 0, 1)[..., None] * clear
    picture[:] = picture + much * (np.array(colour) - picture)


@pytest.mark.parametrize("inside", ["nothing", "a line", "a disc"])
@pytest.mark.parametrize("thick, from_, to, takes, then", [(1.5, 45, 15, 1.3, "gone"), (3, 50, 12, 1.0, "stays"), (2, 40, 14, 1.2, "goes on")])
def test_a_ring_is_done_when_it_meets_what_it_closes_around(thick, from_, to, takes, then, inside):
    def draw(picture, t):
        since = t % 2.5 / takes  # 1 = the moment
        picture[60:90, 100:130] = (90, 60, 120)  # the ring goes over it
        row, column = ((70, 80), (120, 240))[int(t / 2.5) % 2]
        if inside == "a line":
            ring(picture, row, column, to, colour=(200, 200, 200))
        elif inside == "a disc":
            picture[np.hypot(*np.ogrid[-row : 200 - row, -column : 320 - column]) <= to] = (150, 90, 60)
        now = from_ + (to - from_) * (since if then == "goes on" else min(1, since))
        if now > 2 and (since < 1 or then != "gone"):
            ring(picture, row, column, now, thick, clear=min(1, 0.2 + 3 * since))

    if inside == "nothing" and then == "goes on":
        pytest.skip("nobody could tell the moment")
    assert bars_found(draw, 10) == pytest.approx([takes + 2.5 * n for n in range(4)], abs=0.07)


def test_two_rings_at_once_and_what_opens_is_no_cue():
    def draw(picture, t):
        for after, row, column in ((0, 60, 70), (0.4, 120, 220), (0.8, 90, 130)):
            since = (t - after) % 3
            if t > after and since < 1.2:
                ring(picture, row, column, 45 - 30 * since / 1.2)
        ring(picture, 150, 60, 5 + 40 * (t % 1))  # a wave that goes out

    assert bars_found(draw, 8.5) == pytest.approx([n + at for n in (0, 3, 6) for at in (1.2, 1.6, 2)], abs=0.07)


def test_a_bar_that_fills_up_in_a_ring_does_not_take_its_place():
    bars, full, followed = Countdowns(), [], []
    for n in range(2 * FPS):
        picture, t = np.full((200, 320, 3), 30, np.uint8), n / FPS
        if t < 1.5:
            ring(picture, 100, 160, 80 - 40 * t)
        if t > 0.5:
            picture[98:102, 145:145 + round(25 * (t - 0.5))] = (90, 220, 250)
        full += bars.look(t, picture)
        followed.append(any(isinstance(bar, countdowns.Ring) for bar in bars.bars))
    assert all(followed[round(0.45 * FPS):round(1.4 * FPS)])
    assert [bar.full_at for bar in full if isinstance(bar, countdowns.Ring)] == pytest.approx([1.5], abs=0.06)


def test_what_happens_in_a_ring_is_seen():
    of = countdowns.Rings()
    closing = countdowns.Ring(100, 150, np.zeros(3, np.int16), [(0.0, 0.0), (1.0, 20.0)], of, 50.0)
    kinds = cues.Kinds()
    for part in closing.parts:
        kinds.bar(part, 200, 300)
    free = kinds._free(50, 80)[..., 0]
    assert free[25, 40] and free[25, 5] and not free[25, 49] and not free[16, 40]


def test_of_a_bar_with_its_rest_only_one_counts_and_what_goes_back_is_no_new_one():
    """Its rest runs empty while it fills up, and after that it drains, as in the real game of 2027-01-02."""
    def draw(picture, t):
        now = t % 3
        if now < 2:
            picture[40:44, 70:190] = (90, 90, 90)
            picture[40:44, 70:70 + round(120 * (now if now < 1 else 2 - now))] = (90, 220, 250) if now < 1 else (90, 250, 120)

    assert bars_found(draw, 15) == pytest.approx([1, 4, 7, 10, 13], abs=0.05)


def test_two_bars_at_once_are_told_apart_when_they_change_places():
    def draw(picture, t):
        a, b = (t - 1) / 1.2, (t - 1.5) / 1.2
        both = 0 <= b and a < 1
        for done, left in ((a, 20 if both else 100), (b, 180 if both else 100)):
            if 0 <= done < 1:
                picture[30:33, left:left + round(104 * done)] = (90, 220, 250)

    assert bars_found(draw, 4) == pytest.approx([2.2, 2.7], abs=0.05)


def test_two_bars_at_the_same_place_end_without_an_error():
    """As in a real game of 2027-01-02: one had just jumped to where the other one was last seen, and the whole game was lost."""
    bars, colour = Countdowns(), np.array((90, 220, 250), np.int16)
    finder = bars._finders[0]
    finder.all = [countdowns.Bar(30, 50, colour.copy(), [(0.0, 10.0), (0.2, length)], finder) for length in (30.0, 40.0)]
    for t in (0.3, 0.35, 0.4):
        bars.look(t, np.full((200, 320, 3), round(100 * t), np.uint8))
    assert finder.all == []


def test_a_busy_pc_hides_no_bar():
    new = np.cumsum(np.random.default_rng(2).choice([0.01, 0.03, 0.09, 0.16], 300))  # when it shows a new picture

    def draw(picture, t):
        now = t % 2
        if now < 1.0:
            picture[30:33, 50:50 + round(104 * now)] = (90, 220, 250)
        picture[100:120, round(50 * t) % 250:][:, :40] = 200  # something else goes on

    full = bars_found(draw, 12, old=lambda t: t - max([0.0, *new[new <= t]]))
    assert len(full) == 6 and all(0.9 < at % 2 < 1.3 for at in full)


def test_what_else_moves_is_no_bar():
    rng = np.random.default_rng(1)

    def draw(picture, t):
        picture[150:153, 10:10 + round(8 * t)] = (90, 220, 250)  # how far the film is
        at = round(60 * t)
        picture[20:60, max(0, 300 - at):max(0, 340 - at)] = (200, 180, 40)  # goes by to the left
        picture[80:83, at:at + 50] = (200, 180, 40)  # ... and to the right
        picture[100:140:8, 200:300:10] = rng.integers(0, 255, (5, 10, 3))  # flickers
        if t > 2:
            picture[170:173, 60:60 + min(120, round(900 * (t - 2)))] = (240, 240, 240)  # only comes into view
        picture[185:187, 60:60 + round(200 - 10 * t)] = (240, 90, 90)  # the time for the whole level

    assert bars_found(draw, 5) == []


def test_scenery_that_is_much_like_a_bar_is_told_by_its_colour():
    def draw(picture, t):
        if t % 2 < 1:
            picture[30:33, 50:50 + round(104 * (t % 2))] = (90, 220, 250)
        if t > 4 and t % 3 < 1.5:
            picture[120:124, 90:90 + round(80 * (t % 3))] = (20, 110, 20)

    assert bars_found(draw, 12) == pytest.approx([1, 3, 5, 7, 9, 11], abs=0.05)


def test_the_progress_of_the_game_is_no_bar_although_it_has_their_colour():
    """As in real games of 2027-01-02: a dot for each result cut it in two, each time it counted as full, and a wrong key was pressed."""
    wrong = blocked = 0
    for seed in range(8):
        bars, rare, until = Countdowns(), random.Random(seed), 0.0
        for t in np.arange(0, 20, 1 / FPS):
            if t >= until:
                until = t + rare.choice((0.01, 0.02, 0.05, 0.2, 0.25))  # a busy PC
                picture = np.full((200, 420, 3), 30, np.uint8)
                picture[180:182, 40:40 + round(15 * t)] = (90, 220, 250)
                for at in range(4, int(t) + 1, 2):  # the results
                    picture[178:184, 36 + 15 * at:42 + 15 * at] = (60, 60, 220)
                if t > 2 and t % 2 < 1:
                    picture[30:33, 50:50 + round(104 * (t % 2))] = (90, 220, 250)
            wrong += sum(bar.row > 100 for bar in bars.look(t, picture))
            blocked += t > 9 and any(bar.row > 100 for bar in bars.bars)
    assert wrong <= 1 and blocked == 0  # before the first real bar, nothing tells that it is none


def test_a_bar_that_is_taken_away_before_its_time_is_no_moment():
    def draw(picture, t):
        now = t % 2
        if now < (0.6 if 6 < t < 8 else 1.2):
            picture[30:33, 50:50 + round(104 * now / 1.2)] = (90, 220, 250)

    assert bars_found(draw, 10) == pytest.approx([1.2, 3.2, 5.2, 9.2], abs=0.05)


class Shop:
    """A made-up game: a blue bar below on white, and a door, a lamp, a falling box or a cat behind a window, while a belt runs and lights flicker."""

    TAKES, LATE = 1.1, 1.0

    def __init__(self, kinds: str, apart: float = 2.2) -> None:
        self.moments = [(3 + n * apart - (0.4 * apart if n % 5 == 4 else 0), kind) for n, kind in enumerate(kinds)]
        self.ends = self.moments[-1][0] + 1.5
        self._rng = np.random.default_rng(3)

    def show(self, t: float) -> np.ndarray:
        picture = np.full((360, 640, 3), 225, np.uint8)
        picture[300:330] = 120
        picture[300:330, [(x + int(90 * t)) % 640 for x in range(0, 640, 16)]] = 60  # the belt
        picture[20:120:10, 20:160:10] = self._rng.integers(120, 255, (10, 14, 1))
        kinds = {kind: t - at for at, kind in self.moments if 0 <= t - at < 0.7}
        picture[150:290, 60:130] = (30, 30, 30) if "a" in kinds else (60, 110, 170)
        picture[40:90, 300:350] = (80, 240, 255) if "b" in kinds else (170, 170, 170)
        picture[150:210, 480:560] = (90, 90, 90)
        if "d" in kinds:
            picture[170:210, 500:540] = (10, 120, 230)
        fallen = round(150 * min(1, kinds["c"] / 0.3)) if "c" in kinds else 0
        picture[100 + fallen:140 + fallen, 380:430] = (20, 60, 110)
        for n, (at, _) in enumerate(self.moments):
            if -self.TAKES <= t - at < 0:
                left = 60 if n % 5 != 4 else 340
                picture[340:346, left:left + round(240 * (1 + (t - at) / self.TAKES))] = (190, 70, 20)
        return picture


def _played(game: Shop, knows, *, keys="abcd"):
    """What was pressed in it, and what the model was asked. `knows(at, early)` is its answer, 1.3 s later."""
    now, pressed, asked = [0.0], [], []

    def ask(pictures, keys):
        begun = now[0]
        asked.append((begun, len(pictures)))
        early = len(pictures) == 1
        right = next((k for at, k in game.moments if at > begun), "a") if early else [k for at, k in game.moments if at <= begun][-1]
        return lambda: knows(right, early) if now[0] > begun + 1.3 else None

    player = Player(list(keys), lambda: None, lambda key: pressed.append((now[0], key)), ask, lambda: True)
    for n in range(round(game.ends * FPS)):
        now[0] = n / FPS
        player.see(now[0], game.show(now[0]))
    return pressed, asked


def test_it_asks_about_what_is_new_and_presses_at_once_what_it_knows():
    game = Shop("abcdbacdbcadacbd")
    pressed, asked = _played(game, lambda right, early: right)
    assert [key for _, key in pressed] == [kind for _, kind in game.moments]
    late = [at - moment for (at, _), (moment, _) in zip(pressed, game.moments)]
    assert max(late) < 0.8 * game.TAKES and max(late[5:]) < 0.3
    assert sum(at < game.moments[0][0] for at, _ in asked) == 1  # about the first bar only once, as nothing tells how far it is
    assert {pictures for _, pictures in asked} == {1, 3} and max(at for at, _ in asked) < game.moments[9][0]  # then it knows them all


def test_a_busy_pc_shows_few_pictures_and_the_moments_are_known_all_the_same():
    """As in a real game of 2027-01-02, where such gaps hid every third bar, or showed its end 0.1 s late and more."""
    off = []
    for seed in range(6):
        game, rare, bars, found = Shop("abcdbacdbcad"), random.Random(seed), Countdowns(), []
        shown, until = game.show(0.0), 0.0
        for n in range(round(game.ends * FPS)):
            if n / FPS >= until:
                shown, until = game.show(n / FPS), n / FPS + rare.choice((0.02, 0.03, 0.05, 0.1, 0.2, 0.25))
            found += [bar.full_at for bar in bars.look(n / FPS, shown)]
        assert len(found) <= len(game.moments)
        off += [min(abs(at - moment) for at in found) for moment, _ in game.moments[4:]]  # by then it knows how long they get
    assert sum(seconds > 0.06 for seconds in off) <= 2  # of 48


def test_that_a_second_bar_was_there_too_tells_nothing():
    """As in a real game of 2027-01-02: each splash so far had come while two bars showed, and then whatever came with two bars was taken for one."""
    def changes(*where):
        change = np.zeros((45, 80, 14), np.float32)
        for row, column in where:
            change[row : row + 4, column : column + 4] = 60
        return {pair: change for pair in cues._PAIRS}

    bars, splash, pot = [(0, 20), (0, 30), (0, 40), (0, 50)], (35, 20), (20, 40)

    def like_a_splash(known_bars):
        kinds = cues.Kinds()
        for bar in known_bars:
            kinds.bar(bar, 100, 100)
        for _ in range(3):
            kinds.learn("splash", changes(splash, *bars))
            kinds.learn("pot", changes(pot))
        return {key: alike for alike, key in kinds.like(changes(pot, *bars))}["splash"]

    assert like_a_splash([]) > 0.5
    assert like_a_splash([(25, 4, 65, 4)]) < -0.9


def test_how_it_decides_between_what_it_sees_and_what_the_model_says():
    def presses(since, like, *told, new=None, never="c"):
        pressed, player = [], Player(["a", "b", *never], lambda: None, lambda key: pressed.append(key), lambda pictures, keys: lambda: None, lambda: True)
        for key in "ab":  # "c" was never needed yet
            player._kinds.learn(key, {})
        asked = Asked(told=[lambda key=key: key for key in told], told_new=lambda: new)
        player._decide(Moment(0.0, 1.0, asked, like=like), since)
        return "".join(pressed)

    assert presses(0.05, [(0.9, "a"), (-0.9, "b")], None, None) == "a"  # surely: at once
    assert presses(0.05, [(0.3, "a"), (-0.9, "b")], "b", "b") == ""
    assert presses(0.16, [(0.3, "a"), (-0.9, "b")], "b", "b") == "a"  # after a closer look
    assert presses(0.16, [(-0.4, "a"), (-0.9, "b")], "b", "b") == "a"  # less alike, but much more than any other
    unsure = [(-0.4, "a"), (-0.5, "b")]
    assert presses(0.16, unsure, "b", None) == ""  # the later answer saw more
    assert presses(0.77, unsure, "b", None) == "b"
    assert presses(0.16, unsure, "b", "b") == "b"
    assert presses(0.16, [(-0.3, "a"), (-0.6, "b")], "b", "b") == "a"  # the model often means what it has just seen
    assert presses(0.16, unsure, "a", "c") == "c"  # like nothing known
    nothing = [(-0.9, "a"), (-0.95, "b")]
    assert presses(0.16, nothing, "b", "b", new="d", never="cd") == "d"  # the model names one that it is clearly not
    assert presses(0.16, unsure, "b", "b", new="d", never="cd") == "b"
    assert presses(0.16, nothing, "b", "b", new=NOBODY_KNOWS, never="cd") == "b"
    assert presses(0.6, nothing, "b", "b", never="cd") == "" and presses(0.77, nothing, "b", "b", never="cd") == "b"  # its answer may still come
    assert presses(0.16, nothing, "b", "b") == "b"
    assert presses(0.6, nothing, None, None) == "" and presses(0.77, nothing, None, None, never="cd") == "c"  # no answer: surely none of the known ones
    assert presses(0.77, [], None, None) == ""


def test_a_model_that_is_wrong_about_the_future_spoils_nothing_for_later():
    game = Shop("abcdbacdbcadacbd")
    pressed, _ = _played(game, lambda right, early: {"a": "b"}.get(right, right) if early else right)
    assert [key for at, key in pressed if at > game.moments[7][0]] == [kind for _, kind in game.moments[7:]]


def test_an_only_key_is_pressed_right_at_the_moment_without_asking():
    game = Shop("aaaaaa")
    pressed, asked = _played(game, lambda right, early: right, keys="a")
    assert len(pressed) == 6 and not asked
    assert all(abs(at - moment) < 0.1 for (at, _), (moment, _) in zip(pressed, game.moments))


def test_nothing_is_pressed_while_nobody_knows():
    assert _played(Shop("abcab"), lambda right, early: NOBODY_KNOWS)[0] == []


def test_it_ends_when_no_more_bars_come_and_says_when_there_were_none(monkeypatch):
    now = SimpleNamespace(at=1000.0)
    monkeypatch.setattr(cues, "time", SimpleNamespace(time=lambda: now.at, sleep=lambda _s: setattr(now, "at", now.at + 0.03)))
    game, pressed = Shop("abab"), []
    Player(["a", "b"], lambda: game.show(now.at - 1000), pressed.append, lambda pictures, keys: lambda: "a", lambda: True).play()
    assert pressed and game.ends + 15 < now.at - 1000 < game.ends + 21
    with pytest.raises(RuntimeError, match="no bar that fills up or runs empty and no closing ring was seen"):
        Player(["a"], lambda: np.zeros((100, 100, 3), np.uint8), pressed.append, lambda *_: None, lambda: True).play()
    until = now.at + 3
    Player(["a"], lambda: np.zeros((100, 100, 3), np.uint8), pressed.append, lambda *_: None, lambda: now.at < until).play()  # the user took over


def test_which_key_a_model_meant():
    keys = ["1", "10", "space"]
    assert key_in(" 1", keys, over=False) is None and key_in("10", keys, over=False) == "10" and key_in("spa", keys, over=False) is None
    assert [key_in(said, keys, over=True) for said in ("1", "`Space`.", "It is 10: a glass", "I cannot tell", "")] == ["1", "space", "10", NOBODY_KNOWS, NOBODY_KNOWS]


class Model:
    def __init__(self, *says) -> None:
        self.says, self.asked = list(says), []

    async def get_ready(self, messages, spares) -> None:
        self.ready = messages[0]
        self.spares = spares

    async def stream_fast_action(self, messages):
        self.asked.append(messages)
        said = self.says.pop(0)
        if isinstance(said, Exception):
            raise said
        for part in said:
            yield part


def _wait(answer):
    until = time.monotonic() + 5
    while answer() is None and time.monotonic() < until:
        time.sleep(0.01)
    return answer()


def test_the_player_asks_the_model_through_the_brain():
    model, picture = Model(["spa", "ce", " never read"], RuntimeError("no credit")), np.zeros((90, 160, 3), np.uint8)

    async def run():
        async with Questions(model, [("space", "a door opens"), ("b", "a lamp")]) as address:
            assert model.spares > 1
            stranger = Asker(address.split(":")[0] + ":guess")
            assert await asyncio.to_thread(_wait, stranger([picture], ["b"])) == NOBODY_KNOWS and not model.asked
            ask = Asker(address)
            assert await asyncio.to_thread(_wait, ask([picture] * 3, ["space", "b"])) == "space" and not ask.error
            assert await asyncio.to_thread(_wait, ask([picture], ["space"])) == NOBODY_KNOWS and ask.error == "no credit"
        return ask

    ask = asyncio.run(run())
    assert model.spares == 0 and _wait(ask([picture], ["space"])) == NOBODY_KNOWS  # it is over: nobody listens there any more
    both, one = (messages[1]["content"] for messages in model.asked)
    assert [part["type"] for part in both] == ["image_url"] * 3 + ["text"] and [part["type"] for part in one] == ["image_url", "text"]
    assert "space: a door opens\nb: a lamp\n" in both[-1]["text"] and model.ready == model.asked[0][0]


def test_cues_line_reaches_the_player(monkeypatch):
    line = 'cues 1="the cat\'s jump" Space="a pot breaks, loudly" 640 500'
    cmd = parse_action_line(line + "  # the start button")
    assert cmd.verb == "rhythm" and cmd.args == {"cues": [["1", "the cat's jump"], ["space", "a pot breaks, loudly"]], "x": 640, "y": 500}
    assert parse_action_line('cues a="x"').args == {"cues": [["a", "x"]]}
    assert [parse_action_line(said) for said in ("Cues are shown above", "cues", 'cues a="x" 640', "cues a=x")] == [None] * 4
    assert command_lines(line)[0].args == cmd.args
    assert risky.matters(cmd) and not risky.matters(parse_action_line('cues a="x"'))  # the first one also clicks
    assert '\n     cues KEY="WHAT IS SEEN"' in build_system_prompt("windows") and "cues KEY" not in build_system_prompt("macos")
    # The app runs the same line, with the address at which the player may ask
    frame = ScreenFrame(jpeg_bytes=b"", width=1000, height=500)
    cmd.args["ask"] = "5000:ab12"
    wire = translate_command_to_skydive(cmd, frame, coord_space="pixel")[0]
    assert parse_action_line(wire).args == cmd.args | {"y": 499}

    songs = []

    class Process:
        returncode = 0

        def __init__(self, *_args, **_kw):
            self.stdin = self.stdout = self

        write = staticmethod(lambda text: songs.append(json.loads(text)))
        flush = close = wait = staticmethod(lambda *_a: None)
        poll = staticmethod(lambda: 0)
        read = staticmethod(lambda: "done\n")

    monkeypatch.setattr(windows_executor.ctypes, "windll", SimpleNamespace(user32=SimpleNamespace(
        GetForegroundWindow=lambda: 77, WindowFromPoint=lambda point: point.x + point.y, GetAncestor=lambda window, _: window + 1)), raising=False)
    monkeypatch.setattr(windows_executor.subprocess, "Popen", Process)
    hands = windows_executor.WindowsExecutor()
    hands._play_rhythm(cmd.args, lambda x, y: (2 * x, 2 * y), threading.Event())
    assert songs == [{"offset": 0.0, "game": 2281, "cues": {"1": ord("1"), "space": 0x20}, "ask": "5000:ab12", "start": [1280, 1000]}]
    with pytest.raises(RuntimeError, match="unknown key 'guitar'"):
        hands._play_rhythm({"cues": [["a", "x"], ["guitar", "y"]], "ask": ""}, lambda x, y: (x, y), threading.Event())


def test_the_runtime_answers_only_while_the_command_runs():
    model, seen = Model(["b"]), []

    class Hands:
        async def execute(self, cmd, frame):
            seen.append(cmd)
            key = await asyncio.to_thread(_wait, Asker(cmd.args["ask"])([np.zeros((9, 16, 3), np.uint8)], ["b"])) if "ask" in cmd.args else None
            return ActionResult(command=cmd, error=key)

    runtime = SimpleNamespace(llm=model, executor=Hands(), _hand=asyncio.Lock(), _follows=False)
    runtime._execute = lambda cmd, frame: SkyDiveRuntime._execute(runtime, cmd, frame)
    cmd = parse_action_line('cues a="x" b="y" 5 5')
    done = asyncio.run(SkyDiveRuntime._carry_out(runtime, cmd, None))
    assert done.error == "b" and done.command is cmd and "ask" not in cmd.args  # the address is nobody else's business
    assert _wait(Asker(seen[0].args["ask"])([np.zeros((9, 16, 3), np.uint8)], ["b"])) == NOBODY_KNOWS
    assert asyncio.run(SkyDiveRuntime._carry_out(runtime, parse_action_line("track"), None)).error is None


@pytest.mark.parametrize("error, presses", [("", 2), ("no credit", 2), ("no credit", 0)])
def test_it_clicks_the_start_and_lets_go_of_every_key(monkeypatch, error, presses):
    did = []

    class Hands:
        _move_abs = staticmethod(lambda x, y: did.append((x, y)))
        _mouse_input = staticmethod(lambda flag: flag)
        _vk_input = staticmethod(lambda vk, up=False: (vk, "up" if up else "down"))
        _send_inputs = staticmethod(did.extend)

    class Game:
        def __init__(self, keys, look, press, ask, alive):
            assert keys == ["a", "b"] and look() == "picture"
            self.presses, self._press = presses, press

        def play(self):
            for key in "ab"[:self.presses]:  # the second one while the first is still down
                self._press(key)

    monkeypatch.setattr(windows_rhythm, "WindowsExecutor", Hands)
    monkeypatch.setattr(windows_rhythm, "_Window", lambda window: SimpleNamespace(look=lambda box, step: "picture", close=lambda: did.append("closed")))
    monkeypatch.setattr(windows_rhythm, "CuePlayer", Game)
    monkeypatch.setattr(windows_rhythm, "Asker", lambda address: SimpleNamespace(error=error))
    song = {"game": 7, "cues": {"a": 65, "b": 66}, "ask": "5000:ab12", "start": [3, 4]}
    if error and not presses:
        with pytest.raises(RuntimeError, match="no key was pressed: no credit"):
            windows_rhythm._play_cues(song, lambda: True)
        return
    windows_rhythm._play_cues(song, lambda: True)
    assert did[:6] == [(3, 4), windows_rhythm.MOUSEEVENTF_LEFTDOWN, windows_rhythm.MOUSEEVENTF_LEFTUP, (65, "down"), (66, "down"), "closed"]
    assert sorted(did[6:]) == [(65, "up"), (66, "up")]
