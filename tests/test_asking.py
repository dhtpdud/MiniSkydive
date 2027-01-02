"""The model is asked again when the screen has become another one while it was writing its answer."""
import asyncio
import io
import math
import time
from unittest import mock

import pytest
from PIL import Image, ImageDraw
import test_against_the_clock as clock
from test_against_the_clock import _AI, _NEXT, _THEME, _jpeg, _page

from skydive_agent.agent.asking import Look, News, newest
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.types import ScreenFrame


class _World:
    """A screen that turns at some times after the first request, and a model that needs `takes` seconds for an answer."""

    def __init__(self, answers, turns=(), rest_from=0.0, takes=0.5, flickers=False, said_at=math.inf):
        self.answers, self.turns, self.rest_from, self.takes, self.flickers = list(answers), turns, rest_from, takes, flickers
        self.said_at = said_at
        self.began, self.asked, self.dropped = time.monotonic(), [], []

    def now(self):
        return time.monotonic() - self.began

    def look(self, at=None):
        return Look(None, [self.now() if at is None else at], 0.0, 0)

    async def ask(self, messages):
        n = len(self.asked)
        self.asked.append(self.now())
        try:
            await asyncio.sleep(self.takes[n] if isinstance(self.takes, list) else self.takes)
            answer = self.answers[n]
            if isinstance(answer, Exception):
                raise answer
            for part in answer.splitlines(keepends=True):
                yield part
        except (asyncio.CancelledError, GeneratorExit):
            self.dropped.append(n)
            raise

    def turned(self, look, _settled):
        last = max((t for t in self.turns if t <= self.now()), default=None)
        if last is None or last <= look.messages[0]:
            return None
        return 0.0 if self.flickers else self.now() - last

    def run(self, may_repeat=True):
        """On a clock that jumps to what comes next, so that a busy PC changes nothing."""
        clock_s = [0.0]

        async def again():
            return self.look()

        async def run():
            waiting = asyncio.get_running_loop()._selector
            ready = waiting.select

            def jump(timeout=None):
                assert timeout is not None, "it waits for something that never comes"
                clock_s[0] += timeout
                return ready(0)

            waiting.select = jump
            self.began = time.monotonic()
            one = await newest(self.ask, self.look(0.0), turned=self.turned, at_rest=lambda: self.now() >= self.rest_from,
                               again=again, may_repeat=lambda: may_repeat, heard=lambda: self.now() >= self.said_at, stopped=lambda: False)
            return "".join([part async for part in one.parts()]), self.now()

        with mock.patch("time.monotonic", lambda: clock_s[0]):
            return asyncio.run(run())


def _about(*times):
    return pytest.approx(times, abs=0.1)


def test_what_comes_up_while_it_writes_that_it_waits_is_answered_without_another_wait():
    world = _World(["wait 2500", "click 5 5"], turns=[0.7], takes=1.2)
    said, took = world.run()
    assert said == "click 5 5" and tuple(world.asked) == _about(0, 0.9) and took < 2.4


def test_an_answer_that_does_something_counts_as_before():
    world = _World(["click 1 1\nwait 2500", "click 5 5"], turns=[0.7], takes=1.2)
    said, took = world.run()
    assert said == "click 1 1\nwait 2500" and took < 1.35 and world.dropped == [1]


def test_it_goes_on_asking_while_the_answers_only_wait_and_new_things_come_up():
    world = _World(["wait 2500", "wait 2500", "click 5 5"], turns=[0.9, 1.9], takes=1.2)
    said, took = world.run(2)
    assert said == "click 5 5" and tuple(world.asked) == _about(0, 1.1, 2.1) and took < 3.6
    world = _World(["wait 2500", "wait 2500", "click 5 5"], turns=[0.9, 1.9], takes=1.2)
    assert world.run(1)[0] == "wait 2500" and len(world.asked) == 2


def test_an_answer_hardly_asked_for_when_something_came_up_is_given_up():
    world = _World(["click 1 1", "click 5 5", "click 7 7"], turns=[0.1, 0.45])
    said, took = world.run()
    assert said == "click 5 5" and world.dropped == [0, 2] and took < 0.95  # once: a screen that goes on changing must not put it off for ever


def test_the_newer_answer_counts_if_it_comes_first():
    world = _World(["click 1 1", "click 5 5"], turns=[0.7], takes=[3.0, 0.3])
    said, took = world.run()
    assert said == "click 5 5" and world.dropped == [0] and took < 1.5


@pytest.mark.parametrize("first_s, newer_s, newer, counts", [
    (2.2, 1.2, "click 5 5", "click 5 5"),  # chosen before that came up, and the other answer is nearly there
    (1.2, 1.2, "click 5 5", "click 1 1"),  # that had only just come up
    (2.2, 3.0, "click 5 5", "click 1 1"),  # not for longer than a moment
    (2.2, 1.2, "wait 2500", "click 1 1"),
])
def test_an_answer_about_a_screen_that_is_long_gone_waits_for_the_newer_one(first_s, newer_s, newer, counts):
    said, took = _World(["click 1 1", newer], turns=[0.9], takes=[first_s, newer_s]).run()
    assert said == counts and took < first_s + 0.7


def test_without_a_picture_the_request_goes_on():
    world = _World(["wait 2500"], turns=[0.1], rest_from=0.5)
    world.look = lambda at=None: Look(None, [at], 0.0, 0) if at is not None else 1 / 0
    assert world.run()[0] == "wait 2500" and world.dropped == []


@pytest.mark.parametrize("world, may_repeat", [
    (_World(["# state: nothing yet\nwait 2500"]), True),  # nothing has come up
    (_World(["wait 2500"], turns=[0.1], flickers=True), True),  # a game or a film never holds still
    (_World(["wait 2500"], turns=[0.1]), False),
])
def test_else_it_is_asked_once(world, may_repeat):
    said, took = world.run(may_repeat)
    assert said.endswith("wait 2500") and len(world.asked) == 1 and took < 0.85


def test_what_was_asked_about_a_page_that_still_builds_up_never_counts():
    world = _World(["click 1 1", "click 2 2", "click 3 3"], turns=[0.1, 0.6], rest_from=1.2)
    said, took = world.run()
    assert said == "click 3 3" and tuple(world.asked) == _about(0, 0.3, 0.8) and 1.2 <= took < 1.5


@pytest.mark.parametrize(("said_at", "asked"), [(0.1, [0]), (0.7, [0, 0.45])])
def test_who_waits_while_something_is_said_gets_to_know_it_next(said_at, asked):
    """Only the next step tells it, however much moves on the screen."""
    world = _World(["wait 2500"] * 9, turns=[n / 4 for n in range(1, 30)], said_at=said_at)
    said, took = world.run(may_repeat=9)
    assert said == "wait 2500" and tuple(world.asked) == _about(*asked) and took < said_at + 0.6


def test_nothing_is_carried_out_before_the_page_is_known_to_be_at_rest():
    said, took = _World(["click 1 1"], rest_from=0.9).run()
    assert said == "click 1 1" and 0.9 <= took < 1.1


def test_a_page_that_builds_up_in_many_steps_is_waited_for():
    world = _World([f"click {n} {n}" for n in range(9)], turns=[0.1, 0.4, 0.7, 1.0, 1.3], rest_from=1.5)
    assert world.run()[0] == "click 3 3" and tuple(world.asked) == _about(0, 0.3, 0.6, 1.5)


def test_an_error_of_the_model_is_raised_unless_there_is_a_newer_answer():
    with pytest.raises(RuntimeError):
        _World([RuntimeError("no")]).run()
    assert _World([RuntimeError("no"), "click 5 5"], turns=[0.1]).run()[0] == "click 5 5"


@pytest.mark.parametrize("takes", [[1.2, 0.3], [1.2, 1.5]])  # it fails before the first answer is there, or after it
def test_an_answer_that_waits_still_counts_if_the_newer_request_fails(takes):
    """Such as with too many requests at once."""
    world = _World(["wait 2500", RuntimeError("429")], turns=[0.7], takes=takes)
    assert world.run()[0] == "wait 2500" and len(world.asked) == 2


def _plays(tmp_path, monkeypatch, replies, turns, takes=0.3):
    """The step loop on a screen that is watched all the time. `turns`: (seconds after the first click, the page then). Returns when each
    command was carried out after that click, when the model was asked, and how many pictures it then got with the last message."""
    began, asked, shown, ran = [], [], [], []

    class Slow(_AI):
        async def stream_deep_action(self, messages):
            asked.append(round(time.time() - began[0], 2) if began else None)
            shown.append(str(messages[-1]["content"]).count("'type': 'image_url'"))
            self.seen.append(list(messages))
            reply = next(self.replies, 'done "ok"')
            await asyncio.sleep(takes)
            yield reply + "\n"

    def so_far():
        return [(began[0] + at, page) for at, page in turns if began and began[0] + at <= time.time()]

    carry_out = SkyDiveRuntime._carry_out

    async def acts(self, cmd, frame, *acted):
        began or began.append(time.time())
        ran.append((cmd.raw, round(time.time() - began[0], 2)))
        return await carry_out(self, cmd, frame, *acted)

    monkeypatch.setattr(clock, "_AI", Slow)
    monkeypatch.setattr(SkyDiveRuntime, "_carry_out", acts)
    monkeypatch.setattr(SkyDiveRuntime, "_turned_at", lambda self: max((at for at, _ in so_far()), default=0.0))
    monkeypatch.setattr(SkyDiveRuntime, "_turned", lambda self, look, settled: next((time.time() - at for at, _ in so_far()[-1:] if at > look.picture.ts), None))
    monkeypatch.setattr(SkyDiveRuntime, "_changed_at", lambda self: max((at for at, _ in so_far()), default=0.0))
    monkeypatch.setattr(SkyDiveRuntime, "_passed", lambda self: [ScreenFrame(_jpeg(page), 1280, 720, ts=at) for at, page in so_far()])
    texts = []
    clock._run(tmp_path, monkeypatch, replies, [(_THEME, at, page) for at, page in turns], mode="deep", texts=texts)
    return [r for r in ran if r[0] != _THEME and not r[0].startswith("done")], asked[1:], shown[1:], texts


def test_the_model_is_asked_before_the_page_is_known_to_be_at_rest_but_acts_after_it(tmp_path, monkeypatch):
    ran, asked, _, _ = _plays(tmp_path, monkeypatch, [f"{_THEME}\nwait 1500", _NEXT], [(0.1, _page(60))])
    assert 0.3 <= asked[0] <= 0.6 and [r[0] for r in ran] == [_NEXT] and 0.8 <= ran[0][1] <= 1.05


def test_what_comes_up_during_an_answer_that_only_waits_is_acted_on(tmp_path, monkeypatch):
    dialog = _page(60, over=(300, 200, 700, 500))
    ran, asked, shown, texts = _plays(
        tmp_path, monkeypatch, [f"{_THEME}\nwait 1000", "wait 2500", "click 500 350"], [(0.1, _page(60)), (1.1, dialog)], takes=0.9)
    assert [r[0] for r in ran] == ["click 500 350"] and ran[0][1] < 2.6  # and not after the wait
    assert 1.3 <= asked[1] <= 1.6 and shown[1] == shown[0] + 1
    assert "wait 2500" not in "".join(t for t in texts if not t.startswith("["))  # an answer that did not count is not kept


def test_a_dialog_that_comes_up_during_the_newer_answer_gets_no_click(tmp_path, monkeypatch):
    """What the answer was made for is the newer picture, and not how the screen looks once it is there."""
    ran, _, _, texts = _plays(
        tmp_path, monkeypatch, [f"{_THEME}\nwait 1000", "wait 2500", f"click 200 150\n{_NEXT}"],
        [(0.1, _page(60)), (1.1, _page(120)), (1.9, _page(120, over=(840, 380, 1100, 520)))], takes=0.9)
    assert [r[0] for r in ran][:1] == ["click 200 150"] and _NEXT not in [r[0] for r in ran], texts[-3:]


def _screen(*boxes):
    page = Image.new("L", (1280, 720), 40)
    for x, y, w, h in boxes:
        ImageDraw.Draw(page).rectangle((x, y, x + w, y + h), fill=220)
    return _jpeg(page)


def test_a_small_sign_is_news_but_what_moves_all_the_time_is_not():
    news, parcel = News(), (600, 300, 40, 40)
    assert news.see(0.0, _screen())
    spins = [(100 + 30 * (n % 2), 100, 24, 24) for n in range(40)]
    assert [news.see(n / 10, _screen(spins[n])) for n in range(1, 20)][2:] == [False] * 17
    assert news.see(2.0, _screen(spins[20], parcel)) and news.differs(_screen(spins[20])) and not news.differs(_screen(spins[20], parcel))
    assert not news.see(2.1, _screen(spins[21], parcel))


def test_the_tail_of_a_large_change_is_none_but_what_comes_after_it_is():
    news, page = News(), (200, 100, 800, 500)
    news.see(0.0, _screen())
    assert news.see(5.0, _screen(page))
    assert not news.see(5.3, _screen(page, (1100, 600, 60, 60)))  # glitters
    assert news.see(7.0, _screen(page, (1100, 600, 60, 60), (40, 40, 60, 60)))


def test_what_a_new_page_shows_a_little_later_is_new_but_not_what_moves_there():
    news, page, text = News(), (100, 80, 1000, 600), (700, 300, 200, 40)
    news.see(0.0, _screen())

    def shown(*more):
        picture = Image.open(io.BytesIO(_screen(page))).convert("L")
        for x, y, w, h in more:
            ImageDraw.Draw(picture).rectangle((x, y, x + w, y + h), fill=40)
        return _jpeg(picture)

    assert news.see(5.0, shown())
    spins = [(200 + 40 * (n % 2), 200, 30, 30) for n in range(12)]
    assert not any(news.see(5.0 + n / 10, shown(spins[n])) for n in range(1, 7))
    assert news.see(5.7, shown(spins[7], text))
    assert not any(news.see(5.0 + n / 10, shown(spins[n], text)) for n in range(8, 12))


def test_a_bar_that_creeps_on_makes_no_other_screen():
    news, parcel = News(), (600, 300, 40, 40)
    news.see(0.0, _screen((100, 600, 100, 8)))
    assert news.see(5.0, _screen(parcel, (100, 600, 300, 8)))
    shown = _screen(parcel, (100, 600, 300, 8))
    assert not any(news.see(5.0 + n / 10, _screen(parcel, (100, 600, 300 + 8 * n, 8))) for n in range(1, 30))
    assert not news.differs(shown, 5.0)
    assert news.see(9.0, _screen((800, 300, 40, 40), (100, 600, 540, 8))) and news.differs(shown, 5.0)


@pytest.mark.parametrize("waited_s, looks", [(0, 5), (3, 6), (8, 7), (60, 9), (1e6, 13)])
def test_the_longer_it_waits_the_less_often_something_new_makes_it_look_up(waited_s, looks):
    runtime = SkyDiveRuntime.__new__(SkyDiveRuntime)
    runtime._acted_at = time.perf_counter() - waited_s
    assert runtime._looks_up() == looks


def test_a_helper_is_asked_anew_only_for_what_its_picture_lacks():
    from types import SimpleNamespace

    from skydive_agent.agent.team import _Helper

    news, parcel, now = News(), (600, 300, 40, 40), time.time()
    news.see(now - 9, _screen())
    news.see(now - 0.5, _screen(parcel))
    helper = _Helper.__new__(_Helper)
    helper._hands, helper.standing = SimpleNamespace(on_screen=True, turned_at=now - 0.5, changed_at=now - 0.5, news=news), SimpleNamespace(
        sees_to_it=False, untold=False)
    old, late, new = (Look(ScreenFrame(_screen(*boxes), 1280, 720, ts=now + at), [], 0.0, 0) for boxes, at in (((), -1), ((parcel,), -0.55), ((parcel,), -0.1)))
    assert 0.5 <= helper._turned(old, False) < 5
    assert helper._turned(late, False) is None  # taken a moment before it was noticed: it is on that picture already
    assert helper._turned(new, False) is None
    for which in ("sees_to_it", "untold"):  # an order is answering what comes up, or has done so, which only the next step tells
        setattr(helper.standing, which, True)
        assert helper._turned(old, False) is None
        setattr(helper.standing, which, False)
    helper._hands.on_screen = False
    assert helper._turned(old, False) is None


def test_a_number_that_has_counted_up_since_its_picture_is_asked_about_when_it_rests():
    from types import SimpleNamespace

    from skydive_agent.agent.team import _Helper

    news, clicked = News(), time.time() - 3
    clock_ = [(900, 60, 24 + 24 * (n % 2), 30) for n in range(60)]  # that went on before the click already
    for n in range(25):
        news.see(clicked - 2.5 + n / 10, _screen(clock_[n]))
    counts = [(300, 300, 60 + 24 * n, 40) for n in range(10)]
    for n, total in enumerate(counts):
        news.see(clicked + (n + 1) / 10, _screen(clock_[n], total))
    helper = _Helper.__new__(_Helper)
    helper._acted_at = time.perf_counter() - 3
    helper._hands = SimpleNamespace(on_screen=True, turned_at=clicked + 0.1, changed_at=clicked + 1.0, news=news)
    helper.standing = SimpleNamespace(sees_to_it=False, untold=False)
    early = Look(ScreenFrame(_screen(clock_[3], counts[3]), 1280, 720, ts=clicked + 0.45), [], 0.0, 0)
    assert helper._turned(early, False) is None and 1.9 <= helper._turned(early, True) < 5
    only_the_clock = Look(ScreenFrame(_screen(clock_[8], counts[9]), 1280, 720, ts=clicked + 0.45), [], 0.0, 0)
    assert helper._turned(only_the_clock, True) is None


@pytest.mark.parametrize("turns_at, took, more_until", [
    (0.05, 0.27, 0.7),  # the next picture is there at once
    (-1.0, 0.6, 0.0),  # that was before the click
    (0.5, 0.6, 0.0),  # late: it is looked at when the usual time is over
])
def test_the_pause_after_a_click_ends_with_its_result(turns_at, took, more_until):
    from types import SimpleNamespace

    runtime, clicked = SkyDiveRuntime.__new__(SkyDiveRuntime), time.time()
    runtime.cfg = SimpleNamespace(agent=SimpleNamespace(post_action_settle_ms=600))
    runtime._acted_at = time.perf_counter()
    runtime._turned_at = lambda: clicked + turns_at if time.time() >= clicked + turns_at else 0.0
    until = asyncio.run(runtime._first_result())
    assert time.time() - clicked == pytest.approx(took, abs=0.1)
    assert until == (pytest.approx(clicked + more_until, abs=0.1) if more_until else 0.0)
