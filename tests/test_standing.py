"""What the model orders beforehand, because its answer would come too late: `when "WORDS" COMMAND` and `every MS COMMAND`."""
import asyncio
import io
import math
import time

import pytest
import test_played_sound
from PIL import Image, ImageDraw, ImageFont
from test_played_sound import _LLM, T, _runtime

from skydive_agent.actions import risky
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.actions.parser import LineActionParser, command_lines, parse_action_line
from skydive_agent.agent import standing
from skydive_agent.agent.standing import Standing, fits, may_fit
from skydive_agent.types import ActionResult, ScreenFrame


@pytest.mark.parametrize(("words", "said", "does"), [
    ("nova stop -don't", "Nova, please stop printing.", True),
    ("nova stop -don't", "Nova don't stop, keep printing.", False),
    ("nova stop -don't", "Sam, stop, you're blocking the camera.", False),
    ("nova stop -don't", "노바 스탑. / Nova, please stop now.", True),  # recognized twice
    ("nova stop -don't", "Nova, don't stop. / Nova stop.", False),  # one of the two heard the word that must not be there
    ("access code", "Cover the acces code.", True),
    ("sam", "The same again.", True),  # the beginning of a word: give more words
    ("다음 장", "자, 다음장으로 넘어가겠습니다.", True),
    ("다음 장", "이번 장은 여기까지입니다.", False),
    ("-stop", "Go on.", False),  # nothing to wait for
    ("connect", "Please disconnect now.", False),
    ("nova stop -no", "Nova, now stop.", True),  # "now" is not "no"
])
def test_whether_the_words_were_said(words, said, does):
    assert fits(words, said) is does


@pytest.mark.parametrize(("line", "args"), [
    ('when "next slide" press pagedown', {"words": "next slide", "do": "press pagedown"}),
    ("every 1300 press enter", {"ms": 1300, "do": "press enter"}),
    ("every 5 press a", {"ms": 100, "do": "press a"}),
    ("every off", {"do": "off"}),
    ("every off  # enough", {"do": "off"}),
    ("every 1300ms: press enter", {"ms": 1300, "do": "press enter"}),
    ("every 1300 ms press enter", {"ms": 1300, "do": "press enter"}),
    ("every 2s press enter", {"ms": 2000, "do": "press enter"}),
    ("every 1300 scroll 5 5 0 100", {"ms": 1300, "do": "scroll 5 5 0 100"}),
    ('when "next slide": press pagedown', {"words": "next slide", "do": "press pagedown"}),
    ("habit 572 400 708 488", {"x1": 572, "y1": 400, "x2": 708, "y2": 488}),
    ("habit 572, 400, 708, 488  # the parcel", {"x1": 572, "y1": 400, "x2": 708, "y2": 488}),
    ("habit 640 440", None),  # a place does not say what belongs to the thing
    ("habit off", {"do": "off"}),
    ("Habit is second nature.", None),
    ("When it is done, tell me.", None),
    ("Every user gets one.", None),
])
def test_only_an_order_is_one(line, args):
    cmd = parse_action_line(line)
    assert (cmd and cmd.args) == args


def _play(tmp_path, turns, before, *, fails=()):
    ran, llm = [], _LLM(turns, lambda step: before(step, rt))

    async def act(cmd, frame):
        ran.append(cmd.raw)
        return ActionResult(command=cmd, ok=cmd.raw not in fails, error="no" if cmd.raw in fails else None)

    rt = _runtime(tmp_path, llm, mode="deep")
    rt.executor = CallbackExecutor(act)

    async def run():
        await rt.submit_text("play the game", wait=True)
        count = len(ran)
        await asyncio.sleep(0.3)
        assert len(ran) == count  # nothing goes on after the task

    asyncio.run(run())
    return [line for line in ran if not line.startswith("done")], llm.texts


def test_it_repeats_until_the_words_come_and_then_acts_at_once(tmp_path):
    def before(step, rt):
        if step == 2:
            later = asyncio.get_running_loop().call_later
            later(0.35, lambda: rt.hear_played("Sam, stop!", T, []))
            later(0.55, lambda: rt.hear_played("Nova, stop!", T, []))

    ran, texts = _play(tmp_path, ['when "nova stop" press space\nevery 100 press enter\n', "wait 2500\n", "wait 400\n"], before)
    assert ran[-1] == "press space" and set(ran[:-1]) == {"press enter"} and 5 <= len(ran) - 1 <= 7
    assert 'still ordered: when "nova stop" press space' in texts[1] and "still repeated: every 100 press enter" in texts[1]
    told = next(text for text in texts if "ALREADY been done" in text)
    assert '"Nova, stop!"' in told and "still repeated" not in told and "that has ended `every 100 press enter`" in told


def test_what_was_answered_before_it_acted_is_not_done_any_more(tmp_path):
    """The answer to the screen before "stop" comes after it."""
    def before(step, rt):
        if step == 2:
            rt.hear_played("Stop!", T, [])

    ran, texts = _play(tmp_path, ['when "stop" press space\n', "press enter\n"], before)
    assert ran == ["press space"]


def test_what_cannot_be_done_is_told(tmp_path):
    turns = ['every 100 press q\nwhen "go" click "Next"\nwhen "go" dance\n', "wait 300\n"]
    ran, texts = _play(tmp_path, turns, lambda step, rt: None, fails=("press q",))
    assert ran == ["press q"] and "`every` has stopped: `press q` failed: no" in "".join(texts)
    assert "use X Y" in texts[1] and "`dance` is no command" in texts[1]


@pytest.mark.parametrize(("said", "may"), [
    ("No.", True),  # the beginning of "Nova"
    ("Nova.", True),
    ("Nova don't.", False),
    ("N.", False),  # many words begin so
    ("Sam.", False),
    (" / 안녕.", False),
])
def test_whether_a_sentence_may_still_become_an_order(said, may):
    assert may_fit("nova stop -don't", said) is may


def _hear(words, *readings, also=()):
    """What is done while a sentence is being spoken, and when: after which reading of it. The last reading is the whole sentence."""
    async def run():
        did, step = [], 0

        async def act(cmd, _frame):
            did.append((step, cmd.raw))
            return ActionResult(command=cmd, ok=True)

        orders = Standing(act)
        orders.order(parse_action_line("every 100 press enter"), None)
        for ordered in (words, *also):
            orders.order(parse_action_line(f'when "{ordered}" press space'), None)
        await asyncio.sleep(0.02)
        for step, said in enumerate(readings, 1):  # noqa: B007
            orders.heard(said, T, over=step == len(readings))
            await asyncio.sleep(0.15)
        orders.stop()
        return did

    return asyncio.run(run())


def test_it_acts_in_the_middle_of_a_sentence_and_repeats_nothing_from_the_first_word_on():
    assert _hear("nova stop -don't", "No.", "Nova, please.", "Nova, please stop.", "Nova, please stop print.", "Nova, please stop printing.") == [
        (0, "press enter"), (4, "press space")]


def test_a_word_that_was_only_half_heard_does_nothing():
    did = _hear("nova stop -don't", "Nova.", "Nova stop.", "Nova don't stop.", "Nova don't stop.")
    assert "press space" not in {what for _step, what in did} and {step for step, _what in did} == {0, 3, 4}  # and it goes on


def test_a_short_sentence_counts_when_it_is_over():
    assert _hear("stop", "Stop.") == [(0, "press enter"), (1, "press space")]


def test_another_order_for_the_same_words_takes_the_place_of_the_first():
    orders = Standing(None)
    for line in ('when "address -show" follow 9 9', 'when "phone" follow 5 5', 'when "Address -show" follow 7 7'):
        assert orders.order(parse_action_line(line), None) is None
    assert [line for line in orders.note().split("\n") if "ordered" in line] == ['- still ordered: when "phone" follow 5 5', '- still ordered: when "Address -show" follow 7 7']


def test_two_orders_for_one_command_do_it_once_for_a_sentence():
    assert _hear("nova stop", "Nova, stop.", "Nova, stop.", "Nova, stop printing.", also=("nova printing", "nova please")) == [
        (0, "press enter"), (2, "press space")]
    assert _hear("stop", "Stop now.", also=("now",)) == [(0, "press enter"), (1, "press space")]


def test_a_new_order_counts_though_the_rest_of_the_reply_came_too_late(tmp_path):
    def before(step):
        if step == 2:
            rt.standing.heard("Next slide.", T)

    llm = _LLM(['when "next slide" press pagedown\nwait 10\n', 'click 5 5\nwhen "stop" press escape\nclick 6 6\n'], before)
    rt = _runtime(tmp_path, llm, mode="deep")
    asyncio.run(rt.submit_text("give the talk", wait=True))
    assert 'still ordered: when "stop" press escape' in llm.texts[2]
    assert "click" not in llm.texts[2].split("Previous action:")[1].split("\n")[0]


def test_after_orders_alone_the_model_gets_a_whole_picture_too(tmp_path):
    """What passes on the AI's own screen comes in smaller pictures. Every place that it read off them was wrong by a quarter."""
    llm = _LLM(['when "next slide" press pagedown\n'])
    rt = _runtime(tmp_path, llm, mode="deep")
    rt._passed = lambda: [ScreenFrame(b"", 960, 540)]
    asyncio.run(rt.submit_text("give the talk", wait=True))
    assert llm.shades[1] == [250] and "Screenshot resolution" in llm.texts[1]


def _orders(*lines, can=lambda cmd: cmd.verb not in ("confirm", "done", "wait", "when", "every")):
    async def run():
        did = []

        async def act(cmd, _frame):
            did.append(cmd.raw)
            return ActionResult(command=cmd, ok=True)

        orders = Standing(act, can)
        why = [orders.order(parse_action_line(line), None) for line in lines]
        orders.heard("Go!", T)
        await asyncio.sleep(0.25)
        told = orders.note()
        orders.stop()
        return why, did, told, orders.note()

    return asyncio.run(run())


def test_what_makes_no_sense_later_is_refused_at_once():
    lines = 'when "go" confirm "Send it?"', 'when "go" wait 500', 'every 500 done "ok"', 'when "go" when "stop" press a', "every 100 every 100 press a"
    why, did, *_ = _orders(*lines)
    assert all("cannot be ordered beforehand" in w for w in why) and not did


def test_words_can_start_and_end_what_is_repeated():
    why, did, told, after = _orders('when "go" every 100 press a')
    assert why == [None] and 2 <= did.count("press a") <= 4 and "still repeated: every 100 press a" in told and after == ""
    why, did, told, _ = _orders("every 100 press a", 'when "go" every off')
    assert why == [None, None] and len(did) <= 1 and "still repeated" not in told


def test_nothing_of_it_is_left_for_the_next_task(tmp_path):
    """`every` is still at work when the task ends."""
    ran, texts = _play(tmp_path, ["every 50 press enter\nwait 200\n"], lambda step, rt: None)
    assert ran and "still repeated" in texts[1]


@pytest.mark.parametrize("between", ["", "wait 100\n"])
@pytest.mark.parametrize("line", ["every 200 press enter", 'when "go" press enter'])
def test_nobody_says_yes_beforehand(tmp_path, line, between):
    """The question was for the one command after it, and `every` would take its place. What comes after that goes on without an answer no more."""
    ran, texts = _play(tmp_path, [f'confirm "Shall I send it?"\n{between}{line}\nclick 5 5\n'], lambda step, rt: _asks(rt))
    assert ran == ['confirm "Shall I send it?"'] and "nobody can say yes beforehand" in texts[1]


def _asks(rt):
    """Somebody can be asked, and a `confirm` waits for its command."""
    async def ask_user(*_):
        raise AssertionError("no card was wanted here")

    rt.ask_user, rt.executor.unasked = ask_user, lambda: risky.ASK_AGAIN


@pytest.mark.parametrize("line", ["every off", "when off"])
def test_what_ends_an_order_leaves_the_question_to_its_command(tmp_path, line):
    ran, _ = _play(tmp_path, [f'confirm "Shall I send it?"\n{line}\nclick 5 5\n'], lambda step, rt: _asks(rt))
    assert ran == ['confirm "Shall I send it?"', "click 5 5"]


def test_what_is_said_is_said_although_an_order_has_acted(tmp_path):
    """It hits nothing else for that. The words came while the model was thinking."""
    said = []

    def before(step, rt):
        if step == 1:
            rt.on_event(lambda ev: said.append(ev.data["text"]) if ev.type == "assistant.reply" else None)
        if step == 2:
            rt.standing.acted += 1

    ran, texts = _play(tmp_path, ['when "go" press space\n', 'say "It is five"\ndone "ok"\n'], before)
    assert said == ["It is five"] and ran == ['say "It is five"'] and len(texts) == 2


def test_it_is_told_when_nobody_listens_any_more(tmp_path):
    def before(step, rt):
        rt.hears_played = lambda: step != 2

    _, texts = _play(tmp_path, ['when "go" press space\n', "wait 100\n", "wait 100\n"], before)
    assert ["no `when` can act now" in text for text in texts[:3]] == [False, False, True]


def test_where_nothing_listens_no_words_are_waited_for(tmp_path):
    def before(step, rt):
        rt.hears_played = lambda: False

    _, texts = _play(tmp_path, ['when "go" press enter\nwhen off\n'], before)
    assert "nothing listens to what this computer says now" in texts[1]


def test_a_button_that_is_held_is_let_go_although_an_order_came_first(tmp_path):
    def before(step, rt):
        if step == 2:
            rt.standing.heard("Stop!", T)

    ran, _ = _play(tmp_path, ['when "stop" press space\nmouse_down 5 5\n', "click 7 7\nmouse_up 9 9\n"], before)
    assert sorted(ran) == ["mouse_down 5 5", "mouse_up 9 9", "press space"]  # but no click


def _dsml(verb, **params):
    inner = "".join(f'<｜DSML｜parameter name="{k}">{v}</｜DSML｜parameter>\n' for k, v in params.items())
    parser = LineActionParser()
    return [(c.verb, c.args) for c in [*parser.feed(f'<｜DSML｜invoke name="{verb}">\n{inner}</｜DSML｜invoke>\n'), *parser.flush()]]


@pytest.mark.parametrize(("verb", "params", "args"), [
    ("when", {"words": "go", "command": "press a"}, {"words": "go", "do": "press a"}),
    ("when", {"text": "go", "action": "press a"}, {"words": "go", "do": "press a"}),
    ("every", {"ms": "900", "command": "press a"}, {"ms": 900, "do": "press a"}),
    ("every", {"interval": "900", "command": "press a"}, {"ms": 900, "do": "press a"}),
    ("every", {"ms": "off"}, {"do": "off"}),
    ("every", {"ms": "1300"}, None),  # the command is missing: no reason to end what goes on
    ("when", {"words": "go"}, None),
    ("follow", {"x": "1", "y": "2"}, {"x": 1, "y": 2}),
    ("follow", {"position": "640 300"}, {"x": 640, "y": 300}),
    ("follow", {"state": "off"}, {}),
    ("habit", {"x1": "572", "x2": "708", "y1": "400", "y2": "488"}, {"x1": 572, "y1": 400, "x2": 708, "y2": 488}),
    ("habit", {"state": "off"}, {"do": "off"}),
    ("wait", {"ms": "900", "x": "1", "y": "2", "colour": "red"}, {"ms": 900, "x": 1, "y": 2, "colour": [255, 0, 0]}),
])
def test_an_order_written_as_a_tool_call(verb, params, args):
    assert _dsml(verb, **params) == ([(verb, args)] if args is not None else [])


@pytest.mark.parametrize(("line", "is_one"), [
    ("wait 1500 640 620 green", True), ("wait 1500 640 620 #0f0", True), ('when "next slide" press pagedown', True),
    ("every 1300 press enter", True), ('when "go" every 100 press a', True), ("every off", True), ("when off", True), ("follow off", True),
    ("every 5 minutes", False), ("every 5 press ups you rest", False), ("press enter to send", False), ("wait 5 minutes", False),
])
def test_a_plan_that_is_made_of_commands(line, is_one):
    assert len(command_lines(f"press s 1300\n{line}\npress space")) == 3 * is_one


def _parcel(shape: str, size=(1280, 720)) -> Image.Image:
    """A page on which one thing after the other has to go into the bin of its shape."""
    page = Image.new("RGB", (1280, 720), "#173a4a")
    draw = ImageDraw.Draw(page)
    draw.rounded_rectangle((572, 400, 708, 488), 10, "#daa267")
    match shape:
        case "circle":
            draw.ellipse((617, 417, 663, 463), "#4b3222")
        case "star":
            draw.polygon([(640 + r * math.sin(a * math.pi / 5), 440 - r * math.cos(a * math.pi / 5)) for a in range(10) for r in [(24, 10)[a % 2]]], "#4b3222")
        case "triangle":
            draw.polygon([(640, 420), (617, 456), (663, 456)], "#4b3222")
    return page.resize(size)


def _frame(picture: Image.Image) -> ScreenFrame:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=70)
    return ScreenFrame(out.getvalue(), *picture.size)


_BINS = {"circle": "click 541 523", "triangle": "click 640 523", "star": "click 738 523"}


def _sort(monkeypatch, parcels, by_model, *, answers_after=0.02, page=_parcel, touched=None):
    """Each parcel comes `answers_after` a click. The model clicks the first `by_model` ones itself, and orders the habit with the last of
    them. Returns what was clicked from then on, each with the parcel that was there, and what the model is told."""
    monkeypatch.setattr(standing, "_LOOKS_S", 0.01)
    monkeypatch.setattr(standing, "_STILL_THERE_S", 0.2)
    left, clicked, touched = list(parcels), [], touched or [0.0]

    async def act(cmd, _frame):
        clicked.append((left[0] if left else "", cmd.raw))
        asyncio.get_running_loop().call_later(answers_after, lambda: left and left.pop(0))
        touched[0] = time.monotonic()
        return ActionResult(command=cmd, ok=True)

    async def glance():
        return Image.open(io.BytesIO(_frame(page(left[0] if left else "")).jpeg_bytes))

    async def run():
        orders = Standing(act, glance=glance, touched=lambda: touched[0])
        for i, shape in enumerate(parcels[:by_model], 1):
            click, shown = parse_action_line(_BINS.get(shape, "click 640 523")), _frame(page(shape))
            if i == by_model:
                assert orders.order(parse_action_line("habit 572 400 708 488"), shown) is None
                await asyncio.sleep(0.05)  # the click is in the next line of the answer
            await act(click, shown)
            orders.did(click, shown, alone=True)
            if i < by_model:
                await asyncio.sleep(answers_after + 0.05)
        await asyncio.sleep((0.25 + answers_after % 1) * len(parcels) + 0.3)
        told = orders.note()
        orders.stop()
        await asyncio.sleep(0.05)
        return told

    return clicked, asyncio.run(run())


def test_what_keeps_coming_gets_the_click_that_the_model_gave_it(monkeypatch):
    parcels = ["circle", "star", "circle", "star", "star", "star", "circle"]
    clicked, told = _sort(monkeypatch, parcels, 3)
    assert clicked == [(shape, _BINS[shape]) for shape in parcels]  # the same again right after is one more, and then nothing is left
    assert "up to now" in told and "ALREADY done since your last answer: `click 541 523` 1 x, `click 738 523` 3 x" in told.replace(
        "`click 738 523` 3 x, `click 541 523` 1 x", "`click 541 523` 1 x, `click 738 523` 3 x")


def test_a_look_that_the_model_has_not_clicked_for_is_left_to_it(monkeypatch):
    clicked, _ = _sort(monkeypatch, ["star", "circle", "star", "triangle", "star"], 2)
    assert clicked == [("star", _BINS["star"]), ("circle", _BINS["circle"]), ("star", _BINS["star"])]


def test_a_page_that_answers_slowly_gets_one_click_for_each(monkeypatch):
    parcels = ["circle", "star", "circle", "star", "circle"]
    clicked, _ = _sort(monkeypatch, parcels, 2, answers_after=0.3)
    assert clicked == [(shape, _BINS[shape]) for shape in parcels]


def test_a_text_with_another_digit_is_another_look(monkeypatch):
    def page(number):
        picture = _parcel("")
        ImageDraw.Draw(picture).text((600, 430), f"Invoice {number}", fill="#4b3222", font=ImageFont.load_default(13))
        return picture

    clicked, _ = _sort(monkeypatch, ["1041", "1042"], 1, page=page)
    assert [number for number, _ in clicked] == ["1041"]
    clicked, _ = _sort(monkeypatch, ["1041", "1041"], 1, page=page)
    assert [number for number, _ in clicked] == ["1041"] * 2


@pytest.mark.parametrize(("gap", "clicked_for"), [
    (8, ["M6", "M8", "M6", "M8"]),  # beside the box that the model gave, but it counts
    (60, ["M6", "M8"]),  # too far for that. The model clicks something else for what looks the same: nothing is done by itself any more
])
def test_a_label_that_the_model_has_left_out_of_its_box_sends_nothing_to_the_wrong_place(monkeypatch, gap, clicked_for):
    monkeypatch.setitem(_BINS, "M6", "click 541 623")
    monkeypatch.setitem(_BINS, "M8", "click 738 623")

    def page(size):
        picture = _parcel("circle" if size else "")
        ImageDraw.Draw(picture).text((630, 488 + gap), size, fill="#ffffff", font=ImageFont.load_default(13))
        return picture

    clicked, told = _sort(monkeypatch, ["M6", "M8", "M6", "M8"], 2, page=page)
    assert clicked == [(size, _BINS[size]) for size in clicked_for]
    assert ("has ended: two things that looked the same" in told) is (gap == 60)


def test_a_button_beside_the_box_may_light_up_under_the_mouse(monkeypatch):
    lit = [""]

    def page(shape):
        picture = _parcel(shape)
        for name, line in _BINS.items():
            x = int(line.split()[1])
            ImageDraw.Draw(picture).rectangle((x - 42, 496, x + 42, 550), "#74cbe0", "#a8ffb0" if lit[0] == name else "#173a4a", 3)
        lit[0] = shape or lit[0]
        return picture

    parcels = ["circle", "star", "circle", "star", "circle", "circle", "star", "star"]
    clicked, _ = _sort(monkeypatch, parcels, 3, page=page)  # the third one shows the model how the bin of the star looks with the mouse on it
    assert clicked == [(shape, _BINS[shape]) for shape in parcels]


def _bins(shape, lit, apart):
    """Buttons so near to each other that the edge of one lies where the next one is looked at."""
    picture = _parcel(shape)
    for i, x in enumerate((640 - apart, 640, 640 + apart)):
        ImageDraw.Draw(picture).rectangle((x - 30, 496, x + 30, 550), "#a8ffb0" if i == lit else "#173a4a", "#74cbe0", 3)
    return picture


@pytest.mark.parametrize("apart", [64, 97])
def test_which_button_is_lit_makes_no_other_thing(apart):
    """Not even if the model has clicked one after a `wait`, which teaches nothing but where the mouse is."""
    shapes = ["circle", "star", "triangle"]

    async def run():
        orders, lit = Standing(None, glance=lambda: asyncio.sleep(1)), None
        for n, (i, blind) in enumerate([(0, False), (1, False), (2, False), (0, False), (1, True), (2, False)]):
            shown, click = _frame(_bins(shapes[i], lit, apart)), parse_action_line(f"click {640 + (i - 1) * apart} 523")
            if not n:
                assert orders.order(parse_action_line("habit 572 400 708 488"), shown) is None
            orders.did(click, None if blind else shown, alone=True, on=shown)
            lit = i
        known = []
        for shape in range(3):
            for lit in range(3):
                orders._moves_mouse(parse_action_line(f"click {640 + (lit - 1) * apart} 523"), shown)
                look = orders._known(Image.open(io.BytesIO(_frame(_bins(shapes[shape], lit, apart)).jpeg_bytes)))
                known.append(look and look.click.cmd.args["x"] == 640 + (shape - 1) * apart)
        orders.stop()
        return known

    assert asyncio.run(run()) == [True] * 9


def test_a_button_that_ripples_after_a_click_makes_no_new_thing(monkeypatch):
    """The page goes on 0.3 s after the click. A second one in between would go to the next thing."""
    touched = [0.0]

    def page(shape):
        picture = _parcel(shape)
        if shape and 0.05 < time.monotonic() - touched[0] < 0.15:
            x = int(_BINS[shape].split()[1])
            ImageDraw.Draw(picture).ellipse((x - 30, 500, x + 30, 546), "#ffffff")
        return picture

    parcels = ["circle", "star", "circle", "star", "circle"]
    clicked, _ = _sort(monkeypatch, parcels, 2, answers_after=0.3, page=page, touched=touched)
    assert clicked == [(shape, _BINS[shape]) for shape in parcels]


def _row(size):
    """A drawing, the size that tells it apart, and right beside that the button."""
    picture = Image.new("RGB", (1280, 720), "#173a4a")
    draw = ImageDraw.Draw(picture)
    if size:
        draw.ellipse((588, 428, 612, 452), "#daa267")
        draw.text((624, 433), size, fill="#ffffff", font=ImageFont.load_default(13))
    for x in (650, 734):
        draw.rectangle((x, 424, x + 60, 456), "#74cbe0")
    return picture


@pytest.mark.parametrize("orders", [
    ["habit 586 426 614 454"],
    ["habit 586 426 618 454", "habit 586 426 641 454"],  # the model has seen that the label belongs to it
])
def test_a_label_between_the_box_and_the_button_is_not_taken_for_the_light_of_the_button(monkeypatch, orders):
    monkeypatch.setattr(standing, "_LOOKS_S", 0.01)
    there, clicked = ["M6"], []

    async def act(cmd, _frame):
        clicked.append((there[0], cmd.raw))
        return ActionResult(command=cmd, ok=True)

    async def glance():
        return Image.open(io.BytesIO(_frame(_row(there[0])).jpeg_bytes))

    async def run():
        habit = Standing(act, glance=glance)
        for line in orders:
            assert habit.order(parse_action_line(line), _frame(_row("M6"))) is None
            habit.did(parse_action_line("click 666 440"), _frame(_row("M6")), alone=True)
        for there[0] in ("", "M8", "", "M6"):
            await asyncio.sleep(0.1)
        assert orders[-1] in habit.note()
        habit.stop()

    asyncio.run(run())
    assert clicked and {name for name, _ in clicked} == {"M6"}


def test_a_third_click_does_not_make_two_things_the_same_that_a_label_tells_apart(monkeypatch):
    for name, line in (("M6", "click 541 623"), ("M8", "click 738 623")):
        monkeypatch.setitem(_BINS, name, line)

    def page(thing):
        picture = _parcel("star" if thing == "star" else "circle" if thing else "")
        if thing.startswith("M"):
            ImageDraw.Draw(picture).text((630, 496), thing, fill="#ffffff", font=ImageFont.load_default(13))
        return picture

    clicked, _ = _sort(monkeypatch, ["M6", "M8", "star", "M6", "M8", "M8", "M6"], 3, page=page)  # the star goes where the label is
    assert all(line == _BINS[thing] for thing, line in clicked)


def test_a_habit_on_a_screen_of_another_shape_works_as_well(monkeypatch):
    monkeypatch.setattr(standing, "_LOOKS_S", 0.01)
    monkeypatch.setattr(standing, "_STILL_THERE_S", 0.1)
    size, clicked = [(1280, 720)], []

    async def act(cmd, _frame):
        clicked.append(cmd.raw)
        return ActionResult(command=cmd, ok=True)

    async def glance():
        return Image.open(io.BytesIO(_frame(_parcel("circle", size[0])).jpeg_bytes))

    async def run():
        habit = Standing(act, glance=glance)
        for size[0], line in (((1280, 720), "click 541 523"), ((1280, 800), "click 541 581")):
            clicked.clear()
            assert habit.order(parse_action_line("habit 572 400 708 488"), _frame(_parcel("circle", size[0]))) is None
            habit.did(parse_action_line(line), _frame(_parcel("circle", size[0])), alone=True)
            await asyncio.sleep(0.6)
            assert line in clicked
        habit.stop()

    asyncio.run(run())


def test_on_another_page_the_same_look_gets_no_click(monkeypatch):
    """The next question may show the same empty place where the thing was."""
    def page(shape):
        picture = _parcel(shape)
        if shape == "star":
            ImageDraw.Draw(picture).rectangle((100, 560, 1180, 660), "#e8e8e8")
        return picture

    clicked, _ = _sort(monkeypatch, ["star", "circle", "star"], 2, page=page)
    assert len(clicked) == 2


def test_a_message_over_the_button_gets_no_click(monkeypatch):
    """It may have a button of its own there, such as `Undo`. The model looks at it first."""
    shown = []

    def page(shape):
        picture = _parcel(shape)
        if shape == "star" and shown:
            ImageDraw.Draw(picture).rectangle((590, 495, 890, 555), "#f4f4f4")
        return picture

    def sort():
        return _sort(monkeypatch, ["star", "circle", "star"], 2, page=page)[0]

    assert len(sort()) == 3
    act = Standing._learn
    monkeypatch.setattr(Standing, "_learn", lambda self, click: (act(self, click), click.cmd.raw == _BINS["circle"] and shown.append(1)))
    assert len(sort()) == 2


@pytest.mark.parametrize("stays_s, is_new", [(0.1, False), (0.6, True)])
def test_only_a_new_look_that_stays_needs_the_model(monkeypatch, stays_s, is_new):
    """Not the empty place between two parcels, or one that slides past."""
    monkeypatch.setattr(standing, "_LOOKS_S", 0.02)
    now = ["star"]

    async def glance():
        return Image.open(io.BytesIO(_frame(_parcel(now[0])).jpeg_bytes))

    async def run():
        orders = Standing(lambda cmd, _: asyncio.sleep(0, ActionResult(command=cmd, ok=True)), glance=glance)
        orders.did(parse_action_line(_BINS["star"]), _frame(_parcel("star")), alone=True)
        assert orders.order(parse_action_line("habit 572 400 708 488"), _frame(_parcel("star"))) is None
        await asyncio.sleep(0.2)
        before, now[0] = orders.unknown_at, "triangle"
        await asyncio.sleep(stays_s)
        now[0] = "star"
        await asyncio.sleep(0.1)
        orders.stop()
        return before, orders.unknown_at

    before, after = asyncio.run(run())
    assert before == 0.0 and bool(after) is is_new


def test_it_says_when_its_page_is_gone(monkeypatch):
    monkeypatch.setattr(standing, "_LOOKS_S", 0.02)

    async def run():
        orders = Standing(None, glance=lambda: asyncio.sleep(0, Image.new("RGB", (1280, 720), "#ffffff")))
        assert orders.order(parse_action_line("habit 572 400 708 488"), _frame(_parcel("star"))) is None
        at_first = orders.note()
        await asyncio.sleep(0.2)
        then = orders.note()
        orders.stop()
        return at_first, then

    at_first, then = asyncio.run(run())
    assert "Only a new look needs your click" in at_first and "NOT on this page" in then and "needs your click" not in then


def test_the_place_may_change_to_one_at_the_edge_of_the_screen(monkeypatch):
    monkeypatch.setattr(standing, "_LOOKS_S", 0.02)

    async def run():
        orders = Standing(None, glance=lambda: asyncio.sleep(0, _parcel("star")))
        for place in ("572 400 708 488", "0 0 20 20"):
            assert orders.order(parse_action_line(f"habit {place}"), _frame(_parcel("star"))) is None
            await asyncio.sleep(0.15)
        assert not orders._looking.done()
        orders.stop()

    asyncio.run(run())


def test_it_does_not_go_on_for_ever_where_it_changes_nothing(monkeypatch):
    monkeypatch.setattr(standing, "_IN_VAIN", 2)
    clicked, told = _sort(monkeypatch, ["star"] * 5, 1, answers_after=60)
    assert len(clicked) == 1 + 2 and "`click 738 523` is no longer done by itself: 2 times in a row changed nothing there" in told


def _after(*clicks, page=0, shapes=("circle", "star", "circle")):
    """The orders of a task in which the model has clicked there, each time in an answer of its own, and the screen now."""
    orders = Standing(None, glance=lambda: asyncio.sleep(1))
    for i, line in enumerate(clicks):
        orders.did(parse_action_line(line), _frame(_parcel(shapes[i % 3])), alone=True)
    now = _parcel("")
    ImageDraw.Draw(now).rectangle((0, 0, page, 720), "#ffffff")
    return orders, _frame(now)


@pytest.mark.parametrize(("clicks", "shapes", "offered"), [
    (["click 541 523", "click 738 523", "click 545 520"], ("circle", "star", "circle"), True),
    (["click 541 523", "click 738 523", "click 541 523"], ("circle", "circle", "circle"), False),  # play, next, play: nothing tells which one
    (["click 541 523", "click 738 523", "click 541 523"], ("circle", "star", "triangle"), False),  # the answers of a quiz
    (["click 541 523", "click 738 523", "click 738 523"], ("circle", "star", "star"), False),  # a counter that is raised twice
    (["click 541 523", "click 738 523", "click 300 200"], ("circle", "star", "circle"), False),
    (["click 541 523", "press a", "click 738 523", "click 541 523"], ("circle", "star", "circle"), False),
])
def test_a_habit_is_offered_to_who_sorts_by_looks(clicks, shapes, offered):
    orders, now = _after(*clicks, shapes=shapes)
    assert orders.comes_again(now) is offered
    assert [orders.comes_again(now) for _ in range(3)] == [offered, False, False]  # twice at most


def test_a_habit_is_not_offered_on_another_page_nor_after_a_while(monkeypatch):
    orders, now = _after("click 541 523", "click 738 523", "click 541 523", page=200)
    assert not orders.comes_again(now)
    orders, now = _after("click 541 523", "click 738 523", "click 541 523")
    monkeypatch.setattr(standing, "_LATELY_S", -1.0)
    assert not orders.comes_again(now)


def test_an_answer_that_does_more_than_one_click_teaches_nothing():
    async def run():
        orders, _ = _after()
        shown = _frame(_parcel("star"))
        orders.order(parse_action_line("habit 572 400 708 488"), shown)
        orders.did(parse_action_line("click 541 523"), shown, alone=True)
        first = orders.note()
        orders.did(parse_action_line("press enter"), shown, alone=False)
        second = orders.note()
        outside = orders.order(parse_action_line("habit 900 900 990 990"), shown)
        orders.order(parse_action_line("habit 572 400 708 488"), shown)
        orders.order(parse_action_line("habit off"), None)
        return first, second, outside, orders.note()

    first, second, outside, after = asyncio.run(run())
    assert "`click 541 523`" in first and "habit 572 400 708 488" in second and "click 541" not in second
    assert outside == "that is no box on the screen" and not after


def test_the_model_waits_while_a_habit_goes_on_and_is_asked_for_a_new_look(tmp_path, monkeypatch):
    left, clicked, waited = ["star", "star", "circle"], [], []

    async def glance(_mode="L"):
        return Image.open(io.BytesIO(_frame(_parcel(left[0] if left else "")).jpeg_bytes))

    def before(step, rt):
        if step > 1:
            waited.append(time.monotonic() - began)
            return
        rt._glance, rt.standing._glance, real = glance, glance, rt.executor.execute

        async def execute(cmd, frame):
            if cmd.verb == "click":
                clicked.append((left.pop(0), cmd.raw))
            return await real(cmd, frame)

        rt.executor.execute = execute

    monkeypatch.setattr(standing, "_LOOKS_S", 0.02)
    monkeypatch.setattr(standing, "_STILL_THERE_S", 0.3)
    monkeypatch.setattr(test_played_sound, "_picture", lambda *_: _frame(_parcel(left[0] if left else "")))
    began = time.monotonic()
    _ran, texts = _play(tmp_path, ["habit 572 400 708 488\nclick 738 523\nwait 5000\n", "click 541 523\n"], before)
    assert clicked == [("star", "click 738 523")] * 2 + [("circle", "click 541 523")]
    assert "ALREADY done since your last answer: `click 738 523` 1 x" in texts[1] and "ended early: something new has come up" in texts[1]
    assert waited[0] < 2.0


@pytest.mark.parametrize("before, learns", [("# state: first", True), ("wait 60", False), ('confirm "Send it?"', False)])
def test_what_was_clicked_after_a_wait_or_a_yes_is_not_done_again(tmp_path, monkeypatch, before, learns):
    """It was not meant for what the picture of that answer showed, and a yes is for one message."""
    learned = []
    monkeypatch.setattr(Standing, "did", lambda self, cmd, frame, *, alone, on: learned.append((cmd.raw, frame is not None and alone)))
    _play(tmp_path, [f"{before}\nclick 738 523\n"], lambda _step, rt: setattr(rt, "ask_user", lambda *_a, **_k: asyncio.sleep(0, True)))
    assert ("click 738 523", learns) in learned


@pytest.mark.parametrize("line, error, mode, thinks", [
    ("click 5 5", "no such window", "deep", True),
    ("click 5 5", "no such window", "normal", False),  # there the planner sees to it
    ("click 5 5", f"{risky.NO}.", "deep", False),  # no other way is wanted
    ("wait 50 5 5", "nothing has changed there", "deep", False),  # it just takes its time
])
def test_it_thinks_about_what_keeps_failing_but_not_about_what_was_refused_or_takes_long(tmp_path, line, error, mode, thinks):
    thought = []

    async def act(cmd, _frame):
        return ActionResult(command=cmd, ok=cmd.raw != line, error=error if cmd.raw == line else None)

    async def second_thought(**_):
        thought.append(1)
        return "Try the other button."

    rt = _runtime(tmp_path, _LLM([f"{line}\n"] * 4, lambda _step: None), mode=mode)
    rt.executor, rt.reflector.second_thought = CallbackExecutor(act), second_thought
    if line.startswith("wait"):
        rt._wait_at = lambda *_a, **_k: asyncio.sleep(0, error)
    asyncio.run(rt.submit_text("do it", wait=True))
    assert bool(thought) is thinks


def test_a_click_for_the_thing_before_is_not_carried_out(tmp_path, monkeypatch):
    """The picture was taken right after the habit had clicked, and still showed what that was for."""
    now, clicked = ["star"], []

    async def act(cmd, _frame):
        clicked.append(cmd.raw)
        return ActionResult(command=cmd, ok=True)

    async def glance():
        return Image.open(io.BytesIO(_frame(_parcel(now[0])).jpeg_bytes))

    async def run():
        orders = Standing(act, glance=glance)
        assert not await orders.another(_frame(_parcel("circle")))  # no habit, no box
        assert orders.order(parse_action_line("habit 572 400 708 488"), _frame(_parcel("circle"))) is None
        assert not await orders.another(_frame(_parcel("circle")))  # not known yet: it may have been sliding in, or there is a clock in the box
        orders.did(parse_action_line("click 541 523"), _frame(_parcel("circle")), alone=True)
        assert await orders.another(_frame(_parcel("circle")))
        assert not await orders.another(_frame(_parcel("star")))
        orders.stop()

    asyncio.run(run())
    answers = iter([True, False])

    async def another(self, _frame):
        return next(answers, False)

    monkeypatch.setattr(Standing, "another", another)
    llm = _LLM(["click 541 523\n", "click 738 523\n", 'done "ok"\n'], lambda _step: None)
    rt = _runtime(tmp_path, llm, mode="deep")
    rt.executor = CallbackExecutor(act)
    asyncio.run(rt.submit_text("sort them", wait=True))
    assert [raw for raw in clicked if raw.startswith("click")] == ["click 738 523"] and len(llm.texts) == 3  # and it was asked at once


@pytest.mark.parametrize("mode", ["normal", "deep"])
def test_who_has_answered_to_the_thing_before_gets_a_new_picture(tmp_path, mode):
    """Else it would give the same answer for ever: nothing has told of the change, and the ordinary picture is an old one."""
    now, clicked = ["star"], []

    async def act(cmd, _frame):
        clicked.append((now[0], cmd.raw))
        return ActionResult(command=cmd, ok=True)

    async def glance(*_):
        return Image.open(io.BytesIO(_frame(_parcel(now[0])).jpeg_bytes))

    def before(step):
        if step == 2:  # it comes up after the picture of this question
            now[0] = "circle"

    llm = _LLM(["habit 572 400 708 488\nclick 738 523\n", "click 738 523\n", "click 541 523\n"], before)
    rt, old = _runtime(tmp_path, llm, mode=mode), _frame(_parcel("star"))
    rt._frame_provider, rt._fresh_frame_provider = lambda _seq: old, lambda _seq: _frame(_parcel(now[0]))
    rt.executor, rt.standing._glance = CallbackExecutor(act), glance
    asyncio.run(rt.submit_text("sort them", wait=True))
    assert [c for c in clicked if c[1].startswith("click")] == [("star", "click 738 523"), ("circle", "click 541 523")]
    assert len(llm.shades[2]) == 1


def test_where_the_screen_cannot_be_watched_there_is_no_habit(tmp_path):
    llm = _LLM(["habit 572 400 708 488\nclick 738 523\n"], lambda _step: None)
    rt = _runtime(tmp_path, llm, mode="deep", device_target="linux")
    asyncio.run(rt.submit_text("sort them", wait=True))
    assert "this screen cannot be watched" in llm.texts[1] and "`habit X" not in llm.texts[0]
    llm = _LLM([], lambda _step: None)
    asyncio.run(_runtime(tmp_path, llm, mode="deep", device_target="windows").submit_text("sort them", wait=True))
    assert "`habit X" in llm.texts[0]  # or the line above looks for what is nowhere


def test_it_looks_in_the_size_that_the_model_got_its_picture_in(tmp_path):
    rt, asked = _runtime(tmp_path, _LLM([]), device_target="windows"), []
    rt.cfg.agent.dry_run = False
    rt._capture_native_screen = lambda **how: asked.append(how) or _frame(_parcel("star"))
    rt._latest_frame = _frame(_parcel("circle"))
    assert asyncio.run(rt._look_closely()).size == (1280, 720)
    assert (asked[0]["max_edge"], asked[0]["sent"]) == (1280, False)
