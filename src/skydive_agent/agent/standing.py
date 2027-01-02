"""What is done by itself while the model looks and thinks, as an answer of it takes two seconds or more.

`every MS COMMAND` repeats a command, and `when "WORDS" COMMAND` carries one out as soon as the computer itself has said these words: a
game, a call, a video. It does not wait for the end of the sentence. `habit X1 Y1 X2 Y2` does again what the model has clicked each time that
box looks as it did then. The model is told what came of it, and can do anything else meanwhile.
"""
from __future__ import annotations

import asyncio
import difflib
import io
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from ..actions.parser import names_control, parse_action_line
from ..types import ActionCommand, ActionResult, ScreenFrame, format_ts

VERBS = frozenset({"every", "when", "habit"})
_ALIKE = 0.8  # so much of a longer word must be right: speech is not always recognized to the letter
_LONG = 4  # letters. In a shorter word every letter counts
_MOST = 12
OVERTAKEN = "meanwhile what you had ordered for it was done"
ANOTHER = "in the box of your `habit` there is another thing now than on the picture that you answered to"
_HELD_S = 1.0  # so long `every` waits at most for the next words of a sentence that may become an order
_MARGIN = 48 / 1280, 32 / 720  # of the screen, to each side of the box: a label that the model has left out must look the same too. On
# 2027-01-02 a box had only the drawing of a screw in it, and seven of 16 went where the other size belongs
# shortcut: a counter so close to the box looks another way each time, so nothing is repeated and the model goes on by itself
# shortcut: on a screen that the picture shows at half its size, one other digit in small text may look the same. Compare it in its full size
# if things are sorted by such a text
_OTHER = 56  # of 255: a pixel that differs more shows something else, and not only another compression
_SAME_LOOK = 3  # so many pixels may. In five games the same symbol came to 0 and another one to 454, and a text with one other digit to 20
_SAME_PAGE = 0.03  # of the whole screen may differ, or it is another page, where a click means something else. There it was 0.02, and 0.055
_COVERED = 12, 6, 0.25  # cells to each side of a click, and the share of them that differs if a message lies over it. In three games up to 0.08
_LOOKS_S = 0.1
_STAYS_S = 0.2  # a new look that is there for so long needs the model. What only slides past, or the empty place in between, does not
_STILL_THERE_S = 1.0  # what was answered and looks no other way after this is taken for the next one that looks the same,
_SLOWER = 3  # or after so many times what the page has taken to answer until now, and twice as long before it has ever answered: a slow
# one must not get two clicks for one thing
_IN_VAIN = 8  # so many times in a row for a place that never looked any other way: that does not help, and nobody would go on
_LATELY_S = 120.0  # clicks within this time may be a habit
_BLOCK = 5  # cells of the page to each side of it: a symbol
_TELLS = 6  # cells of such a block that look another way: then it is another symbol
_NEAR_PX = 40  # clicks so close are aimed at the same thing
_SAME = 24 / 1280  # of the screen: no nearer does a model name a box twice
_SAME_EDGE = 3 / 1280
_OFFERS = 2  # to a model that does not take it up


def _words(text: str) -> list[str]:
    return ["".join(filter(str.isalnum, word)) for word in text.casefold().split()]


def _says(reading: list[str], word: str, *, exactly: bool = False) -> bool:
    """`exactly`: a short word must not only be the beginning of another one, as `no` of "now"."""
    if not word.isascii():  # Korean puts endings on its words, and is not always written with the same spaces
        return word in "".join(reading)
    if exactly and len(word) < _LONG:
        return word in reading
    return any(said.startswith(word) or len(word) >= _LONG and said[:1] == word[0]  # "disconnect" is not "connect"
               and difflib.SequenceMatcher(None, said, word).ratio() > _ALIKE for said in reading)


def _taken_apart(words: str, said: str) -> tuple[list[str], list[list[str]]]:
    """What of `words` is wanted, and the words of each reading of `said`, which may be two with ` / ` between. No readings if one of them has
    a word that stands in `words` with a `-` before it."""
    wanted, unwanted = [[w for w in _words(" ".join(t.lstrip("-") for t in words.split() if t.startswith("-") == minus)) if w] for minus in (False, True)]
    readings = [_words(reading) for reading in said.split(" / ")]
    return wanted, [] if any(_says(reading, w, exactly=True) for reading in readings for w in unwanted) else readings


def fits(words: str, said: str) -> bool:
    """Whether all of `words` are in what was said, and none of those with a `-` before them."""
    wanted, readings = _taken_apart(words, said)
    return bool(wanted) and any(all(_says(reading, w) for w in wanted) for reading in readings)


def may_fit(words: str, said: str) -> bool:
    """Whether a sentence that has begun like this may come to fit: one of the words is there, or the beginning of one at its end."""
    wanted, readings = _taken_apart(words, said)
    return any(_says(reading, w) or len(reading[-1]) > 1 and w.startswith(reading[-1]) for reading in readings if reading for w in wanted)


_Box = tuple[float, float, float, float]  # left, top, right, bottom, as shares of the picture
_Spot = tuple[float, float]


def _place(picture: Image.Image, box: _Box, spots: list[_Box], *, only: bool = False) -> np.ndarray:
    """How a box looks, and what is right around it. A button there looks another way with the mouse on it: so what is at `spots` is left out.
    `only`: nothing but what is left out otherwise."""
    (by_x, by_y), (w, h) = _MARGIN, picture.size
    left, top, right, bottom = max(0, round((box[0] - by_x) * w)), max(0, round((box[1] - by_y) * h)), round((box[2] + by_x) * w), round((box[3] + by_y) * h)
    if only:  # cut out no more than that: this is asked for each button and each click
        left, top = max(left, math.floor(min(s[0] for s in spots) * w) - 1), max(top, math.floor(min(s[1] for s in spots) * h) - 1)
        right, bottom = min(right, math.ceil(max(s[2] for s in spots) * w) + 1), min(bottom, math.ceil(max(s[3] for s in spots) * h) + 1)
        if min(w, right) <= left or min(h, bottom) <= top:
            return np.zeros((1, 1, 3), np.int16)  # nowhere near the box
    looks = np.array(picture.crop((left, top, min(w, right), min(h, bottom))).convert("RGB"), np.int16)
    out = np.zeros(looks.shape[:2], bool)
    for x1, y1, x2, y2 in spots:
        out[max(0, round(y1 * h - top)):max(0, round(y2 * h - top)), max(0, round(x1 * w - left)):max(0, round(x2 * w - left))] = True
    out[max(0, round(box[1] * h) - top):max(0, round(box[3] * h) - top), max(0, round(box[0] * w) - left):max(0, round(box[2] * w) - left)] = False
    looks[out != only] = 0
    return looks


def _page(picture: Image.Image) -> np.ndarray:
    return np.asarray(picture.convert("L").resize((160, 90), Image.Resampling.BOX), int)


def _alike(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.mean(np.abs(a - b) > 16)) < _SAME_PAGE


def _covered(click: _Click, page: np.ndarray) -> bool:
    """Whether something else is now where `click` went, such as a message with a button of its own."""
    # shortcut: a label that changes in the button itself is missed, as one cell is 8 x 8 pixels. Keep the picture of it if that ever matters
    (by_x, by_y, share), (rows, cols) = _COVERED, page.shape
    col, row = int(click.cmd.args["x"] * cols / click.frame.width), int(click.cmd.args["y"] * rows / click.frame.height)
    around = np.s_[max(0, row - by_y):row + by_y + 1, max(0, col - by_x):col + by_x + 1]
    return float(np.mean(np.abs(page[around] - click.page[around]) > 16)) > share


def _differ(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(np.abs(a - b).max(axis=2) > _OTHER))


def _is_on(mouse: _Spot | None, click: _Click) -> bool:
    return mouse is not None and all(abs(a - b) <= by for a, b, by in zip(mouse, click.at, _MARGIN))


@dataclass(eq=False)
class _Click:
    """The one thing that an answer of the model did."""
    cmd: ActionCommand
    frame: ScreenFrame  # the picture that it answered to
    picture: Image.Image
    page: np.ndarray
    time: float
    mouse: _Spot | None  # where it was in the picture, None = not known

    @property
    def at(self) -> _Spot:
        return self.cmd.args["x"] / self.frame.width, self.cmd.args["y"] / self.frame.height


@dataclass(eq=False)
class _Look:
    """How the box looked when the model clicked, and so what is clicked when it looks like that again."""
    click: _Click
    place: np.ndarray  # of its picture, with the same left out as on the screen now
    known: bool = False  # whether the screen has been looked at since it was learned
    done: int = 0  # times since the model was last told


def _tells_apart(clicks: list[_Click]) -> bool:
    *before, last = clicks
    there = [max(abs(c.cmd.args[k] - last.cmd.args[k]) for k in ("x", "y")) <= _NEAR_PX for c in before]
    if True not in there or all(there[there.index(True):]):
        return False
    size = (last.frame.width, last.frame.height)
    beside = np.ones_like(last.page, bool)  # a button looks another way with the mouse on it
    for click in clicks:
        col, row = (int(click.cmd.args[k] * cells / of) for k, cells, of in zip(("x", "y"), last.page.shape[::-1], size))
        beside[max(0, row - _BLOCK - 1):row + _BLOCK + 2, max(0, col - _BLOCK - 1):col + _BLOCK + 2] = False
    tells = True
    for click, same in zip(before, there):
        other = sliding_window_view((np.abs(click.page - last.page) > 16) & beside, (_BLOCK, _BLOCK)).sum((2, 3))
        tells = tells & (other == 0 if same else other >= _TELLS)
    return bool(np.any(tells))


class Standing:
    """The orders of one task. `act` carries out a command; it is asked for one at a time. `can`: whether it knows such a command. `glance`: how
    the screen looks now, None = that cannot be told. `touched`: when something was last done to it (`time.monotonic`), inf = just now."""

    def __init__(self, act: Callable[[ActionCommand, ScreenFrame | None], Awaitable[ActionResult]], can: Callable[[ActionCommand], bool] = lambda _: True,
                 glance: Callable[[], Awaitable[Image.Image | None]] | None = None, touched: Callable[[], float] = lambda: 0.0) -> None:
        self._act, self._can, self._glance, self._touched = act, can, glance, touched
        self._clicks: deque[_Click] = deque(maxlen=8)
        self._habit: tuple[_Box, np.ndarray, str, tuple[int, int]] | None = None  # the page that it is for, the order, the size of the picture
        self._habit_at = 0.0
        self._on_page = True  # whether the page of the habit is there
        self._offers = 0
        self._looks: list[_Look] = []
        self._seen: deque[_Click] = deque(maxlen=2 * _MOST)  # all clicks since the habit was ordered, also those whose look has come again
        self._buttons: list[tuple[_Click, _Box, dict[bool, np.ndarray]]] = []  # what was clicked, where, how that looks with the mouse on it, and not
        self._mouse: _Spot | None = None  # None = not known
        self._looking: asyncio.Task[None] | None = None
        self._last_look = 0.0  # when something was last done for one
        self._sees_until = 0.0
        self.unknown_at = 0.0  # when what is in the box last took on a look that nothing has been clicked for yet (`time.time`)
        self._whens: dict[tuple[str, str], tuple[ActionCommand, ScreenFrame | None]] = {}
        self._repeated: dict[str, tuple[str, asyncio.Task[None]]] = {}
        self._at_work: set[asyncio.Task[None]] = set()
        self._done: list[str] = []
        self._obeyed: dict[str, float] = {}  # when the sentence began for which this command was last carried out
        self._just_fitted: set[tuple[str, str, float]] = set()
        self._held_until = 0.0
        self.acted = 0  # how often a `when` has done something

    @property
    def waits(self) -> bool:
        """Whether something is ordered for words."""
        return bool(self._whens)

    @property
    def untold(self) -> bool:
        """Whether something has been done, or has failed, that the model does not know of yet."""
        return bool(self._done)

    @property
    def has_habit(self) -> bool:
        return self._habit is not None

    @property
    def sees_to_it(self) -> bool:
        """Whether what is on the screen now is being answered by a habit, so that the model need not be asked about it."""
        return time.monotonic() < self._sees_until

    def did(self, cmd: ActionCommand, frame: ScreenFrame | None, *, alone: bool, on: ScreenFrame | None = None) -> None:
        """The model itself has done this, for what `frame` showed. `alone`: as the first thing of its answer. `on`: what its positions are for,
        also if there is no `frame` to learn from."""
        mouse = self._mouse
        self._moves_mouse(cmd, frame or on)
        if not alone and self._clicks:  # so what it did first was not all there was to do
            self._looks = [look for look in self._looks if look.click is not self._clicks[-1]]
        if not alone or cmd.verb != "click" or not {"x", "y"} <= cmd.args.keys() or not frame:
            self._clicks.clear()
            return
        with suppress(Exception):  # a broken picture
            picture = Image.open(io.BytesIO(frame.jpeg_bytes)).convert("RGB")
            self._clicks.append(_Click(replace(cmd, ordered=True), frame, picture, _page(picture), time.monotonic(), mouse))
            self._learn(self._clicks[-1])

    def comes_again(self, frame: ScreenFrame | None) -> bool:
        """Whether to offer a habit: the last click was where an earlier one was, with another place in between, on a page that has hardly
        changed else. And something on it looked the same at each click that went there, and another way at all others: so that tells which
        one to click. In 53 recorded games and everyday tasks this was offered where things had to be sorted or told apart, and never for a
        button that only comes up again and again."""
        if self._habit or self._offers >= _OFFERS or not self._clicks or not frame:
            return False
        with suppress(Exception):
            page = _page(Image.open(io.BytesIO(frame.jpeg_bytes)))
            lately = [c for c in self._clicks if time.monotonic() - c.time < _LATELY_S and _alike(c.page, page)]
            if lately and _tells_apart(lately):
                self._offers += 1
                return True
        return False

    def order(self, cmd: ActionCommand, frame: ScreenFrame | None) -> str | None:
        """Take an order. Returns why not. `frame`: the picture that its positions are for."""
        what = str(cmd.args.get("do", ""))
        if cmd.verb == "habit":
            return self._take_habit(cmd, frame)
        if what == "off":
            if cmd.verb == "every":
                self.stop_repeating()
            else:
                self._whens.clear()
            return None
        inner = parse_action_line(what)
        if inner is None:
            return f"`{what}` is no command"
        last = inner
        if cmd.verb == "when" and inner.verb == "every":  # when its time has come, that is ordered, or ended
            last = parse_action_line("noop" if inner.args["do"] == "off" else inner.args["do"])
        if last is None or last.verb != "noop" and not self._can(last):
            return f"`{last.raw if last else inner.args['do']}` cannot be ordered beforehand"
        if names_control(last):
            return "a name cannot be looked for then: use X Y"
        inner = replace(inner, ordered=True)
        if cmd.verb == "when":  # for the same words it takes the place of the one before, as if that had been corrected
            words = str(cmd.args["words"])
            self._whens = {key: do for key, do in self._whens.items() if key[0].casefold() != words.casefold()}
        if len(self._whens) + len(self._repeated) >= _MOST:
            return "too many at once: `when off` and `every off` end them"
        if cmd.verb == "when":
            self._whens[words, what] = inner, frame
        else:
            self.stop_repeating(what)
            self._repeated[what] = cmd.raw, asyncio.create_task(self._repeat(inner, frame, int(cmd.args["ms"]) / 1000.0))
        return None

    def _take_habit(self, cmd: ActionCommand, frame: ScreenFrame | None) -> str | None:
        if "x1" not in cmd.args:
            self._habit, self._looks = None, []
            return None
        picture = None
        with suppress(Exception):
            picture = Image.open(io.BytesIO(frame.jpeg_bytes)) if frame else None
        if not picture or not frame or not self._glance:
            return "this screen cannot be watched: look at it yourself"
        xs, ys = ([float(cmd.args[k]) / of for k in two] for two, of in ((("x1", "x2"), frame.width), (("y1", "y2"), frame.height)))
        box = min(xs), min(ys), max(xs), max(ys)
        if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            return "that is no box on the screen"
        page = _page(picture)
        if self._habit and self._habit[3] == picture.size and _alike(page, self._habit[1]):
            old = self._habit[0]
            wider = max(old[0] - box[0], old[1] - box[1], box[2] - old[2], box[3] - old[3])  # then it may have a label in it now
            if max(abs(a - b) for a, b in zip(box, old)) <= _SAME and wider <= _SAME_EDGE:
                return None  # ordered once more: what it has learnt stays
        self._habit, self._looks, self._habit_at, self._on_page = (box, page, cmd.raw, picture.size), [], time.monotonic(), True
        self._seen.clear()
        for click in list(self._clicks):
            self._learn(click)
        if not self._habit:
            return self._done.pop()
        if not self._looking or self._looking.done():
            self._looking = asyncio.create_task(self._look_out())
        return None

    async def another(self, frame: ScreenFrame | None) -> bool:
        """Whether a click chosen from `frame` would go to the next thing: a picture taken right after a click may still show the one before. Only
        for what the habit sees to by itself: something new that was still sliding in on the picture looks another way now as well."""
        now = await self._glance() if self._habit and frame and self._glance else None
        if not now or not self._habit or not frame:
            return False
        with suppress(Exception):  # a broken picture
            seen = Image.open(io.BytesIO(frame.jpeg_bytes))
            if seen.size == now.size == self._habit[3] and _alike(_page(seen), self._habit[1]):
                then = self._box(seen)
                return _differ(then, self._box(now)) > _SAME_LOOK and any(_differ(then, look.place) <= _SAME_LOOK for look in self._looks)
        return False

    def _learn(self, click: _Click) -> None:
        if not self._habit or click.picture.size != self._habit[3] or not _alike(click.page, self._habit[1]):
            return
        self._seen.append(click)
        ones = [(one, self._spot(one)) for one in (*(look.click for look in self._looks), click)]
        self._buttons = [(one, spot, light) for one, spot in ones if (light := self._light(one, spot))]
        for look in self._looks:
            look.place = self._box(look.click.picture)
        place = self._box(click.picture)
        same = [look for look in self._looks if _differ(look.place, place) <= _SAME_LOOK]
        if any(max(abs(look.click.cmd.args[k] - click.cmd.args[k]) for k in ("x", "y")) > _NEAR_PX for look in same):
            # So the box does not show what tells them apart, and to go on would put things where they do not belong
            self._done.append(f"`{self._habit[2]}` has ended: two things that looked the same in that box got different clicks from you. Click for each "
                              "one yourself, or order it again with a box around ALL that tells them apart, such as a label or a number beside it")
            self._habit, self._looks = None, []
            return
        self._looks = [*(look for look in self._looks if look not in same), _Look(click, place)][-_MOST:]

    def _box(self, picture: Image.Image) -> np.ndarray:
        assert self._habit
        return _place(picture, self._habit[0], [spot for _, spot, _ in self._buttons])

    def _spot(self, button: _Click) -> _Box:
        """Where `button` may look another way with the mouse on it: as far as half the way to the next one that is known."""
        (x, y), (by_x, by_y) = button.at, _MARGIN
        left, top, right, bottom = x - by_x, y - by_y, x + by_x, y + by_y
        for other in self._seen:
            dx, dy = other.at[0] - x, other.at[1] - y
            if max(abs(dx) * button.frame.width, abs(dy) * button.frame.height) <= _NEAR_PX:
                continue  # the same one
            if abs(dx) / by_x >= abs(dy) / by_y:
                left, right = (left, min(right, x + dx / 2)) if dx > 0 else (max(left, x + dx / 2), right)
            else:
                top, bottom = (top, min(bottom, y + dy / 2)) if dy > 0 else (max(top, y + dy / 2), bottom)
        return left, top, right, bottom

    def _light(self, button: _Click, spot: _Box) -> dict[bool, np.ndarray] | None:
        """How the place of `button` has looked with the mouse on it, and not on it. None = it has changed otherwise as well: a label is there."""
        # shortcut: a label that lies there is noticed once two clicks have shown another one in the same light. If that ever puts a thing where
        # it does not belong, leave nothing out: then a button that lights up costs about 3 more answers for 15 things
        assert self._habit
        light: dict[bool, np.ndarray] = {}
        for click in self._seen:
            there = _place(click.picture, self._habit[0], [spot], only=True)
            if _differ(light.setdefault(_is_on(click.mouse, button), there), there) > _SAME_LOOK:
                return None
        return light

    def _known(self, picture: Image.Image) -> _Look | None:
        """What the model has clicked when it looked like this."""
        assert self._habit
        here = self._box(picture)
        differ = [(_differ(look.place, here), i) for i, look in enumerate(self._looks)]
        if not differ or min(differ)[0] > _SAME_LOOK:
            return None
        for button, spot, light in self._buttons:  # in another light than the model has seen it in, there may be a label as well
            if _differ(light.get(_is_on(self._mouse, button), next(iter(light.values()))), _place(picture, self._habit[0], [spot], only=True)) > _SAME_LOOK:
                return None
        return self._looks[min(differ)[1]]

    async def _look_out(self) -> None:
        """Click as soon as a known look comes up, and again while it stays: nothing tells the next thing that looks the same from one that has
        not answered yet, and a person would press again as well."""
        # shortcut: it needs a page that stands still around it. With a film or a moving world behind it the model goes on by itself
        there, since, in_a_row = None, -math.inf, 0
        came = -math.inf  # when the box took on its look. A button that only fades or ripples makes no new thing of what is in it
        last, slowest, answered = None, 0.0, -math.inf
        new_since: float | None = None  # when the look came up that is there now and that nothing is known for
        while self._habit:
            began, wall = time.monotonic(), time.time()
            picture = await self._glance() if self._glance else None
            touched = max(self._touched(), self._habit_at)  # right after it was ordered the model clicks by itself
            if picture and self._habit and touched < began and picture.size == self._habit[3]:  # else it may be from before that
                back = not self._on_page
                self._on_page = on_page = _alike(page := _page(picture), self._habit[1])
                now = self._known(picture) if on_page else None
                if now and _covered(now.click, page):
                    now = None
                changed = last is None or last.size != picture.size or _differ(self._box(last), self._box(picture)) > _SAME_LOOK
                if changed:
                    came = began if last or back else -math.inf
                if changed and last is not None and touched > answered:
                    slowest, answered = max(slowest, began - touched), touched
                if not on_page or now:
                    new_since = None
                elif changed or new_since is None:
                    new_since = began
                elif began - new_since >= _STAYS_S:
                    self.unknown_at, new_since = wall, math.inf  # once is enough
                last = picture if on_page else None
                if now is not there and (changed or now):
                    there, since, in_a_row = now, came if now and now.known else -math.inf, 0
                for look in self._looks:
                    look.known = True
                if now and there:
                    self._sees_until = time.monotonic() + 3 * _LOOKS_S
                    if since > touched or began - touched >= (max(_STILL_THERE_S, _SLOWER * slowest) if slowest else 2 * _STILL_THERE_S):
                        in_a_row += 1
                        await self._do_again(there, in_vain=in_a_row > _IN_VAIN)
            await asyncio.sleep(_LOOKS_S)

    def _moves_mouse(self, cmd: ActionCommand, frame: ScreenFrame | None) -> None:
        if cmd.verb not in ("type", "press", "hotkey"):
            self._mouse = (cmd.args["x"] / frame.width, cmd.args["y"] / frame.height) if cmd.verb == "click" and "x" in cmd.args and frame else None

    async def _does(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        self._moves_mouse(cmd, frame)
        return await self._act(cmd, frame)

    async def _do_again(self, look: _Look, *, in_vain: bool) -> None:
        cmd, why = look.click.cmd, f"{_IN_VAIN} times in a row changed nothing there. Look why" if in_vain else ""
        if not why:
            self.acted += 1
            result = await self._does(cmd, look.click.frame)
            look.done, self._last_look = look.done + result.ok, time.time()
            why = "" if result.ok else str(result.error)
        if why:
            self._done.append(f"`{cmd.raw}` is no longer done by itself: {why}")
            self._looks = [other for other in self._looks if other is not look]

    async def _repeat(self, cmd: ActionCommand, frame: ScreenFrame | None, pause_s: float) -> None:
        due = time.monotonic()
        while (result := await self._does(cmd, frame)).ok:
            due = max(due + pause_s, time.monotonic())
            while (left := max(due, self._held_until) - time.monotonic()) > 0:
                await asyncio.sleep(min(left, 0.02))
        self._done.append(f"`every` has stopped: `{cmd.raw}` failed: {result.error}")
        self._repeated.pop(cmd.raw, None)

    def stop_repeating(self, only: str | None = None) -> None:
        for what in [only] if only else list(self._repeated):
            if repeated := self._repeated.pop(what, None):
                repeated[1].cancel()

    def heard(self, said: str, began: float, *, over: bool = True) -> None:
        """The computer has said this in a sentence that began then. What was ordered for it is done now, once for a sentence even if several
        orders for the same command fit: the second press of a button may undo the first.

        While the sentence goes on (not `over`), it must have been heard twice: the last word may be cut off, and then it is taken for another
        one. Until that is clear, `every` waits: who is being spoken to does not go on as if nothing was said.
        """
        open_ = [key for key in self._whens if self._obeyed.get(key[1]) != began]
        fitting = {key for key in open_ if fits(key[0], said)}
        sure = fitting if over else {key for key in fitting if (*key, began) in self._just_fitted}
        self._just_fitted = {(*key, began) for key in fitting}
        self._held_until = time.monotonic() + _HELD_S if not over and any(may_fit(words, said) for words, _what in open_) else 0.0
        if ordered := list({key[1]: do for key, do in self._whens.items() if key in sure}.values()):
            self._obeyed.update(dict.fromkeys((what for _, what in sure), began))
            self._held_until = 0.0
            ended = [raw for raw, _task in self._repeated.values()]
            self.stop_repeating()
            self.acted += 1
            task = asyncio.create_task(self._carry_out(ordered, ended, said, began))
            self._at_work.add(task)
            task.add_done_callback(self._at_work.discard)

    async def _carry_out(self, ordered: list[tuple[ActionCommand, ScreenFrame | None]], ended: list[str], said: str, began: float) -> None:
        for cmd, frame in ordered:
            if cmd.verb == "every":
                why = self.order(cmd, frame)
                result = ActionResult(command=cmd, ok=why is None, error=why)
            else:
                result = await self._does(cmd, frame)
            self._done.append(f'for "{said}" ({format_ts(began)}) `{cmd.raw}` has ALREADY been done, so do not do it again' if result.ok else
                              f'for "{said}" ({format_ts(began)}) `{cmd.raw}` FAILED: {result.error}')
        self._done += [f"that has ended `{raw}`: if it is needed again, as in the next round, order it again NOW, before that begins" for raw in ended]

    def note(self) -> str:
        """For the model: what has been done since it was last told, and what is ordered."""
        done, self._done = self._done, []
        lines = [f"- {line}" for line in done]
        if self._habit:
            known = ", ".join(f"`{look.click.cmd.raw}`" for look in self._looks)
            again = ", ".join(f"`{look.click.cmd.raw}` {look.done} x" for look in self._looks if look.done)
            # Once the row is over, a click for something else would be learnt as the answer to what is there
            lines.append(f"- {self._habit[2]}: when the thing there looks as it did when you clicked, that is clicked again by itself" + (
                f", up to now {known}" if known else "") + (". Only a new look needs your click. `habit off` before you click for something else" if self._on_page else
                ", but NOT on this page, which is another one: order it again here if there are things to sort") + (
                f". ALREADY done since your last answer: {again}, last at {format_ts(self._last_look)[11:]}" if again else ""))
            for look in self._looks:
                look.done = 0
        lines += [f'- still ordered: when "{words}" {what}' for words, what in self._whens]
        lines += [f"- still repeated: {raw}" for raw, _task in self._repeated.values()]
        return "Your standing orders:\n" + "\n".join(lines) + "\n" if lines else ""

    def stop(self) -> None:
        """The task is over. The next one has nothing to do with what was ordered, heard or done in it."""
        self._whens.clear()
        self._clicks.clear()
        self._habit, self._looks, self._offers, self._sees_until = None, [], 0, 0.0
        if self._looking:
            self._looking.cancel()
        self._done.clear()
        self._obeyed.clear()
        self._just_fitted.clear()
        self._held_until = 0.0
        self.stop_repeating()
        for task in self._at_work:
            task.cancel()

