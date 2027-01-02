"""Asks the model about the screen as it is, also if that becomes another one while the model is at work.

An answer takes a second or two. What comes up meanwhile is not in it, and if it only waits for just that, the time is lost. So the
model is asked once more about the new screen in the meantime. Its first answer still counts if it does something, unless it had
hardly been asked for when the new thing came up, or comes so late that the newer one is nearly there.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from ..types import ScreenFrame

NEARLY_S = 0.2  # for so long nothing new has come up: worth asking about, though more may still come
_EARLY = 2  # times that are asked again before the screen is at rest. Pages that build up in more steps than that are waited for
_YOUNG_S = 0.7  # a request that has run for less is given up for a newer one: that costs no more than this
_STALE_S = 0.9  # so long after the newer thing has come up, an answer about the old screen no longer fits, and the other one is nearly there:
_SOON_S = 0.5  # it is waited for so long
_LOOK_S = 0.05
_GRID = 160, 90  # a screen of 1280 x 720 has 8 x 8 pixels in each of these cells
_CLEARLY = 12  # of 255
_LEAST = 6  # cells: a word, or the sign on a button
_QUIET_S = 1.5  # where something has moved within this time, it goes on: a spinner, a clock, a film
_SCENE = 0.1  # of the cells at once: another page. What comes up on it is new again after the next time, and not the rest of that change
_BUILT_S = 0.3
_TAIL = 0.15  # less than this share of what has just come up belongs to that: it glides to its place, or glitters


def _cells(jpeg: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg)) as image:
        image.draft("L", (2 * _GRID[0], 2 * _GRID[1]))
        return np.asarray(image.convert("L").resize(_GRID, Image.Resampling.BOX), np.int16)


class News:
    """Tells what is new on a screen from what moves there all the time. A new word counts, however small it is."""

    def __init__(self) -> None:
        self._now: np.ndarray | None = None
        self._moved = np.full(_GRID[::-1], -np.inf)  # when each cell last changed
        self._came = np.full(_GRID[::-1], -np.inf)  # and when that was something new, and not only a bar that has crept on
        self._scene = -np.inf  # when another page came up
        self._of_scene = np.zeros(_GRID[::-1], bool)  # the cells that have changed only with that
        self._lately: list[tuple[float, int]] = []  # how many cells were new, and when

    def see(self, at: float, jpeg: bytes) -> bool:
        """The screen looks like this from `at` on. Whether something new has come up with that."""
        now = _cells(jpeg)
        if self._now is None:
            self._now, self._came[:] = now, at
            return True
        moved = np.abs(now - self._now) >= _CLEARLY
        fresh = moved & (at - self._moved > np.where(self._of_scene, _BUILT_S, _QUIET_S))
        new, scene = int(np.count_nonzero(fresh)), _SCENE * now.size
        self._now, self._moved[moved] = now, at
        self._scene = at if new >= scene else self._scene
        self._of_scene[moved] = at - self._scene < _BUILT_S
        self._lately = [(then, n) for then, n in self._lately if at - then <= (_QUIET_S if n < scene else _BUILT_S)] + [(at, new)]
        if new < max(_LEAST, _TAIL * max(n for _, n in self._lately)):
            return False
        self._came[fresh] = at
        return True

    def differs(self, jpeg: bytes, since: float = -np.inf) -> bool:
        """Whether something new has come up after `since`, and a picture of the screen from then shows something else there than there is now."""
        return self._now is not None and np.count_nonzero((self._came > since) & (np.abs(_cells(jpeg) - self._now) >= _CLEARLY)) >= _LEAST


@dataclass
class Look:
    """What the model is asked about."""
    picture: ScreenFrame | None
    messages: list[dict[str, Any]]
    asked_at: float
    acted: int  # how often a standing order had acted by then


class Asked:
    """One request. Its answer is kept until it is wanted."""

    def __init__(self, ask: Callable[[list[dict[str, Any]]], AsyncIterator[str]], look: Look) -> None:
        self.look, self.began = look, time.monotonic()
        self.repeated = 0  # so many answers before it only waited
        self._parts: list[str] = []
        self._over, self._error = False, None
        self._news = asyncio.Event()
        self._reading = asyncio.create_task(self._read(ask(look.messages)))

    async def _read(self, answer: AsyncIterator[str]) -> None:
        try:
            async for part in answer:
                self._parts.append(part)
                self._news.set()
        except Exception as exc:
            self._error = exc
        self._over = True
        self._news.set()

    @property
    def only_waits(self) -> bool | None:
        """Whether it does nothing but `wait`. None = that cannot be told yet."""
        text = "".join(self._parts)
        lines = [line.strip().lower() for line in text.splitlines()]
        last = None if self._over or text.endswith("\n") or not lines else lines.pop()
        if any(line and not line.startswith("#") and line.split()[0] != "wait" for line in lines):
            return False
        if last and not last.startswith("#") and not "wait".startswith(last[:4]):
            return False
        return True if self._over else None

    @property
    def failed(self) -> bool:
        """Whether nothing has come of it."""
        return self._error is not None and not self._parts

    async def news(self, wait_s: float) -> None:
        self._news.clear()
        if not self._over:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._news.wait(), wait_s)

    async def parts(self) -> AsyncIterator[str]:
        """The answer, as it comes."""
        told = 0
        try:
            while True:
                while told < len(self._parts):
                    told += 1
                    yield self._parts[told - 1]
                if self._over:
                    break
                await self.news(60.0)
            if self._error:
                raise self._error
        finally:
            await self.drop()

    async def drop(self) -> None:
        self._reading.cancel()
        await asyncio.gather(self._reading, return_exceptions=True)


async def newest(
    ask: Callable[[list[dict[str, Any]]], AsyncIterator[str]], look: Look, *, turned: Callable[[Look, bool], float | None],
    at_rest: Callable[[], bool], again: Callable[[], Awaitable[Look]], may_repeat: Callable[[], int], heard: Callable[[], bool],
    stopped: Callable[[], bool],
) -> Asked:
    """The request whose answer counts.

    `turned`: for how long the screen has been another one than it was in a look, None = it still is the same. Its second argument is whether
    the screen has just come to rest: then a number that came up before that look and has counted on since is another one too.
    `at_rest`: nothing that is asked before counts once the screen has turned.
    `may_repeat`: how often, as of now, to ask once more in all after that, as long as the answers only wait.
    `heard`: whether something has been said that the request does not tell of. The next step does, so nobody waits any longer then.
    """
    asked = [Asked(ask, look)]

    async def once_more(*, instead: bool) -> None:
        with contextlib.suppress(Exception):  # no picture to be had: what has been asked is as good as ever
            asked.append(Asked(ask, await again()))
            if instead:
                await asked.pop(0).drop()

    try:
        early, rest = _EARLY, at_rest()
        while not rest and not stopped():
            await asyncio.sleep(_LOOK_S)
            rest = at_rest()
            since = turned(asked[0].look, rest)
            if since is not None and (rest or early and since >= NEARLY_S):
                early -= 1
                await once_more(instead=True)
        patient_until, young, repeated = None, True, 0.0
        spare: Asked | None = None  # the last whole answer, which waits, for if no newer one comes
        while not stopped() and (waits := asked[0].only_waits) is not False and not (waits and heard()):
            if len(asked) > 1 and (waits or asked[1].only_waits is False):  # or the newer one was quicker
                asked[1].repeated = asked[0].repeated + 1
                last = asked.pop(0)
                spare = last if waits and not last.failed else spare
                await last.drop()
                continue
            since = turned(asked[-1].look, False) if len(asked) == 1 and not heard() and may_repeat() > repeated else None
            if since is not None and since >= NEARLY_S:
                instead = young and time.monotonic() - asked[0].began < _YOUNG_S
                young = young and not instead
                await once_more(instead=instead)
                repeated += not instead if instead or len(asked) > 1 else math.inf  # inf: there is no picture to be had
                continue
            if waits:
                patient_until = patient_until or time.monotonic() + NEARLY_S
                if since is None or time.monotonic() >= patient_until:
                    break
                await asyncio.sleep(_LOOK_S)
            else:
                await asked[0].news(_LOOK_S)
        if len(asked) > 1 and time.monotonic() - asked[1].began >= _STALE_S:
            until = time.monotonic() + _SOON_S
            while asked[1].only_waits is None and time.monotonic() < until and not stopped():
                await asked[1].news(_LOOK_S)
            if asked[1].only_waits is False:
                await asked.pop(0).drop()
        one = asked.pop(0)
        return spare if spare and one.failed else one
    finally:
        for left in asked:
            await left.drop()
