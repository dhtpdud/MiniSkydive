"""What the user's computer plays, for the tasks that run: the words, when each sentence began, and the screen around that moment.

The app sends it on a connection of its own (`windows/played_sound.py`), so nothing of it can be taken for the user, who speaks
into the microphone and is heard by the app session. What plays on the AI's own screen comes from the worker there
(`agent_screen/worker.py`) and is read by the helper at work in it (`agent/team.py`).
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, AsyncIterator, Callable

import numpy as np
from PIL import Image
from starlette.websockets import WebSocket

from ..audio.asr import make_asr
from ..audio.vad import make_vad
from ..config import VADConfig
from ..types import ScreenFrame, format_ts
from .skydive_session import MEDIA_HEADER

if TYPE_CHECKING:
    from ..agent.runtime import SkyDiveRuntime
    from ..audio.asr import FastASR
    from .skydive_session import SkydiveAppSession

PICTURE, SOUND = 1, 2  # as on the connection of the app session
_RATE = 16000
_WINDOW = 1024  # bytes: as much as the voice detection looks at at once, so that it never has a rest waiting
_WINDOW_S = _WINDOW / 2 / _RATE
_LONGEST_S = 10.0  # a film or a song may go on without a pause: then it is read in parts
_KEPT_S = 30.0
_CHANGED = 0.01  # share of the screen that makes it another picture. A clock, a caret or a small counter changes less
_SPOKEN_S = 0.5  # so long after the first word it is shown who speaks: a name or a small face that comes up, or a frame around it
_STILL_S = 0.25  # what was on the screen for less is a step of an animation, and nobody means that
_SO_FAR_MS, _MORE_MS = 450, 150  # what has been said of a sentence is read for the first time after so long, and then again
_FED_S = 1.0  # without any sound for so long, such as after headphones were pulled out, nobody is speaking any more
_NEAR = 2  # so many pictures before and after the one that is meant: "the one before that"


class PlayedSpeech:
    """Cuts what is played into sentences, and keeps what was on the screen meanwhile."""

    def __init__(self, cfg: VADConfig) -> None:
        self._vad = make_vad(replace(
            cfg, sample_rate=_RATE, streaming_partial=True, partial_min_ms=_SO_FAR_MS, partial_interval_ms=_MORE_MS))
        self._noticed_s = math.ceil(cfg.start_ms / 1000 / _WINDOW_S) * _WINDOW_S  # so long speech goes on before it counts as such
        self._rest = bytearray()
        self._began = 0.0
        self._fed_at = 0.0
        self._so_far: bytes | None = None  # the sound of a sentence that goes on, if there is more of it
        self._early: asyncio.Task[None] | None = None
        self._pictures: deque[ScreenFrame] = deque()
        self._same: deque[ScreenFrame] = deque()  # the same pictures, with little in them that has changed since
        self._small: np.ndarray | None = None  # the last of `_pictures`

    @property
    def goes_on(self) -> bool:
        """Whether somebody is speaking just now."""
        return self._vad.in_speech and time.monotonic() - self._fed_at < _FED_S

    def reset(self) -> None:
        self._vad.reset()
        self._rest.clear()
        self._pictures.clear()
        self._same.clear()

    def see(self, at: float, jpeg: bytes, bounds: tuple[int, int, int, int] | None = None) -> ScreenFrame | None:
        """The screen, or the monitor with these bounds, looks like this from `at` on. Returns the picture if it is clearly another one."""
        with Image.open(io.BytesIO(jpeg)) as image:
            picture = ScreenFrame(jpeg, *image.size, ts=at, bounds=bounds)
            small = np.asarray(image.convert("L").resize((64, 36)), np.int16)
        last = self._pictures[-1] if self._pictures else None
        if last and last.bounds == bounds and np.mean(np.abs(small - self._small) >= 14) < _CHANGED:
            self._same.append(picture)
        else:
            self._small = small
            self._pictures.append(picture)
        for kept in (self._pictures, self._same):
            while len(kept) > 1 and kept[1].ts < picture.ts - _KEPT_S:
                kept.popleft()
        return picture if self._pictures[-1] is picture else None

    def hear(self, at: float, pcm: bytes) -> list[tuple[float, bytes]]:
        """This was played from `at` on. Returns the sentences that are over now: when each began, and its sound."""
        self._so_far, self._fed_at = None, time.monotonic()
        self._rest += pcm
        end = at + len(pcm) / 2 / _RATE
        over = []
        while len(self._rest) >= _WINDOW:
            window = bytes(self._rest[:_WINDOW])
            del self._rest[:_WINDOW]
            now = end - len(self._rest) / 2 / _RATE
            events = self._vad.feed(window)
            if any(ev.kind == "speech_start" for ev in events):
                self._began = now - self._noticed_s
            if self._vad.in_speech and now - self._began > _LONGEST_S:
                events += self._vad.flush()
            over += [(self._began, ev.pcm) for ev in events if ev.kind == "speech_end"]
            self._so_far = next((ev.pcm for ev in reversed(events) if ev.kind == "speech_partial"), None if over else self._so_far)
        return over

    def read_early(self, words: Words, tell: Callable[[str, float], None]) -> None:
        """Let `tell` know what has been said of the sentence that goes on. What comes while that is being recognized is left out."""
        async def read(began: float, sound: bytes) -> None:
            with contextlib.suppress(Exception):  # the whole sentence is read later, and that says what is wrong
                if said := await words.read(sound):
                    tell(said, began)

        if self._so_far and (self._early is None or self._early.done()):
            self._early = asyncio.create_task(read(self._began, self._so_far))

    def around(self, moment: float) -> list[ScreenFrame]:
        """What was on the screen when somebody began to speak at that moment, with the pictures before and after it, oldest first."""
        shown = list(self._pictures)
        then = sum(picture.ts <= moment for picture in shown) - 1  # -1: the first one came later
        still = [i for i, picture in enumerate(shown) if i == len(shown) - 1 or shown[i + 1].ts - picture.ts >= _STILL_S]
        if then >= 0:
            until = min(moment + _SPOKEN_S, shown[then + 1].ts if then + 1 < len(shown) else math.inf)
            if same := [picture for picture in self._same if shown[then].ts < picture.ts < until]:
                shown[then] = replace(same[-1], ts=min(same[-1].ts, moment))
        near = [*[i for i in still if i < then][-_NEAR:], *([then] if then >= 0 else []), *[i for i in still if i > then][:_NEAR]]
        return [shown[i] for i in near]


class Words:
    """Recognizes what is played, which may be in any language, unlike what the user says.

    Left free, the recognizer takes a short Korean word for Chinese; held to Korean, it writes "That one!" as Korean syllables as soon
    as there is music behind it. So where the two differ, whoever reads it gets both.
    """

    def __init__(self, runtime: SkyDiveRuntime) -> None:
        self._runtime = runtime
        self._free, self._cfg = None, None
        self._loading: asyncio.Task[None] | None = None

    def _ears(self) -> list[FastASR]:
        cfg = self._runtime.cfg.asr
        if not cfg.language:
            return [self._runtime.asr]
        if self._cfg != (free := replace(cfg, language="")):  # the first time, or the settings have changed
            self._free, self._cfg = make_asr(free), free
        return [self._free, self._runtime.asr]

    def get_ready(self) -> None:
        """Load what is needed while the first sentence is still spoken: that takes a second, and a quarter of a GB for good."""
        if self._loading is None and hasattr(ear := self._ears()[0], "prewarm"):
            self._loading = asyncio.create_task(ear.prewarm())
            self._loading.add_done_callback(lambda done: done.cancelled() or done.exception())  # `read` meets it again and tells

    async def read(self, pcm: bytes) -> str:
        heard = await asyncio.gather(*(ear.transcribe(pcm, _RATE) for ear in self._ears()))
        readings = {"".join(filter(str.isalnum, said)).casefold(): said for ev in reversed(heard) if (said := ev.text.strip())}
        readings.pop("", None)  # music is often heard as a lone full stop
        return " / ".join(reversed(readings.values()))


async def sentences(speech: PlayedSpeech, words: Words, at: float, pcm: bytes,
                    overhears: Callable[[str, float], None] | None = None) -> AsyncIterator[tuple[str, float, list[ScreenFrame]]]:
    """This was played from `at` on. What was said in the sentences that are over now, when each began, and the screen around then.
    `overhears` is told of a sentence already while it goes on."""
    over = speech.hear(at, pcm)
    if overhears:
        speech.read_early(words, overhears)
    for began, sound in over:
        started = time.perf_counter()
        try:
            said = await words.read(sound)
        except Exception as exc:
            print(f"[PLAYED] Not recognized: {exc}", flush=True)
            continue
        if said:
            pictures = speech.around(began)
            took = (time.perf_counter() - started) * 1000
            print(f"[PLAYED] {format_ts(began)} {took:.0f}ms -> {len(said)} characters, {len(pictures)} pictures", flush=True)
            yield said, began, pictures
    if speech.goes_on:
        words.get_ready()


async def serve(ws: WebSocket, session: SkydiveAppSession) -> None:
    """Ask the app for what it plays as long as a task runs, and let that task read it."""
    speech = await asyncio.to_thread(PlayedSpeech, session.runtime.cfg.vad)
    words = Words(session.runtime)
    bounds: tuple[int, int, int, int] | None = None

    async def ask() -> None:
        asked = False
        while True:
            if asked != (wanted := session.live_on and session.crew.reads_played):  # muted, it hears nothing at all
                asked = wanted
                speech.reset()
                await ws.send_text(json.dumps({"listen": asked}))
            await asyncio.sleep(0.1)

    session.crew.speaks = lambda: speech.goes_on
    asking = asyncio.create_task(ask())
    try:
        while (msg := await ws.receive())["type"] != "websocket.disconnect":
            if text := msg.get("text"):  # the monitor of the pictures from now on
                bounds = tuple(json.loads(text)["bounds"])
                continue
            raw = msg.get("bytes") or b""
            if len(raw) < MEDIA_HEADER.size:
                continue
            kind, at, _seq = MEDIA_HEADER.unpack_from(raw)
            payload = raw[MEDIA_HEADER.size:]
            if not math.isfinite(at):
                continue
            if kind == PICTURE:
                speech.see(at, payload, bounds)
            elif kind == SOUND and len(payload) % 2 == 0:
                async for said, began, pictures in sentences(speech, words, at, payload, session.crew.overhears):
                    await session.crew.hear_played(said, began, pictures)
    finally:
        speech.reset()
        asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)
