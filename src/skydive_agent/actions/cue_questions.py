"""The way from `cues.py`, which plays in a process of its own, to the model that knows what the pictures show, and back.

The brain opens an address on this PC for as long as the command runs. Who plays gets that address and not the model's key.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import secrets
import socket
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import numpy as np
from PIL import Image

from .cues import MAX_QUESTIONS, NOBODY_KNOWS

_WIDEST = 1280  # pixels of a picture
_LONGEST = 8 << 20  # bytes of a question
_PATIENCE_S = 15.0
_AT_ONCE = 3  # questions
_SYSTEM = (
    "You are the eyes of a program that plays a game. The program presses a key for each thing that happens, and asks you which one it is. "
    "Reply with that key alone and nothing else."
)
# Asked what is about to happen, Sonnet 5.6 thought first 11 times of 12 and took 2.0 s; asked what fits, once, and 0.9 s
_EARLY = "The picture is from just before one of these. Which one fits it best? The key alone."
_AFTER = (
    "These pictures follow each other within about half a second. Right after the second one, one of these things happened. Which one? "
    "What was already going on before that is not meant, even if it still shows. The key alone."
)


def _messages(keys: list[tuple[str, str]], pictures: list[str]) -> list[dict[str, Any]]:
    shown = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}} for picture in pictures]
    asked = "\n".join(f"{key}: {what}" for key, what in keys) + "\n\n" + (_EARLY if len(pictures) == 1 else _AFTER)
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": [*shown, {"type": "text", "text": asked}]}]


def key_in(said: str, keys: list[str], *, over: bool) -> str | None:
    """The key that a model named. Before it is over: None as long as it could become another one."""
    said = said.strip().strip("`\"'*.:").lower()
    if said in keys and (over or not any(key != said and key.startswith(said) for key in keys)):
        return said
    if not over:
        return None
    return next((key for key in keys if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", said)), NOBODY_KNOWS)


class Questions:
    """`async with Questions(llm, keys) as address`: answers what is asked there."""

    def __init__(self, llm: Any, keys: list[tuple[str, str]]) -> None:
        self._llm, self._keys = llm, keys
        self._token = secrets.token_hex(16)
        self._left = MAX_QUESTIONS

    async def __aenter__(self) -> str:
        with suppress(Exception):  # the first question will say what is wrong
            await self._llm.get_ready(_messages(self._keys, []), spares=_AT_ONCE)
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, limit=_LONGEST)
        return f"{self._server.sockets[0].getsockname()[1]}:{self._token}"

    async def __aexit__(self, *_: object) -> None:
        self._server.close()
        with suppress(Exception):
            await self._llm.get_ready(_messages(self._keys, []), spares=0)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            asked = json.loads(await asyncio.wait_for(reader.readline(), 5.0))
            if not secrets.compare_digest(str(asked["token"]), self._token) or self._left <= 0:
                return
            self._left -= 1
            try:
                answer = {"key": await asyncio.wait_for(self._answer([str(p) for p in asked["pictures"]][:3], asked["keys"]), _PATIENCE_S)}
            except Exception as exc:
                answer = {"key": NOBODY_KNOWS, "error": str(exc) or type(exc).__name__}
            writer.write(json.dumps(answer).encode() + b"\n")
            await writer.drain()
        except (OSError, ValueError, KeyError, TypeError, TimeoutError):
            pass  # not from us, or who played is gone
        finally:
            writer.close()

    async def _answer(self, pictures: list[str], of: list[str]) -> str:
        meant = [(key, what) for key, what in self._keys if key in of]
        said, keys = "", [key for key, _ in meant]
        async for part in self._llm.stream_fast_action(_messages(meant, pictures)):
            said += part
            if (key := key_in(said, keys, over=False)) is not None:
                return key
        return key_in(said, keys, over=True) or NOBODY_KNOWS


class Asker:
    """The side of who plays. Called with one picture from before a moment or three from around it (BGR), and the keys that it can be.

    It returns what tells the answer once it is there.
    """

    def __init__(self, address: str) -> None:
        port, _, self._token = address.partition(":")
        self._port = int(port)
        self.error = ""  # what the last question failed with

    def __call__(self, pictures: list[np.ndarray], keys: list[str]) -> Callable[[], str | None]:
        answer: list[str] = []
        threading.Thread(target=lambda: answer.append(self._ask(pictures, keys)), daemon=True).start()
        return lambda: answer[0] if answer else None

    def _ask(self, pictures: list[np.ndarray], keys: list[str]) -> str:
        try:
            line = json.dumps({"token": self._token, "keys": keys, "pictures": [_jpeg(picture) for picture in pictures]}).encode() + b"\n"
            with socket.create_connection(("127.0.0.1", self._port), timeout=_PATIENCE_S + 1) as brain:
                brain.sendall(line)
                with brain.makefile("rb") as reply:
                    said = json.loads(reply.readline())
            self.error = said.get("error", "")
            return said["key"]
        except (OSError, ValueError, KeyError) as exc:
            self.error = self.error or f"the model could not be asked: {type(exc).__name__}"
            return NOBODY_KNOWS


def _jpeg(picture: np.ndarray) -> str:
    image, packed = Image.fromarray(picture[..., ::-1]), io.BytesIO()
    image.thumbnail((_WIDEST, _WIDEST))
    image.save(packed, "JPEG", quality=80)
    return base64.b64encode(packed.getvalue()).decode()
