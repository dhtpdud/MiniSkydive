"""Lets the Android app use the Claude Code that is installed in Termux on the same phone.

An app may not start another app's programs, so this runs in Termux: the desktop app's transport for `claude-code://local`
behind a small server that only this phone can reach. setup.sh installs it, with that transport as skydive_agent/llm/claude_code.py.
"""
import asyncio
import hmac
import json
import os
import re
import sys
import traceback
from contextlib import aclosing, suppress
from pathlib import Path
from types import ModuleType

import httpx

PORT = 47113  # also in AgentSettings.kt
HEADER = "\n\n## Saved notes\n"  # as in skydive_agent/context/saved_notes.py, which needs more of the app than there is here
_MAX_BODY = 2**26
_32_BIT = sys.maxsize < 2**32
_SIGNED_OUT = Path(__file__).parent / "signed-out"  # has setup.sh ask for the sign-in again, as `claude auth status` still says that all is well

_notes = ModuleType("skydive_agent.context.saved_notes")
_notes.HEADER = HEADER
sys.modules.setdefault(_notes.__name__, _notes)

from skydive_agent.llm.claude_code import ClaudeCodeTransport  # noqa: E402


def _with_known_model(body: bytes) -> bytes:
    """Claude refuses newer models to the old Claude Code of a 32-bit device. It gets the newest of the same kind that it knows."""
    def known(m: re.Match[bytes]) -> bytes:
        return m[1] + (m[2] if m[2] in (b"sonnet", b"haiku") else b"opus") + b'"'
    return re.sub(rb'("model": ?")claude-([a-z]+)-[^"]*"', known, body, count=1) if _32_BIT else body


async def _answer(writer: asyncio.StreamWriter, transport: ClaudeCodeTransport, method: str, path: str, body: bytes, allowed: bool) -> None:
    if allowed:
        url = "claude-code://local" + path.partition("?")[0].removeprefix("/v1")
        try:
            reply = await transport.handle_async_request(httpx.Request(method, url, content=_with_known_model(body)))
        except (httpx.TransportError, OSError) as e:
            reply = httpx.Response(502, text=str(e))
        if reply.status_code == 500 and re.search(r"API Error: 401|claude auth login|OAuth token", reply.text):
            _SIGNED_OUT.touch()
            reply = httpx.Response(401, text=reply.text)
        elif reply.status_code == 500 and _32_BIT and "newer is required" in reply.text:  # `claude update`, as it says, would not help there
            reply = httpx.Response(426, text=reply.text)
    else:
        reply = httpx.Response(401, text="Wrong key: set up Termux again from the app's settings")
    kind = reply.headers.get("content-type", "text/event-stream")
    writer.write(f"HTTP/1.1 {reply.status_code} -\r\nContent-Type: {kind}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".encode())
    async with aclosing(reply.stream) as parts:
        try:
            async for part in parts:
                await _chunk(writer, part)
        except httpx.TransportError as e:  # the app must not carry out a reply that was cut short
            await _chunk(writer, b"data: " + json.dumps({"type": "error", "error": {"message": str(e)}}).encode() + b"\n\n")
    writer.write(b"0\r\n\r\n")
    await writer.drain()


async def _chunk(writer: asyncio.StreamWriter, part: bytes) -> None:
    if part:  # an empty one would end the reply
        writer.write(b"%x\r\n%s\r\n" % (len(part), part))
        await writer.drain()


async def serve(transport: ClaudeCodeTransport, key: str, port: int = PORT) -> asyncio.Server:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            first, *lines = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            method, path, _ = first.split(" ")
            headers = {name.lower(): value.strip() for name, _, value in (line.partition(":") for line in lines)}
            size = int(headers.get("content-length", 0))
            if not 0 <= size <= _MAX_BODY:
                return
            body = await reader.readexactly(size)
            allowed = hmac.compare_digest(headers.get("x-api-key", "").encode("latin-1"), key.encode())
            answer = asyncio.create_task(_answer(writer, transport, method, path, body, allowed))
            # The app hangs up when the user stops the task. Otherwise Claude would go on thinking, and using up the plan.
            gone = asyncio.create_task(reader.read(1))
            try:
                await asyncio.wait({answer, gone}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                gone.cancel()
                answer.cancel()
                *_, problem = await asyncio.gather(gone, answer, return_exceptions=True)
                if isinstance(problem, Exception) and not isinstance(problem, OSError):
                    traceback.print_exception(problem)  # goes to the log; the app sees a reply without an end
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass  # no HTTP, or it hung up
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    return await asyncio.start_server(handle, "127.0.0.1", port)


async def main() -> None:
    os.environ["CC_SKIP_UPDATE_CHECK"] = "1"  # else the `claude` of Termux may download 240 MB in the middle of a request
    try:
        server = await serve(ClaudeCodeTransport(), (Path(__file__).parent / "key").read_text().strip())
    except OSError:  # every new Termux window starts this, and one is enough
        return
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
