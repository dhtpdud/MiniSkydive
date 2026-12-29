"""The hidden browser with a real Chrome or Edge, on pages of its own. Shows no window and touches no profile."""
import asyncio
import http.server
import sys
import threading

import pytest

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent_screen.browser import BrowserError, HiddenBrowser, SiteRefused, find_browser

_PAGE = """<!doctype html><meta charset=utf-8><title>{path}</title>
<body style="margin:0;height:3000px"><input id=i autofocus style="position:absolute;left:0;top:0;width:400px;height:60px">
<a href="/two" target=_blank style="position:absolute;left:0;top:100px;width:400px;height:60px">new</a>
<button style="position:absolute;left:0;top:200px;width:400px;height:60px" onclick="i.value = confirm('Really?')">ask</button>
<a href="/file.bin" style="position:absolute;left:0;top:300px;width:400px;height:60px">get</a>"""


class _Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        refused, file = self.path == "/no", self.path == "/file.bin"
        self.send_response(403 if refused else 200)
        self.send_header("Content-Type", "application/octet-stream" if file else "text/html")
        self.end_headers()
        self.wfile.write(b"data" if file else _PAGE.format(path=self.path).encode())

    def log_message(self, *_args):
        pass


@pytest.fixture
def site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.real_browser
@pytest.mark.skipif(sys.platform != "win32", reason="Windows only so far")
def test_helpers_use_pages_side_by_side(site, tmp_path):
    try:
        find_browser()
    except BrowserError:
        pytest.skip("neither Chrome nor Edge is installed")
    web = HiddenBrowser()

    async def do(agent, script):
        frame, _ = await web.look(agent, 1280, 60)
        return [await web.act(agent, cmd, frame, "pixel") for cmd in map(parse_action_line, script.splitlines())]

    async def value(agent):
        space = web._spaces[agent]
        return await web._value(list(space.tabs)[-1], "document.getElementById('i').value")

    async def one(agent, words):
        (tmp_path / agent).mkdir()
        await web.open(agent, site + "/" + agent, tmp_path / agent)
        await do(agent, f'click 50 30\ntype "{words}"')
        await asyncio.sleep(0.2)
        return await value(agent), (await web.look(agent, 1280, 60))[1]

    async def run():
        assert not web.running
        typed = await asyncio.gather(one("a", "가나다"), one("b", "second"))
        assert typed == [("가나다", site + "/a"), ("second", site + "/b")]  # each in its own page, at the same time

        notes = await do("a", "click 50 230")
        assert "Really?" in str(notes) and await value("a") == "false"  # nobody is there to agree
        await do("a", "click 50 130")
        async with asyncio.timeout(5):
            while (await web.look("a", 1280, 60))[1] != site + "/two":
                await asyncio.sleep(0.05)
        await do("a", "press ctrl+w")
        assert (await web.look("a", 1280, 60))[1] == site + "/a"

        await do("b", "click 50 330")
        async with asyncio.timeout(5):
            while not (tmp_path / "b" / "file.bin").exists():
                await asyncio.sleep(0.05)
        with pytest.raises(SiteRefused):
            await web.open("b", site + "/no", tmp_path / "b")
        with pytest.raises(BrowserError):
            await do("b", "press ctrl+l")

        async def pressed(line):
            return await web.pressed("a", parse_action_line(line), (await web.look("a", 1280, 60))[0], "pixel")

        assert await pressed("click 50 230") == ["ask", "button", False] and await pressed("click 50 130") == ["new", "link", False]
        assert await pressed("click 50 700") is await pressed("click 50 30") is None  # nothing, and a text field
        await web._value(list(web._spaces["a"].tabs)[-1], """document.body.innerHTML =
            '<form><input id=i><textarea>words</textarea><button>Send</button></form>'; document.getElementById('i').focus()""")
        assert await pressed("press enter") == await pressed('type "x\\n"') == ["Send", "button", True] and await pressed("press space") is None

        await web.leave("a")
        assert web.running
        await web.leave("b")
        assert not web.running

    async def bounded():
        try:
            await asyncio.wait_for(run(), 40)
        finally:
            await web.aclose()

    asyncio.run(bounded())
