import os
import tempfile
from types import SimpleNamespace

# Starlette's TestClient sends "Host: testserver". The local API guard (skydive_agent.api.security)
# only accepts localhost / IP literals by default, so allow that test-only name here.
os.environ.setdefault("SKYDIVE_ALLOWED_HOSTS", "testserver")

# Never read (or overwrite) the voice profile the developer enrolled on this machine.
os.environ["SKYDIVE_VOICE_PROFILE"] = os.path.join(tempfile.mkdtemp(), "voice_profile.npy")

# Nor the routes MiniSkydive has learned for this user's tasks.
os.environ["SKYDIVE_TASK_ROUTES"] = os.path.join(tempfile.mkdtemp(), "task_routes.jsonl")

# Nor what this user asked it to remember.
os.environ["SKYDIVE_NOTES_DIR"] = tempfile.mkdtemp()

import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from skydive_agent.actions import quick_actions, uia, windows_executor  # noqa: E402
from skydive_agent.agent_screen import AgentScreen, browser, worker  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "real_browser: starts a real Chrome or Edge, out of sight")


class _Straight:
    """In place of `Alone`: a test must not look for what it has opened among the developer's windows, nor bring one up."""

    def __init__(self, desk):
        pass

    async def open(self, cmd, do):
        return await do(cmd, None)

    async def before_typing(self, since):
        pass

    def leave(self):
        pass

    give_up = leave


@pytest.fixture(autouse=True)
def nothing_real(request, monkeypatch):
    """Only the tests that say so start a browser. None ever turns on the AI's own screen: that asks for administrator approval."""
    def no_screen(self, texts):
        raise AssertionError("a test must not turn on the AI's own screen")

    monkeypatch.setattr(AgentScreen, "start", no_screen)
    monkeypatch.setattr(worker.Room, "listen", lambda *_: None)  # to what the developer's PC plays
    monkeypatch.setattr("skydive_agent.api.skydive_session.Alone", _Straight)
    monkeypatch.setattr("skydive_agent.api.skydive_session.UsersDesk", lambda: None)
    # Nor bring up or scroll the window the developer works in. tests/test_quick_actions.py has windows of its own
    monkeypatch.setattr(quick_actions, "users_window", lambda: None)
    monkeypatch.setattr(quick_actions, "_desk", lambda: None)
    # Something that moves on the developer's screen would stop a reply halfway
    monkeypatch.setattr("skydive_agent.agent.runtime.capture_windows_thumbnail", lambda *_: Image.new("L", (64, 36)))
    # Nor is what stands in the developer's windows anybody's business. tests/test_press_by_name.py and tests/test_undo.py have controls of their own
    blind = SimpleNamespace(**dict.fromkeys(("read", "typed", "now", "at", "focused", "front_window", "settle"), lambda *_, **__: None), visible_windows=lambda **_: [])
    for user in ("agent.runtime", "agent.controls", "api.task_crew", "api.undo"):
        monkeypatch.setattr(f"skydive_agent.{user}.uia", blind)
    monkeypatch.setattr(uia, "visible_windows", lambda **_: [])  # nor are its passwords looked for
    # One monitor, however many this machine has. tests/test_several_monitors.py has more
    monkeypatch.setattr(windows_executor, "get_windows_virtual_bounds", lambda: windows_executor.get_windows_primary_bounds())

    def one_monitor():
        x, y, w, h = windows_executor.get_windows_primary_bounds()
        return [windows_executor.WindowsMonitor((x, y, w, h), (x, y, x + w, y + h))]

    monkeypatch.setattr(windows_executor, "get_windows_monitors", one_monitor)
    if "real_browser" not in request.keywords:
        def none():
            raise browser.BrowserError("a test must not start a browser")

        monkeypatch.setattr(browser, "find_browser", none)
