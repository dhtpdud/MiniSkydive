"""`skydive-agent app`: the running app from the command line."""
from __future__ import annotations

import asyncio
import io
import json
import queue
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skydive_agent import app_cli, cli
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.config import AppConfig
from starlette.testclient import TestClient
from tests.test_api_and_session import StubDualModeLLM
from tests.test_windows_ui_redesign import CLAUDE, GROQ, _backup_client, _two_profiles
from windows.ui_components import rebased


@pytest.fixture
def app(monkeypatch, tmp_path, capsys):
    """Runs a command line against a Windows app that holds two profiles, without a window or a brain."""
    saved = _two_profiles()
    client = _backup_client(monkeypatch, tmp_path / "unused", saved)
    client._settings_win = client._drawer_win = client._active_drawer = client._form = None
    client._redraw_rich_bar = Mock()
    client._post_config.side_effect = lambda payload, target=None, callback=None: callback and client.ui_queue.put(
        ("ui_callback", lambda: callback(True)))
    client.ui_queue = queue.Queue()

    def ask(_port, command, **args):
        answers = []
        client._app_command(command, json.loads(json.dumps(args)), answers.append)
        while not answers:
            client.ui_queue.get(timeout=5)[1]()
        assert len(answers) == 1
        result = json.loads(json.dumps(answers[0]))
        return result if result.pop("ok") else app_cli._fail(result["error"])

    monkeypatch.setattr(app_cli, "_ask", ask)

    def run(*line):
        cli.main(["app", *line])
        text = capsys.readouterr().out
        assert "sk-" not in text  # no key ever leaves the app
        return json.loads(text)

    run.saved, run.client = saved, client
    return run


def test_a_profile_is_made_changed_and_used_by_an_agent(app):
    assert [(p["name"], p["has_key"]) for p in app("profile", "list")] == [("오푸스", True), ("빠름", True)]
    made = app("profile", "add", "소넷", "--provider", "anthropic", "--model", "sonnet", "--effort", "high")
    # The key of the same server is used for it, without ever being shown
    assert made == {"name": "소넷", "url": "https://api.anthropic.com/v1", "model": "sonnet", "dialect": "openai", "effort": "high",
                    "web_search": False, "instructions": "", "has_key": True}
    assert app("agent", "add", "조사", "--acting", "소넷", "--use-for", "찾아보기")["method"] == "solo"
    assert app("agent", "use", "조사")["in_use"] is True
    payload = app.client._post_config.call_args.args[0]
    assert (payload["agent_mode"], payload["model"], payload["token"]) == ("deep", "sonnet", "sk-claude")
    agent = app("agent", "set", "조사", "--planner", "오푸스", "--name", "연구")
    assert (agent["name"], agent["method"], agent["acting"], agent["planner"]) == ("연구", "duo", "소넷", "오푸스")
    assert app("agent", "set", "연구", "--method", "solo")["planner"] == ""
    assert [m["mode_name"] for m in app.saved["modes"]] == ["Normal", "Deep", "연구"]
    assert app.saved["common_instructions"] == "" and app.saved["modes"][0]["common_instructions"] == "먼저 물어봐."


def test_the_deepest_efforts_can_be_set(app):
    for effort in ("xhigh", "max"):
        assert app("profile", "set", "오푸스", "--effort", effort)["effort"] == effort
        assert app.client._post_config.call_args.args[0]["effort"] == effort


def test_a_profile_moved_to_another_server_does_not_take_its_key_along(app):
    assert app("profile", "set", "오푸스", "--url", "https://elsewhere.example/v1")["has_key"] is False
    payload = app.client._post_config.call_args.args[0]
    assert payload["url"] == "https://elsewhere.example/v1" and payload["token"] == ""


def test_a_key_is_read_from_standard_input_and_only_stored(app, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("sk-new\n"))
    assert app("profile", "add", "라우터", "--provider", "OpenRouter", "--model", "m", "--key")["has_key"] is True
    assert "sk-new" in app.saved["api_keys"].values() and "sk-new" not in json.dumps(app.saved["profiles"])
    ident = app.saved["profiles"][-1]["id"]
    assert app("profile", "delete", "라우터") == {"deleted": "라우터"}
    assert not any(k.startswith(ident) or "openrouter" in k for k in app.saved["api_keys"])
    assert "sk-groq" in app.saved["api_keys"].values()


def test_settings_are_shown_and_changed_by_name(app):
    before = app("settings")
    assert before["wake_enabled"] is True and before["theme"] == "auto" and "fast_profile" not in before
    assert app("settings", "set", "theme", "dark") == {"theme": "dark"} and app.saved["theme"] == app.client.theme_pref == "dark"
    assert app("settings", "set", "wake_enabled", "off") == {"wake_enabled": False} and not app.saved["voice"]["wake_enabled"]
    assert app("settings", "set", "keep_requests", "on") == {"keep_requests": True}
    assert app("settings", "set", "route_max_mb", "5") == {"route_max_mb": 5}
    assert app("settings", "set", "wake_words", "자비스, 헤이") == {"wake_words": "자비스, 헤이"}
    assert app("settings", "set", "history_days", "30") == {"history_days": 30}
    assert app.client._post_config.call_args.args[0]["history_days"] == 30
    assert app("settings", "set", "history_days", "0") == {"history_days": 0} and app.saved["history_days"] == 0
    assert app("settings", "set", "daily_limit_usd", "2.5") == {"daily_limit_usd": 2.5}
    assert app.client._post_config.call_args.args[0]["daily_limit_usd"] == 2.5 == app.client.daily_limit_usd
    assert app("settings", "set", "daily_limit_usd", "0") == {"daily_limit_usd": 0} and app.saved["daily_limit_usd"] == 0
    assert app("settings", "set", "read_controls", "off") == {"read_controls": False} and app.saved["read_controls"] is False
    changed = {"theme": "dark", "wake_enabled": False, "keep_requests": True, "route_max_mb": 5, "wake_words": "자비스, 헤이",
               "daily_limit_usd": 0, "read_controls": False}
    assert app("settings") == {**before, **changed}
    assert before["task_manager"] == "auto" and before["max_tasks"] == "1"
    assert app("settings", "set", "task_manager", "deep") == {"task_manager": "Deep"} and app.saved["task_manager"] == "deep"
    assert app("agent", "set", "Deep", "--name", "관리자")["name"] == app("settings")["task_manager"] == "관리자"
    with pytest.raises(SystemExit, match="is the task manager"):
        app("agent", "delete", "관리자")
    assert app("settings", "set", "task_manager", "auto") == {"task_manager": "auto"} and app.saved["task_manager"] == ""
    assert app.saved["profiles"] == _two_profiles()["profiles"]


@pytest.mark.parametrize(("line", "error"), [
    ("settings set nothing 1", "no setting 'nothing'. There is: "), ("settings set fast_profile aa", "no setting"),
    ("settings set theme pink", "auto, light, dark, glass"), ("settings set wake_enabled maybe", "on or off"),
    ("settings set task_manager nobody", "There is: Normal, Deep"),
    ("settings set route_max_mb 99", "1 to 20"), ("settings set route_max_mb 0", "1 to 20"),
    ("settings set history_days 9999", "0 = never"), ("settings set history_days -1", "0 = never"), ("settings set wake_idle soon", "wake_idle"),
    ("settings set daily_limit_usd -1", "0 = no limit"), ("settings set daily_limit_usd nan", "0 = no limit"),
    ("settings set daily_limit_usd $5", "0 = no limit"), ("settings set confirm_actions off", "Only the user can turn off confirm_actions"),
    ("settings set hide_secrets off", "General > Safety & cost"), ("settings set hide_secrets maybe", "on or off"),
    ("settings set capture_max_edge 5", "640"), ("profile set nobody --model x", "There is: 오푸스, 빠름"),
    ("profile add 빠름 --url http://x", "taken"), ("profile add new", "--provider or --url"),
    ("profile add new --provider claude", "not one of"), ("profile delete 빠름", "used by: Normal"),
    ("profile set 빠름 --model=", "Choose a model"), ("agent delete Normal", "in use"),
    ("agent set Normal --method solo --planner 오푸스", "no planner"), ("agent add x --acting nobody", "There is: "),
])
def test_what_does_not_fit_changes_nothing(app, line, error):
    before = json.dumps(app.saved, sort_keys=True)
    with pytest.raises(SystemExit) as refused:
        app(*line.split())
    assert error in str(refused.value)
    changed = {k: v for k, v in app.saved.items() if json.loads(before).get(k) != v}
    assert not changed.keys() & {"profiles", "modes", "api_keys", "voice", "url", "token"}
    assert app("profile", "list")  # and the next command is served


def test_no_command_turns_off_what_protects_the_user_but_any_may_turn_it_on(app):
    was = app_cli._ask(0, "settings.get")["document"]
    lowered = json.loads(json.dumps(was))
    lowered["settings"].update(confirm_actions=False, hide_secrets=False, theme="dark")
    lowered["profiles"].pop()
    before = json.dumps(app.saved)
    with pytest.raises(SystemExit, match="confirm_actions and hide_secrets"):
        app_cli._ask(0, "settings.put", document=lowered, was=was)  # without the command line's own checks
    assert json.dumps(app.saved) == before and app.client.confirm_actions and app.client.hide_secrets

    app.client.confirm_actions = app.client.hide_secrets = False  # the user did, in the window
    assert app("settings", "set", "theme", "dark") == {"theme": "dark"} and app.saved["hide_secrets"] is False
    assert app("settings", "set", "confirm_actions", "on") == {"confirm_actions": True} and app.client.confirm_actions
    assert app.client._post_config.call_args.args[0]["confirm_actions"] is True
    with pytest.raises(SystemExit, match="off confirm_actions, by hand"):
        app("settings", "set", "confirm_actions", "off")


@pytest.fixture
def opened(app):
    """The app's settings window as the user opened it."""
    client = app.client
    client._start_form()
    client._settings_win, client._settings_tab, client._notice = Mock(), "general", ""
    return client


def test_with_the_settings_open_a_command_is_saved_and_shown_there(app, opened):
    form, window = opened._form, opened._settings_win
    assert app("settings", "set", "max_tasks", "4") == {"max_tasks": "4"} and app.saved["max_tasks"] == "4"
    assert app("settings", "set", "theme", "dark") == {"theme": "dark"}
    opened._change_appearance.assert_called()
    app("profile", "add", "소넷", "--provider", "anthropic", "--model", "sonnet")
    app("agent", "add", "조사", "--acting", "소넷")
    app("agent", "use", "조사")
    assert (opened._form, opened._settings_win, opened._settings_tab, opened._notice) == (form, window, "general", "")
    assert form["max_tasks"].get() == "4" and opened._mode()["mode_name"] == "조사" and not opened._saving
    assert [p["name"] for p in opened._profiles] == ["오푸스", "빠름", "소넷"]
    app("agent", "use", "Normal"), app("agent", "delete", "조사"), app("profile", "delete", "소넷")
    assert opened._mode()["mode_name"] == "Normal" and len(opened._profiles) == 2
    assert opened._keys == app.saved["api_keys"]


def test_what_the_user_typed_but_did_not_save_is_neither_saved_nor_lost(app, opened):
    form = opened._form
    opened._edit_profile("aa")
    form["model"].set("typed"), form["token"].set("sk-typed"), form["max_agents"].set("7"), form["asr_api_key"].set("sk-speak")
    opened._delete_profile(opened._profiles[1])  # with its key, which is still saved
    typed = [p for p in app("profile", "list") if p["model"] == "typed"]
    assert not typed  # a command sees what is saved

    app("profile", "set", "오푸스", "--effort", "low")
    app("profile", "set", "빠름", "--model", "llama-2")
    app("settings", "set", "max_tasks", "4")
    assert [(p["model"], p["effort"]) for p in app.saved["profiles"]] == [("opus", "low"), ("llama-2", "high")]
    assert app.saved["max_agents"] == "3" and "sk-groq" in app.saved["api_keys"].values()
    assert "sk-typed" not in json.dumps(app.saved) and app.saved["asr_api_key"] == "sk-speech"
    assert {k: form[k].get() for k in ("model", "effort", "token", "max_agents", "max_tasks", "asr_api_key")} == {
        "model": "typed", "effort": "low", "token": "sk-typed", "max_agents": "7", "max_tasks": "4", "asr_api_key": "sk-speak"}

    opened._save_form()  # and now the user does save
    assert [(p["id"], p["model"], p["effort"]) for p in app.saved["profiles"]] == [("aa", "typed", "low")]
    assert (app.saved["max_agents"], app.saved["max_tasks"], app.saved["asr_api_key"]) == ("7", "4", "sk-speak")
    assert app.saved["token"] == "sk-typed" and "sk-groq" not in app.saved["api_keys"].values()


def test_text_that_is_being_typed_is_not_tidied_up_by_a_command(app, opened):
    opened._edit_profile("aa"), opened._edit_mode("normal")
    opened._form["name"].set("오 "), opened._form["use_for"].set("찾아 "), opened._form["token"].set("sk ")
    app("agent", "add", "조사", "--acting", "빠름")
    app("agent", "set", "Normal", "--instructions", "짧게")
    assert [opened._form[k].get() for k in ("name", "use_for", "token", "common_instructions")] == ["오 ", "찾아 ", "sk ", "짧게"]


def test_the_user_and_a_command_delete_one_each_of_two(app, opened):
    app("agent", "set", "Normal", "--acting", "오푸스", "--planner", ""), app("agent", "set", "Deep", "--acting", "오푸스")
    opened._delete_profile(opened._profiles[0])
    app("profile", "delete", "빠름")
    assert [p["id"] for p in opened._profiles] == ["aa"] == [p["id"] for p in app.saved["profiles"]]


def test_what_is_refused_leaves_the_open_settings_alone(app, opened):
    opened._form["max_agents"].set("7")
    before = json.dumps(app.saved)
    for line in ("settings set confirm_actions off", "settings set capture_max_edge 5"):
        with pytest.raises(SystemExit):
            app(*line.split())
        assert json.loads(before).items() <= app.saved.items()
        assert (opened._form["max_agents"].get(), opened._form["capture_max_edge"].get()) == ("7", "1280")
    assert app("settings", "set", "max_tasks", "2") == {"max_tasks": "2"}


def test_rebased_keeps_changes_of_both():
    was = {"a": 1, "b": 1, "gone": 1, "theirs": 1, "in": {"x": 1, "y": 1}}
    mine = {"a": 2, "b": 1, "gone": 9, "new": 5, "in": {"x": 2, "y": 1}}
    now = {"a": 3, "b": 4, "theirs": 7, "added": 6, "in": {"x": 1, "y": 8}}
    assert rebased(mine, was, now) == {"a": 2, "b": 4, "added": 6, "new": 5, "in": {"x": 2, "y": 8}}


def test_changes_made_meanwhile_are_never_overwritten(app, opened, monkeypatch):
    opened._saving = True  # the user just clicked Save, and the brain does not have it yet
    with pytest.raises(SystemExit, match="just saving"):
        app("settings", "set", "theme", "dark")
    opened._saving = False

    # Saved by the user while the command was getting ready: it answers, and does not block the next one
    was, answers = app_cli._ask(0, "settings.get")["document"], []
    opened._app_command("settings.put", {"was": was, "document": was}, answers.append)
    opened._form["max_tasks"].set("5")
    opened._save_form()
    while not answers or opened._saving:
        opened.ui_queue.get(timeout=5)[1]()
    assert "in the meantime" in answers[0]["error"] and app.saved["max_tasks"] == "5"
    assert app("settings")["max_tasks"] == "5"

    edit = app_cli._set_setting
    monkeypatch.setattr(app_cli, "_set_setting", lambda *a: (edit(*a), app.saved.update(asr_model="other")))
    with pytest.raises(SystemExit, match="in the meantime"):
        app("settings", "set", "theme", "dark")
    assert "theme" not in app.saved


@pytest.mark.parametrize("older", [{}, {"url": CLAUDE, "model": "opus", "dialect": "openai", "token": "sk-claude"}])
def test_it_works_before_anything_was_saved_and_with_what_an_older_version_saved(app, older):
    app.saved.clear(), app.saved.update(older)
    assert app("settings", "set", "theme", "dark") == {"theme": "dark"}
    assert app("profile", "add", "둘", "--provider", "anthropic")["has_key"] is bool(older)
    assert len(app("profile", "list")) == 2 and len({p["id"] for p in app.saved["profiles"]}) == 2


def test_long_instructions_are_marked_as_cut_unless_asked_for(app):
    app("agent", "set", "Normal", "--instructions", "가" * 500)
    assert "cut: 500" in app("agent", "list")[0]["instructions"]
    assert app("agent", "list", "Normal")[0]["instructions"] == "가" * 500


def test_a_connection_test_goes_out_with_the_saved_key(app):
    asked = app.client._ask_brain = Mock(return_value={"ok": True, "models": ["a"]})
    assert app("profile", "models", "빠름") == {"models": ["a"]}
    kind, draft = asked.call_args.args
    assert kind == "models" and (draft["url"], draft["token"]) == (GROQ, "sk-groq") != (CLAUDE, "sk-claude")


def _brain(tmp_path):
    cfg = AppConfig()
    cfg.context.runs_dir, cfg.vad.backend, cfg.asr.mode, cfg.server.port = str(tmp_path), "energy", "mock", 8123
    return SkyDiveRuntime(cfg, llm=StubDualModeLLM())


def test_the_brain_passes_commands_to_the_app_and_never_to_the_console_page(tmp_path):
    with TestClient(create_app(runtime=_brain(tmp_path)), client=("127.0.0.1", 5)) as http:
        post = lambda command, **args: http.post("/v1/app", json={"command": command, "args": args})  # noqa: E731
        assert post("status").status_code == 409

        def connect(ws, *capabilities):
            ws.send_json({"type": "session.create", "data": {"mode": "dry-run", "capabilities": list(capabilities)}})
            while ws.receive_json()["type"] != "computer.label.updated":
                pass

        with http.websocket_connect("/v1/session") as app, http.websocket_connect("/v1/session") as console:
            connect(app, "app_control")
            connect(console)
            can = [s.runtime.app_control for s in http.app.state.sessions._app_sessions.values()]
            assert can == [True, False]
            assert http.post("/v1/app", json={"command": "status"}, headers={"Origin": "https://evil.example"}).status_code == 403
            assert post("listen", on=False).json()["listening"] is False
            assert app.receive_json()["type"] == "live.state"
            assert post("listen", on=True).json()["listening"] is True

            answers = []
            asking = threading.Thread(target=lambda: answers.append(post("settings.get", a=1)))
            asking.start()
            while (event := app.receive_json())["type"] != "app.command":
                pass
            assert (event["data"]["name"], event["data"]["args"]) == ("settings.get", {"a": 1})
            app.send_json({"type": "app.result", "data": {"request_id": event["data"]["request_id"], "ok": True, "document": {}}})
            asking.join(5)
            assert answers[0].json() == {"ok": True, "document": {}}

            assert post("send", text="메모장 열어줘").json()["ok"]
            while (event := app.receive_json())["type"] != "task.updated":
                pass
            assert event["data"]["title"] == "메모장 열어줘"
            post("stop")
            while event["type"] != "task.updated" or event["data"]["state"] == "active":
                event = app.receive_json()
            assert post("status").json()["task"] is None

    with TestClient(create_app(runtime=_brain(tmp_path)), client=("192.168.0.9", 5)) as lan:
        assert lan.post("/v1/app", json={"command": "quit"}).status_code == 403


def test_only_the_ai_of_an_app_that_can_do_it_knows_the_command(tmp_path):
    rt = _brain(tmp_path)
    plain = rt.memory.system_prompt
    assert "skydive-agent app" not in plain and "__APP" not in plain
    rt.app_control = True
    rt.sync_target_prompt()
    told = rt.memory.system_prompt
    assert "run_bash skydive-agent app" in told and 'escalate "change MiniSkydive' in told and "__APP" not in told
    rt.cfg.agent.allow_slow_bash = False
    rt.sync_target_prompt()
    assert rt.memory.system_prompt == plain

    from skydive_agent.agent.prompts import modes_prompt
    from skydive_agent.config import ModeProfile

    rt.cfg.agent.modes = [ModeProfile("Normal", "normal", "aa")]
    modes = modes_prompt(rt.cfg.agent)
    assert "only the user can do" in build_system_prompt("windows", agents=2, modes=modes)
    assert "only the user can do" not in build_system_prompt("windows", agents=2, modes=modes, app_control=True)

    show = "echo %SKYDIVE_DS_PORT% %PATH%" if sys.platform == "win32" else "echo $SKYDIVE_DS_PORT $PATH"
    out = asyncio.run(rt._run_bash(show)).stdout
    assert out.startswith("8123 ") and out.strip().endswith(str(Path(sys.executable).parent))


def test_without_a_running_app_it_says_so(monkeypatch):
    with pytest.raises(SystemExit, match="not running"):
        cli.main(["app", "--port", "1", "status"])
