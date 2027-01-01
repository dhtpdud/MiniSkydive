"""Tests for redesigned Windows UI i18n, theme renderers, settings persistence, and task history."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

from windows import miniskydive_win, ui_components, ui_glass, ui_i18n, ui_theme


def test_i18n_key_parity_and_resolution() -> None:
    from string import Formatter

    english = ui_i18n.STRINGS["en"]
    for lang in ("zh-CN", "ko"):
        table = ui_i18n.STRINGS[lang]
        assert english.keys() == table.keys(), f"{lang}: {english.keys() ^ table.keys()}"
        for key, text in table.items():  # tr() shows the raw template if a placeholder is misspelled
            fields, expected = ({f[1] for f in Formatter().parse(s) if f[1]} for s in (text, english[key]))
            assert fields == expected, f"{lang}: {key}"

    assert ui_i18n.resolve_language("en") == "en"
    assert ui_i18n.resolve_language("zh-CN") == "zh-CN"
    assert ui_i18n.resolve_language("zh") == "zh-CN"
    assert ui_i18n.resolve_language("unknown") == "en"
    assert ui_i18n.resolve_language("ko") == ui_i18n.resolve_language("ko-KR") == "ko"
    assert ui_i18n.resolve_language("auto") in ("en", "ko", "zh-CN")

    assert ui_i18n.tr("en", "tab_general") == "General"
    assert ui_i18n.tr("zh-CN", "tab_general") == "通用"
    assert ui_i18n.tr("zh-CN", "hist_count", n=5) == "会话任务（5）"
    assert ui_i18n.status_label_text("zh-CN", "Listening") == "监听中"
    assert ui_i18n.status_label_text("en", "working") == "ACTION"
    assert ui_i18n.status_label_text("zh-CN", "Reconnecting") == "重连中"
    assert ui_i18n.status_label_text("ko", "Listening") == "듣는 중"
    assert ui_i18n.status_label_text("ko", "Checking") == "확인 중"


@pytest.mark.parametrize(("lang_id", "loc", "expected"), [
    (0x412, "ko_KR", "ko"), (0x804, "zh_CN", "zh-CN"), (0x409, "en_US", "en"), (0x411, None, "en")])
def test_system_language_detection(monkeypatch, lang_id, loc, expected) -> None:
    from types import SimpleNamespace

    kernel32 = SimpleNamespace(GetUserDefaultUILanguage=lambda: lang_id)
    monkeypatch.setattr(ui_i18n, "ctypes", SimpleNamespace(windll=SimpleNamespace(kernel32=kernel32)))
    monkeypatch.setattr(ui_i18n, "locale", SimpleNamespace(getdefaultlocale=lambda: (loc, "UTF-8")))
    for platform in ("win32", "linux"):
        monkeypatch.setattr(ui_i18n, "sys", SimpleNamespace(platform=platform))
        assert ui_i18n.resolve_language("auto") == expected


def test_theme_palettes_and_supersampled_renderers() -> None:
    dark = ui_theme.get_palette("dark")
    light = ui_theme.get_palette("light")
    assert set(dark.keys()) == set(light.keys())
    assert dark["accent"] == "#6366F1"
    assert light["accent"] == "#4F46E5"
    assert dark["sky"] == "#22D3EE"
    assert light["sky"] == "#06B6D4"

    for scale in (1.0, 1.25, 1.75, 2):
        w, h = round(560 * scale), round(52 * scale)
        panel = ui_theme.rounded(w, h, h // 2, dark["bar_bg"],
                                 edge=(dark["accent"], dark["sky"]), stroke=1.5 * scale)
        assert panel.size == (w, h) and panel.mode == "RGBA"
        assert panel.getpixel((0, 0))[3] == 0
        assert panel.getpixel((w // 2, h // 2)) == ui_theme.hex_to_rgba(dark["bar_bg"])
        assert panel.getpixel((w // 4, 0)) != panel.getpixel((3 * w // 4, 0))
        btn = ui_theme.rounded(round(30 * scale), round(30 * scale), round(15 * scale),
                               light["accent"], gradient=light["sky"])
        assert btn.mode == "RGBA" and btn.width == round(30 * scale)

        sw = ui_theme.render_switch(int(36 * scale), int(20 * scale), is_on=True, accent_hex=dark["accent"], off_hex=dark["switch_off"], bg_hex=dark["card_bg"])
        assert sw.mode == "RGBA"

        orb = ui_theme.render_status_orb(int(26 * scale), done=False)
        orb_mono = ui_theme.render_status_orb(int(26 * scale), done=False, monochrome=True, dark=False)
        orb_done = ui_theme.render_status_orb(int(26 * scale), done=True)
        assert orb.mode == "RGBA" and orb_mono.mode == "RGBA" and orb_done.mode == "RGBA"
        assert light["caption_bg"] == light["bar_bg"] and dark["caption_bg"] == "#14161B"

        cur = ui_theme.render_virtual_cursor(scale, is_click=True)
        assert cur.mode == "RGBA" and cur.width > 0

        badge = ui_theme.render_icon("gear", int(22 * scale), "#FFFFFF")
        assert badge.size == (int(22 * scale), int(22 * scale))

    logo = ui_theme.load_brand_logo(32)
    assert logo.size == (32, 32) and logo.mode == "RGBA"


def test_language_theme_and_task_history_state(tmp_path: Path, monkeypatch: Any) -> None:
    fake_settings = tmp_path / "settings.json"
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: fake_settings)

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._rich_ui = False
    client._save_settings_fn = miniskydive_win._save_win_settings
    client._load_settings_fn = miniskydive_win._load_saved_win_settings
    client.ui_language_pref = "en"
    client.theme_pref = "dark"
    client.tasks_history = []

    client.set_ui_language("zh-CN")
    client.set_theme("light")
    saved = miniskydive_win._load_saved_win_settings()
    assert saved["ui_language"] == "zh-CN"
    assert saved["theme"] == "light"
    assert client._t("btn_save_apply") == "保存并应用"
    assert client._palette()["win_bg"] == ui_theme.PALETTES["light"]["win_bg"]

    client._record_task("Run pytest", state="active", note="starting")
    client._record_task("Run pytest", state="done", note="18 passed")
    assert len(client.tasks_history) == 1
    assert client.tasks_history[0]["state"] == "done"
    assert client.tasks_history[0]["notes"] == ["starting", "18 passed"]

def test_activity_tracks_server_ids_and_snapshots_without_duplicate_notes():
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.tasks_history = []
    client._record_task("Review", task_id="a", notes=["first"])
    client._record_task("Review", task_id="b")
    for _ in range(2):
        client._record_task("Review", task_id="a", state="done", notes=["first", "second"])
    assert len(client.tasks_history) == 2
    assert client.tasks_history[1]["notes"] == ["first", "second"]
    assert client.tasks_history[1]["state"] == "done"
    assert client.tasks_history[0]["state"] == "active"


def test_rich_status_and_offline_draft():
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.p = ui_theme.get_palette("light")
    client.ui_language_pref = "en"
    client.live_on = True
    client.tasks_history = []
    assert client._status_visual("Listening")[2:] == (False, True)
    assert client._status_visual("Working")[2:] == (True, True)
    client.live_on = False
    assert client._status_visual("Idle")[0] == "MUTED"
    client._record_task("Review", task_id="a")
    assert client._status_visual("Idle")[2]
    assert not client._status_visual("Reconnecting")[2]
    client.net_loop = client.out_queue = None
    client._draft = Mock()
    client._draft.get.return_value = "Keep this text"
    client._show_reply_card = Mock()
    client._rich_submit_entry()
    client._draft.set.assert_not_called()
    client._show_reply_card.assert_called_once()


def test_rich_bar_keeps_stop_available_for_backend_phase():
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.p = ui_theme.get_palette("light")
    client.ui_language_pref = "en"
    client._rich_ui = client.live_on = client._reachable = True
    client.tasks_history = []
    client._redraw_rich_bar = Mock()
    for phase in ("Opening", "Planning", "Checking", "Tool", "Search"):
        client._apply_status_badge(phase, "Working")
        assert client._status_visual(client.status_label)[2]
    client._apply_status_badge("Listening", "Listening")
    assert not client._status_visual(client.status_label)[2]


def test_open_dropdown_list_does_not_break_the_bar():
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.root, client._animate_glass = Mock(), Mock()
    client.root.focus_get.side_effect = KeyError("popdown")  # what Tkinter does while a ttk.Combobox list is open
    client._tools, client._tool_size = {}, ui_components._Spring()
    client._hover_tool = client._active_drawer = None
    assert client._focused() is None
    client._aim_tools()
    client._animate_glass.assert_called_once()


def test_voice_enrollment_turns_the_mic_on_and_reports_every_state():
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.ui_language_pref = "en"
    client.live_on, client.wake_word = False, "헤이 스카이"
    client._toggle_mic, client._show_reply_card, client._refresh_form = Mock(), Mock(), Mock()
    client._post_net = Mock(return_value=True)
    client._enroll_voice("delete")
    client._toggle_mic.assert_not_called()
    client._enroll_voice("start")
    client._toggle_mic.assert_called_once()
    client._post_net.assert_called_with("json", {"type": "voice.enroll", "data": {"action": "start"}})

    for state in (
        {"status": "preparing"},
        {"status": "listening", "step": 2, "total": 5},
        {"status": "mismatch", "enrolled": False},
        {"status": "failed", "enrolled": False},
        {"status": "deleted", "enrolled": False},
        {"status": "saved", "enrolled": True},
    ):
        client._on_enroll_state(state)
        shown = client._show_reply_card.call_args.args[0]
        assert not shown.startswith("enroll_") and "{" not in shown
        if state["status"] == "listening":
            assert "2/5" in shown and "헤이 스카이" in shown
    assert client.voice_enrolled and client._refresh_form.call_count == 4


def test_reconnect_ends_stale_tasks_and_keeps_sessions_apart():
    """A task active when the connection drops never gets its final task.updated (the new /v1/session
    starts empty and numbers its tasks from 1 again), so it must not keep the bar busy. The events go
    through ui_queue and _ui_tick exactly as the network thread sends them."""
    import queue
    import threading
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.p = ui_theme.get_palette("light")
    client.ui_language_pref = "en"
    client._rich_ui = client.live_on = client._reachable = True
    client._settings_win = client._history_win = client._active_drawer = None
    client._caption_win = client._reply_win = None
    client.tasks_history = []
    client.ui_queue = queue.Queue()
    client.stop_flag = threading.Event()
    client.root, client.canvas = Mock(), Mock()
    client._ink_items, client._caption_ids, client._cursor_item_ids = [], [], []
    client._ink_layers = []
    client._caption_expiry = client._cursor_expiry = client._reply_expiry = 0.0
    client._cursor_pos = client._cursor_target = (0.0, 0.0)
    for name in ("_redraw_rich_bar", "_tick_rich_waveform", "_follow_pointer", "_refresh_overlay_platform_mask",
                 "_render_virtual_cursor_step", "_clear_rich_caption"):
        setattr(client, name, Mock())

    def recv(*events):  # what the network thread puts on ui_queue for each server message
        for event in events:
            client.ui_queue.put(event)
        client._ui_tick()

    def task(session, tid, title, state="active"):
        return ("task", {"task_id": tid, "title": title, "state": state, "notes": [], "session": session})

    busy = lambda: client._status_visual(client.status_label)[2]  # noqa: E731
    recv(("session_started", "s_old"), task("s_old", "1", "Fill the sheet"), ("status", ("Working", "Working")))
    assert busy()
    recv(("status", ("Reconnecting", "Reconnecting")))
    recv(("session_started", "s_new"), ("status", ("Listening", "Listening")))
    assert not busy()
    assert client.tasks_history[0]["state"] == "stopped"
    assert client.tasks_history[0]["notes"] == [client._t("note_interrupted")]

    recv(task("s_new", "1", "Open the browser"))
    assert [(i["title"], i["state"]) for i in client.tasks_history] == [
        ("Open the browser", "active"), ("Fill the sheet", "stopped")]
    assert busy()
    recv(task("s_new", "1", "Open the browser", state="done"))
    assert not busy()
    assert miniskydive_win._session_task_id({"task_id": 3}) == "3"
    assert miniskydive_win._session_task_id({"task_id": ""}) is None


class _Var:
    def __init__(self, value=""):
        self.set(value)

    def set(self, value):
        self.value = str(value)

    def get(self):
        return self.value


def _form_client(saved, **form):
    """A client whose settings form holds `saved`, without a window. `_save_form` writes back into `saved`."""
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.tk = Mock(StringVar=lambda master, value="": _Var(value))
    client.root, client.out_queue, client._form = None, None, None
    client.max_edge, client.jpeg_quality, client.ui_language_pref = 1280, 80, "en"
    client._http_base = lambda: "http://127.0.0.1:1"
    client._opener_ref = Mock(open=Mock(side_effect=OSError))
    client._load_settings_fn, client._save_settings_fn = lambda: saved, Mock(side_effect=saved.update)
    client._refresh_form, client._post_config = Mock(), Mock()
    client._clean_ascii_fn = miniskydive_win._clean_ascii_field
    client._start_form()
    client._edit_mode(client._form["mode"].get())
    for key, value in form.items():
        client._form[key].set(value)
    return client


def _use(client, mode):
    client._form["mode"].set(mode)
    client._edit_mode(mode)


def _save(client, **kw):
    client._saving = False
    client._save_form(**kw)
    return client._post_config.call_args.args[0]


def test_config_validation_and_secret_placeholders():
    openai = "https://api.openai.com:443"
    saved = {"url": "https://api.openai.com/v1", "model": "m", "dialect": "openai", "effort": "high", "token": "sk-openai",
             "asr_mode": "http", "asr_model": "speech", "asr_endpoint": "https://example.invalid", "asr_api_key": "sk-asr"}
    client = _form_client(saved, capture_jpeg_quality="96", wake_enabled="1", wake_words=" , ",
                          wake_standby="0")
    client._save_form()
    assert client._notice == "saved_no_wake_word" and not client._save_settings_fn.called
    client._form["wake_words"].set("헤이 스카이, 자비스，hey sky,")
    client._save_form()
    assert client._notice == "saved_bad_capture"
    client._save_settings_fn.assert_not_called()
    client._post_config.assert_not_called()
    client._form["capture_jpeg_quality"].set("81")
    payload = _save(client)
    record, target = client._save_settings_fn.call_args.args[0], client._post_config.call_args.args[1]
    assert "asr_api_key" not in record and "api_key" not in payload["asr"]
    assert payload["asr"]["model"] == "speech" and target == "windows"
    assert payload["capture"] == {"max_edge": 1280, "jpeg_quality": 81}
    assert payload["effort"] == record["effort"] == "high"
    assert payload["token"] == record["token"] == "sk-openai"
    assert payload["voice"] == record["voice"] == {
        "wake_enabled": True, "wake_words": ["헤이 스카이", "자비스", "hey sky"], "idle_timeout_s": 30.0,
        "auto_standby": False}
    client._form["wake_enabled"].set("")  # the brain never told us: do not switch it off
    assert "voice" not in _save(client)
    _save(client, quick=True)  # the small drawer does not show these
    assert not any(k.startswith("wake") or k == "voice" for k in client._save_settings_fn.call_args.args[0])

    # Switching servers with a blank key must not carry the old key along, and switching back restores it.
    client._form["url"].set("http://127.0.0.1:11434/v1")
    assert not client._token_saved()
    assert _save(client)["token"] == ""
    assert saved["api_keys"][openai] == "sk-openai"
    client._form["model"].set("")
    client._post_config.reset_mock()
    client._saving = False
    client._save_form()  # the brain would silently keep the previous provider's model
    assert client._notice == "need_model" and not client._post_config.called
    client._form["dialect"].set("openai_realtime")  # realtime has a default model
    client._form["url"].set("wss://api.openai.com/v1/realtime")
    assert client._token_saved() and client._llm_draft()["token"] == "sk-openai"
    assert _save(client)["token"] == "sk-openai"

    # A key only the brain knows (from its environment) must not be cleared by saving something else.
    client = _form_client({"url": "https://api.openai.com/v1", "model": "m", "dialect": "openai"})
    assert "token" not in _save(client) and "api_keys" not in client._save_settings_fn.call_args.args[0]


def test_chosen_outputs_reach_the_microphone_and_survive_a_restart(monkeypatch):
    from unittest.mock import Mock

    first, gone = "{0.0.0.00000000}.{11111111-2222-3333-4444-555555555555}", "{0.0.0.00000000}.{66666666-0000-0000-0000-000000000000}"
    asked = []

    def list_outputs(chosen):
        asked.append(chosen)
        return "Speakers", {first: "Speakers"}, {gone: "Headset"} if gone in chosen else {}

    monkeypatch.setattr(ui_components, "list_outputs", list_outputs)
    saved = {}

    def drawn(client):
        """The list as drawn now: what to click, by the text on it."""
        client._sp, client._t = int, lambda key, **kw: ui_i18n.tr("en", key, **kw)
        client._row, client._button, client._checkbox, client._warning = Mock(), Mock(), Mock(), Mock()
        client._output_list(None)
        _row, text, unfold = client._button.call_args.args
        return {text: unfold, **{c.args[1]: (c.args[2], c.args[3]) for c in client._checkbox.call_args_list}}

    client = _form_client(saved)
    list(drawn(client).values())[0]()  # open the list
    assert drawn(client)["Default output (now: Speakers)"][0] is True
    drawn(client)["Speakers"][1](True)
    assert "echo_outputs" not in _save(client)  # it concerns only this PC, not the brain
    assert saved["echo_outputs"].split(",") == client.echo_outputs.split(",") == ["default", first]

    saved["echo_outputs"] += "," + gone
    client = _form_client(saved)
    list(drawn(client).values())[0]()
    assert asked[-1] == ["default", first, gone]
    assert drawn(client)["Headset (not connected)"][0] is True
    boxes = drawn(client)  # several clicks before the list is drawn again
    for text in ("Default output (now: Speakers)", "Speakers", "Headset (not connected)"):
        boxes[text][1](False)
    _save(client)
    assert saved["echo_outputs"] == client.echo_outputs == ""  # none, which is not the default
    assert _form_client(saved)._form["echo_outputs"].get() == ""


def test_ai_profiles_keep_their_own_server_key_model_and_effort():
    claude, groq = "https://api.anthropic.com:443", "https://api.groq.com:443"
    saved = {"url": "https://api.anthropic.com/v1", "model": "opus", "dialect": "openai", "effort": "high", "token": "sk-1",
             "api_keys": {claude: "sk-1", groq: "sk-groq"}}
    client = _form_client(saved)
    first = client._profiles[0]["id"]  # what an older version saved
    assert client._open == first and client._profiles[0]["name"] == "Anthropic Claude"
    assert client._notice == "unsaved"  # until then the brain acts with as little thinking as possible
    assert client._role("fast_profile")["id"] == first and client._role("planner_profile") is None
    payload = _save(client)  # no planning model chosen: the action model plans too
    assert (payload["model"], payload["effort"], payload["token"], payload["agent_mode"]) == ("opus", "high", "sk-1", "normal")
    assert payload["fast_llm"] == {k: payload[k] for k in ("dialect", "url", "model", "effort", "web_search", "instructions", "token")}

    fast = client._add_profile("openai", "https://api.anthropic.com/v1", "")
    client._edit_profile(fast)
    assert client._form["name"].get() == "Anthropic Claude 2"  # the drop-downs show nothing but names
    for key, value in {"name": "빠른 하이쿠", "model": "haiku", "effort": "medium", "token": "sk-2", "web_search": "1",
                       "instructions": " 짧게 말해.\n“예”라고 해. ", "common_instructions": "지우기 전에 물어봐.\n"}.items():
        client._form[key].set(value)
    client._form["fast_profile"].set(fast)
    assert _save(client)["model"] == "haiku" == saved["model"]  # the planner follows the action model
    client._form["planner_profile"].set(first)
    client._form["agent_mode"].set("deep")
    payload = _save(client)  # solo: the one model that was chosen, and nothing of the planner
    assert (payload["model"], payload["token"], payload["agent_mode"], payload["fast_llm"]) == ("haiku", "sk-2", "deep", None)
    assert saved["planner_profile"] == "" and saved["model"] == "haiku"  # which is how older versions understand it, too
    client._form["agent_mode"].set("normal")
    client._form["planner_profile"].set(first)
    payload = _save(client)
    assert (payload["model"], payload["token"], payload["agent_mode"]) == ("opus", "sk-1", "normal")
    assert payload["web_search"] is False and payload["instructions"] == "" and payload["common_instructions"] == saved["common_instructions"] == "지우기 전에 물어봐."
    assert payload["fast_llm"] == {"dialect": "openai", "url": "https://api.anthropic.com/v1", "model": "haiku",
                                   "effort": "medium", "web_search": True, "instructions": "짧게 말해.\n“예”라고 해.", "token": "sk-2"}
    assert [p["name"] for p in saved["profiles"]] == ["Anthropic Claude", "빠른 하이쿠"]
    assert "sk-" not in json.dumps({k: v for k, v in saved.items() if k not in ("token", "api_keys")})

    client = _form_client(saved)  # reopened
    assert client._notice == ""
    assert client._open == "" and client._role("fast_profile")["name"] == "빠른 하이쿠"
    copy = client._copy_profile(client._role("fast_profile"))
    client._edit_profile(copy)
    assert client._form["name"].get() == "빠른 하이쿠 2" and client._llm_draft()["token"] == "sk-2"
    assert client._form["instructions"].get() == "짧게 말해.\n“예”라고 해."
    client._form["url"].set("https://api.groq.com/openai/v1")  # its key stays behind; this server has one of its own
    assert client._llm_draft()["token"] == "sk-groq"
    client._form["url"].set("https://api.x.ai/v1")
    assert client._llm_draft()["token"] == "" and not client._token_saved()

    client._edit_profile("")
    client._profiles[1]["model"] = ""  # a folded profile in use is checked as well, and unfolded
    client._save_form()
    assert client._notice == "need_model" and client._open == fast and not client._post_config.called
    client._delete_profile(client._role("fast_profile"))
    assert client._role("fast_profile")["id"] == client._role("planner_profile")["id"] == first
    client._delete_profile(client._role("planner_profile"))
    assert client._role("planner_profile") is None and client._role("fast_profile")["id"] == copy
    payload = _save(client)
    assert payload["url"] == "https://api.x.ai/v1" and payload["token"] == payload["fast_llm"]["token"] == ""
    assert saved["api_keys"] == {groq: "sk-groq", f"{copy}@{claude}": "sk-2"}  # deleted profiles take their keys along

    for role in ("planner_profile", "fast_profile"):  # the brain would send this key to the server it uses now
        client = _form_client(dict(saved))
        blank = client._add_profile("openai", "", "x")
        client._edit_profile(blank)
        client._form["token"].set("sk-secret")
        client._form[role].set(blank)
        client._save_form()
        assert client._notice == "need_url" and not client._post_config.called and not client._save_settings_fn.called
    for kind in ("models", "test"):
        client._probe(kind)
        assert not client._probing and client._notice == "need_url"
    client._form["url"].set("http://[broken")  # drawing the list must survive it, or it could not be corrected
    client._store_profile()
    assert client._profile_name("http://[broken") == "Custom"
    payload = _save(_form_client({}))  # speech settings alone, on a fresh install
    assert payload["asr"] == {"mode": "local"} and payload["fast_llm"] is None

    client = _form_client(saved)
    client._add_profile("gemini_live", "wss://generativelanguage.googleapis.com/ws", "")
    client._form["planner_profile"].set(copy)
    client._form["fast_profile"].set(client._profiles[-1]["id"])
    payload = _save(client)  # a realtime model does both jobs
    assert payload["fast_llm"] is None and payload["dialect"] == "gemini_live"


CLAUDE, GROQ = "https://api.anthropic.com/v1", "https://api.groq.com/openai/v1"


def _backup_client(monkeypatch, path, saved, *, agreed=True, **form):
    """A settings form whose file dialogs all answer `path`, without opening any."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    client = _form_client(saved, **form)
    client._settings_win = client._change_appearance = Mock()
    client._clear_rich_caption = client._clear_virtual_cursor = Mock()
    for attr, value in {"theme_pref": "auto", "virtual_cursor_enabled": True, "keep_requests_enabled": False,
                        "route_replies_to_captions": True, "show_in_recordings": True, "show_thoughts": True,
                        "route_min_actions": 3, "route_max_mb": 10, "history_days": 0}.items():
        setattr(client, attr, value)
    dialogs = client.dialogs = SimpleNamespace(
        filedialog=SimpleNamespace(asksaveasfilename=Mock(return_value=str(path)), askopenfilename=Mock(return_value=str(path))),
        messagebox=SimpleNamespace(showerror=Mock(), askokcancel=Mock(return_value=agreed)))
    monkeypatch.setitem(sys.modules, "tkinter", dialogs)
    return client


def _two_profiles():
    profile = {"dialect": "openai", "effort": "high", "web_search": "1", "instructions": "짧게\n말해."}
    return {"profiles": [{**profile, "id": "aa", "name": "오푸스", "url": CLAUDE, "model": "opus"},
                         {**profile, "id": "bb", "name": "빠름", "url": GROQ, "model": "llama"}],
            "fast_profile": "bb", "planner_profile": "aa", "agent_mode": "normal", "common_instructions": "먼저 물어봐.",
            "api_keys": {"aa@https://api.anthropic.com:443": "sk-claude", "bb@https://api.groq.com:443": "sk-groq"},
            "url": CLAUDE, "model": "opus", "token": "sk-claude",
            "asr_mode": "http", "asr_endpoint": "https://speech.example/v1", "asr_model": "whisper", "asr_api_key": "sk-speech",
            "voice": {"wake_enabled": True, "wake_words": ["자비스"], "idle_timeout_s": 60.0, "auto_standby": False}}


def test_an_export_holds_the_keys_only_when_asked(monkeypatch, tmp_path):
    path = tmp_path / "out.json"
    client = _backup_client(monkeypatch, path, _two_profiles())
    client._edit_profile("bb")
    client._form["token"].set("sk-typed")  # not saved yet
    client._export_settings()
    assert "sk-" not in path.read_text(encoding="utf-8") and "빠름" in path.read_text(encoding="utf-8")
    client._export_keys = True
    client._export_settings()
    text = path.read_text(encoding="utf-8")
    assert all(key in text for key in ("sk-claude", "sk-typed", "sk-speech"))
    names = [c.kwargs["initialfile"] for c in client.dialogs.filedialog.asksaveasfilename.call_args_list]
    assert ["keys" in n for n in names] == [False, True]
    client._save_settings_fn.assert_not_called()

    client.dialogs.filedialog.asksaveasfilename.return_value = ""  # cancelled
    client._export_settings()
    client.dialogs.messagebox.showerror.assert_not_called()
    client.dialogs.filedialog.asksaveasfilename.return_value = str(tmp_path / "missing" / "out.json")
    client._export_settings()
    client.dialogs.messagebox.showerror.assert_called_once()


def test_an_exported_file_brings_every_setting_to_another_computer(monkeypatch, tmp_path):
    from unittest.mock import Mock

    path, recorders = tmp_path / "out.json", Mock()
    monkeypatch.setattr(ui_components, "show_overlays_to_recorders", recorders)
    old = _backup_client(monkeypatch, path, _two_profiles())
    old.theme_pref, old.ui_language_pref, old.show_in_recordings, old.keep_requests_enabled = "glass", "ko", False, True
    old.route_min_actions, old.route_max_mb, old._export_keys = 5, 50, True  # config.toml may hold any number
    old.read_controls, old.hide_secrets, old.daily_limit_usd = False, False, 7.5
    old._export_settings()

    saved = {}
    new = _backup_client(monkeypatch, path, saved)
    new._import_settings()
    before = _two_profiles()
    assert saved["profiles"] == before["profiles"] and saved["voice"] == before["voice"]
    assert {k: saved[k] for k in ("fast_profile", "planner_profile", "agent_mode", "common_instructions", "asr_api_key")} == {
        k: before[k] for k in ("fast_profile", "planner_profile", "agent_mode", "common_instructions", "asr_api_key")}
    assert (saved["theme"], saved["ui_language"], saved["show_in_recordings"], saved["route_min_actions"]) == ("glass", "ko", False, 5)
    assert (new.theme_pref, new.ui_language_pref, new.keep_requests_enabled) == ("glass", "ko", True)
    recorders.assert_called_once_with(False)
    safety = {"read_controls": False, "hide_secrets": False, "confirm_actions": True, "daily_limit_usd": 7.5}
    assert {k: saved[k] for k in safety} == {k: getattr(new, k) for k in safety} == safety
    assert safety.items() <= new._post_config.call_args.args[0].items()
    payload = new._post_config.call_args.args[0]  # one request, or the brain's old answer could undo half of it
    assert new._post_config.call_count == 1 and payload["keep_requests"] is True and payload["route_min_actions"] == 5
    assert (payload["token"], payload["fast_llm"]["token"], payload["asr"]["api_key"]) == ("sk-claude", "sk-groq", "sk-speech")
    assert new._settings_tab == "api" and new._notice == "applying"


def test_an_import_without_keys_never_takes_a_saved_key_to_another_server(monkeypatch, tmp_path):
    path = tmp_path / "out.json"
    saved = _two_profiles()
    client = _backup_client(monkeypatch, path, saved)
    client._export_settings()
    client._edit_profile("bb")
    client._form["model"].set("typed, not saved")
    client._import_settings()  # the same file again: what it says wins, and the keys stay
    payload = client._post_config.call_args.args[0]
    assert payload["fast_llm"]["model"] == "llama"
    assert (payload["token"], payload["fast_llm"]["token"], saved["asr_api_key"]) == ("sk-claude", "sk-groq", "sk-speech")

    data = json.loads(path.read_text(encoding="utf-8"))
    data["profiles"][1]["url"] = data["settings"]["asr_endpoint"] = "https://elsewhere.example/v1"
    path.write_text(json.dumps(data), encoding="utf-8")
    client._saving = False
    client._import_settings()
    payload = client._post_config.call_args.args[0]
    assert (payload["token"], payload["fast_llm"]["token"], payload["asr"]["api_key"]) == ("sk-claude", "", "")
    assert saved["asr_api_key"] == "" and not client._has_secret["asr_api_key"]
    assert saved["api_keys"]["bb@https://api.groq.com:443"] == "sk-groq"  # kept for when that server is used again

    data["profiles"][1]["url"] = ""  # incomplete: it is shown to be filled in, and the rest already counts
    data["settings"]["route_min_actions"] = 7
    path.write_text(json.dumps(data), encoding="utf-8")
    client._saving = False
    client._import_settings()
    assert client._notice == "need_url" and client._open == "bb"
    assert saved["route_min_actions"] == 7 == client._post_config.call_args.args[0]["route_min_actions"]


def test_the_speech_key_stays_with_its_server_even_if_only_the_brain_knows_it():
    client = _form_client({})
    client._has_secret["asr_api_key"], client._asr_origin = True, "https://speech.example:443"  # as the brain reports
    client._form["asr_endpoint"].set("https://speech.example/v1/other")
    assert client._asr_key_fits() and "api_key" not in _save(client)["asr"]
    client._form["asr_endpoint"].set("https://elsewhere.example/v1")
    assert not client._asr_key_fits()  # so the field no longer says that a key is kept
    assert _save(client)["asr"]["api_key"] == ""
    assert client._asr_key_fits() and "api_key" not in _save(client)["asr"]  # settled: a key typed later is not wiped

    saved = {"asr_endpoint": "https://speech.example/v1", "asr_api_key": "sk-speech"}
    client = _form_client(saved, url="https://api.openai.com/v1", model="m", asr_mode="http")
    client._form["asr_endpoint"].set("https://elsewhere.example/v1")
    assert _save(client)["asr"]["api_key"] == saved["asr_api_key"] == ""
    client._form["asr_endpoint"].set("https://speech.example/v1")
    assert _save(client)["asr"]["api_key"] == saved["asr_api_key"] == "sk-speech"  # back again


@pytest.mark.parametrize("change", [
    lambda d: "not json", lambda d: "[]", lambda d: json.dumps({**d, "app": "another"}),
    lambda d: json.dumps({**d, "profiles": []}), lambda d: json.dumps({**d, "profiles": ["x"]}),
    lambda d: json.dumps({**d, "profiles": d["profiles"] + d["profiles"]}),
    lambda d: json.dumps({**d, "profiles": [{"id": "aa"}]}),
    lambda d: json.dumps({**d, "modes": d["modes"] + d["modes"]}), lambda d: json.dumps({**d, "modes": {"id": "x"}}),
    lambda d: json.dumps({**d, "modes": [{**d["modes"][0], "agent_mode": 5}]}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "max_agents": 5}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "max_agents": "many"}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "wake_idle": "soon"}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "virtual_cursor": "yes"}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "route_max_mb": "10"}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "daily_limit_usd": float("nan")}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "daily_limit_usd": -1}}),
    lambda d: json.dumps({**d, "settings": {**d["settings"], "daily_limit_usd": True}}),
])
def test_a_file_that_does_not_fit_changes_nothing(monkeypatch, tmp_path, change):
    path = tmp_path / "in.json"
    client = _backup_client(monkeypatch, path, _two_profiles())
    good = client._settings_file(with_keys=True)
    path.write_text(change(good), encoding="utf-8")
    client._import_settings()
    client.dialogs.messagebox.showerror.assert_called_once()
    path.write_text(json.dumps(good), encoding="utf-8")
    client.dialogs.messagebox.askokcancel.return_value = False  # a good one, but the user thought better of it
    client._import_settings()
    client.dialogs.messagebox.showerror.assert_called_once()
    client._save_settings_fn.assert_not_called()
    client._post_config.assert_not_called()


def test_editing_a_mode_does_not_change_which_one_is_used():
    saved = _two_profiles()
    client = _form_client(saved)
    client._edit_mode("deep")
    client._form["common_instructions"].set("깊이 생각해.")
    client._form["mode_name"].set("고수")
    payload = _save(client)
    assert saved["mode"] == "normal" and (payload["agent_mode"], payload["common_instructions"]) == ("normal", "먼저 물어봐.")
    assert (payload["model"], payload["fast_llm"]["model"]) == ("opus", "llama") and saved["common_instructions"] == "먼저 물어봐."
    assert [(m["mode_name"], m["common_instructions"]) for m in saved["modes"]] == [("Normal", "먼저 물어봐."), ("고수", "깊이 생각해.")]
    assert [m["name"] for m in payload["modes"] if m["chosen"]] == ["Normal"]

    client._edit_mode("")  # folded: what the fields still hold belongs to nobody
    client._form["common_instructions"].set("x")
    assert "x" not in [m["common_instructions"] for m in (_save(client), saved["modes"])[1]]
    client._form["own_screen"].set("0")
    client._form["max_agents"].set("7")
    client._form["mode"].set("deep")
    payload = _save(client)
    assert (payload["agent_mode"], payload["model"], payload["fast_llm"], saved["mode"]) == ("deep", "opus", None, "deep")
    assert (payload["own_screen"], payload["max_agents"]) == (False, 7)  # of the one in use, whichever that is
    assert (saved["own_screen"], saved["max_agents"]) == ("0", "7") and all("own_screen" not in m for m in saved["modes"])
    client._delete_mode(client._mode())  # another one has to take over
    assert client._mode()["id"] == "normal" == client._form["mode"].get()


def test_modes_can_be_made_chosen_and_deleted_and_the_brain_gets_the_chosen_one():
    saved = {"url": GROQ, "model": "m", "dialect": "openai", "agent_mode": "deep", "common_instructions": "물어봐."}
    client = _form_client(saved)  # from a version without modes: its instructions were for both of them
    assert [(m["mode_name"], m["agent_mode"], m["common_instructions"]) for m in client._modes] == [
        ("Normal", "normal", "물어봐."), ("Deep", "deep", "물어봐.")]
    assert client._mode()["id"] == "deep"
    payload = _save(client)
    assert (payload["agent_mode"], payload["own_screen"], payload["max_agents"], payload["max_tasks"]) == ("deep", True, 3, 1)

    _use(client, client._add_mode(client._mode(), mode_name="Deep", agent_mode="normal", common_instructions=""))
    for key, value in {"mode_name": "  게임   전용 ", "own_screen": "0", "max_agents": "", "max_tasks": "", "common_instructions": "짧게."}.items():
        client._form[key].set(value)
    payload = _save(client)
    assert (payload["agent_mode"], payload["common_instructions"], payload["own_screen"], payload["max_agents"], payload["max_tasks"]) == ("normal", "짧게.", False, 0, 1)
    assert (client._form["max_agents"].get(), client._form["max_tasks"].get()) == ("0", "1")  # the form shows what was saved
    assert [m["mode_name"] for m in saved["modes"]] == ["Normal", "Deep", "게임 전용"]
    assert (saved["agent_mode"], saved["common_instructions"]) == ("normal", "짧게.")  # all that older versions read

    client = _form_client(saved)  # reopened
    assert client._form["mode_name"].get() == "게임 전용" and client._form["max_agents"].get() == "0"
    copy = client._add_mode(client._mode())
    client._edit_mode(copy)
    assert client._form["mode_name"].get() == "게임 전용 2" and client._form["common_instructions"].get() == "짧게."
    client._form["mode_name"].set("Deep")  # taken: the drop-down shows nothing but names
    client._store_mode()
    assert client._modes[-1]["mode_name"] == "Deep 2" and client._mode()["mode_name"] == "게임 전용"
    client._delete_mode(client._modes[-1])
    client._form["mode"].set("deep")
    payload = _save(client)
    assert payload["agent_mode"] == "deep" and payload["common_instructions"] == "물어봐." and len(saved["modes"]) == 3
    assert [m["common_instructions"] for m in payload["modes"]] == ["물어봐.", "물어봐.", "짧게."]  # one or two models alike


def test_the_user_chooses_the_task_manager():
    from unittest.mock import Mock

    def manager(payload):
        return [m["name"] for m in payload["modes"] if m["manages"]]

    saved = _two_profiles()
    client = _form_client(saved, max_tasks="2")
    assert manager(_save(client)) == [] and saved["task_manager"] == ""  # automatic
    ident = client._add_mode(client._mode(), mode_name="관리자")
    client._form["task_manager"].set(ident)
    assert manager(_save(client)) == ["관리자"] and client._manager_able()

    client = _form_client(saved)  # reopened, and renamed
    client._edit_mode(ident)
    client._form["mode_name"].set("반장")
    assert manager(_save(client)) == ["반장"] and client._form["task_manager"].get() == ident

    drawn = _form_client(saved)  # the list on the screen follows when an agent before the chosen one is deleted
    drawn._t, drawn._frame, drawn._row, drawn._names_combo = lambda key: key, Mock(), Mock(), Mock()
    drawn._manager_fields(None, lambda key: drawn._form[key].set)
    options, chosen, pick = drawn._names_combo.call_args.args[2:]
    drawn._delete_mode(drawn._modes[0])
    assert options()[chosen()][0] == "반장"
    pick(chosen())
    assert drawn._form["task_manager"].get() == ident

    blank = client._add_profile("openai", "", "x")
    live = client._add_profile("gemini_live", "wss://generativelanguage.googleapis.com/ws", "m")
    for unable in (blank, live):  # the brain does not hear of it and chooses, and the settings say so
        client._form["fast_profile"].set(unable)
        assert not client._manager_able()
        assert manager(_save(client)) == [] and saved["task_manager"] == ident

    client._delete_mode(next(m for m in client._modes if m["id"] == ident))
    assert client._form["task_manager"].get() == "" and client._manager_able()
    assert manager(_save(client)) == [] and saved["task_manager"] == ""
    assert _form_client({**saved, "task_manager": "gone"})._form["task_manager"].get() == ""


def test_every_mode_has_its_own_ais(monkeypatch):
    saved = {**_two_profiles(), "agent_mode": "deep"}  # from a version without modes: there the planner acted in this one
    client = _form_client(saved)
    assert [(m["fast_profile"], m["planner_profile"]) for m in client._modes] == [("bb", "aa"), ("aa", "")]
    payload = _save(client)
    assert (payload["model"], payload["token"], payload["fast_llm"]) == ("opus", "sk-claude", None)
    assert [(p["id"], p["token"]) for p in payload["profiles"]] == [("aa", "sk-claude"), ("bb", "sk-groq")]
    assert [(m["name"], m["agent_mode"], m["fast_profile"], m["planner_profile"], m["chosen"]) for m in payload["modes"]] == [
        ("Normal", "normal", "bb", "aa", False), ("Deep", "deep", "aa", "", True)]

    _use(client, client._add_mode(client._mode(), mode_name="조사", fast_profile="bb"))
    client._form["use_for"].set("  간단한  검색 ")
    assert _save(client)["modes"][-1]["use_for"] == "간단한 검색" == saved["modes"][-1]["use_for"]
    assert client._mode_summary(client._mode()) == "Solo · 빠름" and client._mode_summary(client._modes[0]) == "Duo · 빠름 + 오푸스"

    # What is incomplete or talks in real time cannot do a sub-agent's work. Its key must not go to another server either.
    blank = client._add_profile("openai", "", "x")
    live = client._add_profile("gemini_live", "wss://generativelanguage.googleapis.com/ws", "m")
    client._add_mode(client._mode(), mode_name="빈", fast_profile=blank)
    client._add_mode(client._mode(), mode_name="실시간", fast_profile=live)
    _use(client, "deep")
    payload = _save(client)
    assert {p["id"] for p in payload["profiles"]} == {"aa", "bb"} and [m["name"] for m in payload["modes"]] == ["Normal", "Deep", "조사"]

    client._delete_profile(next(p for p in client._profiles if p["id"] == "bb"))  # which modes not shown right now use
    assert [(m["fast_profile"], m["planner_profile"]) for m in client._modes[:3]] == [("aa", "aa"), ("aa", ""), ("aa", "")]


def test_only_the_user_keeps_a_mode_the_ai_made():
    saved = _two_profiles()
    client = _form_client(saved, common_instructions="typed, not saved")
    made = {"mode_name": "Normal", "agent_mode": "deep", "fast_profile": "bb", "planner_profile": "", "use_for": "검색",
            "common_instructions": "먼저 물어봐.\n표로."}
    client._mode_made(**made)
    client._mode_made(**made)
    assert len(client._made_modes) == 1 and "modes" not in saved and not client._post_config.called
    client._keep_mode(client._made_modes[0], False)
    assert not client._made_modes and "modes" not in saved
    client._mode_made(**{**made, "fast_profile": "gone"})
    client._store_mode(), client._settle_modes()  # its AI was deleted meanwhile
    assert client._made_modes[0]["fast_profile"] == "aa"
    client._mode_made(**made)
    client._keep_mode(client._made_modes[0], True)
    assert [m["mode_name"] for m in saved["modes"]] == ["Normal", "Deep", "Normal 2"]
    assert saved["common_instructions"] == saved["modes"][0]["common_instructions"] == "먼저 물어봐."  # the form's edits wait for its own button
    payload = client._post_config.call_args.args[0]
    assert payload["modes"][-1]["use_for"] == "검색" and payload["modes"][0]["chosen"] and payload["fast_llm"]["model"] == "llama"
    assert client._mode()["id"] == "normal" and client._form["common_instructions"].get() == "typed, not saved"


def test_modes_travel_with_an_export_and_what_the_phone_app_wrote_becomes_one(monkeypatch, tmp_path):
    path = tmp_path / "out.json"
    old = _backup_client(monkeypatch, path, _two_profiles())
    _use(old, old._add_mode(old._mode(), mode_name="조사", agent_mode="normal", common_instructions="자세히."))
    old._form["max_agents"].set("7")
    old._form["max_tasks"].set("4")
    old._form["task_manager"].set("deep")
    old._edit_mode("normal")  # the file is about the one in use, not the one being edited
    old._export_settings()
    assert json.loads(path.read_text(encoding="utf-8"))["settings"]["common_instructions"] == "자세히."
    saved = {}
    new = _backup_client(monkeypatch, path, saved)
    new._import_settings()
    assert saved["modes"] == old._modes and new._mode()["mode_name"] == "조사"
    assert new._post_config.call_args.args[0]["max_agents"] == 7 and new._post_config.call_args.args[0]["max_tasks"] == 4
    assert saved["task_manager"] == "deep"

    data = json.loads(path.read_text(encoding="utf-8"))
    del data["modes"], data["settings"]["mode"]
    data["settings"].update(agent_mode="deep", common_instructions="폰에서 씀.\n")
    path.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(2):  # importing it again adds nothing
        new._saving = False
        new._import_settings()
        assert [m["mode_name"] for m in saved["modes"]] == ["Normal", "Deep", "조사", "Deep 2"]
        payload = new._post_config.call_args.args[0]
        assert (payload["agent_mode"], payload["common_instructions"]) == ("deep", "폰에서 씀.")
        _use(new, "normal")


def test_settings_of_an_older_version_still_take_the_live_values():
    from io import BytesIO
    from queue import Queue

    client = _form_client({})
    client._form, client._settings_win, client.ui_queue = None, None, Queue()
    client._opener_ref.open.side_effect = lambda url, timeout: BytesIO(json.dumps(
        {"llm": {"base_url": "https://api.x.ai/v1", "model": "live"}, "asr": {"mode": "http"},
         "common_instructions": "from config.toml"} if url.endswith("config") else {}).encode())
    client._load_settings_fn = lambda: {"url": "https://api.anthropic.com/v1", "model": "opus", "dialect": "openai"}
    client._start_form()
    client.ui_queue.get(timeout=5)[1]()
    assert client._notice == "unsaved" and client._reachable
    assert client._form["asr_mode"].get() == "http" and client._form["model"].get() == "opus"
    assert {m["common_instructions"] for m in client._modes} == {client._form["common_instructions"].get()} == {"from config.toml"}


def test_saved_effort_and_cleared_key_survive_a_restart(monkeypatch):
    posted, mode = [], "normal"

    class Opener:
        def open(self, req, timeout):
            posted.append((req.full_url, json.loads(req.data)))
            return io.BytesIO(b"{}")

    monkeypatch.setattr(miniskydive_win, "_NO_PROXY_OPENER", Opener())
    monkeypatch.setattr(miniskydive_win, "_load_saved_win_settings",
                        lambda: {"ui_language": "ko", "url": "http://127.0.0.1:11434/v1", "effort": "high", "token": "", "agent_mode": mode,
                                 "profiles": [{"id": "a", "name": "빠름", "dialect": "openai", "url": "https://api.openai.com/v1",
                                               "model": "small", "effort": "none", "web_search": "1", "instructions": "짧게"}],
                                 "instructions": "신중하게", "common_instructions": "물어봐",
                                 "fast_profile": "a", "api_keys": {"a@https://api.openai.com:443": "sk-a"},
                                 "voice": {"wake_enabled": False}, "keep_requests": True, "route_max_mb": 50, "history_days": 30,
                                 "hide_secrets": False, "daily_limit_usd": 20.0,
                                 "own_screen": "0", "max_agents": "2", "task_manager": "deep"})
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.ws_url = "ws://127.0.0.1:8790/v1/session"
    client._hydrate_saved_settings_to_backend()
    assert posted[0][1]["effort"] == "high" and posted[0][1]["token"] == ""
    assert posted[0][1]["agent_mode"] == "normal" and posted[0][1]["fast_llm"] == {
        "dialect": "openai", "url": "https://api.openai.com/v1", "model": "small", "effort": "none",
        "web_search": True, "instructions": "짧게", "token": "sk-a"}
    assert posted[0][1]["web_search"] is False
    assert (posted[0][1]["instructions"], posted[0][1]["common_instructions"]) == ("신중하게", "물어봐")
    assert posted[0][1]["voice"] == {"wake_enabled": False}
    assert (posted[0][1]["own_screen"], posted[0][1]["max_agents"]) == (False, 2)
    assert [(m["name"], m["fast_profile"], m["chosen"], m["manages"]) for m in posted[0][1]["modes"]] == [
        ("일반", "a", True, False), ("심층", "a", False, True)]
    assert posted[0][1]["profiles"][0]["token"] == "sk-a"
    posted.clear()
    mode = "deep"
    client._hydrate_saved_settings_to_backend()
    assert posted[0][1]["fast_llm"] is None and posted[0][1]["agent_mode"] == "deep" and posted[0][1]["common_instructions"] == "물어봐"
    assert posted[0][1]["keep_requests"] is True
    assert posted[0][1]["show_thoughts"] is True
    assert posted[0][1]["route_max_mb"] == 50 and "route_min_actions" not in posted[0][1]
    assert posted[0][1]["history_days"] == 30
    assert (posted[0][1]["hide_secrets"], posted[0][1]["daily_limit_usd"]) == (False, 20.0)
    assert not {"read_controls", "confirm_actions"} & posted[0][1].keys()  # never chosen here: config.toml holds


def test_what_the_brain_reports_is_shown(monkeypatch):
    answer = {"history_days": 7, "read_controls": False, "confirm_actions": False, "daily_limit_usd": 2.5}
    monkeypatch.setattr(miniskydive_win, "_NO_PROXY_OPENER",
                        type("Opener", (), {"open": lambda self, url, timeout: io.BytesIO(json.dumps(answer).encode())})())
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.ws_url = "ws://127.0.0.1:1/v1/session"
    client._sync_runtime_config_from_backend()
    assert {k: getattr(client, k) for k in answer} == answer and client.hide_secrets is True  # an older brain says nothing of it


def test_the_daily_limit_shows_what_is_set_and_warns_only_if_it_cannot_count():
    from unittest.mock import MagicMock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    for name in ("_group", "_row", "_label", "_combo", "_button", "_switch", "_segmented", "_checkbox", "_save_settings_fn",
                 "_post_config", "_draw_settings", "_warning"):
        setattr(client, name, MagicMock())
    client._sp, client._t, client.ws_url, client._form = int, lambda key, **kw: key, "ws://x", {"device_target": MagicMock()}
    client.ui_language_pref, client.theme_pref = "ko", "dark"
    client.route_min_actions, client.route_max_mb, client.history_days = 3, 10, 0

    def drawn(limit, known):
        client.daily_limit_usd, client._price_unknown = limit, lambda: not known
        client._warning.reset_mock()
        client._general_fields(MagicMock())
        _, options, current, choose = client._segmented.call_args_list[-4].args
        return options, current, choose, client._warning.called

    options, current, choose, warned = drawn(5.0, True)  # a float, as the brain and JSON say it
    assert options == [("0", "opt_no_limit"), ("1", "$1"), ("5", "$5"), ("10", "$10"), ("20", "$20")] and (current, warned) == ("5", False)
    choose("20")
    client._save_settings_fn.assert_called_once_with({"daily_limit_usd": 20.0})
    client._post_config.assert_called_once_with({"daily_limit_usd": 20.0})
    assert client.daily_limit_usd == 20
    options, current, _, warned = drawn(7.5, False)
    assert ("7.5", "$7.5") in options and (current, warned) == ("7.5", True)
    assert drawn(0.0, False)[1::2] == ("0", False)  # nothing is counted against no limit


@pytest.mark.parametrize(("here", "in_file", "named"), [
    ((True, True), (False, False), {"sw_confirm_actions", "sw_hide_secrets"}), ((True, False), (True, False), set()),
    ((False, True), (True, False), {"sw_hide_secrets"}), ((False, False), (True, True), set())])
def test_an_import_says_which_protection_it_turns_off(monkeypatch, tmp_path, here, in_file, named):
    path = tmp_path / "out.json"
    client = _backup_client(monkeypatch, path, _two_profiles(), agreed=False)
    client.confirm_actions, client.hide_secrets = in_file
    client._export_settings()
    client.confirm_actions, client.hide_secrets = here
    client._import_settings()
    question = client.dialogs.messagebox.askokcancel.call_args.args[1]
    assert {key for key in ("sw_confirm_actions", "sw_hide_secrets") if client._t(key) in question} == named
    assert (client.confirm_actions, client.hide_secrets) == here


def test_task_memory_choices_are_saved_and_sent_and_keep_a_value_from_the_config_file():
    from unittest.mock import MagicMock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    for name in ("_group", "_row", "_label", "_combo", "_button", "_switch", "_segmented", "_checkbox", "_save_settings_fn",
                 "_post_config", "_draw_settings", "_warning"):
        setattr(client, name, MagicMock())
    client._sp, client._t, client.ws_url, client._form = int, lambda key, **kw: key, "ws://x", {"device_target": MagicMock()}
    client.ui_language_pref, client.theme_pref = "ko", "dark"
    client.route_min_actions, client.route_max_mb, client.history_days = 2, 7, 0
    client._price_unknown = lambda: False
    client._general_fields(MagicMock())
    (_, times, now, pick_times), (_, sizes, size, pick_size) = [c.args for c in client._segmented.call_args_list[-2:]]
    assert ([v for v, _ in times], now) == (["1", "2", "3", "5"], "2")
    assert ([v for v, _ in sizes], size) == (["1", "5", "7", "10", "20"], "7")
    pick_times("3")
    pick_size("20")
    assert (client.route_min_actions, client.route_max_mb) == (3, 20)
    sent = [({"route_min_actions": 3},), ({"route_max_mb": 20},)]
    assert [c.args for c in client._save_settings_fn.call_args_list] == [c.args for c in client._post_config.call_args_list] == sent


def test_history_is_only_deleted_sooner_after_a_yes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    for name in ("_group", "_row", "_label", "_combo", "_button", "_switch", "_segmented", "_checkbox", "_save_settings_fn",
                 "_post_config", "_draw_settings", "_settings_win", "_warning"):
        setattr(client, name, MagicMock())
    client._sp, client._t, client.ws_url, client._form = int, lambda key, **kw: key, "ws://x", {"device_target": MagicMock()}
    client.ui_language_pref, client.theme_pref, client.route_min_actions, client.route_max_mb = "ko", "dark", 3, 10
    client._price_unknown = lambda: False
    ask = MagicMock(return_value=False)
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(messagebox=SimpleNamespace(askokcancel=ask)))

    def pick(value, now):
        client.history_days = now
        client._general_fields(MagicMock())
        _, options, current, choose = client._segmented.call_args_list[-3].args
        ask.reset_mock()
        client._post_config.reset_mock()
        choose(value)
        return [v for v, _ in options], current, ask.called, [c.args[0] for c in client._post_config.call_args_list]

    assert pick("30", now=0) == (["0", "90", "30", "7"], "0", True, []) and client.history_days == 0  # No
    assert pick("7", now=45) == (["0", "90", "45", "30", "7"], "45", True, []) and client.history_days == 45
    ask.return_value = True
    assert pick("30", now=0)[2:] == (True, [{"history_days": 30}]) and client.history_days == 30
    client._save_settings_fn.assert_called_once_with({"history_days": 30})
    assert pick("90", now=30)[2:] == (False, [{"history_days": 90}])  # longer, or for good: nothing is lost
    assert pick("0", now=7)[2:] == (False, [{"history_days": 0}])


@pytest.mark.parametrize(("here", "in_file", "warned"), [(0, 7, True), (30, 7, True), (7, 30, False), (7, 7, False), (7, 0, False)])
def test_an_import_says_when_it_would_delete_history(monkeypatch, tmp_path, here, in_file, warned):
    path = tmp_path / "out.json"
    client = _backup_client(monkeypatch, path, _two_profiles(), agreed=False)
    client.history_days = in_file
    client._export_settings()
    client.history_days = here
    client._import_settings()
    question = client.dialogs.messagebox.askokcancel.call_args.args[1]
    assert (client._t("confirm_history_days", n=in_file) in question) is warned and client.history_days == here


def test_switches_tell_the_brain_what_it_needs_to_know():
    from unittest.mock import MagicMock, patch

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._sp, client.p, client._label = int, MagicMock(), MagicMock()
    client._save_settings_fn, client._post_config = MagicMock(), MagicMock()
    client._clear_virtual_cursor, client._clear_rich_caption = MagicMock(), MagicMock()
    client.keep_requests_enabled, client.virtual_cursor_enabled, client.route_replies_to_captions = False, True, True
    client.show_thoughts = True
    for attr, sent in (("keep_requests_enabled", {"keep_requests": True}), ("show_thoughts", {"show_thoughts": False}),
                       ("virtual_cursor_enabled", {"virtual_cursor": False}), ("hide_secrets", {"hide_secrets": False}),
                       ("route_replies_to_captions", None)):
        client._save_settings_fn.reset_mock()
        client._post_config.reset_mock()
        with patch.object(ui_components, "_set_image"), patch.object(ui_components.theme, "render_switch"), \
                patch.object(ui_components, "_bind_click") as bind:
            client._switch(MagicMock(), attr)
            bind.call_args.args[1]()  # click
        client._save_settings_fn.assert_called_once_with(sent or {attr: False})
        assert [c.args for c in client._post_config.call_args_list] == ([(sent,)] if sent else [])
    client._clear_virtual_cursor.assert_called_once()
    client._clear_rich_caption.assert_called_once()


def test_glass_rim_is_clipped_and_leaves_entry_surface_seamless():
    for appearance in ("light", "dark"):
        p = ui_theme.get_palette(appearance)
        for scale in (1.0, 1.25, 1.5, 1.75, 2):
            w, h = round(560 * scale), round(52 * scale)
            bar = ui_theme.glass(w, h, h // 2, p["bar_bg"], scale=scale)
            assert bar.getpixel((0, 0))[3] == 0
            assert bar.getpixel((w - 1, h - 1))[3] == 0
            center = ui_theme.hex_to_rgba(p["bar_bg"])
            assert bar.getpixel((w // 2, h // 2)) == center
            assert bar.getpixel((w // 2, 1)) != center
            shine = ui_theme.reflection(bar, w // 2, scale)
            assert bar.getchannel("A").tobytes() == shine.getchannel("A").tobytes()
            assert shine.getpixel((w // 2, h // 2)) == center
            assert shine.getpixel((w // 2, 1)) != bar.getpixel((w // 2, 1))


def test_glass_disabled_uses_opaque_tk_without_native_windows(monkeypatch):
    from unittest.mock import Mock

    win = Mock()
    monkeypatch.setattr(ui_glass, "_enabled", lambda: False)
    ui_glass.attach(win, 26, 24, .7)
    win.attributes.assert_not_called()
    win.bind.assert_not_called()


def test_glass_lifecycle_hides_native_window_and_falls_back_on_error(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    windows = SimpleNamespace(user32=Mock())
    monkeypatch.setattr(ui_glass.ct, "windll", windows, raising=False)
    monkeypatch.setattr(ui_glass, "_enabled", lambda: True)
    monkeypatch.setattr(ui_glass._local, "engine", object(), raising=False)
    factory = Mock()
    monkeypatch.setattr(ui_glass, "_Surface", factory)

    def rect(_hwnd, bounds):
        bounds._obj.right = 560
        bounds._obj.bottom = 52
        return True

    windows.user32.GetParent.return_value = 101
    windows.user32.GetWindowRect.side_effect = rect
    win, handlers = Mock(), {}
    win.bind.side_effect = lambda event, callback, **kw: handlers.update({event: callback})
    event = SimpleNamespace(widget=win)
    ui_glass.attach(win, 26, 24, .7)
    handlers["<Map>"](event)
    handlers["<Configure>"](event)
    assert factory.call_count == 1
    factory.return_value.sync.assert_called_with(0, 0, 560, 52, 560)
    ui_glass.fit(win, 120)  # folding must not resize the native window
    factory.return_value.sync.assert_called_with(0, 0, 120, 52, 560)
    win.attributes.assert_called_with("-alpha", .7)
    handlers["<Unmap>"](event)
    factory.return_value.close.assert_called_once()
    assert win.glass_surface is None
    factory.side_effect = OSError("no compositor")
    handlers["<Map>"](event)
    win.attributes.assert_called_with("-alpha", 1.0)
    assert win.glass_surface is None


def test_settings_tabs_are_kept_until_what_they_show_changes():
    from unittest.mock import MagicMock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.root = MagicMock()
    client._frame = lambda _parent: MagicMock()
    client._settings_win = win = MagicMock(pages={}, nav_painters=dict.fromkeys(("api", "general", "shortcuts")))
    client._form = {k: MagicMock(get=MagicMock(return_value="")) for k in (
        "name", "dialect", "url", "model", "effort", "token", "asr_mode", "asr_endpoint", "asr_api_key", "device_target",
        "wake_enabled", "wake_idle", "wake_standby", "agent_mode", "planner_profile", "fast_profile", "web_search", "instructions", "common_instructions", "mode", "own_screen",
        "task_manager", "echo_outputs", "max_agents", "max_tasks")}
    client._modes = [{"id": "m", "mode_name": "one", "agent_mode": "deep", "fast_profile": "", "planner_profile": ""}]
    client._profiles, client._open, client._show_open, client._open_mode = [{"id": "a"}, {"id": "b"}], "a", "", ""
    client._clean_ascii_fn = str
    client._has_secret, client._keys, client._key_origin = {"token": False, "asr_api_key": False}, {}, ""
    client._asr_origin = ""
    client._models, client._notice, client._probing, client._probe_result, client._saving = [], "", "", None, False
    client.theme_pref, client.ui_language_pref = "dark", "ko"
    client.virtual_cursor_enabled = client.route_replies_to_captions = client.show_in_recordings = True
    client.show_thoughts = True
    client.keep_requests_enabled = True
    client.route_min_actions, client.route_max_mb, client.history_days = 2, 10, 0
    drawn = []
    client._draw_detail = lambda _page, tab: drawn.append(tab)

    def show(tab):
        client._settings_tab = tab
        client._show_tab()

    show("api")
    for _ in range(3):
        client._prebuild_tab(win)
    assert drawn == ["api", "general", "shortcuts"]
    for tab in ("general", "shortcuts", "api"):
        show(tab)
    client._form["model"].get.return_value = "typed"  # its field shows this without a redraw
    client._prebuild_tab(win)
    show("api")
    assert len(drawn) == 3

    drawn.clear()
    client._has_secret["token"] = True  # changed in place, by the reply of the backend
    client.virtual_cursor_enabled = False  # toggled in the ink drawer
    stale = win.pages["general"]
    client._prebuild_tab(win)
    assert drawn == ["general"]  # never the open tab, where the user may be typing
    stale.destroy.assert_called_once()
    show("shortcuts")
    show("api")
    assert drawn == ["general", "api"]
    for key in ("common_instructions", "instructions"):  # the text boxes do not follow their variables
        client._form[key].get.return_value = "from the backend"
        show("api")
    assert drawn == ["general", "api", "api", "api"]
    drawn[2:] = []
    client._settings_win = None
    client._prebuild_tab(win)  # a timer that outlives the window


def test_tool_motion_settles_and_reverses_without_leaving_a_timer_running():
    from windows.ui_components import _Spring

    spring = _Spring()
    spring.target = 3.
    assert spring.advance(.03)
    assert 0 < spring.value < 3 and spring.speed > 0
    spring.target = 0.
    for delta in [.016, .033, .1] * 8:
        spring.advance(delta)
    assert (spring.value, spring.speed) == (0., 0.)
    assert not spring.advance(.016)
    spring.target = 2.
    spring.advance(1.)
    assert spring.value == 2. and spring.speed == 0.


def test_the_models_esc_in_the_focused_bar_is_not_the_users_stop(monkeypatch):
    from unittest.mock import Mock
    from skydive_agent.actions import windows_executor

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._on_stop_clicked = Mock()
    windows_executor.WindowsExecutor()._vk_input(0x1B)
    client._on_escape()
    client._on_stop_clicked.assert_not_called()
    monkeypatch.setattr(windows_executor, "_LAST_SYNTHETIC_ESC_AT", -1.0)
    client._on_escape()
    client._on_stop_clicked.assert_called_once()


def test_bar_opens_under_a_resting_pointer_and_folds_once_pointer_and_typing_leave():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from windows.ui_components import _Spring

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    for name in ("root", "entry", "_pill", "_mic", "_send", "_redraw_rich_bar", "_show_tip", "_toggle_mic",
                 "_on_stop_clicked", "_position_cards"):
        setattr(client, name, Mock())
    client._area, client._bar_w, client._bar_h, client.dpi_scale = (0, 0, 1000, 800), 560, 58, 1.
    client._dock_x, client._bar_xy = 850, (850, 700)  # parked at the right edge
    client._shown_w, client._unfold, client._in_use, client._tools = 0, _Spring(), 0., {}
    client._active_drawer, client.task_active, client.live_on = None, False, True
    client.status_label = "Offline"
    client._motion, client._dragging, client._drag_origin = False, False, (60, 50)
    assert client._fit_bar(120) == 120 and client._bar_xy == (850, 700)

    def widths():
        result = []
        while client._unfold.advance(.016):
            result.append(client._fit_bar(120))
            assert 120 <= result[-1] <= 560 and client._bar_xy[0] + result[-1] <= 1000
        return result

    def tick(pointer, focus="", idle=0.):
        client.root.winfo_pointerxy.return_value = pointer
        client.root.tk.call.return_value = focus
        client._in_use -= idle
        client._hovered_at -= idle
        client._follow_pointer()
        return client._unfold.target

    pill, outside = (900, 720), (100, 100)
    client._hover_control(client._pill)
    assert tick(pill) == 0  # just passing over
    client.task_active = True
    assert tick(pill, idle=1) == 0  # opening leftwards would move Stop away from the pointer
    client._press_pill()
    client._on_stop_clicked.assert_called_once()
    client._bar_w = 150
    assert tick(pill) == 1  # there is room, so the pill stays put
    client._bar_w, client.task_active = 560, False
    opening = widths()
    assert opening == sorted(opening) and 120 < opening[2] < opening[-1] == 560
    client.root.focus_force.assert_not_called()  # another app may be typing
    client.entry.focus_force.assert_not_called()

    client._hover_control(None)
    assert tick((500, 720), idle=1) == 1
    assert tick(outside) == 1  # a short slip off the edge
    client._active_drawer = "api"  # copying a key from the browser must not strand the open drawer
    assert tick(outside, idle=1) == 1
    client._active_drawer = None
    assert tick(outside, focus=".", idle=1) == 0  # an activated window is not typing
    assert widths()[-1] == 120 and client._bar_xy == (850, 700)

    client._press_pill()
    client._press_pill()  # a double click must not fold it again
    client.entry.focus_force.assert_called()
    widths()
    assert tick(outside, focus=str(client.entry), idle=1) == 1
    assert tick(outside, idle=1) == 0  # the click elsewhere took the focus
    client._toggle_mic.assert_not_called()

    client._set_unfolded(True)
    client.root.focus_set.reset_mock()
    client.root.tk.call.side_effect = lambda *args: ".!toplevel" if args[0] == "winfo" else ".!toplevel.!entry"
    assert tick(outside, idle=1) == 0
    client.root.focus_set.assert_not_called()  # typing in Settings goes on
    client.root.tk.call.side_effect = None

    client._set_unfolded(True)
    widths()
    client._work_area = lambda *_at: (0, 0, 1000, 800)
    client._rich_on_drag_move(SimpleNamespace(x_root=2000, y_root=450))
    client._on_drag_end(client._open_to_type)
    assert client._bar_xy == (440, 400) and client._dock_x == 880  # an open bar can still be parked right
    client._set_unfolded(False)
    assert widths()[-1] == 120 and client._bar_xy == (880, 400)


def test_a_click_on_the_bar_leaves_the_window_in_front_while_the_ai_works(monkeypatch):
    """Else the keys that the AI presses go to the bar, and a game that it plays stops."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    styles, hwnds = {}, {}
    user = SimpleNamespace(GetParent=lambda wid: wid, GetWindowLongW=lambda hwnd, _n: styles.setdefault(hwnd, 0x88),
                           SetWindowLongW=lambda hwnd, _n, style: styles.update({hwnd: style}))
    monkeypatch.setattr(ui_components, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ui_components, "ctypes", SimpleNamespace(windll=SimpleNamespace(user32=user)))
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    for number, name in enumerate(("root", "_drawer_win", "_reply_win"), 1):
        setattr(client, name, Mock(**{"winfo_id.return_value": number}))
        hwnds[name] = number
    stays_behind = lambda: [name for name, hwnd in hwnds.items() if styles.get(hwnd, 0) & 0x08000000]  # noqa: E731

    client._active_drawer, client.task_active = "activity", True
    client._leave_keyboard()
    assert stays_behind() == ["root", "_drawer_win", "_reply_win"]
    client.task_active = False
    client._leave_keyboard()
    assert stays_behind() == [] and set(styles.values()) == {0x88}
    client._active_drawer, client.task_active = "api", True  # a key is typed into this one
    client._leave_keyboard()
    assert stays_behind() == ["root", "_reply_win"]


def test_the_pill_stops_a_task_and_mutes_the_microphone_while_waiting():
    import time
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._on_stop_clicked, client._open_to_type, client._post_net = Mock(), Mock(), Mock()
    client._redraw_rich_bar, client._wake_live_event = Mock(), Mock()
    client._rich_ui = client.live_on = client.task_active = True
    client.status_label, client._task_ended = "Working", 0.
    assert client._pill_action()[0] == "btn_stop"
    client._press_pill()
    client._on_stop_clicked.assert_called_once()

    client.task_active, client.status_label, client._task_ended = False, "Listening", time.monotonic()
    client._press_pill()
    assert client.live_on  # the second click on Stop came after the task had ended
    client._task_ended -= 1
    assert client._pill_action()[0] == "btn_mute"
    client._press_pill()
    assert not client.live_on and client.status_label == "Paused"
    client._post_net.assert_called_with("json", {"type": "live.stop", "data": {}})
    assert client._pill_action()[0] == "btn_unmute"
    client._press_pill()
    assert client.live_on
    client._post_net.assert_called_with("json", {"type": "live.start", "data": {}})

    client._open_to_type.assert_not_called()
    client._silent = True
    assert client._pill_action() is None
    client._silent, client.status_label = False, "Reconnecting"
    assert client._pill_action() is None
    client._press_pill()
    client._open_to_type.assert_called_once()
    assert client.live_on
    client._on_stop_clicked.assert_called_once()


def test_glass_corner_matches_native_clip_and_center_stays_flat():
    glass = ui_theme.glass(840, 78, 39, "#161B24", scale=1.5)
    # The native compositor flattens its cubic at this pixel. A circular clip
    # double-tints it, creating a dark speck along the 150% DPI silhouette.
    assert glass.getpixel((13, 9))[3] == 0
    assert glass.getpixel((14, 9))[3] == 255
    for x in (80, 227, 420, 725):
        assert glass.getpixel((x, 39)) == (22, 27, 36, 255)
    assert glass.getpixel((420, 0))[0] < 50
    reflected = ui_theme.reflection(glass, 420, 1.5, amount=0.)
    assert reflected.tobytes() == glass.tobytes()


def test_live_lens_updates_stop_on_unmap(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    user = Mock()
    def rect(_hwnd, bounds):
        bounds._obj.right, bounds._obj.bottom = 560, 52
        return True

    user.GetParent.return_value = 101
    user.GetWindowRect.side_effect = rect
    monkeypatch.setattr(ui_glass.ct, "windll", SimpleNamespace(user32=user), raising=False)
    monkeypatch.setattr(ui_glass, "_enabled", lambda: True)
    monkeypatch.setattr(ui_glass._local, "engine", object(), raising=False)
    factory = Mock()
    monkeypatch.setattr(ui_glass, "_Surface", factory)
    win, handlers = Mock(), {}
    win.bind.side_effect = lambda event, callback, **kw: handlers.update({event: callback})
    event = SimpleNamespace(widget=win)
    ui_glass.attach(win, 26, 24, .65, fill="#161B24")
    handlers["<Map>"](event)
    handlers["<Configure>"](event)
    factory.return_value.lens.tint.assert_called_once_with("#161B24", .65)
    assert win.after.call_count == 1
    handlers["<Unmap>"](event)
    win.after_cancel.assert_called_once_with(win.after.return_value)
    factory.return_value.close.assert_called_once()
    assert win.glass_surface is None


def test_glass_is_independent_of_system_theme_and_persists(tmp_path, monkeypatch):
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: tmp_path / "settings.json")
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._rich_ui = False
    client._save_settings_fn = miniskydive_win._save_win_settings
    client.set_theme("glass")
    saved = miniskydive_win._load_saved_win_settings()
    assert saved["theme"] == "glass"
    for system in ("light", "dark"):
        monkeypatch.setattr(ui_theme, "detect_windows_theme", lambda: system)
        assert ui_theme.resolve_theme("auto") == system
        assert ui_theme.resolve_theme(saved["theme"]) == "glass"
        assert client._palette() == ui_theme.PALETTES["glass"]
        assert client._palette()["bar_bg"] == "#000000"
        assert set(client._palette()) == set(ui_theme.PALETTES[system])
    assert ui_i18n.tr("zh-CN", "opt_glass") == "纯液态玻璃"
    assert ui_i18n.tr("en", "opt_glass") == "Clear Glass"


KEYS = {"token": "sk-one", "asr_api_key": "sk-two", "api_keys": {"https://a.example:443": "sk-one", "https://b.example:443": "sk-three"}}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows account encryption")
def test_saved_keys_are_encrypted_and_plain_ones_are_converted_at_start(tmp_path, monkeypatch):
    from unittest.mock import Mock

    path = tmp_path / "settings.json"
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: path)
    monkeypatch.setattr(miniskydive_win, "_load_tk_or_fallback", lambda _url: (None, None))
    monkeypatch.setattr(miniskydive_win, "MiniSkydiveWindowsClient", Mock())
    monkeypatch.setattr(sys, "argv", ["miniskydive_win.py"])

    path.write_text(json.dumps({"model": "m", **KEYS}), encoding="utf-8")  # written by an older version
    for _start in range(2):
        miniskydive_win.main()
        assert "sk-" not in path.read_text(encoding="utf-8")
        assert miniskydive_win._load_saved_win_settings() == {"model": "m", **KEYS}
    miniskydive_win._save_win_settings({"theme": "dark", "token": ""})  # "" means the server needs no key
    assert miniskydive_win._load_saved_win_settings() == {"model": "m", "theme": "dark", **KEYS, "token": ""}
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]

    # An older version ran in between: it cannot see "secrets" and saves only the key entered there.
    later = {"token": "sk-later", "api_keys": {"https://a.example:443": "sk-later"}}
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | later), encoding="utf-8")
    miniskydive_win.main()
    assert "sk-" not in path.read_text(encoding="utf-8")
    loaded = miniskydive_win._load_saved_win_settings()
    assert loaded["token"] == "sk-later"
    assert loaded["api_keys"] == {"https://a.example:443": "sk-later", "https://b.example:443": "sk-three"}

    path.write_text("{broken", encoding="utf-8")
    miniskydive_win.main()
    assert path.read_text(encoding="utf-8") == "{broken"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows account encryption")
def test_keys_this_account_cannot_read_are_kept_until_new_ones_are_entered(tmp_path, monkeypatch, capsys):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(miniskydive_win, "_win_settings_path", lambda: path)
    path.write_text(json.dumps({"model": "m", "secrets": "AAAA"}), encoding="utf-8")  # copied from another PC
    miniskydive_win._save_win_settings({"theme": "dark"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"model": "m", "secrets": "AAAA", "theme": "dark"}
    assert "enter them again" in capsys.readouterr().out
    miniskydive_win._save_win_settings({"token": "sk-new"})
    assert miniskydive_win._load_saved_win_settings() == {"model": "m", "theme": "dark", "token": "sk-new"}

    before = path.read_bytes()
    monkeypatch.setattr(miniskydive_win, "_dpapi", lambda *_a, **_k: 1 / 0)
    miniskydive_win._save_win_settings({"token": "sk-plain"})
    assert path.read_bytes() == before  # never falls back to plain text


def test_clear_glass_keeps_ink_opaque_and_matte_transparent():
    from PIL import Image

    frame = Image.new("RGBA", (80, 34), (0, 0, 0, 0))
    frame.paste((255, 255, 255, 0), (31, 10, 49, 25))
    frame.putpixel((16, 8), (5, 235, 110, 0))
    alpha = ui_glass._ink_alpha(frame)
    assert alpha.getpixel((0, 0)) == 0
    assert alpha.getpixel((33, 14)) == 255
    assert 0 < alpha.getpixel((30, 14)) < 255
    assert alpha.getpixel((16, 8)) >= 235


def test_switching_clear_glass_restores_opacity_and_releases_overlay(monkeypatch):
    from unittest.mock import Mock
    from types import SimpleNamespace

    user = Mock()
    user.GetParent.return_value = 101
    def get_rect(_owner, rect):
        rect._obj.right, rect._obj.bottom = 560, 52
        return True

    user.GetWindowRect.side_effect = get_rect
    monkeypatch.setattr(ui_glass.ct, "windll", SimpleNamespace(user32=user), raising=False)
    monkeypatch.setattr(ui_glass, "_enabled", lambda: True)
    monkeypatch.setattr(ui_glass._local, "engine", object(), raising=False)
    factory, ink = Mock(), Mock()
    factory.return_value.ink = None
    monkeypatch.setattr(ui_glass, "_Surface", factory)
    monkeypatch.setattr(ui_glass, "_Ink", ink)
    win = Mock()
    ui_glass.attach(win, 26, 24, .65, fill="#161B24")
    win.glass_sync()
    ui_glass.tint(win, "#000000", clear=True)
    assert win.glass_surface.ink == ink.return_value
    ink.assert_called_once_with(101, False, False)
    win.attributes.assert_called_with("-alpha", .055)
    ui_glass.tint(win, ui_theme.get_palette("light")["bar_bg"], opacity=.92)
    ink.return_value.close.assert_called_once()
    assert win.glass_surface.ink is None
    win.attributes.assert_called_with("-alpha", .92)
    ui_glass.tint(win, ui_theme.get_palette("dark")["bar_bg"], opacity=.65)
    win.attributes.assert_called_with("-alpha", .65)
    assert factory.call_count == 1


def test_light_theme_distinguishes_text_from_hint_and_lightens_bar():
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.theme_pref = "light"
    palette = client._palette()
    for rgb in zip(*(ui_theme.hex_to_rgba(palette[name])[:3] for name in ("fg", "secondary", "muted", "bar_bg"))):
        assert 0 < rgb[0] < rgb[1] < rgb[2] < rgb[3]
    light_opacity = client._bar_opacity
    # The light theme should stay bright even with a black desktop underneath.
    for surface, alpha in (("bar_bg", light_opacity), ("caption_bg", light_opacity),
                           ("win_bg", client._window_opacity), ("sidebar_bg", client._window_opacity)):
        visible = ui_theme.blend_hex(palette[surface], "#000000", alpha)
        assert min(ui_theme.hex_to_rgba(visible)[:3]) >= 230
        assert alpha < 1
    client.theme_pref = "dark"
    client._palette()
    assert client._bar_opacity == .65 and client._window_opacity == .84


def test_caption_wrap_preserves_sentences_words_and_hard_breaks():
    from unittest.mock import Mock

    # Equal advances let us check break positions even on hosts without CJK fonts.
    font = Mock()
    font.getbbox.side_effect = lambda line: (0, 0, len(line), 1)
    wrap = ui_theme._caption_lines
    assert wrap("今天完成了三项任务，明天继续核对。", font, 12) == ["今天完成了三项任务，", "明天继续核对。"]
    assert len(wrap("完成工作后，明天继续核对清单。", font, 8)) == 2
    assert wrap("Start testing now", font, 10) == ["Start", "testing", "now"]
    assert wrap("A\n\nB", font, 10) == ["A", "", "B"]
    assert wrap("abcdefghij", font, 4) == ["abcd", "efgh", "ij"]
    lines = wrap("明天整理记录，完成。", font, 6)
    assert "".join(lines) == "明天整理记录，完成。"
    assert all(len(line) <= 6 and not line.startswith(("，", "。")) for line in lines)


def test_caption_ink_fits_available_width_and_renders_both_lines():
    for appearance in ("light", "dark", "glass"):
        color = ui_theme.get_palette(appearance)["fg"]
        for px in (16, 20, 24, 28, 32):
            line = ui_theme.typography("Hello", px, color, appearance=appearance)
            caption = ui_theme.typography("Hello\nHello", px, color, appearance=appearance, max_width=line.width)
            assert caption.width == line.width and caption.height > 2 * line.height
            alpha = caption.getchannel("A")
            assert alpha.crop((0, 0, line.width, line.height)).getbbox()
            assert alpha.crop((0, caption.height - line.height, line.width, caption.height)).getbbox()
            wrapped = ui_theme.typography("Hello " * 12, px, color, appearance=appearance, max_width=line.width * 3)
            assert wrapped.width <= line.width * 3 and wrapped.height > caption.height


def test_caption_refresh_updates_ink_without_resetting_click_through(monkeypatch):
    from unittest.mock import Mock, call
    from windows import ui_components

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.theme_pref = "glass"
    client.p = client._palette()
    client._sp = round
    client._bar_w = 560
    client._caption_win = client._reply_win = None
    client._floating_window = Mock()
    client._panel = Mock()
    client._label = Mock()
    client._show_card = Mock()
    client._hwnd_of = Mock(return_value=123)
    client._set_click_through = Mock()
    set_image = Mock()
    monkeypatch.setattr(ui_components, "_set_image", set_image)
    monkeypatch.setattr(ui_components, "sys", Mock(platform="win32"))
    client._show_rich_caption("First")
    win = client._caption_win
    assert win.bind.call_args.args[0] == "<Map>"
    win.bind.call_args.args[1](Mock(widget=win))
    first = set_image.call_args.args[1]
    client._show_rich_caption("Second\nLine")
    assert set_image.call_args.args[1].height > first.height
    assert client._caption_text.configure.call_args_list == [call(text="First"), call(text="Second\nLine")]
    client._floating_window.assert_called_once()
    client._set_click_through.assert_called_once_with(123)


@pytest.mark.parametrize("bar_top", (900, 0))
@pytest.mark.parametrize("in_card", (False, True))
def test_speech_leaves_the_answer_on_screen(monkeypatch, in_card, bar_top):
    import queue
    import threading
    from unittest.mock import MagicMock, Mock

    def window():
        win = MagicMock()
        win.winfo_reqwidth.return_value, win.winfo_reqheight.return_value = 300, 50
        return win

    clock = Mock(return_value=100.0)
    monkeypatch.setattr(miniskydive_win.time, "monotonic", clock)
    monkeypatch.setattr(ui_components, "_set_image", Mock())
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.theme_pref, client.ui_language_pref = "glass", "en"
    client.p, client.tk, client.root, client.canvas = client._palette(), MagicMock(), Mock(), MagicMock()
    client._sp, client._rich_ui, client.route_replies_to_captions = round, True, not in_card
    client._area, client._bar_xy, client._dock_x = (0, 0, 1920, 1080), (600, bar_top), 600
    client._bar_w, client._bar_h = 560, 52
    client._drawer_win = client._reply_win = client._caption_win = client._heard_win = None
    client._ink_items, client._ink_layers, client._text_layers = [], [], []
    client._caption_ids, client._cursor_item_ids = [], []
    client._caption_expiry = client._cursor_expiry = client._reply_expiry = 0.0
    client.ui_queue, client.stop_flag, client._post_net, client.executor = queue.Queue(), threading.Event(), Mock(), Mock()
    client._floating_window = window
    for name in ("_panel", "_card_header", "_font", "_tick_rich_waveform", "_follow_pointer"):
        setattr(client, name, MagicMock())
    client._label = lambda *_args, **_kw: MagicMock()

    def recv(*event):
        client.ui_queue.put(event)
        client._ui_tick()

    answer = lambda: client._reply_win if in_card else client._caption_win  # noqa: E731
    new_request = ("ink", {"shape": "clear", "params": {"keep_pinned": True}})
    recv("say", "It is 25 degrees")
    first, place = answer(), answer().geometry.call_args
    recv("heard", "and tomorrow")
    heard = client._heard_win
    heard.winfo_reqheight.return_value = 200
    recv("heard", "and tomorrow in Seoul " * 40)  # a long speech does not take the answer's card either
    recv(*new_request)
    assert answer() is first and client._heard_win is heard
    first.destroy.assert_not_called()
    assert first.geometry.call_args == place  # the answer stays where it is being read
    top, height = (int(place.args[0].split("+")[2]), 50)
    heard_top = int(heard.geometry.call_args.args[0].split("+")[2])
    assert heard_top + 200 <= top or heard_top >= top + height

    clock.return_value += 5
    recv("say", "Tomorrow: 27 degrees")
    assert answer() and client._heard_win is heard  # a new answer replaces the old one only
    clock.return_value += 2
    client._ui_tick()
    assert answer() and client._heard_win is None

    recv("heard", "stop")
    client._on_stop_clicked()
    assert client._caption_win is None and client._heard_win  # Stop still takes the caption away
    recv("say", "Stopped")
    recv("ink", {"shape": "clear", "params": {}})
    assert client._caption_win is None


def test_typography_keeps_ink_color_and_aligned_baselines():
    # Use ASCII here so this also runs on builders without Windows CJK fonts.
    for appearance in ("light", "dark", "glass"):
        color = ui_theme.get_palette(appearance)["muted"]
        for size in (12, 15, 23, 30):
            line = ui_theme.typography("MiniSkydive", size, color, appearance=appearance)
            cap = ui_theme.typography("Mini", size, color, appearance=appearance)
            assert line.height == cap.height
            assert line.width > cap.width
            assert line.getchannel("A").getbbox()
            assert line.getchannel("A").getpixel((0, 0)) == 0
            assert line.convert("RGB").getextrema() == tuple((c, c) for c in ui_theme.hex_to_rgba(color)[:3])


def test_typography_uses_static_fallback_without_variation_axes(monkeypatch):
    from unittest.mock import Mock
    font = Mock()
    font.set_variation_by_axes.side_effect = OSError("no variation axes")
    monkeypatch.setattr(ui_theme.ImageFont, "truetype", Mock(return_value=font))
    fallback = Mock()
    monkeypatch.setattr(ui_theme, "load_pil_font", fallback)
    for latin, mono in ((False, False), (True, False), (True, True)):
        result = ui_theme._text_face.__wrapped__(52, 620, latin, mono)
        assert result is fallback.return_value
        fallback.assert_called_with(52, bold=True, mono=mono, latin=latin, hangul=False)


@pytest.fixture(params=[True, False])
def windows_fonts(request, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("uses the fonts that ship with Windows")
    if not request.param:  # Windows versions without Noto fall back to Malgun Gothic
        monkeypatch.setattr(ui_theme, "_text_face", lambda size, weight, latin, mono, hangul: ui_theme.load_pil_font(
            size, bold=weight >= 580, latin=latin, hangul=hangul))


@pytest.mark.parametrize("pair", ["가힣", "ㅋㅎ"])
def test_hangul_is_drawn_with_real_glyphs(windows_fonts, pair):
    # Missing glyphs are all the same box
    first, second = (ui_theme.typography(c, 15, "#000000").tobytes() for c in pair)
    assert first != second


def test_emoji_are_drawn_in_color_beside_the_text(windows_fonts):
    def draw(text, px=16, **kw):
        return ui_theme.typography(text, px, "#FFFFFF", **kw)

    # Missing glyphs are all the same box, in the text color
    assert draw("😀").tobytes() != draw("🎉").tobytes()
    assert draw("😀").convert("RGB").getextrema() != ((255, 255),) * 3
    assert draw("★ 1").convert("RGB").getextrema() == ((255, 255),) * 3
    # Pillow cannot join sequences, and must not draw boxes for the joiners
    for joined, plain in (("❤️", "❤"), ("👍🏽", "👍"), ("👨‍👩‍👧", "👨"), ("1️⃣", "1")):
        assert draw(joined).tobytes() == draw(plain).tobytes()
    for px in (12, 16, 20, 24, 32):
        for text in ("안녕", "Done"):
            line, mixed = draw(text, px), draw(f"{text} 😀", px)
            assert mixed.height == line.height and mixed.width > line.width
        assert draw("안녕하세요 😀 반가워요 🎉 " * 3, px, max_width=px * 10).width <= px * 10


def test_glass_text_shadow_is_local_and_does_not_wrap():
    from PIL import Image

    frame = Image.new("RGBA", (51, 51), (0, 0, 0, 0))
    frame.paste((255, 255, 255, 0), (24, 10, 27, 32))
    frame.paste((255, 255, 255, 0), (24, 47, 27, 51))
    alpha = ui_glass._ink_alpha(frame)
    assert alpha.getpixel((25, 0)) == 0
    assert alpha.getpixel((25, 17)) == 255
    assert alpha.getpixel((25, 32)) > alpha.getpixel((25, 9)) > 0
    assert alpha.getpixel((18, 17)) == 0


def test_one_task_does_not_wipe_away_what_another_has_just_reported():
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._reply_win, client._task_replies = None, {}

    def show(text):
        shown = client._with_other_tasks(text)
        client._reply_win = object()
        return shown

    assert not client._joins_card("Opening Word") and client._joins_card("[Trip] Ten days")
    assert show("[Trip] Ten days") == "[Trip] Ten days" and client._joins_card("Opening Word")
    assert show("[Gomoku] I won") == "[Gomoku] I won\n\n[Trip] Ten days"
    assert show("[Gomoku] Another one?") == show("[Gomoku] Another one?") == "[Gomoku] Another one?\n\n[Trip] Ten days"
    assert show("Word is open") == "Word is open\n\n[Gomoku] Another one?\n\n[Trip] Ten days"
    client._reply_win = None  # closed by the user
    assert show("Hello") == "Hello" and not client._joins_card("Hello")
    assert show("[Gomoku] I won") == "[Gomoku] I won"


def test_stop_in_the_task_list_ends_only_that_task_while_others_run():
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._post_net, client._on_stop_clicked = Mock(), Mock()
    client.tasks_history = [{"task_id": "s_1/2", "state": "active"}, {"task_id": "s_1/1", "state": "active"}]
    client._stop_task(client.tasks_history[0])
    client._post_net.assert_called_once_with("json", {"type": "task.dismiss", "data": {"task_id": "2"}})
    client.tasks_history[0]["state"] = "stopped"
    client._stop_task(client.tasks_history[1])
    client._on_stop_clicked.assert_called_once()


def test_the_list_shows_what_each_sub_agent_does_and_for_how_long(monkeypatch):
    from unittest.mock import Mock

    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client._post_net, client._on_stop_clicked, client.ui_language_pref = Mock(), Mock(), "ko"
    client.tasks_history = [{"task_id": "s/2", "title": "b", "state": "done", "notes": []},
                            {"task_id": "s/1", "title": "a", "state": "done", "notes": []}]
    monkeypatch.setattr(ui_components.time, "monotonic", lambda: 10_000.0)
    job = {"id": "helper-1", "job": "벤치 반복", "task_id": "s/1", "agent": ""}
    client._show_helpers([{**job, "seconds": 0.0}, {**job, "id": "helper-2", "seconds": None}])
    b, a = client.tasks_history
    assert client._is_running(a) and not client._is_running(b)  # its card is closed, but the work is not done
    assert [client._worked_for(h) for h in client._helpers_of(a)] == ["방금 시작", "대기 중"]
    assert client._count(client.helpers) == "하위 에이전트 1개 · 대기 1개" and client._count(client.helpers[:1]) == "하위 에이전트 1개"
    for now, text in ((10_061, "1분째"), (13_599, "59분째"), (10_000 + 2 * 3600 + 300, "2시간 5분째")):
        monkeypatch.setattr(ui_components.time, "monotonic", lambda now=now: float(now))
        assert client._worked_for(client.helpers[0]) == text

    client._stop_task(a)
    client._on_stop_clicked.assert_called_once()
    b["state"] = "active"
    client._stop_task(a)  # only the sub-agents of that one
    client._post_net.assert_called_once_with("json", {"type": "task.dismiss", "data": {"task_id": "1"}})

    client._show_helpers([{**job, "task_id": "s/0", "seconds": 1.0}])  # its task is not in the list any more
    assert client.tasks_history[0]["title"] == "벤치 반복" and client._is_running(client.tasks_history[0])
    assert client.tasks_history[0]["began"] == client.helpers[0]["began"]
    client._end_stale_tasks()
    assert not client.helpers and not any(map(client._is_running, client.tasks_history))


def test_a_running_task_has_the_name_of_its_agent_and_a_clock_of_its_own(monkeypatch):
    client = miniskydive_win.MiniSkydiveWindowsClient.__new__(miniskydive_win.MiniSkydiveWindowsClient)
    client.tasks_history, client.ui_language_pref = [], "ko"

    def at(minutes, **card):
        monkeypatch.setattr(ui_components.time, "monotonic", lambda: 1000.0 + 60 * minutes)
        client._record_task("벤치", task_id="s/1", **card)
        return client._worked_for(client.tasks_history[0])

    assert at(0, agent="Solo") == "방금 시작" and at(5, notes=["x"]) == "5분째"  # a note does not start it again
    assert client.tasks_history[0]["agent"] == "Solo"
    client.helpers = [{"task_id": "s/1"}]
    assert at(6, state="done") == "6분째" and at(8) == "8분째"  # its sub-agents have been at it all the time
    client.helpers = []
    at(9, state="done")
    assert at(60) == "방금 시작"  # the user has come back to it
