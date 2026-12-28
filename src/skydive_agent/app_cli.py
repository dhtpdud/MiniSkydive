"""`skydive-agent app`: the running MiniSkydive app from the command line, for its user, for scripts and for AIs.

The brain passes every command on to the app (`POST /v1/app`). The app keeps its settings itself: it hands them out as
the document that Settings > General > Backup exports, never with API keys, and takes back a changed one, so whatever
the settings window checks and saves is checked and saved here as well.
"""
from __future__ import annotations

import argparse
import copy
import getpass
import json
import os
import re
import sys
import uuid
from typing import Any, Callable

import httpx

from .llm.providers import EFFORTS, PRESETS

DIALECTS = ("qwen4", "deepseek", "openai", "openai_realtime", "gemini", "gemini_live")
METHODS = {"duo": "normal", "solo": "deep"}  # as the settings window calls them, and as they are saved
ON_OFF = {"on": True, "true": True, "1": True, "off": False, "false": False, "0": False}

# These belong to the agents. The document repeats those of the agent in use, for the phone app and older versions.
_OF_AGENTS = ("mode", "agent_mode", "fast_profile", "planner_profile", "common_instructions")
_SWITCHES = ("own_screen", "wake_enabled", "wake_standby")  # "0" or "1" in the document
_CHOICES = {
    "theme": ("auto", "light", "dark", "glass"), "ui_language": ("auto", "en", "ko", "zh-CN"),
    "device_target": ("windows", "android"), "asr_mode": ("local", "http"),
}
_LONG = 200


def add_parser(sub: Any) -> None:
    app = sub.add_parser("app", help="Control the running MiniSkydive app: settings, model profiles, agents, listening, tasks")
    app.add_argument("--port", type=int, default=int(os.environ.get("SKYDIVE_DS_PORT") or 8790))
    cmd = app.add_subparsers(dest="app_cmd", required=True)
    cmd.add_parser("status", help="What the app is doing")
    listen = cmd.add_parser("listen", help="Turn the microphone on or off")
    listen.add_argument("state", choices=("on", "off"))
    send = cmd.add_parser("send", help="Give the app's AI a task, as if typed into its bar")
    send.add_argument("text")
    cmd.add_parser("stop", help="Stop the app's running task")
    window = cmd.add_parser("open", help="Open a window of the app")
    window.add_argument("window", nargs="?", default="settings",
                        choices=("settings", "general", "permissions", "shortcuts", "history"))
    cmd.add_parser("quit", help="Close the app")

    settings = cmd.add_parser("settings", help="Show the settings, or change one").add_subparsers(dest="action")
    one = settings.add_parser("set", help="Change one setting: a name from the list, and on|off, a number or a text")
    one.add_argument("key")
    one.add_argument("value", help="for task_manager: the name of an agent, or auto; "
                     "for history_days: delete conversations and screenshots after so many days, 0 = never; "
                     "for daily_limit_usd: US dollars a day, 0 = no limit. "
                     "confirm_actions and hide_secrets can only be turned on here: off is for the user, in the settings window")

    profile = cmd.add_parser("profile", help="Model profiles: one AI on one server each").add_subparsers(dest="action", required=True)
    agent = cmd.add_parser("agent", help="Agents: which model profiles work together, and how").add_subparsers(dest="action", required=True)
    for group, actions in ((profile, {"add": "Make a profile", "set": "Change a profile", "delete": "Delete a profile and its key",
                                      "test": "Send its model a test request", "models": "List what its server offers"}),
                           (agent, {"add": "Make an agent", "set": "Change an agent", "delete": "Delete an agent",
                                    "use": "Talk to this agent from now on"})):
        group.add_parser("list", help="All of them, or one with its whole instructions").add_argument("name", nargs="?")
        for action, text in actions.items():
            p = group.add_parser(action, help=text, description=text)
            p.add_argument("name")
            if action not in ("add", "set"):
                continue
            if action == "set":
                p.add_argument("--name", dest="new_name", metavar="NAME", help="Rename it")
            if group is profile:
                if action == "add":
                    p.add_argument("--provider", help="Fills in the address: " + ", ".join(x.label for x in PRESETS))
                p.add_argument("--url", help="Address of the API")
                p.add_argument("--model")
                p.add_argument("--dialect", choices=DIALECTS, help="How the server is spoken to (default: openai)")
                p.add_argument("--effort", choices=EFFORTS, help="How much the model thinks (none: off, or as little as it can)")
                p.add_argument("--web-search", choices=("on", "off"), help="Claude only")
                p.add_argument("--key", action="store_true", help="Ask for the API key, or read it from standard input")
            else:
                p.add_argument("--acting", metavar="PROFILE", required=action == "add", help="The model that acts")
                p.add_argument("--planner", metavar="PROFILE", help='The model that plans and checks; "" = the acting one')
                p.add_argument("--method", choices=tuple(METHODS), help="solo: one model does it all")
                p.add_argument("--use-for", help="What it is good for: the AI picks agents for work in the background by this")
            p.add_argument("--instructions")


def _fail(message: str) -> Any:
    raise SystemExit(f"error: {message}")


def _ask(port: int, command: str, **args: Any) -> dict[str, Any]:
    try:
        answer = httpx.post(f"http://127.0.0.1:{port}/v1/app", json={"command": command, "args": args},
                            timeout=310, trust_env=False)
    except httpx.ConnectError:
        _fail(f"MiniSkydive is not running (nothing answers on port {port}).")
    except httpx.HTTPError as exc:
        _fail(f"MiniSkydive did not answer: {exc!r}")
    if answer.status_code == 404:
        _fail("The running MiniSkydive is too old for this command. Restart it after an update.")
    try:
        result = answer.json()
    except ValueError:
        _fail(f"Unexpected answer: HTTP {answer.status_code}")
    if not result.pop("ok", False):
        _fail(result.get("error") or "The app refused.")
    return result


def _find(items: list[dict[str, Any]], name: str, label: str = "name") -> dict[str, Any]:
    wanted = name.strip().casefold()
    return next((x for x in items if wanted == x[label].casefold()), None) or _fail(
        f"There is no {name!r}. There is: " + ", ".join(x[label] for x in items))


def _free(items: list[dict[str, Any]], name: str, label: str, but: dict[str, Any] | None = None) -> str:
    name = " ".join(name.split())
    if not name or any(x is not but and x[label].casefold() == name.casefold() for x in items):
        _fail(f"{name!r} is taken already." if name else "It needs a name.")
    return name


def _shown_text(text: str, whole: bool) -> str:
    # Marked, so that nobody takes the beginning for all of it and saves only that
    return text if whole or len(text) <= _LONG else f"{text[:_LONG]}... [cut: {len(text)} characters, `list NAME` shows all]"


def _show_settings(doc: dict[str, Any]) -> dict[str, Any]:
    shown = {k: v == "1" if k in _SWITCHES else v for k, v in doc["settings"].items() if k not in _OF_AGENTS}
    if "task_manager" in shown:
        shown["task_manager"] = next((m["mode_name"] for m in doc["modes"] if m["id"] == shown["task_manager"]), "auto")
    return shown


def _show_profiles(doc: dict[str, Any], name: str | None) -> list[dict[str, Any]]:
    return [{**{k: p[k] for k in ("name", "url", "model", "dialect", "effort")}, "web_search": p["web_search"] == "1",
             "instructions": _shown_text(p["instructions"], bool(name)), "has_key": p["has_key"]}
            for p in ([_find(doc["profiles"], name)] if name else doc["profiles"])]


def _show_agents(doc: dict[str, Any], name: str | None) -> list[dict[str, Any]]:
    names = {p["id"]: p["name"] for p in doc["profiles"]}
    method = {saved: shown for shown, saved in METHODS.items()}
    return [{"name": m["mode_name"], "in_use": m["id"] == doc["settings"]["mode"], "method": method[m["agent_mode"]],
             "acting": names.get(m["fast_profile"], ""), "planner": names.get(m["planner_profile"], ""),
             "use_for": m["use_for"], "instructions": _shown_text(m["common_instructions"], bool(name))}
            for m in ([_find(doc["modes"], name, "mode_name")] if name else doc["modes"])]


def _set_setting(doc: dict[str, Any], key: str, value: str) -> None:
    settings = doc["settings"]
    if key not in settings or key in _OF_AGENTS:
        _fail(f"There is no setting {key!r}. There is: " + ", ".join(_show_settings(doc)))
    old = settings[key]
    if key in _SWITCHES or type(old) is bool:
        on = ON_OFF.get(value.lower())
        if on is None:
            _fail(f"{key} is on or off.")
        settings[key] = str(int(on)) if key in _SWITCHES else on
    elif key == "task_manager":
        settings[key] = "" if value.casefold() in ("", "auto") else _find(doc["modes"], value, "mode_name")["id"]
    elif key == "daily_limit_usd":
        if not re.fullmatch(r"[0-9]{1,4}(\.[0-9]{1,2})?", value):
            _fail(f"{key} is a number of US dollars from 0 to 9999.99. 0 = no limit.")
        settings[key] = float(value)
    elif type(old) is int:  # the brain keeps them within the same limits
        least, most = (0, 3650) if key == "history_days" else (1, 20)
        if not re.fullmatch("[0-9]{1,4}", value) or not least <= int(value) <= most:
            _fail(f"{key} is a number from {least} to {most}." + " 0 = never delete anything." * (least == 0))
        settings[key] = int(value)
    elif value not in _CHOICES.get(key, (value,)):
        _fail(f"{key} is one of: " + ", ".join(_CHOICES[key]))
    else:
        settings[key] = value


def _provider(name: str) -> Any:
    wanted = name.strip().casefold()
    found = [x for x in PRESETS if x.label.casefold() == wanted] or [x for x in PRESETS if wanted in x.label.casefold()]
    return found[0] if len(found) == 1 else _fail(f"{name!r} is not one of: " + ", ".join(x.label for x in PRESETS))


def _read_key() -> str:
    key = (getpass.getpass("API key: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
    return key or _fail("No key was given.")


def _edit_profile(doc: dict[str, Any], a: argparse.Namespace) -> str:
    """Add, change or delete a profile. Returns its name."""
    profiles = doc["profiles"]
    if a.action == "add":
        preset = _provider(a.provider) if a.provider else None
        if not (a.url or preset):
            _fail("It needs --provider or --url.")
        p = {"id": uuid.uuid4().hex[:8], "name": _free(profiles, a.name, "name"), "dialect": preset.dialect if preset else "openai",
             "url": preset.url if preset else "", "model": preset.model if preset else "", "effort": "low", "web_search": "0",
             "instructions": ""}
        profiles.append(p)
    else:
        p = _find(profiles, a.name)
    if a.action == "delete":
        users = [m["mode_name"] for m in doc["modes"] if p["id"] in (m["fast_profile"], m["planner_profile"])]
        if users:
            _fail(f"{p['name']!r} is used by: {', '.join(users)}. Give them another profile first.")
        profiles.remove(p)
        return p["name"]
    if getattr(a, "new_name", None) is not None:
        p["name"] = _free(profiles, a.new_name, "name", but=p)
    p.update({k: getattr(a, k).strip() for k in ("url", "model", "dialect", "effort", "instructions") if getattr(a, k) is not None})
    if a.web_search:
        p["web_search"] = str(int(ON_OFF[a.web_search]))
    if a.key:
        p["token"] = _read_key()
    return p["name"]


def _edit_agent(doc: dict[str, Any], a: argparse.Namespace) -> str:
    """Add, change, delete or choose an agent. Returns its name."""
    agents, settings = doc["modes"], doc["settings"]
    if a.action == "add":
        m = {"id": uuid.uuid4().hex[:8], "mode_name": _free(agents, a.name, "mode_name"), "agent_mode": "normal" if a.planner else "deep",
             "fast_profile": "", "planner_profile": "", "use_for": "", "common_instructions": ""}
        agents.append(m)
    else:
        m = _find(agents, a.name, "mode_name")
    if a.action == "delete":
        if m["id"] == settings["mode"]:
            _fail(f"{m['mode_name']!r} is in use. Choose another one first: agent use NAME")
        if m["id"] == settings.get("task_manager"):
            _fail(f"{m['mode_name']!r} is the task manager. Choose another one first: settings set task_manager NAME (or auto)")
        agents.remove(m)
    elif a.action == "use":
        settings["mode"] = m["id"]
    else:
        if getattr(a, "new_name", None) is not None:
            m["mode_name"] = _free(agents, a.new_name, "mode_name", but=m)
        if a.acting is not None:
            m["fast_profile"] = _find(doc["profiles"], a.acting)["id"]
        if a.planner is not None:
            m["planner_profile"] = _find(doc["profiles"], a.planner)["id"] if a.planner else ""
        if a.method or a.planner:
            m["agent_mode"] = METHODS[a.method or "duo"]
        if m["agent_mode"] == "deep":
            if a.planner:
                _fail("A solo agent has no planner.")
            m["planner_profile"] = ""
        if a.use_for is not None:
            m["use_for"] = " ".join(a.use_for.split())
        if a.instructions is not None:
            m["common_instructions"] = a.instructions.strip()
    return m["mode_name"]


def run(a: argparse.Namespace) -> None:
    def ask(command: str, **args: Any) -> dict[str, Any]:
        return _ask(a.port, command, **args)

    def document() -> dict[str, Any]:
        return ask("settings.get")["document"]

    def change(edit: Callable[..., Any], *args: Any) -> tuple[dict[str, Any], Any]:
        """The document as the app saved it, and what `edit` returned."""
        was = document()
        new = copy.deepcopy(was)
        done = edit(new, *args)
        if new != was:
            ask("settings.put", document=new, was=was)
        return document(), done

    if a.app_cmd == "listen":
        result: Any = ask("listen", on=a.state == "on")
    elif a.app_cmd == "send":
        result = ask("send", text=a.text) if a.text.strip() else _fail("There is no text.")
    elif a.app_cmd == "open":
        result = ask("open", window="api" if a.window == "settings" else a.window)
    elif a.app_cmd == "settings":
        result = _show_settings(change(_set_setting, a.key, a.value)[0] if a.action else document())
        if a.action:
            result = {a.key: result[a.key]}
    elif a.app_cmd in ("profile", "agent"):
        show, edit = (_show_profiles, _edit_profile) if a.app_cmd == "profile" else (_show_agents, _edit_agent)
        if a.action == "list":
            result = show(document(), a.name)
        elif a.action in ("test", "models"):
            result = ask("probe", profile=_find(document()["profiles"], a.name)["id"], kind=a.action)
        else:
            doc, name = change(edit, a)
            result = {"deleted": name} if a.action == "delete" else show(doc, name)[0]
    else:
        result = ask(a.app_cmd)
    print(json.dumps(result or {"ok": True}, ensure_ascii=False, indent=2))
