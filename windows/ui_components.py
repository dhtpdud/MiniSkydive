"""MiniSkydive's Windows companion, matching the SwiftUI floating bar and grouped forms."""
from __future__ import annotations

import ctypes
import itertools
import json
import math
import re
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

if __package__:
    from . import ui_glass, ui_theme as theme
    from .echo_cancel import DEFAULT_OUTPUT, list_outputs
    from .ui_i18n import agent_window_texts, limit_texts, resolve_language, status_label_text, tr
else:
    import ui_glass
    import ui_theme as theme
    from echo_cancel import DEFAULT_OUTPUT, list_outputs
    from ui_i18n import agent_window_texts, limit_texts, resolve_language, status_label_text, tr

from skydive_agent.actions.windows_executor import (
    is_windows_admin_or_high_integrity,
    mark_overlay_window,
    relaunch_windows_as_admin,
    show_overlays_to_recorders,
    windows_monitor_at,
)
from skydive_agent.config import LLMConfig
from skydive_agent.llm.claude_code import is_claude_code
from skydive_agent.llm.client import thinks_least
from skydive_agent.llm.providers import EFFORTS, PRESETS, Preset, url_origin
from skydive_agent.llm.spending import knows_price

KEY_COLOR = "#010203"
REALTIME = ("openai_realtime", "gemini_live")
_TASK_MARK = re.compile(r"\[[^\]\n]{1,24}\] ")  # what the brain puts before the words of each task while there are several


def _photo(image: Image.Image, *, keyed: bool = False) -> Any:
    # Import only on the desktop. The headless client does not require Tcl/Tk.
    from PIL import ImageTk

    if keyed:
        flat = Image.new("RGB", image.size, KEY_COLOR)
        flat.paste(image, mask=image.getchannel("A").point(lambda a: 255 if a >= 128 else 0))
        image = flat
    return ImageTk.PhotoImage(image)


def _set_image(widget: Any, image: Image.Image, *, keyed: bool = False) -> None:
    widget.photo = _photo(image, keyed=keyed)
    widget.configure(image=widget.photo)


def _bind_click(widget: Any, command: Any) -> None:
    widget.configure(cursor="hand2", takefocus=True)
    widget.bind("<ButtonRelease-1>", lambda e: command() if 0 <= e.x < widget.winfo_width()
                and 0 <= e.y < widget.winfo_height() else None)
    for seq in ("<Return>", "<space>"):
        widget.bind(seq, lambda _e: command())


class _Spring:
    """Damped motion with a time-based step so a slow Tk tick cannot overshoot wildly."""
    def __init__(self, start=0.):
        self.value = self.target = start
        self.speed = 0.

    def advance(self, dt):
        if self.value == self.target and not self.speed:
            return False
        decay = math.exp(-19 * dt)
        sin, cos = math.sin(17 * dt), math.cos(17 * dt)
        x = self.value - self.target
        y = (self.speed + 19 * x) / 17
        self.value = self.target + decay * (x * cos + y * sin)
        self.speed = decay * (self.speed * cos - (17 * x + 19 * y) * sin)
        if abs(self.value - self.target) + abs(self.speed) * .04 < .002:
            self.value, self.speed = self.target, 0.
        return True


_COMMAS = re.compile("[,，、]")


_PROFILE = ("name", "dialect", "url", "model", "effort", "web_search", "instructions")  # saved in the open; the key is kept apart

# To the user this is an agent. In the code and in saved files it is a "mode", as it was called in earlier versions.
_MODE = ("mode_name", "agent_mode", "fast_profile", "planner_profile", "use_for", "common_instructions")
_HELPERS_SHOWN = 6  # of each task in the small list; the full history has all
_MANY_AGENTS = 4  # From here on the settings warn of what they cost


def profile_llm(profile, keys):
    """What the brain needs to call a profile's model. A key was saved for one server and never goes to another."""
    origin = url_origin(profile["url"])
    key = profile.get("token") or keys.get(f"{profile['id']}@{origin}") or keys.get(origin, "")
    return {**{k: profile.get(k, "") for k in _PROFILE[1:]}, "web_search": profile.get("web_search") == "1", "token": key}


def acting_llm(profile, keys):
    """The brain's `fast_llm`. None = its main model acts: a realtime one holds a conversation and cannot answer single calls."""
    if profile and profile["url"] and profile["dialect"] not in REALTIME:
        return profile_llm(profile, keys)
    return None


def first_modes(saved, lang):
    """The modes of someone who had none yet. They do what the two fixed ones did: in the second, the planner acted."""
    acting, planner = saved.get("fast_profile", ""), saved.get("planner_profile", "")
    alone = talks({"fast_profile": acting}, saved.get("profiles") or [])
    same = {"use_for": "", "common_instructions": saved.get("common_instructions", "").strip()}
    return [{"id": m, "mode_name": tr(lang, "agent_mode_" + m), "agent_mode": m, "fast_profile": first, "planner_profile": second, **same}
            for m, first, second in (("normal", acting, planner), ("deep", acting if alone else planner or acting, ""))]


def talks(mode, profiles):
    """Whether a mode uses a realtime model, which does everything by itself."""
    return any(p["id"] == mode["fast_profile"] and p["dialect"] in REALTIME for p in profiles)


def able_modes(modes, profiles):
    """The modes a sub-agent or the task manager can work in: a realtime AI, or one without an address or model, cannot be called."""
    ids = {p["id"] for p in profiles if p["model"] and acting_llm(p, {})}
    return [m for m in modes if {m["fast_profile"], m["planner_profile"] or m["fast_profile"]} <= ids]


def brain_modes(saved):
    """The chosen mode as the brain takes it, and every other one with its AIs: a sub-agent may work in any of them.

    An AI without an address or model is left out. The brain would fill the gap with its live one, and send the key there.
    """
    keys, profiles, modes = saved.get("api_keys") or {}, saved["profiles"], saved["modes"]
    acting = next((p for p in profiles if p["id"] == saved.get("fast_profile")), None)
    ais = [p for p in profiles if p["model"] and acting_llm(p, keys)]
    chosen, manager = saved.get("mode") or saved.get("agent_mode", "normal"), saved.get("task_manager")
    return {
        "agent_mode": saved.get("agent_mode", "normal"),
        "fast_llm": None if saved.get("agent_mode") == "deep" else acting_llm(acting, keys),  # solo: one model alone
        **({"own_screen": saved["own_screen"] == "1", "max_agents": int(saved["max_agents"])} if "max_agents" in saved else {}),
        **({"max_tasks": int(saved["max_tasks"])} if "max_tasks" in saved else {}),
        "profiles": [{"id": p["id"], "name": p["name"], **profile_llm(p, keys)} for p in ais],
        "modes": [{"name": m["mode_name"], "chosen": m["id"] == chosen, "manages": m["id"] == manager,
                   **{k: m[k] for k in ("agent_mode", "fast_profile", "planner_profile", "use_for", "common_instructions")}}
                  for m in able_modes(modes, profiles)],
    }


def _host(url):
    return urlsplit(url_origin(url)).hostname  # None for an address that cannot be read


def _voice_fields(voice):
    """The brain's wake word settings as form text; `wake_enabled` is blank while they are unknown."""
    on = voice.get("wake_enabled")
    return {
        "wake_enabled": "" if on is None else str(int(on)),
        "wake_words": ", ".join(_COMMAS.sub(" ", w) for w in voice.get("wake_words") or []),
        "wake_idle": f"{voice.get('idle_timeout_s', 30):g}",
        "wake_standby": str(int(voice.get("auto_standby", True))),
    }


# What an exported settings file holds, each with a pattern for its text or a type. Anyone may have written the file.
_FILE_PROFILE = {"id": r"\w+", "name": ".*", "dialect": r"\w*", "url": ".*", "model": ".*", "effort": r"\w*",
                 "web_search": "[01]", "instructions": ".*"}
_FILE_MODE = {"id": r"\w+", "mode_name": ".*", "agent_mode": "normal|deep", "fast_profile": r"\w*", "planner_profile": r"\w*",
              "use_for": ".*", "common_instructions": ".*"}
_FILE_FORM = {
    "mode": r"\w*",
    # Of the chosen mode. Older versions know only these.
    "agent_mode": "normal|deep", "fast_profile": r"\w*", "planner_profile": r"\w*", "common_instructions": ".*",
    "own_screen": "[01]", "max_agents": "[0-9]{0,2}", "max_tasks": "[0-9]{0,2}", "task_manager": r"\w*",
    "asr_mode": r"\w*", "asr_endpoint": ".*", "asr_model": ".*", "capture_max_edge": ".*", "capture_jpeg_quality": ".*",
    "device_target": r"\w+", "wake_enabled": "[01]", "wake_words": ".*", "wake_idle": r"\d{1,4}(\.\d+)?",
    "wake_standby": "[01]",
}
_FILE_GENERAL = {
    "theme": "auto|light|dark|glass", "ui_language": r"[\w-]+", "virtual_cursor": bool, "keep_requests": bool,
    "route_replies_to_captions": bool, "show_in_recordings": bool, "show_thoughts": bool,
    "route_min_actions": int, "route_max_mb": int, "history_days": int,
    "read_controls": bool, "hide_secrets": bool, "confirm_actions": bool, "daily_limit_usd": float,
}
_GENERAL_ATTR = {"theme": "theme_pref", "ui_language": "ui_language_pref", "virtual_cursor": "virtual_cursor_enabled",
                 "keep_requests": "keep_requests_enabled"}  # the others are named alike
_BRAIN_NEEDS = ("virtual_cursor", "keep_requests", "show_thoughts", "route_min_actions", "route_max_mb", "history_days",
                "read_controls", "hide_secrets", "confirm_actions", "daily_limit_usd")
_PROTECTIONS = ("confirm_actions", "hide_secrets")  # only the user themselves turns these off, in the settings window

# What `_start_form` and the windows that show the form keep of it. A command of `skydive-agent app` has a set of its own.
_FORM_STATE = ("_form", "_has_secret", "_key_origin", "_asr_origin", "_keys", "_profiles", "_modes", "_open", "_open_mode", "_show_open",
               "_models", "_probing", "_probe_result", "_probe_run", "_notice", "_saving", "_export_keys", "_outputs",
               "_settings_tab", "_settings_win", "_drawer_win", "_active_drawer")


def rebased(mine, was, now):
    """`now`, with everything in it that is different in `mine` from what it `was`. Dicts are compared key by key."""
    if not all(isinstance(x, dict) for x in (mine, was, now)):
        return now if mine == was else mine
    kept = [k for k in {**now, **mine} if k in (now if (k in mine) == (k in was) else mine)]
    return {k: rebased(mine.get(k), was.get(k), now.get(k)) for k in kept}


def read_settings_file(text):
    """The settings, model profiles and modes in an exported file. ValueError when anything in it does not fit."""
    def fits(value, kind):
        if isinstance(kind, str):
            return isinstance(value, str) and re.fullmatch(kind, value, re.S)
        if kind is float:  # an amount. JSON also knows NaN, and 5 for 5.0
            return type(value) in (int, float) and 0 <= value < 1e9
        return type(value) is kind

    data = json.loads(text)
    if not isinstance(data, dict) or data.get("app") != "MiniSkydive":
        raise ValueError("not a MiniSkydive settings file")
    settings, profiles, modes = data.get("settings"), data.get("profiles"), data.get("modes", [])
    if not isinstance(settings, dict) or not all(isinstance(x, list) and all(isinstance(p, dict) for p in x) for x in (profiles, modes)):
        raise ValueError("no settings or profiles")
    checks = {**_FILE_FORM, **_FILE_GENERAL, "asr_api_key": ".*"}
    settings = {k: v for k, v in settings.items() if k in checks}
    profiles = [{"token": "", **{k: v for k, v in p.items() if k in _FILE_PROFILE or k == "token"}} for p in profiles]
    bad = [k for k, v in settings.items() if not fits(v, checks[k])]
    bad += [k for p in profiles for k, kind in {**_FILE_PROFILE, "token": ".*"}.items() if not fits(p.get(k), kind)]
    modes = [{k: m.get(k) for k in _FILE_MODE} for m in modes]
    bad += [k for m in modes for k, kind in _FILE_MODE.items() if not fits(m[k], kind)]
    if bad or not profiles or any(len({x["id"] for x in some}) < len(some) for some in (profiles, modes)):
        raise ValueError(f"bad values: {bad or 'profiles'}")
    return settings, profiles, modes


class RichWindowsUIMixin:
    helpers: list = []  # replaced as a whole with each message of the brain

    wake_word = ""  # shown in hints; empty when the brain needs no wake word
    voice_enrolled = False
    echo_outputs = DEFAULT_OUTPUT
    _outputs = None  # what `list_outputs` found, while the list is open
    _made_modes = ()  # by the AI for its sub-agents, until the user keeps them or not
    _commanded = False  # while a command of `skydive-agent app` is at the settings
    _posting = threading.Lock()  # one after the other, so that the brain ends up with what was saved last
    _export_keys = False  # ticked anew each time
    read_controls = hide_secrets = confirm_actions = True
    daily_limit_usd = 5.0  # 0 = no limit
    _confirm_win = None  # what the AI wants to do and the user has not answered yet

    def _palette(self) -> dict[str, str]:
        self._appearance = theme.resolve_theme(self.theme_pref)
        # Keep a white center over dark desktops, with refraction at the perimeter.
        light = self._appearance == "light"
        self._bar_opacity = .92 if light else .65
        self._window_opacity = .96 if light else .84
        return theme.PALETTES[self._appearance]

    @property
    def _clear_glass(self):
        return self.theme_pref == "glass"

    def _lang(self) -> str:
        return resolve_language(self.ui_language_pref)

    def _t(self, key: str, **fmt: Any) -> str:
        return tr(self._lang(), key, **fmt)

    def _font(self, px: float = 13, *, bold: bool = False, mono: bool = False) -> tuple:
        if mono:
            face = "Cascadia Mono"
        elif self._lang() == "zh-CN":
            face = self._chinese_medium if self._clear_glass and not bold else self._chinese_face
        elif self._lang() == "ko":
            face = self._korean_face
        else:
            face = "Segoe UI Semibold" if bold else "Segoe UI"
            bold = False
        return face, -self._sp(px), "bold" if bold else "normal"

    def _type(self, text, size, color, *, bold=False, mono=False):
        return theme.typography(text, self._sp(size), color, bold=bold, mono=mono, appearance=self._appearance)

    def _label(self, parent, text="", size=13, *, color="fg", bold=False, mono=False, **kw):
        label = self.tk.Label(parent, text=text, font=self._font(size, bold=bold, mono=mono),
                             bg=parent["bg"], fg=self.p.get(color, color), bd=0, padx=0, pady=0,
                             highlightthickness=0, **kw)
        if text and len(text) <= 96 and "compound" not in kw and "\n" not in text:
            title = self._type(text, size, label["fg"], bold=bold, mono=mono)
            if title.width <= kw.get("wraplength", title.width):
                _set_image(label, title)
        return label

    def _frame(self, parent, **kw):
        return self.tk.Frame(parent, bg=parent["bg"], **kw)

    def _rule(self, parent, pad=0):
        self.tk.Frame(parent, bg=self.p["line"], height=1).pack(fill="x", padx=pad)

    def _panel(self, parent, radius=15, *, surface="card_bg", edge=None, inset=14, top=4, hidden=False):
        """The content sets the height. Only redraw the rounded background when resized. `hidden`: from the agent's screenshots."""
        sp, p = self._sp, self.p
        if parent["bg"] == KEY_COLOR:
            caption = surface == "caption_bg"
            opacity = self._bar_opacity if self._appearance == "light" else (.77 if caption else .71)
            fill = p[surface] if radius >= 15 else None
            if not hasattr(parent, "glass_surface"):
                ui_glass.attach(parent, sp(radius), sp(22), opacity, exclude=caption or hidden,
                                fill=fill, clear=self._clear_glass)
            else:
                ui_glass.tint(parent, fill, clear=self._clear_glass, opacity=opacity)
        frame = self._frame(parent)
        frame.pack(fill="x")
        backing = self._label(frame)
        backing.place(relwidth=1, relheight=1)
        content = self.tk.Frame(frame, bg=p[surface])
        content.pack(fill="x", padx=sp(inset), pady=sp(top))

        def paint(e):
            if e.width <= 1 or e.height <= 1:
                return
            # A history may be thousands of pixels high. Stretch only the flat middle strip.
            height = min(e.height, sp(2 * radius + 4))
            floating = frame["bg"] == KEY_COLOR
            if floating:
                image = theme.glass(e.width, height, sp(radius), p[surface],
                                    scale=self.dpi_scale, tint=edge)
            else:
                image = theme.rounded(e.width, height, sp(radius), p[surface], background=frame["bg"])
            if height < e.height:
                middle = height // 2
                expanded = Image.new("RGBA", (e.width, e.height))
                expanded.paste(image.crop((0, 0, e.width, middle)))
                expanded.paste(image.crop((0, middle, e.width, middle + 1)).resize(
                    (e.width, e.height - height), Image.Resampling.NEAREST), (0, middle))
                expanded.paste(image.crop((0, middle, e.width, height)), (0, e.height - height + middle))
                image = expanded
            _set_image(backing, image, keyed=frame["bg"] == KEY_COLOR)

        frame.bind("<Configure>", paint)
        return content

    def _button(self, parent, text, command, *, kind="secondary", size=12, icon=None, fill=None):
        p, sp = self.p, self._sp
        primary = kind == "primary"
        text_only = kind in ("link", "danger", "quiet")
        fg = {"link": p["action"], "danger": p["rose"], "quiet": p["secondary"],
              "primary": "#FFFFFF"}.get(kind, p["fg"])
        btn = self._label(parent, text, size, color=fg, bold=primary, compound="center")
        _bind_click(btn, command)
        h = sp(28 if not text_only else 23)
        title = self._type(text, size, fg, bold=primary) if text else None
        w = (title.width if title else 0) + sp(24 if not text_only else 10)
        btn.configure(compound="none")
        if icon:
            w = h
        normal = p["blue"] if primary else (parent["bg"] if text_only else fill or p["selected"])

        def redraw(active=False):
            fill = theme.blend_hex("#FFFFFF" if primary else p["fg"], normal, .1) if active else normal
            if text_only and not active:
                bg = Image.new("RGBA", (w, h), parent["bg"])
            else:
                bg = theme.rounded(w, h, h // 2, fill, background=parent["bg"])
            if icon:
                glyph = theme.render_icon(icon, sp(17), fg)
                bg.alpha_composite(glyph, ((w - glyph.width) // 2, (h - glyph.height) // 2))
            if title:
                bg.alpha_composite(title, ((w - title.width) // 2, (h - title.height) // 2))
            _set_image(btn, bg)

        for seq in ("<Enter>", "<FocusIn>"):
            btn.bind(seq, lambda e: redraw(True))
        for seq in ("<Leave>", "<FocusOut>"):
            btn.bind(seq, lambda e: redraw())
        redraw()
        return btn

    def _segmented(self, parent, options, value, command):
        """Use native text over the rounded selection, with keyboard navigation."""
        p, sp = self.p, self._sp
        h = sp(27)
        selected = [i for i, (val, _) in enumerate(options) if val == value]
        current = selected[0] if selected else 0
        box = self._frame(parent, height=h, takefocus=True)
        backing = self._label(box)
        labels = [self._label(box, text, 12, bold=i == current, color="fg" if i == current else "secondary")
                  for i, (_, text) in enumerate(options)]
        # Reserve the emphasized width so switching a segment does not move its neighbors.
        widths = [max(lbl.winfo_reqwidth(), self._type(text, 12, p["fg"], bold=True).width) + sp(20)
                  for lbl, (_, text) in zip(labels, options)]
        w = sum(widths) + sp(4)
        box.configure(width=w)
        backing.place(x=0, y=0, width=w, height=h)
        image = theme.rounded(w, h, h // 2, p["control"], background=parent["bg"])
        x = sp(2)
        for i, ((val, _), label, width) in enumerate(zip(options, labels, widths)):
            if i == current:
                button = theme.rounded(width, h - 2 * sp(2), (h - 2 * sp(2)) // 2, p["selected"])
                image.alpha_composite(button, (x, sp(2)))
            label.configure(bg=p["selected"] if i == current else p["control"], cursor="hand2")
            label.place(x=x + sp(8), y=h // 2, anchor="w", width=width - 2 * sp(8), height=h - 2 * sp(5))
            label.bind("<Button-1>", lambda _e, v=val: command(v) if v != value else None)
            x += width
        def pick(e):
            right = sp(2)
            for i, width in enumerate(widths):
                right += width
                if e.x < right:
                    if i != current:
                        command(options[i][0])
                    break

        backing.configure(cursor="hand2")
        backing.bind("<Button-1>", pick)
        _set_image(backing, image)
        box.bind("<Left>", lambda _e: command(options[(current - 1) % len(options)][0]))
        box.bind("<Right>", lambda _e: command(options[(current + 1) % len(options)][0]))
        box.pack(side="right")
        return box

    def _switch(self, parent, attr):
        sp, p = self._sp, self.p
        switch = self._label(parent)

        def draw():
            _set_image(switch, theme.render_switch(sp(39), sp(23), is_on=getattr(self, attr),
                       accent_hex=p["green"], off_hex=p["switch_off"], bg_hex=parent["bg"]))

        def toggle():
            value, key = not getattr(self, attr), attr.removesuffix("_enabled")
            self._save_settings_fn({key: value})
            self._apply_general(attr, value)
            if key in _BRAIN_NEEDS:
                self._post_config({key: value})
            draw()

        draw()
        _bind_click(switch, toggle)
        switch.pack(side="right")

    def _apply_general(self, attr, value):
        """What a setting on the General tab changes in this window at once."""
        setattr(self, attr, value)
        if attr == "show_in_recordings":
            show_overlays_to_recorders(value)
        elif attr == "route_replies_to_captions":
            self._clear_rich_caption()
        elif attr == "virtual_cursor_enabled" and not value:
            self._clear_virtual_cursor()
        elif attr in ("theme_pref", "ui_language_pref"):
            self._change_appearance()

    def _checkbox(self, parent, text, checked, command):
        sp, p = self._sp, self.p
        box, title, size = self._label(parent), self._type(text, 12, p["fg"]), sp(16)

        def draw(focused=False):
            mark = theme.rounded(size, size, sp(4), p["blue"] if checked else p["field"],
                                 edge=p["accent"] if focused else p["border"], background=parent["bg"])
            if checked:
                mark.alpha_composite(theme.render_icon("check", size, "#FFFFFF"))
            image = Image.new("RGBA", (size + sp(7) + title.width, max(size, title.height)), parent["bg"])
            image.alpha_composite(mark, (0, (image.height - size) // 2))
            image.alpha_composite(title, (size + sp(7), (image.height - title.height) // 2))
            _set_image(box, image)

        def toggle():
            nonlocal checked
            checked = not checked
            draw(self._focused() == box)
            command(checked)

        draw()
        _bind_click(box, toggle)
        box.bind("<FocusIn>", lambda _e: draw(True))
        box.bind("<FocusOut>", lambda _e: draw())
        return box

    def _status_visual(self, raw_status: str) -> tuple[str, str, bool, bool]:
        p = self.p
        low = "silent" if self._silent else raw_status.lower().strip()
        if low in ("silent", "connecting", "reconnecting", "offline"):
            return self._t("st_" + low), p["amber" if low == "connecting" else "rose"], False, False
        busy = getattr(self, "_backend_working", False) or any(t["state"] == "active" for t in self.tasks_history)
        if low in ("idle", "listening", "paused", "live") and busy:
            low = "working"
        if not self.live_on and low in ("idle", "live", "listening", "paused"):
            low = "paused"
        text = status_label_text(self._lang(), low)
        if low == "paused":
            return text, p["secondary"], False, False
        if low == "hearing":
            return text, p["cyan_text"], busy, True
        for tokens, color in ((("plan", "check", "think"), "action"), (("search", "recall", "action", "working"), "cyan_text"),
                              (("tool", "bash"), "amber")):
            if any(token in low for token in tokens):
                return text, p[color], True, self.live_on
        return text, p["cyan_text" if busy else "emerald"], busy, self.live_on

    def _hwnd_of(self, win):
        wid = win.winfo_id()
        if sys.platform == "win32":
            return ctypes.windll.user32.GetParent(wid) or wid
        return wid

    def _work_area(self, x=0, y=0):
        """The monitor at this point, or the nearest one, without its taskbar. (0, 0) is on the primary one."""
        return windows_monitor_at(x, y).work

    def _build_rich_floating_bar(self):
        from tkinter import font
        tk, sp, root = self.tk, self._sp, self.root
        families = font.families(root)
        self._chinese_face = "Noto Sans SC" if "Noto Sans SC" in families else "Microsoft YaHei UI"
        self._chinese_medium = "Noto Sans SC Medium" if "Noto Sans SC Medium" in families else self._chinese_face
        self._korean_face = "Noto Sans KR" if "Noto Sans KR" in families else "Malgun Gothic"
        self.p = self._palette()
        self._drawer_win = self._reply_win = self._settings_win = self._history_win = None
        self._active_drawer = self._caption_win = self._heard_win = self._tip = self._tip_timer = None
        self._task_replies: dict[str, str] = {}  # on the open card, the last first
        self._form = None
        self._last_wave = 0
        self._last_bar = None
        self._dragging = False
        self._reachable = False
        self._area = self._work_area()
        left, top, right, bottom = self._area
        self._bar_w, self._bar_h = min(sp(560), right - left - sp(16)), sp(58)
        self._row_y = sp(25)  # the controls sit above the bar's middle, leaving room for the handle
        self._bar_xy = ((right + left - self._bar_w) // 2, bottom - self._bar_h - sp(24))
        # Folded, only the status pill shows. The window stays _bar_w wide and is clear past _shown_w.
        self._dock_x, self._shown_w, self._unfold = self._bar_xy[0], 0, _Spring()
        self._hovered_at = self._in_use = self._task_ended = 0.
        root.configure(bg=KEY_COLOR)
        root.geometry(f"{self._bar_w}x{self._bar_h}+{self._bar_xy[0]}+{self._bar_xy[1]}")
        if sys.platform == "win32":
            root.wm_attributes("-transparentcolor", KEY_COLOR)
        ui_glass.attach(root, self._bar_h / 2, sp(24), self._bar_opacity,
                        fill=self.p["bar_bg"], clear=self._clear_glass)
        self.bar_canvas = tk.Canvas(root, highlightthickness=0, bd=0, bg=KEY_COLOR, cursor="fleur")
        self.bar_canvas.pack(fill="both", expand=True)
        self.bar_canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.bar_canvas.bind("<B1-Motion>", self._on_drag_move)
        self.bar_canvas.bind("<ButtonRelease-1>", lambda _e: self._on_drag_end(self._open_to_type))
        self._draft = tk.StringVar(master=root)
        self.entry = tk.Entry(root, textvariable=self._draft, relief="flat", highlightthickness=0,
                              bd=0, font=self._font(15))
        self._placeholder = self._label(root, size=15, anchor="w")
        self._placeholder.configure(cursor="xterm")
        for widget in (self.entry, self._placeholder):  # hovering opened the bar without taking the focus
            widget.bind("<Button-1>", lambda _e: self.entry.focus_force())
        self.entry.bind("<Return>", self._rich_submit_entry)
        self.entry.bind("<FocusIn>", self._begin_to_type)
        self.entry.bind("<FocusOut>", lambda _e: self._redraw_rich_bar())
        self._draft.trace_add("write", lambda *_: self._redraw_rich_bar())
        self._glint_timer = None
        self._motion = ui_glass.motion_enabled()
        self._glint_x, self._glint_y, self._glint_power = _Spring(.5), _Spring(), _Spring()
        self._tool_x, self._tool_size = _Spring(), _Spring()
        self._hover_tool = None
        root.bind("<Destroy>", self._cancel_animation, add="+")
        root.bind("<Motion>", self._move_reflection, add="+")
        root.bind("<Leave>", self._move_reflection, add="+")
        root.bind("<Escape>", self._on_escape)
        root.bind("<Control-space>", lambda _e: self._toggle_mic())
        root.bind("<Control-comma>", lambda _e: self._open_settings_dialog())
        self._tools = {}
        for name, icon, action in (
            ("ink", "pen", lambda: self._toggle_drawer("ink")),
            ("api", "key", lambda: self._toggle_drawer("api")),
            ("activity", "list", lambda: self._toggle_drawer("activity")),
            ("settings", "gear", self._open_settings_dialog),
        ):
            label = self._label(root)
            _bind_click(label, action)
            label.bind("<Enter>", lambda _e, n=name: self._tool_hover(n, True))
            label.bind("<Leave>", lambda _e, n=name: self._tool_hover(n, False))
            label.bind("<FocusIn>", lambda _e: self._aim_tools())
            label.bind("<FocusOut>", lambda _e: self._aim_tools())
            self._tools[name] = (label, icon)
        self._send = self._label(root)
        _bind_click(self._send, self._rich_submit_entry)
        self._pill = tk.Canvas(root, highlightthickness=0, bd=0)
        _bind_click(self._pill, self._press_pill)
        self._pill.bind("<ButtonPress-1>", self._on_drag_start)
        self._pill.bind("<B1-Motion>", self._on_drag_move)
        self._pill.bind("<ButtonRelease-1>", lambda _e: self._on_drag_end(self._press_pill))
        self._mic = self._label(root)
        _bind_click(self._mic, self._press_mic)
        self._hovered = None
        for widget in (self._pill, self._mic):
            widget.bind("<Enter>", lambda _e, w=widget: self._hover_control(w))
            widget.bind("<Leave>", lambda _e: self._hover_control(None))
            widget.bind("<FocusIn>", lambda _e: self._redraw_rich_bar())
            widget.bind("<FocusOut>", lambda _e: self._redraw_rich_bar())
        for widget in (self.entry, self._placeholder, self._send, self._mic, *(w for w, _ in self._tools.values())):
            # A screen capture during the motion swallows the first paint of a control, leaving a hole.
            widget.bind("<Map>", lambda e: e.widget.event_generate("<Expose>"))
        self._redraw_rich_bar()

    def _pill_action(self):
        """What a click on the pill does, as the text and the icon it shows under the pointer."""
        if self.task_active:
            return "btn_stop", "stop"
        if self._silent or self.status_label.lower() in ("connecting", "reconnecting", "offline"):
            return None  # the pill goes on saying so
        return ("btn_mute", "mic_off") if self.live_on else ("btn_unmute", "mic")

    def _press_pill(self):
        action = self._pill_action()
        if not action:
            self._open_to_type()
        elif self.task_active:
            self._on_stop_clicked()
        elif time.monotonic() - self._task_ended > .6:  # else it was meant for Stop
            self._toggle_mic()

    def _press_mic(self):
        self._show_tip(None)  # its text describes the state before the click
        self._toggle_mic()

    def _hover_control(self, widget):
        self._hovered, self._hovered_at = widget, time.monotonic()
        self._show_tip(self._mic if widget == self._mic else None, "tip_mute" if self.live_on else "tip_unmute")
        self._redraw_rich_bar()

    def _set_unfolded(self, on):
        self._unfold.target = float(on)
        self._in_use = time.monotonic()
        focus = str(self.root.tk.call("focus"))
        # The entry is out of sight now, so it must not collect keystrokes. Leave Settings its focus.
        if not on and (not focus or str(self.root.tk.call("winfo", "toplevel", focus)) == "."):
            self.root.focus_set()
        self._redraw_rich_bar()

    def _open_to_type(self):
        self._set_unfolded(True)
        self.entry.focus_force()

    def _follow_pointer(self):
        """Open under a resting pointer. Fold once the pointer and the keyboard focus have both left."""
        now = time.monotonic()
        x, y = (at - origin for at, origin in zip(self.root.winfo_pointerxy(), self._bar_xy))
        focus = str(self.root.tk.call("focus"))  # focus_get() raises KeyError on an open ttk.Combobox list
        controls = (self.entry, self._pill, self._mic, self._send, *(label for label, _ in self._tools.values()))
        if 0 <= x < self._shown_w and 0 <= y < self._bar_h or focus in map(str, controls):
            self._in_use = now
        if self._unfold.target:
            if not self._active_drawer and now - self._in_use > .3:
                self._set_unfolded(False)
        elif self._hovered == self._pill and now - self._hovered_at > .12:  # not when just passing over
            # At the right edge the bar opens leftwards, which would pull Stop from under the pointer.
            if not self.task_active or self._dock_x + self._bar_w <= self._area[2]:
                self._set_unfolded(True)  # without the focus, which another app may be typing with

    def _fit_bar(self, folded_w):
        """Grow to the right of the pill, shifting left only when the work area ends first."""
        self._folded_w = folded_w
        amount = min(1., max(0., self._unfold.value))
        w = round(folded_w + (self._bar_w - folded_w) * amount)
        if w != self._shown_w:
            self._shown_w = w
            self._bar_xy = self._dock_x if self._dragging else min(self._dock_x, self._area[2] - w), self._bar_xy[1]
            self.root.geometry(f"+{self._bar_xy[0]}+{self._bar_xy[1]}")
        return w

    def _focused(self):
        try:
            return self.root.focus_get()
        except KeyError:  # Tkinter does not know the open list of a ttk.Combobox
            return None

    def _aim_tools(self):
        focused = self._focused()
        keyboard = next((name for name, (label, _) in self._tools.items() if label == focused), None)
        selected = self._hover_tool or keyboard or self._active_drawer
        self._tool_size.target = float(bool(selected))
        if selected:
            self._tool_x.target = list(self._tools).index(selected)
            if self._tool_size.value == 0:
                self._tool_x.value = self._tool_x.target
        self._animate_glass()

    def _paint_tools(self):
        # Share one moving lens between adjacent Tk hit targets. Keep the icons
        # stationary as the selection stretches in the direction of travel.
        sp, p = self._sp, self.p
        step, h = sp(32), sp(32)
        top = self._row_y - h // 2
        strip = self._bar_material.crop((self._tool_left, top, self._tool_left + len(self._tools) * step, top + h))
        size = max(0., self._tool_size.value)
        if size > .01:
            speed = self._tool_x.speed
            stretch = min(.42, abs(speed) * .023)
            height = max(2, round(sp(29) * (.68 + .32 * size - stretch * .25)))
            width = max(2, round(height * (1 + stretch)))
            center = (.5 + self._tool_x.value - speed * .004) * step
            fill = theme.blend_hex(p["action"] if self._active_drawer else p["fg"],
                                   p["bar_bg"], (.24 if self._active_drawer else .14) * size)
            bubble = theme.rounded(width, height, height // 2, fill)
            strip.alpha_composite(bubble, (round(center - width/2), (h - height) // 2))
        for i, (name, (label, icon)) in enumerate(self._tools.items()):
            color = p["fg" if name == self._hover_tool else "secondary"]
            if name == self._active_drawer:
                color = p["action"]
            if getattr(label, "glyph_color", None) != color:
                label.glyph_color = color
                label.glyph = theme.render_icon(icon, sp(17), color)
            piece = strip.crop((i * step, 0, (i + 1) * step, h))
            piece.alpha_composite(label.glyph, ((step - label.glyph.width) // 2, (h - label.glyph.height) // 2))
            _set_image(label, piece)

    def _tool_hover(self, name, hover):
        self._hover_tool = name if hover else None
        self._aim_tools()
        self._show_tip(self._tools[name][0] if hover else None, "tip_" + name)

    def _show_tip(self, label, key="", text=""):
        """The name of a tool above the bar, or `text` beside its (i) in the settings."""
        if self._tip_timer:
            self.root.after_cancel(self._tip_timer)
            self._tip_timer = None
        if self._tip:
            self._tip.destroy()
            self._tip = None

        def show_tip():
            self._tip_timer = None
            win = self._tip = self._floating_window()
            if text:  # it lies on a window of the same color, so it needs a line around it
                win.configure(bg=self.p["switch_off"])
                inner = self.tk.Frame(win, bg=self.p["card_bg"], padx=self._sp(9), pady=self._sp(6))
                inner.pack(padx=1, pady=1)
            else:
                inner = self._panel(win, radius=7, inset=9, top=5)
            self._label(inner, text or self._t(key), 12, wraplength=self._sp(300), justify="left").pack()
            win.update_idletasks()
            if text:  # within the window that the (i) is in, which may be on another monitor than the bar
                around, w, h = label.winfo_toplevel(), win.winfo_reqwidth(), win.winfo_reqheight()
                x = max(around.winfo_rootx(), min(label.winfo_rootx(), around.winfo_rootx() + around.winfo_width() - w))
                y = label.winfo_rooty() + label.winfo_height() + self._sp(4)
                if y + h > around.winfo_rooty() + around.winfo_height():
                    y = label.winfo_rooty() - h - self._sp(4)
                win.geometry(f"+{x}+{y}")
                win.deiconify()
                return
            x = min(self._area[2] - win.winfo_reqwidth(), label.winfo_rootx()
                    + (label.winfo_width() - win.winfo_reqwidth()) // 2)
            y = self._bar_xy[1] - win.winfo_reqheight() - self._sp(4)
            win.geometry(f"+{max(self._area[0], x)}+{max(self._area[1], y)}")
            win.deiconify()

        if label and (text or not self._active_drawer):
            self._tip_timer = self.root.after(150 if text else 520, show_tip)

    def _info(self, parent, text):
        """An (i) that explains what it stands beside."""
        icon = self._label(parent, cursor="hand2", takefocus=True)

        def show(on):
            _set_image(icon, theme.render_icon("info", self._sp(14), self.p["action" if on else "secondary"]))
            self._show_tip(icon if on else None, text=text)

        _set_image(icon, theme.render_icon("info", self._sp(14), self.p["secondary"]))
        for seq in ("<Enter>", "<FocusIn>", "<Button-1>"):
            icon.bind(seq, lambda _e: show(True))
        for seq in ("<Leave>", "<FocusOut>"):
            icon.bind(seq, lambda _e: show(False))
        icon.bind("<Destroy>", lambda _e: self._show_tip(None))
        icon.pack(side="left", padx=(self._sp(5), 0))

    def _redraw_rich_bar(self):
        sp, p, w, h, row = self._sp, self.p, self._bar_w, self._bar_h, self._row_y
        text, accent, busy, wave = self._status_visual(self.status_label)
        focus = self._focused()
        focused = focus == self.entry
        filled = bool(self._draft.get().strip())
        if self.task_active and not busy:
            self._task_ended = time.monotonic()
        if self.task_active != busy:
            self.task_active = busy
            self._leave_keyboard()
        lit = {widget for widget in (self._pill, self._mic) if widget in (focus, self._hovered)}
        action = self._pill_action()
        key = (text, accent, busy, wave, focused, filled, bool(self._draft.get()), self._lang(),
               self.live_on, self._active_drawer, focus == self._pill, lit, p["bar_bg"],
               self._unfold.target, self._unfold.value)
        if key == self._last_bar:
            return
        self._last_bar = key
        title = self._type(text, 12 if text.isascii() else 13, accent, bold=True)
        mw, mh = title.width, sp(36)
        if action:
            word, icon = self._t(action[0]), action[1]
            offer = self._type(word, 12 if word.isascii() or busy else 13, "#FFFFFF" if busy else p["fg"], bold=True)
            mw = max(mw, offer.width)  # so the pill keeps its size under the pointer when it turns into a button
        mw += sp(52)
        before, shown = self._shown_w, self._fit_bar(mw + 2 * sp(9))

        def reveal(widget, right, **place):  # once the moving edge has passed it
            if right + sp(6) <= shown:
                widget.place(**place)
            else:
                widget.place_forget()

        hot = focused or self.status_label.lower() == "hearing"
        ui_glass.tint(self.root, p["bar_bg"], clear=self._clear_glass, opacity=self._bar_opacity)
        strength = (1.36 if hot else 1.1) * (.42 if self._clear_glass else 1.)
        bar = theme.glass(shown, h, h / 2, p["bar_bg"], scale=self.dpi_scale,
                          strength=strength, tint=p["sky"] if hot else None)
        canvas = self.bar_canvas
        canvas.delete("all")
        self._bar_material = bar
        if self._glint_power.value > 0:
            bar = theme.reflection(bar, self._glint_x.value * shown, self.dpi_scale,
                                   self._glint_power.value, self._glint_y.value)
        canvas.photo = _photo(bar, keyed=True)
        self._bar_image_id = canvas.create_image(0, 0, anchor="nw", image=canvas.photo)
        divider = w - sp(146)
        if divider < shown - sp(6):
            canvas.create_line(divider, row - sp(10), divider, row + sp(10),
                               fill=theme.blend_hex(p["fg"], p["bar_bg"], .14))
        for y in (h - sp(10), h - sp(6)):  # the drag handle under the pill
            canvas.create_line(sp(9) + mw // 2 - sp(11), y, sp(9) + mw // 2 + sp(11), y, width=sp(1.6),
                               fill=theme.blend_hex(p["fg"], p["bar_bg"], .5))
        self._tool_left = divider + sp(8)
        self._paint_tools()
        self._aim_tools()
        for i, (label, _) in enumerate(self._tools.values()):
            x = self._tool_left + i * sp(32)
            reveal(label, x + sp(32), x=x, y=row - sp(16))

        canvas = self._pill
        canvas.delete("all")
        canvas.configure(width=mw, height=mh, bg=p["bar_bg"])
        canvas.place(x=sp(9), y=row - mh // 2)
        opacity = .135 if self._appearance == "dark" else .09
        fill = theme.blend_hex(accent, p["bar_bg"], .25 if focus == self._pill else opacity)
        offered = action and self._pill in lit
        if offered:
            fill = "#FF375F" if busy else theme.blend_hex(p["fg"], p["bar_bg"], .2)
            title, wave = offer, False
        pill = bar.crop((sp(9), row - mh // 2, sp(9) + mw, row - mh // 2 + mh))
        pill.alpha_composite(theme.rounded(mw, mh, mh // 2, fill))
        if not wave:
            if not offered:
                icon = "mic_off" if not self.live_on else "rerun"
            glyph = theme.render_icon(icon, sp(17), accent if not offered else "#FFFFFF" if busy else p["fg"])
            pill.alpha_composite(glyph, (sp(10), (mh - glyph.height) // 2))
        pill.alpha_composite(title, (sp(40), (mh - title.height) // 2))
        canvas.photo = _photo(pill)
        canvas.create_image(0, 0, anchor="nw", image=canvas.photo)
        self._wave_color = accent if wave else None
        self._last_wave = 0
        self._tick_rich_waveform()

        end = divider - sp(8)
        tone = p["fg"] if self.live_on else p["rose"]
        fill = theme.blend_hex(tone, p["bar_bg"], .14) if self._mic in lit or not self.live_on else p["bar_bg"]
        button = theme.rounded(sp(30), sp(30), sp(15), fill, background=p["bar_bg"])
        glyph = theme.render_icon("mic" if self.live_on else "mic_off", sp(18),
                                  p["secondary"] if self.live_on and self._mic not in lit else tone)
        button.alpha_composite(glyph, ((sp(30) - glyph.width) // 2,) * 2)
        _set_image(self._mic, button)
        reveal(self._mic, end, x=end, y=row, anchor="e")
        end -= sp(30) + sp(5)
        if filled:
            button = theme.rounded(sp(30), sp(30), sp(15), p["blue"], background=p["bar_bg"])
            glyph = theme.render_icon("send", sp(19), "#FFFFFF")
            button.alpha_composite(glyph, ((sp(30) - glyph.width) // 2,) * 2)
            _set_image(self._send, button)
            reveal(self._send, end, x=end, y=row, anchor="e")
            end -= sp(30) + sp(7)
        else:
            self._send.place_forget()
        start = mw + sp(20)
        position = dict(x=start, y=row, anchor="w", width=max(1, end - start), height=sp(28))
        self.entry.configure(font=self._font(15), bg=p["bar_bg"], fg=p["fg"], insertbackground=p["action"],
                             selectbackground=p["accent"], selectforeground="white")
        reveal(self.entry, end, **position)
        if self._draft.get() or focused:
            self._placeholder.place_forget()
        else:
            asleep = self.live_on and self.wake_word and self.status_label.lower() == "idle"
            hint = self._t(
                "bar_placeholder_busy" if busy else "bar_placeholder_asleep" if asleep
                else "bar_placeholder" if self.live_on else "bar_placeholder_paused", word=self.wake_word)
            self._placeholder.configure(text=hint, bg=p["bar_bg"], fg=p["muted"])
            prompt = self._type(hint, 15, p["muted"])
            if prompt.width > position["width"]:
                prompt = self._type(hint, 14, p["muted"])
            _set_image(self._placeholder, prompt)
            reveal(self._placeholder, end, **position)
            self._placeholder.lift()
        if shown != before:
            ui_glass.fit(self.root, shown)  # first, as the compositor shows it a frame later
            self.root.update_idletasks()  # paint every step, or the timers starve it

    def _move_reflection(self, event):
        if not self._motion or not getattr(self.root, "glass_surface", None):
            return
        x, y = event.x_root - self._bar_xy[0], event.y_root - self._bar_xy[1]
        inside = 0 <= x < self._shown_w and 0 <= y < self._bar_h
        if inside:
            self._glint_x.target = x / self._shown_w
            self._glint_y.target = 2 * y / self._bar_h - 1
            if self._glint_power.value == 0:
                self._glint_x.value = self._glint_x.target
        self._glint_power.target = float(inside)
        self._animate_glass()

    def _cancel_animation(self, event):
        if event.widget is self.root:
            for timer in (self._glint_timer, self._tip_timer):
                if timer is not None:
                    self.root.after_cancel(timer)
            self._glint_timer = self._tip_timer = None

    def _animate_glass(self):
        if self._glint_timer is None:
            self._animation_time = time.monotonic()
            self._glint_timer = self.root.after(12, self._paint_reflection)

    def _paint_reflection(self):
        self._glint_timer = None
        now = time.monotonic()
        dt = now - self._animation_time if self._motion else 1.
        self._animation_time = now
        light = [s.advance(dt) for s in (self._glint_x, self._glint_y, self._glint_power)]
        tools = [s.advance(dt) for s in (self._tool_x, self._tool_size)]
        folding = self._unfold.advance(dt)
        if folding:
            self._redraw_rich_bar()
        elif any(tools):
            self._paint_tools()
        if any(light):
            bar = self._bar_material
            power = max(0., self._glint_power.value)
            x, y = self._glint_x.value, self._glint_y.value
            if power:
                bar = theme.reflection(bar, x * self._shown_w, self.dpi_scale, power, y)
            panel = getattr(self.root, "glass_surface", None)
            if panel and panel.lens:
                dx = (x - .5) * 46 + max(-15, min(15, self._glint_x.speed * 4))
                panel.lens.tilt(dx * power * self.dpi_scale, 12 * y * power * self.dpi_scale)
            self.bar_canvas.photo = _photo(bar, keyed=True)
            self.bar_canvas.itemconfigure(self._bar_image_id, image=self.bar_canvas.photo)
        if self._motion and (any(light) or any(tools) or folding):
            self._animate_glass()  # the redraw may have scheduled the next step already
            self._animation_time = now

    def _tick_rich_waveform(self):
        t = time.monotonic()
        if not self._wave_color or t - self._last_wave < .075:
            return
        self._last_wave = t
        self._pill.delete("wave")
        hearing = self.status_label.lower() == "hearing"
        for i, weight in enumerate((.55, 1, .82, .50)):
            wave = abs(math.sin(t * (10 if hearing else 3.2) + i * 1.1))
            half = max(1, self._sp((3.8 + wave * 2.7 + (2 if hearing else 0)) * weight) - 1)
            x, y = self._sp(12 + i * 4.6), self._sp(18)
            self._pill.create_line(x, y - half, x, y + half, fill=self._wave_color, width=self._sp(2.4),
                                  capstyle="round", tags="wave")

    def _rich_submit_entry(self, _event=None):
        text = self._draft.get().strip()
        if text and self._send_task(text):
            self._draft.set("")

    def _begin_to_type(self, _event):
        self._redraw_rich_bar()
        self._post_net("json", {"type": "input.text.begin", "data": {}})  # the AI's program can start meanwhile

    def _send_task(self, text):
        if self._post_net("json", {"type": "input.text.append", "data": {"text": text}}):
            return True
        self._show_reply_card(self._t("msg_not_sent"), is_warning=True)
        return False

    def _rich_on_drag_move(self, event):
        """Like any window, it stays in the hand all the way to another monitor. `_on_drag_end` puts it in full view."""
        x, y = event.x_root - self._drag_origin[0], event.y_root - self._drag_origin[1]
        if not self._dragging and math.dist(self._bar_xy, (x, y)) < self._sp(3):
            return
        self._dragging = True
        # shortcut: the bar keeps the size of the monitor it started on. Draw it anew where the scaling differs, if that bothers
        self._area = self._work_area(event.x_root, event.y_root)
        if self._motion and getattr(self.root, "glass_surface", None):
            # The refracted perimeter lags a flick, then settles after release.
            self._glint_x.speed = max(-6, min(6, (self._bar_xy[0] - x) / self._sp(4)))
            self._glint_y.speed = max(-18, min(18, (self._bar_xy[1] - y) / self.dpi_scale))
            self._animate_glass()
        self._bar_xy = x, y
        self._dock_x = x
        self.root.geometry(f"+{x}+{y}")
        self._position_cards()

    def _on_drag_end(self, click):
        if self._dragging:
            self._dragging = False
            self._settle_bar()
        else:
            click()

    def _settle_bar(self):
        """Keep all of the bar on its monitor."""
        left, top, right, bottom = self._area
        # Aim with the folded bar, so an open one can still be parked in the right corner.
        self._dock_x = max(left, min(self._dock_x, right - self._folded_w))
        x, y = max(left, min(self._dock_x, right - self._shown_w)), max(top, min(self._bar_xy[1], bottom - self._bar_h))
        self._bar_xy = x, y
        self.root.geometry(f"+{x}+{y}")
        self._position_cards()

    def _floating_window(self):
        win = self.tk.Toplevel(self.root)
        win.withdraw()
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=KEY_COLOR)
        if sys.platform == "win32":
            win.wm_attributes("-transparentcolor", KEY_COLOR)
        win.bind("<Map>", lambda e: self._leave_keyboard() if e.widget is win else None)
        return win

    def _leave_keyboard(self):
        """While the AI works, a click on the bar or a card does not bring it to the front: what the AI types or plays goes to the window there."""
        if sys.platform != "win32":
            return
        user = ctypes.windll.user32
        for win in (self.root, self._reply_win, None if self._active_drawer == "api" else self._drawer_win):  # keys are typed into that one
            if win and win.winfo_ismapped():
                hwnd = self._hwnd_of(win)
                style = user.GetWindowLongW(hwnd, -20)
                user.SetWindowLongW(hwnd, -20, style | 0x08000000 if self.task_active else style & ~0x08000000)  # NOACTIVATE

    def _position_cards(self):
        left, top, right, bottom = self._area
        x, y = min(self._dock_x, right - self._bar_w), self._bar_xy[1]  # cards line up with the open bar
        gap = self._sp(15)
        above, below = y, y + self._bar_h
        # What was heard comes last, farthest from the bar, so that it never moves the answer
        for win in (self._drawer_win, self._confirm_win, self._reply_win, self._caption_win, self._heard_win):
            if win is None:
                continue
            w = win.winfo_reqwidth() if win in (self._caption_win, self._heard_win) else self._bar_w
            h = win.winfo_reqheight()
            px = max(left, min(right - w, x + (self._bar_w - w) // 2))
            if above - top >= h + gap or above - top >= bottom - below:
                py = above = max(top, above - h - gap)
            else:
                py = min(bottom - h, below + gap)
                below = py + h
            win.geometry(f"{w}x{h}+{px}+{py}")

    def _show_card(self, win):
        win.update_idletasks()
        self._position_cards()
        win.deiconify()
        win.lift()
        if self._confirm_win:  # a question waits only a minute, and nothing may cover its buttons
            self._confirm_win.lift()

    def _close_drawer(self):
        if self._drawer_win is not None:
            self._drawer_win.destroy()
        self._drawer_win = self._active_drawer = None
        if not self._settings_win:
            self._form = None
        self._position_cards()
        self._redraw_rich_bar()

    def _toggle_drawer(self, kind):
        same = self._active_drawer == kind
        self._tool_hover(kind, False)
        self._close_drawer()
        if same:
            return
        if kind == "api" and self._settings_win:
            self._open_rich_settings_dialog(active_tab="api")
            return
        self._active_drawer = kind
        self._drawer_win = self._floating_window()
        self._drawer_win.bind("<Escape>", lambda _e: self._close_drawer())
        self._redraw_rich_bar()
        if kind == "api":
            self._start_form()
        self._draw_drawer()

    def _card_header(self, parent, title, close, accent):
        row = self._frame(parent)
        row.pack(fill="x", pady=(0, self._sp(5)))
        self._label(row, title, 13, bold=True, color=accent).pack(side="left")
        self._button(row, "", close, kind="quiet", icon="close").pack(side="right")
        return row

    def _draw_drawer(self):
        win, kind, sp, t = self._drawer_win, self._active_drawer, self._sp, self._t
        for child in win.winfo_children():
            child.destroy()
        card = self._panel(win, 22, surface="bar_bg", inset=19, top=13)
        active = any(map(self._is_running, self.tasks_history))
        title = {"ink": "tip_ink", "api": "drawer_api_title",
                 "activity": "drawer_act_active" if active else "drawer_act_title"}[kind]
        header = self._card_header(card, t(title), self._close_drawer, "action")
        if kind == "ink":
            row = self._frame(card)
            row.pack(fill="x", pady=(sp(6), sp(3)))
            for key, attr in (("lbl_virtual_cursor", "virtual_cursor_enabled"),
                              ("lbl_bottom_caption", "route_replies_to_captions")):
                group = self._frame(row)
                group.pack(side="left", padx=(0, sp(18)))
                self._label(group, t(key), 12).pack(side="left", padx=(0, sp(8)))
                self._switch(group, attr)
            self._button(row, t("btn_clear_ink"), self.clear_ink).pack(side="right")
        elif kind == "activity":
            self._button(header, t("btn_quit"), self._quit_app, kind="danger").pack(side="right", padx=sp(5))
            self._button(header, t("btn_full_history"), self._open_history_window, kind="link").pack(side="right")
            if not self.tasks_history:
                self._label(card, t("act_empty"), 13, color="secondary", anchor="w").pack(fill="x", pady=sp(10))
            running = sum(map(self._is_running, self.tasks_history))
            for item in sorted(self.tasks_history, key=lambda i: not self._is_running(i))[:max(4, running)]:
                row = self._frame(card)
                row.pack(fill="x", pady=sp(2))
                running = self._is_running(item)
                self._label(row, "●", 10, color="sky" if running else "emerald" if item["state"] == "done" else "rose").pack(
                    side="left", anchor="n", padx=(0, sp(8)), pady=(sp(5), 0))
                if running:
                    self._work_row(row, item, item["title"], lambda i=item: self._stop_task(i), 14, short=True, bold=True)
                else:
                    self._label(row, self._format_age(item["at"]), 12, color="secondary").pack(side="right")
                    self._button(row, "", lambda i=item: self._send_task(i["title"]),
                                 icon="rerun", kind="quiet").pack(side="right", padx=sp(6))
                    self._label(row, self._short_title(item["title"]), 14, anchor="w", width=1).pack(side="left", expand=True, fill="x")
                helpers = self._helpers_of(item)
                self._helper_rows(card, item, helpers[:_HELPERS_SHOWN], short=True)
                if len(helpers) > _HELPERS_SHOWN:
                    self._button(card, t("helper_more", n=len(helpers) - _HELPERS_SHOWN), self._open_history_window,
                                 kind="link").pack(anchor="w", padx=sp(18))
            self.tk.Frame(card, height=1, bg=self.p["border"]).pack(fill="x", pady=sp(8))
            self._label(card, t("shortcut_foot"), 12, color="secondary").pack(anchor="w")
        elif kind == "api":
            self._api_fields(card, quick=True)
            self._form_footer(card, quick=True)
        self._show_card(win)

    def _clear_reply(self):
        if self._reply_win:
            self._reply_win.destroy()
            self._reply_win = None
            self._position_cards()

    def _joins_card(self, text):
        """With several tasks at once, a subtitle would wipe away what another one has just reported, so all goes on one card."""
        return bool(_TASK_MARK.match(text) or self._reply_win and self._task_replies)

    def _with_other_tasks(self, text):
        mark = _TASK_MARK.match(text)
        key, others = mark[0] if mark else "", self._task_replies if self._reply_win else {}
        others = [(m, t) for m, t in others.items() if m != key][:3]
        self._task_replies = {key: text, **dict(others)} if mark or others else {}
        return "\n\n".join(self._task_replies.values()) or text

    def _show_reply_card(self, text, *, is_warning=False):
        message = (text, is_warning)
        text = self._with_other_tasks(text)
        self._caption_yields = False
        self._clear_reply()
        self._clear_rich_caption()
        if not text.strip():
            return
        sp, p = self._sp, self.p
        win = self._reply_win = self._floating_window()
        win.message = message
        accent = "amber" if is_warning else "action"
        title = "card_warning" if is_warning else "card_reply_kicker"
        card = self._panel(win, 22, surface="bar_bg", inset=19, top=13, edge=p[accent])
        self._card_header(card, self._t(title), self._clear_reply, accent)
        body = self.tk.Text(card, height=1, width=50, wrap="word", font=self._font(15),
                            fg=p["fg"], bg=card["bg"], relief="flat", bd=0, highlightthickness=0,
                            spacing2=sp(2), spacing3=sp(3), padx=0, pady=0, selectbackground=p["accent"])
        body.pack(fill="x")
        body.insert("1.0", text.strip())
        body.configure(state="disabled")
        body.bind("<Button-1>", lambda _e: body.focus_force())  # to copy from it, also while the AI works
        def fit_reply(event):
            if event.width <= 1:
                return
            lines = body.count("1.0", "end-1c", "displaylines")
            height = min(9, 1 + (lines[0] if lines else 0))
            if body["height"] != height:
                body.configure(height=height)
                win.update_idletasks()
                self._position_cards()

        body.bind("<Configure>", fit_reply)
        self._show_card(win)
        self._reply_expiry = time.monotonic() + max(8, min(40, len(text) / 10))

    def _close_question(self, ident=None):
        """None = whichever is open, as when the connection is lost."""
        if self._confirm_win and ident in (None, self._confirm_win.question["confirm_id"]):
            self._confirm_win.destroy()
            self._confirm_win = None
            self._position_cards()

    def _ask_question(self, question):
        """The AI wants to do something only the user may decide. The window that it is about keeps the keyboard."""
        self._close_question()
        tk, sp, p = self.tk, self._sp, self.p
        win = self._confirm_win = self._floating_window()
        win.question, shown = question, time.monotonic()

        def answer(yes):
            if time.monotonic() - shown < .6:
                return  # a click that was meant for what was here before
            self._close_question()  # first, as the AI goes on with what is below it
            self._post_net("json", {"type": "confirm.reply", "data": {"confirm_id": question["confirm_id"], "approved": yes}})

        def shown_first(event):
            if event.widget is win and sys.platform == "win32":
                user, hwnd = ctypes.windll.user32, self._hwnd_of(win)
                user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | 0x08000080)  # NOACTIVATE | TOOLWINDOW
                mark_overlay_window(hwnd)

        win.bind("<Map>", shown_first)
        card = self._panel(win, 22, surface="bar_bg", inset=19, top=13, edge=p["amber"], hidden=True)
        key = "confirm_" + question["question"]
        title, detail = self._t(key), question["detail"].strip()
        if title == key:
            title = question["question"]
        if len(title) > 150:  # as the title it would push the buttons off a small screen, while the text below scrolls
            title, detail = title[:150].rstrip() + "…", f"{title.strip()}\n\n{detail}"
        self._label(card, title, 15, bold=True, anchor="w", justify="left",
                    wraplength=self._bar_w - 2 * sp(19)).pack(fill="x", pady=(0, sp(6)))
        box = self._frame(card)
        box.pack(fill="x")
        rail = tk.Canvas(box, width=sp(7), height=1, highlightthickness=0, bg=card["bg"], bd=0)
        rail.pack(side="right", fill="y")
        body = tk.Text(box, height=1, width=20, wrap="word", font=self._font(13), fg=p["fg"], bg=card["bg"], relief="flat",
                       bd=0, highlightthickness=0, spacing2=sp(1), spacing3=sp(2), padx=0, pady=0, cursor="arrow")
        body.pack(side="left", fill="x", expand=True)
        body.insert("1.0", detail)
        body.configure(state="disabled")
        body.bindtags((str(body), str(win), "all"))  # as an ordinary text it takes the keyboard when clicked
        body.bind("<MouseWheel>", lambda e: body.yview_scroll(-int(e.delta / 120), "units"))

        def thumb(first, last):
            rail.delete("all")
            if float(last) - float(first) < .999:
                h = rail.winfo_height()
                rail.create_line(sp(3), h * float(first) + sp(3), sp(3), h * float(last) - sp(3),
                                 width=sp(4), fill=p["switch_off"], capstyle="round")

        def fit(event):
            lines = body.count("1.0", "end-1c", "displaylines") if event.width > 1 else None
            height = min(9, 1 + (lines[0] if lines else 0))
            if body["height"] != height:
                body.configure(height=height)
                win.update_idletasks()
                self._position_cards()

        body.configure(yscrollcommand=thumb)
        rail.bind("<B1-Motion>", lambda e: body.yview_moveto(e.y / max(1, rail.winfo_height())))
        rail.bind("<Configure>", lambda _e: thumb(*body.yview()))
        body.bind("<Configure>", fit)
        row = self._frame(card)
        row.pack(fill="x", pady=(sp(10), 0))
        self._button(row, self._t("btn_yes"), lambda: answer(True), kind="primary").pack(side="right")
        self._button(row, self._t("btn_no"), lambda: answer(False), fill=p["hover"]).pack(side="right", padx=sp(8))
        if self.live_on:
            self._label(row, self._t("confirm_by_voice"), 12, color="secondary").pack(side="left")
        self._show_card(win)

    def _clear_rich_caption(self):
        if self._caption_win:
            self._caption_win.destroy()
            self._caption_win = None
            self._position_cards()

    def _show_rich_caption(self, text, ttl_ms=6500):
        self._clear_reply()
        clean = text.strip()
        if not clean:
            self._clear_rich_caption()
            return
        if len(clean) > 140 or clean.count("\n") > 3:
            self._show_reply_card(text)
            return
        if not self._caption_win:
            self._caption_win, self._caption_text = self._subtitle_window("waveform")
        self._set_subtitle(self._caption_win, self._caption_text, clean)
        self._caption_expiry = time.monotonic() + ttl_ms / 1000

    def _clear_heard(self):
        if self._heard_win:
            self._heard_win.destroy()
            self._heard_win = None

    def _show_heard(self, text):
        """What the user says has its own window: it must not take the place of an answer that is being read."""
        if not self._heard_win:
            self._heard_win, self._heard_text = self._subtitle_window("mic")
        # Only the end of a long speech: this is redrawn while the user talks, and Tk needs 0.4 s for 300 characters
        self._set_subtitle(self._heard_win, self._heard_text, text if len(text) <= 140 else "…" + text[-139:])
        self._heard_expiry = time.monotonic() + 7

    def _subtitle_window(self, icon):
        """A click-through window for a subtitle, and the label that `_set_subtitle` fills."""
        sp = self._sp
        win = self._floating_window()
        # Only the mapped HWND is stable. Apply the color key before the glass
        # layer sets its alpha, never on subsequent subtitle updates.
        if sys.platform == "win32":
            win.bind("<Map>", lambda e: self._set_click_through(self._hwnd_of(win))
                     if e.widget is win else None)
        inner = self._panel(win, radius=22, surface="caption_bg", inset=16, top=11)
        glyph = self._label(inner)
        glyph.pack(side="left", padx=(0, sp(10)))
        _set_image(glyph, theme.render_icon(icon, sp(22), self.p["cyan_text"]))
        label = self._label(inner, size=16, justify="left")
        label.pack(side="left")
        return win, label

    def _set_subtitle(self, win, label, text):
        sp = self._sp
        available = self._bar_w - 2 * sp(16) - sp(22) - sp(10)
        ink = theme.typography(text, sp(16), self.p["fg"], appearance=self._appearance,
                               max_width=max(sp(32), available))
        label.configure(text=text)
        _set_image(label, ink)
        self._show_card(win)

    def _render_rich_cursor_step(self):
        if not self.virtual_cursor_enabled or self._cursor_expiry <= 0:
            return
        cx, cy = self._cursor_pos
        tx, ty = self._cursor_target
        nx, ny = cx + (tx - cx) * .45, cy + (ty - cy) * .45
        if abs(tx - nx) < 1 and abs(ty - ny) < 1:
            nx, ny = tx, ty
        self._cursor_pos = nx, ny
        click = self._cursor_verb in ("click", "double_click", "right_click", "drag")
        if getattr(self, "_cursor_click", None) != click:
            self._cursor_click = click
            self._cursor_photo = _photo(theme.render_virtual_cursor(self.dpi_scale, is_click=click), keyed=True)
        x, y = round(nx) - self._sp(14), round(ny) - self._sp(14)
        if self._cursor_item_ids:
            cid = self._cursor_item_ids[0]
            self.canvas.coords(cid, x, y)
            self.canvas.itemconfigure(cid, image=self._cursor_photo)
        else:
            self._cursor_item_ids = [self.canvas.create_image(x, y, image=self._cursor_photo, anchor="nw")]

    def _record_task(self, title, *, state="active", note=None, task_id=None, notes=None, agent=""):
        """The server sends a snapshot keyed by task_id, including previous notes."""
        title = title.strip()
        if not title:
            return
        hist = self.tasks_history
        item = next((i for i in hist if task_id and i.get("task_id") == task_id), None)
        if not task_id and hist and hist[0]["title"] == title and hist[0]["state"] == "active":
            item = hist[0]
        went_on = item is not None and self._is_running(item)
        if item is None:
            item = {"task_id": task_id, "notes": []}
            hist.insert(0, item)
            del hist[40:]
        item.update(title=title, state=state, at=time.time(), agent=agent or item.get("agent", ""))
        if state == "active" and not went_on:
            item["began"] = time.monotonic()
        if isinstance(notes, list):
            item["notes"] = [str(n) for n in notes if n]
        if note and note not in item["notes"]:
            item["notes"].append(note)
        self._redraw_tasks()

    def _redraw_tasks(self):
        if getattr(self, "_rich_ui", False):
            self._redraw_rich_bar()
            if self._active_drawer == "activity":
                self._draw_drawer()
            if self._history_win:
                self._draw_history()

    def _show_helpers(self, helpers):
        """`helpers`: all that are at work now, or wait for a place."""
        now, known = time.monotonic(), {item.get("task_id") for item in self.tasks_history}
        self.helpers = [{**h, "task_id": h["task_id"] or h["id"],
                         "began": None if h["seconds"] is None else now - h["seconds"]} for h in helpers]
        for h in self.helpers:
            if h["task_id"] not in known:  # its task is not in the list any more, but it must be possible to stop it
                known.add(h["task_id"])
                self._record_task(h["job"], state="done", task_id=h["task_id"], agent=h["agent"])
                self.tasks_history[0]["began"] = h["began"]
        self._redraw_tasks()

    def _helpers_of(self, item):
        return [h for h in self.helpers if h["task_id"] == item.get("task_id")]

    def _is_running(self, item):
        """With one task at a time, its card is closed as soon as all of it is handed to sub-agents."""
        return item["state"] == "active" or bool(self._helpers_of(item))

    def _count(self, helpers):
        waiting = sum(h["began"] is None for h in helpers)
        return self._t("helper_count", n=len(helpers) - waiting) + (self._t("helper_queued", n=waiting) if waiting else "")

    def _worked_for(self, work):
        """`work`: a task or the job of a sub-agent."""
        if work.get("began") is None:
            return self._t("helper_waiting")
        hours, minutes = divmod(int(time.monotonic() - work["began"]) // 60, 60)
        if hours:
            return self._t("helper_hours", h=hours, n=minutes)
        return self._t("helper_minutes", n=minutes) if minutes else self._t("helper_began")

    def _work_row(self, row, work, what, stop, size, *, short=False, agent="", wrap=300, **look):
        """[agent] what it does, since when, and a button to stop it."""
        sp, agent = self._sp, work.get("agent") or agent
        self._button(row, self._t("btn_stop"), stop, kind="danger").pack(side="right", anchor="n")
        self._age(row, work).pack(side="right", anchor="n", padx=sp(6), pady=sp(3))
        what = f"[{agent}] {what}" if agent else what
        if short and len(what) > 56:
            what = what[:55] + "…"
        self._label(row, what, size, justify="left", wraplength=sp(wrap), **look).pack(side="left", pady=sp(1))

    def _age(self, parent, work):
        """How long it has been worked on, kept up to date."""
        label = self._label(parent, self._worked_for(work), 12, color="secondary")

        def tick():
            if label.winfo_exists():
                _set_image(label, self._type(self._worked_for(work), 12, label["fg"]))
                self.root.after(5000, tick)

        self.root.after(5000, tick)
        return label

    def _helper_rows(self, parent, item, helpers, *, short=False):
        """Under its task: how many sub-agents it has, and each of them with a button that stops only that one."""
        sp = self._sp
        if helpers:
            self._label(parent, self._count(self._helpers_of(item)), 12, color="action").pack(anchor="w", padx=sp(18), pady=sp(1))
        for h in helpers:
            row = self._frame(parent)
            row.pack(fill="x", padx=(sp(18), 0), pady=sp(1))
            self._work_row(row, h, h["job"], lambda h=h: self._post_net("json", {"type": "agents.stop", "data": {"id": h["id"]}}),
                           12.5, short=short, agent=item.get("agent", ""), color="secondary")

    def _stop_task(self, item):
        """Only that one, if others go on beside it."""
        if not item.get("task_id") or sum(map(self._is_running, self.tasks_history)) < 2:
            self._on_stop_clicked()
        else:
            self._post_net("json", {"type": "task.dismiss", "data": {"task_id": item["task_id"].rsplit("/", 1)[-1]}})

    def _end_stale_tasks(self):
        """Called when a new /v1/session starts. It has no tasks yet, so anything still active
        belongs to a dropped connection and must not keep the bar in its working state."""
        note = self._t("note_interrupted")
        changed, self.helpers = bool(self.helpers), []
        for item in self.tasks_history:
            if item["state"] == "active":
                item["state"] = "stopped"
                if note not in item["notes"]:
                    item["notes"].append(note)
                changed = True
        if changed:
            self._redraw_tasks()

    def _format_age(self, ts):
        delta = max(0, int(time.time() - ts))
        if delta < 60:
            return self._t("age_now")
        if delta < 3600:
            return self._t("age_min", n=delta // 60)
        return self._t("age_hour", n=delta // 3600)

    @staticmethod
    def _short_title(title):
        title = " ".join(title.split())
        return title if len(title) <= 31 else title[:19] + "…" + title[-10:]

    def _window(self, title, width, height):
        sp = self._sp
        left, top, right, bottom = self._area
        w, h = min(sp(width), right - left - sp(16)), min(sp(height), bottom - top - sp(62))
        win = self.tk.Toplevel(self.root)
        win.withdraw()
        win.geometry(f"{w}x{h}+{(right + left - w) // 2}+{(bottom + top - h) // 2}")
        win.minsize(w, h)
        win.title(title)
        win.configure(bg=self.p["win_bg"])
        win.attributes("-topmost", True)
        ui_glass.attach(win, sp(8), sp(18), self._window_opacity, framed=True, clear=self._clear_glass)
        win.logo = _photo(theme.load_brand_logo(sp(32)))
        win.iconphoto(False, win.logo)
        win.update_idletasks()
        theme.apply_win32_window_chrome(self._hwnd_of(win), dark=theme.resolve_theme(self.theme_pref) != "light")
        return win

    def _scroll_body(self, parent):
        """Give long histories and small desktop work areas a scrollable detail pane."""
        tk, sp, p = self.tk, self._sp, self.p
        container = self._frame(parent)
        container.pack(fill="both", expand=True)
        canvas = tk.Canvas(container, highlightthickness=0, bg=parent["bg"], bd=0)
        canvas.pack(side="left", fill="both", expand=True)
        rail = tk.Canvas(container, width=sp(7), highlightthickness=0, bg=parent["bg"], bd=0)
        rail.pack(side="right", fill="y")
        inner = self._frame(canvas)
        ident = canvas.create_window(sp(20), 0, window=inner, anchor="nw")

        def thumb(first, last):
            rail.delete("all")
            if float(last) - float(first) < .999:
                h = canvas.winfo_height()
                rail.create_line(sp(3), h * float(first) + sp(3), sp(3), h * float(last) - sp(3),
                                 width=sp(4), fill=p["switch_off"], capstyle="round")

        def resize(e):
            canvas.itemconfigure(ident, width=max(1, e.width - sp(33)))
            canvas.configure(scrollregion=(0, 0, e.width, max(e.height, inner.winfo_reqheight())))

        def wheel(e):
            self._show_tip(None)  # it would stay behind
            if inner.winfo_height() > canvas.winfo_height():
                canvas.yview_scroll(-int(e.delta / 120), "units")

        canvas.bind("<Configure>", resize)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=(0, 0, canvas.winfo_width(),
                                                                          max(e.height, canvas.winfo_height()))))
        canvas.configure(yscrollcommand=thumb)
        for seq in ("<Button-1>", "<B1-Motion>"):
            rail.bind(seq, lambda e: canvas.yview_moveto(e.y / max(1, rail.winfo_height())))
        parent.wheel = wheel
        return inner

    def _open_history_window(self):
        self._close_drawer()
        if self._history_win:
            self._history_win.deiconify()
            self._history_win.lift()
            return
        win = self._history_win = self._window(self._t("hist_title"), 540, 420)

        def close():
            self._history_win = None
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", close)
        self._draw_history()
        win.deiconify()
        win.lift()

    def _draw_history(self):
        win, t, sp = self._history_win, self._t, self._sp
        for child in win.winfo_children():
            child.destroy()
        win.configure(bg=self.p["win_bg"])
        win.title(t("hist_title"))
        head = self._frame(win, height=sp(52))
        head.pack(fill="x", padx=sp(20))
        head.pack_propagate(False)
        self._label(head, t("hist_count", n=len(self.tasks_history)), 15, bold=True).pack(side="left")

        def clear_done():
            self.tasks_history[:] = [i for i in self.tasks_history if self._is_running(i)]
            self._draw_history()
            if self._active_drawer == "activity":
                self._draw_drawer()

        if not all(map(self._is_running, self.tasks_history)):
            self._button(head, t("btn_clear_done"), clear_done).pack(side="right")
        if not self.tasks_history:
            center = self._frame(win)
            center.place(relx=.5, rely=.47, anchor="center")
            icon = self._label(center)
            _set_image(icon, theme.render_icon("history", sp(46), self.p["muted"]))
            icon.pack(pady=sp(10))
            self._label(center, t("hist_empty_title"), 16, bold=True).pack()
            self._label(center, t("hist_empty_desc"), 13, color="secondary", wraplength=sp(340)).pack(pady=sp(7))
            return
        body = self._scroll_body(win)
        win.bind("<MouseWheel>", win.wheel)
        group = self._panel(body, top=4, inset=14)
        for index, item in enumerate(self.tasks_history):
            if index:
                self._rule(group)
            row = self._frame(group)
            row.pack(fill="x", pady=(sp(10), sp(7)))
            active = self._is_running(item)
            state = "active" if active else item["state"]
            color = self.p["action" if active else "emerald" if state == "done" else "rose"]
            text = t("badge_" + state) if state in ("active", "done", "stopped") else state
            tag = self._label(row, text, 11, color=color, bold=True, compound="center")
            fill = theme.blend_hex(color, row["bg"], .13)
            _set_image(tag, theme.rounded(tag.winfo_reqwidth() + sp(17), sp(22), sp(11), fill, background=row["bg"]))
            tag.pack(side="right")
            action = (lambda i=item: self._stop_task(i)) if active else lambda i=item: self._send_task(i["title"])
            self._button(row, t("btn_stop" if active else "btn_rerun"), action,
                         kind="danger" if active else "link").pack(side="right", padx=sp(8))
            title = item["title"]
            if active:
                self._age(row, item).pack(side="right")
                title = f"[{item['agent']}] {title}" if item.get("agent") else title
            self._label(row, title, 13.5, bold=True, wraplength=sp(270 if active else 300), justify="left").pack(side="left")
            for note in item["notes"]:
                self._label(group, "•  " + note, 12, color="secondary", justify="left",
                            wraplength=sp(450)).pack(anchor="w", pady=(0, sp(6)))
            self._helper_rows(group, item, self._helpers_of(item))
            self._frame(group, height=sp(4)).pack()
        self._frame(body, height=sp(18)).pack()


    # Shared preferences and quick API editor. All Tk calls stay on the UI thread.
    def _start_form(self, then=None, within=lambda step: step()):
        """`then` is called once the form also shows what only the brain knows, or that could not be asked.

        `within` runs a step while this form is the current one.
        """
        if self._form is not None:
            return
        saved = self._load_settings_fn()
        values = {
            "mode": saved.get("agent_mode", "normal"), "own_screen": "1", "max_agents": "3", "max_tasks": "1", "task_manager": "", "asr_mode": "local", "asr_endpoint": "", "asr_model": "", "asr_api_key": "",
            "echo_outputs": self.echo_outputs, "capture_max_edge": self.max_edge, "capture_jpeg_quality": self.jpeg_quality,
            "device_target": "windows", **_voice_fields(saved.get("voice") or {}),
        }
        f = self._form = {k: self.tk.StringVar(master=self.root, value=saved.get(k, v)
                          if k != "asr_api_key" else "") for k, v in values.items()}
        f.update({k: self.tk.StringVar(master=self.root) for k in (*_PROFILE, "token", *_MODE)})  # the profile and mode being edited
        self._has_secret = {k: bool(saved.get(k)) for k in ("token", "asr_api_key")}
        # Keys are kept per profile and server; the ones an older version saved have only the server.
        self._key_origin = url_origin(saved.get("url") or "")
        self._asr_origin = url_origin(saved["asr_endpoint"]) if saved.get("asr_endpoint") else ""  # blank: not known yet
        self._keys = dict(saved.get("api_keys") or {})
        if saved.get("token"):
            self._keys[self._key_origin] = saved["token"]
        self._open, self._open_mode, self._show_open = "", "", ""
        self._profiles = [{"web_search": "0", "instructions": "", **p, "token": ""} for p in saved.get("profiles") or []]
        if not self._profiles:
            self._add_profile(saved.get("dialect") or "deepseek", saved.get("url") or "", saved.get("model") or "",
                              saved.get("effort") or "low")
            self._profiles[0]["id"] = "first"  # the same each time until it is saved: `skydive-agent app` compares
        self._modes = [dict(m) for m in saved.get("modes") or first_modes(saved, self._lang())]
        self._settle_roles()
        self._export_keys, self._outputs = False, None
        initial = {k: var.get() for k, var in f.items()}
        # What an older version saved still acts with as little thinking as possible, whatever effort is shown.
        notice = self._notice = "unsaved" if saved.get("url") and not saved.get("profiles") else ""
        self._reachable = self.out_queue is not None and not self._silent
        self._saving = False
        base = self._http_base()

        def sync():
            try:
                with self._opener_ref.open(base + "/v1/config", timeout=1.8) as response:
                    cfg = json.loads(response.read())
                with self._opener_ref.open(base + "/v1/device", timeout=1.8) as response:
                    device = json.loads(response.read())
                llm, asr, capture = (cfg.get(key) or {} for key in ("llm", "asr", "capture"))
                url = llm.get("base_url", cfg.get("url")) or ""
                live = {
                    "asr_mode": asr.get("mode"),
                    "asr_endpoint": asr.get("endpoint"), "asr_model": asr.get("model"),
                    "capture_max_edge": capture.get("max_edge"), "capture_jpeg_quality": capture.get("jpeg_quality"),
                    "device_target": "android" if device.get("configured_target") == "android" else "windows",
                    **_voice_fields(cfg.get("voice") or {}),
                }
            except (OSError, ValueError, AttributeError):
                return

            def populate():
                if self._form is not f or self._notice != notice:
                    return
                self._reachable = True
                if self._settings_win:
                    self._update_connection()
                self._key_origin = url_origin(url)
                if asr.get("endpoint"):
                    self._asr_origin = url_origin(asr["endpoint"])
                self._has_secret.update(token=bool(cfg.get("has_token") or llm.get("has_api_key")),
                                        asr_api_key=bool(cfg.get("asr_has_token") or asr.get("has_api_key")))
                if any(f[k].get() != val for k, val in initial.items()):
                    return
                if "common_instructions" not in saved:
                    live["common_instructions"] = cfg.get("common_instructions")
                    for m in self._modes:  # so far every mode had the same ones
                        m["common_instructions"] = cfg.get("common_instructions") or ""
                if not saved.get("url") and not saved.get("profiles"):  # nothing saved here yet: show what the brain uses
                    live.update(name=self._profile_name(url), dialect=llm.get("dialect"), url=url,
                                model=llm.get("model", cfg.get("model")), effort=llm.get("effort"),
                                web_search="1" if llm.get("web_search") else "0", instructions=llm.get("instructions"))
                for key, value in live.items():
                    if value is not None:
                        f[key].set(value)
                self._refresh_form()

            self.ui_queue.put(("ui_callback", lambda: within(populate)))

        def run():
            sync()
            if then:
                self.ui_queue.put(("ui_callback", then))

        threading.Thread(target=run, daemon=True).start()

    def _settle_modes(self):
        """No mode may name an AI that is gone, and no setting a mode that is."""
        ids = [p["id"] for p in self._profiles]
        for m in (*self._modes, *self._made_modes):
            if m["fast_profile"] not in ids:
                m["fast_profile"] = ids[0]
            if m["planner_profile"] not in ids:
                m["planner_profile"] = ""  # the same as the acting one
        self._form["mode"].set(self._mode()["id"])
        if self._form["task_manager"].get() not in [m["id"] for m in self._modes]:
            self._form["task_manager"].set("")
        self._load_mode()

    def _settle_roles(self):
        self._settle_modes()
        self._edit_profile(self._profiles[0]["id"] if len(self._profiles) == 1 else "")

    def _refresh_form(self):
        if self._settings_win:
            self._draw_settings()
        if self._active_drawer == "api":
            self._draw_drawer()

    def _post_config(self, payload, target=None, *, callback=None):
        def post():
            try:
                for endpoint, data in (("config", payload), ("device", {"device_target": target} if target else None)):
                    if data:
                        req = urllib.request.Request(self._http_base() + "/v1/" + endpoint,
                                                     data=json.dumps(data).encode("utf-8"),
                                                     headers={"Content-Type": "application/json"})
                        with self._posting, self._opener_ref.open(req, timeout=3) as resp:
                            resp.read()
                if "voice" in payload:  # the hints name the wake word
                    self._sync_runtime_config_from_backend()
                ok = True
            except (OSError, ValueError):
                ok = False
            if callback:
                self.ui_queue.put(("ui_callback", lambda: callback(ok)))

        threading.Thread(target=post, daemon=True).start()

    def _profile_name(self, url):
        """A free default name: the provider's, else the server's."""
        preset = next((x.label for x in PRESETS if x.url == url.strip().rstrip("/")), None)
        name = preset or _host(url) or self._t("preset_custom")
        return self._free_name(name)

    def _free_name(self, name, taken=None):
        """The drop-downs show only names, so two profiles must not share one."""
        if taken is None:
            taken = {p["name"] for p in self._profiles if p["id"] != self._open}
        numbered = (f"{name} {i}" for i in itertools.count(2))
        return next(n for n in itertools.chain([name], numbered) if n not in taken)

    def _add_profile(self, dialect, url, model, effort="low"):
        self._store_profile()
        self._open = ""
        self._profiles.append({"id": uuid.uuid4().hex[:8], "name": self._profile_name(url), "dialect": dialect,
                               "url": url, "model": model, "effort": effort, "web_search": "0", "instructions": "", "token": ""})
        return self._profiles[-1]["id"]

    def _typed(self, key):
        text = self._form[key].get()
        return text.strip() if key.endswith("instructions") else self._clean_ascii_fn(text)

    def _edited(self):
        """The profile being edited, as typed so far."""
        fields = {k: self._typed(k) for k in (*_PROFILE[1:], "token")}
        return {"id": self._open, "name": " ".join(self._form["name"].get().split()), **fields}

    def _store_profile(self):
        for p in self._profiles:
            if p["id"] == self._open:
                p.update(self._edited())
                p["name"] = self._free_name(p["name"]) if p["name"] else self._profile_name(p["url"])

    def _edit_profile(self, ident):
        """Unfold this profile; the others show only their name and model."""
        self._store_profile()
        self._open, self._models = ident, []
        self._probing, self._probe_result, self._probe_run = "", None, None  # belonged to the previous one
        for p in self._profiles:
            if p["id"] == ident:
                for k in (*_PROFILE, "token"):
                    self._form[k].set(p[k])

    def _copy_profile(self, profile):
        self._store_profile()
        copy = {**profile, "id": uuid.uuid4().hex[:8]}
        self._open = ""
        copy["name"] = self._free_name(re.sub(r" \d+$", "", profile["name"]))
        self._profiles.insert(self._profiles.index(profile) + 1, copy)
        origin = url_origin(profile["url"])
        if key := self._keys.get(f"{profile['id']}@{origin}"):
            self._keys[f"{copy['id']}@{origin}"] = key
        return copy["id"]

    def _delete_profile(self, profile):
        self._store_profile()
        self._store_mode()
        if self._open == profile["id"]:
            self._open = ""
        self._profiles.remove(profile)
        origin = url_origin(profile["url"])
        unused = origin if all(url_origin(p["url"]) != origin for p in self._profiles) else None
        self._keys = {k: v for k, v in self._keys.items() if k != unused and not k.startswith(profile["id"] + "@")}
        self._settle_modes()

    # Modes: which AIs work, how they do it together, and what they may do.
    def _mode(self):
        """The one the user talks to, whichever is being edited."""
        return next((m for m in self._modes if m["id"] == self._form["mode"].get()), self._modes[0])

    def _edit_mode(self, ident):
        """Unfold this mode; the others show only their name and models."""
        self._store_mode()
        self._open_mode = ident
        self._load_mode()

    def _load_mode(self):
        for m in self._modes:
            if m["id"] == self._open_mode:
                for k in _MODE:
                    self._form[k].set(m[k])

    def _store_mode(self):
        f = self._form
        for m in self._modes:
            if m["id"] == self._open_mode:
                name = " ".join(f["mode_name"].get().split()) or self._t("agent_mode_" + f["agent_mode"].get())
                taken = {other["mode_name"] for other in self._modes if other is not m}
                m.update({k: f[k].get() for k in ("agent_mode", "fast_profile", "planner_profile")},
                         use_for=" ".join(f["use_for"].get().split()), common_instructions=self._typed("common_instructions"),
                         mode_name=self._free_name(name, taken))
                if m["agent_mode"] == "deep":  # one model alone, whatever was chosen before that field went away
                    m["planner_profile"] = ""

    def _add_mode(self, like, **values):
        """A new mode, the same as `like` except for `values`."""
        self._store_mode()
        mode = {**like, **values, "id": uuid.uuid4().hex[:8]}
        mode["mode_name"] = self._free_name(re.sub(r" \d+$", "", mode["mode_name"]), {m["mode_name"] for m in self._modes})
        self._modes.append(mode)
        return mode["id"]

    def _delete_mode(self, mode):
        self._store_mode()
        if self._open_mode == mode["id"]:
            self._open_mode = ""
        self._modes.remove(mode)
        self._settle_modes()

    def _live(self, mode):
        """The mode as typed so far, if it is the one being edited."""
        return {k: self._form[k].get() for k in _MODE} if self._open_mode and mode.get("id") == self._open_mode else mode

    def _used(self):
        """All that older versions know: the one mode in use, without its name."""
        mode = self._mode()
        return {k: mode[k] for k in ("agent_mode", "fast_profile", "planner_profile", "common_instructions")}

    def _mode_summary(self, mode):
        """"Duo · Qwen + Claude"."""
        names = {p["id"]: self._form["name"].get() if p["id"] == self._open else p["name"] for p in self._profiles}
        mode = self._live(mode)
        acting = names.get(mode["fast_profile"], "")
        planner = names.get(mode["planner_profile"], "") if mode["agent_mode"] == "normal" else ""
        if talks(mode, self._profiles):
            return acting
        return f"{self._t('method_' + mode['agent_mode'])} · {' + '.join(filter(None, (acting, planner)))}"

    def _mode_made(self, **mode):
        """The AI made a mode for its sub-agents. Only the user can keep it."""
        self._start_form()
        self._made_modes = [*(m for m in self._made_modes if m["mode_name"] != mode["mode_name"]), mode]
        self._refresh_form()

    def _keep_mode(self, made, keep):
        self._made_modes = [m for m in self._made_modes if m is not made]
        if keep:
            mode = {**made, "id": uuid.uuid4().hex[:8],
                    "mode_name": self._free_name(made["mode_name"], {m["mode_name"] for m in self._modes})}
            self._modes.append(mode)
            # Straight into the file, without whatever else is changed in the form but not saved
            saved = self._load_settings_fn()
            saved = {**saved, "modes": [*(saved.get("modes") or first_modes(saved, self._lang())), dict(mode)]}
            self._save_settings_fn({"modes": saved["modes"]})
            self._post_config(brain_modes(saved))
        self._refresh_form()

    def _role(self, role):
        return next((p for p in self._profiles if p["id"] == self._form[role].get()), None)

    def _token_saved(self):
        origin = url_origin(self._form["url"].get())
        saved = profile_llm({**self._edited(), "token": ""}, self._keys)["token"]
        return bool(saved) or (origin == self._key_origin and self._has_secret["token"])

    def _asr_key_fits(self):
        """Whether the speech key, wherever it is kept, belongs to the server now typed in."""
        endpoint = self._form["asr_endpoint"].get().strip()
        return not (endpoint and self._asr_origin) or url_origin(endpoint) == self._asr_origin

    def _llm_draft(self):
        return profile_llm(self._edited(), self._keys)

    def _incomplete(self, *profiles, model=True):
        """The brain fills a blank with its live setting, so the key would go to the previous provider's server."""
        for p in profiles:
            missing = "need_url" if not p["url"] else "need_model" if model and not p["model"] and p["dialect"] not in REALTIME else ""
            if missing:
                self._notice = missing
                if p["id"] != self._open:
                    self._edit_profile(p["id"])
                self._refresh_form()
                return True
        return False

    def _probe(self, kind):
        """Ask the local brain to list models or test the connection with the unsaved form values."""
        if self._probing or self._incomplete(self._edited(), model=kind == "test"):
            return
        self._notice = "unsaved" if self._notice == "unsaved" else ""
        draft, url, this_run = self._llm_draft(), self._form["url"].get(), object()
        self._probing, self._probe_result, self._probe_run = kind, None, this_run
        self._refresh_form()

        def run():
            result = self._ask_brain(kind, draft)

            def finished():
                if self._form is None or self._probe_run is not this_run:
                    return
                self._probing = ""
                self._probe_result = (kind, result, draft)
                if self._form["url"].get() == url:
                    self._models = result.get("models") or self._models
                self._refresh_form()

            self.ui_queue.put(("ui_callback", finished))

        threading.Thread(target=run, daemon=True).start()

    def _ask_brain(self, kind, draft):
        """The models a server offers, or how a test of the connection went. Waits, so never on the UI thread."""
        try:
            req = urllib.request.Request(self._http_base() + "/v1/config/" + kind,
                                         data=json.dumps(draft).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            # A local model may first have to load from disk.
            with self._opener_ref.open(req, timeout=300) as resp:
                return json.loads(resp.read())
        except (OSError, ValueError) as exc:
            return {"ok": False, "error": f"{self._t('runtime_offline')} ({exc})"}

    def _probe_message(self):
        t = self._t
        if self._probing:
            return t("probing_" + self._probing), "secondary"
        if not self._probe_result or self._probe_result[2] != self._llm_draft():
            return "", "secondary"  # nothing asked yet, or the form changed since the answer
        kind, result, _ = self._probe_result
        if not result.get("ok"):
            return t("probe_failed", e=result.get("error")), "rose"
        if kind == "models":
            count = len(result["models"])
            return t("models_found", n=count) if count else t("models_none"), "emerald" if count else "amber"
        if result.get("vision") is False:
            return t("test_no_vision"), "amber"
        return t("test_ok", s=f"{result['ms'] / 1000:.1f}"), "emerald"

    def _save_form(self, quick=False, also=None, done=None):
        """`also`: settings from outside the form that the brain needs in the same request.

        `done(ok)` is called once the brain has them, but never if something is missing (`_notice` says what).
        """
        if self._saving:
            return
        f = self._form
        self._store_profile()
        self._store_mode()
        self._load_mode()  # with its name and number as they are kept
        chosen, by_id = self._mode(), {p["id"]: p for p in self._profiles}
        acting, planner = by_id[chosen["fast_profile"]], by_id.get(chosen["planner_profile"])
        if not planner or any(p["dialect"] in REALTIME for p in (acting, planner)):  # a realtime model does both jobs
            planner = acting
        # On a fresh install the speech settings can be saved alone.
        unset = self._key_origin == url_origin("") and not any(acting[k] for k in ("url", "model", "token"))
        if not (unset and planner is acting) and self._incomplete(acting, planner):
            return
        record = {k: self._typed(k) for k, v in f.items()
                  if not k.startswith("wake_") and k not in (*_PROFILE, "token", *_MODE) and (k != "asr_api_key" or v.get().strip())}
        record["max_agents"] = record["max_agents"] or "0"
        record["max_tasks"] = str(int(record["max_tasks"] or 0) or 1)
        for k in ("max_agents", "max_tasks"):
            f[k].set(record[k])
        record.update(self._used())
        if not quick:
            words = [w.strip() for w in _COMMAS.split(f["wake_words"].get()) if re.search(r"\w", w)]
            if f["wake_enabled"].get() == "1" and not words:
                self._notice = "saved_no_wake_word"
                self._refresh_form()
                return
            try:
                edge = int(f["capture_max_edge"].get())
                quality = int(f["capture_jpeg_quality"].get())
                if not (640 <= edge <= 3840 and 30 <= quality <= 95):
                    raise ValueError
            except ValueError:
                self._notice = "saved_bad_capture"
                self._refresh_form()
                return
            record.update(capture_max_edge=edge, capture_jpeg_quality=quality)
            if f["wake_enabled"].get():
                record["voice"] = {"wake_enabled": f["wake_enabled"].get() == "1", "wake_words": words,
                                   "idle_timeout_s": float(f["wake_idle"].get()),
                                   "auto_standby": f["wake_standby"].get() == "1"}
            self.max_edge, self.jpeg_quality = edge, quality
        else:
            for k in ("capture_max_edge", "capture_jpeg_quality", "device_target"):
                record.pop(k, None)
        saved = self._load_settings_fn()
        if not self._asr_key_fits():  # this key, too, waits until its own server is used again
            if saved.get("asr_api_key"):
                self._keys["asr@" + self._asr_origin] = saved["asr_api_key"]
            record.setdefault("asr_api_key", self._keys.get("asr@" + url_origin(record["asr_endpoint"]), ""))
        if record["asr_endpoint"]:
            self._asr_origin = url_origin(record["asr_endpoint"])
        saved_keys = saved.get("api_keys") or {}
        for p in self._profiles:
            origin, key = url_origin(p["url"]), profile_llm(p, self._keys)["token"]
            if key:
                self._keys[f"{p['id']}@{origin}"] = key
            if p["token"]:
                self._keys[origin] = key
        if self._keys != saved_keys:
            record["api_keys"] = self._keys
        record["profiles"] = [{k: p[k] for k in ("id", *_PROFILE)} for p in self._profiles]
        record["modes"] = [dict(m) for m in self._modes]
        # The planner's own fields are what older versions read.
        record.update(profile_llm(planner, self._keys))
        origin = url_origin(record["url"])
        if not record["token"] and origin == self._key_origin:
            del record["token"]  # the brain may have a key we were never told
        else:
            self._key_origin = origin
            self._has_secret["token"] = bool(record["token"])
        payload = {k: record[k] for k in ("url", "model", "dialect", "effort", "web_search", "instructions", "token",
                                             "common_instructions", "voice") if k in record}
        payload.update(brain_modes({**record, "api_keys": self._keys}))
        payload["asr"] = {k[4:]: v for k, v in record.items() if k.startswith("asr_") and (v or k in ("asr_mode", "asr_api_key"))}
        payload.update(also or {})
        if not quick:
            payload["capture"] = {"max_edge": edge, "jpeg_quality": quality}
        self._save_settings_fn(record)
        self.echo_outputs = record["echo_outputs"]
        for p in self._profiles:
            p["token"] = ""
        f["token"].set("")
        if "asr_api_key" in record:
            self._has_secret["asr_api_key"] = bool(record["asr_api_key"])
            f["asr_api_key"].set("")
        self._saving = True
        self._notice = "applying"
        self._refresh_form()

        def finished(ok):
            self._redraw_rich_bar()
            if self._form is f:
                self._reachable = ok
                self._saving = False
                self._notice = "saved_synced" if ok else "saved_local_offline"
                self._refresh_form()
            if done:
                done(ok)

        self._post_config(payload, record.get("device_target"), callback=finished)

    def _settings_file(self, *, with_keys):
        """The form as it is now, saved or not."""
        self._store_profile()
        self._store_mode()
        f = self._form
        settings = {k: f[k].get() for k in _FILE_FORM if f["wake_enabled"].get() or not k.startswith("wake_")}
        settings.update(self._used())
        settings.update({k: getattr(self, _GENERAL_ATTR.get(k, k)) for k in _FILE_GENERAL})
        profiles = [{k: p[k] for k in _FILE_PROFILE} for p in self._profiles]
        if with_keys:
            settings["asr_api_key"] = f["asr_api_key"].get().strip() or self._load_settings_fn().get("asr_api_key") or ""
            for exported, p in zip(profiles, self._profiles):
                exported["token"] = profile_llm(p, self._keys)["token"]
        return {"app": "MiniSkydive", "settings": settings, "profiles": profiles, "modes": self._modes}

    def _export_settings(self):
        from tkinter import filedialog, messagebox
        t, win = self._t, self._settings_win
        path = filedialog.asksaveasfilename(
            parent=win, title=t("lbl_export"), defaultextension=".json", filetypes=[("JSON", "*.json")],
            initialfile="MiniSkydive-settings-with-keys" if self._export_keys else "MiniSkydive-settings")
        if not path or self._form is None:
            return
        try:
            Path(path).write_text(json.dumps(self._settings_file(with_keys=self._export_keys), ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        except OSError as exc:
            messagebox.showerror(t("lbl_export"), t("export_failed", e=exc), parent=win)

    def _import_settings(self):
        from tkinter import filedialog, messagebox
        t, win, f = self._t, self._settings_win, self._form
        path = filedialog.askopenfilename(parent=win, title=t("lbl_import"), filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            settings, profiles, modes = read_settings_file(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            messagebox.showerror(t("lbl_import"), t("import_failed"), parent=win)
            return
        question, days = t("import_confirm"), settings.get("history_days", 0)
        if self._deletes_more(days):
            question += "\n\n" + t("confirm_history_days", n=days)
        if off := self._turns_off(settings):
            question += "\n\n" + t("import_turns_off", what="\n".join("– " + t("sw_" + key) for key in off))
        if messagebox.askokcancel(t("lbl_import"), question, parent=win) and self._form is f and not self._saving:
            self._use_settings_file(settings, profiles, modes)

    # What `skydive-agent app` asks for, passed on by the brain (`SkydiveAppSession.app_command`)
    def _app_command(self, name, args, reply):
        own, file, change = dict.fromkeys(_FORM_STATE), None, []

        def within(step):
            """Work on a form of the command's own, as if no window were open: the user may be typing in theirs."""
            users = {k: getattr(self, k, None) for k in _FORM_STATE}
            vars(self).update(own)
            try:
                step()
            finally:
                own.update({k: getattr(self, k) for k in _FORM_STATE})
                vars(self).update(users)

        def fail(error):
            reply({"ok": False, "error": error})

        def saved(ok):
            self._commanded = False
            reply({"ok": True} if ok else {"ok": False, "error": self._t("saved_local_offline")})

        def with_form():
            if name == "settings.get":
                reply({"ok": True, "document": self._settings_document()})
            elif name == "settings.put":
                if self._settings_document() != args["was"] or self._load_settings_fn() != file:  # the user may just have saved
                    raise ValueError("The settings have changed in the meantime. Try again.")
                settings, profiles, modes = read_settings_file(json.dumps(args["document"]))
                if off := self._turns_off(settings):  # an AI may be asking, talked into it by a web page
                    raise ValueError(f"Only the user can turn off {' and '.join(off)}, by hand in the settings window: {self._t('tab_general')} > "
                                     f"{self._t('grp_safety')}. No command can. Do not try another way, tell the user.")
                was, kept = self._form_state(), {p["id"] for p in profiles}
                for gone in [p for p in self._profiles if p["id"] not in kept]:
                    self._delete_profile(gone)  # with its key
                self._use_settings_file(settings, profiles, modes, done=saved)
                if self._saving:
                    change[:] = was, self._form_state()
                    return  # `saved` goes on
                raise ValueError(self._t(self._notice))
            elif name == "probe":
                draft = profile_llm(next(p for p in self._profiles if p["id"] == args["profile"]), self._keys)
                threading.Thread(target=lambda: reply(self._ask_brain(args["kind"], draft)), daemon=True).start()
            self._commanded = False

        def run():
            look = self.theme_pref, self.ui_language_pref
            try:
                within(with_form)
            except Exception as exc:  # whoever asked is waiting for an answer
                self._commanded = False
                fail(str(exc) if type(exc) is ValueError else repr(exc))
            if name == "settings.put":  # now the user's form and windows, which were left out until here
                if change and self._form is not None:
                    self._has_secret, self._key_origin, self._asr_origin = (own[k] for k in ("_has_secret", "_key_origin", "_asr_origin"))
                    self._catch_up(*change)
                if look != (self.theme_pref, self.ui_language_pref) and (self._settings_win or self._drawer_win):
                    self._change_appearance()
                else:
                    self._refresh_form()

        if name == "open" and args.get("window") in ("api", "general", "permissions", "shortcuts", "history"):
            reply({"ok": True})
            if args["window"] == "history":
                self._open_history_window()
            else:
                self._open_rich_settings_dialog(active_tab=args["window"])
        elif name == "quit":
            reply({"ok": True})
            self.root.after(300, self._quit_app)  # the answer has to get out first
        elif name not in ("settings.get", "settings.put", "probe"):
            fail(f"The app does not know this command: {name}")
        elif self._commanded or self._form is not None and self._saving:  # the brain does not have it all yet
            fail("The app is just saving its settings. Try again in a moment.")
        else:
            self._commanded, file = True, dict(self._load_settings_fn())
            within(lambda: self._start_form(then=run, within=within))

    def _form_state(self):
        """All that the form holds, saved or not, in the shape that `rebased` compares."""
        self._store_profile()
        self._store_mode()
        return {"fields": {k: var.get() for k, var in self._form.items() if k not in (*_PROFILE, "token", *_MODE)},
                "profiles": {p["id"]: dict(p) for p in self._profiles}, "modes": {m["id"]: dict(m) for m in self._modes},
                "keys": dict(self._keys)}

    def _catch_up(self, was, now):
        """Bring what a command changed and saved into the user's form. What they changed there themselves stays, unsaved."""
        mine = self._form_state()
        new = rebased(mine, was, now)
        if new == mine:
            return
        for key, value in new["fields"].items():
            if value != mine["fields"][key]:
                self._form[key].set(value)
        # Never none at all: the user may have deleted one here, and the command the other
        self._profiles, self._modes = ([dict(x) for x in (new[k] or now[k]).values()] for k in ("profiles", "modes"))
        self._keys = new["keys"]
        opened, self._open_mode = self._open_mode, ""  # settling would tidy up the text that is being typed there
        self._settle_modes()
        self._open_mode = opened
        for kind, ident, keys in (("profiles", self._open, (*_PROFILE, "token")), ("modes", opened, _MODE)):
            for x in getattr(self, "_" + kind):
                if x["id"] == ident:
                    for key in keys:
                        if x[key] != mine[kind].get(ident, {}).get(key):
                            self._form[key].set(x[key])

    def _settings_document(self):
        document = self._settings_file(with_keys=False)
        for p in document["profiles"]:
            p["has_key"] = bool(profile_llm(p, self._keys)["token"]) or (
                url_origin(p["url"]) == self._key_origin and self._has_secret["token"])
        return json.loads(json.dumps(document))  # a copy: it leaves this thread

    def _use_settings_file(self, settings, profiles, modes, done=None):
        f = self._form
        self._store_mode()
        if modes:
            self._modes = modes
        else:  # from an older version: what it holds becomes one more mode, unless there is one like it
            method, ids = settings.get("agent_mode", self._mode()["agent_mode"]), [p["id"] for p in profiles]
            mode = next(m for m in first_modes({**settings, "profiles": profiles}, self._lang()) if m["id"] == method)
            wanted = {"agent_mode": method, "fast_profile": mode["fast_profile"] if mode["fast_profile"] in ids else ids[0],
                      "planner_profile": mode["planner_profile"] if mode["planner_profile"] in ids else ""}
            if "common_instructions" in settings:
                wanted["common_instructions"] = mode["common_instructions"]
            same = next((m for m in (self._mode(), *self._modes) if wanted.items() <= m.items()), None)
            settings["mode"] = same["id"] if same else self._add_mode(self._mode(), **wanted, mode_name=mode["mode_name"])
        self._open = self._open_mode = ""  # what was typed into the open profile goes away with it
        f["token"].set("")
        self._profiles = []
        for p in profiles:
            self._profiles.append({**p, "name": self._free_name(p["name"]) if p["name"] else self._profile_name(p["url"])})
        for key in _FILE_FORM:
            if key in settings and key not in _MODE:
                f[key].set(settings[key])
        f["asr_api_key"].set(settings.get("asr_api_key", ""))
        self._settle_roles()
        general = {k: settings[k] for k in _FILE_GENERAL if k in settings}
        self._save_settings_fn(general)
        self._settings_tab = "api"  # its footer tells how it went, and what is missing
        for key, value in general.items():
            attr = _GENERAL_ATTR.get(key, key)
            if getattr(self, attr) != value:
                self._apply_general(attr, value)
        brain = {k: general[k] for k in _BRAIN_NEEDS if k in general}
        self._save_form(also=brain, done=done)
        if not self._saving:  # refused until something missing is filled in
            self._post_config(brain)

    def _change_appearance(self):
        if not getattr(self, "_rich_ui", False):
            return
        self.p = self._palette()
        self._redraw_rich_bar()
        for win in (self._settings_win, self._history_win):
            if win:
                theme.apply_win32_window_chrome(self._hwnd_of(win), dark=theme.resolve_theme(self.theme_pref) != "light")
                ui_glass.tint(win, None, clear=self._clear_glass, opacity=self._window_opacity)
        if self._settings_win:
            self._draw_settings()
        if self._history_win:
            self._draw_history()
        if self._drawer_win:
            self._draw_drawer()
        if self._reply_win:
            text, warning = self._reply_win.message
            expiry = self._reply_expiry
            self._show_reply_card(text, is_warning=warning)
            self._reply_expiry = expiry
        if self._confirm_win:
            self._ask_question(self._confirm_win.question)
        if self._caption_win:
            remaining = self._caption_expiry - time.monotonic()
            text = self._caption_text["text"]
            self._clear_rich_caption()
            if remaining > 0:
                self._show_rich_caption(text, ttl_ms=remaining * 1000)
        if self._heard_win:
            text, expiry = self._heard_text["text"], self._heard_expiry
            self._clear_heard()
            self._show_heard(text)
            self._heard_expiry = expiry

    def set_ui_language(self, pref):
        self.ui_language_pref = pref
        self._save_settings_fn({"ui_language": pref})
        self._post_config({"agent_window": agent_window_texts(pref), "limit_texts": limit_texts(pref)})
        self._change_appearance()

    def set_theme(self, pref):
        self.theme_pref = pref
        self._save_settings_fn({"theme": pref})
        self._change_appearance()

    def _group(self, parent, key, tip=""):
        head = self._frame(parent)
        head.pack(anchor="w", padx=self._sp(3), pady=(self._sp(14), self._sp(6)))
        self._label(head, self._t(key), 12, color="secondary", bold=True).pack(side="left")
        if tip:
            self._info(head, tip)
        return self._panel(parent)

    def _row(self, parent, label="", height=40, tip=""):
        if parent.winfo_children():
            self._rule(parent)
        row = self._frame(parent, height=self._sp(height))
        row.pack(fill="x")
        row.pack_propagate(False)
        if label:
            title = self._frame(row)
            title.pack(side="left", padx=(0, self._sp(12)))
            self._label(title, self._t(label), 13).pack(side="left")
            if tip:
                self._info(title, tip)
        return row

    def _entry(self, row, key, *, width=None, placeholder=""):
        p, sp, var = self.p, self._sp, self._form[key]
        secret = key in self._has_secret
        holder = self._frame(row, height=sp(27), width=sp(width or 1))
        holder.pack(side="right", fill=None if width else "x", expand=not width)
        bg = self._label(holder)
        bg.place(relwidth=1, relheight=1)
        entry = self.tk.Entry(holder, textvariable=var, font=self._font(12, mono=True), relief="flat",
                              highlightthickness=0, bd=0, bg=p["field"], fg=p["fg"], insertbackground=p["action"],
                              selectbackground=p["accent"], show="•" if secret else "")
        entry.place(x=sp(8), rely=.5, relwidth=1, width=-sp(16), anchor="w")
        if secret and (self._token_saved() if key == "token" else self._has_secret[key] and self._asr_key_fits()):
            placeholder = self._t("ph_key_keep")
        hint = self._label(holder, placeholder, 12, color="muted", anchor="w", cursor="xterm")
        hint.configure(bg=p["field"])
        hint.bind("<Button-1>", lambda e: entry.focus_set())

        def paint(_e=None):
            if holder.winfo_width() <= sp(12):
                return
            focused = self._focused() == entry
            _set_image(bg, theme.rounded(holder.winfo_width(), sp(27), sp(10), p["field"],
                                         edge=p["accent"] if focused else None, background=row["bg"]))
            if placeholder and not focused and not var.get():
                hint.place(x=sp(8), rely=.5, relwidth=1, width=-sp(16), anchor="w")
                hint.lift()
            else:
                hint.place_forget()

        holder.bind("<Configure>", paint)
        entry.bind("<FocusIn>", paint)
        entry.bind("<FocusOut>", paint)
        return entry

    def _text_box(self, parent, key, placeholder):
        """Free text over several lines. It grows with the text up to a point, then scrolls."""
        p, sp, var = self.p, self._sp, self._form[key]
        holder = self._frame(parent)
        holder.pack(fill="x", pady=sp(6))
        bg = self._label(holder)
        bg.place(relwidth=1, relheight=1)
        box = self.tk.Text(holder, height=3, width=1, wrap="word", font=self._font(12), undo=True, relief="flat",
                           bd=0, highlightthickness=0, padx=0, pady=0, bg=p["field"], fg=p["fg"],
                           insertbackground=p["action"], selectbackground=p["accent"])
        box.pack(fill="x", padx=sp(9), pady=sp(7))
        box.insert("1.0", var.get())
        box.edit_reset()  # undo must not take away the saved text
        hint = self._label(holder, placeholder, 12, color="muted", anchor="w", cursor="xterm")
        hint.configure(bg=p["field"])
        hint.bind("<Button-1>", lambda _e: box.focus_set())

        def paint(_e=None):
            if holder.winfo_width() <= sp(12):
                return
            focused = self._focused() == box
            _set_image(bg, theme.rounded(holder.winfo_width(), holder.winfo_height(), sp(10), p["field"],
                                         edge=p["accent"] if focused else None, background=parent["bg"]))
            if focused or var.get():
                hint.place_forget()
            else:
                hint.place(x=sp(9), y=sp(6))
                hint.lift()

        def fit(_e=None):
            lines = box.count("1.0", "end-1c", "displaylines")
            box.configure(height=min(10, max(3, 1 + (lines[0] if lines else 0))))

        def changed(_e):
            if box.edit_modified():
                box.edit_modified(False)
                var.set(box.get("1.0", "end-1c"))
                fit()

        def wheel(event):
            if box.yview() != (0.0, 1.0):  # else the page scrolls
                box.yview_scroll(-2 if event.delta > 0 else 2, "units")
                return "break"

        box.edit_modified(False)
        holder.bind("<Configure>", paint)
        box.bind("<Configure>", fit)
        box.bind("<<Modified>>", changed)
        box.bind("<FocusIn>", paint)
        box.bind("<FocusOut>", paint)
        box.bind("<MouseWheel>", wheel)
        box.bind("<Tab>", lambda _e: box.event_generate("<<NextWindow>>") or "break")
        box.bind("<Shift-Tab>", lambda _e: box.event_generate("<<PrevWindow>>") or "break")
        return box

    def _combo(self, row, values, *, current="", variable=None, on_pick=None):
        """Native drop-down. With `variable` the text stays editable; otherwise it only picks from the list."""
        from tkinter import ttk

        p, sp = self.p, self._sp
        style = ttk.Style(self.root)
        style.theme_use("clam")  # the only built-in Windows theme that honors custom colors
        style.configure("Form.TCombobox", background=p["field"], foreground=p["fg"], arrowcolor=p["fg"],
                        insertcolor=p["action"], bordercolor=p["field"], lightcolor=p["field"],
                        darkcolor=p["field"], padding=(sp(5), sp(3)), arrowsize=sp(12))
        style.map("Form.TCombobox", fieldbackground=[("", p["field"])], background=[("", p["field"])],
                  foreground=[("", p["fg"])], bordercolor=[("focus", p["accent"])],
                  selectbackground=[("readonly", p["field"]), ("", p["accent"])],
                  selectforeground=[("", p["fg"])])
        for option, color in (("background", "field"), ("foreground", "fg"), ("selectBackground", "accent")):
            self.root.option_add(f"*TCombobox*Listbox.{option}", p[color])
        self.root.option_add("*TCombobox*Listbox.font", self._font(12))
        box = ttk.Combobox(row, values=values, style="Form.TCombobox", font=self._font(12, mono=bool(variable)),
                           state="normal" if variable else "readonly", height=14)
        if variable:
            box.configure(textvariable=variable)
        else:
            box.set(current)
            box.bind("<<ComboboxSelected>>", lambda _e: on_pick(box.current()))
        box.bind("<MouseWheel>", lambda _e: "break")  # scrolling the form must not change the value
        box.pack(side="right", fill="x", expand=True)
        return box

    def _api_fields(self, parent, *, quick=False):
        sp, t, f = self._sp, self._t, self._form
        def titled(parent, label, tip=""):
            row = self._row(parent, height=37)
            title = self._frame(row, width=sp(110), height=sp(30))
            title.pack(side="left")
            title.pack_propagate(False)
            self._label(title, t(label), 12, color="secondary").pack(side="left")
            if tip:
                self._info(title, tip)
            return row

        def field(parent, label, key, hint="", tip=""):
            self._entry(titled(parent, label, tip), key, placeholder=hint)

        def pick(key):
            def apply(value):
                f[key].set(value)
                self._notice = "unsaved"
                self._refresh_form()
            return apply

        if quick:
            self._mode_combo(titled(parent, "grp_default_mode"))
            self._label(parent, self._mode_summary(self._mode()), 12, color="secondary", wraplength=sp(330),
                        justify="left").pack(anchor="w", pady=(0, sp(7)))
        else:
            default = self._group(parent, "grp_default_mode")
            self._mode_combo(titled(default, "lbl_mode", t("desc_default_mode")))
            if not talks(self._live(self._mode()), self._profiles):
                self._own_screen_fields(default, pick)
            self._mode_list(self._group(parent, "grp_modes"), titled, pick)
            self._profile_list(self._group(parent, "grp_profiles"), titled, pick)

        asr = parent if quick else self._group(parent, "grp_asr")
        local = f["asr_mode"].get() == "local"
        row = self._row(asr, "lbl_asr_short" if quick else "lbl_asr_engine", 41, t("desc_asr_local") if local else "")
        self._segmented(row, [("local", t("asr_local")), ("http", t("asr_remote"))],
                        f["asr_mode"].get(), pick("asr_mode"))
        if not local:
            field(asr, "lbl_asr_endpoint", "asr_endpoint", "https://…")
            field(asr, "lbl_asr_model", "asr_model")
            field(asr, "lbl_asr_key", "asr_api_key", t("lbl_key_placeholder"))
        if quick:
            return
        wake, idle = f["wake_enabled"].get(), f["wake_idle"].get()
        if wake:  # blank until the brain or an earlier save told us
            self._segmented(self._row(asr, "lbl_wake", 41), [("1", t("opt_on")), ("0", t("opt_off"))],
                            wake, pick("wake_enabled"))
            if wake == "1":
                field(asr, "lbl_wake_words", "wake_words", tip=t("desc_wake_on"))
                self._segmented(self._row(asr, "lbl_wake_idle", 41),
                                [(s, t("opt_seconds", n=s)) for s in sorted({"10", "30", "60", "180", idle}, key=float)],
                                idle, pick("wake_idle"))
                self._segmented(self._row(asr, "lbl_wake_standby", 41, t("desc_wake_standby")), [("1", t("opt_on")), ("0", t("opt_off"))],
                                f["wake_standby"].get(), pick("wake_standby"))
            else:
                self._warning(asr, "desc_wake_off")
        self._output_list(asr)
        row = self._row(asr, "lbl_my_voice", 42, t("desc_my_voice"))
        if self.voice_enrolled:
            self._button(row, t("btn_clear"), lambda: self._enroll_voice("delete"), kind="danger").pack(side="right")
        self._button(row, t("btn_enroll_again" if self.voice_enrolled else "btn_enroll"),
                     lambda: self._enroll_voice("start")).pack(side="right", padx=(0, sp(7)))
        row = self._row(self._group(parent, "grp_capture"), height=42)
        for name, key, unit in (("lbl_cap_edge", "capture_max_edge", "px"), ("lbl_cap_quality", "capture_jpeg_quality", "%")):
            part = self._frame(row)
            part.pack(side="left", fill="x", expand=True, padx=(0, sp(9)))
            self._label(part, t(name), 12).pack(side="left")
            self._label(part, unit, 12, color="secondary").pack(side="right", padx=(sp(5), sp(4)))
            self._entry(part, key, width=63)

    def _output_list(self, parent):
        """Whose sound the microphone does not hear. The ids are only of this PC, so no exported file has them."""
        t, sp, var = self._t, self._sp, self._form["echo_outputs"]
        chosen = [ident for ident in var.get().split(",") if ident]

        def unfold():
            self._outputs = None if self._outputs else list_outputs(chosen)
            self._refresh_form()

        def choose(ident, on):
            now = [c for c in var.get().split(",") if c not in ("", ident)] + [ident] * on
            var.set(",".join(now))
            if self._notice != "unsaved" or bool(now) != bool(chosen):  # drawing the tab is slow, the box shows it already
                self._notice = "unsaved"
                self._refresh_form()

        self._button(self._row(parent, "lbl_echo", 42, t("desc_echo_on")), t("btn_echo_done") if self._outputs else t("btn_echo", n=len(chosen)),
                     unfold).pack(side="right")
        if not chosen:
            self._warning(parent, "desc_echo_off")
        if self._outputs:
            default, connected, missing = self._outputs
            names = {DEFAULT_OUTPUT: t("opt_echo_default", name=default), **connected,
                     **{ident: t("opt_echo_missing", name=name) for ident, name in missing.items()}}
            for ident, name in names.items():
                self._checkbox(parent, name, ident in chosen, lambda on, ident=ident: choose(ident, on)).pack(anchor="w", pady=(0, sp(7)))

    def _mode_combo(self, row):
        def choose(index):
            self._form["mode"].set(self._modes[index]["id"])
            self._notice = "unsaved"
            self._refresh_form()

        self._names_combo(row, "mode_name", lambda: [(m["mode_name"], m["id"] == self._open_mode) for m in self._modes],
                          lambda: self._modes.index(self._mode()), choose)

    def _mode_list(self, group, titled, pick):
        """Every mode as one line; the open one unfolds into its fields. None of this changes which one is used."""
        sp, t = self._sp, self._t

        def change(action, *args, **values):
            manager = self._form["task_manager"].get()
            self._edit_mode(action(*args, **values) or self._open_mode)
            gone = manager != self._form["task_manager"].get() and self._several_tasks()
            self._notice, self._show_open = "manager_deleted" if gone else "unsaved", "mode_name"
            self._refresh_form()

        def fold(ident):
            self._edit_mode("" if ident == self._open_mode else ident)
            self._show_open = "mode_name"
            self._refresh_form()

        for m in self._modes:
            opened = m["id"] == self._open_mode
            buttons = [("btn_delete", "danger", lambda m=m: change(self._delete_mode, m))] if len(self._modes) > 1 else []
            buttons.append(("btn_duplicate", "link", lambda m=m: change(self._add_mode, m)))
            self._fold_row(group, "mode_name", m["mode_name"], self._mode_summary(m), opened, lambda i=m["id"]: fold(i), buttons,
                           mark=t("mark_default") if m is self._mode() else "")
            if opened:
                self._mode_fields(group, titled, pick)
        for made in self._made_modes:
            row = self._row(group, height=43)
            for keep, label, kind in ((False, "btn_discard", "danger"), (True, "btn_keep", "link")):
                self._button(row, t(label), lambda m=made, k=keep: self._keep_mode(m, k), kind=kind).pack(side="right")
            self._label(row, t("lbl_made_mode", name=made["mode_name"]), 13, bold=True).pack(side="left")
            for text in filter(None, (self._mode_summary(made), made["use_for"], made["common_instructions"])):
                self._label(group, text, 12, color="secondary", wraplength=sp(420), justify="left").pack(anchor="w", pady=(0, sp(7)))
        new = {"mode_name": t("mode_new"), "agent_mode": "normal", "use_for": "", "common_instructions": ""}
        self._button(self._row(group, height=43), t("btn_add_mode"), lambda: change(self._add_mode, self._mode(), **new),
                     kind="link").pack(side="left")

    def _mode_fields(self, group, titled, pick):
        sp, t, f = self._sp, self._t, self._form
        self._entry(titled(group, "lbl_profile_name"), "mode_name")
        realtime = self._role("fast_profile")["dialect"] in REALTIME
        if not realtime:
            self._entry(titled(group, "lbl_use_for", t("desc_use_for")), "use_for", placeholder=t("ph_use_for"))
            methods = "\n".join(f"{t('method_' + m)}: {t('desc_agent_mode_' + m)}" for m in ("normal", "deep"))
            self._segmented(titled(group, "lbl_method", methods), [(m, t("method_" + m)) for m in ("normal", "deep")],
                            f["agent_mode"].get(), pick("agent_mode"))
        self._profile_combo(titled(group, "lbl_acting"), "fast_profile", pick("fast_profile"))
        if not realtime and f["agent_mode"].get() == "normal":
            self._profile_combo(titled(group, "lbl_planning", t("desc_roles")), "planner_profile", pick("planner_profile"))
        self._rule(group)
        self._label(group, t("lbl_common_instructions"), 12, color="secondary").pack(anchor="w", pady=(sp(8), 0))
        self._text_box(group, "common_instructions", t("ph_common_instructions"))

    def _own_screen_fields(self, group, pick):
        """Only the mode in use hands out jobs, so these are not part of a mode."""
        allowed = self._form["own_screen"].get()
        for key in ("max_tasks", "max_agents"):
            entry = self._entry(self._row(group, "lbl_" + key, 41, self._t("desc_" + key)), key, width=63)
            entry.configure(validate="key", validatecommand=(self.root.register(
                lambda text: re.fullmatch("[0-9]{0,2}", text) is not None), "%P"))
            if key == "max_tasks":
                self._manager_fields(self._part_while(group, key, self._several_tasks), pick)
        self._warning(self._part_while(group, "max_agents", lambda: int(self._form["max_agents"].get() or 0) >= _MANY_AGENTS),
                      "warn_max_agents")
        self._segmented(self._row(group, "lbl_own_screen", 41, self._t("desc_own_screen")),
                        [("1", self._t("opt_allow")), ("0", self._t("opt_deny"))], allowed, pick("own_screen"))

    def _part_while(self, group, key, wanted):
        """A part of the form that is there only while `wanted()`, also while the user is still typing into the field `key`."""
        var, holder = self._form[key], self._frame(group)
        holder.pack(fill="x")
        part = self._frame(holder)

        def show(*_):
            if wanted():
                part.pack(fill="x")
            else:
                part.pack_forget()
                holder.configure(height=1)  # an emptied frame keeps its size

        show()
        trace = var.trace_add("write", show)
        holder.bind("<Destroy>", lambda _e: var.trace_remove("write", trace))
        return part

    def _warning(self, parent, key):
        self._label(parent, self._t(key), 12, color="amber", wraplength=self._sp(420), justify="left").pack(
            anchor="w", pady=(0, self._sp(7)))

    def _price_unknown(self):
        """Whether an AI may be used whose costs cannot be counted: by the agent in use, or by one that it or the task manager calls."""
        modes = [self._live(self._mode())]
        profiles = [self._edited() if p["id"] == self._open else p for p in self._profiles]
        if not talks(modes[0], profiles) and (int(self._form["max_agents"].get() or 0) or self._several_tasks()):
            modes += able_modes([self._live(m) for m in self._modes], profiles)
        used = {m["fast_profile"] for m in modes} | {m["planner_profile"] for m in modes if m["agent_mode"] == "normal" and not talks(m, profiles)}
        return any(p["id"] in used and p["url"] and not knows_price(LLMConfig(base_url=p["url"], model=p["model"])) for p in profiles)

    def _several_tasks(self):
        return int(self._form["max_tasks"].get() or 0) > 1

    def _manager_able(self):
        """Whether the mode chosen as task manager can be that, as typed so far. If not, the brain never hears of it."""
        profiles = [self._edited() if p["id"] == self._open else p for p in self._profiles]
        return all(able_modes([self._live(m)], profiles) for m in self._modes if m["id"] == self._form["task_manager"].get())

    def _manager_fields(self, group, pick):
        """Who hears and hands out the user's requests while tasks run."""
        def ids():
            return ["", *(m["id"] for m in self._modes)]

        self._frame(group).pack()  # so that the row draws a line above itself
        self._names_combo(self._row(group, "lbl_task_manager", 41, self._t("desc_task_manager")), "mode_name",
                          lambda: [(self._t("opt_manager_auto"), False), *((m["mode_name"], m["id"] == self._open_mode) for m in self._modes)],
                          lambda: ids().index(self._form["task_manager"].get()), lambda i: pick("task_manager")(ids()[i]))
        if not self._manager_able():
            self._warning(group, "warn_task_manager")

    def _names_combo(self, row, typed, options, chosen, on_pick):
        """A drop-down of names. `options()`: (name, whether it is being changed in the field `typed` right now)."""
        var = self._form[typed]

        def fill(*_):
            names = [var.get() if editing else name for name, editing in options()]
            box.configure(values=names)
            box.set(names[chosen()])

        box = self._combo(row, [], on_pick=on_pick)
        fill()
        trace = var.trace_add("write", fill)
        box.bind("<Destroy>", lambda _e: var.trace_remove("write", trace))

    def _profile_combo(self, row, role, on_pick):
        f = self._form

        def options():
            same = [{"id": "", "name": self._t("opt_same_as_acting")}] if role == "planner_profile" else []
            return same + [p for p in self._profiles if not (same and p["dialect"] in REALTIME)]

        self._names_combo(row, "name", lambda: [(p["name"], bool(p["id"]) and p["id"] == self._open) for p in options()],
                          lambda: next((i for i, p in enumerate(options()) if p["id"] == f[role].get()), 0),
                          lambda i: on_pick(options()[i]["id"]))

    def _fold_row(self, group, key, name, detail, opened, toggle, buttons, mark=""):
        """One line of a list. Opened, its name follows the form's `key` and its fields are to be drawn below it."""
        sp = self._sp
        head = self._row(group, height=46)
        for label, kind, action in buttons:
            self._button(head, self._t(label), action, kind=kind).pack(side="right")
        title = self._frame(head)
        title.pack(side="left", fill="both", expand=True)
        arrow = self._label(title, "▾" if opened else "▸", 13, color="secondary")
        arrow.pack(side="left", padx=(0, sp(8)))
        names = self._frame(title)
        names.pack(side="left", fill="x", expand=True)
        line = self._frame(names)
        line.pack(fill="x")
        label = self._label(line, anchor="w", **({"textvariable": self._form[key]} if opened else {}))
        label.configure(font=self._font(13, bold=True), **({} if opened else {"text": name}))
        label.pack(side="left")
        marked = self._label(line, mark, 11, color="secondary")  # beside the name, or it would look like one of the buttons
        marked.pack(side="left", padx=sp(8))
        below = self._label(names, detail, 11, color="secondary", anchor="w")
        if not opened:  # its fields show this
            below.pack(fill="x")
        _bind_click(title, toggle)
        for seq, color in (("<FocusIn>", "action"), ("<FocusOut>", "fg")):
            title.bind(seq, lambda _e, fg=self.p[color]: label.configure(fg=fg))
        for part in (arrow, names, line, label, marked, below):
            part.configure(cursor="hand2")
            part.bind("<ButtonRelease-1>", lambda _e: toggle())
        if opened and self._show_open == key:
            self._open_head = head

    def _profile_list(self, group, titled, pick):
        """Every saved API as one line; the open one unfolds into its fields."""
        t = self._t

        def change(action, *args):
            self._edit_profile(action(*args) or self._open)
            self._notice, self._show_open = "unsaved", "name"
            self._refresh_form()

        def fold(ident):
            self._edit_profile("" if ident == self._open else ident)
            self._show_open = "name"
            self._refresh_form()

        for p in self._profiles:
            opened = p["id"] == self._open
            buttons = [("btn_delete", "danger", lambda p=p: change(self._delete_profile, p))] if len(self._profiles) > 1 else []
            buttons.append(("btn_duplicate", "link", lambda p=p: change(self._copy_profile, p)))
            self._fold_row(group, "name", p["name"], " · ".join(filter(None, (p["model"], _host(p["url"])))), opened,
                           lambda i=p["id"]: fold(i), buttons)
            if opened:
                self._profile_fields(group, titled, pick)
        self._combo(self._row(group, height=43), [x.label for x in PRESETS] + [t("preset_custom")], current=t("btn_add_profile"),
                    on_pick=lambda i: change(self._add_profile, *(PRESETS[i][1:4] if i < len(PRESETS) else ("openai", "", ""))))

    def _profile_fields(self, group, titled, pick):
        sp, t, f = self._sp, self._t, self._form

        def select_preset(index):
            chosen = PRESETS[index] if index < len(PRESETS) else Preset("", "openai", "")
            unnamed = re.sub(r" \d+$", "", f["name"].get().strip()) in {"", re.sub(r" \d+$", "", self._profile_name(f["url"].get()))}
            for name in ("dialect", "url", "model"):
                f[name].set(getattr(chosen, name))
            if unnamed:
                f["name"].set(self._profile_name(chosen.url))
            f["token"].set("")
            self._models, self._notice = [], "unsaved"
            self._refresh_form()

        url = f["url"].get().strip().rstrip("/")
        preset = next((x for x in PRESETS if x.url == url), None)
        realtime = f["dialect"].get() in REALTIME
        self._entry(titled(group, "lbl_profile_name"), "name")
        self._combo(titled(group, "lbl_preset"), [x.label for x in PRESETS] + [t("preset_custom")],
                    current=preset.label if preset else t("preset_custom"), on_pick=select_preset)
        self._entry(titled(group, "lbl_ws" if realtime else "lbl_llm_url"), "url",
                    placeholder="wss://…" if realtime else "https://…")
        row = titled(group, "lbl_llm_key")
        if preset and preset.key_url:
            self._button(row, t("btn_get_key"), lambda: webbrowser.open(preset.key_url),
                         kind="link").pack(side="right", padx=(sp(6), 0))
        self._entry(row, "token", placeholder=t("ph_key_local" if preset and not preset.key_url else "lbl_key_placeholder"))
        row = titled(group, "lbl_model")
        self._button(row, t("btn_models"), lambda: self._probe("models"), kind="link").pack(side="right", padx=(sp(6), 0))
        self._combo(row, self._models, variable=f["model"])
        if not realtime:
            # Claude and Gemini cannot turn thinking off. One of them can be asked to hardly think
            always = is_claude_code(url) or "api.anthropic.com" in url or "generativelanguage.googleapis.com" in url
            if always and f["effort"].get() == "none" and not thinks_least(url, f["model"].get()):
                f["effort"].set("low")  # as shown: or it would turn into the least once such a model is chosen
            for least in (False, True):
                part = self._part_while(group, "model", lambda least=least: thinks_least(url, f["model"].get()) == least)
                self._frame(part).pack()  # so that the row draws a line above itself
                choices = [(e, t("effort_least" if least and e == "none" else "effort_" + e)) for e in EFFORTS[always and not least:]]
                effort = f["effort"].get()
                self._segmented(titled(part, "lbl_effort"), choices, effort if effort in dict(choices) else "low", pick("effort"))
        if "api.anthropic.com" in url:  # searches on its own servers
            self._segmented(titled(group, "lbl_web_search"), [("0", t("opt_off")), ("1", t("opt_on"))],
                            f["web_search"].get(), pick("web_search"))
        self._rule(group)
        self._label(group, t("lbl_instructions"), 12, color="secondary").pack(anchor="w", pady=(sp(8), 0))
        self._text_box(group, "instructions", t("ph_instructions"))
        self._rule(group)
        row = self._frame(group)
        row.pack(fill="x", pady=sp(6))
        self._button(row, t("btn_test"), lambda: self._probe("test")).pack(side="right", anchor="n", padx=(sp(8), 0))
        message, color = self._probe_message()
        self._label(row, message, 12, color=color, wraplength=sp(300), justify="left", anchor="w").pack(side="left")

    def _enroll_voice(self, action):
        if action == "start" and not self.live_on:
            self._toggle_mic()
        if not self._post_net("json", {"type": "voice.enroll", "data": {"action": action}}):
            self._show_reply_card(self._t("msg_not_sent"), is_warning=True)

    def _on_enroll_state(self, state):
        self._show_reply_card(self._t("enroll_" + str(state.get("status")), step=state.get("step"),
                                      total=state.get("total"), word=self.wake_word or "MiniSkydive"))
        if "enrolled" in state:
            self.voice_enrolled = bool(state["enrolled"])
            self._refresh_form()

    def _form_footer(self, parent, *, quick=False):
        sp, t = self._sp, self._t
        row = self._frame(parent, height=sp(38 if quick else 54))
        row.pack(side="bottom", fill="x", padx=0 if quick else sp(20))
        row.pack_propagate(False)
        if quick:
            self._button(row, t("btn_all_settings"), lambda: self._open_rich_settings_dialog(active_tab="api"),
                         kind="link").pack(side="left", padx=(0, sp(8)))
        self._button(row, t("applying" if self._saving else "btn_save_apply"),
                     lambda: self._save_form(quick), kind="primary").pack(side="right")
        if not quick:
            self._button(row, t("btn_close"), self._close_settings).pack(side="right", padx=sp(8))
        if self._notice and self._notice != "applying":
            color = "emerald" if self._notice == "saved_synced" else "amber"
            self._label(row, t(self._notice), 11, color=color, wraplength=sp(255), justify="left").pack(side="left")

    def _close_settings(self):
        self._settings_win.withdraw()  # at once, as destroying every tab takes a moment
        self._settings_win.destroy()
        self._settings_win = self._form = None

    def _open_rich_settings_dialog(self, *, active_tab="api"):
        self._tool_hover("settings", False)
        self._settings_tab = active_tab
        self._show_tip(None)  # the AI may open another tab while one is shown
        if self._settings_win is None:
            self._settings_win = self._window(self._t("settings_title"), 680, 500)
            self._settings_win.protocol("WM_DELETE_WINDOW", self._close_settings)
        self._close_drawer()
        self._start_form()
        self._draw_settings()
        self._settings_win.deiconify()
        self._settings_win.lift()

    def _draw_settings(self):
        win, sp, p, t = self._settings_win, self._sp, self.p, self._t
        style = (self._lang(), p["win_bg"])
        if getattr(win, "style_key", None) == style:
            for paint in win.nav_painters.values():
                paint()
            self._update_connection()
            self._show_tab()
            return
        win.style_key = style
        win.nav_painters = {}
        win.pages = {}
        if hasattr(win, "detail"):
            win.detail.pack_forget()  # hidden widgets are destroyed several times faster
        for child in win.winfo_children():
            child.destroy()
        win.title(t("settings_title"))
        win.configure(bg=p["win_bg"])
        sidebar = self.tk.Frame(win, width=sp(170), bg=p["sidebar_bg"])
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        self.tk.Frame(win, width=1, bg=p["border"]).pack(side="left", fill="y")
        brand = self._frame(sidebar)
        brand.pack(fill="x", padx=sp(16), pady=(sp(20), sp(22)))
        logo = self._label(brand)
        _set_image(logo, theme.load_brand_logo(sp(30)))
        logo.pack(side="left", padx=(0, sp(9)))
        self._label(brand, "MiniSkydive", 14, bold=True).pack(side="left")

        def choose(tab, nav):
            if tab != self._settings_tab:
                self._settings_tab = tab
                nav.focus_set()  # typing must not reach a field on the covered tab
                for paint in win.nav_painters.values():
                    paint()
                self._show_tab()

        def traverse(event, step):
            """Tk still counts covered tabs as visible, so skip their fields."""
            widget = getattr(event.widget, step)()
            page = win.pages[self._settings_tab]
            while str(widget).startswith(f"{win.detail}.") and not str(widget).startswith(f"{page}."):
                widget = getattr(widget, step)()
            win.tk.call("tk::TabToWindow", widget)
            return "break"

        win.bind("<<NextWindow>>", lambda e: traverse(e, "tk_focusNext"))
        win.bind("<<PrevWindow>>", lambda e: traverse(e, "tk_focusPrev"))
        win.bind("<MouseWheel>", lambda e: win.pages[self._settings_tab].wheel(e))

        for tab, glyph, badge in (("api", "key", "#0DAAC4"), ("general", "gear", "#81818A"),
                                  ("permissions", "lock", "#10B981"), ("shortcuts", "keyboard", "#85858E")):
            active = self._settings_tab == tab
            nav = self._frame(sidebar, height=sp(35), takefocus=True)
            nav.pack(fill="x", padx=sp(10), pady=sp(1))
            bg = self._label(nav)
            bg.place(relwidth=1, relheight=1)
            icon = self._label(nav)
            icon.place(x=sp(9), rely=.5, anchor="w")
            label = self._label(nav, t("tab_" + tab), 13, color="#FFFFFF" if active else "fg")
            label.place(x=sp(38), rely=.5, anchor="w")

            def paint(hover=False, tab_id=tab, text=label, backing=bg, small=icon, name=glyph, tint=badge):
                selected = tab_id == self._settings_tab
                color = p["blue"] if selected else p["hover"] if hover else p["sidebar_bg"]
                if getattr(backing, "fill", None) == color:
                    return
                backing.fill = color
                w, h = sp(170) - 2 * sp(10), sp(35)
                if selected or hover:
                    _set_image(backing, theme.rounded(w, h, h // 2, color, background=sidebar["bg"]))
                else:
                    _set_image(backing, Image.new("RGBA", (w, h), sidebar["bg"]))
                text.configure(bg=color, fg="#FFFFFF" if selected else p["fg"])
                _set_image(text, self._type(text["text"], 13, text["fg"], bold=selected))
                tile = theme.rounded(sp(21), sp(21), sp(6), tint, background=color)
                mark = theme.render_icon(name, sp(16), "#FFFFFF")
                tile.alpha_composite(mark, ((tile.width - mark.width) // 2, (tile.height - mark.height) // 2))
                _set_image(small, tile)

            win.nav_painters[tab] = paint
            paint()
            for widget in (nav, bg, icon, label):
                widget.configure(cursor="hand2")
                widget.bind("<Button-1>", lambda _e, k=tab, n=nav: choose(k, n))
            nav.bind("<Enter>", lambda _e, draw=paint: draw(True))
            nav.bind("<Leave>", lambda _e, draw=paint: draw())
            nav.bind("<Return>", lambda _e, k=tab, n=nav: choose(k, n))
        self._connection = self._frame(sidebar)
        self._connection.pack(side="bottom", fill="x", padx=sp(18), pady=sp(18))
        self._update_connection()

        win.detail = self._frame(win)
        win.detail.pack(fill="both", expand=True)
        self._show_tab()

    def _tab_state(self, tab):
        """What a tab shows that can change after it is drawn. A tab drawn from another state is stale."""
        f = self._form
        if tab == "api":
            # The fields follow their variables by themselves, apart from the hint in a blank one and the text boxes.
            return ([f[k].get() for k in ("url", "dialect", "effort", "web_search", "asr_mode", "wake_enabled", "wake_idle",
                                          "wake_standby", "mode", "own_screen", "task_manager", "echo_outputs",
                                          "agent_mode", "planner_profile", "fast_profile", "instructions", "common_instructions")],
                    self._open, [{**p, "token": ""} for p in self._profiles if p["id"] != self._open],
                    self._open_mode, [{**m} for m in self._modes if m["id"] != self._open_mode],
                    [bool(f[k].get()) for k in ("token", "asr_endpoint", "asr_api_key")],
                    dict(self._has_secret), self._token_saved(), self._asr_key_fits(), self._models,
                    self._probe_message(), self._notice, self._saving, self.voice_enrolled, self._made_modes, self._outputs)
        if tab == "general":
            return (self.theme_pref, self.ui_language_pref, f["device_target"].get(),
                    self.virtual_cursor_enabled, self.route_replies_to_captions, self.show_in_recordings, self.show_thoughts,
                    self.keep_requests_enabled, self.route_min_actions, self.route_max_mb, self.history_days,
                    self.read_controls, self.hide_secrets, self.confirm_actions, self.daily_limit_usd, self._price_unknown())
        return ()

    def _is_stale(self, tab):
        page = self._settings_win.pages.get(tab)
        return page is None or page.state != self._tab_state(tab)

    def _show_tab(self):
        """Creating and destroying widgets is slow on Windows, so keep every tab and only raise the chosen one."""
        win, tab = self._settings_win, self._settings_tab
        if self._is_stale(tab):
            self._build_tab(tab)
        for name, page in win.pages.items():
            if name == tab:
                page.place(relwidth=1, relheight=1, width=0, height=0)
            else:  # keep the size, or resizing the window would lay out every covered tab too
                page.place(relwidth=0, relheight=0, width=page.winfo_width(), height=page.winfo_height())
        win.update_idletasks()
        win.pages[tab].lift()
        self.root.after(200, self._prebuild_tab, win)

    def _build_tab(self, tab):
        """Lay the tab out below the current one, so that no half-drawn page is ever visible."""
        win = self._settings_win
        old, page = win.pages.get(tab), self._frame(win.detail)
        page.state = self._tab_state(tab)
        page.lower()
        page.place(width=win.detail.winfo_width(), height=win.detail.winfo_height())
        self._draw_detail(page, tab)
        win.update_idletasks()
        top = old.body.master.canvasy(0) if old else 0
        if tab == "api" and self._show_open:
            if self._open if self._show_open == "name" else self._open_mode:
                top = self._open_head.winfo_rooty() - page.body.winfo_rooty()
            self._show_open = ""
        if top:  # redrawn after a click further down: stay there
            canvas, height = page.body.master, page.body.winfo_reqheight()
            canvas.configure(scrollregion=(0, 0, canvas.winfo_width(), height))
            canvas.yview_moveto(top / height)
        win.pages[tab] = page
        if tab == self._settings_tab:
            page.lift()
        if old:
            old.place_forget()
            old.destroy()

    def _prebuild_tab(self, win):
        """Draw the other tabs one at a time while idle, so that their first click is quick too."""
        if self._settings_win is not win:
            return
        for tab in win.nav_painters:
            if tab != self._settings_tab and self._is_stale(tab):
                self._build_tab(tab)
                self.root.after(50, self._prebuild_tab, win)
                return

    def _draw_detail(self, detail, tab):
        sp, t = self._sp, self._t
        if tab == "api":
            self._form_footer(detail)
        body = self._scroll_body(detail)
        self._label(body, t("tab_" + tab), 19, bold=True).pack(anchor="w", pady=(sp(16), 0))
        if tab == "api":
            self._api_fields(body)
        elif tab == "general":
            self._general_fields(body)
        elif tab == "permissions":
            self._permissions(body)
        else:
            self._shortcuts(body)
        self._frame(body, height=sp(10)).pack()
        detail.body = body

    def _update_connection(self):
        status = self._connection
        for child in status.winfo_children():
            child.destroy()
        self._label(status, "●", 10, color="emerald" if self._reachable else "amber").pack(side="left")
        self._label(status, self._t("runtime_connected" if self._reachable else "runtime_offline"),
                    12, color="secondary").pack(side="left", padx=self._sp(7))

    def _general_fields(self, body):
        sp, t = self._sp, self._t
        group = self._group(body, "grp_lang_theme")
        languages = {"auto": t("opt_auto"), "en": "English", "ko": "한국어", "zh-CN": "简体中文"}
        self._combo(self._row(group, "lbl_ui_lang", 43), list(languages.values()),
                    current=languages.get(self.ui_language_pref, languages["auto"]),
                    on_pick=lambda i: self.set_ui_language(list(languages)[i]))

        self._segmented(self._row(group, "lbl_theme", 43),
                        [("auto", t("opt_auto")), ("light", t("opt_light")), ("dark", t("opt_dark")),
                         ("glass", t("opt_glass"))],
                        self.theme_pref, self.set_theme)
        group = self._group(body, "grp_target")

        def target(value):
            self._form["device_target"].set(value)
            self._save_settings_fn({"device_target": value})
            self._post_config({}, value)
            self._draw_settings()

        self._segmented(self._row(group, "lbl_target", 43),
                        [("windows", t("opt_windows")), ("android", t("opt_android"))],
                        self._form["device_target"].get(), target)
        row = self._row(group, height=46)
        self._button(row, t("btn_web_mirror"), lambda: webbrowser.open(self._http_base() + "/console")).pack(side="right")
        self._label(row, self.ws_url.split("?")[0], 12, color="secondary", mono=True, anchor="w",
                    width=1).pack(side="left", fill="x", expand=True, padx=(0, sp(6)))
        group = self._group(body, "grp_behavior")
        self._switch(self._row(group, "sw_cursor", 42), "virtual_cursor_enabled")
        self._switch(self._row(group, "sw_read_controls", 42, t("desc_read_controls")), "read_controls")
        self._switch(self._row(group, "sw_caption", 42), "route_replies_to_captions")
        self._switch(self._row(group, "sw_thoughts", 42), "show_thoughts")
        self._switch(self._row(group, "sw_recordings", 42), "show_in_recordings")
        self._switch(self._row(group, "sw_keep_requests", 42, t("desc_keep_requests")), "keep_requests_enabled")

        def choose(key, kind=int):
            def apply(value):
                setattr(self, key, kind(value))
                self._save_settings_fn({key: kind(value)})
                self._post_config({key: kind(value)})
                self._draw_settings()
            return apply

        group = self._group(body, "grp_safety")
        for key in _PROTECTIONS:
            self._switch(self._row(group, "sw_" + key, 42, t("desc_" + key)), key)
        limits = sorted({1, 5, 10, 20, self.daily_limit_usd} - {0})
        self._segmented(self._row(group, "lbl_daily_limit_usd", 43, t("desc_daily_limit_usd")),
                        [("0", t("opt_no_limit")), *((f"{n:g}", f"${n:g}") for n in limits)], f"{self.daily_limit_usd:g}",
                        choose("daily_limit_usd", float))
        if self.daily_limit_usd and self._price_unknown():
            self._warning(group, "warn_price_unknown")

        def keep_for(value):
            from tkinter import messagebox
            if not self._deletes_more(int(value)) or messagebox.askokcancel(
                    t("grp_history"), t("confirm_history_days", n=value), parent=self._settings_win):
                choose("history_days")(value)

        group = self._group(body, "grp_history", t("desc_history"))
        # From the longest to the shortest, so that the arrow keys pass no shorter time on the way to the wanted one
        days = sorted({90, 30, 7, self.history_days} - {0}, reverse=True)
        self._segmented(self._row(group, "lbl_history_days", 43),
                        [("0", t("opt_forever")), *((str(n), t("opt_days", n=n)) for n in days)], str(self.history_days), keep_for)
        group = self._group(body, "grp_routes", t("desc_routes"))
        for key, opt, choices in (("route_min_actions", "opt_times", (1, 2, 3, 5)), ("route_max_mb", "opt_mb", (1, 5, 10, 20))):
            current = getattr(self, key)
            self._segmented(self._row(group, "lbl_" + key, 43),
                            [(str(n), t(opt, n=n)) for n in sorted({*choices, current})], str(current), choose(key))
        group = self._group(body, "grp_backup")
        row = self._row(group, "lbl_export", 46)
        self._button(row, t("btn_export"), self._export_settings).pack(side="right")
        warning = self._label(group, t("desc_export_keys"), 12, color="amber", wraplength=sp(420), justify="left")

        def include(checked):
            self._export_keys = checked
            if checked:
                warning.pack(anchor="w", pady=(0, sp(7)), after=row)
            else:
                warning.pack_forget()

        self._checkbox(row, t("chk_export_keys"), self._export_keys, include).pack(side="right", padx=sp(12))
        self._button(self._row(group, "lbl_import", 46), t("btn_import"), self._import_settings).pack(side="right")
        include(self._export_keys)

    def _deletes_more(self, days):
        """Whether history that is kept so far would be deleted for good."""
        return days > 0 and not 0 < self.history_days <= days

    def _turns_off(self, settings):
        """What protects the user now and would no longer."""
        return [key for key in _PROTECTIONS if getattr(self, key) and settings.get(key) is False]

    def _permissions(self, body):
        sp, t = self._sp, self._t
        group = self._group(body, "perm_group")
        elevated = sys.platform == "win32" and is_windows_admin_or_high_integrity()
        mic = self._row(group, "perm_mic", 46, t("perm_mic_desc"))
        self._button(mic, t("btn_open_privacy"), lambda: webbrowser.open("ms-settings:privacy-microphone")).pack(side="right")
        admin = self._row(group, "perm_uipi", 46, t("perm_uipi_elev" if elevated else "perm_uipi_std"))

        def restart():
            if relaunch_windows_as_admin():
                self._quit_app()
            else:
                notice.configure(text=t("uac_failed"))

        def refresh():
            self._build_tab("permissions")
            self._show_tab()

        if elevated:
            self._label(admin, t("st_elevated"), 12, color="emerald").pack(side="right")
        elif sys.platform == "win32":
            self._button(admin, t("btn_restart_admin"), restart).pack(side="right")
        self._button(body, t("btn_refresh"), refresh).pack(anchor="e", pady=sp(12))
        notice = self._label(body, "", 12, color="amber")
        notice.pack(anchor="w")

    def _shortcuts(self, body):
        sp, t, p = self._sp, self._t, self.p
        for title, keys in (("hk_group_bar", [("Enter", "hk_send"), ("Ctrl + Space", "hk_voice"), ("Ctrl + ,", "tip_settings")]),
                            ("hk_group_global", [("Esc", "hk_esc"), ("Esc × 2", "hk_esc2")])):
            group = self._group(body, title)
            for shortcut, key in keys:
                row = self._row(group, key, 49)
                keycap = self._label(row, shortcut, 12, mono=True, compound="center")
                _set_image(keycap, theme.rounded(keycap.winfo_reqwidth() + sp(18), sp(25), sp(6),
                                                 p["field"], edge=p["border"], background=row["bg"]))
                keycap.pack(side="right")
