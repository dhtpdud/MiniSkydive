"""MiniSkydive Native Windows 10/11 Floating Companion & Click-Through Ink Overlay.

Zero Electron / zero heavy Qt dependency — runs directly on standard Python (`tkinter` + Win32 `ctypes` + `websockets` + `sounddevice`):
  - Full-screen click-through topmost overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST`)
    for on-screen ink (`pen`, `marker`, `label`, `caption`, `clear`) with automatic smooth expiry
  - Draggable bottom-center adaptive floating bar (`Listening` / `Working` / `Paused`, Live Mic, Text bar, `Stop`)
  - Full `/v1/session` protocol client: 24 kHz live microphone streaming, change-gated screen streaming,
    on-demand `media.frame.request` (`fresh_frame`), and Win32 `SendInput` command execution
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import ctypes
import functools
import io
import json
import math
import os
import queue
import re
import struct
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.windows_executor import (
    WindowsExecutor,
    capture_windows_screen,
    enable_windows_dpi_awareness,
    get_windows_monitors,
    get_windows_primary_bounds,
    get_windows_virtual_bounds,
    is_windows_admin_or_high_integrity,
    mark_overlay_window,
    recent_synthetic_esc,
    relaunch_windows_as_admin,
    show_overlays_to_recorders,
    windows_monitor_at,
)
from skydive_agent.api.skydive_session import resample_pcm16
from skydive_agent.dpapi import dpapi as _dpapi
from skydive_agent.types import ScreenFrame

if __package__:
    from . import ui_ink, ui_text
    from .echo_cancel import DEFAULT_OUTPUT, RATE as ECHO_FREE_RATE, EchoCancelledMic
    from .played_sound import PlayedSound
    from .ui_components import RichWindowsUIMixin, brain_modes, first_modes
    from .ui_glass import motion_enabled
    from .ui_i18n import STRINGS, agent_window_texts, limit_texts, resolve_language, tr
    from .ui_theme import is_rich_tk
else:
    _WIN_DIR = str(Path(__file__).resolve().parent)
    if _WIN_DIR not in sys.path:
        sys.path.insert(0, _WIN_DIR)
    import ui_ink
    import ui_text
    from echo_cancel import DEFAULT_OUTPUT, RATE as ECHO_FREE_RATE, EchoCancelledMic
    from played_sound import PlayedSound
    from ui_components import RichWindowsUIMixin, brain_modes, first_modes
    from ui_glass import motion_enabled
    from ui_i18n import STRINGS, agent_window_texts, limit_texts, resolve_language, tr
    from ui_theme import is_rich_tk

MEDIA_HEADER = struct.Struct(">BdI")
# Sent to the brain only once chosen here, so that `config.toml` holds until then, and read back
_BRAIN_KEEPS = ("route_min_actions", "route_max_mb", "history_days",
                "read_controls", "hide_secrets", "confirm_actions", "daily_limit_usd")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# The user hears of a backend that hangs within 10 s, and never of one that stands still for less than 8 s
_ASK_EVERY_S, _ANSWER_WITHIN_S = 2.0, 3.0
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def _clean_ascii_field(raw: str) -> str:
    s = _UNICODE_DASH_RE.sub("-", raw or "").replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def _detect_dpi_scale(root: Any) -> float:
    """Detect active Windows monitor DPI scale factor (e.g. 1.0, 1.25, 1.5, 1.75, 2.0)."""
    try:
        fpix = getattr(root, "winfo_fpixels", None)
        if callable(fpix):
            dpi = float(fpix("1i"))
            if dpi > 40.0:
                return max(1.0, min(3.0, dpi / 96.0))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            get_dpi = getattr(ctypes.windll.user32, "GetDpiForSystem", None)  # type: ignore[attr-defined]
            if callable(get_dpi):
                dpi = float(get_dpi())
                if dpi > 40.0:
                    return max(1.0, min(3.0, dpi / 96.0))
        except Exception:
            pass
    return 1.0


def _ensure_loopback_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _win_settings_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MiniSkydive"
    else:
        base = Path.home() / ".config" / "miniskydive"
    return base / "settings.json"


# Written to disk only inside the encrypted "secrets" field.
_SECRET_FIELDS = ("token", "asr_api_key", "api_keys")


def _load_saved_win_settings() -> dict[str, Any]:
    p = _win_settings_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if sys.platform == "win32" and "secrets" in data:
                    try:
                        stored = json.loads(_dpapi(base64.b64decode(data["secrets"]), protect=False))
                        # A key in plain text was written later, by an older version that cannot see the stored ones.
                        if "api_keys" in stored and "api_keys" in data:
                            data["api_keys"] = stored["api_keys"] | data["api_keys"]
                        data = stored | data
                        del data["secrets"]
                    except Exception as exc:  # "secrets" stays, so saving something else does not erase it
                        print(f"[WIN-SETTINGS] This Windows account cannot read the saved keys, enter them again: {exc}", flush=True)
                return data
    except Exception:
        pass
    return {}


def _save_win_settings(data: dict[str, Any]) -> None:
    p = _win_settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_saved_win_settings()
        existing.update({k: v for k, v in data.items() if v is not None})
        if sys.platform == "win32":
            secrets = {k: existing.pop(k) for k in _SECRET_FIELDS if k in existing}
            if secrets:
                existing["secrets"] = base64.b64encode(_dpapi(json.dumps(secrets).encode(), protect=True)).decode()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)  # a crash while writing must not lose the keys
    except Exception as exc:
        print(f"[WIN-SETTINGS] Persist warning: {exc}", flush=True)


def _compute_masked_screen_diff(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    """Compute screen-change ratio while masking out the bottom taskbar & floating bar zone."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 1.0
    h, w = gray.shape
    mask = np.ones((h, w), dtype=bool)
    # Mask bottom taskbar strip (bottom ~8%) and bottom-center MiniSkydive floating bar zone
    taskbar_y = max(1, int(h * 0.92))
    bar_y = max(1, int(h * 0.76))
    bar_x0 = int(w * 0.20)
    bar_x1 = int(w * 0.80)
    mask[taskbar_y:, :] = False
    mask[bar_y:, bar_x0:bar_x1] = False
    changed = (np.abs(gray - prev_gray) >= 14) & mask
    valid = int(np.sum(mask))
    return float(np.sum(changed)) / float(max(1, valid))

INK_PALETTE: dict[str, str] = {
    "coral": "#FF685C",
    "amber": "#FFB547",
    "gold": "#F5C451",
    "sky": "#38BDF8",
    "cyan": "#22D3EE",
    "mint": "#34D399",
    "emerald": "#10B981",
    "green": "#22C55E",
    "rose": "#F472B6",
    "pink": "#EC4899",
    "red": "#EF4444",
    "violet": "#A78BFA",
    "purple": "#9333EA",
    "blue": "#3B82F6",
    "orange": "#FB923C",
    "yellow": "#FACC15",
    "white": "#F8FAFC",
    "ink": "#162235",
    "black": "#111827",
    "gray": "#94A3B8",
    "grey": "#94A3B8",
    "brown": "#92400E",
    "peach": "#FFCBA4",
    "cream": "#FFF5DC",
}

TRANSPARENT_KEY = "#010203"


def _resolve_hex_color(name: str | None, default: str = "#FF685C") -> str:
    if not name:
        return default
    s = name.strip()
    if s.startswith("#") and len(s) == 7:
        return s
    if s.lower() in INK_PALETTE:
        return INK_PALETTE[s.lower()]
    try:
        return "#%02X%02X%02X" % ImageColor.getrgb(s)[:3]  # navy, teal, crimson...
    except ValueError:
        return default


def _make_win32_click_through(hwnd: int) -> None:
    """Apply `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` + colorkey + exclusion from the agent's screenshots."""
    if sys.platform != "win32" or not hwnd:
        return
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    LWA_COLORKEY = 0x00000001
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongW(
        hwnd,
        GWL_EXSTYLE,
        style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
    )
    # Reinforce BGR colorkey for TRANSPARENT_KEY="#010203" -> 0x00030201
    if hasattr(user32, "SetLayeredWindowAttributes"):
        try:
            user32.SetLayeredWindowAttributes(hwnd, 0x00030201, 255, LWA_COLORKEY)
        except Exception:
            pass
    # The VLM never sees its own ink, captions and cursor badge
    mark_overlay_window(hwnd)


class _XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


def _collect_x11_window_chain(x11: Any, dpy: int, win_id: int) -> list[int]:
    x11.XQueryTree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XQueryTree.restype = ctypes.c_int
    x11.XFree.argtypes = [ctypes.c_void_p]
    chain = [int(win_id)]
    cur = int(win_id)
    for _ in range(6):
        root_w = ctypes.c_ulong(0)
        parent_w = ctypes.c_ulong(0)
        children_p = ctypes.POINTER(ctypes.c_ulong)()
        nchildren = ctypes.c_uint(0)
        if not x11.XQueryTree(dpy, cur, ctypes.byref(root_w), ctypes.byref(parent_w), ctypes.byref(children_p), ctypes.byref(nchildren)):
            break
        if children_p:
            x11.XFree(children_p)
        pw = int(parent_w.value)
        rw = int(root_w.value)
        if not pw or pw == rw or pw in chain:
            break
        chain.append(pw)
        cur = pw
    return chain


_X11_ERR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_NOOP_X11_ERR_HANDLER = _X11_ERR_HANDLER_TYPE(lambda _dpy, _ev: 0)


def _sync_x11_overlay_shape(win_id: int, bboxes: list[tuple[int, int, int, int]]) -> None:
    """On X11 desktop simulations (Xvfb / WSLg), cut out `TRANSPARENT_KEY` and make input click-through via XShape."""
    if sys.platform == "win32" or not win_id:
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        xext = ctypes.cdll.LoadLibrary("libXext.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        xext.XShapeCombineRectangles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_XRectangle),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
        x11.XSetErrorHandler.restype = ctypes.c_void_p
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        prev_h = x11.XSetErrorHandler(ctypes.cast(_NOOP_X11_ERR_HANDLER, ctypes.c_void_p))
        try:
            targets = _collect_x11_window_chain(x11, dpy, int(win_id))
            rects: list[_XRectangle] = []
            for x0, y0, x1, y1 in bboxes:
                rx = max(0, int(x0) - 3)
                ry = max(0, int(y0) - 3)
                rw = max(1, int(x1 - x0) + 6)
                rh = max(1, int(y1 - y0) + 6)
                rects.append(_XRectangle(rx, ry, rw, rh))
            arr = (_XRectangle * len(rects))(*rects) if rects else None
            for target_xid in targets:
                # ShapeInput (2) = empty -> 100% click-through on X11 (matches Win32 WS_EX_TRANSPARENT)
                xext.XShapeCombineRectangles(dpy, target_xid, 2, 0, 0, None, 0, 0, 0)
                # ShapeBounding (0) = union of active canvas item bounding boxes
                if arr is not None:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, arr, len(rects), 0, 0)
                else:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, None, 0, 0, 0)
            x11.XSync(dpy, 0)
        finally:
            x11.XSetErrorHandler(prev_h)
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


class _FramePublisher:
    """Assign frame IDs at publication, not across asynchronous capture."""

    def __init__(self, ws: Any, t0: float) -> None:
        self._ws = ws
        self._t0 = t0
        self._seq = 0
        self._lock = asyncio.Lock()
        self.latest: ScreenFrame | None = None

    async def publish(self, frame: ScreenFrame, event_type: str, **data: Any) -> None:
        # Both the video loop and the on-demand response use this path.
        # Keep the JPEG and its reference paired while websocket.send yields.
        async with self._lock:
            if frame.bounds != (self.latest and self.latest.bounds):  # before the picture, which is nothing but a JPEG
                await self._ws.send(json.dumps({"type": "media.monitor", "data": {"bounds": frame.bounds}}))
            self._seq += 1
            frame = replace(frame, seq=self._seq)
            await self._ws.send(
                MEDIA_HEADER.pack(1, time.monotonic() - self._t0, frame.seq) + frame.jpeg_bytes
            )
            self.latest = frame
            await self._ws.send(json.dumps({"type": event_type, "data": {**data, "seq": frame.seq}}))


def _keep_newest(sounds: asyncio.Queue[bytes], sound: bytes) -> None:
    """Add what was heard, in place of the oldest if nobody has taken any for a while: the backend may be busy."""
    if sounds.full():
        sounds.get_nowait()
    sounds.put_nowait(sound)


def _session_task_id(payload: dict[str, Any]) -> str | None:
    """The brain numbers tasks from 1 in every session, so key the local history by session too."""
    tid = payload.get("task_id")
    if tid in (None, ""):
        return None
    session = payload.get("session")
    return f"{session}/{tid}" if session else str(tid)


class MiniSkydiveWindowsClient(RichWindowsUIMixin):
    # The overlay covers all monitors. One to the left of or above the primary has negative positions, so this is where the
    # top left corner of the overlay is on the desktop.
    screen_x = screen_y = 0
    _area = (0, 0, 0, 0)  # the monitor with the floating bar, without its taskbar: left, top, right, bottom
    _silent = False  # the backend does not answer

    def __init__(
        self,
        ws_url: str,
        *,
        max_edge: int = 1280,
        tk_module: Any = None,
        owns_backend: bool = False,
        virtual_cursor: bool = True,
    ) -> None:
        enable_windows_dpi_awareness()
        if tk_module is None:
            import tkinter as tk_mod

            self.tk = tk_mod
        else:
            self.tk = tk_module
        self._rich_ui = is_rich_tk(self.tk)
        self._save_settings_fn = _save_win_settings
        self._load_settings_fn = _load_saved_win_settings
        self._clean_ascii_fn = _clean_ascii_field
        self._opener_ref = _NO_PROXY_OPENER
        self._set_click_through = _make_win32_click_through
        self.ws_url = ws_url
        self.max_edge = max_edge
        self.jpeg_quality = 58
        self.owns_backend = bool(owns_backend)
        saved_init = _load_saved_win_settings()
        self.virtual_cursor_enabled = bool(saved_init.get("virtual_cursor", virtual_cursor))
        self.ui_language_pref = str(saved_init.get("ui_language") or "auto")
        self.theme_pref = str(saved_init.get("theme") or "auto")
        self.route_replies_to_captions = bool(saved_init.get("route_replies_to_captions", True))
        self.show_in_recordings = bool(saved_init.get("show_in_recordings", True))
        self.show_thoughts = bool(saved_init.get("show_thoughts", True))
        # True while the caption shows only a thought or an action (or, in the plain UI, what was heard)
        self._caption_yields = False
        self._thought_until = 0.0  # actions follow at once, so a thought keeps its place long enough to be read
        if not self.show_in_recordings and sys.platform == "win32":
            show_overlays_to_recorders(False)
        self.keep_requests_enabled = bool(saved_init.get("keep_requests", False))
        self.route_min_actions = saved_init.get("route_min_actions", 3)
        self.route_max_mb = saved_init.get("route_max_mb", 10)
        self.history_days = saved_init.get("history_days", 0)
        for key in ("read_controls", "hide_secrets", "confirm_actions", "daily_limit_usd"):
            setattr(self, key, saved_init.get(key, getattr(self, key)))
        self.echo_outputs = str(saved_init.get("echo_outputs", DEFAULT_OUTPUT))  # comma-separated ids
        self.tasks_history: list[dict[str, Any]] = []
        self.helpers: list[dict[str, Any]] = []  # the jobs that the AI has handed to sub-agents
        self._reply_expiry: float = 0.0
        self.session_id: str = ""
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.out_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self.net_loop: asyncio.AbstractEventLoop | None = None
        self._live_state_event: asyncio.Event | None = None
        self.stop_flag = threading.Event()

        self.live_on = True
        self.task_active = False
        self.status_label = "Connecting"
        self.executor = WindowsExecutor(coord_space="pixel")

        self._monitors = get_windows_monitors()
        self.screen_x, self.screen_y, self.screen_w, self.screen_h = get_windows_virtual_bounds()
        self.root = self.tk.Tk()
        self.root.title("MiniSkydive")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#111622")
        self.dpi_scale = _detect_dpi_scale(self.root)

        self._drag_origin = (0, 0)
        if self._rich_ui:
            self._build_rich_floating_bar()
        else:
            self._build_floating_bar()
            self._layout_floating_bar()
        self._build_overlay_window()

        self._ink_items: list[tuple[list[int], float]] = []
        self._ink_layers: list[ui_text.TextLayer] = []
        self._text_layers: list[tuple[ui_text.TextLayer, tuple[int, int, int, int]]] = []
        self._caption_expiry: float = 0.0
        self._caption_ids: list[int] = []
        self._cursor_item_ids: list[int] = []
        self._cursor_pos: tuple[float, float] = (self.screen_w * 0.5, self.screen_h * 0.5)
        self._cursor_target: tuple[float, float] = self._cursor_pos
        self._cursor_verb: str = "move"
        self._cursor_expiry: float = 0.0

    def _sp(self, px: float) -> int:
        return max(1, int(round(px * self.dpi_scale)))

    def _layout_floating_bar(self) -> None:
        self.root.update_idletasks()
        req_w = int(getattr(self.bar_frame, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(self.bar_frame, "winfo_reqheight", lambda: 0)() or 0)
        _, _, width, height = get_windows_primary_bounds()
        max_w = max(360, width - self._sp(32))
        bar_w = min(max_w, max(self._sp(660), req_w + self._sp(180)))
        bar_h = max(self._sp(54), req_h + self._sp(8))
        bx = max(16, (width - bar_w) // 2)
        by = max(32, height - bar_h - self._sp(64))
        self.root.geometry(f"{bar_w}x{bar_h}+{bx}+{by}")

    def _build_floating_bar(self) -> None:
        tk = self.tk
        sp = self._sp
        bar = tk.Frame(self.root, bg="#111622", highlightthickness=1, highlightbackground="#2A3548")
        bar.pack(fill="both", expand=True)
        bar.bind("<ButtonPress-1>", self._on_drag_start)
        bar.bind("<B1-Motion>", self._on_drag_move)
        self.bar_frame = bar

        self.dot_lbl = tk.Label(bar, text="●", fg="#34D399", bg="#111622", font=("Segoe UI", 12, "bold"))
        self.dot_lbl.pack(side="left", padx=(sp(12), sp(4)))
        self.dot_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.dot_lbl.bind("<B1-Motion>", self._on_drag_move)

        self.state_lbl = tk.Label(bar, text="LISTENING", fg="#E2E8F0", bg="#111622", font=("Segoe UI", 9, "bold"), width=11, anchor="w")
        self.state_lbl.pack(side="left", padx=(0, sp(6)))
        self.state_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.state_lbl.bind("<B1-Motion>", self._on_drag_move)

        # Pack right-side controls outside-in so left-to-right visual order is:
        #   [● LISTENING] [entry] [■ Stop] [🎙 Mic ON] [⚙] [✕]
        self.clear_btn = tk.Button(
            bar,
            text="✕",
            command=self._quit_app,
            bg="#1E293B",
            fg="#FDA4AF",
            activebackground="#334155",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(8),
        )
        self.clear_btn.pack(side="right", padx=(sp(4), sp(12)), pady=sp(9))

        self.settings_btn = tk.Button(
            bar,
            text="⚙",
            command=self._open_settings_dialog,
            bg="#1E293B",
            fg="#E2E8F0",
            activebackground="#334155",
            relief="flat",
            font=("Segoe UI", 10),
            padx=sp(8),
        )
        self.settings_btn.pack(side="right", padx=(sp(4), sp(2)), pady=sp(9))

        self.mic_btn = tk.Button(
            bar,
            text="🎙 Mic ON",
            command=self._toggle_mic,
            bg="#1D4ED8",
            fg="#FFFFFF",
            activebackground="#2563EB",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(9),
        )
        self.mic_btn.pack(side="right", padx=(sp(6), sp(2)), pady=sp(9))

        self.stop_btn = tk.Button(
            bar,
            text="■ Stop",
            command=self._on_stop_clicked,
            bg="#EF4444",
            fg="#FFFFFF",
            activebackground="#DC2626",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(8),
        )

        self.entry = tk.Entry(
            bar,
            bg="#1B2335",
            fg="#F8FAFC",
            insertbackground="#38BDF8",
            relief="flat",
            font=("Segoe UI", 10),
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=sp(6), pady=sp(10), ipady=sp(4))
        self.entry.insert(0, "")
        self.entry.bind("<Return>", self._on_submit_text)
        self.entry.bind("<Escape>", self._on_escape)

    def _refresh_overlay_platform_mask(self) -> None:
        ov = getattr(self, "overlay_win", None)
        if ov is None:
            return
        if sys.platform == "win32":
            hwnd = ctypes.windll.user32.GetParent(ov.winfo_id()) or ov.winfo_id()  # type: ignore[attr-defined]
            _make_win32_click_through(hwnd)
        elif ov.winfo_id():
            find_all = getattr(self.canvas, "find_all", None)
            bboxes: list[tuple[int, int, int, int]] = []
            if callable(find_all):
                for cid in find_all():
                    bb = self.canvas.bbox(cid)
                    if bb and len(bb) == 4:
                        bboxes.append((int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])))
            _sync_x11_overlay_shape(int(ov.winfo_id()), bboxes)

    def _build_overlay_window(self) -> None:
        tk = self.tk
        ov = tk.Toplevel(self.root)
        ov.overrideredirect(True)
        ov.attributes("-topmost", True)
        ov.geometry(f"{self.screen_w}x{self.screen_h}+{self.screen_x}+{self.screen_y}")
        ov.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            ov.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        self.canvas = tk.Canvas(ov, width=self.screen_w, height=self.screen_h, bg=TRANSPARENT_KEY, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        ov.update_idletasks()
        self.overlay_win = ov
        self._refresh_overlay_platform_mask()
        if callable(getattr(self.root, "after", None)):
            self.root.after(80, self._refresh_overlay_platform_mask)

    def _bar_monitor(self) -> tuple[int, int, int, int]:
        """The monitor that the agent sees, unless it asks for another one."""
        return windows_monitor_at(*self._area[:2]).bounds

    def _on_overlay(self, data: dict[str, Any]) -> tuple[int, int, int, int]:
        """Where the monitor that a position was read from is on the overlay: left, top, width, height."""
        x, y, w, h = data.get("bounds") or (self.screen_x, self.screen_y, self.screen_w, self.screen_h)
        return x - self.screen_x, y - self.screen_y, w, h

    def _watch_monitors(self) -> None:
        """Keep up with monitors that are plugged in, unplugged, moved or set to another resolution."""
        try:
            monitors = get_windows_monitors()
            if monitors != self._monitors:
                self._monitors = monitors
                self.screen_x, self.screen_y, self.screen_w, self.screen_h = get_windows_virtual_bounds()
                self.canvas.configure(width=self.screen_w, height=self.screen_h)
                self.overlay_win.geometry(f"{self.screen_w}x{self.screen_h}+{self.screen_x}+{self.screen_y}")
                if self._rich_ui and not self._dragging:
                    self._area = self._work_area(*self._bar_xy)
                    self._settle_bar()
        finally:
            if not self.stop_flag.is_set():
                self.root.after(1000, self._watch_monitors)

    def _on_drag_start(self, event: Any) -> None:
        self._dragging = False
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag_move(self, event: Any) -> None:
        if getattr(self, "_rich_ui", False):
            self._rich_on_drag_move(event)
            return
        nx = event.x_root - self._drag_origin[0]
        ny = event.y_root - self._drag_origin[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _post_net(self, kind: str, payload: Any) -> bool:
        loop, out_queue = self.net_loop, self.out_queue
        if loop is None or out_queue is None or loop.is_closed():
            return False
        try:
            # Bind to this connection's queue, never to a future connection.
            loop.call_soon_threadsafe(out_queue.put_nowait, (kind, payload))
        except RuntimeError:
            return False
        return True

    def _on_submit_text(self, _event: Any = None) -> None:
        txt = self.entry.get().strip()
        if not txt:
            return
        if self._post_net("json", {"type": "input.text.append", "data": {"text": txt}}):
            self.entry.delete(0, "end")
        else:
            self._show_caption("Not sent: backend disconnected. Retry after reconnecting.")

    def _on_escape(self, _event: Any = None) -> None:
        if not recent_synthetic_esc():  # the model's own `press esc` lands here while the bar has the focus
            self._on_stop_clicked()

    def _on_stop_clicked(self) -> None:
        self._post_net("json", {"type": "computer.input.nack", "data": {"scope": "user"}})
        self.executor.let_go()  # After the message, or the brain would send the next key first
        self.clear_ink(keep_pinned=True)
        self._clear_caption()

    def _wake_live_event(self) -> None:
        ev = self._live_state_event
        loop = self.net_loop
        if ev is not None and loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(ev.set)
            except Exception:
                pass

    def _apply_status_badge(self, lbl: str, label: str | None = None) -> None:
        self.status_label = lbl
        low = (label or lbl).lower()
        is_work = low in ("working", "action", "thinking", "planning", "checking", "search", "tool")
        if getattr(self, "_rich_ui", False):
            # Backend phases such as "Opening" still belong to a running task.
            self._backend_working = is_work
            online = low not in ("offline", "connecting", "reconnecting")
            if online != self._reachable:
                self._reachable = online
                if self._settings_win:
                    self._update_connection()
            self._redraw_rich_bar()
            return
        self.state_lbl.configure(text=lbl.upper()[:12])
        if is_work:
            dot_col = "#38BDF8"
        elif low in ("offline", "reconnecting"):
            dot_col = "#EF4444"
        elif low in ("paused", "idle"):
            dot_col = "#94A3B8"
        else:
            dot_col = "#34D399"
        self.dot_lbl.configure(fg=dot_col)
        if is_work and not self.task_active:
            self.task_active = True
            self.stop_btn.pack(side="right", before=self.entry, padx=(self._sp(4), self._sp(2)), pady=self._sp(9))
        elif not is_work and self.task_active:
            self.task_active = False
            self.stop_btn.pack_forget()

    def _show_silence(self, silent: bool) -> None:
        self._silent = silent
        print(f"[WIN-NET] The backend {'does not answer' if silent else 'answers again'}", flush=True)
        if not self._rich_ui:  # nobody sees this bar
            return
        if silent:
            self._show_reply_card(self._t("msg_silent"), is_warning=True)
            self._reply_expiry = math.inf  # the user may only look later
        elif self._reply_win and self._reply_expiry == math.inf:  # or they might still quit, and lose a task
            self._clear_reply()
        self._reachable = not silent and self.out_queue is not None
        if self._settings_win:
            self._update_connection()
        self._redraw_rich_bar()

    def _apply_live_state(self, on: bool, *, status_hint: str | None = None) -> None:
        self.live_on = bool(on)
        if getattr(self, "_rich_ui", False):
            if status_hint and not self.task_active:
                self.status_label = status_hint
            self._redraw_rich_bar()
            self._wake_live_event()
            return
        self.mic_btn.configure(
            text="🎙 Mic ON" if self.live_on else "🔇 Mic OFF",
            bg="#1D4ED8" if self.live_on else "#334155",
        )
        if status_hint and not self.task_active:
            self._apply_status_badge(status_hint)
        self._wake_live_event()

    def _toggle_mic(self) -> None:
        new_on = not self.live_on
        self._apply_live_state(new_on, status_hint="Listening" if new_on else "Paused")
        self._post_net("json", {"type": "live.start" if new_on else "live.stop", "data": {}})

    def _request_owned_backend_shutdown(self) -> bool:
        if not self.owns_backend:
            return False
        http_base = self._http_base()
        body = json.dumps({"exclude_session": self.session_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{http_base}/v1/shutdown",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=1.2) as resp:
                resp.read()  # as in `_watch_backend`
                return int(getattr(resp, "status", 200)) == 200
        except Exception as exc:
            print(f"[WIN-QUIT] Backend shutdown notice: {exc}", flush=True)
            return False

    def _quit_app(self) -> None:
        self.stop_flag.set()
        self._wake_live_event()
        self._request_owned_backend_shutdown()
        self._clear_layers()
        self.root.destroy()

    def _http_base(self) -> str:
        base = self.ws_url.replace("wss://", "https://").replace("ws://", "http://")
        return base.split("/v1/")[0].rstrip("/")

    def _push_settings_to_backend(self, payload: dict[str, Any], device_target: str) -> tuple[bool, str]:
        http_base = self._http_base()
        try:
            req1 = urllib.request.Request(
                f"{http_base}/v1/config",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            req2 = urllib.request.Request(
                f"{http_base}/v1/device",
                data=json.dumps({"device_target": device_target}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
            return True, ""
        except Exception as exc:
            err_msg = f"Saved locally, but local runtime is offline ({http_base}): {exc}"
            print(f"[WIN-SETTINGS] {err_msg}", flush=True)
            self.ui_queue.put(("status", "Offline"))
            self.ui_queue.put(("say", f"Saved locally — local runtime is offline ({http_base}). Please relaunch MiniSkydive."))
            return False, err_msg

    def _open_settings_dialog(self) -> None:
        if getattr(self, "_rich_ui", False):
            self._open_rich_settings_dialog(active_tab="api")
            return
        tk = self.tk
        http_base = self._http_base()
        cfg_data: dict[str, Any] = {}
        dev_data: dict[str, Any] = {}
        backend_reachable = False
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg_data = json.loads(r.read())
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/device", timeout=2.0) as r:
                dev_data = json.loads(r.read())
            backend_reachable = True
        except Exception:
            saved_fallback = _load_saved_win_settings()
            cfg_data = {
                "url": saved_fallback.get("url", ""),
                "model": saved_fallback.get("model", ""),
                "llm": {"dialect": saved_fallback.get("dialect", "deepseek")},
                "asr": {"mode": saved_fallback.get("asr_mode", "local")},
            }
            dev_data = {"configured_target": saved_fallback.get("device_target", "windows")}

        sp = self._sp
        win = tk.Toplevel(self.root)
        win.title("MiniSkydive Settings")
        win.configure(bg="#111622")
        win.attributes("-topmost", True)
        if callable(getattr(win, "resizable", None)):
            win.resizable(True, True)

        def add_field(label_txt: str, initial: str, *, secret: bool = False) -> Any:
            tk.Label(win, text=label_txt, fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
            ent = tk.Entry(win, bg="#1B2335", fg="#F8FAFC", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10), show="•" if secret else "")
            ent.pack(fill="x", padx=sp(18), ipady=sp(4))
            if initial:
                ent.insert(0, initial)
            return ent

        llm_sec = cfg_data.get("llm") or {}
        asr_sec = cfg_data.get("asr") or {}
        dialect_var = tk.StringVar(value=str(llm_sec.get("dialect") or "deepseek"))
        tk.Label(win, text="Protocol / API Mode", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
        dial_row = tk.Frame(win, bg="#111622")
        dial_row.pack(fill="x", padx=sp(18))

        _known_default_urls = {
            "",
            "http://127.0.0.1:8000/v1",
            "wss://api.openai.com/v1/realtime",
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        }
        _known_default_models = {"", "your-vision-model", "gpt-4o-realtime-preview", "gemini-2.0-flash-live-001"}

        url_e: Any = None
        mod_e: Any = None

        def _on_dialect_selected() -> None:
            if url_e is None or mod_e is None:
                return
            sel = dialect_var.get()
            cur_u = url_e.get().strip()
            cur_m = mod_e.get().strip()
            if sel == "openai_realtime":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://api.openai.com/v1/realtime")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gpt-4o-realtime-preview")
            elif sel == "gemini_live":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gemini-2.0-flash-live-001")
            else:
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "http://127.0.0.1:8000/v1")

        tk.Radiobutton(dial_row, text="HTTP VLM", variable=dialect_var, value="deepseek", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(dial_row, text="OpenAI Realtime", variable=dialect_var, value="openai_realtime", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(10))
        tk.Radiobutton(dial_row, text="Gemini Live", variable=dialect_var, value="gemini_live", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")

        url_e = add_field("Vision LLM Base URL / Realtime WS URL", str(llm_sec.get("base_url") or cfg_data.get("url") or "http://127.0.0.1:8000/v1"))
        mod_e = add_field("Vision / Realtime Model ID", str(llm_sec.get("model") or cfg_data.get("model") or ""))
        key_e = add_field("Vision LLM API Key (leave blank to keep existing)", "", secret=True)
        asr_mode_var = tk.StringVar(value=str(asr_sec.get("mode") or "local"))
        tk.Label(win, text="Speech Recognition (ASR)", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        asr_row = tk.Frame(win, bg="#111622")
        asr_row.pack(fill="x", padx=18)
        tk.Radiobutton(asr_row, text="Local", variable=asr_mode_var, value="local", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(asr_row, text="Remote ASR API", variable=asr_mode_var, value="http", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)
        asr_key_e = add_field("Remote ASR API Key (optional)", "", secret=True)

        tgt_var = tk.StringVar(value="android" if dev_data.get("configured_target") == "android" else "windows")
        tk.Label(win, text="Control Target", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        tgt_row = tk.Frame(win, bg="#111622")
        tgt_row.pack(fill="x", padx=18)
        tk.Radiobutton(tgt_row, text="🪟 Windows Desktop", variable=tgt_var, value="windows", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(tgt_row, text="📱 Android Phone (ADB)", variable=tgt_var, value="android", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)

        vcur_var = tk.StringVar(value="1" if self.virtual_cursor_enabled else "0")
        vcur_row = tk.Frame(win, bg="#111622")
        vcur_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Radiobutton(vcur_row, text="↖ Virtual AI Cursor ON", variable=vcur_var, value="1", bg="#111622", fg="#38BDF8", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(vcur_row, text="Virtual Cursor OFF", variable=vcur_var, value="0", bg="#111622", fg="#94A3B8", selectcolor="#1E293B").pack(side="left", padx=12)

        cap_sec = cfg_data.get("capture") if isinstance(cfg_data.get("capture"), dict) else {}
        cap_edge_e = add_field(
            "Capture max edge (640-3840)",
            str(cap_sec.get("max_edge") if cap_sec.get("max_edge") is not None else self.max_edge),
        )
        cap_quality_e = add_field(
            "Capture JPEG quality (30-95)",
            str(cap_sec.get("jpeg_quality") if cap_sec.get("jpeg_quality") is not None else self.jpeg_quality),
        )

        status_notice_lbl = tk.Label(
            win,
            text="" if backend_reachable else f"⚠ Local runtime is offline ({http_base}). Settings will be saved locally until backend starts.",
            fg="#FCA5A5",
            bg="#111622",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=sp(460),
        )
        status_notice_lbl.pack(fill="x", padx=sp(18), pady=(sp(8), 0))

        btn_row = tk.Frame(win, bg="#111622")
        btn_row.pack(fill="x", padx=sp(18), pady=sp(14))

        def save_all() -> None:
            clean_url = _clean_ascii_field(url_e.get())
            clean_model = _clean_ascii_field(mod_e.get())
            clean_key = _clean_ascii_field(key_e.get())
            clean_asr_key = _clean_ascii_field(asr_key_e.get())
            self.virtual_cursor_enabled = vcur_var.get() == "1"
            if not self.virtual_cursor_enabled:
                self._clear_virtual_cursor()
            cap_payload: dict[str, Any] = {}
            edge_txt = str(cap_edge_e.get()).strip()
            quality_txt = str(cap_quality_e.get()).strip()
            try:
                if edge_txt:
                    cap_payload["max_edge"] = int(edge_txt)
                if quality_txt:
                    cap_payload["jpeg_quality"] = int(quality_txt)
            except ValueError:
                status_notice_lbl.configure(text="⚠ Capture values must be integers: max edge 640-3840, JPEG quality 30-95.")
                return
            payload: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "virtual_cursor": self.virtual_cursor_enabled,
                "asr": {"mode": asr_mode_var.get()},
            }
            if clean_key:
                payload["token"] = clean_key
            if clean_asr_key:
                payload["asr"]["api_key"] = clean_asr_key
            if cap_payload:
                payload["capture"] = cap_payload
            persist_rec: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "url": clean_url,
                "model": clean_model,
                "asr_mode": asr_mode_var.get(),
                "device_target": tgt_var.get(),
                "virtual_cursor": self.virtual_cursor_enabled,
            }
            if clean_key:
                persist_rec["token"] = clean_key
            if clean_asr_key:
                persist_rec["asr_api_key"] = clean_asr_key
            if "max_edge" in cap_payload:
                persist_rec["capture_max_edge"] = cap_payload["max_edge"]
            if "jpeg_quality" in cap_payload:
                persist_rec["capture_jpeg_quality"] = cap_payload["jpeg_quality"]
            _save_win_settings(persist_rec)
            ok, err_msg = self._push_settings_to_backend(payload, tgt_var.get())
            if ok:
                self._sync_runtime_config_from_backend()
                win.destroy()
            else:
                status_notice_lbl.configure(text=f"⚠ {err_msg}")

        def _restart_as_admin() -> None:
            if relaunch_windows_as_admin():
                win.destroy()
                self._quit_app()
            else:
                status_notice_lbl.configure(text="⚠ UAC elevation was cancelled or unavailable.")

        tk.Button(btn_row, text="Open Web Mirror", command=lambda: webbrowser.open(f"{http_base}/console"), bg="#1E293B", fg="#E2E8F0", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left")
        if sys.platform == "win32" and not is_windows_admin_or_high_integrity():
            tk.Button(btn_row, text="🛡 Restart as Admin", command=_restart_as_admin, bg="#334155", fg="#FDE047", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left", padx=(sp(8), 0))
        tk.Button(btn_row, text="Save & Apply", command=save_all, bg="#0284C7", fg="#FFFFFF", relief="flat", font=("Segoe UI", 9, "bold"), padx=sp(14), pady=sp(5)).pack(side="right")
        tk.Button(btn_row, text="Close", command=win.destroy, bg="#1E293B", fg="#CBD5E1", relief="flat", padx=sp(10), pady=sp(5)).pack(side="right", padx=(0, sp(8)))

        # Auto-fit dialog height/width after packing so High-DPI (125%–200%) never clips bottom buttons
        win.update_idletasks()
        req_w = int(getattr(win, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(win, "winfo_reqheight", lambda: 0)() or 0)
        _, _, width, height = get_windows_primary_bounds()
        dlg_w = min(max(380, width - sp(40)), max(sp(520), req_w + sp(24)))
        dlg_h = min(max(360, height - sp(40)), max(sp(440), req_h + sp(20)))
        dx = max(20, (width - dlg_w) // 2)
        dy = max(20, (height - dlg_h) // 2)
        win.geometry(f"{dlg_w}x{dlg_h}+{dx}+{dy}")
        if callable(getattr(win, "minsize", None)):
            win.minsize(min(dlg_w, sp(480)), min(dlg_h, req_h + sp(12) if req_h else dlg_h))
        if callable(getattr(win, "lift", None)):
            win.lift()

    def _clear_layers(self, keep_pinned: bool = False) -> None:
        def keep(layer: ui_text.TextLayer) -> bool:
            if keep_pinned and layer.ttl == math.inf:
                return True
            layer.close()
            return False

        self._ink_layers = [layer for layer in self._ink_layers if keep(layer)]
        self._text_layers = [(layer, box) for layer, box in self._text_layers if keep(layer)]

    def clear_ink(self, keep_pinned: bool = False) -> None:
        """Wipe the overlay. `keep_pinned` spares what the user asked to keep on screen (ttl=forever), and the caption:
        every new request sends it, while the last answer may still be being read."""
        self._clear_layers(keep_pinned)
        self._ink_items = [item for item in self._ink_items if keep_pinned and item[1] == math.inf]
        if not keep_pinned:
            self._clear_caption()
        pinned = {cid for ids, _expiry in self._ink_items for cid in ids}.union(self._caption_ids)
        for cid in self.canvas.find_all():
            if cid not in pinned:
                self.canvas.delete(cid)
        self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _clear_caption(self) -> None:
        for cid in self._caption_ids:
            self.canvas.delete(cid)
        self._caption_ids.clear()
        self._caption_expiry = 0.0
        if getattr(self, "_rich_ui", False):
            self._clear_rich_caption()

    def _clear_virtual_cursor(self) -> None:
        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _move_virtual_cursor(self, px: int, py: int, verb: str = "move") -> None:
        if not self.virtual_cursor_enabled:
            return
        tx = float(max(0, min(self.screen_w - 1, int(px))))
        ty = float(max(0, min(self.screen_h - 1, int(py))))
        self._cursor_target = (tx, ty)
        self._cursor_verb = verb
        self._cursor_expiry = time.monotonic() + 3.2
        self._render_virtual_cursor_step()

    def _render_virtual_cursor_step(self) -> None:
        if getattr(self, "_rich_ui", False):
            self._render_rich_cursor_step()
            return
        if not self.virtual_cursor_enabled or self._cursor_expiry <= 0.0:
            return
        cx, cy = self._cursor_pos
        tx, ty = self._cursor_target
        nx = cx + (tx - cx) * 0.45
        ny = cy + (ty - cy) * 0.45
        if abs(tx - nx) < 1.0 and abs(ty - ny) < 1.0:
            nx, ny = tx, ty
        self._cursor_pos = (nx, ny)
        ix, iy = int(round(nx)), int(round(ny))

        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()

        is_click = self._cursor_verb in ("click", "double_click", "right_click", "drag")
        col = "#22D3EE" if is_click else "#38BDF8"
        # Vector pointer chevron + shaft using `create_line` + `"AI"` callout badge
        l1 = self.canvas.create_line(ix, iy, ix + 5, iy + 16, fill=col, width=3)
        l2 = self.canvas.create_line(ix, iy, ix + 15, iy + 6, fill=col, width=3)
        l3 = self.canvas.create_line(ix, iy, ix + 13, iy + 13, fill=col, width=2)
        tid = self.canvas.create_text(ix + 16, iy + 14, text="AI", fill="#FFFFFF", font=("Segoe UI", 8, "bold"), anchor="nw")
        bbox = self.canvas.bbox(tid) or (ix + 16, iy + 14, ix + 34, iy + 28)
        rid = self.canvas.create_rectangle(
            bbox[0] - 5, bbox[1] - 2, bbox[2] + 5, bbox[3] + 2,
            fill="#0284C7" if not is_click else "#0EA5E9",
            outline=col,
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        ids = [l1, l2, l3, rid, tid]
        self._cursor_item_ids = ids
        self._ink_items.append((ids, self._cursor_expiry))

    def _show_thought(self, text: str, mark: str = "💭") -> None:
        """Never takes the place of an answer or a subtitle that is still being read, nor an action that of a thought."""
        now = time.monotonic()
        shown = getattr(self, "_reply_win", None) is not None or now < self._caption_expiry
        if self.show_thoughts and (self._caption_yields or not shown) and (mark == "💭" or now >= self._thought_until):
            line = " ".join(text.split())
            self._show_caption(f"{mark} " + (line if len(line) <= 120 else line[:119] + "…"), 7000)
            if mark == "💭":
                self._thought_until = now + 4.0

    def _show_step(self, verb: str, keys: str) -> None:
        key = f"step_{verb}"  # no text: it shows by itself (say, open_app) or tells nothing (wait)
        if key in STRINGS["en"]:
            self._show_thought(f"{tr(resolve_language(self.ui_language_pref), key)} {keys}", "▶")

    def _show_caption(self, text: str, ttl_ms: int = 6500) -> None:
        self._caption_yields = text.startswith(("🎙", "💭", "▶"))
        if getattr(self, "_rich_ui", False):
            self._show_rich_caption(text, ttl_ms)
            return
        for cid in self._caption_ids:
            self.canvas.delete(cid)
        self._caption_ids.clear()
        if not text.strip():
            return
        _, _, width, height = get_windows_primary_bounds()
        cx = width // 2 - self.screen_x
        cy = height - 148 - self.screen_y
        tid = self.canvas.create_text(
            cx,
            cy,
            text=text.strip(),
            fill="#F8FAFC",
            font=("Segoe UI", 13, "bold"),
            width=min(760, width - 120),
            justify="center",
        )
        bbox = self.canvas.bbox(tid) or (cx - 160, cy - 20, cx + 160, cy + 20)
        pad_x, pad_y = 20, 11
        rid = self.canvas.create_rectangle(
            bbox[0] - pad_x,
            bbox[1] - pad_y,
            bbox[2] + pad_x,
            bbox[3] + pad_y,
            fill="#0F172A",
            outline="#38BDF8",
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        self._caption_ids = [rid, tid]
        self._caption_expiry = time.monotonic() + max(2.0, min(20.0, ttl_ms / 1000.0))

    def _show_label(self, text: str, x: int, y: int, color: str | None, params: dict[str, Any], ttl_s: float) -> None:
        """Put styled text at (x, y): in its own per-pixel window, or on the ink canvas where that is unavailable."""
        dark, light = "#111824", "#F8FAFC"
        plate = _resolve_hex_color(params.get("bg_color"), "") if params.get("bg", True) else None
        fill = _resolve_hex_color(color, dark if plate and not ui_text.is_dark(plate) else light)
        contrast = light if ui_text.is_dark(fill) else dark
        style = {key: params.get(key) for key in (
            "font", "weight", "italic", "underline", "strike", "align", "rotate")}
        style.update(color=fill, bg=contrast if plate == "" else plate)
        for key in ("gradient", "outline", "shadow", "glow"):
            value = params.get(key)
            style[key] = contrast if value is True else _resolve_hex_color(value, contrast) if value else None
        if params.get("shadow") is None and not (style["bg"] or style["outline"] or style["glow"]):
            style["shadow"] = contrast  # Bare letters must stay readable on any background
        mon_x, mon_y, mon_w, mon_h = self._on_overlay(params)
        mon_x, mon_y = mon_x + self.screen_x, mon_y + self.screen_y  # on the desktop, like the windows of the labels
        px = min(28 * self.dpi_scale, max(17 * self.dpi_scale, mon_w / 83))
        if params.get("nsize"):
            px = max(8.0, min(float(mon_h), params["nsize"] * mon_h))
        style["wrap"] = params.get("nwrap") and params["nwrap"] * mon_w
        style["spacing"] = params.get("nspacing") and params["nspacing"] * mon_h
        anchor = params.get("anchor") or "nw"
        side = "" if anchor == "center" else anchor

        if sys.platform == "win32" and getattr(self, "_rich_ui", False):
            try:
                image, pad = ui_text.render(text, px, (mon_w, mon_h), style)
                w, h = image.width - 2 * pad, image.height - 2 * pad
                left = x + self.screen_x - w * (0 if "w" in side else 1 if "e" in side else .5)
                top = y + self.screen_y - h * (0 if "n" in side else 1 if "s" in side else .5)
                # A label repeated on the spot, or a new one at the same point (a countdown), replaces the old one.
                # Passing text does not replace text the user asked to keep.
                for old, box in self._text_layers:
                    overlaps = left < box[2] and left + w > box[0] and top < box[3] and top + h > box[1]
                    same_point = old.point == (x, y) and (ttl_s == math.inf or old.ttl != math.inf)
                    if same_point or (old.text == text and overlaps):
                        old.close()
                self._text_layers = [(layer, box) for layer, box in self._text_layers if layer.hwnd]
                bar_x, bar_y = self._bar_xy
                taken = [(bar_x, bar_y, bar_x + self._bar_w, bar_y + self._bar_h), *(box for _, box in self._text_layers)]
                bx, by = ui_text.place(left - mon_x, top - mon_y, w, h, (mon_w, mon_h), [
                    (l - mon_x, t - mon_y, r - mon_x, b - mon_y) for l, t, r, b in taken])
                bx, by = bx + mon_x, by + mon_y
                layer = ui_text.TextLayer(
                    self.root, image, bx - pad, by - pad, opacity=params.get("opacity") or 1.0,
                    anim=(params.get("anim") or "fade") if motion_enabled() else "none", ttl=ttl_s)
                layer.text, layer.point = text, (x, y)
                self._text_layers.append((layer, (bx, by, bx + w, by + h)))
                self._extend_and_record([], ttl_s)
                return
            except Exception as exc:  # Plain text beats no text
                print(f"[WIN-LABEL] Falling back to the ink canvas: {exc}", flush=True)

        faces = [name for name, on in (("bold", (style["weight"] or 600) >= 600), ("italic", style["italic"]),
                                       ("underline", style["underline"]), ("overstrike", style["strike"])) if on]
        tid = self.canvas.create_text(
            x, y, text=text, fill=fill, font=(style["font"] or "Segoe UI", -round(px), " ".join(faces) or "normal"),
            anchor=anchor, justify=style["align"] or "left", width=round(style["wrap"] or mon_w * .9))
        ids = [tid]
        if style["bg"]:
            bbox = self.canvas.bbox(tid) or (x, y, x + 80, y + 24)
            rid = self.canvas.create_rectangle(
                bbox[0] - 10, bbox[1] - 5, bbox[2] + 10, bbox[3] + 5, fill=style["bg"], outline=fill, width=1)
            self.canvas.tag_lower(rid, tid)
            ids.insert(0, rid)
        self._extend_and_record(ids, ttl_s)

    def _apply_ink(self, data: dict[str, Any]) -> None:
        shape = str(data.get("shape", "")).lower()
        if shape == "clear":
            self.clear_ink(keep_pinned=bool((data.get("params") or {}).get("keep_pinned")))
            return
        params = data.get("params") or {}
        ttl_s = max(2.0, min(600.0, int(data.get("ttl_ms") or 10_000) / 1000))

        if shape == "caption":
            self._show_caption(str(params.get("text", "")), int(min(20.0, ttl_s) * 1000))
            return
        if data.get("ttl_ms") == 0:  # The user wants it to stay until it is cleared
            ttl_s = math.inf

        color = _resolve_hex_color(data.get("color"), "#FFB547" if shape == "marker" else "#FF685C")
        mon_x, mon_y, mon_w, mon_h = self._on_overlay(params)
        fw = float(params.get("frame_w") or mon_w)
        fh = float(params.get("frame_h") or mon_h)

        if shape == "label":
            txt = str(params.get("text", "")).strip()
            if not txt:
                return
            nx = params.get("nx")
            ny = params.get("ny")
            if nx is not None and ny is not None:
                lx, ly = int(float(nx) * mon_w), int(float(ny) * mon_h)
            else:
                lx = int(float(params.get("x", 0)) / max(1.0, fw) * mon_w)
                ly = int(float(params.get("y", 0)) / max(1.0, fh) * mon_h)
            lx, ly = mon_x + min(lx, mon_w - 1), mon_y + min(ly, mon_h - 1)
            if data.get("ttl_ms") is None:  # Text needs time to be read
                ttl_s = max(10.0, min(40.0, len(txt) / 10))
            self._show_label(txt, lx, ly, data.get("color"), params, ttl_s)
            return

        npts = params.get("norm_points") or []
        pts: list[int] = []
        if npts:
            for pair in npts:
                if len(pair) >= 2:
                    pts.extend((mon_x + int(float(pair[0]) * mon_w), mon_y + int(float(pair[1]) * mon_h)))
        else:
            for pair in params.get("points") or []:
                if len(pair) >= 2:
                    pts.extend((
                        mon_x + int(float(pair[0]) / max(1.0, fw) * mon_w),
                        mon_y + int(float(pair[1]) / max(1.0, fh) * mon_h),
                    ))
        if len(pts) >= 4:
            fill = _resolve_hex_color(params["fill"], color) if params.get("fill") else None
            if sys.platform == "win32" and getattr(self, "_rich_ui", False):
                try:
                    image, left, top = ui_ink.render([(x - mon_x, y - mon_y) for x, y in zip(pts[::2], pts[1::2])], (mon_w, mon_h), {
                        "tool": params.get("tool") or shape, "color": color, "fill": fill,
                        "gradient": params.get("gradient") and _resolve_hex_color(params["gradient"], color),
                        "width": float(params["nwidth"]) * mon_h if params.get("nwidth") else None})
                    # Under the bar and its glass, so a picture never hides the Stop button
                    glass = getattr(self.root, "glass_surface", None)
                    bar = glass and glass.hwnd or ctypes.windll.user32.GetParent(self.root.winfo_id())
                    layer = ui_text.TextLayer(
                        self.root, image, left + mon_x + self.screen_x, top + mon_y + self.screen_y, below=bar,
                        opacity=float(params.get("opacity") or 1), anim="fade" if motion_enabled() else "none", ttl=ttl_s)
                    self._ink_layers = [old for old in self._ink_layers if old.hwnd]
                    layer.lasting = 20 < ttl_s < math.inf
                    for old in self._ink_layers:  # A picture stays whole, however long it took to paint
                        if layer.lasting and old.lasting:
                            old.ttl = max(old.ttl, layer.born + ttl_s - old.born)
                    self._ink_layers.append(layer)
                    self._extend_and_record([], ttl_s)
                    self._join_old_ink()
                    return
                except Exception as exc:  # A plain line beats no line
                    print(f"[WIN-INK] Falling back to the ink canvas: {exc!r}", flush=True)
            width = max(2, int(round(float(params.get("width") or (22 if shape == "marker" else 5)))))
            if fill:
                self._extend_and_record([self.canvas.create_polygon(*pts, fill=fill, smooth=True)], ttl_s)
            lid = self.canvas.create_line(*pts, fill=color, width=width, capstyle="round", joinstyle="round", smooth=True)
            self._extend_and_record([lid], ttl_s)

    def _join_old_ink(self) -> None:
        """Every stroke is a window, and the agent's screenshot can skip only 24 of them. Join the older ones."""
        if len(self._ink_layers) <= 12:
            return
        joined = []
        # Only neighbors of one kind: the order stays, and `keep_pinned` still finds what the user asked to keep
        for _, run in groupby(self._ink_layers[:-4], key=lambda layer: (layer.ttl == math.inf, layer.lasting)):
            first, *above = run
            if above:
                first.absorb(above)
            joined.append(first)
        self._ink_layers = joined + self._ink_layers[-4:]

    def _extend_and_record(self, ids: list[int], ttl_s: float) -> None:
        now = time.monotonic()
        # Strokes of one drawing fade together, but a long-lived one must not hold the others on screen.
        together = now + min(20.0, ttl_s)
        self._ink_items = [(old_ids, max(old_exp, together)) for old_ids, old_exp in self._ink_items]
        for layer in self._ink_layers:
            layer.ttl = max(layer.ttl, together - layer.born)
        if ids:
            self._ink_items.append((ids, now + ttl_s))

    def _show_ripple(self, px: int, py: int) -> None:
        r = 18
        oid = self.canvas.create_oval(px - r, py - r, px + r, py + r, outline="#22D3EE", width=2)
        self._ink_items.append(([oid], time.monotonic() + 0.45))

    def _ui_tick(self) -> None:
        try:
            self._ui_step()
        finally:  # Tk logs the error. One failed event must not end this loop, and the whole bar with it.
            if not self.stop_flag.is_set():
                self.root.after(40, self._ui_tick)

    def _ui_step(self) -> None:
        now = time.monotonic()
        # Drain incoming events from network thread
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "ui_callback":
                payload()
            elif kind == "status":
                label, detail = payload if isinstance(payload, tuple) else (str(payload), None)
                self._apply_status_badge(detail or label, label)
            elif kind == "silent":
                self._show_silence(payload)
            elif kind == "live_state":
                if isinstance(payload, dict):
                    self._apply_live_state(bool(payload.get("on", False)), status_hint=payload.get("status_hint"))
                else:
                    self._apply_live_state(bool(payload), status_hint="Listening" if payload else "Paused")
            elif kind == "ink":
                try:
                    self._apply_ink(payload)
                except Exception as exc:  # One bad drawing must not stop this loop, and the whole bar with it
                    print(f"[WIN-INK] {exc!r}", flush=True)
            elif kind == "say":
                say_txt = str(payload)
                if getattr(self, "_rich_ui", False) and (
                    not getattr(self, "route_replies_to_captions", True) or self._joins_card(say_txt)):
                    self._show_reply_card(say_txt, is_warning=("UIPI" in say_txt))
                else:
                    self._show_caption(say_txt, 7000)
            elif kind == "heard":
                if getattr(self, "_rich_ui", False):
                    self._show_heard(payload)
                else:
                    self._show_caption(f"🎙 {payload}", 7000)
            elif kind == "thought":
                self._show_thought(str(payload))
            elif kind == "step":
                self._show_step(*payload)
            elif kind == "voice_enroll":
                if getattr(self, "_rich_ui", False):  # only that UI can start an enrollment
                    self._on_enroll_state(payload)
            elif kind == "uipi_warn":
                if getattr(self, "_rich_ui", False):
                    self._show_reply_card(str(payload), is_warning=True)
                else:
                    self._show_caption(str(payload), 8000)
            elif kind == "session_started":
                if getattr(self, "_rich_ui", False):
                    self._end_stale_tasks()
            elif kind == "task":
                if isinstance(payload, dict):
                    self._record_task(
                        str(payload.get("title") or payload.get("goal") or ""),
                        state=str(payload.get("state") or "active"),
                        note=str(payload.get("note") or payload.get("detail") or "")
                        or (self._t("note_handed_over") if payload.get("reason") == "handed_over" else None),
                        task_id=_session_task_id(payload), notes=payload.get("notes"), agent=str(payload.get("agent") or ""),
                    )
            elif kind == "ripple":
                self._show_ripple(int(payload[0]), int(payload[1]))
            elif kind == "cursor":
                self._move_virtual_cursor(int(payload[0]), int(payload[1]), str(payload[2]))

        # Auto-expire on-screen drawings, virtual cursor & captions
        if self._ink_items:
            keep: list[tuple[list[int], float]] = []
            cursor_set = set(self._cursor_item_ids)
            for ids, exp in self._ink_items:
                if now >= exp:
                    for cid in ids:
                        self.canvas.delete(cid)
                    if cursor_set and cursor_set.intersection(ids):
                        self._cursor_item_ids.clear()
                        self._cursor_expiry = 0.0
                else:
                    keep.append((ids, exp))
            self._ink_items = keep

        if self._cursor_item_ids and now < self._cursor_expiry:
            cx, cy = self._cursor_pos
            tx, ty = self._cursor_target
            if abs(tx - cx) >= 1.0 or abs(ty - cy) >= 1.0:
                self._render_virtual_cursor_step()
        elif self._cursor_item_ids and now >= self._cursor_expiry:
            self._clear_virtual_cursor()

        if (self._caption_ids or getattr(self, "_caption_win", None) is not None) and now >= self._caption_expiry:
            self._clear_caption()

        if getattr(self, "_rich_ui", False):
            self._tick_rich_waveform()
            self._follow_pointer()
            reply_win = getattr(self, "_reply_win", None)
            if reply_win is not None and now >= getattr(self, "_reply_expiry", 0.0):
                self._clear_reply()
            if getattr(self, "_heard_win", None) is not None and now >= self._heard_expiry:
                self._clear_heard()

        if sys.platform != "win32":
            self._refresh_overlay_platform_mask()

    def _hydrate_saved_settings_to_backend(self) -> None:
        saved = _load_saved_win_settings()
        http_base = self._http_base()
        cfg_payload: dict[str, Any] = {"show_thoughts": saved.get("show_thoughts", True) is True}  # the brain's default is off
        if saved.get("dialect"):
            cfg_payload["dialect"] = str(saved["dialect"])
        if saved.get("url"):
            cfg_payload["url"] = _clean_ascii_field(str(saved["url"]))
        if saved.get("model"):
            cfg_payload["model"] = _clean_ascii_field(str(saved["model"]))
        if saved.get("effort"):
            cfg_payload["effort"] = str(saved["effort"])
        if "token" in saved:  # "" means this server needs no key: also keep the environment's key away from it
            cfg_payload["token"] = _clean_ascii_field(str(saved["token"]))
        # For when an agent needs the AI's own screen, which the brain then opens by itself
        cfg_payload["agent_window"] = agent_window_texts(saved.get("ui_language"))
        cfg_payload["limit_texts"] = limit_texts(saved.get("ui_language"))
        if saved.get("profiles"):
            modes = saved.get("modes") or first_modes(saved, resolve_language(saved.get("ui_language", "auto")))
            cfg_payload.update(brain_modes({**saved, "modes": modes}))
            cfg_payload["web_search"] = saved.get("web_search") is True
            for key in ("instructions", "common_instructions"):
                cfg_payload[key] = saved.get(key, "")
        if "virtual_cursor" in saved:
            cfg_payload["virtual_cursor"] = bool(saved["virtual_cursor"])
        if "keep_requests" in saved:
            cfg_payload["keep_requests"] = bool(saved["keep_requests"])
        cfg_payload.update({key: saved[key] for key in _BRAIN_KEEPS if key in saved})
        asr_sec: dict[str, Any] = {}
        if saved.get("asr_mode"):
            asr_sec["mode"] = str(saved["asr_mode"])
        for key in ("endpoint", "model"):
            if saved.get(f"asr_{key}"):
                asr_sec[key] = _clean_ascii_field(str(saved[f"asr_{key}"]))
        if "asr_api_key" in saved:  # "" keeps the environment's key away from this server
            asr_sec["api_key"] = _clean_ascii_field(str(saved["asr_api_key"]))
        if asr_sec:
            cfg_payload["asr"] = asr_sec
        cap_sec: dict[str, Any] = {}
        if saved.get("capture_max_edge") is not None:
            cap_sec["max_edge"] = saved["capture_max_edge"]
        if saved.get("capture_jpeg_quality") is not None:
            cap_sec["jpeg_quality"] = saved["capture_jpeg_quality"]
        if cap_sec:
            cfg_payload["capture"] = cap_sec
        if saved.get("voice"):
            cfg_payload["voice"] = saved["voice"]
        try:
            if cfg_payload:
                req1 = urllib.request.Request(
                    f"{http_base}/v1/config",
                    data=json.dumps(cfg_payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            if saved.get("device_target"):
                req2 = urllib.request.Request(
                    f"{http_base}/v1/device",
                    data=json.dumps({"device_target": str(saved["device_target"])}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
        except Exception as exc:
            print(f"[WIN-SETTINGS] Startup hydrate warning: {exc}", flush=True)

    def _sync_runtime_config_from_backend(self) -> None:
        """Apply `/v1/config` runtime settings (`virtual_cursor`, `capture.max_edge` / `capture.jpeg_quality`)."""
        http_base = self._http_base()
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg = json.loads(r.read())
        except Exception as exc:
            print(f"[WIN-CONFIG] config sync skipped: {exc}", flush=True)
            return
        if not isinstance(cfg, dict):
            return
        if isinstance(cfg.get("virtual_cursor"), bool):
            self.virtual_cursor_enabled = bool(cfg["virtual_cursor"])
        if isinstance(cfg.get("keep_requests"), bool):
            self.keep_requests_enabled = cfg["keep_requests"]
        for key in _BRAIN_KEEPS:
            if isinstance(cfg.get(key), (int, float)):
                setattr(self, key, cfg[key])
        voice = cfg.get("voice")
        if isinstance(voice, dict):
            words = voice.get("wake_words") or []
            self.wake_word = str(words[0]) if voice.get("wake_enabled") and words else ""
            self.voice_enrolled = bool(voice.get("enrolled"))
        cap = cfg.get("capture")
        if not isinstance(cap, dict):
            return
        try:
            if cap.get("max_edge") is not None:
                self.max_edge = max(640, min(3840, int(cap["max_edge"])))
        except (TypeError, ValueError):
            pass
        try:
            if cap.get("jpeg_quality") is not None:
                self.jpeg_quality = max(30, min(95, int(cap["jpeg_quality"])))
        except (TypeError, ValueError):
            pass

    def _watch_backend(self) -> None:
        """The websocket of a backend that hangs stays open, so ask for something that is answered at once, however long a task takes."""
        missed = 0
        while not self.stop_flag.wait(_ASK_EVERY_S):
            try:
                # Read to the end: closing before that cuts the connection off, and the backend may then never quit
                _NO_PROXY_OPENER.open(f"{self._http_base()}/v1/config", timeout=_ANSWER_WITHIN_S).read()
            except Exception as exc:
                if isinstance(getattr(exc, "reason", exc), TimeoutError):  # else it has ended, which `_network_main` shows
                    missed += 1
                    if missed == 2:  # a single one may only mean that the PC slept meanwhile
                        self.ui_queue.put(("silent", True))
            else:
                if missed >= 2:
                    self.ui_queue.put(("silent", False))
                missed = 0

    async def _network_main(self) -> None:
        import websockets

        _ensure_loopback_no_proxy()
        self.net_loop = asyncio.get_running_loop()
        self._live_state_event = asyncio.Event()
        t0 = time.monotonic()

        while not self.stop_flag.is_set():
            try:
                await asyncio.to_thread(self._hydrate_saved_settings_to_backend)
                await asyncio.to_thread(self._sync_runtime_config_from_backend)
                async with websockets.connect(self.ws_url, max_size=24 * 1024 * 1024) as ws:
                    self.ui_queue.put(("status", "Listening" if self.live_on else "Paused"))
                    await ws.send(json.dumps({
                        "type": "session.create",
                        "id": "win_init",
                        "ts": 0.0,
                        "data": {
                            "client": "MiniSkydive-Windows/0.1",
                            "pid": os.getpid(),  # so that the AI is kept out of this app's own windows
                            "mode": "drive",
                            "modes": ["drive", "dry-run"],
                            "drive_consent": True,
                            "live": bool(self.live_on),
                            "capabilities": ["fresh_frame", "virtual_cursor", "key_hold", "rhythm", *(["app_control", "confirm"] if self._rich_ui else [])],
                            "displays": [{
                                "id": 1,
                                "width_pt": self.screen_w,
                                "height_pt": self.screen_h,
                                "scale": 1.0,
                                "origin": [self.screen_x, self.screen_y],
                            }],
                        },
                    }))
                    if self.live_on:
                        await ws.send(json.dumps({"type": "live.start", "id": "win_live", "ts": 0.0, "data": {}}))
                    else:
                        await ws.send(json.dumps({"type": "live.stop", "id": "win_live_stop", "ts": 0.0, "data": {}}))
                    # Keep pending input scoped to this socket.
                    out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                    self.out_queue = out_queue

                    frames = _FramePublisher(ws, t0)

                    async def sender_loop() -> None:
                        while not self.stop_flag.is_set():
                            kind, payload = await out_queue.get()
                            if kind == "json":
                                await ws.send(json.dumps(payload))
                            elif kind == "bytes":
                                await ws.send(payload)

                    async def screen_loop() -> None:
                        prev_gray: np.ndarray | None = None
                        prev_bounds = None
                        last_emit = 0.0
                        hidden = None  # whether secrets were hidden in the last picture
                        while not self.stop_flag.is_set():
                            # When Live is paused, upload at most one silent baseline frame (`change_ratio=0.0`)
                            # so manual text tasks have an initial screen reference, then suspend passive capture
                            # until Live is resumed (on-demand `media.frame.request` remains active!), or until the
                            # floating bar is moved to another monitor or the user wants secrets hidden from now on.
                            if (not self.live_on and frames.latest is not None and frames.latest.bounds in (None, self._bar_monitor())
                                    and hidden in (None, getattr(self, "hide_secrets", True))):
                                prev_gray = None
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue
                            await asyncio.sleep(0.24)
                            shot = functools.partial(
                                capture_windows_screen,
                                max_edge=self.max_edge,
                                jpeg_quality=self.jpeg_quality,
                                seq=0,  # Assigned by the publisher if the frame is sent.
                                bounds=self._bar_monitor(),
                            )
                            try:
                                frame = await asyncio.to_thread(shot, hide_secrets=False)
                            except Exception:
                                continue
                            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                                gray = np.asarray(im.convert("L").resize((64, 36)), dtype=np.int16)
                            now = time.monotonic()
                            moved = prev_gray is not None and frame.bounds != prev_bounds  # the bar, so nothing has changed
                            if not self.live_on or moved:
                                ratio = 0.0
                            else:
                                ratio = _compute_masked_screen_diff(prev_gray, gray)
                                if prev_gray is not None and ratio < 0.005 and (now - last_emit) < 2.0:
                                    continue
                            latest, hide = frames.latest, getattr(self, "hide_secrets", True)
                            if hide:  # Only now: other programs have to be asked where secrets are
                                try:
                                    frame = await asyncio.to_thread(shot, hide_secrets=True)
                                except Exception:
                                    continue
                                if frames.latest is not latest:  # The brain has got a newer one meanwhile
                                    continue
                            prev_gray, prev_bounds, hidden = gray, frame.bounds, hide
                            last_emit = now
                            await frames.publish(
                                frame, "media.frame.meta", display=1, width=frame.width,
                                height=frame.height, change_ratio=round(ratio, 4),
                            )

                    async def mic_loop() -> None:
                        try:
                            import sounddevice as sd
                        except ImportError:
                            return
                        loop = asyncio.get_running_loop()
                        aud_seq = 0
                        # Probe compatible Windows WASAPI / DirectSound sample rates cleanly (24kHz -> device default -> 48k -> 44.1k -> 16k)
                        candidate_rates: list[int] = [24000]
                        try:
                            dev_info = sd.query_devices(kind="input")
                            if isinstance(dev_info, dict) and dev_info.get("default_samplerate"):
                                dr = int(round(float(dev_info["default_samplerate"])))
                                if dr > 0 and dr not in candidate_rates:
                                    candidate_rates.append(dr)
                        except Exception:
                            pass
                        for r_fallback in (48000, 44100, 16000):
                            if r_fallback not in candidate_rates:
                                candidate_rates.append(r_fallback)

                        warned_unavailable = False
                        while not self.stop_flag.is_set():
                            # Release OS microphone stream completely whenever Live is OFF / paused
                            if not self.live_on:
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.live_on and not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue

                            audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=48)

                            def cb(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                                if self.live_on and not self.stop_flag.is_set():
                                    data = bytes(indata)
                                    try:
                                        loop.call_soon_threadsafe(_keep_newest, audio_q, data)
                                    except Exception:
                                        pass

                            opened_rate: int | None = None
                            last_exc: Exception | None = None
                            # First without what this PC plays: a video that says the wake word must not wake it
                            for echo_free, rate_try in [(True, ECHO_FREE_RATE), *((False, rate) for rate in candidate_rates)]:
                                if not self.live_on or self.stop_flag.is_set():
                                    break
                                try:
                                    blk = max(256, int(round(rate_try * 0.04)))
                                    mic = EchoCancelledMic(cb, lambda: self.echo_outputs.split(",")) if echo_free else sd.RawInputStream(
                                        samplerate=rate_try, blocksize=blk, channels=1, dtype="int16", callback=cb,
                                    )
                                    with mic:
                                        opened_rate = rate_try
                                        warned_unavailable = False
                                        while self.live_on and not self.stop_flag.is_set():
                                            try:
                                                pcm = await asyncio.wait_for(audio_q.get(), timeout=0.12)
                                            except TimeoutError:
                                                if echo_free and mic.error is not None:
                                                    opened_rate = None
                                                    raise mic.error
                                                continue
                                            if not self.live_on:
                                                break
                                            if opened_rate != 24000:
                                                pcm = resample_pcm16(pcm, opened_rate, 24000)
                                            aud_seq += 1
                                            pkt = MEDIA_HEADER.pack(2, time.monotonic() - t0, aud_seq) + pcm
                                            await ws.send(pkt)
                                    break
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    last_exc = exc
                                    # shortcut: the plain microphone then stays until listening is switched off and on
                                    if echo_free and opened_rate is None and not warned_unavailable:
                                        print(f"[WIN-AUDIO] No echo cancellation, so sound from the speakers counts as speech: {exc}", flush=True)
                            if opened_rate is None and self.live_on and not self.stop_flag.is_set():
                                if not warned_unavailable:
                                    warned_unavailable = True
                                    print(f"[WIN-AUDIO] Microphone stream unavailable: {last_exc}", flush=True)
                                    self.ui_queue.put(("say", tr(resolve_language(self.ui_language_pref), "msg_mic_unavailable")))
                                await asyncio.sleep(2.0)

                    async def played_loop() -> None:
                        """What this PC plays, with the screen at that time, while the brain asks for it. Apart from the microphone: it is not the user."""
                        loop = asyncio.get_running_loop()
                        url = f"{self.ws_url.rsplit('/', 1)[0]}/played?pid={os.getpid()}"

                        def look() -> ScreenFrame:
                            return capture_windows_screen(
                                max_edge=960, jpeg_quality=self.jpeg_quality, bounds=self._bar_monitor(),
                                hide_secrets=getattr(self, "hide_secrets", True),
                            )

                        async def send(played: Any, pieces: asyncio.Queue[tuple[int, float, Any]]) -> None:
                            bounds = None
                            while True:
                                kind, at, piece = await pieces.get()
                                if isinstance(piece, ScreenFrame):
                                    if piece.bounds != bounds:
                                        bounds = piece.bounds
                                        await played.send(json.dumps({"bounds": bounds}))
                                    piece = piece.jpeg_bytes
                                await played.send(MEDIA_HEADER.pack(kind, at, 0) + piece)

                        while not self.stop_flag.is_set():
                            with contextlib.suppress(OSError, websockets.WebSocketException):
                                async with websockets.connect(url) as played:
                                    pieces: asyncio.Queue[tuple[int, float, Any]] = asyncio.Queue(maxsize=3000)  # half a minute

                                    def put(kind: int, at: float, piece: Any) -> None:
                                        with contextlib.suppress(RuntimeError):  # the loop has just been closed
                                            loop.call_soon_threadsafe(_keep_newest, pieces, (kind, at, piece))

                                    sending = asyncio.create_task(send(played, pieces))
                                    source: PlayedSound | None = None
                                    try:
                                        async for message in played:
                                            if source is not None:
                                                source.close()
                                            listen = json.loads(message)["listen"]
                                            source = PlayedSound(functools.partial(put, 2), functools.partial(put, 1), look) if listen else None
                                    finally:
                                        if source is not None:
                                            source.close()
                                        sending.cancel()
                                        await asyncio.gather(sending, return_exceptions=True)
                            await asyncio.sleep(2.0)

                    # Apart from the messages below, so that a song or a long `press` can still be cancelled
                    commands: asyncio.Queue[list[dict[str, Any]]] = asyncio.Queue()
                    cancelled: set[str] = set()

                    async def command_loop() -> None:
                        try:
                            while True:
                                results = []
                                for item in await commands.get():
                                    cid = item.get("cmd_id", "")
                                    line = str(item.get("line", ""))
                                    # Wire lines from SkydiveAppSession are translated into frame pixels
                                    wire_norm = line.strip()
                                    if wire_norm.startswith("double "):
                                        wire_norm = "double_click " + wire_norm[7:]
                                    elif wire_norm.startswith("click ") and wire_norm.endswith(" right"):
                                        wire_norm = "right_click " + wire_norm[6:-6].strip()
                                    parsed = parse_action_line(wire_norm) if cid not in cancelled else None
                                    ok, err = True, None
                                    t_exec0 = time.perf_counter()
                                    if parsed is not None:
                                        tgt = item.get("target")
                                        # The screenshot it was chosen from: the latest one may show another monitor
                                        shown = item.get("shown")
                                        f_ref = ScreenFrame(b"", **shown) if shown else frames.latest
                                        if tgt and f_ref and f_ref.width > 0:
                                            mon_x, mon_y, mon_w, mon_h = self._on_overlay({"bounds": f_ref.bounds})
                                            rx = mon_x + int(float(tgt.get("x", 0)) / f_ref.width * mon_w)
                                            ry = mon_y + int(float(tgt.get("y", 0)) / f_ref.height * mon_h)
                                            self.ui_queue.put(("cursor", (rx, ry, parsed.verb)))
                                            if parsed.verb in ("click", "double_click", "right_click", "drag"):
                                                self.ui_queue.put(("ripple", (rx, ry)))
                                        res = await self.executor.execute(parsed, f_ref)
                                        ok, err = res.ok, res.error
                                        if not ok and err and "Windows UIPI" in str(err):
                                            self.ui_queue.put(("uipi_warn", tr(resolve_language(self.ui_language_pref), "msg_uipi_toast")))
                                    exec_ms = round((time.perf_counter() - t_exec0) * 1000.0, 1)
                                    results.append({"cmd_id": cid, "ok": ok, "error": err, "exec_ms": exec_ms, "at": time.time()})
                                await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))
                        except Exception:
                            await ws.close()  # connect again, or the brain would wait for commands nobody runs
                            raise

                    tasks = [
                        asyncio.create_task(sender_loop()),
                        asyncio.create_task(screen_loop()),
                        asyncio.create_task(mic_loop()),
                        asyncio.create_task(played_loop()),
                        asyncio.create_task(command_loop()),
                    ]
                    try:
                        async for raw in ws:
                            if not isinstance(raw, str):
                                continue
                            msg = json.loads(raw)
                            etype = msg.get("type", "")
                            d = msg.get("data") or {}
                            if etype == "session.created":
                                self.session_id = str(d.get("session") or "")
                                # A new /v1/session starts empty: tasks still active from an earlier
                                # connection will never receive their final task.updated.
                                self.ui_queue.put(("session_started", self.session_id))
                            elif etype == "live.state":
                                on_val = bool(d.get("on", False))
                                self.live_on = on_val
                                if self._live_state_event is not None:
                                    self._live_state_event.set()
                                self.ui_queue.put(("live_state", {"on": on_val, "status_hint": "Listening" if on_val else "Paused"}))
                            elif etype == "computer.label.updated":
                                label = str(d.get("label") or ("Listening" if self.live_on else "Paused"))
                                lbl = d.get("detail") or label
                                if not self.live_on and str(lbl).lower() in ("idle", "listening"):
                                    lbl = "Paused"
                                self.ui_queue.put(("status", (label, str(lbl))))
                            elif etype == "live.activity":
                                if d.get("active"):
                                    self.ui_queue.put(("status", "Hearing"))
                            elif etype == "voice.enroll.state":
                                self.ui_queue.put(("voice_enroll", d))
                            elif etype == "live.transcript":
                                t_txt = str(d.get("text") or "").strip()
                                if t_txt:
                                    self.ui_queue.put(("heard", t_txt))
                            elif etype == "ink.draw":
                                self.ui_queue.put(("ink", d))
                            elif etype == "say":
                                self.ui_queue.put(("say", d.get("text", "")))
                            elif etype == "thought":
                                self.ui_queue.put(("thought", d.get("text", "")))
                            elif etype == "step":
                                self.ui_queue.put(("step", (str(d.get("verb")), str(d.get("keys") or ""))))
                            elif etype == "task.updated":
                                self.ui_queue.put(("task", {**d, "session": self.session_id}))
                            elif etype == "mode.made":
                                self.ui_queue.put(("ui_callback", lambda made=d["mode"]: self._mode_made(**made)))
                            elif etype == "agents.working":
                                helpers = [{**h, "task_id": _session_task_id({**h, "session": self.session_id})} for h in d["helpers"]]
                                self.ui_queue.put(("ui_callback", lambda helpers=helpers: self._show_helpers(helpers)))
                            elif etype == "confirm.request":
                                self.ui_queue.put(("ui_callback", lambda d=d: self._ask_question(d)))
                            elif etype == "confirm.closed":
                                self.ui_queue.put(("ui_callback", lambda ident=d.get("confirm_id"): self._close_question(ident)))
                            elif etype == "app.command":
                                def reply(result: dict[str, Any], request_id: Any = d.get("request_id")) -> None:
                                    self._post_net("json", {"type": "app.result", "data": {**result, "request_id": request_id}})

                                self.ui_queue.put(("ui_callback", lambda d=d, reply=reply: self._app_command(
                                    d.get("name"), d.get("args") or {}, reply)))
                            elif etype == "cursor.move":
                                nx_val = d.get("nx")
                                ny_val = d.get("ny")
                                if isinstance(nx_val, (int, float)) and isinstance(ny_val, (int, float)):
                                    mon_x, mon_y, mon_w, mon_h = self._on_overlay(d)
                                    cx = mon_x + int(float(nx_val) * mon_w)
                                    cy = mon_y + int(float(ny_val) * mon_h)
                                    self.ui_queue.put(("cursor", (cx, cy, str(d.get("verb") or "move"))))
                            elif etype == "error":
                                err_msg = str(d.get("message") or "").strip()
                                if d.get("code") == "task_manager":
                                    err_msg = tr(resolve_language(self.ui_language_pref), "msg_request_not_done")
                                elif d.get("code") == "schedule_undone":
                                    err_msg = tr(resolve_language(self.ui_language_pref), "msg_schedule_undone", what=d.get("what", ""))
                                if err_msg:
                                    whole = d.get("code") == "schedule_undone"  # nothing else names these runs any more
                                    self.ui_queue.put(("say", err_msg if whole else err_msg[:180]))
                            elif etype == "media.frame.request":
                                async def send_fresh(req_id: str = d.get("request_id", "")) -> None:
                                    try:
                                        fresh = await asyncio.to_thread(
                                            capture_windows_screen,
                                            max_edge=self.max_edge,
                                            jpeg_quality=self.jpeg_quality,
                                            seq=0,
                                            bounds=self._bar_monitor(),
                                            hide_secrets=getattr(self, "hide_secrets", True),
                                        )
                                        await frames.publish(fresh, "media.frame.result", request_id=req_id, ok=True)
                                    except Exception:
                                        await ws.send(json.dumps({
                                            "type": "media.frame.result",
                                            "data": {"request_id": req_id, "ok": False},
                                        }))

                                # Hiding secrets can take most of a second, and a "stop" must not wait for that
                                tasks.append(asyncio.create_task(send_fresh()))
                                tasks[-1].add_done_callback(tasks.remove)
                            elif etype == "computer.commands":
                                commands.put_nowait(d.get("cmds") or [])
                            elif etype == "computer.commands.cancel":
                                cancelled.add(d.get("cmd_id"))
                                self.executor.let_go()
                    finally:
                        self.out_queue = None
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                pass
            finally:
                self.out_queue = None
                if getattr(self, "_rich_ui", False):
                    self.ui_queue.put(("ui_callback", self._close_question))
            if not self.stop_flag.is_set():
                self.ui_queue.put(("status", "Reconnecting"))
                await asyncio.sleep(1.5)

    def run(self) -> None:
        net_thread = threading.Thread(target=lambda: asyncio.run(self._network_main()), daemon=True)
        net_thread.start()
        threading.Thread(target=self._watch_backend, daemon=True).start()
        self.root.after(40, self._ui_tick)
        self.root.after(1000, self._watch_monitors)
        self.root.mainloop()
        self.stop_flag.set()


class _HeadlessTkStub:
    """Minimal UI stub used when a minimal Python distribution lacks `_tkinter` (falls back to Edge/Browser `--app` UI)."""

    class _Widget:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._text = str(_kw.get("text", ""))
            self.config_kwargs: dict[str, Any] = dict(_kw)

        def pack(self, *_a: Any, **_kw: Any) -> None: pass
        def pack_forget(self) -> None: pass
        def bind(self, *_a: Any, **_kw: Any) -> None: pass
        def configure(self, **_kw: Any) -> None:
            self.config_kwargs.update(_kw)
            if "text" in _kw:
                self._text = str(_kw["text"])
        def title(self, *_a: Any) -> None: pass
        def overrideredirect(self, *_a: Any) -> None: pass
        def attributes(self, *_a: Any) -> None: pass
        def wm_attributes(self, *_a: Any) -> None: pass
        def geometry(self, *_a: Any) -> None: pass
        def update_idletasks(self) -> None: pass
        def winfo_id(self) -> int: return 0
        def winfo_x(self) -> int: return 0
        def winfo_y(self) -> int: return 0
        def insert(self, *_a: Any) -> None: pass
        def get(self) -> str: return self._text
        def delete(self, *_a: Any) -> None: self._text = ""
        def create_text(self, *_a: Any, **_kw: Any) -> int: return 1
        def create_rectangle(self, *_a: Any, **_kw: Any) -> int: return 2
        def create_line(self, *_a: Any, **_kw: Any) -> int: return 3
        def create_oval(self, *_a: Any, **_kw: Any) -> int: return 4
        def bbox(self, *_a: Any) -> tuple[int, int, int, int]: return (0, 0, 100, 24)
        def tag_lower(self, *_a: Any) -> None: pass

    class StringVar:
        def __init__(self, value: str = "") -> None: self._v = value
        def get(self) -> str: return self._v
        def set(self, v: str) -> None: self._v = v

    class Tk(_Widget):
        def __init__(self) -> None:
            super().__init__()
            self._stopped = False

        def after(self, ms: int, fn: Any) -> None:
            if not self._stopped:
                t = threading.Timer(ms / 1000.0, fn)
                t.daemon = True
                t.start()

        def mainloop(self) -> None:
            while not self._stopped:
                time.sleep(0.2)

        def destroy(self) -> None:
            self._stopped = True

    Toplevel = Frame = Label = Entry = Button = Radiobutton = Canvas = _Widget


def _load_tk_or_fallback(http_console_url: str) -> Any:
    try:
        import tkinter as tk

        return tk, False
    except Exception as exc:
        print(f"[WIN-UI] tkinter unavailable ({exc}); opening Web Console at {http_console_url}", flush=True)
        try:
            webbrowser.open(http_console_url)
        except Exception:
            pass
        return _HeadlessTkStub, True


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description="MiniSkydive Native Windows Companion")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--max-edge", type=int, default=1280)
    ap.add_argument("--owns-backend", action="store_true", help="Shut down launcher-spawned local backend on Quit if no other sessions are active")
    args = ap.parse_args()
    if saved := _load_saved_win_settings():
        _save_win_settings(saved)  # encrypts keys that an older version left in plain text
    http_console = args.url.replace("wss://", "https://").replace("ws://", "http://").split("/v1/")[0] + "/console"
    tk_mod, _ = _load_tk_or_fallback(http_console)
    MiniSkydiveWindowsClient(
        args.url,
        max_edge=args.max_edge,
        tk_module=tk_mod,
        owns_backend=bool(args.owns_backend),
    ).run()


if __name__ == "__main__":
    main()
