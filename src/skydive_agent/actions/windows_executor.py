"""Native Windows 10/11 executor (`WindowsExecutor`) and GDI/MSS screen capture.

Zero mandatory extra C extensions beyond standard Python `ctypes` (`user32`, `gdi32`, `shcore`) + `Pillow`:
  - Per-Monitor DPI Awareness v2 (`SetProcessDpiAwarenessContext`) so 125%/150%/200% displays have 0px drift
  - Fast GDI `BitBlt` + `CreateDIBSection` capture (with optional `mss` fast path when installed)
  - 64-bit safe Win32 `SendInput` mouse & keyboard injection (virtual-desktop multi-monitor normalized 0..65535)
  - Direct UTF-16LE `KEYEVENTF_UNICODE` text injection (Chinese/CJK, emoji surrogate pairs, and code symbols)
  - Cross-platform shortcut normalization (`cmd+c` -> `ctrl+c` on Windows) with guaranteed modifier release
  - Start Menu `.lnk` + Program Files + URI scheme app launcher (`open_app`, `open_url`)
"""
from __future__ import annotations

import asyncio
import ctypes
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import Future
from contextlib import suppress
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple
from urllib.request import url2pathname

from PIL import Image

from ..context.saved_notes import is_action, quick_open
from ..types import ActionCommand, ActionResult, ScreenFrame
from .parser import hold_ms

SYNTHETIC_WIN_TAG = 0x534B5944  # "SKYD"
_LAST_SYNTHETIC_ESC_AT: float = 0.0
_OPENING_S = 10.0  # So long a command waits for Windows to open something. Mostly it takes well under a second
_PAGE_FILE = re.compile(r"file://[^?#]*\.html?(?:[?#]|$)|(?:[a-z]:[\\/]|\\\\).*\.html?$", re.IGNORECASE)

# Win32 constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
INPUT_HARDWARE = 2

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
DIB_RGB_COLORS = 0
BI_RGB = 0

WHEEL_DELTA = 120

# A key that is held down repeats, like on a real keyboard
KEY_REPEAT_DELAY_S = 0.4
KEY_REPEAT_EVERY_S = 0.035

WINDOWS_VK: dict[str, int] = {
    "backspace": 0x08,
    "bksp": 0x08,
    "tab": 0x09,
    "clear": 0x0C,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "opt": 0x12,
    "option": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "spacebar": 0x20,
    "pageup": 0x21,
    "pgup": 0x21,
    "pagedown": 0x22,
    "pgdn": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "arrowleft": 0x25,
    "up": 0x26,
    "arrowup": 0x26,
    "right": 0x27,
    "arrowright": 0x27,
    "down": 0x28,
    "arrowdown": 0x28,
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "forwarddelete": 0x2E,
    "win": 0x5B,
    "lwin": 0x5B,
    "super": 0x5B,
    "meta": 0x5B,
    "apps": 0x5D,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    "volume_mute": 0xAD,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volumedown": 0xAE,
    "volume_up": 0xAF,
    "volumeup": 0xAF,
    "media_next": 0xB0,
    "media_prev": 0xB1,
    "media_stop": 0xB2,
    "play_pause": 0xB3,
    "media_play_pause": 0xB3,
    ";": 0xBA,
    "=": 0xBB,
    "+": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}

EXTENDED_VKS = {
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D,
}

# Volume and media keys, each with the command that says the same to a window (WM_APPCOMMAND)
SOUND_COMMANDS = {0xAD: 8, 0xAE: 9, 0xAF: 10, 0xB0: 11, 0xB1: 12, 0xB2: 13, 0xB3: 14}

WINDOWS_APP_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "谷歌浏览器": "chrome",
    "浏览器": "msedge",
    "크롬": "chrome",
    "구글 크롬": "chrome",
    "인터넷": "chrome",
    "브라우저": "chrome",
    "엣지": "msedge",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "firefox": "firefox",
    "notepad": "notepad.exe",
    "记事本": "notepad.exe",
    "备忘录": "notepad.exe",
    "메모장": "notepad.exe",
    "notes": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "计算器": "calc.exe",
    "계산기": "calc.exe",
    "계상기": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "画图": "mspaint.exe",
    "그림판": "mspaint.exe",
    "画板": "mspaint.exe",
    "白板": "mspaint.exe",
    "freeform": "mspaint.exe",
    "explorer": "explorer.exe",
    "finder": "explorer.exe",
    "访达": "explorer.exe",
    "文件资源管理器": "explorer.exe",
    "文件管理器": "explorer.exe",
    "탐색기": "explorer.exe",
    "파일 탐색기": "explorer.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "powershell": "powershell.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "终端": "wt.exe",
    "터미널": "wt.exe",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "code": "code",
    "task manager": "taskmgr.exe",
    "任务管理器": "taskmgr.exe",
    "작업 관리자": "taskmgr.exe",
    "settings": "ms-settings:",
    "system settings": "ms-settings:",
    "系统设置": "ms-settings:",
    "设置": "ms-settings:",
    "설정": "ms-settings:",
    "control panel": "control.exe",
    "控制面板": "control.exe",
    "제어판": "control.exe",
    "wechat": "WeChat",
    "微信": "WeChat",
    "qq": "QQ",
    "feishu": "Feishu",
    "lark": "Feishu",
    "飞书": "Feishu",
    "dingtalk": "DingTalk",
    "钉钉": "DingTalk",
    "网易云音乐": "cloudmusic",
    "netease music": "cloudmusic",
}

_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_uint16),
        ("wParamH", ctypes.c_uint16),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("u", _INPUT_UNION),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", ctypes.c_uint32)]


class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", _SID_AND_ATTRIBUTES)]


class WindowsUIPIError(RuntimeError):
    """Raised before calling `SendInput` when Windows UIPI would silently drop input to a higher-integrity window."""


PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_INFORMATION_INTEGRITY_LEVEL = 25
TOKEN_INFORMATION_UIACCESS = 26
GA_ROOT = 2
ERROR_ACCESS_DENIED = 5
SECURITY_MANDATORY_LOW_RID = 0x1000
SECURITY_MANDATORY_MEDIUM_RID = 0x2000
SECURITY_MANDATORY_HIGH_RID = 0x3000
SECURITY_MANDATORY_SYSTEM_RID = 0x4000


def _integrity_label(rid: int | None) -> str:
    if rid is None:
        return "Unknown"
    if rid >= SECURITY_MANDATORY_SYSTEM_RID:
        return f"System ({rid})"
    if rid >= SECURITY_MANDATORY_HIGH_RID:
        return f"High/Admin ({rid})"
    if rid >= SECURITY_MANDATORY_MEDIUM_RID:
        return f"Medium ({rid})"
    if rid >= SECURITY_MANDATORY_LOW_RID:
        return f"Low ({rid})"
    return f"Untrusted ({rid})"


_UIPI_DLL_CACHE: tuple[Any, Any, Any, Any] | None = None


def _configure_uipi_dll_prototypes(kernel32: Any, advapi32: Any, user32: Any, shell32: Any) -> None:
    """Declare explicit 64-bit safe argtypes/restype on private WinDLL instances (Issue #24)."""
    if hasattr(kernel32, "GetCurrentProcess"):
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    if hasattr(kernel32, "OpenProcess"):
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
    if hasattr(kernel32, "CloseHandle"):
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
    if hasattr(kernel32, "QueryFullProcessImageNameW"):
        kernel32.QueryFullProcessImageNameW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.QueryFullProcessImageNameW.restype = ctypes.c_int

    if hasattr(advapi32, "OpenProcessToken"):
        advapi32.OpenProcessToken.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        advapi32.OpenProcessToken.restype = ctypes.c_int
    if hasattr(advapi32, "GetTokenInformation"):
        advapi32.GetTokenInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        advapi32.GetTokenInformation.restype = ctypes.c_int
    if hasattr(advapi32, "GetSidSubAuthorityCount"):
        advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
        advapi32.GetSidSubAuthorityCount.restype = ctypes.c_void_p
    if hasattr(advapi32, "GetSidSubAuthority"):
        advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        advapi32.GetSidSubAuthority.restype = ctypes.c_void_p

    if hasattr(user32, "WindowFromPoint"):
        user32.WindowFromPoint.argtypes = [_POINT]
        user32.WindowFromPoint.restype = ctypes.c_void_p
    if hasattr(user32, "GetForegroundWindow"):
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = ctypes.c_void_p
    if hasattr(user32, "GetAncestor"):
        user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.GetAncestor.restype = ctypes.c_void_p
    if hasattr(user32, "GetWindowThreadProcessId"):
        user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        user32.GetWindowThreadProcessId.restype = ctypes.c_uint32
    if hasattr(user32, "GetWindowTextW"):
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int

    if hasattr(shell32, "ShellExecuteW"):
        shell32.ShellExecuteW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
        ]
        shell32.ShellExecuteW.restype = ctypes.c_void_p


def _get_uipi_dlls() -> tuple[Any, Any, Any, Any, bool]:
    """Return `(kernel32, advapi32, user32, shell32, use_ctypes_last_error)`.

    On real Windows, lazily creates private `ctypes.WinDLL(..., use_last_error=True)`
    instances with explicit 64-bit safe `argtypes`/`restype` so `HANDLE`/`HWND`/`PSID`
    pointers are never truncated to 32-bit `c_int`. In unit tests where `ctypes.windll`
    is monkeypatched to a fake object, transparently uses that fake object.
    """
    global _UIPI_DLL_CACHE
    windll = getattr(ctypes, "windll", None)
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    lib_loader_cls = getattr(ctypes, "LibraryLoader", None)
    is_real_windll = (
        win_dll_cls is not None
        and lib_loader_cls is not None
        and isinstance(windll, lib_loader_cls)
    )
    if is_real_windll:
        if _UIPI_DLL_CACHE is None:
            k32 = win_dll_cls("kernel32", use_last_error=True)
            a32 = win_dll_cls("advapi32", use_last_error=True)
            u32 = win_dll_cls("user32", use_last_error=True)
            s32 = win_dll_cls("shell32", use_last_error=True)
            _configure_uipi_dll_prototypes(k32, a32, u32, s32)
            _UIPI_DLL_CACHE = (k32, a32, u32, s32)
        k32, a32, u32, s32 = _UIPI_DLL_CACHE
        return (k32, a32, u32, s32, True)

    return (
        getattr(windll, "kernel32", None),
        getattr(windll, "advapi32", None),
        getattr(windll, "user32", None),
        getattr(windll, "shell32", None),
        False,
    )


def _last_win32_error(kernel32: Any, use_ctypes_last_error: bool, default: int = 0) -> int:
    if use_ctypes_last_error and hasattr(ctypes, "get_last_error"):
        return int(ctypes.get_last_error())
    if kernel32 is not None and hasattr(kernel32, "GetLastError"):
        return int(kernel32.GetLastError())
    return default


def _read_token_integrity_and_uiaccess(
    token_handle: int,
    *,
    kernel32: Any = None,
    advapi32: Any = None,
    use_ctypes_last_error: bool | None = None,
) -> tuple[int | None, bool, int]:
    """Return `(integrity_rid, uiaccess, last_error)` for an open Win32 process token."""
    if kernel32 is None or advapi32 is None or use_ctypes_last_error is None:
        k32, a32, _, _, use_le = _get_uipi_dlls()
        kernel32 = k32 if kernel32 is None else kernel32
        advapi32 = a32 if advapi32 is None else advapi32
        use_ctypes_last_error = use_le if use_ctypes_last_error is None else use_ctypes_last_error
    if advapi32 is None or kernel32 is None or not hasattr(advapi32, "GetTokenInformation"):
        return (None, False, 0)

    rid: int | None = None
    uiaccess = False
    needed = ctypes.c_uint32(0)
    advapi32.GetTokenInformation(token_handle, TOKEN_INFORMATION_INTEGRITY_LEVEL, None, 0, ctypes.byref(needed))
    if needed.value > 0:
        buf = ctypes.create_string_buffer(needed.value)
        ok = advapi32.GetTokenInformation(token_handle, TOKEN_INFORMATION_INTEGRITY_LEVEL, buf, needed.value, ctypes.byref(needed))
        if ok:
            label = ctypes.cast(buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
            sid_ptr = label.Label.Sid
            if sid_ptr and hasattr(advapi32, "GetSidSubAuthorityCount") and hasattr(advapi32, "GetSidSubAuthority"):
                cnt_ptr = advapi32.GetSidSubAuthorityCount(sid_ptr)
                if cnt_ptr:
                    cnt = ctypes.cast(cnt_ptr, ctypes.POINTER(ctypes.c_ubyte)).contents.value
                    if cnt > 0:
                        rid_ptr = advapi32.GetSidSubAuthority(sid_ptr, cnt - 1)
                        if rid_ptr:
                            rid = int(ctypes.cast(rid_ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value)
        else:
            err = _last_win32_error(kernel32, use_ctypes_last_error, 0)
            if err:
                return (None, False, err)
    else:
        err = _last_win32_error(kernel32, use_ctypes_last_error, 0)
        if err:
            return (None, False, err)

    ui_val = ctypes.c_uint32(0)
    ui_len = ctypes.c_uint32(ctypes.sizeof(ui_val))
    if advapi32.GetTokenInformation(
        token_handle,
        TOKEN_INFORMATION_UIACCESS,
        ctypes.byref(ui_val),
        ui_len,
        ctypes.byref(ui_len),
    ):
        uiaccess = bool(ui_val.value)
    return (rid, uiaccess, 0)


def get_process_integrity_info(pid: int | None = None) -> tuple[int | None, bool, int, str]:
    """Return `(integrity_rid, uiaccess, win32_err, exe_basename)` for `pid` (or current process when `pid is None`)."""
    if sys.platform != "win32":
        return (None, False, 0, "")
    kernel32, advapi32, _, _, use_le = _get_uipi_dlls()
    if kernel32 is None or advapi32 is None:
        return (None, False, 0, "")
    if not all(hasattr(kernel32, fn) for fn in ("OpenProcess", "CloseHandle", "GetCurrentProcess")) or not hasattr(advapi32, "OpenProcessToken"):
        return (None, False, 0, "")

    close_proc = False
    if pid is None:
        hproc = kernel32.GetCurrentProcess()
    else:
        hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not hproc:
            err = _last_win32_error(kernel32, use_le, ERROR_ACCESS_DENIED)
            return (None, False, err, "")
        close_proc = True

    exe_name = ""
    htok = ctypes.c_void_p(0)
    try:
        if hasattr(kernel32, "QueryFullProcessImageNameW"):
            buf_len = ctypes.c_uint32(260)
            name_buf = ctypes.create_unicode_buffer(260)
            if kernel32.QueryFullProcessImageNameW(hproc, 0, name_buf, ctypes.byref(buf_len)):
                raw_path = name_buf.value.strip()
                if raw_path:
                    exe_name = raw_path.replace("\\", "/").rsplit("/", 1)[-1]
        if not advapi32.OpenProcessToken(hproc, TOKEN_QUERY, ctypes.byref(htok)):
            err = _last_win32_error(kernel32, use_le, ERROR_ACCESS_DENIED)
            return (None, False, err, exe_name)
        rid, uiaccess, err = _read_token_integrity_and_uiaccess(
            htok.value,
            kernel32=kernel32,
            advapi32=advapi32,
            use_ctypes_last_error=use_le,
        )
        return (rid, uiaccess, err, exe_name)
    finally:
        if htok.value:
            kernel32.CloseHandle(htok.value)
        if close_proc and hproc:
            kernel32.CloseHandle(hproc)


def is_windows_admin_or_high_integrity() -> bool:
    """Return True when running on Windows at High/System integrity (or with UIAccess=1)."""
    if sys.platform != "win32":
        return False
    rid, uiaccess, _, _ = get_process_integrity_info(None)
    if uiaccess:
        return True
    return rid is not None and rid >= SECURITY_MANDATORY_HIGH_RID


def relaunch_windows_as_admin(executable: str | None = None, args: list[str] | None = None) -> bool:
    """Prompt Windows UAC (`ShellExecuteW(..., 'runas', ...)`) to relaunch MiniSkydive elevated."""
    if sys.platform != "win32":
        return False
    _, _, _, shell32, _ = _get_uipi_dlls()
    if shell32 is None or not hasattr(shell32, "ShellExecuteW"):
        return False
    exe = executable or sys.executable
    arg_list = list(sys.argv) if args is None else list(args)
    params = subprocess.list2cmdline(arg_list) if arg_list else ""
    rc = int(shell32.ShellExecuteW(None, "runas", exe, params, None, 1) or 0)
    return rc > 32


def check_windows_uipi_target(px: int | None = None, py: int | None = None) -> tuple[bool, str]:
    """Check whether Windows UIPI would silently block `SendInput` to the target child/root window.

    Checks both the hit child window (`WindowFromPoint`) and its top-level root window (`GetAncestor(..., GA_ROOT)`),
    or the active foreground window for pure keyboard input when `(px, py)` is omitted.
    """
    if sys.platform != "win32":
        return (True, "")
    _, _, user32, _, _ = _get_uipi_dlls()
    if user32 is None or not hasattr(user32, "GetWindowThreadProcessId"):
        return (True, "")

    self_rid, self_uiaccess, _, _ = get_process_integrity_info(None)
    if self_uiaccess or self_rid is None or self_rid >= SECURITY_MANDATORY_HIGH_RID:
        return (True, "")

    hwnds: list[int] = []
    if px is not None and py is not None and hasattr(user32, "WindowFromPoint"):
        h_hit = int(user32.WindowFromPoint(_POINT(int(px), int(py))) or 0)
        if h_hit:
            hwnds.append(h_hit)
    elif hasattr(user32, "GetForegroundWindow"):
        h_fg = int(user32.GetForegroundWindow() or 0)
        if h_fg:
            hwnds.append(h_fg)

    if hwnds and hasattr(user32, "GetAncestor"):
        h_root = int(user32.GetAncestor(hwnds[0], GA_ROOT) or 0)
        if h_root and h_root not in hwnds:
            hwnds.append(h_root)

    my_pid = os.getpid()
    seen_pids: set[int] = set()
    for hwnd in hwnds:
        pid_val = ctypes.c_uint32(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
        pid = int(pid_val.value)
        if not pid or pid == my_pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        t_rid, _, err, exe_name = get_process_integrity_info(pid)
        blocked = (err == ERROR_ACCESS_DENIED) or (t_rid is not None and t_rid > self_rid)
        if blocked:
            title = ""
            if hasattr(user32, "GetWindowTextW"):
                tbuf = ctypes.create_unicode_buffer(128)
                if user32.GetWindowTextW(hwnd, tbuf, 128) > 0:
                    title = tbuf.value.strip()
            target_desc = exe_name or title or f"pid={pid}"
            if exe_name and title and exe_name.lower() not in title.lower():
                target_desc = f"{exe_name} ({title})"
            t_lbl = "High/Admin (access denied)" if err == ERROR_ACCESS_DENIED and t_rid is None else _integrity_label(t_rid)
            return (
                False,
                f"Windows UIPI blocked: target window '{target_desc}' runs at {t_lbl}, "
                f"higher than MiniSkydive ({_integrity_label(self_rid)}, UIAccess=0). "
                "Please take over this step manually or click 'Restart as Admin' in Settings.",
            )
    return (True, "")


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32),
        ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32),
        ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16),
        ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32),
        ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32),
        ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", ctypes.c_uint32 * 3),
    ]


_DPI_INITIALIZED = False


def enable_windows_dpi_awareness() -> None:
    """Enable Per-Monitor DPI Awareness v2 on Windows so physical pixels == SendInput coordinates."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED or sys.platform != "win32":
        return
    _DPI_INITIALIZED = True
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4 & ((1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1))):
                return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
    except Exception:
        pass


def get_windows_primary_bounds() -> tuple[int, int, int, int]:
    """Return `(0, 0, width, height)` of the primary Windows display in physical pixels."""
    if sys.platform != "win32":
        sim = os.environ.get("MINISKYDIVE_PRIMARY_BOUNDS", "").strip().lower()
        if "x" in sim:
            try:
                sw, sh = (int(p) for p in sim.split("x", 1))
                if sw > 0 and sh > 0:
                    return (0, 0, sw, sh)
            except Exception:
                pass
        return (0, 0, 1920, 1080)
    enable_windows_dpi_awareness()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    w = max(1, int(user32.GetSystemMetrics(SM_CXSCREEN)))
    h = max(1, int(user32.GetSystemMetrics(SM_CYSCREEN)))
    return (0, 0, w, h)


def get_windows_virtual_bounds() -> tuple[int, int, int, int]:
    """Return `(vx, vy, vw, vh)` across the entire Windows virtual desktop."""
    if sys.platform != "win32":
        return get_windows_primary_bounds()
    enable_windows_dpi_awareness()
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    vx = int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    if vw <= 0 or vh <= 0:
        return get_windows_primary_bounds()
    return (vx, vy, vw, vh)


class WindowsMonitor(NamedTuple):
    bounds: tuple[int, int, int, int]  # x, y, width, height on the virtual desktop. Left of or above the primary: negative
    work: tuple[int, int, int, int]  # left, top, right, bottom without the taskbar


class _MonitorInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("bounds", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]


def get_windows_monitors() -> list[WindowsMonitor]:
    """Every display, the primary one first and the others from left to right."""
    found: list[tuple[bool, WindowsMonitor]] = []

    def visit(handle: int, _hdc: int, _rect: int, _param: int) -> bool:
        info = _MonitorInfo(ctypes.sizeof(_MonitorInfo))
        if user32.GetMonitorInfoW(wintypes.HMONITOR(handle), ctypes.byref(info)):
            b, w = info.bounds, info.work
            found.append((not info.flags & 1, WindowsMonitor(  # MONITORINFOF_PRIMARY
                (b.left, b.top, b.right - b.left, b.bottom - b.top), (w.left, w.top, w.right, w.bottom))))
        return True

    if sys.platform == "win32":
        enable_windows_dpi_awareness()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        with suppress(AttributeError):
            user32.EnumDisplayMonitors(None, None, ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
                wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.c_void_p, wintypes.LPARAM)(visit), 0)
    if not found:
        x, y, w, h = get_windows_primary_bounds()
        return [WindowsMonitor((x, y, w, h), (x, y, x + w, y + h))]
    return [monitor for _, monitor in sorted(found)]


def windows_monitor_at(x: float, y: float) -> WindowsMonitor:
    """The display at a point of the desktop, or the nearest one."""
    def away(monitor: WindowsMonitor) -> float:
        left, top, w, h = monitor.bounds
        return max(left - x, 0, x - left - w + 1) ** 2 + max(top - y, 0, y - top - h + 1) ** 2

    return min(get_windows_monitors(), key=away)


def windows_front_bounds() -> tuple[int, int, int, int] | None:
    """The display with the window that is in front. None: that is the bare desktop, or MiniSkydive itself."""
    if sys.platform != "win32":
        return None
    user32, rect, name = ctypes.windll.user32, wintypes.RECT(), ctypes.create_unicode_buffer(32)  # type: ignore[attr-defined]
    front = wintypes.HWND(user32.GetForegroundWindow())
    user32.GetClassNameW(front, name, 32)

    def program(window: wintypes.HWND) -> int:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
        return pid.value

    # The user has just typed into the floating bar. It is not marked itself, but other windows of the app always are
    if any(user32.GetPropW(wintypes.HWND(own), _OVERLAY_PROP) and program(wintypes.HWND(own)) == program(front) for own in _windows_to_skip()):
        return None
    if name.value in ("Progman", "WorkerW") or user32.IsIconic(front) or not user32.GetWindowRect(front, ctypes.byref(rect)):
        return None
    return windows_monitor_at((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2).bounds


def windows_locked() -> bool:
    """Whether the lock screen covers the user's desktop. Where that cannot be told, it does not."""
    if sys.platform != "win32":
        return False
    wts = ctypes.WinDLL("wtsapi32")  # type: ignore[attr-defined]
    ask = wts.WTSQuerySessionInformationW
    ask.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
    wts.WTSFreeMemory.argtypes = [ctypes.c_void_p]
    info, size = ctypes.c_void_p(), wintypes.DWORD()
    if not ask(None, 0xFFFFFFFF, 25, ctypes.byref(info), ctypes.byref(size)):  # this session, WTSSessionInfoEx
        return False
    # WTSINFOEXW: its level, padding, then the id, the state and the flags of the session. 0 = locked, 1 = not, -1 = unknown
    level, _, _, _, flags = ctypes.cast(info, ctypes.POINTER(ctypes.c_int * 5)).contents
    wts.WTSFreeMemory(info)
    return level == 1 and flags == 0


def seconds_since_input() -> float:
    """Since the mouse or a key was last used on this PC, by the user or by an agent."""
    if sys.platform != "win32":
        return 0.0
    last = (wintypes.DWORD * 2)(8, 0)  # LASTINPUTINFO
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last))  # type: ignore[attr-defined]
    return ((ctypes.windll.kernel32.GetTickCount() - last[1]) % 2**32) / 1000.0  # type: ignore[attr-defined]


def check_windows_permissions() -> dict[str, Any]:
    """Report Windows Win32 availability and primary screen dimensions."""
    info: dict[str, Any] = {
        "platform": sys.platform,
        "win32_available": sys.platform == "win32",
        "screen_recording": False,
        "accessibility": False,
        "logical_width": None,
        "logical_height": None,
    }
    if sys.platform != "win32":
        return info
    try:
        _, _, w, h = get_windows_primary_bounds()
        info["screen_recording"] = True
        info["accessibility"] = True
        info["logical_width"] = float(w)
        info["logical_height"] = float(h)
    except Exception as exc:
        info["win32_error"] = str(exc)
    return info


def calculator_in_front() -> bool:
    """Whether what is typed now goes to the Calculator of Windows."""
    user32 = _get_uipi_dlls()[2]
    front = user32.GetForegroundWindow() if user32 is not None and hasattr(user32, "GetForegroundWindow") else None
    if not front:
        return False
    # A packaged app is in the frame of another process
    user32.FindWindowExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p]
    user32.FindWindowExW.restype = ctypes.c_void_p
    for hwnd in (front, user32.FindWindowExW(front, None, "Windows.UI.Core.CoreWindow", None)):
        pid = ctypes.c_uint32(0)
        if hwnd and user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            if get_process_integrity_info(pid.value)[3].lower() in ("calculatorapp.exe", "calculator.exe", "win32calc.exe"):
                return True
    return False


def recent_synthetic_esc(window_s: float = 0.20) -> bool:
    return (time.monotonic() - _LAST_SYNTHETIC_ESC_AT) <= window_s


def _grab_display(bounds: tuple[int, int, int, int], shrink: int = 1) -> Image.Image:
    """Copy a display with GDI, keeping one pixel in `shrink` each way."""
    x, y, w, h = bounds
    out_w, out_h = max(1, w // shrink), max(1, h // shrink)
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]
    hdc_screen = user32.GetDC(0)
    if not hdc_screen:
        raise RuntimeError("Win32 GetDC(0) failed (desktop may be locked / UAC secure desktop active)")
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    bmi = _BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = out_w
    bmi.bmiHeader.biHeight = -out_h  # negative = top-down DIB
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB
    bits_ptr = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(
        hdc_mem,
        ctypes.byref(bmi),
        DIB_RGB_COLORS,
        ctypes.byref(bits_ptr),
        None,
        0,
    )
    if not hbmp or not bits_ptr.value:
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)
        raise RuntimeError("Win32 CreateDIBSection failed")
    old_obj = gdi32.SelectObject(hdc_mem, hbmp)
    try:
        if shrink == 1:
            ok = gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, x, y, SRCCOPY | CAPTUREBLT)
        else:
            gdi32.SetStretchBltMode(hdc_mem, 3)  # COLORONCOLOR: skip pixels instead of averaging them
            ok = gdi32.StretchBlt(hdc_mem, 0, 0, out_w, out_h, hdc_screen, x, y, w, h, SRCCOPY)
        if not ok:
            raise RuntimeError("Win32 BitBlt failed")
        buf_bytes = ctypes.string_at(bits_ptr.value, out_w * out_h * 4)
        return Image.frombuffer("RGBA", (out_w, out_h), buf_bytes, "raw", "BGRA", 0, 1).convert("RGB")
    finally:
        gdi32.SelectObject(hdc_mem, old_obj)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)


_OVERLAY_PROP = "MiniSkydiveOverlay"
_CHECKED_PX = 8  # `follow` has found its thing where it was named, and that place has been checked already
_MAX_SKIPPED_WINDOWS = 24  # MagSetWindowFilterList refuses a longer list
_overlay_affinity = 0


def mark_overlay_window(hwnd: int) -> None:
    """Leave a window out of the agent's own screenshots. `show_overlays_to_recorders` decides about all others."""
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    user32.SetPropW(wintypes.HWND(hwnd), _OVERLAY_PROP, wintypes.HANDLE(1))
    if _overlay_affinity:
        user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), _overlay_affinity)


def show_overlays_to_recorders(visible: bool) -> None:
    """Show or hide this process's marked windows, open and future ones, in OBS and screen sharing."""
    global _overlay_affinity
    _overlay_affinity = 0 if visible else 0x11  # WDA_NONE, WDA_EXCLUDEFROMCAPTURE
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]

    def visit(hwnd: int, _param: int) -> bool:
        if user32.GetPropW(wintypes.HWND(hwnd), _OVERLAY_PROP):
            user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), _overlay_affinity)  # refused for other processes
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)  # type: ignore[attr-defined]


def _windows_to_skip() -> list[int]:
    """Visible marked windows of any process, topmost first: the brain and the client can both take the screenshot.

    Empty without any. Otherwise led by the windows other programs protect from capture, as a magnifier may show them.
    """
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    marked: list[int] = []
    protected: list[int] = []

    def visit(hwnd: int, _param: int) -> bool:
        window, affinity = wintypes.HWND(hwnd), wintypes.DWORD()
        if user32.IsWindowVisible(window):
            if user32.GetPropW(window, _OVERLAY_PROP):
                marked.append(hwnd)
            elif user32.GetWindowDisplayAffinity(window, ctypes.byref(affinity)) and affinity.value:
                protected.append(hwnd)
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit), 0)  # type: ignore[attr-defined]
    return protected + marked if marked else []


class _MagImageHeader(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint),
        ("height", ctypes.c_uint),
        ("format", ctypes.c_byte * 16),
        ("stride", ctypes.c_uint),
        ("offset", ctypes.c_uint),
        ("cbSize", ctypes.c_size_t),
    ]


class _Magnifier(threading.Thread):
    """Screenshots without chosen windows, through magnifier controls that are never shown.

    Creating the first one takes 0.1 s or more, so they are kept: one for each size, as Windows crashes the process when
    a control that was used is resized. It also crashes for a picture that spans displays, and a second thread like this
    gets no pictures. Only the thread that created a control may use it, and that thread has to pump messages, or other
    programs that broadcast a message would wait for it.
    """

    _WM_APP = 0x8000

    def __init__(self) -> None:
        super().__init__(name="overlay-free-capture", daemon=True)
        self.jobs: queue.SimpleQueue[tuple[Future[Image.Image], tuple[int, int, int, int], list[int]]] = queue.SimpleQueue()
        self.ready = threading.Event()
        self.start()

    def grab(self, bounds: tuple[int, int, int, int], skip: list[int]) -> Image.Image:
        """`bounds`: of one display."""
        self.ready.wait(3)
        job: Future[Image.Image] = Future()
        self.jobs.put((job, bounds, skip))
        post = ctypes.windll.user32.PostThreadMessageW  # type: ignore[attr-defined]
        if not self.is_alive() or not post(self.native_id, self._WM_APP, 0, 0):
            raise RuntimeError("The magnifier thread is not running")
        return job.result(1)

    def run(self) -> None:
        user = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
        try:
            mag = ctypes.WinDLL("magnification")  # type: ignore[attr-defined]
            user.CreateWindowExW.restype = wintypes.HWND
            if not mag.MagInitialize():
                return
            shot: list[Image.Image] = []

            def scaled(_hwnd, src, header, _dst, _dst_header, _unclipped, _clipped, _dirty) -> bool:
                data = ctypes.string_at(src + header.offset, header.stride * header.height)
                shot.append(Image.frombuffer("RGB", (header.width, header.height), data, "raw", "BGRX", header.stride, 1))
                return True

            callback = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
                wintypes.BOOL, wintypes.HWND, ctypes.c_void_p, _MagImageHeader, ctypes.c_void_p, _MagImageHeader,
                wintypes.RECT, wintypes.RECT, wintypes.HANDLE)(scaled)

            @lru_cache(maxsize=None)
            def control_for(w: int, h: int) -> Any:
                # LAYERED | TOOLWINDOW | NOACTIVATE, popup, not visible
                host = user.CreateWindowExW(0x08080080, "Static", "", 0x80000000, 0, 0, 1, 1, None, None, None, None)
                control = wintypes.HWND(user.CreateWindowExW(
                    0, "Magnifier", "", 0x50000000, 0, 0, w, h, wintypes.HWND(host), None, None, None))
                mag.MagSetImageScalingCallback(control, callback)
                return control
        finally:
            self.ready.set()

        msg = wintypes.MSG()
        while user.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.hWnd or msg.message != self._WM_APP:
                user.DispatchMessageW(ctypes.byref(msg))
                continue
            job, (x, y, w, h), skip = self.jobs.get()
            shot.clear()
            control = control_for(w, h)
            if (mag.MagSetWindowFilterList(control, 0, len(skip), (wintypes.HWND * len(skip))(*skip))  # 0: exclude
                    and mag.MagSetWindowSource(control, wintypes.RECT(x, y, x + w, y + h)) and shot and shot[0].size == (w, h)):
                job.set_result(shot[0])
            else:
                job.set_exception(RuntimeError("The magnifier returned no picture"))


_magnifier = lru_cache(maxsize=1)(_Magnifier)


def _grab_without_overlays(bounds: tuple[int, int, int, int]) -> Image.Image | None:
    """A display without the marked windows. None = none is open, or they cannot be left out."""
    rgb: Image.Image | None = None
    try:
        for _ in range(3):
            rgb, skip = None, _windows_to_skip()
            if not skip:
                break
            # shortcut: past 24 windows the lowest ones stay in the picture. Join labels too if so many show up at once
            rgb = _magnifier().grab(bounds, skip[:_MAX_SKIPPED_WINDOWS])
            if set(_windows_to_skip()) <= set(skip):  # Otherwise a new stroke or caption may have slipped in
                break
    except Exception:  # A picture with our own overlay in it beats none
        return None
    return rgb


def _display(bounds: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    """`bounds`, or the primary display if there is none (any more) with these."""
    return bounds if bounds and any(m.bounds == bounds for m in get_windows_monitors()) else get_windows_primary_bounds()


def capture_windows_thumbnail(bounds: tuple[int, int, int, int] | None = None, mode: str = "L") -> Image.Image:
    """Quarter-size copy of a display, grayscale unless `mode` is "RGB" (None = the primary one), to notice changes: much cheaper than a screenshot.

    Without our own captions and drawings: one that appears just then is not the result of a click.
    """
    if sys.platform != "win32":
        raise RuntimeError("capture_windows_thumbnail is only available on Windows")
    enable_windows_dpi_awareness()
    bounds = _display(bounds)
    whole = _grab_without_overlays(bounds)
    if whole is None:
        return _grab_display(bounds, shrink=4).convert(mode)
    return whole.resize((whole.width // 4, whole.height // 4), Image.Resampling.NEAREST).convert(mode)


def capture_windows_screen(
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 65,
    seq: int = 0,
    edit: Callable[[Image.Image], Image.Image] | None = None,
    bounds: tuple[int, int, int, int] | None = None,
    hide_secrets: bool = True,
) -> ScreenFrame:
    """Capture one Windows display via `mss` (if installed) or native Win32 GDI `BitBlt`.

    `edit` changes the scaled picture, once secrets are hidden in it. `bounds`: of the display, None = the primary one.
    `hide_secrets`: without passwords and card numbers, as every picture for an AI or the disk has to be if the user wants that.
    """
    if sys.platform != "win32" and os.environ.get("MINISKYDIVE_ALLOW_MSS_SIM") != "1":
        raise RuntimeError("capture_windows_screen is only available on Windows")
    enable_windows_dpi_awareness()

    display = _display(bounds)

    def take() -> Image.Image:
        rgb = _grab_without_overlays(display)
        try:
            if rgb is None:
                import mss  # type: ignore[import-not-found]

                with mss.mss() as sct:
                    raw = sct.grab(dict(zip(("left", "top", "width", "height"), display)))
                    rgb = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        except Exception:
            rgb = None

        if rgb is None:
            rgb = _grab_display(display)
        return rgb

    def shrink(rgb: Image.Image) -> Image.Image:
        pw, ph = rgb.size
        longest = max(pw, ph)
        if 0 < max_edge < longest:
            scale = max_edge / float(longest)
            rgb = rgb.resize((max(2, int(round(pw * scale))), max(2, int(round(ph * scale)))), Image.Resampling.BILINEAR)
        return rgb

    if hide_secrets:
        from .secret_cover import cover  # which needs this module

        rgb = cover(take, shrink, display)
    else:
        rgb = shrink(take())
    if edit is not None:
        rgb = edit(rgb.copy())  # `cover` keeps the other one to compare with

    out_buf = io.BytesIO()
    rgb.save(out_buf, format="JPEG", quality=max(20, min(95, int(jpeg_quality))), optimize=True)
    return ScreenFrame(jpeg_bytes=out_buf.getvalue(), width=rgb.width, height=rgb.height, seq=seq, bounds=display)


def map_windows_coords(
    x: int | float,
    y: int | float,
    *,
    frame: ScreenFrame | None,
    primary_bounds: tuple[int, int, int, int],
    coord_space: str = "pixel",
) -> tuple[int, int]:
    """Map model coordinates (`0..frame.width` or `0..1000`) to pixels of the display on `frame`, or else the primary one."""
    ox, oy, pw, ph = frame.bounds if frame is not None and frame.bounds else primary_bounds
    pw, ph = max(1, pw), max(1, ph)
    if coord_space == "pixel" and frame is not None and frame.width > 0 and frame.height > 0:
        # The wire protocol maps 1000 to the last pixel, not the frame extent.
        # Use the same inclusive interval on both sides so 1:1 maps are exact.
        nx = max(0.0, min(1.0, float(x) / max(1, frame.width - 1)))
        ny = max(0.0, min(1.0, float(y) / max(1, frame.height - 1)))
    elif coord_space == "pixel":
        return (
            ox + max(0, min(pw - 1, int(round(float(x))))),
            oy + max(0, min(ph - 1, int(round(float(y))))),
        )
    else:
        nx = max(0.0, min(1.0, float(x) / 1000.0))
        ny = max(0.0, min(1.0, float(y) / 1000.0))
    return (
        ox + max(0, min(pw - 1, int(round(nx * (pw - 1))))),
        oy + max(0, min(ph - 1, int(round(ny * (ph - 1))))),
    )


def normalize_to_win32_absolute(
    px: int,
    py: int,
    virtual_bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Convert virtual-desktop pixel `(px, py)` into `0..65535` `MOUSEEVENTF_VIRTUALDESK` coordinates."""
    vx, vy, vw, vh = virtual_bounds
    vw, vh = max(2, vw), max(2, vh)
    ax = int(round(((px - vx) * 65535.0) / float(vw - 1)))
    ay = int(round(((py - vy) * 65535.0) / float(vh - 1)))
    return (max(0, min(65535, ax)), max(0, min(65535, ay)))


def scroll_pixels_to_ticks(delta_pixels: int) -> int:
    """Convert a protocol pixel scroll delta into Windows wheel notches (1..20).

    Mirrors the Linux executor's pixel->tick mapping (`agent/prompts.py` defines `scroll X Y DX DY`
    in pixels). Small deltas (<= 20) are treated as one notch per unit; larger pixel deltas are
    converted at ~60 px per notch and capped at 20 notches per event.
    """
    n = abs(int(delta_pixels))
    if n == 0:
        return 0
    return max(1, min(20, n if n <= 20 else max(1, n // 60)))


def resolve_windows_vk(key_name: str, *, in_combo: bool = False) -> int | None:
    """Resolve a key name into a Win32 Virtual-Key code (`VK_*`)."""
    k = key_name.strip().lower()
    if not k:
        return None
    # On Windows, models often emit `cmd+c`/`cmd+v`/`cmd+a` out of habit; map `cmd`/`command` in combos
    # to `VK_CONTROL` unless it is a Windows-shell shortcut (`cmd+d`, `cmd+e`), while standalone `cmd` opens Start.
    if k in ("cmd", "command"):
        return 0x11 if in_combo else 0x5B
    if k in WINDOWS_VK:
        return WINDOWS_VK[k]
    if len(k) == 1 and "a" <= k <= "z":
        return ord(k.upper())
    if len(k) == 1 and "0" <= k <= "9":
        return ord(k)
    return None


# Programs that show the windows of others: started on their own they open nothing, or something else
_HOSTS = {"applicationframehost.exe", "java.exe", "javaw.exe", "python.exe", "pythonw.exe", "mshta.exe", "wscript.exe",
          "rundll32.exe", "mmc.exe", "msedgewebview2.exe"}


def _program_of(pid: int) -> tuple[str, str]:
    """The path of a process, and what starts it if it is a packaged app, which its path does not."""
    kernel32 = _get_uipi_dlls()[0]
    process = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not process:
        return "", ""
    try:
        path, app = ctypes.create_unicode_buffer(1024), ctypes.create_unicode_buffer(256)
        kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(ctypes.c_uint32(1024)))
        packaged = kernel32.GetApplicationUserModelId(ctypes.c_void_p(process), ctypes.byref(ctypes.c_uint32(256)), app) == 0
        return path.value, f"shell:AppsFolder\\{app.value}" if packaged else ""
    finally:
        kernel32.CloseHandle(process)


def _program_at(px: int, py: int) -> str:
    """What starts the program whose window is at this point of the desktop. ValueError: nothing does."""
    user32 = _get_uipi_dlls()[2]
    window = user32.GetAncestor(user32.WindowFromPoint(_POINT(px, py)), GA_ROOT)
    kind, pid = ctypes.create_unicode_buffer(64), ctypes.c_uint32()
    user32.GetClassNameW(wintypes.HWND(window), kind, 64)
    if not window or kind.value in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
        raise ValueError("there is no app at that point, only the desktop or the taskbar")
    if kind.value == "ApplicationFrameWindow":  # a packaged app is in the frame of another process
        user32.FindWindowExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p]
        user32.FindWindowExW.restype = ctypes.c_void_p
        window = user32.FindWindowExW(window, None, "Windows.UI.Core.CoreWindow", None) or window
    user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
    path, packaged = _program_of(pid.value)
    if user32.GetPropW(wintypes.HWND(window), _OVERLAY_PROP) or os.path.dirname(path) == os.path.dirname(_program_of(os.getpid())[0]):
        raise ValueError("MiniSkydive's own window is over that point: take another point of the app")
    if packaged:
        return packaged
    name = os.path.basename(path)
    if not name or name.lower() in _HOSTS:
        raise ValueError(f"the program behind that window ({name or 'unknown'}) does not open it: give the app's name in the Start menu instead")
    # Some programs move to a new folder with every update, and their shortcut goes along
    stem = Path(path).stem.lower()
    return next((str(lnk) for lnk in _windows_shortcuts() if lnk.stem.lower() == stem), path)


def quick_open_target(args: dict[str, Any], frame: ScreenFrame | None, coord_space: str) -> str:
    """What `quick_open` is to save: a point on the screenshot, an app's name or a web address, as something that opens by itself.

    Raises ValueError with what the model can do about it.
    """
    if "x" in args:
        if sys.platform != "win32" or frame is None:
            raise ValueError("there is no screen to point at: give the app's name or a web address")
        enable_windows_dpi_awareness()
        bounds = getattr(frame, "bounds", None) or get_windows_primary_bounds()  # a frame says which monitor it shows once it can be another one
        return _program_at(*map_windows_coords(args["x"], args["y"], frame=frame, primary_bounds=bounds, coord_space=coord_space))
    what = str(args.get("text", "")).strip()
    if re.match(r"https?://[^\s/\"]+\S*$", what, re.IGNORECASE):
        return what
    if re.fullmatch(r"(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?", what, re.IGNORECASE) and not what.lower().endswith((".exe", ".lnk")):
        return "https://" + what
    if re.search(r"[\\/:]", what):
        raise ValueError("only an app's name in the Start menu, a point in its open window, or an http(s) address")
    alias = WINDOWS_APP_ALIASES.get(what.lower(), "")
    if alias.endswith(":"):  # ms-settings:
        return alias
    names = {"".join(name.lower().split()) for name in (what, alias) if name}
    links = {lnk.stem: str(lnk) for lnk in _windows_shortcuts()}
    if exact := next((path for stem, path in links.items() if "".join(stem.lower().split()) in names), None):
        return exact
    if alias and (path := shutil.which(alias)) and path.lower().endswith(".exe"):  # a .cmd would show a console window
        return path
    # "KakaoTalk" is what 카카오톡.lnk starts: the file has the path in it, in one of two encodings
    starts = [f"\\{name}.exe".encode(code) for name in names for code in ("utf-16-le", "latin-1") if name.isascii()]
    for path in sorted(links.values(), key=len):
        with suppress(OSError):
            if any(exe in Path(path).read_bytes().lower() for exe in starts):
                return path
    like = sorted((stem for stem in links if any(name in "".join(stem.lower().split()) for name in names)), key=len)[:6]
    raise ValueError(
        f"no app in the Start menu is called exactly {what!r}. " + (f"There is: {', '.join(like)}. " if like else "")
        + "If its window is open, give a point in it instead: `quick_open \"NAME\" X Y`"
    )


def _windows_shortcuts() -> Iterator[Path]:
    """The `.lnk` files of the Start Menu and the desktop."""
    for root in (
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("USERPROFILE", "")) / "Desktop",
    ):
        if root.is_dir():
            with suppress(OSError):
                yield from root.rglob("*.lnk")


def _find_windows_shortcut(name: str) -> str | None:
    """Search Windows Start Menu `.lnk` entries and common Program Files directories."""
    target_low = name.strip().lower()
    if not target_low:
        return None
    best_partial: str | None = None
    for lnk in _windows_shortcuts():
        stem = lnk.stem.lower()
        if stem == target_low:
            return str(lnk)
        if best_partial is None and target_low in stem:
            best_partial = str(lnk)
    return best_partial


def users_browser(what: str = "https") -> str:
    """The program that shows the user's web pages, or "" if it is not known how this one opens a window.
    `what`: ".html" for the one that shows such files."""
    size = wintypes.DWORD(1024)
    exe = ctypes.create_unicode_buffer(size.value)
    # ASSOCSTR_EXECUTABLE
    if ctypes.windll.shlwapi.AssocQueryStringW(0, 2, what, "open", exe, ctypes.byref(size)):  # type: ignore[attr-defined]
        return ""
    known = ("chrome.exe", "msedge.exe", "whale.exe", "brave.exe", "opera.exe", "vivaldi.exe", "firefox.exe")
    return exe.value if os.path.basename(exe.value).lower() in known else ""


def is_page_file(target: str) -> bool:
    """Whether it is an HTML file that the user's browser shows, and not an editor. It need not be there."""
    return bool(_PAGE_FILE.match(target)) and users_browser(".html") == users_browser()


def _is_gone(url: str) -> bool:
    """Whether it is an HTML file that does not exist. Windows tells that, and a browser only shows it."""
    path = url2pathname(re.split("[?#]", url)[0][5:]) if url.lower().startswith("file:") else url
    return bool(_PAGE_FILE.match(url)) and not os.path.isfile(path)


def open_in_new_window(url: str) -> bool:
    """Show a web page in a window of its own, in the user's browser. False = it is not known how this browser does that, or the page is gone."""
    if not (exe := users_browser()) or _is_gone(url):
        return False
    subprocess.Popen([exe, "-new-window" if exe.lower().endswith("firefox.exe") else "--new-window", url])
    return True


def open_in_front_window(url: str) -> bool:
    """Show a web page in a tab of that window of the user's browser that was in front last. False = the browser is not known, or the page is gone."""
    if not (exe := users_browser()) or _is_gone(url):
        return False
    subprocess.Popen([exe, url])
    return True


async def _start(target: str) -> None:
    """Have Windows open `target` with the app it is for.

    `os.startfile` may return only once the user has answered a question of Windows, such as which app to use. It gets a
    thread of its own: on the event loop everything would stand still meanwhile, and the shared threads, which speech
    recognition needs too, would be used up."""
    # Windows may ask that about a page on this PC although it has a browser for it
    if is_page_file(target) and await asyncio.to_thread(open_in_front_window, target):
        return
    opened: Future[None] = Future()
    opened.set_running_or_notify_cancel()  # so that giving up below does not cancel it

    def run() -> None:
        try:
            opened.set_result(os.startfile(target))  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"[OPEN] {type(exc).__name__}", flush=True)  # it may come too late for the answer
            opened.set_exception(exc)

    threading.Thread(target=run, name="startfile", daemon=True).start()
    try:
        await asyncio.wait_for(asyncio.wrap_future(opened), _OPENING_S)
    except TimeoutError:  # what it asks comes to the front like any other window that was opened
        print("[OPEN] Windows is still opening it, or asks the user something", flush=True)


class WindowsExecutor:
    """Real Windows 10/11 desktop executor via Win32 `SendInput`."""

    def __init__(self, *, app_open_wait_ms: int = 200, coord_space: str = "pixel") -> None:
        self.app_open_wait_ms = app_open_wait_ms
        self.coord_space = coord_space
        self._running: set[threading.Event] = set()
        self._following: tuple[threading.Event, threading.Thread] | None = None
        self.may_press: Callable[[tuple[int, int]], str | None] | None = None  # why `follow` must not press at a point of the desktop

    def let_go(self) -> None:
        """End a `press KEY MS` or `rhythm` that is still going on. All its keys come up."""
        for let_go in list(self._running):
            let_go.set()

    @property
    def follows(self) -> bool:
        """Whether a `follow` holds the mouse button now."""
        return self._following is not None and self._following[1].is_alive()

    def stop_following(self) -> None:
        if self._following is not None:
            (stop, hand), self._following = self._following, None
            stop.set()
            hand.join(2.0)

    def _follow(self, spot: tuple[int, int], frame: ScreenFrame | None, bounds: tuple[int, int, int, int], let_go: threading.Event) -> None:
        """Press what the screenshot shows at `spot`, wherever it is now, and keep the pointer on it. Returns once it is pressed."""
        import numpy as np

        from .follow import follow
        from .windows_rhythm import _Pen, _Window

        if frame is None or not frame.jpeg_bytes:
            raise RuntimeError("there is no screenshot that shows what to follow")
        seen = np.asarray(Image.open(io.BytesIO(frame.jpeg_bytes)).convert("RGB"))[..., ::-1]
        x, y, width, height = bounds
        place = ((spot[0] - x) * seen.shape[1] / width, (spot[1] - y) * seen.shape[0] / height)
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        front = user32.GetForegroundWindow()
        stop, pressed, wrong, may_press = threading.Event(), threading.Event(), list[str](), self.may_press

        class Pen(_Pen):
            def down(self, x: float, y: float) -> None:
                at = round(bounds[0] + x), round(bounds[1] + y)
                if may_press and max(abs(at[0] - spot[0]), abs(at[1] - spot[1])) > _CHECKED_PX and (why := may_press(at)):
                    raise RuntimeError(why)
                if not alive():  # that look may have taken a while
                    raise RuntimeError("stopped before it was pressed")
                super().down(x, y)
                pressed.set()

        def alive() -> bool:
            return not stop.is_set() and threading.main_thread().is_alive() and user32.GetForegroundWindow() in (front, 0)

        def run() -> None:
            screen = _Window(front, bounds)
            try:
                follow(screen.look, Pen(screen.corner), seen, place, alive)
            except Exception as exc:
                # shortcut: once it is pressed, nobody is told that it was lost; the next screenshot shows it
                wrong.append(str(exc))
            finally:
                screen.close()

        hand = threading.Thread(target=run, name="follow")
        self._following = (stop, hand)
        hand.start()
        while hand.is_alive() and not pressed.wait(0.01):
            if let_go.is_set():
                self.stop_following()
        if not pressed.is_set():
            self._following = None
            raise RuntimeError(wrong[0] if wrong else "stopped before it was pressed")

    def _send_inputs(self, items: list[_INPUT]) -> None:
        if not items or sys.platform != "win32":
            return
        arr = (_INPUT * len(items))(*items)
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        for item in arr:
            if item.type == INPUT_KEYBOARD and not item.u.ki.dwFlags & KEYEVENTF_UNICODE:
                # A key has its place on the keyboard as well. Without it, browsers give a page no `event.code`, which many games go by
                place = user32.MapVirtualKeyW(item.u.ki.wVk, 4)  # MAPVK_VK_TO_VSC_EX
                # Nothing for the mute key, whose prefix is not sent: it would be a D. 0x54 is PrintScreen with Alt
                item.u.ki.wScan = place if place < 0x100 and place != 0x54 else 0
        sent = user32.SendInput(len(items), arr, ctypes.sizeof(_INPUT))
        if sent == 0:
            raise RuntimeError("Win32 SendInput returned 0 (target window may be running elevated as Administrator)")

    def _mouse_input(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
        inp = _INPUT()
        inp.type = INPUT_MOUSE
        inp.u.mi = _MOUSEINPUT(
            dx=dx,
            dy=dy,
            mouseData=ctypes.c_uint32(data & 0xFFFFFFFF).value,
            dwFlags=flags,
            time=0,
            dwExtraInfo=SYNTHETIC_WIN_TAG,
        )
        return inp

    def _vk_input(self, vk: int, *, up: bool = False) -> _INPUT:
        global _LAST_SYNTHETIC_ESC_AT
        if vk == 0x1B:
            _LAST_SYNTHETIC_ESC_AT = time.monotonic()
        flags = KEYEVENTF_KEYUP if up else 0
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        inp = _INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki = _KEYBDINPUT(
            wVk=vk,
            wScan=0,
            dwFlags=flags,
            time=0,
            dwExtraInfo=SYNTHETIC_WIN_TAG,
        )
        return inp

    def _unicode_inputs(self, text: str) -> list[_INPUT]:
        """Encode arbitrary Unicode (including CJK & surrogate-pair emoji) into `KEYEVENTF_UNICODE` events."""
        events: list[_INPUT] = []
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                events.append(self._vk_input(0x0D, up=False))
                events.append(self._vk_input(0x0D, up=True))
                continue
            if ch == "\t":
                events.append(self._vk_input(0x09, up=False))
                events.append(self._vk_input(0x09, up=True))
                continue
            utf16 = ch.encode("utf-16-le")
            for i in range(0, len(utf16), 2):
                unit = int.from_bytes(utf16[i : i + 2], "little")
                down = _INPUT()
                down.type = INPUT_KEYBOARD
                down.u.ki = _KEYBDINPUT(wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=SYNTHETIC_WIN_TAG)
                up = _INPUT()
                up.type = INPUT_KEYBOARD
                up.u.ki = _KEYBDINPUT(
                    wVk=0,
                    wScan=unit,
                    dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                    time=0,
                    dwExtraInfo=SYNTHETIC_WIN_TAG,
                )
                events.extend((down, up))
        return events

    def _move_abs(self, px: int, py: int) -> None:
        ax, ay = normalize_to_win32_absolute(px, py, get_windows_virtual_bounds())
        self._send_inputs([self._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, ax, ay)])

    def _send_sound_commands(self, vks: list[int]) -> None:
        """Windows drops our keys while a program that runs as administrator is in front. The taskbar takes these all the same."""
        user32 = _get_uipi_dlls()[2]
        taskbar = ctypes.c_void_p(user32.FindWindowW("Shell_TrayWnd", None))
        for vk in vks:
            if not taskbar or not user32.PostMessageW(taskbar, 0x0319, None, ctypes.c_void_p(SOUND_COMMANDS[vk] << 16)):
                raise RuntimeError("the taskbar does not take the volume and media keys")

    def _hold(self, vk: int, ms: int, let_go: threading.Event) -> None:
        """Wait while the keys are down. `vk`, the last of them, repeats: some games move only on every repeat."""
        end = time.perf_counter() + ms / 1000.0
        pause = KEY_REPEAT_DELAY_S
        while not let_go.wait(max(0.0, min(pause, end - time.perf_counter()))) and time.perf_counter() < end:
            self._send_inputs([self._vk_input(vk, up=False)])
            pause = KEY_REPEAT_EVERY_S

    def _play_rhythm(self, args: dict[str, Any], point: Callable[[Any, Any], tuple[int, int]], let_go: threading.Event) -> None:
        """Play a song or a game in a process of its own: next to the app's drawing and listening the keys would come too late."""
        song: dict[str, Any] = {
            "offset": float(args.get("offset") or 0),
            "game": ctypes.windll.user32.GetForegroundWindow(),  # type: ignore[attr-defined]
        }
        if "map" in args:
            song["map"] = args["map"]
        elif "track" in args or "bridge" in args:
            song |= args
        else:
            names = [args["tune"]] if "tune" in args else [str(key) for key, _ in args["cues" if "cues" in args else "lanes"]]
            vks = [resolve_windows_vk(key, in_combo=True) for key in names]
            if None in vks:
                raise RuntimeError(f"unknown key {names[vks.index(None)]!r}")
        if "tune" in args:
            song["tune"] = vks[0]
        elif "cues" in args:
            song |= {"cues": dict(zip(names, vks)), "ask": args["ask"]}
        elif "lanes" in args:
            song |= {
                "xs": [point(x, args["from"])[0] for _, x in args["lanes"]],
                "from": point(0, args["from"])[1],
                "line": point(0, args["line"])[1],
                "vks": vks,
                "skip": args.get("skip"),
            }
        if "x" in args:
            song["start"] = x, y = point(args["x"], args["y"])
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            song["game"] = user32.GetAncestor(user32.WindowFromPoint(_POINT(x, y)), GA_ROOT)  # the click brings it to the front
        if getattr(sys, "frozen", False):  # A one-file build has no Python to start
            from .windows_rhythm import play

            play(song, let_go)
            return
        player = subprocess.Popen(
            [sys.executable, "-m", "skydive_agent.actions.windows_rhythm"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            cwd=Path(__file__).parents[2],  # `-m` looks there first, however this app itself was started
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )
        assert player.stdin and player.stdout
        try:
            player.stdin.write(json.dumps(song) + "\n")
            player.stdin.flush()
            while player.poll() is None and not let_go.wait(0.02) and threading.main_thread().is_alive():
                pass
        finally:
            with suppress(OSError):
                player.stdin.close()  # it lets go of the keys and ends, as it also does when this app is gone
            try:
                player.wait(5.0)
            except subprocess.TimeoutExpired:
                player.kill()
        said = player.stdout.read().strip()
        player.stdout.close()
        if said != "done":
            raise RuntimeError(said or f"the player did not start (exit code {player.returncode})")

    def _exec_win32_sync(self, cmd: ActionCommand, frame: ScreenFrame | None, let_go: threading.Event) -> None:
        enable_windows_dpi_awareness()
        verb = cmd.verb.lower()
        pbounds = get_windows_primary_bounds()
        vbounds = get_windows_virtual_bounds()

        def _pt(rx: Any, ry: Any) -> tuple[int, int]:
            return map_windows_coords(rx, ry, frame=frame, primary_bounds=pbounds, coord_space=self.coord_space)

        def _guard_uipi(tx: int | None = None, ty: int | None = None) -> None:
            allowed, reason = check_windows_uipi_target(tx, ty)
            if not allowed:
                raise WindowsUIPIError(reason)

        if verb not in ("type", "press", "hotkey", "wait"):
            self.stop_following()  # there is only one pointer
        if verb == "follow":
            if cmd.args:
                px, py = _pt(cmd.args["x"], cmd.args["y"])
                _guard_uipi(px, py)
                self._follow((px, py), frame, (frame and frame.bounds) or pbounds, let_go)
            return

        if verb == "move":
            px, py = _pt(cmd.args["x"], cmd.args["y"])
            self._move_abs(px, py)
            return

        if verb == "rhythm":
            _guard_uipi(*(_pt(cmd.args["x"], cmd.args["y"]) if "x" in cmd.args else ()))
            self._play_rhythm(cmd.args, _pt, let_go)
            return

        if verb in ("click", "right_click", "double_click"):
            px, py = _pt(cmd.args["x"], cmd.args["y"])
            _guard_uipi(px, py)
            self._move_abs(px, py)
            time.sleep(0.01)
            btn = "right" if verb == "right_click" else str(cmd.args.get("button", "left")).lower()
            if btn == "right":
                down_f, up_f = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
            elif btn == "middle":
                down_f, up_f = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
            else:
                down_f, up_f = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
            self._send_inputs([self._mouse_input(down_f), self._mouse_input(up_f)])
            if verb == "double_click":
                time.sleep(0.035)
                self._send_inputs([self._mouse_input(down_f), self._mouse_input(up_f)])
            return

        if verb == "mouse_down":
            px, py = _pt(cmd.args["x"], cmd.args["y"])
            _guard_uipi(px, py)
            self._move_abs(px, py)
            self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTDOWN)])
            return

        if verb == "mouse_up":
            px, py = _pt(cmd.args["x"], cmd.args["y"])
            _guard_uipi(px, py)
            self._move_abs(px, py)
            self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTUP)])
            return

        if verb == "drag":
            x1, y1 = _pt(cmd.args["x1"], cmd.args["y1"])
            x2, y2 = _pt(cmd.args["x2"], cmd.args["y2"])
            _guard_uipi(x1, y1)
            self._move_abs(x1, y1)
            time.sleep(0.015)
            self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTDOWN)])
            try:
                steps = 14
                for i in range(1, steps + 1):
                    t = i / float(steps)
                    ix = int(round(x1 + (x2 - x1) * t))
                    iy = int(round(y1 + (y2 - y1) * t))
                    ax, ay = normalize_to_win32_absolute(ix, iy, vbounds)
                    self._send_inputs([self._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, ax, ay)])
                    time.sleep(0.01)
                let_go.wait(hold_ms(cmd.args) / 1000.0)
            finally:
                self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTUP)])
            return

        if verb in ("stroke", "circle", "ellipse"):
            from .executor import _catmull_rom_smooth

            pts: list[tuple[float, float]] = []
            if verb == "stroke":
                raw_pts = [_pt(p[0], p[1]) for p in cmd.args.get("points", []) if len(p) >= 2]
                pts = _catmull_rom_smooth([(float(a), float(b)) for a, b in raw_pts])
            elif verb == "circle":
                cx, cy = _pt(cmd.args["cx"], cmd.args["cy"])
                rx_pt, _ = _pt(float(cmd.args["cx"]) + float(cmd.args["r"]), cmd.args["cy"])
                r = max(2.0, abs(float(rx_pt - cx)))
                segs = max(16, min(64, int(cmd.args.get("segments", 36))))
                pts = [(cx + r * math.cos(2 * math.pi * i / segs), cy + r * math.sin(2 * math.pi * i / segs)) for i in range(segs + 1)]
            elif verb == "ellipse":
                cx, cy = _pt(cmd.args["cx"], cmd.args["cy"])
                rx_pt, _ = _pt(float(cmd.args["cx"]) + float(cmd.args["rx"]), cmd.args["cy"])
                _, ry_pt = _pt(cmd.args["cx"], float(cmd.args["cy"]) + float(cmd.args["ry"]))
                rx, ry = max(2.0, abs(float(rx_pt - cx))), max(2.0, abs(float(ry_pt - cy)))
                rad = math.radians(float(cmd.args.get("angle", 0.0)))
                ca, sa = math.cos(rad), math.sin(rad)
                segs = max(16, min(64, int(cmd.args.get("segments", 36))))
                for i in range(segs + 1):
                    th = 2 * math.pi * i / segs
                    lx, ly = rx * math.cos(th), ry * math.sin(th)
                    pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
            if len(pts) >= 2:
                _guard_uipi(int(round(pts[0][0])), int(round(pts[0][1])))
                self._move_abs(int(round(pts[0][0])), int(round(pts[0][1])))
                time.sleep(0.015)
                self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTDOWN)])
                try:
                    for fx, fy in pts[1:]:
                        ax, ay = normalize_to_win32_absolute(int(round(fx)), int(round(fy)), vbounds)
                        self._send_inputs([self._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, ax, ay)])
                        time.sleep(0.006)
                finally:
                    self._send_inputs([self._mouse_input(MOUSEEVENTF_LEFTUP)])
            return

        if verb == "scroll":
            px, py = _pt(cmd.args["x"], cmd.args["y"])
            _guard_uipi(px, py)
            self._move_abs(px, py)
            dx = int(cmd.args.get("dx", 0))
            dy = int(cmd.args.get("dy", 0))
            events: list[_INPUT] = []
            # Protocol convention (agent/prompts.py): DY>0 scrolls DOWN, DY<0 scrolls UP, DX>0 scrolls RIGHT
            # (pixels). Windows wheel deltas are positive for "rotated forward, away from the user"
            # (= scroll UP), so the vertical sign is flipped; MOUSEEVENTF_HWHEEL positive = tilted right.
            if dy != 0:
                ticks = scroll_pixels_to_ticks(dy)
                events.append(self._mouse_input(MOUSEEVENTF_WHEEL, data=(-ticks if dy > 0 else ticks) * WHEEL_DELTA))
            if dx != 0:
                ticks = scroll_pixels_to_ticks(dx)
                events.append(self._mouse_input(MOUSEEVENTF_HWHEEL, data=(ticks if dx > 0 else -ticks) * WHEEL_DELTA))
            if events:
                self._send_inputs(events)
            return

        if verb == "type":
            _guard_uipi(None, None)
            text = str(cmd.args.get("text", ""))
            events = self._unicode_inputs(text)
            # Chunk into batches of 64 events so large text pastes never overflow UIPI input queue
            for idx in range(0, len(events), 64):
                self._send_inputs(events[idx : idx + 64])
                if idx + 64 < len(events):
                    time.sleep(0.008)
            return

        if verb in ("press", "hotkey"):
            raw_keys = [str(k).strip() for k in cmd.args.get("keys", []) if str(k).strip()]
            sounds = [vk for k in raw_keys if (vk := resolve_windows_vk(k)) in SOUND_COMMANDS]
            if sounds and len(sounds) == len(raw_keys) and not check_windows_uipi_target()[0]:
                self._send_sound_commands(sounds)
                return
            _guard_uipi(None, None)
            if not raw_keys:
                return
            in_combo = len(raw_keys) >= 2
            vks: list[int] = []
            for k in raw_keys:
                vk = resolve_windows_vk(k, in_combo=in_combo)
                if vk is not None:
                    vks.append(vk)
            if not vks and len(raw_keys) == 1:
                self._send_inputs(self._unicode_inputs(raw_keys[0]))
                return
            pressed: list[int] = []
            try:
                for vk in vks:
                    self._send_inputs([self._vk_input(vk, up=False)])
                    pressed.append(vk)
                    time.sleep(0.006)
                if pressed and 0x1B not in pressed:  # `GlobalEscMonitor` would take an Esc held that long for the user's
                    self._hold(pressed[-1], hold_ms(cmd.args), let_go)
            finally:
                stuck: Exception | None = None
                for vk in reversed(pressed):
                    try:
                        self._send_inputs([self._vk_input(vk, up=True)])
                    except RuntimeError as exc:
                        stuck = exc  # The other keys must still come up
                if stuck is not None:
                    raise stuck
            return

    @staticmethod
    def calculator_in_front() -> bool:
        return calculator_in_front()

    def type_in_calculator(self, text: str, *, clear: bool) -> None:
        if not self.calculator_in_front():
            raise RuntimeError("the calculator is no longer in front")
        if clear:
            self._exec_win32_sync(ActionCommand(verb="press", args={"keys": ["esc"]}, raw="press esc"), None, threading.Event())
        self._exec_win32_sync(ActionCommand(verb="type", args={"text": text}, raw=f'type "{text}"'), None, threading.Event())

    async def _open_app(self, raw_name: str) -> None:
        cleaned = raw_name.strip().strip('"').strip("'")
        if not cleaned:
            return
        if (kept := quick_open(cleaned)) and not is_action(kept):  # the user calls something by this name
            if "://" in kept:
                return await self._open_url(kept)
            await _start(kept)
            if self.app_open_wait_ms > 0:
                await asyncio.sleep(self.app_open_wait_ms / 1000.0)
            return
        if any(ch in cleaned for ch in "&|<>^;`\r\n\x00"):
            raise ValueError(f"Unsafe Windows application name: {raw_name!r}")
        mapped = WINDOWS_APP_ALIASES.get(cleaned.lower(), WINDOWS_APP_ALIASES.get(cleaned, cleaned))
        if any(ch in mapped for ch in "&|<>^;`\r\n\x00"):
            raise ValueError(f"Unsafe Windows application target: {mapped!r}")
        # Direct URI scheme (e.g. `ms-settings:` or `ms-settings:privacy-microphone`, excluding `C:\...` drive paths)
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", mapped) and not re.match(r"^[a-zA-Z]:[\\/]", mapped):
            await _start(mapped)
            if self.app_open_wait_ms > 0:
                await asyncio.sleep(self.app_open_wait_ms / 1000.0)
            return

        target: str | None = shutil.which(mapped)
        if not target and not mapped.lower().endswith(".exe"):
            target = shutil.which(mapped + ".exe")
        if not target:
            target = _find_windows_shortcut(mapped) or _find_windows_shortcut(cleaned)

        launch_target = target or mapped
        if hasattr(os, "startfile"):
            await _start(launch_target)
        else:
            raise RuntimeError(f"Failed to open Windows application {raw_name!r}: os.startfile unavailable")
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    async def _open_url(self, raw_url: str) -> None:
        url = raw_url.strip()
        if not url:
            return
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
            url = "https://" + url
        if hasattr(os, "startfile"):
            await _start(url)
        else:
            webbrowser.open(url)
        if self.app_open_wait_ms > 0:
            await asyncio.sleep(self.app_open_wait_ms / 1000.0)

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        t0 = time.perf_counter()
        verb = cmd.verb.lower()
        if verb in ("noop", "standby", "done", "say", "escalate", "pen", "marker", "label", "caption", "clear"):
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if sys.platform != "win32":
            return ActionResult(
                command=cmd,
                ok=False,
                error="WindowsExecutor only runs on Windows",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                simulated=False,
            )
        try:
            if verb == "wait":
                ms = max(0, min(2_000, int(cmd.args.get("ms", 200))))
                await asyncio.sleep(ms / 1000.0)
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if verb == "open_app":
                await self._open_app(str(cmd.args.get("text", "")))
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            if verb == "open_url":
                await self._open_url(str(cmd.args.get("text", "")))
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            # One per call, so that the next call cannot take back the end of a hold. The wait for it is in the thread,
            # which Python lets finish before it exits: the keys come up even if the app is closed meanwhile.
            let_go = threading.Event()
            self._running.add(let_go)
            try:
                await asyncio.to_thread(self._exec_win32_sync, cmd, frame, let_go)
            finally:
                let_go.set()
                self._running.discard(let_go)
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            return ActionResult(
                command=cmd,
                ok=False,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
