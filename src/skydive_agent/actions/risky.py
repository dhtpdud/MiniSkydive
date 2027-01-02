"""What the user is asked about before it is done on Windows: sending, paying, deleting.

Decided by what Windows tells about the control that is pressed (`uia.py`). Many messengers do not name theirs, so there the
program and the text that was typed count. Names are matched as a whole: "내보내기" is no "보내기", "Deleted items" is no "Delete".
"""
from __future__ import annotations

import ctypes
import math
import re
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import PureWindowsPath
from typing import Any

from ..types import ActionCommand
from . import uia
from . import windows_executor as win

NO = "the user said no, so it was not done. Do not do it in another way: `say` that it was not done, and `done`"
NOBODY = "nobody answered, so it was not done. Do not do it in another way: `say` that it was not done, and `done`"
SOMETHING_ELSE = "asked about it, the user said something else, so it was not done. Go by what they said"
CHANGED = "the user said yes, but the screen has changed since, so it was not done. Look at the new screenshot"
WHILE_SPEAKING = "not before the user has finished speaking"
OURS = "the user is being asked something in MiniSkydive's own window there, which only they can answer: `wait`"
OWN = "MiniSkydive's own window is there, which only the user can use: go on in another place or window, or `say` what they would have to do in it"
ASK_AGAIN = "; the user has NOT been asked: give `confirm` again on the line before it"
NEEDS_YES = "this sends, pays or deletes something, which needs the user's yes: do not do it in another way, report it instead"
MOVED = "nothing was pressed: a button that sends, pays or deletes something stands there now. `click` it if that is meant"
NOT_ASKED = "nobody can be asked here: `say` what you would do, and `done`"
REFUSALS = (NO, NOBODY, SOMETHING_ELSE, CHANGED)
GONE = "nothing was clicked: something else has just come up there"
THEIRS = (
    "that is only a picture of the AI's own screen, and clicks on it do not arrive there. What is open there is used, and work there is "
    "ended, only in the background: `escalate` that"
)

_ENTER, _SPACE, _DELETE, _SHIFT, _CTRL, _ALT, _WIN = 0x0D, 0x20, 0x2E, 0x10, 0x11, 0x12, 0x5B
_CLICKS = ("click", "double_click", "mouse_down", "drag", "stroke", "follow")
_KEYS = ("press", "hotkey", "type")
ACTING = frozenset({*_CLICKS, *_KEYS, "right_click", "open_url", "rhythm"})
_PRESSED = ("button", "menuitem", "link", "item", "text")  # "text": a button that a page or an app has only drawn


# Names of buttons

_UNSEEN_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff&]")
_HINT_RE = re.compile(r"[(（\[【][^)）\]】]{0,24}[)）\]】]|\s(?:del|f\d+|(?:ctrl|alt|shift)\s*[+-]\s*\S+(?:\s*\+\s*\S+)*)$", re.IGNORECASE)  # "(N)", "(3)", "(Ctrl-Enter)"
_AMOUNT_RE = re.compile(r"\S*\d\S*|[^\w\s]")
_ROLE_RE = re.compile(r"(?<=\S)(?: (?:버튼|button)| ?按[钮鈕])$")

_EN_VERBS = {"send": "send", "pay": "pay", "buy": "pay", "purchase": "pay", "order": "pay", "delete": "delete"}
_EN_ABOUT = {"settings", "setting", "options", "preferences", "by", "help", "policy", "feedback", "back", "backward", "receive"}  # "Send to back"
_EN_RECORD = {"history", "details", "status", "list", "log", "confirmation", "summary", "number", "receipt", "receipts", "order", "orders"}
_EN_PLAIN = {"now", "it", "again", "anyway", "all", "for", "everyone", "permanently", "forever", "selected", "message", "messages",
             "email", "mail", "post", "comment", "chat", "file", "files", "item", "items", "and"}  # "Buy tickets" as a link only leads there
_EN_PHRASES = {
    "send": r"schedule send",
    "pay": r"(?:place|submit|confirm|complete|make)(?:(?: (?:your|the|my|a|and))* (?:order|purchase|payment|transfer|bid|pay|buy))+(?: now)?"
           r"|(?:review|agree|accept|continue|submit|save|sign|book|reserve)(?: and)? pay(?: now)?"  # "&" is left out in `_plain`
           r"|(?:(?:agree|accept|continue)(?: and)?|review and) (?:buy|order)(?: now)?|transfer (?:now|money|funds)",
    "delete": r"(?:move|send) to (?:the )?(?:trash|bin|recycle bin)|empty (?:the )?(?:trash|bin|recycle bin)",
}
_KO_ONCE = r"(?:바로|즉시|일괄|전체|선택|모두|영구|완전|메시지|메일|쪽지)?"
_KO_VERBS = {"send": rf"{_KO_ONCE}(?:보내기|(?:전송|발송|송신)하기)",
             "pay": rf"{_KO_ONCE}(?:결제|구매|구입|주문|송금|이체)하기",
             "delete": rf"{_KO_ONCE}삭제(?:하기)?"}
_KO_NOUNS = {"send": r"(?:(?:지금|바로|즉시|일괄|메시지|메일|쪽지|문자) ?)?(?:전송|발송)",
             "pay": r"\S*(?:카드|페이|이체|휴대폰|핸드폰)(?:으?로)? ?결제|(?:(?:지금|바로|즉시) ?)?(?:결제(?: ?진행)?|구매|구입|주문|송금|이체)"}
_KO_NOT = {"뒤로", "의견", "피드백", "자동"}  # "맨 뒤로 보내기", "자동 삭제"
_KO_THROW_RE = re.compile(r"휴지통(?:으로 이동|으로 보내기|에 버리기| 비우기)")
_ZH = r"(?:确认并?|確認並?|同意并|立即|马上|永久|彻底|全部|批量)?"
_ZH_NAMES = {"send": _ZH + r"(?:发送|發送|傳送|送出)(?:消息|訊息|信息|邮件|郵件|短信)?",
             "pay": _ZH + r"(?:支付|付款|购买|購買|下单|下單|提交订单(?:并支付|并付款)?|提交訂單|转账|轉帳)",
             "delete": _ZH + r"(?:删除|刪除)(?:消息|訊息|文件|邮件|郵件)?|移到废纸篓|移至垃圾桶|清空回收站"}
# On so many pages these only open something that they count once something was typed there
_POSTS = {"post", "tweet", "publish", "reply", "comment", "게시", "게시하기", "답글", "댓글", "답글 등록", "댓글 등록", "发布", "發佈", "发表", "發表", "回复", "评论"}
# What these do depends on what is asked or filled in there: "OK" may delete, "Save" may overwrite
_AGREES_RE = re.compile(
    r"(?:i )?(?:ok|okay|yes|confirm|accept|agree|allow|approve|continue|proceed|apply|save|finish|complete|check ?out|transfer|sign|subscribe|unsubscribe"
    r"|install|uninstall|replace|overwrite|discard|reset|clear|erase|leave|register|join|deactivate)(?: .*)?"
    r"|(?:book|reserve)(?: (?:now|it|this|a|an|the|my|your)(?: .*)?)?|cancel .+"
    r"|(?:.* )?(?:예|네|(?:확인|동의|수락|승인|허용|계속|진행|적용|저장|완료|예약|예매|확정|신청|등록|가입|탈퇴|해지|초기화|교체|설치|제거)(?:하기|함|합니다)?|바꾸기|덮어쓰기)"
    r"|.*(?:确定|確定|确认|確認|是|好的?|同意|接受|允许|允許|继续|繼續|保存|儲存|应用|套用|完成|预订|預訂|预约|預約|注销|退订|重置|替换|覆盖|安装|卸载)")


def _plain(name: str) -> str:
    name = _HINT_RE.sub(" ", _UNSEEN_RE.sub("", name))
    return _ROLE_RE.sub("", " ".join(_AMOUNT_RE.sub(" ", name).casefold().split()))


def of_name(name: str, kind: str = "button", *, typed: bool = False) -> str:
    """What a control of this name does: "send", "pay", "delete", or "" for anything else. `typed`: text waits in its window."""
    if kind not in _PRESSED or len(name) > 60 or not (plain := _plain(name)):
        return ""
    if typed and plain in _POSTS:
        return "send"
    words = plain.split()
    if len(words) > 7:  # "Send end-to-end encrypted RCS message"
        return ""
    for what, pattern in _ZH_NAMES.items():
        if re.fullmatch(pattern, "".join(words)):
            return what
    if _KO_THROW_RE.fullmatch(plain):
        return "delete"
    for what in ("send", "pay", "delete"):
        if not _KO_NOT & set(words[:-1]) and re.fullmatch(_KO_VERBS[what], words[-1]):
            return what
        if what in _KO_NOUNS and kind != "link" and re.fullmatch(rf"(?:.*(?:및|후|하고) )?(?:{_KO_NOUNS[what]})", plain):
            return what
        if re.fullmatch(_EN_PHRASES[what], plain):
            return what
    if words[0] in ("yes", "ok", "permanently") and len(words) > 1:
        words = words[1:]
    what, rest = _EN_VERBS.get(words[0], ""), set(words[1:])
    if rest & _EN_ABOUT or what != "delete" and rest & _EN_RECORD:
        return ""
    if words[0] == "order" and rest - {"now", "again", "and", "pay"} or kind == "link" and rest - _EN_PLAIN:
        return ""
    return what


def agrees(name: str) -> bool:
    """Whether it says yes to something, or keeps, books or gives it up: nothing to press on a page that has not been seen."""
    return _AGREES_RE.fullmatch(_plain(name)) is not None


# Programs

_BROWSERS = {"chrome", "msedge", "firefox", "whale", "brave", "opera", "vivaldi", "arc", "chromium", "iexplore",
             "applicationframehost", "msedgewebview2", ""}  # whose title says what is shown in them
_CHATS = {"kakaotalk", "slack", "discord", "discordptb", "discordcanary", "telegram", "whatsapp", "whatsapp.root", "teams", "ms-teams",
          "line", "wechat", "weixin", "qq", "signal", "messenger", "skype", "lark", "feishu", "dingtalk"}
_CHAT_PAGES = {"whatsapp", "messenger", "discord", "slack", "instagram", "x", "telegram", "telegram web", "microsoft teams",
               "google chat", "google messages", "google messages for web", "google 메시지 웹 버전", "google 信息网页版", "google 訊息網頁版"}
_MAILERS = {"outlook", "olk", "thunderbird", "hxoutlook"}
_MAIL_PAGES = {"gmail", "outlook", "naver mail", "네이버 메일", "daum 메일", "proton mail"}
_AIS = {"chatgpt": ("chatgpt", "챗gpt", "챗지피티", "지피티"), "claude": ("claude", "클로드"), "gemini": ("gemini", "제미나이", "제미니")}
_TERMINALS = {"windowsterminal", "cmd", "powershell", "pwsh", "conhost", "openconsole", "wsl", "mintty", "putty"}
_KAKAO_MAIN = {"카카오톡", "kakaotalk"}  # its list of friends and chats: every chat has a window of its own, with another title
_SIDE_RE = re.compile(r"\s+[-–—|•·:/]\s+")
_MORE_RE = re.compile(r"\s+(?:외 \d+\s*페이지|and \d+ more pages?|和另外 \d+ 个页面)$")  # Edge
# "Message #search" is no search field
_LOOKS_UP_RE = re.compile(r"(?:search|find|jump to|검색|찾기|搜索|搜尋|查找)(?![a-z])(?!.*보내)|.*(?:검색|검색하기|搜索)$"
                          r"|(?!.*(?:message|reply|메시지|답글|답장|댓글|보내|消息|訊息|回复|回覆)).*(?:\baddress\b|주소|地址|网址|網址)", re.IGNORECASE)
# Enter in these pays. "Enter the security code" is for signing in
_CARD_RE = re.compile(r"\b(?:card number|cvc|cvv|csc|expir(?:y|ation))\b|^(?:card )?security code\b|카드 ?번호|유효 ?기간|결제 ?비밀번호"
                      r"|卡号|卡號|有效期|安全码|支付密码", re.IGNORECASE)
_COUNT_RE = re.compile(r"\([\d:+]+\)|\b\d+ new items?\b")


def looks_up(name: str) -> bool:
    """Whether Enter in a field of this name only searches or opens an address."""
    return _LOOKS_UP_RE.match(name) is not None


def _field(focus: uia.Control | None) -> str:
    """The name of what is typed into."""
    return focus.name if focus is not None and focus.kind in ("field", "combobox") else ""


def _page(title: str) -> str:
    """The chat or page that a window shows, without what a new message in another one changes."""
    parts = (_MORE_RE.sub("", part) for part in _SIDE_RE.split(_UNSEEN_RE.sub("", title)))
    return " ".join(re.findall(r"\w+", _COUNT_RE.sub(" ", " ".join(parts))))


def _app(program: str, title: str) -> str:
    """What a window is for: "chat", "mail", "files", "terminal", the name of an AI, or "" for anything else."""
    parts = [re.sub(r"^(?:\W*\(\d+\+?\))?\W*", "", _MORE_RE.sub("", part)).casefold() for part in _SIDE_RE.split(_UNSEEN_RE.sub("", title))]
    if program == "explorer":
        return "files"
    if program in _TERMINALS:
        return "terminal"
    if program in _AIS:
        return program
    if program in _CHATS:
        return "" if program == "kakaotalk" and title.strip().casefold() in _KAKAO_MAIN else "chat"
    if program in _MAILERS:
        return "mail"
    if program not in _BROWSERS:
        return ""
    if _CHAT_PAGES & set(parts):
        return "chat"
    if _MAIL_PAGES & set(parts):
        return "mail"
    return next((ai for ai in _AIS if {ai, f"google {ai}"} & set(parts)), "")


def window_at(x: int, y: int) -> int:
    user32 = win._get_uipi_dlls()[2]
    return user32.GetAncestor(user32.WindowFromPoint(win._POINT(x, y)), 2) or 0  # GA_ROOT


def of_window(window: int) -> tuple[str, str]:
    """Its program, in small letters and without ".exe", and its title."""
    title = ctypes.create_unicode_buffer(300)
    ctypes.windll.user32.GetWindowTextW(wintypes.HWND(window), title, 300)  # type: ignore[attr-defined]
    return "conhost" if is_console(window) else PureWindowsPath(win._program_of(uia._pid(window))[0]).stem.lower(), title.value


def _class(window: int) -> str:
    name = ctypes.create_unicode_buffer(40)
    ctypes.windll.user32.GetClassNameW(wintypes.HWND(window), name, 40)  # type: ignore[attr-defined]
    return name.value


def is_console(window: int) -> bool:
    """Whether it is a classic console, which belongs to whatever runs in it, such as python.exe or bash.exe."""
    return _class(window) == "ConsoleWindowClass"


# Commands

_looked: dict[int, float] = {}  # window -> when
_PATIENCE_S = 1.5  # for an earlier question to Windows that hangs, before a click or key that may pay goes unchecked


def _tells_later(window: int) -> bool:
    return _class(window).startswith(("Chrome_WidgetWin_", "MozillaWindowClass"))


def _at(point: tuple[int, int], window: int) -> uia.Control | None:
    """A browser, or an app made of web pages, only begins to tell its controls when it is first asked, up to 0.5 s later."""
    if (at := uia.at(*point)) is None:  # a busy PC may only be late
        uia.settle(_PATIENCE_S)
        at = uia.at(*point, budget_s=1.0)
    now = time.monotonic()
    if now - _looked.get(window, -math.inf) > 60 and _tells_later(window):
        while (at is None or not at.name and at.kind == "text") and time.monotonic() < now + 0.8:
            time.sleep(0.05)
            at = uia.at(*point)
    _looked[window] = time.monotonic()
    return at


def _focused() -> uia.Control | None:
    if (focus := uia.focused()) is None:
        uia.settle(_PATIENCE_S)
        focus = uia.focused()
    return focus


@dataclass(frozen=True)
class Risk:
    """`what`: "send", "pay" or "delete", "" = only the model says that the user is to be asked, or `GONE`. Two are equal if they do the same in the same window."""

    what: str
    window: int
    control: str = ""  # its name, "" = not known
    text: str = ""  # what is sent, which files are deleted, or the address that is opened
    title: str = field(default="", compare=False)
    into: str = field(default="", compare=False)  # the field with the keyboard: some pages name the chat only there

    @property
    def detail(self) -> str:
        return "\n".join(filter(None, (self.title, self.control and f"[{self.control}]", self.text)))

    def still(self, now: Risk | None) -> bool:
        """Whether a yes to this counts for what it would be `now`."""
        return now == self and _page(now.title) == _page(self.title) and self.into in ("", now.into)


def spots(cmd: ActionCommand) -> list[tuple[float, float]]:
    """Where `cmd` begins and ends with the mouse, in the coordinates of the model."""
    if cmd.verb == "stroke":
        points = cmd.args.get("points") or []
        return [tuple(point[:2]) for point in points[:1] + points[-1:]]
    if {"cx", "cy"} <= cmd.args.keys():  # of a turned ellipse only about there
        return [(float(cmd.args["cx"]) + float(cmd.args.get("r", cmd.args.get("rx", 0))), cmd.args["cy"])]
    return [(cmd.args[x], cmd.args[y]) for x, y in (("x", "y"), ("x1", "y1"), ("x2", "y2")) if {x, y} <= cmd.args.keys()]


def hits_us(points: list[tuple[int, int]]) -> bool:
    """Whether the mouse or the keys would go to MiniSkydive itself."""
    windows = {window_at(*point) for point in points} or {win._get_uipi_dlls()[2].GetForegroundWindow() or 0}
    return bool({uia._pid(window) for window in windows} & uia._own_programs())


def in_picture_of(viewer: int, points: list[tuple[int, int]]) -> bool:
    """Whether the mouse would go to the remote screen that this process shows, and not to its window's own buttons."""
    user32 = win._get_uipi_dlls()[2]
    hit = [user32.WindowFromPoint(win._POINT(*point)) for point in points]
    return any(uia._pid(window) == viewer and not _class(window).startswith("WindowsForms") for window in hit if window)


def is_ours(cmd: ActionCommand, points: list[tuple[int, int]], *, asking: bool) -> bool:
    """Whether `cmd` would operate MiniSkydive's own app, where the AI could answer for the user or switch these questions off."""
    if points:
        return cmd.verb not in ("move", "mouse_up") and hits_us(points)
    if cmd.verb not in (*_KEYS, "rhythm"):
        return False
    keys = _vks(cmd)
    if not asking and (_WIN in keys or keys and keys <= win.SOUND_COMMANDS.keys() or not _titled(win._get_uipi_dlls()[2].GetForegroundWindow() or 0)):
        return False  # the bar may have the keyboard after a typed request, and nothing can be switched off there
    return hits_us([])


def _titled(window: int) -> bool:
    """Whether it is an ordinary window with a title bar, as that of the settings."""
    return ctypes.windll.user32.GetWindowLongW(wintypes.HWND(window), -16) & 0xC00000 == 0xC00000  # type: ignore[attr-defined]


def come_back(desk: Any, window: int, points: list[tuple[int, int]]) -> None:
    """Once the user has answered: have their window in front again if they typed the answer, and the card out of the way."""
    if uia.front_window() == window != desk.foreground():
        desk.front(window)
        time.sleep(0.1)  # until its field has the keyboard again
    until = time.monotonic() + 1.0
    while points and window_at(*points[0]) != window and time.monotonic() < until:
        time.sleep(0.03)


def _vks(cmd: ActionCommand) -> set[int | None]:
    names = [str(k) for k in cmd.args.get("keys", [])] if cmd.verb in ("press", "hotkey") else []
    return {win.resolve_windows_vk(k, in_combo=len(names) > 1) for k in names}


def matters(cmd: ActionCommand) -> bool:
    """Whether `look` could find anything. Costs nothing, so that ordinary typing and games are not slowed down."""
    if cmd.verb in _CLICKS:
        return str(cmd.args.get("button")).lower() not in ("right", "middle")  # anything else becomes a left click
    if cmd.verb == "type":
        return "\n" in str(cmd.args.get("text", ""))
    if cmd.verb == "rhythm":
        return "x" in cmd.args  # it begins with a click
    keys = _vks(cmd)
    return bool(keys & {_ENTER, _DELETE} or keys == {_SPACE} or {_ALT, 0x53} <= keys or {_CTRL, 0x44} <= keys)


def _value(focus: uia.Control | None) -> str:
    return focus.value if focus is not None and focus.kind == "field" else ""


def _selected(window: int) -> str:
    """The files that are selected in this window, or in the one in front whose menu it is."""
    front = uia.front_window()
    for shown in (window, front) if front and uia._pid(front) == uia._pid(window) else (window,):
        there = uia.read(shown, budget_s=1.0) or []  # slow, but the user is about to be asked
        if names := [c.name for c in there if c.kind in ("listitem", "row") and c.state == "selected"]:
            return "\n".join(names + ["…"] * isinstance(there, uia.Part))  # there may be more
    return ""


def asked_for_ai(app: str, control: str, goal: str) -> bool:
    """Whether this sends a prompt to an AI that the user has named. The page of a chat may only have the title of that chat."""
    names = _AIS.get(app) or (sum(_AIS.values(), ()) if re.search("prompt|프롬프트", control, re.IGNORECASE) else ())
    said = goal.casefold().replace(" ", "")
    return any(name in said for name in names)


def look(cmd: ActionCommand, points: list[tuple[int, int]], typed: dict[int, str], *, goal: str = "", must: bool = False) -> Risk | None:
    """What `cmd` would do that the user has to say yes to, None = nothing. Asks Windows, so not on the event loop.

    `points`: where the mouse goes, in pixels of the desktop. `typed`: what has been typed in a window since the last sending.
    `goal`: the user's request. `must`: the model has said itself that this needs a yes.
    """
    if cmd.verb == "open_url":
        return Risk("", 0, text=str(cmd.args.get("text", ""))) if must else None
    what = text = control = into = ""
    harmless = cmd.verb == "type" and not str(cmd.args.get("text", "")).endswith("\n")
    if points:
        window = window_at(*points[0])
        at = _at(points[0], window)
        if cmd.on and at and (at.id, at.name, at.enabled) != (cmd.on.id, cmd.on.name, cmd.on.enabled):
            return Risk(GONE, window)
        program, title = of_window(window)
        app, waits = _app(program, title), typed.get(window, "")
        if at is not None and len(points) > 1:
            x, y, w, h = at.bounds
            if not (x <= points[-1][0] < x + w and y <= points[-1][1] < y + h):
                return Risk("", window, title=title) if must else None  # dragged away: that presses nothing
        name = at.name if at is not None and (at.kind != "text" or at.name != title) else ""  # "text": the window itself
        what = of_name(name, at.kind, typed=bool(waits)) if at is not None and name else ""
        if app == "files" and what != "delete":
            what = ""  # its "보내기(N)" is "Send to"
        if waits and (app in ("chat", "mail") and at is None or app == "chat" and not name and at.kind in _PRESSED):  # type: ignore[union-attr]
            what = "send"  # it does not tell its buttons
        control = name if at is not None and at.kind in _PRESSED else ""
        harmless = at is not None and at.kind in ("field", "combobox")
        if what == "send":
            focus = _focused() if uia.front_window() == window else None  # or it is what the user types in another window
            into = _field(focus)
            if focus is None or not focus.password:
                text = _value(focus) or (waits if app in ("chat", "mail") else "")
        elif what and app == "files":
            text = _selected(window)
    else:
        window = uia.front_window() or 0
        program, title = of_window(window)
        app, waits, keys = _app(program, title), typed.get(window, ""), _vks(cmd)
        focus = uia.focused() if keys == {_SPACE} else _focused()  # a game may press the space bar all the time
        line = str(cmd.args.get("text", "")) if cmd.verb == "type" else ""
        enter = "\n" in line or _ENTER in keys and not keys & {_SHIFT, _ALT}
        in_field = focus is not None and focus.kind in ("field", "combobox")
        into = _field(focus)
        secret = focus is not None and focus.password
        text = "" if secret else (_value(focus) or waits) + line
        if (enter and not line.strip() or keys == {_SPACE}) and focus is not None and focus.kind in _PRESSED and focus.kind != "text":
            control, text = focus.name, ""
            what = of_name(focus.name, focus.kind, typed=bool(waits))
        elif enter and _CARD_RE.search(into):
            what = "pay"
        elif app == "chat" and enter and text.strip() and not (_LOOKS_UP_RE.match(into) or focus is not None and focus.kind in ("row", "listitem", "treeitem")):
            what = "send"  # in a list, Enter opens a chat
        elif app == "mail" and ({_CTRL, _ENTER} <= keys or "\t\n" in line or program in _MAILERS and {_ALT, 0x53} <= keys):
            what = "send"  # Enter on its own is a new line there, but Tab leads to the button
        elif app == "files" and not in_field and (_DELETE in keys or {_CTRL, 0x44} <= keys):
            what, text = "delete", _selected(window) or (focus.name if focus is not None else "")
        elif app == "terminal" and enter and of_shell(text):
            what = "delete"
    if what == "send" and not must and asked_for_ai(app, control, goal):
        return None
    if not what and (harmless or not must):
        return None  # `confirm` is meant for what comes after the typing
    return Risk(what, window, control, text.strip()[:4000] if what in ("send", "delete") else "", title, into)


def note(cmd: ActionCommand, risk: Risk | None, typed: dict[int, str]) -> None:
    """Keep track of what is typed and not sent yet, after `cmd` has been carried out."""
    if cmd.verb not in _KEYS:
        if risk is not None and risk.what == "send":
            typed.pop(risk.window, None)
        return
    keys, text = _vks(cmd), str(cmd.args.get("text", ""))
    pasted = {_CTRL, 0x56} <= keys or {_SHIFT, 0x2D} <= keys
    sent = "\n" in text or _ENTER in keys and _SHIFT not in keys or risk is not None and risk.what == "send"
    if not (text or pasted or sent) or not (window := uia.front_window()):
        return
    if sent:
        typed.pop(window, None)
    if (left := text.rpartition("\n")[2] or ("(Ctrl+V)" if pasted else "")) and not (
            (focus := uia.focused()) and (focus.password or _LOOKS_UP_RE.match(_field(focus)))):
        typed[window] = (typed.get(window, "") + left)[-2000:]


# Shell commands

_SHELL_NAMES = r"(?:[^\s;&|()\"']*[\\/])?(?:del|erase|rd|rmdir|rm|ri|remove-item|unlink)(?:\.exe)?"
_SHELL_DELETES_RE = re.compile(
    rf"\|\s*(?:xargs\s+(?:-\S+\s+(?:\w+\s+)?){{0,9}})?{_SHELL_NAMES}(?![\w-])"
    rf"|(?:^|[;&|({{\n@]|\$\w+\s*=|\s(?:do|then|else|sudo|call|xargs|-exec|/c|/k|-c|-command)\s|\bexist\s+\S+\s"
    # Their options, some with a value: `powershell -ExecutionPolicy Bypass Remove-Item`, `wsl -d Ubuntu rm`
    r"|\b(?:powershell|pwsh|wsl|start)(?:\.exe)?\s(?:\s*[/-]\w+\s(?:\s*\w+\s)?){0,9})"
    rf"\s*(?:-\S+\s+)*{_SHELL_NAMES}\s+[^\s;&|]"
    r"|\bclear-recyclebin\b|\bgit\s+(?:clean|rm)\b|\brimraf\b|\bsend2trash\b|::delete\w*\("
    r"|\brobocopy\b.*\s/(?:mir|purge|mov|move)\b|\bfind\b.*\s-delete\b|\brsync\b.*\s--del"
    r"|\"[^\"\n]*[\\/](?:rm|rmdir|unlink)\.exe\"\s",
    re.IGNORECASE,
)
_CODE_DELETES_RE = re.compile(r"\bshutil\.rmtree\b|\bos\.(?:remove|unlink|rmdir|removedirs)\b|\.unlink(?:sync)?\(|\.delete\(|\brm(?:dir)?sync\(", re.IGNORECASE)
_RUNS_CODE_RE = re.compile(r"(?<![\w.-])(?:python[\d.]*|pyw?|node|powershell|pwsh)(?:\.exe)?\"?\s", re.IGNORECASE)
# Whose texts in quotes are only searched for, shown or kept, unless something in them is run first or they go to another shell.
# For cmd.exe ' is an ordinary letter, so what follows a & after it is a command
_ONLY_TEXT_RE = re.compile(r"""(?:^|(?<=[&|;(\n]))\s*(?:git\s+(?:commit|log|grep)|echo|rg|grep|findstr)\b(?:[^&|;\n"']|"[^"]*"|'[^'&|;\n]*')*""", re.IGNORECASE)
_QUOTED_RE = re.compile(r"""(?s:"(?:(?!\$\()[^"`])*"|'[^']*')""")
_PIPED_RE = re.compile(r"\|\s*(?:\S*[\\/])?(?:\w*sh|cmd|wsl|python\S*|node|powershell|iex|invoke-expression|xargs|sudo)\b", re.IGNORECASE)


def of_shell(command: str) -> str:
    """What the user has to say yes to in a shell command: "delete", "settings" (those that protect them), or "" = nothing."""
    if "confirm_actions" in command or "hide_secrets" in command:
        return "settings"
    if not _PIPED_RE.search(command):
        command = _ONLY_TEXT_RE.sub(lambda m: _QUOTED_RE.sub("_", m[0]), command)
    if _RUNS_CODE_RE.search(command) and _CODE_DELETES_RE.search(command):
        return "delete"
    views = (command, re.sub(r"[\"'`]", ";", command))  # the second one shows what is nested, as in `powershell -Command "..."`
    return "delete" if any(map(_SHELL_DELETES_RE.search, views)) else ""
