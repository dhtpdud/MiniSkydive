"""The user is asked before something is sent, paid or deleted (`actions/risky.py` and whoever asks it)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock as Mock

import pytest
from PIL import Image
from test_agent_team import _owner, _Screen, _Web
from test_task_crew import _World
from test_wake_word import _say, _session

from skydive_agent.actions import quick_actions, risky, uia
from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.agent import controls, runtime
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.team import AgentTeam, _Helper
from skydive_agent.agent_screen.shared import UsersRoom
from skydive_agent.api import skydive_session, task_crew
from skydive_agent.api.skydive_session import _answer_in
from skydive_agent.config import LLMConfig
from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge
from skydive_agent.types import ActionResult, ScreenFrame
from windows import ui_components
from windows.ui_i18n import tr

ASKS = {
    "send": ("Send", "Send now", "Send message", "보내기", "전송", "메시지 보내기", "메시지 전송", "보내기 \u202a(Ctrl-Enter)\u202c", "&Send",
             "보내기(S)", "전송하기", "메일발송하기", "发送", "發送", "发送(S)", "Schedule send", "Send 3 files",
             "보내기 버튼", "메시지 전송 버튼", "Send button", "Send end-to-end encrypted RCS message", "Send SMS message", "发送按钮"),
    "pay": ("Pay", "Pay now", "Pay $12.00", "Buy now", "Buy it now", "Place your order", "Order now", "Confirm and pay", "Confirm & pay",
            "Complete purchase", "결제하기", "12,000원 결제하기", "₩ 12,000 결제하기", "결제", "바로구매", "바로 구매", "구매하기", "주문하기",
            "동의하고 결제하기", "확인 및 결제", "송금하기", "이체", "支付", "立即付款", "提交订单", "购买", "신용카드 결제", "12,000원 신용카드 결제",
            "결제하기 버튼", "카드로 결제하기", "네이버페이 결제", "카카오페이로 결제", "휴대폰 결제", "계좌이체 결제", "결제 진행", "确认并支付", "支付按钮",
            "Place your order and pay", "Agree and Pay Now", "Agree & Pay Now", "Confirm order and pay", "Place order now", "Place my order",
            "Book and pay", "Submit & pay", "Continue and pay $5.00", "Pay now button"),
    "delete": ("Delete", "Delete…", "Delete file", "Yes, delete it", "Delete 3 items", "Permanently delete", "Delete Del", "Move to trash",
               "Empty Recycle Bin", "삭제", "삭제(D)", "삭제(D) Del", "영구 삭제", "선택삭제", "3개 삭제", "대화 삭제", "삭제하기", "휴지통 비우기",
               "删除", "永久删除", "삭제 버튼", "Delete button"),
}
NOTHING = (
    "", "OK", "확인", "취소", "Cancel", "Search", "검색", "내보내기", "가져오기/내보내기", "모든 폴더 보내기/받기", "Send/Receive All Folders",
    "보낸 메일함", "삭제된 항목", "결제 내역", "주문 내역", "주문/배송", "정렬 (order by)", "정렬", "Deleted items", "Send feedback settings",
    "Send feedback", "Order history", "Order by", "Sort order", "Payment methods", "PayPal", "Google Pay", "Purchase history", "Sent", "Sender",
    "삭제 취소", "전송 취소", "주문 취소", "Undo delete", "맨 뒤로 보내기", "Send to back", "자동 삭제", "프롬프트 보내기 사용법", "Post", "게시",
    "Forward", "Reply", "저장", "Save", "발송 내역", "付款方式", "已发送", "발신자", "의견 보내기", "Recycle Bin", "휴지통",
    "신용카드 결제 내역", "신용카드 결제 안내", "카드결제 취소", "휴대폰 결제 한도", "결제 수단", "결제 완료", "자동결제", "계좌이체", "신용카드", "카카오페이",
    "주문 완료", "구매 후기", "의견 보내기 버튼", "내보내기 버튼", "전송 내역 버튼", "닫기 버튼", "버튼", "关闭按钮", "支付方式按钮", "订单详情",
    "Place order help", "Review your order", "Agree", "Agree and continue", "Accept all", "Continue to payment", "Proceed to payment",
    "Confirm your email", "Confirm payment method", "Complete your profile", "Order details", "Payment details", "Apple Pay", "Save order",
    "Submit a review", "Payment button", "Close button", "Send feedback button", "button",
    "Send us a message and our team will be happy to delete your order as soon as possible",
)


def test_the_names_of_buttons():
    assert {name: risky.of_name(name) for what in ASKS for name in ASKS[what]} == {name: what for what in ASKS for name in ASKS[what]}
    assert [name for name in NOTHING if risky.of_name(name)] == []
    # The same words elsewhere only lead somewhere, or are the name of a file
    assert [k for k in ("field", "listitem", "tab", "treeitem", "checkbox", "row") if risky.of_name("삭제", k)] == []
    assert not risky.of_name("Buy tickets", "link") and risky.of_name("Buy tickets") == "pay" == risky.of_name("Buy now", "link")
    assert not risky.of_name("이체", "link") and risky.of_name("이체하기", "link") == "pay"
    assert risky.of_name("게시", typed=True) == risky.of_name("Post", typed=True) == "send"


@pytest.mark.parametrize("command", [
    "del a.txt", "rd /s /q build", "echo x & del a.txt", "if exist a.txt del a.txt", 'powershell -Command "Remove-Item a.txt -Force"',
    "powershell Get-ChildItem x | Remove-Item", "for %f in (*.tmp) do del %f", 'python -c "import os; os.remove(\'a\')"', "rm -rf build",
    "git clean -fdx", "robocopy a b /MIR", "powershell -c [IO.File]::Delete('a')", 'python -c "import shutil; shutil.rmtree(\'a\')"',
    'cmd /c "del a.txt"', "powershell Clear-RecycleBin -Force", "cd x\ndel y", "bash -c 'find . -name x -delete'",
    "@del a.txt", "find . -name x | xargs rm", "find . | xargs -0 -n 1 rm -f", "powershell Remove-Item a.txt", "pwsh -NoProfile Remove-Item a.txt",
    "powershell -ExecutionPolicy Bypass Remove-Item a", "wsl rm -rf x", "wsl -d Ubuntu rm x", "start /b del a.txt", "/usr/bin/rm -rf x",
    '"C:\\Program Files\\Git\\usr\\bin\\rm.exe" a.txt', 'powershell -c "$null = Remove-Item a.txt"', 'echo "$(rm -rf x)"', 'echo "rm -rf x" | bash',
    'git commit -m "x" && del a.txt', "echo it's & del a.txt & echo it's", "node -e \"require('fs').unlinkSync('a')\"",
])
def test_shell_commands_that_delete(command):
    assert risky.of_shell(command) == "delete"


@pytest.mark.parametrize("command", [
    "dir", "echo hello", "type del.txt", 'findstr "del" a.txt', "git status", "Get-ChildItem *.del", "powershell Get-Help format-table",
    "python make_model.py", "skydive-agent app settings", "git log --diff-filter=D", "copy a b", "robocopy a b /E", "ipconfig /release",
    'git commit -m "fix; rm old files"', 'git log --grep "x; del y"', 'rg "os.remove\\(" src', 'grep -rn "shutil.rmtree" src', 'echo "a; del b"',
    'findstr /s "x.delete(" *.js', "git log --oneline | findstr del", "powershell Get-Help Remove-Item",
])
def test_shell_commands_that_do_not(command):
    assert risky.of_shell(command) == ""


def test_a_long_shell_command_is_decided_at_once():
    began = time.perf_counter()
    for command in ("wsl " + "-a " * 5000, "xargs -a " * 5000, "| xargs " + "-n 1 " * 5000, "echo " + "'" * 5000, "echo \"" * 5000):
        risky.of_shell(command)
    assert time.perf_counter() - began < 2


def test_a_shell_command_cannot_turn_the_protection_off_unasked():
    for key in ("confirm_actions", "hide_secrets"):
        assert risky.of_shell(f"skydive-agent app settings set {key} off") == "settings"


@pytest.mark.parametrize("program, title, app", [
    ("kakaotalk", "엄마", "chat"), ("kakaotalk", "카카오톡", ""), ("chrome", "(3) WhatsApp - Google Chrome", "chat"),
    ("chrome", "받은편지함 (3) - me@gmail.com - Gmail - Google Chrome", "mail"), ("msedge", "Gmail 외 3페이지 - 개인 - Microsoft\u200b Edge", "mail"),
    ("chrome", "Discord | #general | Server - Google Chrome", "chat"), ("chrome", "Home / X - Google Chrome", "chat"),
    ("chrome", "How to use Discord - YouTube - Google Chrome", ""), ("notepad", "Slack - Notepad", ""), ("explorer", "Downloads", "files"),
    ("chrome", "새 대화 - Claude - Google Chrome", "claude"), ("chrome", "Google Gemini - Google Chrome", "gemini"), ("outlook", "Inbox", "mail"),
    ("chrome", "Google 메시지 웹 버전 - Chrome", "chat"), ("chrome", "(2) Google 訊息網頁版 - Google Chrome", "chat"),
    ("chrome", "Google Messages for web - Google Chrome", "chat"), ("chrome", "Google 信息网页版 - Google Chrome", "chat"),
    ("chrome", "How to use Google Messages for web - YouTube - Google Chrome", ""),
])
def test_what_a_window_is_for(program, title, app):
    assert risky._app(program, title) == app


CHAT, SHOP, FILES, NOTES = 1, 2, 3, 4


@pytest.fixture
def pc(monkeypatch):
    """What Windows would tell: the windows, the one in front, what is under the mouse and what has the keyboard."""
    class Pc:
        windows = {CHAT: ("kakaotalk", "엄마"), SHOP: ("chrome", "주문서 - Google Chrome"), FILES: ("explorer", "Downloads"), NOTES: ("notepad", "Notes")}
        front, at, focus = CHAT, None, None
        own = False  # MiniSkydive's own window is there
        all = ()

    pc = Pc()
    monkeypatch.setattr(risky, "window_at", lambda x, y: pc.front)
    monkeypatch.setattr(risky, "of_window", lambda window: pc.windows[window])
    monkeypatch.setattr(uia, "front_window", lambda: pc.front)
    monkeypatch.setattr(uia, "at", lambda x, y, **_: pc.at)
    monkeypatch.setattr(uia, "focused", lambda: pc.focus)
    monkeypatch.setattr(uia, "settle", lambda _budget: None)
    monkeypatch.setattr(uia, "read", lambda window, **_: pc.all if window == pc.front else [])
    monkeypatch.setattr(uia, "_pid", lambda window: window)
    monkeypatch.setattr(risky, "_tells_later", lambda window: window == SHOP)
    risky._looked.clear()
    return pc


def control(kind, name="", value="", **more):
    return uia.Control("1", kind, name, (0, 0, 100, 20), value=value, **more)


def look(line, typed=None, **more):
    cmd = parse_action_line(line)
    points = [(cmd.args["x"], cmd.args["y"])] if "x" in cmd.args else [(cmd.args["x1"], cmd.args["y1"]), (cmd.args["x2"], cmd.args["y2"])] if "x1" in cmd.args else []
    risk = risky.look(cmd, points, {} if typed is None else typed, **more) if risky.matters(cmd) or more.get("must") else None
    return risk and (risk.what, risk.text)


def test_a_messenger_that_tells_nothing_is_asked_about_once_text_was_typed(pc):
    typed = {}
    assert look("press enter", typed) is None and look("click 5 5", typed) is None  # opens a chat, for example
    risky.note(parse_action_line('type "늦어요"'), None, typed)
    assert look("press enter", typed) == look("click 5 5", typed) == look('type "\\n"', typed) == ("send", "늦어요")
    assert look('type "!\\n"', typed) == ("send", "늦어요!") and look("press shift+enter", typed) is None
    pc.at = control("button", "이모티콘")
    assert look("click 5 5", typed) is None
    pc.at = control("text", "엄마")  # only the window itself
    assert look("click 5 5", typed) == ("send", "늦어요") and look("right_click 5 5", typed) is None
    risky.note(parse_action_line("press enter"), None, typed)
    assert typed == {} and look("press enter", typed) is None
    risky.note(parse_action_line("hotkey ctrl+v"), None, typed)
    assert look("press enter", typed) == ("send", "(Ctrl+V)")


def test_words_after_the_position_are_no_mouse_button(pc):
    pc.at = control("button", "보내기")
    for line in ('click 5 5 "보내기"', "click 5 5 # Send", "click 5 5 (Send)", "click 5 5 LEFT", '{"verb": "click", "x": 5, "y": 5, "button": "LEFT"}'):
        assert look(line) == ("send", ""), line
    assert parse_action_line("click 5 5 # Send").args == {"x": 5, "y": 5} and parse_action_line("click 5 5 Middle").args["button"] == "middle"
    assert look("click 5 5 RIGHT") is look("click 5 5 middle") is None
    pc.focus = control("button", "보내기")
    assert look("press space 50") == ("send", "")


def test_a_button_named_like_its_window(pc):
    pc.windows[SHOP] = ("setup", "Delete")
    pc.front, pc.at = SHOP, control("button", "Delete")
    assert look("click 5 5") == ("delete", "")


def test_what_was_looked_up_is_no_message(pc):
    typed, pc.focus = {}, control("field", "채팅방 이름, 참여자 검색")
    risky.note(parse_action_line('type "엄마"'), None, typed)
    assert typed == {}
    pc.focus = control("listitem", "엄마")
    assert look("press enter", {CHAT: "늦어요"}) is None  # opens the chat
    pc.focus = None
    assert look("press enter", {CHAT: "늦어요"}) == ("send", "늦어요")


def test_enter_in_a_payment_form(pc):
    pc.front = SHOP
    for name in ("CVC", "Card number", "카드번호 4자리", "유효기간(MM/YY)", "결제 비밀번호", "Expiry date", "Security code", "卡号"):
        pc.focus = control("field", name, "4242 4242")
        assert look("press enter") == look('type "123\\n"') == ("pay", ""), name  # the number is not shown
    for name in ("Search", "Email", "Enter the security code we sent you", "Discard reason", "Phone number"):
        pc.focus = control("field", name, "x")
        assert look("press enter") is None, name


def test_what_the_field_holds_counts_also_if_the_user_typed_it(pc):
    pc.focus = control("field", "Message #search", "hi all")
    assert look("press enter") == ("send", "hi all")
    for name in ("Search", "Search messages", "검색", "대화 검색", "Find or start a conversation"):
        pc.focus = control("field", name, "mom")
        assert look("press enter") is None and look('type "mom\\n"') is None
    pc.windows[SHOP], pc.front = ("chrome", "WhatsApp - Google Chrome"), SHOP
    for name in ("주소창 및 검색창", "地址和搜索栏", "網址與搜尋列", "使用 Google 搜索，或者输入网址", "Address and search bar", "이메일 주소 입력"):
        pc.focus = control("field", name)
        assert look('type "naver.com\\n"') is None, name
    for name in ("#주소록에 메시지 보내기", "Message #주소록", "Message #address", "在 #地址 发消息", "메시지 입력", "Reply to 주소", "스레드에 답글 달기 #주소-변경"):
        pc.focus = control("field", name)
        assert look('type "hi\\n"') == ("send", "hi"), name
    pc.front, pc.focus = CHAT, control("field", "Password", "", password=True)
    pc.at = control("button", "Send")
    assert look("click 5 5", {CHAT: "geheim"}) == ("send", "")  # never shown on the card


def test_other_programs_ask_nothing_for_enter_but_for_a_button(pc):
    pc.front = NOTES
    assert look('type "a\\nb"', {NOTES: "x"}) is None and look("press enter", {NOTES: "x"}) is None
    pc.front = SHOP
    assert look('type "shoes\\n"') is None
    pc.focus = control("button", "결제하기")
    assert look("press enter") == look("press space") == look('type "\\n"') == ("pay", "")
    pc.focus = control("button", "확인")
    assert look("press enter") is None
    pc.at = control("button", "결제하기")
    assert look("click 5 5") == look("double_click 5 5") == look("mouse_down 5 5") == look("drag 5 5 6 6") == ("pay", "")
    assert look("drag 5 5 300 300") is None and look("click 5 5 right") is None


def test_a_password_is_neither_kept_nor_shown(pc):
    typed, pc.focus = {}, control("field", "Password", password=True)
    risky.note(parse_action_line('type "hunter2"'), None, typed)
    assert typed == {} and look("press enter", {CHAT: "me@x.example"}) is None and look('type "hunter2\\n"', typed) is None
    assert look("press enter", typed, must=True) == ("", "")


def test_what_the_user_types_in_another_window_is_not_shown_as_sent(pc, monkeypatch):
    pc.at, pc.focus = control("button", "보내기"), control("field", "", "private")
    assert look("click 5 5", {CHAT: "늦어요"}) == ("send", "private")
    monkeypatch.setattr(uia, "front_window", lambda: NOTES)
    assert look("click 5 5", {CHAT: "늦어요"}) == ("send", "늦어요")


def test_a_control_that_is_not_told_in_time(pc, monkeypatch):
    budgets = []

    def at(*_, budget_s=0.2):
        budgets.append(budget_s)
        return control("button", "결제하기") if budget_s > 0.5 else None

    monkeypatch.setattr(uia, "at", at)
    monkeypatch.setattr(uia, "settle", lambda _budget: budgets.append("settle"))
    pc.front = SHOP
    assert look("click 5 5") == look("click 5 5") == ("pay", "") and budgets == [0.2, "settle", 1.0] * 2
    # Not told at all: by the program and by what was typed there
    monkeypatch.setattr(uia, "at", lambda *_, **__: None)
    pc.windows[SHOP] = ("chrome", "Inbox - me@gmail.com - Gmail - Google Chrome")
    assert look("click 5 5", {SHOP: "Hello"}) == ("send", "Hello") and look("click 5 5") is None
    pc.at, pc.front = None, NOTES
    assert look("click 5 5", {NOTES: "Hello"}) is None


def test_an_earlier_question_to_windows_that_hangs(pc, monkeypatch):
    """Everything after it is answered with None until it is done."""
    pc.front, busy = SHOP, []
    monkeypatch.setattr(uia, "at", lambda *_, **__: None if busy else control("button", "결제하기"))
    monkeypatch.setattr(uia, "focused", lambda: None if busy else control("button", "결제하기"))
    monkeypatch.setattr(uia, "settle", lambda _budget: busy.clear())
    for line in ("click 5 5", "press enter"):
        busy.append(1)
        assert look(line) == ("pay", ""), line


def test_a_browser_is_given_time_to_tell_its_buttons_once(pc, monkeypatch):
    pc.front, told = SHOP, []

    def at(*_, **__):
        told.append(1)
        return control("button", "결제하기") if len(told) == 3 else control("text")

    monkeypatch.setattr(uia, "at", at)
    assert look("click 5 5") == ("pay", "") and len(told) == 3
    assert look("click 5 5") is None and len(told) == 4  # a game in the browser has no names, and is not slowed down


def test_files_are_deleted_by_key_but_not_the_letters_of_a_name(pc):
    pc.front, pc.focus = FILES, control("listitem", "a.txt")
    assert look("press delete") == look("hotkey shift+delete") == look("hotkey ctrl+d") == ("delete", "a.txt")
    pc.all = [control("listitem", name, state=state) for name, state in (("a.txt", "selected"), ("b.txt", "selected"), ("c.txt", ""))]
    assert look("press delete") == ("delete", "a.txt\nb.txt")
    pc.all = uia.Part(pc.all)
    assert look("press delete") == ("delete", "a.txt\nb.txt\n…")
    pc.all = [*pc.all]
    pc.focus = control("field", "이름 바꾸기", "a.txt")
    assert look("press delete") is None
    pc.focus, pc.at = None, control("menuitem", "보내기(N)")
    assert look("click 5 5") is None
    pc.at = control("menuitem", "삭제(D)")
    assert look("click 5 5") == ("delete", "a.txt\nb.txt")
    pc.front = NOTES
    assert look("press delete") is None


def test_mail_is_sent_by_its_own_keys_only(pc):
    pc.windows[SHOP] = ("chrome", "Inbox - me@gmail.com - Gmail - Google Chrome")
    pc.front, pc.focus = SHOP, control("field", "Message Body", "Hello")
    assert look("press enter") is None and look('type "Hi,\\nMom"') is None and look("hotkey ctrl+enter") == ("send", "Hello")
    assert look('type "Hi\\t\\n"') == ("send", "HelloHi")  # Tab leads to the button


def test_a_prompt_for_an_ai_that_the_user_named_is_not_asked_about(pc):
    pc.windows[SHOP] = ("chrome", "Claude - Google Chrome")
    pc.front, pc.at = SHOP, control("button", "메시지 보내기")
    assert look("click 5 5", goal="클로드한테 물어봐") is None and look("click 5 5", goal="물어봐") == ("send", "")
    assert look("click 5 5", goal="클로드한테 물어봐", must=True) == ("send", "")
    pc.windows[SHOP] = ("chrome", "파이썬 질문 - Google Chrome")
    pc.at = control("button", "프롬프트 보내기")
    assert look("click 5 5", goal="챗 GPT에 물어봐") is None and look("click 5 5", goal="엄마에게 보내") == ("send", "")
    pc.at = control("button", "Delete")
    assert look("click 5 5", goal="ask chatgpt") == ("delete", "")


def test_a_terminal_is_no_way_around(pc):
    pc.front = NOTES
    for program in ("mintty", "putty", "wsl"):
        pc.windows[NOTES] = (program, "~")
        assert look('type "rm -rf x\\n"') == ("delete", "rm -rf x")
    pc.windows[NOTES] = ("windowsterminal", "PowerShell")
    assert look('type "Remove-Item a.txt\\n"') == ("delete", "Remove-Item a.txt") and look("press enter", {NOTES: "del x"}) == ("delete", "del x")
    assert look('type "dir\\n"') is None


@pytest.mark.skipif(sys.platform != "win32", reason="its window is a Windows one")
def test_a_classic_console_belongs_to_what_runs_in_it(monkeypatch):
    monkeypatch.setattr(risky.win, "_program_of", lambda pid: ("C:/Git/bin/bash.exe", ""))
    monkeypatch.setattr(risky, "_class", lambda window: "")
    assert risky.of_window(0)[0] == "bash"
    monkeypatch.setattr(risky, "_class", lambda window: "ConsoleWindowClass")
    assert risky._app(*risky.of_window(0)) == "terminal"


# The question

SEND = 'click 5 5'
_jpeg = io.BytesIO()
Image.new("RGB", (100, 100), "white").save(_jpeg, "JPEG")
PICTURE = ScreenFrame(_jpeg.getvalue(), 100, 100, bounds=(0, 0, 100, 100))


ANSWERS = {  # what the user says, by the questions that it is a yes to. "own": one in the model's own words
    "send pay delete settings limit own":
        "응|네.|예|넵|그래|응응|좋아요|맞아요|확인|오케이|해 줘|해 주세요|네, 해도 돼요|해도 됩니다|진행해 주세요|네, 진행해 주세요|네, 그렇게 해 주세요|ㅇㅇ|ㅇㅋ"
        "|어, 그래.|음, 네.|아, 네.|아 예|어, 응|Yes.|ok|go ahead|Sure, please|Uh, yes.|Umm, ok|Um, uh, yes|好的|是的|嗯，好的|可以|确认",
    "send pay own": "보내|보내 줘|네, 보내 주세요.|어, 보내 줘.|아 네 보내 주세요|지금 보내 줘|그대로 보내 줘|네, 이대로 보내 주세요|보내도 돼요|보내도 됩니다|yes, send it",
    "send own": "보내세요|전송|전송해 주세요|네, 전송해 주세요|Send!|发送|好的，发送|嗯，发送",
    "pay own": "결제하세요|결제해 주세요|결제해도 돼|지금 결제해 주세요|구매해 주세요|주문해 주세요|송금해 주세요|이체해 주세요|입금해 주세요|네, 사 주세요|Yes, buy it.|支付|付款",
    "delete own": "지워 줘|어 지워 줘|네, 지워 주세요|바로 삭제해 주세요|삭제|삭제하세요|지워도 됩니다|ok delete|yes, delete it|删除|好的，删掉",
    "settings": "바꿔 줘|바꿔 주세요|네, 변경해 주세요|Change it|更改",
    "limit": "계속해 줘|계속해 주세요|계속 진행해 줘|더 써|더 써도 됩니다|네 더 써도 돼요|네 써도 됩니다|허용|keep going|continue|继续|允许",
    "no": "아니|아니요.|아뇨|어, 아뇨|어 아니|음 하지 마|음, 사지 마|취소|취소해 주세요|아니, 하지 마|보내지 마|지우지 마|안 보내|안 돼요"
          "|No.|cancel|don't|Uh, no|Uh-uh.|Uh-uh, don't send it|No, don't send it|not now|不要|嗯，不要|不是|否|取消|别发",
    "": "|음|어...|음, 음|嗯|嗯嗯|uh|Um...|uh-huh|응?|네？|Yes?!|더 써도 돼?"
        "|지금|바로|그대로|네, 지금|계속|먼저 보여 줘|어 지금 보내지 마|안 해도 돼|해도 돼?|안 보내도 돼|안 사도 돼|주문 취소해 줘|지우면 안 돼|바꾸지 마"
        "|아예|아예 보내지 마|아네|아 그래|아니면 삭제해|어서 보내|어제 보내|어떻게 해|음식 보내|음식 사 줘|어묵 사 줘"
        "|내일 보내 줘|보내기 전에 보여 줘|아니 내일 보내|응 근데 7시로 바꿔|어 근데 7시로 바꿔|엄마한테 보내 줘|고쳐 써 줘|더 써 줘|확인해 줘|그래서"
        "|지금 주문하세요|지금 결제하세요|바로 결제하세요|지금 바로 결제하세요|Uh-uh, ok|uh-uh, please|uh uh pay|결제 내역|전송 완료|멈춰|yesterday|no problem|send it tomorrow|buy now|please don't|pay attention|umbrella"
        "|好的，等一下|是不是|先不要发送|发送给妈妈|对不起",
}


@pytest.mark.parametrize("about", ["send", "pay", "delete", "settings", "limit", "own"])
def test_only_a_whole_yes_to_this_question_or_a_no_is_an_answer(about):
    wrong = {text: got for to, texts in ANSWERS.items() for text in texts.split("|")
             if (got := _answer_in(text, about)) is not (False if to == "no" else True if about in to.split() else None)}
    assert wrong == {}


@pytest.fixture
def app(tmp_path, monkeypatch, pc):
    """A session with a client that says it has done everything. `carried`: what it was told to do."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(risky, "hits_us", lambda points: pc.own)
    monkeypatch.setattr(risky, "come_back", lambda *_: None)
    monkeypatch.setattr(skydive_session, "_REACTION_S", 0.0)
    session, session.started = _session(tmp_path, wake=False)
    session.mode, session.carried, emit = "drive", [], session.emit
    session.latest_app_frame = ScreenFrame(b"", 100, 100)
    session.client_capabilities = {"confirm"}
    session.runtime.ask_user = lambda *a: session.ask_user(session.crew.default, *a)
    pc.at, pc.focus = control("button", "보내기"), control("field", "", "늦어요")

    async def answer(kind, **data):
        await emit(kind, **data)
        if kind == "computer.commands":
            session.carried += [data["cmds"][0]["line"]] * (not data["cmds"][0]["line"].startswith("done"))
            session._resolve(data["cmds"][0]["cmd_id"], {"ok": True})

    session.emit = answer
    return session


async def asked(session, line=SEND, *, count=1):
    """The command, under way, once the user is being asked about it."""
    task = asyncio.create_task(session._wire_executor.execute(parse_action_line(line), session.latest_app_frame))
    async with asyncio.timeout(3):
        while len(session.ws.of("confirm.request")) < count or session.question is None:
            assert not task.done(), task.result()
            await asyncio.sleep(0.005)
    return task, session.ws.of("confirm.request")[-1]


async def do(session, line=SEND):
    return await asyncio.wait_for(session._wire_executor.execute(parse_action_line(line), session.latest_app_frame), 3)


async def client(session, kind, **data):
    await session.handle_json(json.dumps({"type": kind, "data": data}))


def test_yes_and_no_on_the_card(app):
    async def run():
        task, question = await asked(app)
        assert (question["question"], question["detail"]) == ("send", "엄마\n[보내기]\n늦어요") and app.carried == []
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
        assert (await task).ok and app.carried == ["click 5 5"] and app.ws.of("confirm.closed") == [{"confirm_id": question["confirm_id"]}]

        task, question = await asked(app, count=2)  # a yes is for one message
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved="true")  # whatever is not a yes is none
        done = await task
        assert not done.ok and done.error == risky.NO and len(app.carried) == 1
        # Neither again nor in another way
        assert (await do(app)).error == (await do(app, "press enter")).error == risky.NO and len(app.ws.of("confirm.request")) == 2
        await _say(app, "이제 보내도 돼")  # until the user says something new
        task, question = await asked(app, count=3)
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
        assert (await task).ok

    asyncio.run(run())


@pytest.mark.parametrize("now, goes", [({}, True), ({"bounds": (0, 0, 50, 50)}, True), ({"id": "2"}, False), ({"name": "삭제"}, False), ({"enabled": False}, False)])
def test_nothing_is_clicked_that_has_come_up_since_the_last_look(app, pc, now, goes):
    """Neither is the user asked about it."""
    meant = control("button", "다음")
    pc.at = replace(meant, **now)
    done = asyncio.run(app._wire_executor.execute(replace(parse_action_line("click 5 5"), on=meant), app.latest_app_frame))
    assert (done.ok, done.error, len(app.carried)) == ((True, None, 1) if goes else (False, risky.GONE, 0)) and app.question is None


def test_the_question_is_kept_for_the_second_try_and_the_yes_for_a_button_drawn_anew(app, pc):
    async def run():
        meant = control("button", "차단")
        await do(app, 'confirm "민수를 차단할까요?"')
        pc.at, click = replace(meant, id="2"), replace(parse_action_line("click 5 5"), on=meant)
        assert (await app._wire_executor.execute(click, app.latest_app_frame)).error == risky.GONE and app.question is None
        pc.at = meant
        task = asyncio.create_task(app._wire_executor.execute(click, app.latest_app_frame))
        async with asyncio.timeout(3):
            while app.question is None:
                await asyncio.sleep(0.005)
        pc.at = replace(meant, id="3")
        await client(app, "confirm.reply", confirm_id=app.question.id, approved=True)
        assert (await task).ok and app.carried == ["click 5 5"]

    asyncio.run(run())


def test_nobody_answers(app, monkeypatch):
    monkeypatch.setattr(skydive_session, "_ANSWER_S", 0.05)
    done = asyncio.run(do(app))
    assert done.error == risky.NOBODY and app.carried == [] and app.question is None and app.ws.of("confirm.closed")


def test_the_answer_is_said_or_typed_without_the_wake_word(app):
    async def run():
        app.runtime.cfg.voice.wake_enabled, app._awake = True, False
        for n, (answer, expected) in enumerate({"네, 보내 줘.": None, "아니": risky.NO}.items(), 1):
            task, _ = await asked(app, count=n)
            await _say(app, "음...")
            await _say(app, "내일 날씨가 좋대")  # overheard
            assert not task.done()
            await _say(app, answer)
            assert (await task).error == expected
        app._refused.clear()
        for n, (answer, expected) in enumerate({"응": None, "아니요": risky.NO}.items(), 3):
            task, _ = await asked(app, count=n)
            await client(app, "input.text.append", text=answer)
            assert (await task).error == expected
        assert app.started == [] and len(app.carried) == 2

    asyncio.run(run())


def test_other_words_mean_not_now_and_reach_the_task(app):
    async def run():
        task, _ = await asked(app)
        await _say(app, "아니 7시로 바꿔 줘")
        assert (await task).error == risky.SOMETHING_ELSE and app.started == ["아니 7시로 바꿔 줘"]
        task, _ = await asked(app, count=2)  # so it may ask again, about the new one
        await client(app, "input.text.append", text="잠깐만")
        assert (await task).error == risky.SOMETHING_ELSE and app.started[1:] == ["잠깐만"]
        assert app.carried == []

    asyncio.run(run())


def test_what_is_no_answer(app, monkeypatch):
    async def run():
        class Stranger:
            enrolled = True
            score = staticmethod(lambda pcm: 0.0)

        task, question = await asked(app)
        app.live_on, (mine, app.speaker) = True, (app.speaker, Stranger())
        await _say(app, "네")
        app.speaker = mine
        assert not task.done()
        # What the user had begun to say before they saw the question
        app.question = skydive_session._Question(question["confirm_id"], "send", time.monotonic() + 9)
        await _say(app, "네")
        assert not task.done()
        app.question = skydive_session._Question(question["confirm_id"], "send", 0.0)
        # The AI itself, by its shell
        assert not (await app.app_command("send", {"text": "yes"}))["ok"] and not task.done()
        # Another task that clicks there meanwhile
        app_own = risky.hits_us
        monkeypatch.setattr(risky, "hits_us", lambda points: True)
        assert (await do(app, "click 9 9")).error == (await do(app, 'type "yes"')).error == risky.OURS
        monkeypatch.setattr(risky, "hits_us", app_own)
        assert app.carried == [] and not task.done()
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
        assert (await task).ok

    asyncio.run(run())


SETTINGS, BAR = 8, 9  # MiniSkydive's own windows
hits_us = risky.hits_us


@pytest.fixture
def own(app, pc, monkeypatch):
    """The app is connected and has told its process."""
    monkeypatch.setattr(risky, "hits_us", hits_us)
    monkeypatch.setattr(risky, "_titled", lambda window: window != BAR)
    monkeypatch.setattr(uia, "_pid", lambda window: 77 if window in (SETTINGS, BAR) else window)
    monkeypatch.setattr(uia, "apps", [77])
    monkeypatch.setattr(risky.win, "_windows_to_skip", lambda: [])
    monkeypatch.setattr(risky.win, "_get_uipi_dlls", lambda: (None, None, SimpleNamespace(GetForegroundWindow=lambda: pc.front), None, False))
    pc.windows = {**pc.windows, SETTINGS: ("miniskydive", "MiniSkydive"), BAR: ("miniskydive", "MiniSkydive")}
    pc.at, pc.focus, app.app_pid = control("text"), None, 77
    return app


@pytest.mark.parametrize("asks", [True, False])
def test_the_ai_never_operates_miniskydive_itself(own, pc, asks):
    """Its settings can switch off that the user is asked, and that their passwords are hidden."""
    async def run():
        own.runtime.cfg.agent.confirm_actions = asks
        mouse = ("click 5 5", "double_click 5 5", "right_click 5 5", "mouse_down 5 5", "drag 5 5 50 50", "scroll 5 5 0 100")
        keys = ("press space", "press enter", 'type "x"', "hotkey alt+f4", "rhythm 100 900 d=400 f=500")
        for pc.front, lines in ((SETTINGS, mouse + keys), (BAR, mouse)):
            assert [(await do(own, line)).error for line in lines] == [risky.OWN] * len(lines)
        assert own.carried == []
        pc.front = SETTINGS
        rest = ["move 5 5", "mouse_up 5 5", "hotkey win+d", "press volumeup"]
        assert [(await do(own, line)).error for line in rest] == [None] * 4 and (await do(own, "wait 50")).ok
        pc.front = BAR  # it still has the keyboard after a typed request
        assert (await do(own, "press win+r")).ok and (await do(own, 'type "x"')).ok
        pc.front = NOTES
        assert (await do(own)).ok
        # Neither another device nor a dry run has these windows
        own.runtime.cfg.agent.device_target = "android"
        assert not own.on_windows
        own.runtime.cfg.agent.device_target, own.mode, pc.front = "windows", "dry-run", SETTINGS
        assert (await do(own)).ok

    asyncio.run(run())


def test_no_click_goes_to_the_picture_of_the_ais_own_screen(app, pc, monkeypatch):
    """Two that the AI sent there did nothing, and it was told that they were done. The window's own buttons and title bar still work."""
    app.runtime.agents, app.client_capabilities = SimpleNamespace(screen=SimpleNamespace(viewer=NOTES)), {"confirm", "rhythm"}
    hit, names = [0], {NOTES: "IHWindowClass", CHAT: "WindowsForms10.Window.8.app.0", SHOP: "Chrome_WidgetWin_1"}
    monkeypatch.setattr(risky.win, "_get_uipi_dlls", lambda: (None, None, SimpleNamespace(WindowFromPoint=lambda _: hit[0]), None, False))
    monkeypatch.setattr(risky, "_class", names.get)
    monkeypatch.setattr(uia, "_pid", lambda window: NOTES if window != SHOP else SHOP)
    pc.at = control("text")

    async def run():
        for hit[0], error in ((NOTES, risky.THEIRS), (CHAT, None), (SHOP, None)):
            assert (await do(app, "click 5 5")).error == (await do(app, "tune space 5 5")).error == error
        assert app.carried == ["click 5 5", "tune space 5 5"] * 2
        hit[0] = NOTES
        assert (await do(app, "mouse_up 5 5")).ok  # or the button would stay down
        hit[0], app.runtime.agents.screen.viewer = NOTES, 0  # it is not on
        assert (await do(app, "click 5 5")).ok

    asyncio.run(run())


@pytest.mark.parametrize("game", ["tune space 5 5", 'cues a="a door opens" b="a lamp goes on" 5 5'], ids=["tune", "cues"])
def test_the_click_that_starts_a_game_is_asked_about_like_any_other(app, pc, game):
    async def run():
        task, question = await asked(app, game)
        assert app.carried == []
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=False)
        assert not (await task).ok and app.carried == []

    asyncio.run(run())


def test_the_card_over_the_button_is_gone_before_the_click(own, pc, monkeypatch):
    """A said yes gets there before the app has closed it."""
    async def run():
        pc.at = control("button", "보내기")
        task, question = await asked(own)
        monkeypatch.setattr(risky, "window_at", lambda x, y: BAR)
        monkeypatch.setattr(risky, "come_back", lambda *_: monkeypatch.setattr(risky, "window_at", lambda x, y: pc.front))
        await client(own, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
        assert (await task).ok and own.carried == ["click 5 5"]

    asyncio.run(run())


def test_the_process_of_the_app_is_known_while_it_is_connected(app, monkeypatch):
    monkeypatch.setattr(uia, "apps", [77])  # its connection before this one has not ended yet
    known, messages = [], [{"mode": "drive", "pid": pid} for pid in ("5", True, 0, 77, 78)]

    async def receive():
        known.append(list(uia.apps))
        return {"type": "websocket.receive", "text": json.dumps({"type": "session.create", "data": messages.pop(0)})} if messages else {"type": "websocket.disconnect"}

    async def accept():
        pass

    app.base_runtime.cfg.agent.dry_run, app.ws.receive, app.ws.accept = True, receive, accept
    asyncio.run(asyncio.wait_for(app.run(), 5))
    assert known == [[77]] * 4 + [[77, 77]] * 2 and uia.apps == [77]


def test_a_yes_does_not_count_for_another_screen(app, pc):
    async def run():
        async def yes(line, change, count):
            task, question = await asked(app, line, count=count)
            before = dict(vars(pc))
            change()
            await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
            error = (await task).error
            vars(pc).clear()
            vars(pc).update(before)
            return error

        changes = [lambda: setattr(pc, "front", SHOP), lambda: setattr(pc, "at", control("button", "삭제")), lambda: setattr(pc, "at", None),
                   lambda: setattr(pc, "focus", control("field", "", "사랑해요"))]
        for n, change in enumerate(changes, 1):
            assert await yes(SEND, change, n) == risky.CHANGED
        assert await yes("press enter", changes[0], 5) == await yes("press enter", changes[3], 6) == risky.CHANGED
        # Another chat in the same window, by its title or only by the name of the field
        assert await yes(SEND, lambda: setattr(pc, "windows", {CHAT: ("kakaotalk", "아빠")}), 7) == risky.CHANGED
        pc.focus = control("field", "엄마에게 메시지", "늦어요")
        assert await yes("press enter", lambda: setattr(pc, "focus", control("field", "아빠에게 메시지", "늦어요")), 8) == risky.CHANGED
        assert app.carried == [] and await yes(SEND, lambda: None, 9) is None
        assert await yes(SEND, lambda: setattr(pc, "windows", {CHAT: ("kakaotalk", "(3) 엄마")}), 10) is None  # only a new message

    asyncio.run(run())


def test_titles_that_name_the_same_page():
    same = [("#general - Slack", "! #general - 1 new item - Slack"), ("Discord | #a | S", "(3) Discord | #a | S"), ("Gmail - Edge", "Gmail 외 3페이지 - Edge")]
    assert [pair for pair in same if risky._page(pair[0]) != risky._page(pair[1])] == []
    assert risky._page("주문서 1 - Chrome") != risky._page("주문서 2 - Chrome")


@pytest.mark.parametrize("stop", ["nack", "esc", "stop"])
def test_stop_ends_the_question(app, stop):
    async def run():
        del app.runtime.submit_text
        app.runtime.llm = Model(["click 5 5"])
        await app._start_task("엄마한테 늦는다고 보내", source="text")
        async with asyncio.timeout(3):
            while app.question is None:
                await asyncio.sleep(0.005)
        if stop == "nack":
            await client(app, "computer.input.nack", scope="user")
        elif stop == "esc":
            app._on_global_esc(False)
        else:
            await _say(app, "멈춰")
        async with asyncio.timeout(3):
            while app.question is not None or not any(t["state"] == "stopped" for t in app.ws.of("task.updated")):
                await asyncio.sleep(0.005)
        assert app.carried == [] and app.ws.of("confirm.closed")
        await app.runtime.aclose()

    asyncio.run(run())


class Model:
    """Gives one reply after the other, and keeps what it was asked."""

    last_usage, last_ttft_ms = {}, 1.0

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    async def stream_fast_action(self, messages):
        self.asked.append(json.dumps(messages, ensure_ascii=False))
        await asyncio.sleep(0.05)
        yield (self.replies.pop(0) if self.replies else 'done "ok"') + "\n"

    async def reflect_low_thinking(self, messages):
        self.asked.append(json.dumps(messages, ensure_ascii=False))
        from skydive_agent.llm.client import LLMCallResult

        return LLMCallResult(content='{"task_completed": false, "should_continue": false, "next_action_plan": ""}', elapsed_ms=1.0)


def test_after_a_no_the_rest_of_the_reply_is_left_out_and_the_model_knows_why(app):
    async def run():
        del app.runtime.submit_text
        model = app.runtime.llm = Model(['confirm "엄마에게 \'늦어요\' 보내기"\nclick 5 5\nsay "보냈어요"\ndone "sent"', 'say "안 보냈어요"\ndone "ok"'])
        await app._start_task("엄마한테 늦는다고 보내", source="text")
        async with asyncio.timeout(5):
            while app.question is None:
                await asyncio.sleep(0.005)
            question = app.ws.of("confirm.request")[0]
            assert question["question"] == "send" and question["detail"].startswith("엄마에게 '늦어요' 보내기\n엄마\n")
            await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=False)
            while not app.runtime.is_idle:
                await asyncio.sleep(0.005)
        assert [s["text"] for s in app.ws.of("say")] == ["안 보냈어요"] and app.carried == []
        assert risky.NO in json.loads(json.dumps(model.asked[1])).replace('\\"', '"')
        await app.runtime.aclose()

    asyncio.run(run())


def test_the_model_can_ask_about_anything_by_itself(app, pc):
    async def run():
        pc.at = control("button", "차단")
        assert (await do(app)).ok  # it did not ask, and this is no name to know
        assert (await do(app, 'confirm "민수를 차단할까요?"')).ok and app.question is None
        await do(app, "scroll 5 5 0 100")  # only for what acts
        pc.at = control("field", "", "")
        assert (await do(app)).ok and (await do(app, 'type "x"')).ok and app.question is None
        pc.at = control("button", "차단")
        task, question = await asked(app)
        assert question["question"] == "민수를 차단할까요?" and question["detail"] == "엄마\n[차단]"
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=False)
        assert (await task).error == risky.NO == (await do(app)).error  # nor without asking
        pc.windows = {CHAT: ("kakaotalk", "(1) 엄마")}
        assert (await do(app)).error == risky.NO
        pc.at = control("button", "닫기")
        assert (await do(app)).ok
        await do(app, 'confirm "x"')
        app.runtime.goal_at = time.monotonic()  # another request
        assert (await do(app)).ok

    asyncio.run(run())


def test_the_question_is_not_for_what_was_ordered_before(app, pc):
    """`every` and `when` go on by themselves, and may come in between."""
    async def run():
        pc.at, pc.focus = control("button", "차단"), None
        ordered = replace(parse_action_line("press a"), ordered=True)
        await do(app, 'confirm "민수를 차단할까요?"')
        assert (await app._wire_executor.execute(ordered, app.latest_app_frame)).ok and app.question is None
        task, question = await asked(app)
        assert question["question"] == "민수를 차단할까요?"
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=False)
        assert (await task).error == risky.NO

    asyncio.run(run())


def test_what_is_followed_is_let_go_without_a_question_and_looked_at_where_it_is_found(app, pc, monkeypatch):
    let_go = []
    monkeypatch.setattr(skydive_session.win.WindowsExecutor, "stop_following", lambda self: let_go.append(1))

    async def run():
        assert (await do(app, "follow off")).ok and let_go and app.ws.of("confirm.request") == [] and app.carried == []
        cmd = parse_action_line("follow 50 50")
        assert app._wire_executor._may_press(cmd, (5, 5)) == risky.MOVED  # the thing has gone to where "보내기" is
        pc.at = control("image", "card")
        assert app._wire_executor._may_press(cmd, (5, 5)) is None

    asyncio.run(run())


def test_what_the_model_asks_about_is_also_typed_or_opened(app, pc, monkeypatch):
    opened = []

    async def open_page(cmd, _frame):
        opened.append(cmd.args["text"])
        return ActionResult(cmd)

    monkeypatch.setattr(app._wire_executor, "_open", open_page)

    async def run():
        pc.front = NOTES
        await do(app, 'confirm "이 명령을 실행할까요?"')
        assert (await do(app, 'type "a\\nb"')).ok  # more is to come
        task, question = await asked(app, 'type "go\\n"')
        assert question["question"] == "이 명령을 실행할까요?"
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=True)
        assert (await task).ok and (await do(app, 'type "go\\n"')).ok and len(app.carried) == 3

        assert (await do(app, "open_url a.example")).ok
        await do(app, 'confirm "구독을 해지할까요?"')
        task, question = await asked(app, "open_url a.example/cancel", count=2)
        assert (question["question"], question["detail"]) == ("구독을 해지할까요?", "a.example/cancel")
        await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=False)
        assert (await task).error == (await do(app, "open_url a.example/cancel")).error == risky.NO
        assert (await do(app, "open_url b.example")).ok and len(opened) == 2 and len(app.ws.of("confirm.request")) == 2

    asyncio.run(run())


def test_the_question_does_not_wait_for_another_command(own, pc):
    """The one it was for has failed before the user could be asked."""
    async def run():
        await do(own, 'confirm "민수를 차단할까요?"')
        pc.front = SETTINGS
        assert (await do(own)).error == risky.OWN + risky.ASK_AGAIN and (await do(own)).error == risky.OWN
        pc.front = CHAT
        assert (await do(own)).ok and own.ws.of("confirm.request") == []

    asyncio.run(run())


@pytest.mark.parametrize("first", ['confirm "민수를 차단할까요?"\nclick #1', 'confirm "민수를 차단할까요?"\n~click #1'])
def test_nor_for_one_after_a_control_that_is_not_there(app, pc, monkeypatch, first):
    block = control("button", "차단", window=NOTES)
    advert = replace(control("button", "닫기", window=NOTES), id="2")
    shown = [block, advert]  # it covers the other one
    fake = SimpleNamespace(Control=uia.Control, front_window=lambda: NOTES, visible_windows=lambda: [SimpleNamespace(handle=NOTES, bounds=(0, 0, 100, 100))],
                           read=lambda *_, **__: list(shown), at=lambda *_, **__: shown[-1], now=lambda c, **_: c if c is shown[-1] else None)
    for module in (controls, runtime, task_crew):
        monkeypatch.setattr(module, "uia", fake)
    monkeypatch.setattr(controls, "_LOOK_S", 0)
    monkeypatch.setattr(uia, "at", lambda *_, **__: shown[-1])
    pc.front, pc.focus = NOTES, None

    async def run():
        del app.runtime.submit_text
        agent = app.runtime.cfg.agent
        agent.dry_run, agent.device_target, agent.post_action_settle_ms, agent.coord_space = False, "windows", 0, "pixel"
        app.runtime._frame_provider = lambda seq: replace(PICTURE, seq=seq)
        model = app.runtime.llm = app.runtime.reflector.llm = Model([*first.split("~"), "click #2", 'confirm "민수를 차단할까요?"\nclick #1', 'done "ok"'])
        await app._start_task("민수 차단해", source="text")
        async with asyncio.timeout(8):
            while not app.runtime.is_idle:
                await asyncio.sleep(0.005)
                if app.carried and len(shown) == 2:
                    shown.pop()
                if app.question is not None:
                    await client(app, "confirm.reply", confirm_id=app.question.id, approved=True)
        assert [q["detail"].splitlines()[-1] for q in app.ws.of("confirm.request")] == ["[차단]"] and len(app.carried) == 2
        assert sum(risky.ASK_AGAIN[2:] in asked.replace('\\\\\"', '"') for asked in model.asked[:3]) >= 1
        await app.runtime.aclose()

    asyncio.run(run())


def test_the_question_of_one_realtime_task_does_not_wait_for_the_next(app, pc):
    async def run():
        bridge, pc.at = app._ensure_realtime_bridge(), control("button", "차단")
        await bridge._open_task("민수 차단해")
        assert app.runtime._current_goal == "민수 차단해"
        await do(app, 'confirm "민수를 차단할까요?"')
        await bridge._close_task("completed", "done")
        assert app.runtime._current_goal is None
        await asyncio.sleep(0.02)  # the clock of Windows goes on in steps
        await bridge._open_task("창 닫아")
        assert (await do(app)).ok and app.ws.of("confirm.request") == []

    asyncio.run(run())


def test_what_is_pasted_beside_the_tasks_is_known_too(app, monkeypatch):
    monkeypatch.setattr(type(app.crew), "takes_requests", True)
    monkeypatch.setattr(quick_actions, "aim", lambda *_: quick_actions.Quick(parse_action_line("press ctrl+v")))
    app.crew.room = SimpleNamespace(turn=lambda _: contextlib.nullcontext(), use=None)

    async def run():
        assert await app._act_beside("붙여넣어 줘") and app.typed == {CHAT: "(Ctrl+V)"}

    asyncio.run(run())


def test_a_no_does_not_count_for_a_later_run_of_the_schedule(app):
    async def run():
        for n in (1, 2):
            await app.run_scheduled("임시 파일 정리해 줘")
            await asyncio.sleep(0.02)  # the clock of Windows goes on in steps
            task = asyncio.create_task(app.runtime.ask_user("delete", "del a.txt"))
            async with asyncio.timeout(3):
                while len(app.ws.of("confirm.request")) < n or app.question is None:
                    await asyncio.sleep(0.005)
            await client(app, "confirm.reply", confirm_id=app.question.id, approved=False)
            assert await task is False and await app.runtime.ask_user("delete", "del b.txt") is False
        assert len(app.ws.of("confirm.request")) == 2

    asyncio.run(run())


def test_the_limit_of_the_day_is_agreed_to_in_its_own_words(app):
    async def run():
        task = asyncio.create_task(app.runtime.ask_user("$5 of $5 are used. Go on?", ""))
        async with asyncio.timeout(3):
            while app.question is None:
                await asyncio.sleep(0.005)
        await client(app, "input.text.append", text="계속해 줘")
        assert await task is True and app.ws.of("confirm.request")[0]["question"] == "$5 of $5 are used. Go on?"

    asyncio.run(run())


def test_who_is_not_asked(app, pc):
    async def run():
        app.runtime.cfg.agent.confirm_actions = False
        assert (await do(app)).ok and (await do(app, 'confirm "x"')).ok and (await do(app)).ok  # the user has turned it off
        app.runtime.cfg.agent.confirm_actions, app.runtime.ask_user, app.client_capabilities = True, None, set()  # an older client
        assert (await do(app)).ok and (await do(app, 'confirm "x"')).error == risky.NOT_ASKED
        assert app.ws.of("confirm.request") == []

    asyncio.run(run())


def test_half_a_sentence_sends_nothing(app):
    async def run():
        app.runtime._state = "early_acting"
        assert (await do(app)).error == risky.WHILE_SPEAKING and app.ws.of("confirm.request") == [] == app.carried

    asyncio.run(run())


def test_the_connection_ends_while_the_user_is_asked(app):
    async def run():
        del app.runtime.submit_text
        app.runtime.llm = Model(["click 5 5"])
        app.base_runtime.cfg.agent.dry_run = True

        async def receive():
            if not app.ws.of("confirm.request"):
                await asyncio.sleep(0.01)
                if not app._tasks:
                    return {"type": "websocket.receive", "text": json.dumps({"type": "input.text.append", "data": {"text": "보내"}})}
                return {"type": "websocket.receive"}

            async def gone(raw):
                raise RuntimeError("the connection is closed")

            app.ws.send_text = gone
            return {"type": "websocket.disconnect"}

        async def accept():
            pass

        app.ws.receive, app.ws.accept = receive, accept
        await asyncio.wait_for(app.run(), 5)
        assert app.question is None and app.carried == [] and app.runtime.is_idle

    asyncio.run(run())


def test_a_shell_command_that_deletes(app, monkeypatch):
    ran = []

    async def shell(command, **_):
        ran.append(command)
        return "ran"

    monkeypatch.setattr("skydive_agent.agent.runtime.run_safe_bash", shell)

    async def run():
        assert await app.runtime._run_bash("dir") == "ran"
        for n, approved in enumerate((True, False), 1):
            task = asyncio.create_task(app.runtime._run_bash("del a.txt"))
            while len(app.ws.of("confirm.request")) < n:
                await asyncio.sleep(0.005)
            question = app.ws.of("confirm.request")[-1]
            assert (question["question"], question["detail"]) == ("delete", "del a.txt")
            await client(app, "confirm.reply", confirm_id=question["confirm_id"], approved=approved)
            if approved:
                assert await task == "ran"
            else:
                assert risky.NO in (await task).format_text()
        assert risky.NO in (await app.runtime._run_bash("rd /s /q x")).format_text() and ran == ["dir", "del a.txt"]
        app.runtime.cfg.agent.confirm_actions = False
        assert await app.runtime._run_bash("del b.txt") == "ran"

    asyncio.run(run())


def test_the_command_that_asks_is_read_only_with_quotes():
    assert parse_action_line('confirm "엄마에게 "늦어요" 보내기"').args == {"text": '엄마에게 "늦어요" 보내기'}
    assert parse_action_line("Confirm the order went through") is None and parse_action_line('confirm ""') is None
    parser = LineActionParser()
    assert [c.args.get("text") for c in parser.feed('confirm "두 줄\n보내기"\npress enter\n')] == ["두 줄\n보내기", None]


def test_only_who_can_be_asked_is_told_of_it():
    with_it = build_system_prompt("windows", asks_first=True)
    assert 'confirm "QUESTION"' in with_it and "Sending, paying, deleting" in with_it
    assert "they will be asked at that time" in with_it and "approval before something" not in with_it
    for target in ("windows", "macos", "linux", "android"):
        plain = build_system_prompt(target)
        assert "confirm \"" not in plain and "__CONFIRM" not in plain
        assert "will be asked" not in plain and plain.count("or approval before something irreversible or paid") == 2
        assert target == "windows" or build_system_prompt(target, asks_first=True) == plain


def test_one_task_asks_while_another_goes_on(tmp_path, monkeypatch, pc):
    """Two leads at one mouse: who is waiting for the user does not hold it."""
    async def run():
        world = _World(tmp_path, monkeypatch)
        await world.handle_json(json.dumps({"type": "session.create", "data": {"capabilities": ["confirm"], "mode": "drive"}}))
        chat, game = world.desk.new("엄마", rect=(0, 0, 200, 300)), world.desk.new("game", rect=(200, 0, 400, 300))
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(risky, "hits_us", lambda points: False)
        monkeypatch.setattr(risky, "window_at", lambda x, y: world.desk.at(x, y))
        monkeypatch.setattr(risky, "of_window", lambda handle: ("KakaoTalk", world.desk.titles.get(handle, "")))
        monkeypatch.setattr(uia, "front_window", world.desk.foreground)
        monkeypatch.setattr(uia, "at", lambda x, y: control("button", "보내기" if x < 200 else "주사위"))
        monkeypatch.setattr(uia, "focused", lambda: control("field", "", "늦어요"))
        monkeypatch.setattr(risky.win, "map_windows_coords", lambda x, y, **_: (x, y))
        world.crew.room = UsersRoom(world.desk, "pixel")
        leads = [world.crew._make_lead(name, None) for name in ("task-a", "task-b")]
        for lead, window in zip(leads, (chat, game)):
            world.crew.room.join(lead.name)
            world.crew.room._hand_over({window}, lead.name)
        assert all(lead.runtime.asks_first and lead.runtime.ask_user for lead in leads)

        def click(lead, x):
            return asyncio.create_task(lead.runtime.executor.execute(parse_action_line(f"click {x} 100"), world.desk.picture()))

        finds = leads[0].runtime.executor._may_press
        assert "not yours" in finds(parse_action_line("follow 50 50"), (300, 100)) and finds(parse_action_line("follow 50 50"), (50, 250)) == risky.MOVED
        sending = click(leads[0], 100)
        await world.until(lambda: world.question is not None)
        for _ in range(3):
            assert (await asyncio.wait_for(click(leads[1], 300), 3)).ok
        assert not sending.done() and world.played("엄마") == 0 and world.played("game") == 3
        question = next(d for k, d in world.sent if k == "confirm.request")
        await world.handle_json(json.dumps({"type": "confirm.reply", "data": {"confirm_id": question["confirm_id"], "approved": True}}))
        assert (await sending).ok and world.played("엄마") == 1
        await world.close()

    asyncio.run(run())


def test_helpers_leave_it_undone_and_report_it(tmp_path, monkeypatch, pc):
    """Nobody can be asked from the hidden browser and the AI's own screen."""
    ran = []

    async def shell(command, **_):
        ran.append(command)
        return "ran"

    monkeypatch.setattr("skydive_agent.agent.runtime.run_safe_bash", shell)

    class Web(_Web):
        async def pressed(self, *_):
            return button

    async def run():
        nonlocal button
        rt, screen, web = _owner(tmp_path, ""), _Screen(), Web()
        rt.agents = AgentTeam(screen, web, rt, _nobody)
        helper = _Helper(rt, rt.agents, "a", None)
        hands, helper._hands.job = helper._hands, "ChatGPT에 물어봐"
        frame = ScreenFrame(b"", 100, 100)

        async def go(line):
            return (await hands.execute(parse_action_line(line), frame)).error

        async def everything():
            errors = [await go("click 5 5"), await go("press enter")]
            hands._place = "screen"
            screen.room._typed.clear()
            errors += [await go("open_app kakaotalk"), await go('type "늦어요"'), await go("press enter")]
            hands._place = ""
            await go("open_url x.example")
            return errors, (await helper._run_bash("del a.txt"))

        await go("open_url x.example")
        monkeypatch.setattr(screen, "on", True)
        assert (await everything())[0] == [None] * 5  # the user has not asked to be asked
        rt.ask_user = _nobody
        errors, bash = await everything()
        assert errors == [risky.NEEDS_YES, risky.NEEDS_YES, None, None, risky.NEEDS_YES] and risky.NEEDS_YES in bash.format_text()
        assert await go('confirm "x"') == await go('click 5 5 "Send"') == await go("click 5 5 # Send") == risky.NEEDS_YES
        button = ["Send prompt", "button", True]
        assert await go("click 5 5") is None
        button = None
        assert await go("click 5 5") is None
        rt.cfg.agent.confirm_actions = False
        button = ["Pay now", "button", False]
        assert await go("click 5 5") is None

    button = ["Send", "button", True]
    asyncio.run(run())


async def _nobody(*_):
    return None


def test_a_realtime_model_is_told_that_the_user_refused():
    done, sent = [], []

    async def execute(cmd, _frame):
        done.append(cmd.raw or cmd.verb)
        return ActionResult(cmd, ok=cmd.verb != "click", error=risky.NO if cmd.verb == "click" else None)

    async def send(message):
        sent.append(json.dumps(message, ensure_ascii=False))

    async def run():
        frame = ScreenFrame(b"", 100, 100)
        bridge = RealtimeSessionBridge(
            cfg_getter=lambda: LLMConfig(dialect="openai_realtime"), coord_space_getter=lambda: "pixel", max_steps_getter=lambda: 9,
            latest_frame_getter=lambda: frame, fresh_frame_capturer=_nobody, action_executor=execute, event_emitter=_nobody, label_setter=_nobody,
            on_task_open=_nobody, on_task_close=_nobody, pcm24_to_16k=bytes, common_instructions_getter=lambda: "")
        bridge.provider, bridge._ws_send, bridge._attach_openai_screen_item_if_needed = "openai_realtime", send, _nothing
        for line in ("click 5 5", 'say "sent"', 'done "sent"', None):
            bridge._exec_queue.put_nowait(line)
        worker = asyncio.create_task(bridge._action_worker_loop())
        async with asyncio.timeout(3):
            while len(sent) < 2:
                await asyncio.sleep(0.005)
            assert risky.NO in json.loads(sent[0])["item"]["content"][0]["text"] and len(done) == 1
            bridge._exec_queue.put_nowait('say "not sent"')  # its answer to that is heard
            while len(done) < 2:
                await asyncio.sleep(0.005)
        worker.cancel()

    asyncio.run(run())


async def _nothing(*_, **__):
    return None


def test_yes_and_no_stay_on_the_screen_whatever_the_ai_asks():
    def ask(question):
        card = ui_components.RichWindowsUIMixin()
        card.tk, card.p, card._bar_w, card.live_on = Mock(), Mock(), 500, False
        card._sp, card._t = int, lambda key: tr("en", key)
        for name in ("_floating_window", "_panel", "_frame", "_button", "_font", "_label", "_position_cards"):
            setattr(card, name, Mock())
        card._ask_question({"confirm_id": "a", "question": question, "detail": "Kim\n[Block]"})
        return card, card._label.call_args_list[0].args[1], card.tk.Text().insert.call_args.args[1]

    long = "Block Kim in this room for good? " * 30
    _, title, body = ask(long)
    assert title == long[:150].rstrip() + "…" and body == long.strip() + "\n\nKim\n[Block]"  # nothing of it is hidden: this part scrolls
    card, title, body = ask("Block Kim?")
    assert (title, body) == ("Block Kim?", "Kim\n[Block]") and ask("send")[1] == tr("en", "confirm_send")
    question = card._confirm_win
    question.lift.reset_mock()
    card._show_card(Mock())  # another task answers
    question.lift.assert_called_once()


def test_the_card_is_closed_by_its_own_end_only():
    class Card(ui_components.RichWindowsUIMixin):
        def _position_cards(self):
            pass

    card, closed = Card(), []
    for ident, stays in (("another", True), ("a", False), (None, False)):
        card._confirm_win = SimpleNamespace(question={"confirm_id": "a"}, destroy=lambda: closed.append(ident))
        card._close_question(ident)
        assert (card._confirm_win is not None) == stays
    card._close_question()  # nothing is open
    assert closed == ["a", None]
    for lang in ("en", "ko", "zh-CN"):  # the texts for what the app itself asks about
        assert all(tr(lang, f"confirm_{what}") != f"confirm_{what}" for what in ("send", "pay", "delete", "settings"))
