"""Taking back what the last request has done ("되돌려", "undo that"), on Windows.

What each request does is noted here, in memory only. If all of it can be taken back by a key, the wheel or closing a window,
and nothing has changed since, that is done at once without the AI. Else the AI gets the list of what was done.
"""
from __future__ import annotations

import asyncio
import contextlib
import math
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ..actions import quick_actions, risky, uia
from ..actions import windows_executor as win
from ..actions.parser import _resolve_instant_target
from ..agent.runtime import _LOOKUP_VERBS, _OVERLAY_VERBS
from ..agent_screen.shared import _is_browser, _is_named, _page
from ..context.saved_notes import quick_open
from ..types import ActionCommand, ActionResult, EngineEvent, ScreenFrame

if TYPE_CHECKING:
    from .skydive_session import SkydiveAppSession
    from .task_crew import Lead

_SETTLED_S = 0.3  # until an app shows what was typed or scrolled
_LOADED_S = 5.0  # until a new window has its final title
_CLOSING_S = 2.0  # until a window that closes without a question is gone
_ANSWERS_S = 0.8  # so long an app may take to undo something
_JUST_NOW_S = 30.0  # so long "undo that" is about what was asked last, like the volume, and not about a task that goes on meanwhile
_FRESH_S = 600.0  # so long it is plain that they mean it, and a key may do it
_REQUESTS, _COMMANDS, _LISTED = 200, 200, 40  # that are remembered, those of one request, and those the AI is told of
_MOST_KEYS = 20  # for what one request has typed
_TITLE_BAR = 100  # pixels, with a toolbar in it

_NOTHING = _LOOKUP_VERBS | {"noop", "escalate", "standby", "say", "wait", "done", "confirm", "move", "move_old", "when", "every", "habit"}  # leaves nothing to take back
_BESIDE, _MANAGER = "beside", "manager"  # instead of the id of a task
_BACK = {0xAD: "volume_mute", 0xAE: "volume_up", 0xAF: "volume_down", 0xB0: "media_prev", 0xB1: "media_next", 0xB3: "play_pause"}
_ADDRESS_RE = re.compile(r"주소|검색|address|search|地址|搜索", re.IGNORECASE)

# Without spaces and punctuation, as speech recognition puts them anywhere
_FIRST_RE = re.compile(r"^(?:아니야|아니|아이고|앗|아(?!까)|에이|잠깐만?|no|oops|wait|不对|不是|哎呀?)+")
_JUST = r"(?:방금(?:전)?|직전|마지막|아까(?=한|했던|해준))(?:에|으로)?"
_WHAT = rf"{_JUST}(?:한|했던|시킨|해준|그)?(?:거|꺼|것|건|걸|일|작업|동작|명령|요청|행동)?(?:은|는|을|를|이)?"
_UNDO_RE = re.compile(
    rf"(?:{_WHAT}|그거|이거)?(?:하나)?(?:다시|다)?(?:[되돼]돌려(?:놔|놓아|놓)?|[되돼]돌리기(?:해)?|실행취소(?:해)?|원상복구(?:해)?"
    r"|(?:원(?:래상태|래|상태)(?:대)?|이전상태)로(?:해(?:놔)?|(?:[되돼])?돌려(?:놔|놓아)?|바꿔(?:놔)?|복구(?:해)?)?)"
    rf"|(?!.*(?:시킨|명령|요청)){_WHAT}(?:취소(?:해)?|없던(?:일|걸|거)로(?:해)?)"
    r"|(?:undo|revert|reverse|takeback|rollback|cancel(?=what|the|your))"
    r"(?:it|that|this|(?:the|your|my)?last(?:one|thing(?:youdid)?|action|change|step|request|command)|again|thechange|what(?:you|i)(?:just|ve|havejust)?(?:did|done))?"
    r"|(?:take|put|roll)(?:it|that|this)back"
    r"|(?:把)?(?:刚才|刚刚|上一步|上一个|上次)?(?:的)?(?:操作|动作|那个|东西)?(?:给我)?(?:撤销|撤消|撤銷|还原|還原|复原|復原|恢复原状|恢复原样|恢复(?:到)?原来的样子)"
    r"(?:掉)?(?:(?:刚才|刚刚|上一步|上一个)(?:的)?(?:操作|动作|那个)?|操作|它)?"
    r"|(?:把)?取消(?:刚才|刚刚|上一步)(?:的)?(?:操作|动作|那个)?")

# Right after an undo, these may want that back
_AGAIN_RE = re.compile(r"\W*(?:아니|다시|no\b|不)", re.IGNORECASE)

_SAID = {
    "ko": {
        "type": "입력한 글을 지웠어요.", "open": "열었던 창을 닫았어요.", "scroll": "스크롤을 되돌렸어요.", "sound": "소리를 되돌렸어요.",
        "ink": "화면에 그린 것을 지웠어요.", "place": "창을 원래 자리로 되돌렸어요.", "key": "Ctrl+Z를 눌렀어요.", "stopped": "멈췄어요. 아직 해 놓은 일은 없었어요.",
        "none": "더 되돌릴 것이 없어요.", "later": "지금 하는 작업이 끝나기 전에는 되돌릴 수 없어요.",
        "media_prev": "이전 곡 키를 눌렀어요.", "media_next": "다음 곡 키를 눌렀어요.", "play_pause": "재생/일시 정지 키를 눌렀어요.",
        "open?": "창을 닫으려 했는데 아직 열려 있어요. 저장할지 묻고 있다면 직접 골라 주세요.", "rest": "그 전에 한 일은 그대로예요."},
    "zh": {
        "type": "已撤销输入的文字。", "open": "已关闭刚才打开的窗口。", "scroll": "已滚动回去。", "sound": "已恢复音量。",
        "ink": "已清除屏幕上的标注。", "place": "已把窗口放回原来的位置。", "key": "已按下 Ctrl+Z。", "stopped": "已停止，还没有做任何操作。",
        "none": "没有可以撤销的操作了。", "later": "正在进行的任务结束之前无法撤销。",
        "media_prev": "已按下“上一首”键。", "media_next": "已按下“下一首”键。", "play_pause": "已按下“播放/暂停”键。",
        "open?": "我想关闭窗口，但它还开着。如果它在问是否保存，请您自己选择。", "rest": "之前做的操作保持不变。"},
    "en": {
        "type": "I took back the typed text.", "open": "I closed the window that was opened.", "scroll": "I scrolled back.",
        "sound": "I changed the sound back.", "ink": "I cleared what was drawn on the screen.", "place": "I put the window back.", "key": "I pressed Ctrl+Z.",
        "stopped": "I stopped. Nothing had been done yet.", "none": "There is nothing more to take back.",
        "later": "I cannot take that back while a task is running.",
        "media_prev": "I pressed the previous track key.", "media_next": "I pressed the next track key.",
        "play_pause": "I pressed the play/pause key.",
        "open?": "I asked the window to close, but it is still open. If it asks whether to save, please decide that yourself.",
        "rest": "What was done before that has stayed."},
}

MARK = "[Noted by MiniSkydive, not words of the user]"
_HOW = (
    "This was done for it and is still to be taken back, the last thing last:\n{did}\n"
    "{back}That was not done at once, as a key alone does not do it, as something has changed since, or as it is not plain that they mean it.\n"
    "Go backwards from the last thing, by what the screen shows now. What the user has done since, and all that was there before, stays: "
    "close only a window or tab that this list has opened and that holds nothing they have written, and overwrite or delete no "
    "file. If it is not plain what is meant, as after a long time, or something of theirs could be lost, ask with one `say` and `done`. "
    "What was sent, paid or done by a shell command, and files that were deleted or saved, cannot be taken back: do not try to, tell the "
    "user plainly. If the page itself offers to cancel what was paid, tell them, and do it only if they say so. Notes, scheduled runs "
    "and names for apps can: with `forget`, `unschedule`, `schedule` or `quick_open`; a deleted note only if its text is still in this "
    "conversation. In the end `say` in one short sentence, in the user's language, what you took back and what you could not."
)
_FOR_THE_AI = f"{{said}}\n{MARK} They mean what was done for an earlier request of theirs, {{ago}} minutes ago: {{request}}\n" + _HOW
_FOR_THE_MANAGER = (
    f"{{said}}\n{MARK} What was done last was for this request{{task}}, {{ago}} minutes ago: {{request}}\nIf they mean another "
    "task, go by what they said. Else have it taken back, and tell whoever does it all of this. If you start a task for that, its title is "
    '"{said}". ' + _HOW)
_AGAIN = (
    f"{{said}}\n{MARK} Just now, what was done for this request of theirs was taken back: {{request}}\nThey may want that back as it "
    "was, or what was done before it taken back too. If it is not plain which, ask with one `say` and `done`.")
_NOTHING_KNOWN = (
    f"{{said}}\n{MARK} Nothing that was done for them is known any more, and Ctrl+Z would take back "
    "files or stop a program in the window they are in. If it is not plain from the screen what they mean, ask with one `say` and `done`.")


def match_undo(text: str, *, target: str | None = None) -> bool:
    """Whether `text` asks to take back what was just done, and nothing else."""
    said = quick_actions._compact(text)
    if not 0 < len(said) <= 40 or _resolve_instant_target(target) != "windows":
        return False
    said = quick_actions._bare(_FIRST_RE.sub("", said))
    return _UNDO_RE.fullmatch(quick_actions._FILLER_RE.sub("", said)) is not None


def _language(text: str) -> str:
    return "ko" if re.search("[가-힣]", text) else "zh" if re.search("[\u4e00-\u9fff]", text) else "en"


@dataclass(eq=False)
class _Did:
    """One command. `how`: "type", "open", "scroll", "sound", "ink" or "place", by which it is taken back, "" = only the AI can."""

    raw: str
    cmd: ActionCommand | None = None
    how: str = ""
    done: bool | None = None  # None = it was cut off, or is under way, as a shell command that has outlived its request
    final: str = ""  # "send", "pay" or "delete"
    parts: int = 1  # of so many in the list this is made up
    window: int = 0  # what it opened, scrolled or placed, 0 = not known
    new: bool = False  # ... and it did not exist before
    pid: int = 0
    title: str = ""  # "" = not known
    held: dict[str, str] | None = None  # what its fields held by themselves, by their ids. None = not known
    text: str = ""
    field: uia.Control | None = None  # as the typing left it
    frame: ScreenFrame | None = None
    desk: Any = None
    looking: asyncio.Task[None] | None = None
    placed: dict[str, Any] | None = None  # where the window was and is, as `quick_actions.aim` has noted it

    def __str__(self) -> str:
        notes = []
        if self.done is not True:
            notes.append("it failed, or was done only in part" if self.done is False else "it was cut off or still goes on, and may have been done all the same")
        if self.final:
            notes.append(f"this did {self.final} something")
        if self.how == "open":
            notes.append("no window of it is known" if not self.window else "in a new window" if self.new
                         else "in a window that was open before and has to stay open: at most a tab of it is new")
        if self.how == "place":
            notes.append("the window was maximized before" if self.placed["maximized"] else
                         "left, top, right and bottom of the window were {}, {}, {}, {} before".format(*self.placed["was"]))
        # On one line, whatever a page has put into it
        raw = "type (into a password field)" if self.field is not None and self.field.password else "\\n".join(self.raw.splitlines())
        return f"- {raw[:300]}" + (f" ({'; '.join(notes)})" if notes else "")


@dataclass(eq=False)
class _Request:
    key: str  # the id of its task, "" = the user was still speaking
    text: str
    did: list[_Did] = field(default_factory=list)
    began: float = field(default_factory=time.monotonic)
    at: float = field(default_factory=time.monotonic)  # when it was asked for or did something last
    tried: bool = False  # to take it back. Some of it may be back, so no key does it any more, only the AI


class Undo:
    def __init__(self, session: SkydiveAppSession) -> None:
        self._session = session
        self._requests: deque[_Request] = deque(maxlen=_REQUESTS)  # as they were asked, until they are taken back. shortcut: they end with the app
        self._mine: ActionCommand | None = None  # what takes something back is not taken back itself,
        self._undoing: dict[str, _Request | None] = {}  # nor what is done in these tasks, each with what it is taking back
        self._given: list[_Request] = []  # what the AI is to take back, until a task begins with it
        self._told: str | None = ""  # what the AI was told last, None = what it does then is noted
        self._shells: dict[Lead | None, _Did] = {}  # the shell command that is at work
        self._ended, self._was = -math.inf, ""  # when something was taken back last, and for which request that was done
        self._lock = asyncio.Lock()
        self._askers: set[asyncio.Task[Any] | None] = set()  # who holds it or waits for it

    # What is done

    def _is_for_real(self) -> bool:
        return self._session.mode != "dry-run" and self._session._resolved_target() == "windows"

    def _add(self, did: _Did, lead: Lead | None, beside: str, manager: str) -> None:
        s, key, text = self._session, _BESIDE if beside else _MANAGER if manager else "", beside or manager
        if not self._is_for_real():
            return
        if not key:
            task = s.crew.task_of(lead) if lead is not None else None
            key = task.id if task is not None else s._active_task_id or ""
            text = s._tasks.get(key, {}).get("title", "")
        if key in self._undoing or MARK in text:
            return
        last = next((r for r in reversed(self._requests) if r.key == key and r not in self._in_hand), None)
        if last is None or beside or manager and last.text != text or not key and last.began < s._speech_started_at:
            last = _Request(key, text or s._last_partial_text)
            self._requests.append(last)
        last.at = time.monotonic()
        last.began = last.at if last.began == -math.inf else last.began
        last.did.append(did)
        if len(last.did) > _COMMANDS:  # what an order does again and again must not push out what else was done
            last.did.remove(next((d for d in last.did if d.cmd is not None and d.cmd.ordered), last.did[0]))

    @property
    def _in_hand(self) -> list[_Request | None]:
        """What the AI is taking back at the moment."""
        return [*self._undoing.values(), *self._given]

    def began(self, cmd: ActionCommand, frame: ScreenFrame | None, lead: Lead | None, beside: str) -> None:
        """`cmd` goes to the screen now."""
        if cmd is self._mine or cmd.verb in _NOTHING or not self._is_for_real():
            return
        did, text = _Did(cmd.raw, cmd), str(cmd.args.get("text", ""))
        names = [str(key) for key in cmd.args.get("keys", [])] if cmd.verb in ("press", "hotkey") else []
        if cmd.verb in ("open_app", "open_url"):
            did.how = "open"
        elif cmd.verb == "type" and text and text.isprintable():  # Enter may have sent it, and Tab gone to another field
            did.how, did.text = "type", text
        elif cmd.verb == "scroll" and {"x", "y", "dx", "dy"} <= cmd.args.keys():
            # shortcut: at the end of a page it went less far, so it does not come back to exactly the same place
            did.how, did.frame = "scroll", frame and replace(frame, jpeg_bytes=b"")
        elif names and "ms" not in cmd.args and {win.resolve_windows_vk(key, in_combo=len(names) > 1) for key in names} <= _BACK.keys():
            did.how = "sound"
        elif cmd.verb in _OVERLAY_VERBS - {"clear"}:
            did.how = "ink"
        self._add(did, lead, beside, "")

    def _of(self, cmd: ActionCommand) -> _Did | None:
        return next((d for r in reversed(self._requests) for d in reversed(r.did) if d.cmd is cmd), None)

    def ended(self, cmd: ActionCommand, ok: bool) -> None:
        if (did := self._of(cmd)) is not None:
            did.done = ok
            if ok and did.how in ("type", "scroll"):
                did.looking = asyncio.create_task(self._look(did))

    async def _look(self, did: _Did) -> None:
        """How it has left things. Beside the task, which does not wait for it."""
        await asyncio.sleep(_SETTLED_S)
        if did.how == "type":
            did.field = await asyncio.to_thread(uia.focused)
        else:
            did.window = await asyncio.to_thread(uia.front_window) or 0
            did.title = quick_actions._desk().title(did.window) if did.window else ""

    def came(self, cmd: ActionCommand, window: int, new: bool, desk: Any) -> None:
        """`cmd` has brought up this window. `new`: there was none before, not even a hidden one."""
        if (did := self._of(cmd)) is None:
            return
        did.done, did.window, did.new, did.desk = True, window, new, desk
        did.pid = next((x.pid for x in desk.windows() if x.handle == window), 0)
        loop = asyncio.get_running_loop()

        def loaded() -> None:
            did.title = desk.title(window)
            uia.typed(window)
            time.sleep(0.5)  # a browser tells of its page only a little after the first time it is asked
            # shortcut: what the user has chosen in a list by now passes for what it held by itself
            did.held = {c.id: c.value for c in uia.typed(window) or []}

        loop.call_later(_LOADED_S, lambda: loop.run_in_executor(None, loaded))

    def final(self, cmd: ActionCommand, what: str) -> None:
        """The user has agreed that `cmd` sends, pays or deletes something."""
        if (did := self._of(cmd)) is not None:
            did.final = what

    def also(self, raw: str, lead: Lead | None = None, *, beside: str = "", manager: str = "", args: dict[str, Any] | None = None) -> None:
        """Something was done that did not go through the executor."""
        did = _Did(raw, done=True)
        if args and "was" in args:
            did.how, did.window, did.placed = "place", args["window"], args
        self._add(did, lead, beside, manager)

    def heard(self, ev: EngineEvent, lead: Lead | None = None) -> None:
        """What the runtime does itself: notes, shell commands, work handed out, and what is typed into the calculator."""
        d = ev.data
        if ev.type == "action.result":
            # What went through the executor is there already, and `quick_actions` never places a window through it
            if d["ok"] and d["verb"] not in _NOTHING | {"open_app", "open_url"} and ("was" in d.get("args", {}) or not any(
                x.cmd is not None and x.raw == d["raw"] for r in self._requests for x in r.did[-1:]
            )):
                self.also(d["raw"], lead, args=d.get("args"))
        elif ev.type == "bash.started":  # now, as it may be cut off
            did = self._shells[lead] = _Did(f"run_bash {d['command']}")
            self._add(did, lead, "", "")
        elif ev.type == "bash.result" and (did := self._shells.pop(lead, None)) is not None:
            if d["exit_code"] == -1 and not d["blocked"]:  # its time was up, or the user did not want it and `did` is one that was cut off
                return
            did.done = True
            if d["blocked"]:
                for request in self._requests:
                    request.did = [x for x in request.did if x is not did]
        elif ev.type == "agents.ordered":
            self.also("run_agents " + " | ".join(d["jobs"]), lead)

    def begin(self, task_id: str, source: str, since: float = math.inf) -> None:
        """The user has asked for this task, or for more of it. `since`: when they began to speak. What was done from then on was for it."""
        title, manager = self._session._tasks[task_id]["title"], self._session.crew.manager
        if self._session.stops(title):
            return
        again, undo = task_id in self._undoing, match_undo(title, target="windows")
        if source != "agents":  # what its helpers report still belongs to it
            request = self._undoing.pop(task_id, None)  # not None: it is still at it
            # shortcut: a task that is at work already when the manager tells it to take something back is not among them,
            # nor one that it gives another title, if it has more to do in this round. Let it mark them if that happens often
            if request or undo and self._told is not None and not again or manager is not None and manager.busy and manager._request == self._told:
                self._undoing[task_id] = request or (self._given.pop(0) if self._given else None)
                return
        if undo or source == "agents":  # no new request, but it may put something back or do more. That counts once it does
            if task_id not in self._undoing and all(r.key != task_id for r in self._requests):
                self._requests.append(_Request(task_id, title, began=-math.inf, at=-math.inf))
            return
        parts = [r for r in self._requests if (r.key == task_id or not r.key and r.began >= since) and r not in self._in_hand]
        last = next((r for r in reversed(self._requests) if r.key), None)
        if source == "screen_watch" and last is not None and last.text.startswith("[Proactive]") and last not in self._in_hand:
            parts.insert(0, last)  # it acts again and again: all of that is one thing to take back
        for r in parts:
            self._requests.remove(r)
        self._requests.append(_Request(task_id, title, [did for r in parts for did in r.did][-_COMMANDS:], tried=any(r.tried for r in parts)))

    def over(self, task_id: str, outcome: str) -> None:
        """This task has ended. What it has not taken back to the end is still there, for the next "undo that"."""
        if (request := self._undoing.get(task_id)) is not None:
            self._undoing[task_id] = None
            if outcome == "completed":
                self._drop(request)

    def decided(self) -> None:
        """Whoever was to take something back is done, and has given it to no task."""
        for request in self._given:
            self._drop(request)
        self._given.clear()

    def given_up(self) -> None:
        """The task manager has failed or was stopped, so what it was to take back is still there."""
        self._given.clear()

    # What is taken back

    def meant(self, text: str) -> bool:
        """Whether `text` asks for it. A name that the user has given a key comes first."""
        return self._is_for_real() and match_undo(text, target="windows") and not self._session.runtime.quick_action(text)

    @property
    def _running(self) -> set[str]:
        """The tasks that go on. A stop is none."""
        s = self._session
        running = {t.id for t in s.crew._tasks if s.crew._runs(t)} | ({s._active_task_id} if s._active_task_id else set())
        return {key for key in running if not s.stops(s._tasks.get(key, {}).get("title", ""))}

    @property
    def under_way(self) -> bool:
        return bool(self._askers)  # nobody holds the lock for a moment when one lets go of it and the next is waiting

    async def asked(self, text: str, *, sure: bool = True) -> bool:
        """Take back what the user means by `text`. False = it asks for something else, or is for whoever is at work to judge.
        `sure`: it was said to MiniSkydive, and not only overheard."""
        if self._session.stops(text):  # this waits for nothing, and ends what they have asked for before it
            for task in self._askers:
                task.cancel()
        me = asyncio.current_task()
        self._askers.add(me)
        try:
            async with self._lock:  # what they ask for next waits for it
                return self.meant(text) and await self._undo(text, sure)
        finally:
            self._askers.discard(me)

    async def _undo(self, text: str, sure: bool) -> bool:
        s = self._session
        if not s.crew.deciding:
            self.given_up()
        running = self._running
        if running and running <= self._undoing.keys():
            return True  # the AI is still at it, and an undo is not taken back
        unknown = running - self._undoing.keys() - {r.key for r in self._requests}
        self._requests.extend(_Request(key, "", began=-math.inf, at=-math.inf) for key in unknown)
        there = [r for r in self._requests if (r.did or r.key in running) and r not in self._in_hand]
        last = max((r for r in reversed(there) if r.did), key=lambda r: r.at, default=None)
        newest = there[-1] if there else None
        busy = bool(running) or s.crew.deciding
        if busy and newest is not None and newest.key not in running and (newest is last or time.monotonic() - newest.at < _JUST_NOW_S) and (
            not s.crew.deciding or newest.key == _BESIDE
        ):
            last, busy = newest, False  # done beside those that run, and they go on
            if not sure and any(d.how not in ("sound", "scroll") for d in last.did):
                return False
        if busy and not sure:
            return False
        print("[UNDO] Asked for", flush=True)
        if _AGAIN_RE.match(text) and time.monotonic() - self._ended < _JUST_NOW_S and all(r.began < self._ended for r in self._requests):
            await self._give(text, _AGAIN.format(said=text, request=self._was or "not known"), noted=True)
        elif busy and (len(running) > 1 or s.crew.deciding):
            await (self._hand_over(text, last, []) if last is not None else self._give(text, text))
        elif busy:
            await self._stop()
            last = next(r for r in reversed(there) if r.key in running)
            if last.did:
                await self._take_back(text, last)
            else:  # and not the request before it, which they did not mean
                self._requests.remove(last)
                await self._tell(text, ["stopped"], "nothing had been done yet")
        else:
            if not running and not s.runtime.is_idle:  # it was only watching, or at the first half of this sentence
                await s.runtime.stop_current(reason="superseded_by_new_input")
            await (self._take_back(text, last) if last is not None else self._press_undo(text))
        return True

    def _drop(self, request: _Request) -> None:
        """It is taken back, as far as that goes. Those after it that are over and have left nothing no longer matter."""
        running, request.did, request.tried = self._running, [], False
        self._requests = deque(
            (r for r in self._requests if r.key in running or r is not request and (r.did or r.at <= request.at)), maxlen=_REQUESTS)
        self._ended, self._was = time.monotonic(), request.text

    async def _stop(self) -> None:
        """As a new request does it, so what is opening right now still comes up, and can be closed then."""
        s, why = self._session, "superseded_by_undo"  # but a shell command ends
        await s.crew.stop(why)
        if s.runtime.agents is not None:
            await s.runtime.agents.stop()
        if s._realtime is not None:
            await s._realtime.cancel_current(reason=why)
        if not s.runtime.is_idle:
            await s.runtime.stop_current(reason=why)
        await s._close_active_tasks("stopped", outcome="superseded", reason=why)

    async def _tell(self, text: str, done: list[str], about: str) -> None:
        """The user what became of it, and whoever hears their next request."""
        s, said = self._session, list(dict.fromkeys(done))
        await s.emit("say", text=" ".join(_SAID[_language(text)][what] for what in said))
        s.crew.did(text, ActionResult(ActionCommand("undo", {}, f"undo ({about}): " + " ".join(_SAID["en"][what] for what in said))))
        await s._settle_label()

    async def _take_back(self, text: str, request: _Request) -> None:
        s = self._session
        if any(d.how == "open" and not d.window for d in request.did):
            for rt in s.crew.runtimes:
                if (alone := getattr(rt.executor, "_alone", None)) is not None:
                    await alone._arrived()  # a program that is just starting
        await asyncio.gather(*(d.looking for d in request.did if d.looking is not None), return_exceptions=True)
        steps: list[_Did] = []
        for did in request.did:
            if steps and steps[-1].how == did.how == "type" and steps[-1].done and did.done:  # which an app may take back in one go
                steps[-1] = replace(did, text=steps[-1].text + did.text, parts=steps[-1].parts + 1)
            else:
                steps.append(did)
        done: list[str] = []
        # Else it may not be what they mean: they have asked for something since that has left nothing, or it was long ago
        plain = time.monotonic() - request.at < _FRESH_S and all(r.did or r.at <= request.at for r in self._requests)
        if plain and not request.tried and len(request.did) < _COMMANDS and all(d.done and d.how and not d.final for d in steps):
            with contextlib.suppress(TimeoutError, RuntimeError, OSError):  # a task holds the mouse, or a window does not come to the front
                async with asyncio.timeout(1.0) as waiting, self._turn(steps):
                    waiting.reschedule(None)
                    typed = {d.field.id for d in steps if d.how == "type" and d.field is not None}
                    if await asyncio.to_thread(lambda: all(self._is_as_left(d, typed) for d in steps)):  # before any of it is touched
                        request.tried = True
                        while steps and done[-1:] != ["open?"] and (what := await self._back(steps[-1])):
                            del request.did[-steps.pop().parts:]
                            done.append(what)
        if not steps:
            self._drop(request)
            await self._tell(text, done, request.text)
        elif done[-1:] == ["open?"]:
            await self._tell(text, [*done, "rest"], request.text)
        else:
            await self._hand_over(text, request, done)

    async def _hand_over(self, text: str, request: _Request, done: list[str]) -> None:
        """What is left of `request` is for the AI. `done`: what is taken back already."""
        print(f"[UNDO] {len(request.did)} left for the AI", flush=True)
        crew = self._session.crew
        counted: dict[tuple[Any, str], int] = {}  # what an order has done again and again is one line
        for did in request.did:
            key = (id(did.cmd) if did.cmd is not None and did.cmd.ordered else id(did), str(did))
            counted[key] = counted.get(key, 0) + 1
        listed = [f"{line} ({times} times)" if times > 1 else line for (_, line), times in counted.items()][-_LISTED:]
        left_out = sum([*counted.values()][:-_LISTED])
        lines = [f"- (and {left_out} or more before that)"] if left_out else []
        back = f"What came after that is taken back already: {' '.join(_SAID['en'][what] for what in done)}\n" if done else ""
        if request.tried and not done:
            back = "Somebody has begun to take it back before, so some of it may be back already.\n"
        tried, request.tried = request.tried, True
        self._given.append(request)
        given = await self._give(text, (_FOR_THE_MANAGER if crew.takes_requests else _FOR_THE_AI).format(
            said=text, request=request.text or "not known", ago=round((time.monotonic() - request.at) / 60), back=back,
            did="\n".join([*lines, *listed]), task=f" (task {request.key})" if crew.knows(request.key) else ""))
        request.tried = given or tried

    async def _give(self, text: str, told: str, *, noted: bool = False) -> bool:
        """`text` is for the AI, which gets `told`: the task manager if something is going on, else a task of its own. False = not now.
        `noted`: what it does then can be taken back like anything else."""
        s = self._session
        self._told = None if noted else told
        if s.crew.takes_requests:
            s.crew.hear(told)
            await s.set_label("Working", detail="Planning")
        elif s._busy:  # that task would end the one that runs
            self._given.clear()
            await self._tell(text, ["later"], "not now")
            return False
        else:
            await s._start_task(told, source="undo", title=text)
            self.decided()  # a realtime model has no task here whose end could be waited for
        return True

    def _turn(self, steps: list[_Did]) -> Any:
        crew = self._session.crew
        needless = crew.room is None or not crew.takes_requests or all(d.how in ("sound", "ink") for d in steps)
        return contextlib.nullcontext() if needless else crew.room.turn(None)

    def _is_as_left(self, did: _Did, typed: set[str]) -> bool:
        """Whether nothing has changed since, as far as Windows tells. `typed`: the fields that hold text of this request."""
        crew = self._session.crew
        window = did.field.window if did.how == "type" and did.field is not None else did.window
        if did.how in ("sound", "ink"):  # shortcut: at 0 or 100 % the volume moved by less, so it does not come back exactly
            return True
        if not window or crew.room is not None and crew.works_in(window):
            return False
        if did.how == "scroll":
            return uia.front_window() == window and quick_actions._desk().title(window) == did.title
        if did.how == "place":
            there = next((x for x in quick_actions._desk().windows() if x.handle == window and not x.minimized), None)
            return there is not None and quick_actions.is_at(there.rect, did.placed["to"])
        if did.how == "type":
            quick_actions._desk().front(window)
            until = time.monotonic() + 0.5  # its field gets the keyboard a little later
            while (now := uia.focused()) is None or now.id != did.field.id:
                if time.monotonic() > until:
                    return False
                time.sleep(0.05)
            return not now.password and now.value == did.field.value and now.value.count(did.text) == 1
        there = next((x for x in did.desk.windows() if x.handle == window), None)
        if not did.new or there is None or there.pid != did.pid or there.minimized or did.title not in ("", did.desk.title(window)):
            return False
        name = did.cmd.args["text"]
        named = [replace(did.cmd, args={"text": x}) for x in (name, quick_open(name)) if x]  # by the user's own name for it, too
        # shortcut: what the user has done in it shows only in its title and its fields
        return ((_is_browser(did.desk, there) if _page(did.cmd) else any(_is_named(did.desk, window, did.pid, x) for x in named))
                and not self._holds_work(did, typed))

    @staticmethod
    def _holds_work(did: _Did, typed: set[str]) -> bool:
        """Whether text or other pages would be lost with its window. Also if it does not tell."""
        there = next((x for x in did.desk.windows() if x.handle == did.window), None)
        if there is None or quick_actions.is_terminal(there):
            return True  # it does not tell what runs in it
        found, written = uia.read(did.window, budget_s=1.0), uia.typed(did.window, budget_s=1.0)  # the second: also what is scrolled away
        if found is None or written is None or isinstance(written, uia.Part):
            return True
        found = [c for c in found if c.window == did.window]
        # Lists and number fields mostly hold something from the start
        fields = [c for c in written if c.kind == "field" or c.password or c.kind != "text" and did.held is not None and c.value != did.held.get(c.id, "")]
        if not _is_browser(did.desk, there):
            if all(c.bounds[1] < there.rect[1] + _TITLE_BAR for c in found):  # many apps tell of nothing but their title bar
                return True
        else:
            if sum(c.kind == "tab" for c in found) != 1:  # it may have brought back those of the last time
                return True
            top = min((c for c in fields if c.shown), key=lambda c: c.bounds[1], default=None)
            fields = [c for c in fields if c is not top or not _ADDRESS_RE.search(c.name)]
        return any(c.password or c.value.strip() and c.id not in typed and (re.search("address|주소|地址|网址|網址", c.name.lower()) or not risky._LOOKS_UP_RE.match(c.name))
                   for c in fields)

    async def _do(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        self._mine = cmd
        return await self._session._wire_executor._execute(cmd, frame, beside="undo")

    async def _press(self, *keys: str) -> bool:
        return (await self._do(ActionCommand("press", {"keys": [*keys]}, "press " + "+".join(keys)), None)).ok

    async def _back(self, did: _Did) -> str:
        """Returns what it has become, "" = it could not be taken back."""
        if did.how == "type":
            # Once more, as another window may have closed before it, and the keys go to whatever is in front
            return "type" if await asyncio.to_thread(self._is_as_left, did, set()) and await self._untype(did) else ""
        if did.how == "open":
            if await asyncio.to_thread(self._holds_work, did, set()):  # once more, now that what was typed there is gone
                return ""
            did.desk.close(did.window)
            until = time.monotonic() + _CLOSING_S
            while any(x.handle == did.window for x in await asyncio.to_thread(did.desk.windows)):
                if time.monotonic() > until:
                    return "open?"
                await asyncio.sleep(0.05)
        elif did.how == "scroll":
            at = {**did.cmd.args, "dx": -did.cmd.args["dx"], "dy": -did.cmd.args["dy"]}
            if not (await self._do(ActionCommand("scroll", at, "scroll {x} {y} {dx} {dy}".format(**at)), did.frame)).ok:
                return ""
        elif did.how == "place":
            await asyncio.to_thread(quick_actions._desk().put_back, did.window, did.placed["was"], did.placed["maximized"])
        elif did.how == "sound":
            keys = [_BACK[win.resolve_windows_vk(key, in_combo=True)] for key in did.cmd.args["keys"]]
            if not (await quick_actions.act(quick_actions.Quick(ActionCommand("press", {"keys": keys}, "press " + "+".join(keys)), audible=True), self._do)).ok:
                return ""
            return next((key for key in keys if key in _SAID["en"]), "sound")  # whether another track is back cannot be known
        else:
            await self._session.emit("ink.draw", shape="clear", params={"keep_pinned": True})  # as with every new request
        return did.how

    @staticmethod
    async def _changes(field: uia.Control, value: str) -> str | None:
        """What the field holds once it is no longer `value`, or after a while. None = the keyboard is not in it, or that is not known."""
        until = time.monotonic() + _ANSWERS_S
        while (now := await asyncio.to_thread(uia.focused)) is None or now.id != field.id or now.value == value:
            if time.monotonic() > until:
                break
            await asyncio.sleep(0.03)
        return now.value if now is not None and now.id == field.id else None

    async def _untype(self, did: _Did) -> bool:
        """ctrl+z until the text is gone, and nothing but the text."""
        value = did.field.value
        before, _, after = value.partition(did.text)
        for _ in range(_MOST_KEYS):
            if not await self._press("ctrl", "z") or (now := await self._changes(did.field, value)) in (None, value):
                return False
            value = now
            rest = value[len(before):len(value) - len(after)]
            if len(value) < len(before) + len(after) or not (value.startswith(before) and value.endswith(after)) or did.text in rest:
                if value != did.field.value:  # that was something of the user's
                    await self._press("ctrl", "y")
                    if await self._changes(did.field, value) == value:  # a classic field does not know that: there ctrl+z takes back its own undo
                        await self._press("ctrl", "z")
                return False
            if not rest or rest not in did.text:  # else that was only a part. What it had replaced is back
                if left := self._session.typed.pop(did.field.window, "").removesuffix(did.text):
                    self._session.typed[did.field.window] = left
                return True
        return False

    async def _press_undo(self, text: str) -> None:
        """Nothing of MiniSkydive's own is known, so it is about what the user has done."""
        window = None if time.monotonic() - self._ended < _JUST_NOW_S else await asyncio.to_thread(quick_actions.users_window)
        if window is None:
            return await self._tell(text, ["none"], "nothing is known")
        if quick_actions.is_terminal(window) or quick_actions._desk().program(window.pid) == "explorer.exe":
            await self._give(text, _NOTHING_KNOWN.format(said=text))
            return
        press = ActionCommand("press", {"keys": ["ctrl", "z"]}, "press ctrl+z")
        done = await quick_actions.act(quick_actions.Quick(press, window=window.handle), self._do)
        await self._tell(text, ["key" if done.ok else "none"], "in the window the user is in")
