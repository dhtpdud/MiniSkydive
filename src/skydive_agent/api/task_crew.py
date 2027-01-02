"""The tasks of one app session and who leads each of them.

The first request is a task of the default agent, as ever. What the user asks for while a task runs goes to the task
manager (`agent/manager.py`), and so does a request in which the default agent finds several tasks. It starts them: each has a lead of its own, a whole agent with memory, notes and
helpers. All of them tell the user their results themselves.
"""
from __future__ import annotations

import asyncio
import functools
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..actions import uia
from ..actions.executor import make_platform_executor
from ..agent.manager import TaskManager, choose_manager
from ..agent.prompts import LEAD_PROMPT, TASKS_PROMPT
from ..actions.windows_executor import windows_front_bounds
from ..agent.runtime import _NON_GUI_VERBS, _NOTE_VERBS, SkyDiveRuntime
from ..agent.team import AgentTeam, config_of
from ..agent_screen.shared import UsersDesk, UsersRoom, open_page
from ..config import ModeProfile
from ..context.history_store import HistoryStore
from ..types import ActionCommand, ActionResult, EngineEvent, ScreenFrame

if TYPE_CHECKING:
    from .skydive_session import SkydiveAppSession

_KEPT_LEADS = 5  # that are done, in case the user comes back to their task
_LIVE_SETTINGS = ("virtual_cursor", "show_thoughts", "max_agents", "own_screen", "watch_max_edge", "jpeg_quality",
                  "read_controls", "hide_secrets", "confirm_actions", "daily_limit_usd")
_ADDED = "\nThe user has added this since:\n"
_MEANWHILE = (
    "The user has added something to your task while your helpers are still at work on it. They go on, and you will be called "
    "again with their reports, so do not wait for them or do their jobs. Do now only what the addition asks for already now.\n"
    "Your task: {request}\nAdded now: {text}"
)
_AGAIN = "The user comes back to a task of yours that had ended.\nThe task was: {request}\nWhat they want now: {text}"
_TAKEN_OVER = (
    "You take over a task from another agent, which is busy with something else.\nThe task was: {request}\n"
    "What that agent told the user about it:\n{said}\nWhat its helpers had found out for it:\n{found}\nWhat the user wants now: {text}"
)
_SAID, _FOUND = 12_000, 30_000  # characters of what a lead has told the user, and of its helpers' reports: the last ones


@dataclass(eq=False)
class Lead:
    name: str
    runtime: SkyDiveRuntime
    working: bool = False
    agent: str = ""  # its name in the settings; for the default agent see `SkydiveAppSession.agent_name`


@dataclass(eq=False)
class Task:
    id: str  # that of its card in the app
    title: str
    request: str  # with all that the user has added
    lead: Lead
    outcome: str = ""  # "" = it is not over
    said: str = ""
    found: str = ""  # by its helpers
    told: bool = False  # the last thing its lead has done was to tell the user something
    unsaid: str = ""  # else what it has put into its `done`, which nobody sees


@dataclass(eq=False)
class TaskCrew:
    session: SkydiveAppSession
    default: Lead
    room: Any = None  # who has which window on the user's screen, once there is a task
    manager: TaskManager | None = None
    speaks: Callable[[], bool] = lambda: False  # whether the computer itself is speaking just now
    _outdated: bool = False  # the settings have changed since it was chosen
    _tasks: list[Task] = field(default_factory=list)
    _leads: list[Lead] = field(default_factory=list)  # besides the default agent, the oldest first
    _unheard: list[tuple[str, bool, bool]] = field(default_factory=list)  # until there is a task manager
    _appointing: asyncio.Task[None] | None = None
    _news: list[str] = field(default_factory=list)  # that the default agent has not been told yet
    _pushing: asyncio.Task[None] | None = None
    _leaving: set[asyncio.Task[Any]] = field(default_factory=set)

    # What there is

    @property
    def enabled(self) -> bool:
        """Whether several tasks at once are possible here: on Windows, whose windows can be arranged and shared."""
        s = self.session
        team = s.runtime.agents
        return (s.runtime.cfg.agent.max_tasks > 1 and team is not None and s._resolved_target() == "windows"
                and not s._realtime_active() and team.ready is True)

    @property
    def runtimes(self) -> list[SkyDiveRuntime]:
        return [self.session.runtime, *(lead.runtime for lead in self._leads)]

    def _works(self, lead: Lead) -> bool:
        if lead is self.default:
            return any(t.id == self.session._active_task_id for t in self._tasks)
        return lead.working

    def _runs(self, task: Task) -> bool:
        """Its lead is at work, or waits for its helpers."""
        team = task.lead.runtime.agents
        return not task.outcome and (self._works(task.lead) or team is not None and team.busy)

    @property
    def takes_requests(self) -> bool:
        """Whether a request goes to the task manager, since something is going on already."""
        return self.deciding or any(map(self._runs, self._tasks))  # also if `enabled` was turned off meanwhile

    @property
    def deciding(self) -> bool:
        return bool(self._unheard) or self.manager is not None and self.manager.busy

    @property
    def working(self) -> bool:
        """Whether anybody but the default agent is at work."""
        return self.deciding or any(lead.working for lead in self._leads)

    def shares(self) -> bool:
        return self.room is not None and self.room.shared

    @property
    def reads_played(self) -> bool:
        return any(rt.reads_played for rt in self.runtimes)

    @property
    def overhears(self) -> Callable[[str, float], None] | None:
        """What takes the words of a sentence that the computer has not finished yet. None = nobody needs them."""
        takers = [take for lead in (self.default, *self._leads) if lead.runtime.reads_played and (take := lead.runtime.overhears)]

        def tell(said: str, began: float) -> None:
            for take in takers:
                take(said, began)

        return tell if takers else None

    async def hear_played(self, said: str, began: float, pictures: list[ScreenFrame]) -> None:
        """Let those at work read what the computer itself has said, each with its own part of the screen."""
        for lead in (self.default, *self._leads):
            if lead.runtime.reads_played:
                lead.runtime.hear_played(said, began, [await asyncio.to_thread(self.see, lead, p) for p in pictures])  # type: ignore[misc]

    def knows(self, task_id: str) -> bool:
        return any(t.id == task_id for t in self._tasks)

    def holds(self, task_id: str) -> bool:
        """Whether this task goes on, whatever the default agent does or has just ended."""
        task = next((t for t in self._tasks if t.id == task_id), None)
        if task is None:
            return False
        team = task.lead.runtime.agents
        return not task.outcome and (task.lead is not self.default or team is not None and team.busy)

    def task_of(self, lead: Lead) -> Task | None:
        return next((t for t in reversed(self._tasks) if t.lead is lead and not t.outcome), None)

    def mark(self, lead: Lead) -> str:
        """What goes before everything a lead says, so that the user knows which task it is about."""
        task = self.task_of(lead)
        if task is None or (lead is self.default and not any(t is not task and self._runs(t) for t in self._tasks)):
            return ""
        title = " ".join(task.title.translate({ord("["): "(", ord("]"): ")"}).split())  # the app finds the mark by its brackets
        return f"[{title if len(title) <= 24 else title[:23] + '…'}] "

    def see(self, lead: Lead, frame: ScreenFrame | None) -> ScreenFrame | None:
        return self.room.view(lead.name, frame) if frame is not None and self.shares() else frame

    async def look(self, lead: Lead, seq: int) -> ScreenFrame | None:
        """Take a new screenshot for this lead."""
        if self.room is not None:
            await self.room.uncover(lead.name)
        return await asyncio.to_thread(self.see, lead, await self.session.look(seq, await asyncio.to_thread(self.view_of, lead)))

    def front_bounds(self, lead: Lead) -> tuple[int, int, int, int] | None:
        """The monitor with the window that this lead works in."""
        return windows_front_bounds() if lead is self.default and not self.shares() else self.room.front(lead.name)

    def window_of(self, lead: Lead) -> int | None:
        """The window that this lead works in."""
        if lead is self.default and not self.shares():
            return uia.front_window()
        return (mine := self.room.window(lead.name)) and mine.handle

    def owns(self, lead: Lead, window: int) -> bool:
        """Whether this lead may press what is in it."""
        return lead is self.default and not self.shares() or not self.room._foreign(lead.name, window)

    def view_of(self, lead: Lead) -> tuple[int, int, int, int] | None:
        """The monitor that this lead sees: the one with its own window, wherever that is moved, unless it asked for another."""
        rt = lead.runtime
        among_others = lead is not self.default or self.shares()
        if among_others and not rt.looks_away and len(self.room.desk.areas()) > 1 and (mine := self.room.front(lead.name)):
            rt.look_at(mine)
        return rt.looks_at

    # The life of a task

    def begin(self, task_id: str, title: str, request: str, *, goes_on: bool) -> None:
        """The default agent starts on a task, or on the next part of one."""
        if not self.enabled:
            return
        if self.room is None:
            self.room = UsersRoom(UsersDesk(), self.session.runtime.cfg.agent.coord_space)
            self.room.came = self.session.undo.came
        task = next((t for t in self._tasks if t.id == task_id), None)
        if task is None:
            for old in self._tasks:
                if old.lead is self.default:
                    old.outcome = old.outcome or "superseded"
            self._tasks.append(Task(task_id, title, request, self.default))
            self.room.leads.add(self.default.name)
        else:
            task.outcome = ""
            if not goes_on:  # the user went on speaking
                task.title, task.request = title, request
            self.room.join(self.default.name)

    def ended(self, task_id: str, outcome: str) -> None:
        """Its card has been closed."""
        task = next((t for t in self._tasks if t.id == task_id), None)
        if task is None or task.outcome:
            return
        task.outcome = outcome
        self.room.release(task.lead.name)
        if task.lead is not self.default:
            self._news.append(f'- Another agent of yours led the task "{task.title}" ({outcome}). It said: {task.said[-1500:] or "nothing"}')
        idle = [lead for lead in self._leads if self.task_of(lead) is None]
        for lead in idle[:-_KEPT_LEADS]:
            self._leads.remove(lead)
            self._later(self._dismiss(lead))
        self._tasks = [t for t in self._tasks if not t.outcome or t in self._tasks[-40:]]

    def said(self, lead: Lead, text: str) -> None:
        if task := self.task_of(lead):
            task.said = f"{task.said}\n{text}".strip()[-_SAID:]

    def found(self, lead: Lead, reports: str) -> None:
        if task := self.task_of(lead):
            task.found = f"{task.found}\n{reports}".strip()[-_FOUND:]

    def news(self) -> str:
        """What the default agent has to know of the rest, before its next request."""
        told, self._news = self._news[-20:], []
        return "[MEANWHILE, for your information only] While tasks were running, the task manager heard the user:\n" + "\n".join(told) if told else ""

    def _later(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._leaving.add(task)
        task.add_done_callback(self._leaving.discard)

    async def _dismiss(self, lead: Lead) -> None:
        if lead.runtime.agents is not None:
            await lead.runtime.agents.stop()
            lead.runtime.agents.disband()
        await lead.runtime.aclose()

    def _make_lead(self, name: str, mode: ModeProfile | None) -> Lead:
        s, owner = self.session, self.session.runtime
        team = owner.agents
        assert team is not None
        cfg = config_of(owner, mode)
        history = HistoryStore(cfg.context.runs_dir, session_id=name)
        # It may recall what was done before, and keep notes, just like the default agent
        history.include_legacy_sessions = owner.history.include_legacy_sessions
        history._entry_cache = owner.history._entry_cache
        lead = Lead(name, None, agent=mode.name if mode is not None else s.agent_name)  # type: ignore[arg-type]

        async def look(seq: int) -> ScreenFrame | None:
            return await self.look(lead, seq)

        rt = lead.runtime = SkyDiveRuntime(
            cfg,
            llm=owner.llm.for_session(name, cfg.llm) if hasattr(owner.llm, "for_session") else owner.llm,
            asr=owner.asr,
            executor=s.executor_for(lead),
            history=history,
            frame_provider=lambda seq: self.see(lead, s._provide_latest_frame(seq, self.view_of(lead))),  # type: ignore[arg-type,return-value]
            fresh_frame_provider=look,
        )
        rt.share_budget(owner.budget)
        rt.agents = AgentTeam(team.screen, team.browser, rt, functools.partial(s._agents_done, lead=lead), beside=team)
        rt.agents.card = lambda: (task := self.task_of(lead)) and task.id
        rt.rules, rt.shares_screen = TASKS_PROMPT + LEAD_PROMPT, self.shares
        rt.front_bounds = functools.partial(self.front_bounds, lead)
        rt.played_goes_on = lambda: self.speaks()
        rt.hears_played = lambda: s.live_on
        rt.own_window, rt.is_own = functools.partial(self.window_of, lead), functools.partial(self.owns, lead)
        rt.app_control = owner.app_control
        rt.ask_user = owner.ask_user and functools.partial(s.ask_user, lead)
        rt.sync_target_prompt()
        rt.on_event(functools.partial(self._on_event, lead))
        return lead

    async def work(self, task: Task, text: str, source: str) -> None:
        """Have the lead of `task` start on it, or go on with it."""
        s, lead = self.session, task.lead
        if lead is not self.default:
            while not lead.runtime.is_idle:  # it has just ended its last run
                await asyncio.sleep(0.02)
            task.outcome, lead.working = "", True  # from here on it can be stopped like any other
            await s.open_card(task.id, task.title, source, lead.agent)
            self.room.join(lead.name)
        try:
            if self.shares():  # or its first click goes to where its window was in an older screenshot
                await asyncio.sleep(min(1.0, max(0.0, self.room.seen_from(lead.name) - time.time()) + 0.03))  # a timer may fire early
                await self.look(lead, 0)  # it starts with the latest one there is
        except BaseException:
            if task.outcome:  # the default agent has not begun yet
                self.room.release(lead.name)
            raise
        if lead is self.default:
            await s._start_task(text, source=source, title=task.title, card=task.id)
        elif not task.outcome:  # else it was closed meanwhile
            lead.working = True  # also if it was only paused, while its helpers went on
            await lead.runtime.submit_text(text, source=source, wait=False)

    async def _on_event(self, lead: Lead, ev: EngineEvent) -> None:
        s, task = self.session, self.task_of(lead)
        try:
            s.undo.heard(ev, lead)
            if ev.type == "action.result" and ev.data["verb"] in _NOTE_VERBS:
                self.notes_changed()
            elif ev.type in ("mode.made", "agents.working"):
                await s.emit(ev.type, **ev.data)
            elif task is None:
                return
            elif ev.type == "action.emit":
                verb = ev.data["verb"]
                print(f"[{lead.name} step={ev.data['step']}] {verb}", flush=True)
                if verb == "done":
                    summary = str(ev.data["args"].get("text") or "")
                    task.unsaid = summary if " " in summary and not task.told else ""  # and not just "ok"
                elif verb == "say" or verb not in _NON_GUI_VERBS | {"wait"}:
                    task.told, task.unsaid = verb == "say", ""
            elif ev.type == "thought":
                if ev.data["planner"]:
                    s.append_task_note(ev.data["text"], task.id)
                await s.emit("thought", text=self.mark(lead) + ev.data["text"])
            elif ev.type == "reflection.json" and (plan := str((ev.data["decision"] or {}).get("next_action_plan") or "").strip()):
                s.append_task_note(plan, task.id)
            elif ev.type == "error":
                await s.emit("error", code="runtime", message=self.mark(lead) + str(ev.data.get("message") or "Unknown error")[:200])
            elif ev.type in ("task.completed", "task.stopped"):
                lead.working = task.told = False
                unsaid, task.unsaid = task.unsaid, ""
                if not self.holds_for_helpers(task):
                    lead.runtime.agents.tried_modes()  # type: ignore[union-attr]  # nothing to tell later: the list has shown them
                    status = str(ev.data.get("status") or "stopped")
                    if status == "completed" and unsaid:
                        await s.emit("say", text=self.mark(lead) + unsaid)
                        self.said(lead, unsaid)
                    await s.close_card(task.id, "done" if status == "completed" else "stopped",
                                       "cancelled" if status == "stopped" else status, str(ev.data.get("reason") or status))
                await s._settle_label()
        except Exception as exc:  # the connection may be gone
            print(f"[{lead.name}] {type(exc).__name__}: {exc}", flush=True)

    def holds_for_helpers(self, task: Task) -> bool:
        team = task.lead.runtime.agents
        return team is not None and team.busy

    def notes_changed(self) -> None:
        for rt in self.runtimes:
            rt.sync_target_prompt()

    def settings_changed(self) -> None:
        """The leads and helpers end their tasks with the models they began with. The other settings are for them as well."""
        cfg, team = self.session.runtime.cfg, self.session.runtime.agents
        helpers = team.helpers if team is not None else ()
        for rt in (*(lead.runtime for lead in self._leads), *helpers):
            for key in _LIVE_SETTINGS:
                if key != "read_controls" or rt not in helpers:  # those of the user's screen are not for a helper
                    setattr(rt.cfg.agent, key, getattr(cfg.agent, key))
        for lead in self._leads:
            lead.runtime.cfg.voice = cfg.voice
            lead.runtime.sync_target_prompt()
        self._outdated = True
        self._replace_manager()

    def _replace_manager(self) -> None:
        """The next one is chosen among the agents there are now. One that is deciding finishes that first."""
        if self._outdated and self.manager is not None and not self.deciding:
            self._later(self.manager.aclose())
            self.manager = None

    def push(self, frame: ScreenFrame) -> None:
        """Show the leads what moves on the screen, each only its own part."""
        if self._pushing is None or self._pushing.done():
            self._pushing = asyncio.create_task(self._push(frame))

    async def _push(self, frame: ScreenFrame) -> None:
        least = self.session.runtime.cfg.agent.active_stream_min_change_ratio
        for lead in (self.default, *self._leads):
            if not self._works(lead):
                continue
            seen = await asyncio.to_thread(self.see, lead, frame)
            assert seen is not None
            last = lead.runtime._latest_frame
            share = await asyncio.to_thread(SkyDiveRuntime._visual_diff_ratio, last.jpeg_bytes if last else None, seen.jpeg_bytes)
            if share >= least and self._works(lead):
                lead.runtime.push_live_stream_update(frame=seen, change_ratio=share)

    # Stopping

    async def pause(self, reason: str) -> None:
        """Stop what happens on the user's screen. Helpers elsewhere go on, and their lead will report."""
        self._unheard.clear()
        if self._appointing is not None:
            self._appointing.cancel()
        if self.manager is not None:
            await self.manager.stop()
        await asyncio.gather(*(lead.runtime.stop_current(reason=reason) for lead in self._leads if lead.working))

    async def stop(self, reason: str) -> None:
        """Stop everything but the default agent and its helpers."""
        await self.pause(reason)
        for task in [t for t in self._tasks if not t.outcome and t.lead is not self.default]:
            await self._stop(task, reason)

    async def helpers_left(self, task_id: str | None) -> None:
        """The user has stopped helpers of this task. If it only waited for them, it is over."""
        task = next((t for t in self._tasks if t.id == task_id), None)
        if task is not None and not task.outcome and not self._runs(task):
            await self.session.close_card(task.id, "stopped", "cancelled", "task_stopped")

    async def _stop(self, task: Task, reason: str) -> None:
        if task.lead.runtime.agents is not None:
            await task.lead.runtime.agents.stop()
        await task.lead.runtime.stop_current(reason=reason)
        if not task.outcome:  # it was waiting for its helpers
            await self.session.close_card(task.id, "stopped", "cancelled", reason)

    async def aclose(self) -> None:
        await self.stop("shutdown")
        if self.manager is not None:
            await self.manager.aclose()
        await asyncio.gather(*map(self._dismiss, self._leads), *self._leaving, return_exceptions=True)
        self._leads.clear()

    # The task manager and what it can do

    def hear(self, text: str, *, sure: bool = True, whole: bool = False) -> None:
        if sure or whole:  # they went on speaking, so it was more than a noise
            self.heard(text)
        self._pass_on(text, sure, whole)

    def take_over(self, request: str) -> None:
        """The default agent has found several tasks in its request, and leaves all of it to the task manager."""
        self._tasks.remove(self.task_of(self.default))  # type: ignore[arg-type]  # or it would look as if somebody were at it
        self.room.release(self.default.name)
        self._pass_on(request, True, False)

    def _pass_on(self, text: str, sure: bool, whole: bool) -> None:
        self._replace_manager()
        if self.manager is not None:
            self.manager.hear(text, sure=sure, whole=whole)
            return
        self._unheard.append((text, sure, whole))
        if self._appointing is None or self._appointing.done():
            self._appointing = asyncio.create_task(self._appoint())

    def heard(self, text: str) -> None:
        """This was said to MiniSkydive."""
        self.session.runtime.history.log_user_input(text, source="task manager")
        self._news.append(f'- The user said: "{text}"')

    def works_in(self, window: int) -> bool:
        """Whether one of the tasks is at work in this window of the screen."""
        return self.room.owner(window) in {lead.name for lead in (self.default, *self._leads) if self._works(lead)}

    def did(self, text: str, done: ActionResult) -> None:
        """The user has said this, and it was done at once, beside the tasks. Whoever hears their next request has to know."""
        history = self.session.runtime.history
        history.log_user_input(text, source="quick action")
        history.log_actions(1, done.command.raw, [done])
        news = f'The user said: "{text}". That was done at once, with `{done.command.raw}`'
        self._news.append(f"- {news}")
        if self.manager is not None:
            self.manager.memory.append_user(f"{news}, and nothing is left to do.", tag="quick_action")
            self.manager.memory.append_assistant('{"do": []}', tag="quick_action_reply")

    async def _appoint(self) -> None:
        owner = self.session.runtime
        self._outdated = False
        try:
            mode = await choose_manager(owner)
            self.manager = TaskManager(self, owner, mode)
            print(f"[MANAGER] Appointed ({'as the default agent' if mode is None else 'another agent'})", flush=True)
            owner.history.log_task_manager(f"Appointed: {mode.name if mode else 'one like the default agent'}")
            for text, sure, whole in self._unheard:
                self.manager.hear(text, sure=sure, whole=whole)
        except Exception as exc:
            print(f"[MANAGER] None could be started: {type(exc).__name__}: {exc}", flush=True)
            await self.manager_failed()
            await self.manager_rests()
        finally:
            self._unheard.clear()

    def tasks(self) -> list[dict[str, Any]]:
        def state(task: Task) -> str:
            if task.outcome:
                return f"over ({task.outcome})"
            return "its lead is at work" if self._works(task.lead) else "its helpers are at work in the background"

        return [{"task": t.id, "title": t.title[:120], "state": state(t), "request": t.request[-800:], "last said": t.said[-400:],
                 "lead": t.lead.name} for t in self._tasks if not t.outcome or t in self._tasks[-12:]]

    async def picture(self) -> ScreenFrame | None:
        s = self.session
        return await s._capture_fresh_frame(0) or await asyncio.to_thread(s._provide_latest_frame, 0)

    def _find(self, task_id: str) -> Task:
        for task in self._tasks:
            if task.id == task_id:
                return task
        raise ValueError(f"there is no task {task_id}")

    def _one_more(self) -> None:
        most = self.session.runtime.cfg.agent.max_tasks
        if sum(map(self._runs, self._tasks)) >= most:
            raise ValueError(f"no more than {most} tasks can run at the same time, which only the user can change in the settings")

    async def start_lead(self, title: str, job: str, mode: ModeProfile | None, window: str | None) -> str:
        self._one_more()
        lead = self._make_lead("task-" + uuid.uuid4().hex[:12], mode)
        if window:
            try:
                await self.room.give(window, lead.name)
            except BaseException:
                self.room.release(lead.name)
                self._later(self._dismiss(lead))
                raise
        self._leads.append(lead)
        task = Task(self.session.next_task_id(), title, job, lead)
        self._tasks.append(task)
        if mode is not None and mode not in self.session.runtime.cfg.agent.modes:
            await lead.runtime.agents.tried(mode)  # type: ignore[union-attr]
        await self.work(task, job, "task manager")
        return task.id

    async def tell_lead(self, task_id: str, text: str, window: str | None, later: bool) -> str:
        task = self._find(task_id)
        if self.task_of(task.lead) not in (None, task) or task.lead not in (self.default, *self._leads):
            job = _TAKEN_OVER.format(request=task.request, said=task.said or "nothing", found=task.found or "nothing", text=text)
            return f"its lead has gone on to something else, so a new one has taken it over: {await self.start_lead(task.title, job, None, window)}"
        if task.outcome:
            self._one_more()
        if window:
            await self.room.give(window, task.lead.name)
            text += " (The window for this is open already and yours now: the one in the screenshot that is not grey.)"
        waiting = not task.outcome and self.holds_for_helpers(task)
        before, task.request = task.request, task.request + _ADDED + text
        if waiting and later:
            return "its lead does that once it has the results"
        if task.outcome or not task.lead.runtime.add(text):
            await self.work(task, (_MEANWHILE if waiting else _AGAIN).format(request=before, text=text), "task manager")
        return "its lead goes on with it"

    async def stop_lead(self, task_id: str) -> None:
        task = self._find(task_id)
        if not task.outcome:
            await self._stop(task, "task_stopped")

    async def open_window(self, what: str) -> str:
        hands = make_platform_executor(target="windows", dry_run=False)

        async def do(cmd: ActionCommand, frame: ScreenFrame | None) -> Any:
            return await open_page(cmd, hands.execute)

        return await self.room.open(what, do)

    def user_is_speaking(self) -> bool:
        """Or what they have said is still being recognized."""
        return self.session.hears_user

    def covered(self) -> list[tuple[str, str]]:
        """The windows in which somebody is at work and which cannot be seen, each with the one in front of it."""
        at_work = {lead.name for lead in (self.default, *self._leads) if self._works(lead)}
        return self.room.covered_leads(at_work)

    async def manager_says(self, text: str) -> None:
        if text:
            await self.session.emit("say", text=text)

    async def manager_failed(self, why: str = "") -> None:
        if why:
            return await self.session.emit("error", code="runtime", message=why)
        await self.session.emit("error", code="task_manager", message="Your last request was not carried out. Please say it again.")

    async def manager_rests(self) -> None:
        if self.manager is None or not self.manager.busy:
            self.session.undo.given_up()
        await self.session._settle_label()
