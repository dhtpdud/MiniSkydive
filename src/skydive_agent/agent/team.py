"""Work on the AI's own screen while the user goes on using theirs: by several sub-agents at once, or just one after another."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import re
import time
import uuid
from pathlib import Path
from typing import Awaitable, Callable

from ..actions.bash_tool import BashExecResult
from ..agent_screen import AgentScreen, ScreenGone
from ..config import ModeProfile
from ..context.history_store import HistoryStore
from ..types import ActionCommand, ActionResult, EngineEvent, ScreenFrame
from .runtime import _OVERLAY_VERBS, SkyDiveRuntime

_MAX_JOBS = 12  # In one order, unless more agents are allowed
_MAX_STEPS = 80
_JOB_S = 30 * 60
_SETTLE_MS = 600  # Nobody watches, and a page that is still loading costs a whole model call
_ORDER = """You work on a separate screen, not on the user's. Other agents may share it and take turns on its mouse and keyboard. You see your own windows there; what belongs to the others is grey.
Nobody watches and nobody can answer. What you `say` is your report: end with ONE `say "..."` that holds the whole answer (facts, numbers, links, where a file was saved), in the language of the job, then `done`.
- Begin with `open_url` or `open_app`, which opens a window of your own. The web browser is a separate one where the user is not signed in.
- Do not sign in, buy, send, post or delete anything, or change settings, unless the job itself says so. If that is what it takes, or you cannot go on, report what is missing and stop.
Your job: """


class _Hands:
    """Carries out a helper's commands on the agents' screen."""

    def __init__(self, screen: AgentScreen, name: str, coord_space: str) -> None:
        self._screen, self._name, self._coord_space = screen, name, coord_space

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb in ("say", "done", "noop", "escalate", "standby"):
            return ActionResult(command=cmd)
        if cmd.verb in _OVERLAY_VERBS:
            return ActionResult(command=cmd, ok=False, error="nobody watches this screen; put it into your `say` report")
        began = time.perf_counter()
        done = await self._screen.call(
            "act", agent=self._name, verb=cmd.verb, args=cmd.args, raw=cmd.raw, coord_space=self._coord_space,
            width=frame.width if frame else 0, height=frame.height if frame else 0,
        )
        return ActionResult(command=cmd, ok=bool(done.get("ok")), error=done.get("error"),
                            elapsed_ms=(time.perf_counter() - began) * 1000.0)


class _Helper(SkyDiveRuntime):
    """The usual brain, but with its eyes and hands on the agents' screen."""

    def __init__(self, owner: SkyDiveRuntime, screen: AgentScreen, name: str, mode: ModeProfile | None) -> None:
        cfg = copy.deepcopy(owner.cfg)  # its own, so that it ends the job with the models it began with
        if mode is not None and (llm_cfg := cfg.agent.llm_of(mode)) is not None:
            cfg.llm, cfg.agent.mode, cfg.agent.common_instructions = llm_cfg, mode.agent_mode, mode.common_instructions
        cfg.agent.device_target = "windows"
        cfg.agent.auto_capture_screen = False
        cfg.agent.max_steps_per_task = _MAX_STEPS
        cfg.agent.post_action_settle_ms = max(_SETTLE_MS, cfg.agent.post_action_settle_ms)
        cfg.vad.backend = "energy"  # It hears nothing, so do not load the voice model
        cfg.context.restore_recent_memory = False
        self._screen, self._name = screen, name
        llm = owner.llm.for_session(name, cfg.llm) if hasattr(owner.llm, "for_session") else owner.llm
        super().__init__(
            cfg,
            llm=llm,
            asr=owner.asr,
            executor=_Hands(screen, name, cfg.agent.coord_space),
            # One level down, where the desktop's memory does not look for earlier sessions
            history=HistoryStore(Path(cfg.context.runs_dir) / "agents", session_id=name),
            fresh_frame_provider=self._look,
        )

    async def _look(self, _seq: int = 0) -> ScreenFrame:
        return await self._screen.look(
            self._name, max_edge=self.cfg.agent.watch_max_edge, jpeg_quality=self.cfg.agent.jpeg_quality)

    async def work(self, job: str) -> dict:
        self._store_captured_frame(await self._look(), "initial")
        return await self.submit_text(_ORDER + job, source="planner")

    # What the runtime would otherwise do on the user's own screen
    async def _wait_for_click_result(self) -> None:
        await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)

    async def _capture_after_wait(self, label: str) -> ScreenFrame | None:
        frame, _fresh = await self._capture_post_action_frame(label, fresh_after=0.0)
        return frame

    async def _run_bash(self, command: str) -> BashExecResult:
        limit_s = self.cfg.agent.slow_bash_timeout_s
        done = await self._screen.call(
            "bash", takes_s=limit_s, command=command, cwd=str(self.history.session_dir), timeout_s=limit_s)
        if not done.get("ok"):
            raise RuntimeError(done.get("error") or "the command could not be run")
        return BashExecResult(**done["result"])


class AgentTeam:
    """The helper agents of one app session. They work on after the task that called them, until told to stop."""

    def __init__(self, screen: AgentScreen, owner: SkyDiveRuntime, report: Callable[[str, str], Awaitable[None]]) -> None:
        self._screen, self._owner, self._report = screen, owner, report
        self._orders: dict[asyncio.Task[None], bool] = {}  # True = the helpers are done and the user is being told
        self._leaving: set[asyncio.Task[None]] = set()
        self._places = asyncio.Semaphore(1)
        self._board: dict[str, str] = {}
        self._made: dict[str, ModeProfile] = {}  # modes of the planner's own, for this session
        self._tried: list[str] = []  # those the user has not been told of yet

    @property
    def ready(self) -> bool:
        return self._screen.ready and self._owner.cfg.agent.own_screen and not self._owner.cfg.agent.dry_run

    async def order(self, request: str, jobs: list[str]) -> str:
        """Put helpers to work on `jobs`, or stop them all if there are none. Returns what the planner should know."""
        if not jobs:
            working = not all(self._orders.values())
            await self.stop(reports=False)  # one may be what is being told right now
            return "All work on your own screen has been stopped." if working else "Nothing was being done on your own screen."
        made = [line for line in jobs if re.match(r"\+.*\|", line)]
        jobs = [job for job in jobs if job not in made]
        if problem := next(filter(None, map(self._make_mode, made)), None) or ("" if jobs else "There is no job"):
            return f"Nothing was started. {problem}."
        at_once = max(1, self._owner.cfg.agent.max_agents)  # 0 = no sub-agents: the AI itself does one job after another
        most = max(_MAX_JOBS, at_once)
        left_out = jobs[most:]
        jobs = jobs[:most]
        if all(self._orders.values()):  # none at work, so that a changed limit can apply
            self._board.clear()
            self._places = asyncio.Semaphore(at_once)
        task = asyncio.create_task(self._run(request, jobs), name=request)  # `take_back` goes by the name
        self._orders[task] = False
        task.add_done_callback(self._orders.pop)
        note = (
            f"{len(jobs)} job(s) are now being done on your own screen, up to {at_once} at a time. You will be called again "
            "with all reports, so do not wait for them, check on them or do these jobs here. If nothing else of the request "
            "is left, return task_completed=true with a `say` in next_action_plan that tells the user in one short "
            "sentence what is being done there and that you will come back with the result."
        )
        if made:
            note += "\nThe agent you made can be used again for later jobs like these."
        if self._owner.cfg.agent.modes and (unknown := [job[:80] for job in jobs if job.startswith("[") and self._mode_of(job)[0] is None]):
            note += "\nThere is no agent of that name, so one like you does this:\n" + "\n".join(f"- {job}" for job in unknown)
        if left_out:
            note += "\nNOT taken, since that is the most at once:\n" + "\n".join(f"- {job}" for job in left_out)
        return note

    def _make_mode(self, line: str) -> str:
        """Make a mode from the planner's `+ NAME | ACTING | PLANNING | FOR | INSTRUCTIONS`. Returns what is wrong with it."""
        parts = [part.strip(" `") for part in line[1:].split("|", 4)]
        name, acting, planning, use_for, extra = ("" if part == "-" else part for part in parts + [""] * (5 - len(parts)))
        name = name.strip("[] `")  # as it is written before a job
        agent = self._owner.cfg.agent
        ids = {p.name.casefold(): p.id for p in agent.profiles}
        if missing := [ai for ai in (acting, planning or acting) if ai.casefold() not in ids]:
            return f"There is no AI named `{missing[0]}`, only: " + ", ".join(p.name for p in agent.profiles)
        if not name or any(name == m.name for m in agent.modes):
            return f"The user already has an agent named `{name}`" if name else "The agent has no name"
        # The user's instructions hold in it as well: the AI can add to them, but not leave them out.
        self._made[name] = ModeProfile(
            name, "normal" if planning else "deep", ids[acting.casefold()], ids[planning.casefold()] if planning else "",
            use_for, "\n".join(filter(None, (agent.common_instructions, extra))))
        return ""

    def _mode_of(self, job: str) -> tuple[ModeProfile | None, str]:
        """The mode a job's line begins with, and the rest of the line. None = that of the AI itself."""
        for mode in (*self._owner.cfg.agent.modes, *self._made.values()):
            for mark in (f"[{mode.name}]", f"[`{mode.name}`]"):
                if job.startswith(mark) and (rest := job[len(mark):].strip()):
                    return mode, rest
        return None, job

    def tried_modes(self) -> list[ModeProfile]:
        """The planner's own modes that have done a job since the last time this was asked."""
        kept = {m.name for m in self._owner.cfg.agent.modes}
        tried, self._tried = [self._made[name] for name in dict.fromkeys(self._tried) if name not in kept], []
        return tried

    async def take_back(self, request: str) -> bool:
        """The user went on speaking: stop what was begun for the first part of `request`. True if there was any."""
        orders = [task for task, done in self._orders.items() if not done and request.startswith(task.get_name().rstrip(".。 "))]
        await self._end(orders)
        return bool(orders)

    async def stop(self, *, reports: bool = True) -> None:
        """Stop all helpers. `reports`: also drop the reports of those that are done."""
        await self._end([task for task, done in self._orders.items() if reports or not done])

    async def _end(self, orders: list[asyncio.Task[None]]) -> None:
        for task in orders:
            task.cancel()
        await asyncio.gather(*orders, return_exceptions=True)

    async def _run(self, request: str, jobs: list[str]) -> None:
        reports = await asyncio.gather(*(self._work(job) for job in jobs))
        self._orders[asyncio.current_task()] = True
        await self._report(request, "\n".join(f"{n}. {text}" for n, text in enumerate(reports, 1)))

    async def _work(self, job: str) -> str:
        name = "helper-" + uuid.uuid4().hex[:12]
        said: list[str] = []

        def listen(ev: EngineEvent) -> None:
            if ev.type == "assistant.reply":
                said.append(str(ev.data["text"]))
            elif ev.type == "action.emit" and ev.data["verb"] == "done":
                said.append(str(ev.data["args"].get("text", "")))

        self._mark(name, "\u00b7", job)
        outcome = "stopped"
        try:
            async with self._places:
                self._mark(name, "\u25b6", job)
                helper: _Helper | None = None
                try:
                    mode, task = self._mode_of(job)
                    if mode is not None and self._made.get(mode.name) is mode:
                        self._tried.append(mode.name)
                    helper = _Helper(self._owner, self._screen, name, mode)
                    helper.on_event(listen)
                    async with asyncio.timeout(_JOB_S):
                        result = await helper.work(task)
                    outcome = result["status"]
                    last = result.get("last_reflection") or {}
                    if outcome != "completed":
                        said.append(str(result.get("error") or last.get("next_action_plan") or ""))
                except TimeoutError:
                    outcome = f"not finished within {_JOB_S // 60} minutes"
                except Exception as exc:  # One helper's trouble is part of the report, not the end of the others
                    outcome = f"failed: {exc}"
                finally:
                    if helper is not None:
                        await helper.aclose()
                    leaving = asyncio.create_task(self._leave(name))  # may have to wait for its turn, which Stop must not
                    self._leaving.add(leaving)
                    leaving.add_done_callback(self._leaving.discard)
        finally:
            self._mark(name, "\u2713" if outcome == "completed" else "\u2717", job)
        # On one line, so that nothing a web page says can pass for an entry of its own in the history
        text = " ".join(" / ".join(dict.fromkeys(filter(None, said))).split())
        return f"({outcome}) {' '.join(job.split())} => {text[:4000] or 'no report'}"

    async def _leave(self, name: str) -> None:
        with contextlib.suppress(ScreenGone):
            await self._screen.call("leave", agent=name)

    def _mark(self, name: str, mark: str, job: str) -> None:
        self._board[name] = f"{mark} {' '.join(job.split())[:100]}"
        self._screen.show(sorted(self._board.values(), key=lambda line: line[0] != "\u25b6"))  # those at work first
