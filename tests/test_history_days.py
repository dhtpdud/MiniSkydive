"""`history_days`: what was said, done and seen earlier is deleted, and nothing else."""
from __future__ import annotations

import base64
import os
import sys
import time
from contextlib import contextmanager

import pytest
from starlette.testclient import TestClient

from skydive_agent import dpapi
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api import server
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.context import history_store
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

DAY = 86400.0
on_windows = pytest.mark.skipif(sys.platform != "win32", reason="only Windows encrypts the files")


@contextmanager
def _days_ago(days):
    then = time.time() - days * DAY
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(time, "time", lambda: then)
        yield then


def _old_store(root, session_id="desktop"):
    with _days_ago(5000):
        return HistoryStore(root, session_id=session_id)


def _live(store, days_ago, text, seq=1):
    """One request with an action and a screenshot, so many days ago."""
    with _days_ago(days_ago) as then:
        store.log_user_input(text, source="text")
        store.log_actions(1, "click 1 1", [ActionResult(command=ActionCommand(verb="click", args={}, raw=f"click {text}"), ok=True, finished_at=then)])
        frame = store.save_frame(ScreenFrame(jpeg_bytes=b"\xff\xd8 " + text.encode(), width=8, height=6, seq=seq, ts=then))
    os.utime(frame.saved_path, (then, then))


def _all_text(store):
    return "\n".join(line for path in (store.history_path, store.events_path) for line in read_lines(path))


@pytest.mark.parametrize("joined", [False, pytest.param(True, marks=on_windows)])
def test_only_what_is_older_goes_from_a_history_that_never_ends(tmp_path, monkeypatch, joined):
    store = _old_store(tmp_path)
    for seq, (days, text) in enumerate([(40, "사십일 전"), (31, "한 달 전"), (29, "이십구일 전"), (0, "오늘")], 1):
        _live(store, days, text, seq)
    store.save_standing_requests(["자막 달아줘"])
    if joined:  # many entries in one encrypted record, as after a restart
        monkeypatch.setattr(history_store, "_MAX_RECORDS", 1)
        store = HistoryStore(tmp_path, session_id="desktop", include_legacy_sessions=True)
        assert len(store.history_path.read_bytes().splitlines()) == 2  # and the header of this start
    store.delete_older_than(30)
    text = _all_text(store)
    assert all(gone not in text for gone in ("사십일 전", "한 달 전")) and all(text.count(kept) == 4 for kept in ("이십구일 전", "오늘"))
    assert sorted(p.name[:8] for p in store.frames_dir.iterdir()) == ["seq_0003", "seq_0004"]
    assert [f.jpeg_bytes.decode("utf-8", "ignore")[1:] for f in store.recall_window().frames] == ["이십구일 전", "오늘"]
    assert store.load_standing_requests() == ["자막 달아줘"] and not list(tmp_path.rglob("*.tmp"))
    before = store.history_path.read_bytes()
    store.delete_older_than(30)
    assert store.history_path.read_bytes() == before
    _live(store, 0, "그다음")
    assert "그다음" in HistoryStore(tmp_path, session_id="desktop").read_tail()


@pytest.mark.parametrize("days", [0, -1])
def test_zero_means_never(tmp_path, days):
    store = _old_store(tmp_path)
    _live(store, 4000, "옛날")
    store.delete_older_than(days)
    assert "옛날" in _all_text(store) and len(list(store.frames_dir.iterdir())) == 1


def test_files_that_are_not_the_history_stay(tmp_path):
    old, helper = _old_store(tmp_path, "task-1"), _old_store(tmp_path / "agents", "a1")
    for store in (old, helper):
        _live(store, 50, "예전 일")
    (helper.session_dir / "보고서.pdf").write_bytes(b"%PDF")
    os.utime(helper.session_dir / "보고서.pdf", (1e9, 1e9))
    (tmp_path / "brain.log").write_text("log", encoding="utf-8")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "history.txt").write_text("다른 프로그램의 기록\n", encoding="utf-8")
    HistoryStore(tmp_path, session_id="desktop").delete_older_than(30)
    left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert left == ["agents/a1/보고서.pdf", "brain.log", "desktop/history.txt", "other/history.txt"]
    assert (tmp_path / "other" / "history.txt").read_text(encoding="utf-8") == "다른 프로그램의 기록\n" and not old.session_dir.exists()
    _live(old, 0, "다시")  # its task goes on
    assert "다시" in old.read_tail() and len(list(old.frames_dir.iterdir())) == 1


def test_what_is_written_meanwhile_is_not_lost(tmp_path, monkeypatch):
    store = _old_store(tmp_path)
    _live(store, 50, "예전 일")
    _live(store, 0, "오늘")
    real, said = history_store._ENTRY_TIME_RE, []

    class Slow:
        def match(self, entry):
            if len(said) < 5:
                said.append(f"방금 {len(said)}")
                store.log_user_input(said[-1], source="text")
            return real.match(entry)

    monkeypatch.setattr(history_store, "_ENTRY_TIME_RE", Slow())
    store.delete_older_than(30)
    text = "\n".join(read_lines(store.history_path))
    assert "예전 일" not in text and "오늘" in text and all(s in text for s in said) and len(said) == 5


@on_windows
def test_a_record_of_another_account_stays(tmp_path):
    store = _old_store(tmp_path)
    foreign = base64.b64encode(dpapi.MAGIC + b"of another PC" * 9) + b"\n"
    _live(store, 50, "예전 일")
    with store.history_path.open("ab") as fh:
        fh.write(foreign)
    _live(store, 0, "오늘")
    store.delete_older_than(30)
    assert foreign in store.history_path.read_bytes() and "예전 일" not in _all_text(store) and "오늘" in _all_text(store)


def test_the_app_can_set_it_and_a_choice_can_be_taken_back(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_SETTLE_S", 1.0)
    cfg = AppConfig(vad=VADConfig(backend="energy"), agent=AgentConfig(dry_run=True))
    cfg.context.history_days = 7  # from config.toml, but the app has another choice saved
    store = _old_store(tmp_path)
    _live(store, 50, "예전 일")
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR(), history=store)

    def wait_until_gone(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and store.session_dir.exists():
            time.sleep(0.05)
        return not store.session_dir.exists()

    with TestClient(server.create_app(cfg, runtime=rt)) as client:
        def send(value):
            return client.post("/v1/config", json={"history_days": value}).json()["history_days"]

        assert [send(v) for v in (0, True, "7", 7.0, None, -3)] == [0] * 6 and client.get("/v1/config").json()["history_days"] == 0
        assert send(10**9) == 3650 and send(7) == 7 and send(0) == 0
        assert not wait_until_gone(1.6)
        assert "예전 일" in _all_text(store) and send(7) == 7 and wait_until_gone(10)
