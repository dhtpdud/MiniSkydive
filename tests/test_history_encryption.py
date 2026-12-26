"""The history on disk: encrypted on Windows, readable by the app, and converted from older versions without a loss."""
from __future__ import annotations

import base64
import os
import sys
import time

import pytest

from skydive_agent import dpapi
from skydive_agent.context import history_store
from skydive_agent.context.history_store import HistoryStore, read_lines
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="only Windows encrypts the files")
SAID = "내 포털 비밀번호 Zebra77야"
JPEG = b"\xff\xd8\xff\xe0 picture of Zebra77"


def _open(root, session_id="desktop", legacy=True):
    return HistoryStore(root, session_id=session_id, include_legacy_sessions=legacy)


def _fill(store, seq=7):
    store.log_user_input(SAID, source="text")
    store.save_frame(ScreenFrame(jpeg_bytes=JPEG, width=8, height=6, seq=seq, ts=time.time()))
    cmd = ActionCommand(verb="type", args={"text": "Zebra77"}, raw='type "Zebra77"')
    store.log_actions(1, 'type "Zebra77"\nsay "Zebra77 입력"', [ActionResult(command=cmd, ok=True)])
    store.save_standing_requests(["Zebra77"])


def _old_version(root, session_id="desktop"):
    """The same files in plain text, with the line ends of a Windows text file."""
    store = _open(root, session_id, legacy=False)
    _fill(store)
    for path in (store.history_path, store.events_path):
        path.write_text("\n".join(read_lines(path)) + "\n", encoding="utf-8")
    for path in store.frames_dir.iterdir():
        path.write_bytes(JPEG)
    store._requests_path.write_text('["Zebra77"]', encoding="utf-8")
    return store


def _files(root):
    return [p for p in root.rglob("*") if p.is_file()]


def _wait_for_frames(root):
    for _ in range(200):
        if all(p.read_bytes().startswith(dpapi.MAGIC) for p in root.glob("*/frames/*")):
            return
        time.sleep(0.01)


def test_nothing_said_or_seen_is_on_disk_in_plain_text(tmp_path):
    store = _open(tmp_path)
    _fill(store)
    assert len(_files(tmp_path)) == 4
    for path in _files(tmp_path):
        raw = path.read_bytes()
        decoded = b"".join(base64.b64decode(line) for line in raw.splitlines() if line.startswith(history_store._SEALED))
        assert b"Zebra77" not in raw + decoded and "비밀번호".encode() not in raw + decoded, path.name

    again = _open(tmp_path)
    assert again.last_frame_seq == 7 and again.load_standing_requests() == ["Zebra77"]
    assert SAID in again.read_tail() and SAID in again.build_startup_digest()
    recalled = again.recall_window(keyword="", last_seconds=60)
    assert any("say \"Zebra77" in line or 'type "Zebra77"' in line for line in recalled.lines)
    assert [frame.jpeg_bytes for frame in recalled.frames] == [JPEG]


def test_what_an_older_version_wrote_is_encrypted_without_a_loss(tmp_path):
    old = [_old_version(tmp_path), _old_version(tmp_path, "20261201-earlier")]
    before = {path: read_lines(path) for store in old for path in (store.history_path, store.events_path)}
    for store in old:
        os.utime(store.history_path, (1.7e9, 1.7e9))
    assert _open(tmp_path, "api", legacy=False) and b"Zebra77" in old[0].history_path.read_bytes()  # only the desktop's own start

    store = _open(tmp_path)
    _wait_for_frames(tmp_path)
    for path, lines in before.items():
        assert b"Zebra77" not in path.read_bytes() and read_lines(path)[:len(lines)] == lines
    assert old[1].history_path.stat().st_mtime == 1.7e9
    assert all(b"Zebra77" not in p.read_bytes() for p in _files(tmp_path)) and store.load_standing_requests() == ["Zebra77"]
    assert not list(tmp_path.rglob("*.tmp")) and store.last_frame_seq == 7
    store.log_user_input("새 말", source="text")
    assert "새 말" in store.read_tail() and SAID in store.read_tail()


@pytest.mark.parametrize("broken", ["encrypt", "read back", "added to"])
def test_a_failed_conversion_leaves_the_old_files_alone(tmp_path, monkeypatch, broken):
    old = _old_version(tmp_path)
    before = {path: path.read_bytes() for path in _files(tmp_path)}
    real = dpapi.dpapi

    def failing(data, *, protect):
        if broken == "encrypt" and protect:
            raise OSError("no")
        if broken == "added to" and protect and data.startswith(b"==="):
            with old.history_path.open("ab") as fh:  # by another running app
                fh.write(b"  - more\n")
        return b"other" if broken == "read back" and not protect else real(data, protect=protect)

    monkeypatch.setattr(dpapi, "dpapi", failing)
    history_store._seal_old_frames([old.frames_dir])
    old._seal_old_files()
    time.sleep(0.05)
    kept = old.history_path.read_bytes()
    assert kept == before[old.history_path] + (b"  - more\n" if broken == "added to" else b"")
    if broken != "added to":
        assert {path: path.read_bytes() for path in before} == before


def test_a_record_of_another_account_is_skipped_and_never_dropped(tmp_path, monkeypatch):
    store = _open(tmp_path)
    foreign = base64.b64encode(dpapi.MAGIC + b"of another PC" * 9)
    with store.history_path.open("ab") as fh:
        fh.write(foreign + b"\n")
    store.log_user_input("다음 말", source="text")
    monkeypatch.setattr(history_store, "_MAX_RECORDS", 1)
    again = _open(tmp_path)
    assert "다음 말" in again.read_tail() and foreign in again.history_path.read_bytes()


def test_many_records_are_joined_at_the_start(tmp_path, monkeypatch):
    monkeypatch.setattr(history_store, "_MAX_RECORDS", 5)
    store = _open(tmp_path)
    for i in range(20):
        store.log_user_input(f"말 {i}", source="text")
    before = read_lines(store.history_path)
    again = _open(tmp_path)
    assert len(again.history_path.read_bytes().splitlines()) == 2  # the joined ones and the new header
    assert read_lines(again.history_path)[:-1] == before


def test_no_plain_text_when_windows_cannot_encrypt(tmp_path, monkeypatch):
    store = _open(tmp_path)

    def no(*_a, **_k):
        raise OSError("no")

    monkeypatch.setattr(dpapi, "dpapi", no)
    with pytest.raises(OSError):
        store.log_user_input(SAID, source="text")
    assert SAID.encode() not in store.history_path.read_bytes()


def test_empty_sessions_do_not_take_the_place_of_real_ones(tmp_path):
    real = _open(tmp_path, "real", legacy=False)
    real.log_user_input("예전 말", source="text")
    for i in range(35):
        _open(tmp_path, f"empty{i}", legacy=False)
    assert "예전 말" in _open(tmp_path).build_startup_digest()
