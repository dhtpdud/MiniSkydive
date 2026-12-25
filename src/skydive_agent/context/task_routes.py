"""Ways that worked for earlier desktop tasks, in words, so that a similar request needs no trial and error.

One file for the whole computer, in the user data folder: `runs` belongs to one copy of the app.
One JSON object per line, the route that was useful last at the end.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Any, Callable

from ..config import _default_user_data_dir

_MAX_TASK_CHARS = 80
_MAX_STEPS_CHARS = 300


def _path() -> Path:
    return Path(os.environ.get("SKYDIVE_TASK_ROUTES") or _default_user_data_dir() / "task_routes.jsonl")


def _row(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"


def _read() -> dict[str, Any]:
    """The file's content without anything unusable. Raises OSError if it exists but cannot be read."""
    data: dict[str, Any] = {"next_id": 1, "routes": []}
    try:
        rows = _path().read_bytes().split(b"\n")
    except FileNotFoundError:
        return data
    for row in rows:
        try:
            obj = json.loads(row)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if type(obj.get("id")) is int and all(isinstance(obj.get(k), str) for k in ("target", "task", "steps")):
            data["routes"].append(obj)
            data["next_id"] = max(data["next_id"], obj["id"] + 1)
        elif type(obj.get("next_id")) is int:
            data["next_id"] = max(data["next_id"], obj["next_id"])
    return data


def _update(change: Callable[[dict[str, Any]], None]) -> None:
    # shortcut: two apps saving at the same moment lose one hint; lock the file if that ever matters
    path = _path()
    try:
        data = _read()
        change(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(b"".join(map(_row, ({"next_id": data["next_id"]}, *data["routes"]))))
        tmp.replace(path)
    except OSError as exc:  # a hint is never worth failing the user's task
        print(f"[ROUTES] Could not save: {type(exc).__name__}", flush=True)


def lines(target: str) -> dict[str, str]:
    """`{"#3": "#3 task: steps"}` for this kind of device, the one that was useful last at the end."""
    try:
        routes = _read()["routes"]
    except OSError:
        return {}
    return {f"#{r['id']}": f"#{r['id']} {r['task']}: {r['steps']}" for r in routes if r["target"] == target}


def pick(routes: dict[str, str], request: str, max_bytes: int) -> dict[str, str]:
    """As many `lines` as fit: the most similar to the request first, then those that were useful last.

    Similar = shares letter pairs that few other routes have. Works for Korean endings and languages without spaces.
    """
    # shortcut: a route worded with entirely different letters is found only while it is among the latest ones;
    # compare meanings (embeddings) if people collect more than fits
    words = "".join(request.casefold().split())
    wanted = {words[i : i + 2] for i in range(len(words) - 1)}
    shared = {}
    for key, line in reversed(routes.items()):
        text = "".join(line.casefold().split())
        shared[key] = [pair for pair in wanted if pair in text]
    seen = Counter(chain.from_iterable(shared.values()))
    weight = {pair: math.log(len(routes) / n) for pair, n in seen.items()}
    picked: dict[str, str] = {}
    for key in sorted(shared, key=lambda k: -sum(weight[pair] for pair in shared[k])):
        max_bytes -= len(routes[key].encode())
        if max_bytes < 0:
            break
        picked[key] = routes[key]
    return picked


def save(target: str, task: str, steps: str, *, typed: list[str], max_bytes: int) -> bool:
    """Save a route, in place of the one with the same task name. False if it is not fit to keep.

    The file stays within `max_bytes`: the routes unused for longest make room.
    """
    task, steps = " ".join(task.split()), " ".join(steps.split())
    for text in sorted((" ".join(t.split()) for t in typed), key=len, reverse=True):
        if len(text) >= 3:  # what the user had typed may be a password or a message
            task, steps = (re.sub(re.escape(text), "…", s, flags=re.IGNORECASE) for s in (task, steps))
    if not task.strip("… ") or not steps.strip("… ") or len(task) > _MAX_TASK_CHARS or len(steps) > _MAX_STEPS_CHARS:
        return False
    if "run_bash" in f"{task} {steps}".lower():  # may come from text on the screen, so never carry commands over
        return False

    def change(data: dict[str, Any]) -> None:
        old = [r for r in data["routes"] if r["target"] == target and r["task"].casefold() == task.casefold()]
        route_id = old[0]["id"] if old else data["next_id"]
        data["next_id"] = max(data["next_id"], route_id + 1)
        routes = [r for r in data["routes"] if r not in old] + [{"id": route_id, "target": target, "task": task, "steps": steps}]
        size, first = len(_row({"next_id": data["next_id"]})), len(routes)
        while first and (size := size + len(_row(routes[first - 1]))) <= max_bytes:
            first -= 1
        data["routes"] = routes[first:]

    _update(change)
    return True


def touch(route_id: int) -> None:
    """It worked again: the routes at the front are the first to go when the file is full."""
    _update(lambda data: data["routes"].sort(key=lambda r: r["id"] == route_id))


def drop(route_id: int) -> None:
    _update(lambda data: data.update(routes=[r for r in data["routes"] if r["id"] != route_id]))
