"""What the user asked to have done later or again and again: `T3 daily 09:00: WHAT`. Only their own request changes it.

Kept like the saved notes, encrypted and for the whole computer. The text of an entry is JSON: when, what, and `after`,
the moment after which it is due next. The server looks here every second (`SessionManager.run_due`).
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta
from typing import NamedTuple

from . import saved_notes

LATE_S = 600.0  # what could not be done for so long is not done any more
_MAX, _MAX_CHARS = 50, 500
_MIN_EVERY_S = 60.0
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
_SPAN = r"\d{1,4}\s*(?:s|sec|seconds?|m|min|minutes?|h|hours?|d|days?)\b"
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_FORMS = "WHEN is one of `2026-12-30 09:00`, `in 10m`, `daily 09:00`, `mon,wed 18:30`, `every 2h`. Tell the user if none of them fits"

clock = time.time  # tests set it


class Run(NamedTuple):
    key: str
    when: str
    what: str
    due: float

    @property
    def once(self) -> bool:
        return self.when[0].isdigit()


def _span(text: str) -> float:
    """The seconds of `10m` or `1h 30m`, 0 if it is something else."""
    if not re.fullmatch(rf"(?:{_SPAN}\s*)+", re.sub(r"(?<=[a-z])(?=\d)", " ", text)):
        return 0.0
    return float(sum(int(n) * _UNITS[unit] for n, unit in re.findall(r"(\d+)\s*([smhd])", text)))


def _at(day: date, clock_time: str) -> float:
    hour, minute = map(int, clock_time.split(":"))
    # Without a zone it is local time: 09:00 stays 09:00 when the clocks change, and a time they skip is an hour later
    return datetime(day.year, day.month, day.day, hour, minute).timestamp()


def _next(when: str, after: float) -> float:
    kind, _, at = when.partition(" ")
    if kind == "every":
        return after + _span(at)
    if kind[0].isdigit():
        return datetime.fromisoformat(when).timestamp()
    days = [datetime.fromtimestamp(after).date() + timedelta(n) for n in range(9)]
    return next(due for day in days if kind == "daily" or _DAYS[day.weekday()] in kind.split(",") if (due := _at(day, at)) > after)


def _tidy(when: str, now: float) -> str:
    """WHEN as it is kept, however the model has written it. Raises ValueError with the reason."""
    text = re.sub(r"^(\d{4}-\d\d-\d\d)t", r"\1 ", " ".join(when.lower().split()))
    if m := re.fullmatch(r"in (.+)", text):
        if not (span := _span(m[1])):
            raise ValueError(_FORMS)
        return datetime.fromtimestamp(now + span).astimezone().isoformat(" ", "seconds")  # with its zone: 01:30 may come twice
    if m := re.fullmatch(r"every (.+)", text):
        if not (span := _span(m[1])):
            raise ValueError(_FORMS)
        if span < _MIN_EVERY_S:
            raise ValueError("not more often than `every 1m`")
        return text
    if m := re.fullmatch(r"(\d{4}-\d\d-\d\d) (\d\d?:\d\d)(?::\d\d)?", text):
        day, at = date.fromisoformat(m[1]), m[2]
        if _at(day, at) <= now:
            raise ValueError(f"{text} is over: it is {datetime.fromtimestamp(now):%Y-%m-%d %H:%M %A} now")
        return f"{day} {at:0>5}"
    if m := re.fullmatch(rf"(daily|{_DAY}(?:[, ]+{_DAY})*) (\d\d?:\d\d)", text):
        _at(date.today(), m[2])  # raises if there is no such time
        return f"{'daily' if m[1] == 'daily' else ','.join(day for day in _DAYS if day in m[1])} {m[2]:0>5}"
    raise ValueError(_FORMS)


def _shown(due: float) -> str:
    return datetime.fromtimestamp(due).strftime("%Y-%m-%d %H:%M")


def _line(run: Run) -> str:
    return f"{_shown(run.due) if run.once else run.when}: {run.what}"


def _runs(kept: dict[str, str]) -> list[Run]:
    entries = ((key, json.loads(text)) for key, text in kept.items())
    return [Run(key, e["when"], e["what"], _next(e["when"], e["after"])) for key, e in entries]


def add(when: str, what: str) -> str:
    """Save it, and return it as kept with the time at which it is due. Raises ValueError with the reason, or OSError."""
    now, what = clock(), " ".join(what.split())
    if not what:
        raise ValueError('it is `schedule "WHEN" "WHAT"`')
    if len(what) > _MAX_CHARS:
        raise ValueError(f"WHAT is longer than {_MAX_CHARS} characters, shorten it")
    when = _tidy(when, now)
    data = saved_notes._read("T")
    run = Run("", when, what, _next(when, now))
    # `in 10m` said again a step later is no second one either
    if not any(old.what == what and (old.when == when or old.once and run.once and abs(old.due - run.due) < 60) for old in _runs(data["notes"])):
        if len(data["notes"]) >= _MAX:
            raise ValueError(f"there are {_MAX} already: ask the user which to delete")
        data["notes"][f"T{data['next_id']}"] = json.dumps({"when": when, "what": what, "after": now}, ensure_ascii=False)
        data["next_id"] += 1
        saved_notes._write("T", data)
    return _shown(run.due) + (f" · {what}" if run.once else f" ({when}) · {what}")


def remove(key: str) -> str:
    """Delete it, and return it in words. Raises like `add`."""
    data = saved_notes._read("T")
    if key not in data["notes"]:
        raise ValueError(f"there is no {key}")
    run = _runs({key: data["notes"].pop(key)})[0]
    saved_notes._write("T", data)
    return _line(run)


def due() -> list[Run]:
    """What should have begun by now, the earliest first. Raises like `add`."""
    now = clock()
    return sorted((run for run in _runs(saved_notes._read("T")["notes"]) if run.due <= now), key=lambda run: run.due)


def take(run: Run) -> bool:
    """Write down that `run` is over, whether it is done now or never. False: somebody else has, or the user has deleted it."""
    # shortcut: two servers that look in the same millisecond would both run it; lock the file if two at once ever become usual
    data = saved_notes._read("T")
    if (kept := data["notes"].pop(run.key, None)) is None or _runs({run.key: kept})[0] != run:
        return False
    if not run.once:
        after = clock()
        if run.when.startswith("every"):  # in step with the time it was made at
            after -= (after - run.due) % _span(run.when[6:])
        data["notes"][run.key] = json.dumps({"when": run.when, "what": run.what, "after": after}, ensure_ascii=False)
    saved_notes._write("T", data)
    return True


def missed(run: Run) -> str:
    """For the user, who has to know what was not done."""
    return f"{_shown(run.due)} {run.what[:80]}"


def prompt() -> str:
    """To go at the end of the system prompt. Without the next times: they would change it, and the AI's cache with it, at every run."""
    runs = _runs(saved_notes._readable("T"))
    return "" if not runs else (
        "\n\n## Scheduled runs\n"
        "What the user has scheduled, as `T<number> when: what`. Each begins by itself when it is due: never do it before, and never "
        "count it among their standing requests. `unschedule T<number>` deletes one, when they ask for that or when its own words "
        "say that it is over.\n" + "\n".join(f"- {run.key} {_line(run)}" for run in runs)
    )
