"""Arithmetic dictated to the Windows Calculator, typed and corrected while the user is still speaking.

Without the model: its answer takes a second or more and starts over at every pause, by when the user is two numbers ahead.
"""
from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from ..types import ActionCommand, ActionResult

if TYPE_CHECKING:
    from .skydive_session import SkydiveAppSession

# shortcut: Korean and symbols only; other languages go to the model as before. Add their words here if they are needed.
# The odd spellings are what the local speech recognition really makes of these words.
_LIKE_MINUS = r"(?:[배백매애]기|배이)(?![가-힣])"  # words of their own as well, so only right after a number in digits
_OPERATORS = {
    "+": r"[더터]\s*하\s*기|[플블]러스|\+",
    "-": rf"빼\s*기|{_LIKE_MINUS}|마이너스|[-−]",
    "*": r"곱\s*하\s*기|[×*]",
    "/": r"나누\s*기|[÷/]",
}
_OPERATOR = "|".join(f"(?:{words})" for words in _OPERATORS.values())
_NO = r"아니(?:야|요|다|지|에요)?|아냐"
_RESULT = r"은요?|는요?|분|이야|얼\s*마\s*(?:이?야|이?에요|예요|지|죠|니|인가요?)?|계산\s*(?:해|하)\s*(?:줘|주세요|봐|면)?|해\s*(?:줘|주세요|봐)|결과[는가]?|답은?|[?？]"
_FILLER = r"[\s.,!~…。，、！]+|아+|어+|음+|흠+|(?:그|저|자|참)(?![가-힣])|원|그리고|잠깐만?"
_TOKEN = re.compile(
    rf"(?P<no>{_NO})|(?P<operator>{_OPERATOR})|(?P<result>{_RESULT})|(?P<filler>{_FILLER})|(?P<digit>(?=[\d영공일이삼사오육륙칠팔구십백천만억조]))"
)
_GOES_ON = re.compile(rf"(?:{_FILLER})*(?:{_NO}|{_OPERATOR}|{_RESULT})")
_CALCULATOR = re.compile(r"\W*계[산상]\s*기\s*(?:를|을|에서|에다|에|로)?\s*(?:좀\s*)?")
_OPEN = re.compile(r"(?:열\s*[고어]|켜(?!\s*지)\s*고?|띄우고|띄워|틀고|틀어|실행\s*(?:하고|해))서?\s*(?:줘요?|주세요|주고|줄래|봐)?")

_DIGITS = {d: i for i, d in enumerate("영일이삼사오육칠팔구")} | {"공": 0, "륙": 6}
_TENS = {"십": 10, "백": 100, "천": 1000}
_MYRIADS = {"만": 10**4, "억": 10**8, "조": 10**12}
_NUMBER_PART = re.compile(r"\s*(\d[\d,]*(?:\s000)*(?:\.\d+)?|[영공일이삼사오육륙칠팔구십백천만억조])")

_HALF_HEARD = 3  # so many letters at the end may be the beginning of the next word ("더", "불러", "난눔")
_OPENS_S = 5.0  # Windows may take this long to show the calculator


@dataclass(frozen=True)
class Dictation:
    names_it: bool  # begins with the calculator
    opens: bool  # and wants it opened
    keys: str  # everything that was understood, "=" last if the result is asked for
    settled: str  # only as far as the last operator: the number after it may still be growing
    unfinished: bool  # waits for a number
    rest: str  # from the first word that is not arithmetic


def _number(text: str, at: int) -> tuple[str, int]:
    """The number at `at` as digits, and where it ends: "5만 3천", "천구백삼십이" and "1,932" are one, "1932 52" are two."""
    total, part, digit = Decimal(0), Decimal(0), None
    while m := _NUMBER_PART.match(text, at):
        piece = re.sub(r"[,\s]", "", m[1])  # "3 000" is how the recognition may write 3천
        if piece in _TENS:
            part += (1 if digit is None else digit) * _TENS[piece]
            digit = None
        elif piece in _MYRIADS:
            total += (part + (digit or 0) or 1) * _MYRIADS[piece]
            part, digit = Decimal(0), None
        elif digit is not None:
            break
        else:
            digit = Decimal(_DIGITS.get(piece, piece))
        at = m.end()
    return f"{(total + part + (digit or 0)).normalize():f}", at


def parse_dictation(text: str) -> Dictation:
    named = _CALCULATOR.match(text)
    at = named.end() if named else 0
    opened = _OPEN.match(text, at) if named else None
    if opened:
        at = opened.end()
    said: list[str] = []
    corrects = asks = False
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            break
        after_operator = bool(said) and said[-1] in _OPERATORS
        end = m.end()
        if m.lastgroup == "no":
            corrects = bool(said)
        elif m.lastgroup == "result":
            asks = len(said) >= 3 and not after_operator
        elif m.lastgroup == "operator":
            if re.fullmatch(_LIKE_MINUS, m[0]) and not re.search(r"\d\W*$", text[:at]):
                break
            sign = next(key for key, words in _OPERATORS.items() if re.fullmatch(words, m[0]))
            if corrects and len(said) >= 3 and not after_operator:
                said.pop()  # "더하기 52 아니 빼기 30" takes the 52 back as well
                after_operator = True
            if not said or (corrects and not after_operator):
                break  # nothing to go on from
            if after_operator:
                if sign == "-" and not corrects:
                    break  # maybe a negative number, which takes other keys
                said[-1] = sign
            else:
                said.append(sign)
            corrects = asks = False
        elif m.lastgroup == "digit":
            number, end = _number(text, at)
            if said and after_operator == corrects:
                break  # two numbers side by side, or "곱하기 아니 53": what is wrong there?
            if corrects:
                said[-1] = number
            else:
                said.append(number)
            corrects = asks = False
        at = end
    last = next((i for i in range(len(said), 0, -1) if said[i - 1] in _OPERATORS), 0)
    return Dictation(
        names_it=named is not None,
        opens=opened is not None or (named is not None and last > 0),
        keys="".join(said) + ("=" if asks else ""),
        settled="".join(said[:last]),
        unfinished=corrects or not said or said[-1] in _OPERATORS,
        rest=re.sub(r"\W+", "", text[at:]),
    )


class CalculatorDictation:
    def __init__(self, session: "SkydiveAppSession") -> None:
        self._session = session
        self.typed = ""  # what the calculator holds from us, "" = unknown
        self._sentence = 0.0
        self._opened = False  # once per sentence: one that stays in the background must not be opened again and again
        self._opened_at = -math.inf
        self._lock = asyncio.Lock()

    def goes_on(self, before: str, text: str) -> bool:
        """Whether `text` can only be the rest of the calculation `before`, however long the user has been thinking."""
        if not (self.typed or self._opened):
            return False
        said, both = parse_dictation(before), parse_dictation(f"{before} {text}")
        return (
            not said.rest
            and 2 * len(both.rest) <= len(re.sub(r"\W+", "", text))  # not "은행 열어줘", which also begins with "은"
            and (_GOES_ON.match(text) is not None or (said.unfinished and both.keys != said.keys))
        )

    async def follow(self, text: str, *, started_at: float, continues: bool, ended: bool) -> bool:
        """Do what `text` dictates so far. True: nothing in it is left for the model."""
        session, runtime = self._session, self._session.runtime
        if (
            not runtime.cfg.agent.early_action_on_partial
            or session.mode == "dry-run"
            or session._resolved_target() != "windows"
            or (runtime._state == "running" and not continues)  # another task has the screen
            or (session.crew.takes_requests and not (continues and session._voice_task_id))  # this goes to the task manager
        ):
            return False
        said = parse_dictation(text)
        if not said.settled and (not said.names_it or (not ended and len(said.rest) > _HALF_HEARD)):
            return False  # not arithmetic, at least not yet
        async with self._lock:
            if not continues and started_at != self._sentence:
                self._sentence, self._opened = started_at, False
                self.typed = ""  # the user may have used the calculator since
            in_front = session._wire_executor._local_executor().calculator_in_front
            if said.opens and not self._opened:
                command = ActionCommand(verb="open_app", args={"text": "Calculator"}, raw='open_app "Calculator"')
                if not in_front():
                    await self._stop_model()
                    if not runtime.just_opened(command, time.monotonic()) and not (await runtime.act_instantly(text, command)).ok:
                        return False
                    self._opened_at = time.monotonic()
                self._opened = True
                runtime.opened_already(command)  # also if it was open before: the same words must not open a second one
            if not in_front() and time.monotonic() - self._opened_at >= _OPENS_S:
                return not said.opens and not said.settled and not ended  # "계산기 1": in a moment that will be "열고"
            await self._stop_model()
            final = ended and not said.rest  # of "193202 52" the first number is just as doubtful as the second
            keys = said.keys if final else said.settled
            if keys and (keys != self.typed if final else not self.typed.startswith(keys)):
                while ended and not in_front():
                    if time.monotonic() - self._opened_at >= _OPENS_S:
                        return False
                    await asyncio.sleep(0.05)
                if in_front() and not await self._type(text, keys) and ended:
                    return False
                if ended and (said.rest or keys.endswith("=")):  # the model takes over, and must see what was typed
                    await asyncio.sleep(runtime.cfg.agent.post_action_settle_ms / 1000)
                    await runtime._capture_post_action_frame("after_dictation", fresh_after=time.time())
            return not ended or (final and not keys.endswith("="))  # it reads out a result, and does what is not arithmetic

    async def _type(self, text: str, keys: str) -> bool:
        had, clear = self.typed, False
        if had and keys.startswith(had):
            more = keys[len(had):]
        elif had[-1:] in _OPERATORS and keys.startswith(had[:-1]) and keys[len(had) - 1 : len(had)] in _OPERATORS:
            more = keys[len(had) - 1 :]  # the calculator replaces the operator before it
        else:
            more, clear = keys, True

        async def press(command: ActionCommand, _frame: object) -> ActionResult:
            try:  # from this process, which looks right before the keys whether the calculator is still in front
                await asyncio.to_thread(self._session._wire_executor._local_executor().type_in_calculator, more, clear=clear)
            except Exception as exc:
                return ActionResult(command=command, ok=False, error=str(exc))
            return ActionResult(command=command)

        self.typed = ""  # in case this is interrupted
        raw = ("press esc\n" if clear else "") + f'type "{more}"'
        ok = (await self._session.runtime.act_instantly(text, ActionCommand(verb="type", args={"text": more}, raw=raw), press)).ok
        if ok:
            self.typed = keys
        return ok

    async def _stop_model(self) -> None:
        if not self._session.runtime.is_idle:
            await self._session.runtime.stop_current(reason="superseded_by_new_input")
