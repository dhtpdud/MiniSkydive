"""Streaming line-by-line parser for computer-use commands (0..1000 normalized grid)."""
from __future__ import annotations

import json
import math
import re
import shlex
import sys

from PIL import ImageColor

from ..types import ActionCommand

_STRING_VERBS = {"say", "reply", "answer", "popup", "speak", "type", "open_app", "open_url", "done", "escalate", "plan", "background"}
_PREFIX_RE = re.compile(r"^(?:[-*•>]+\s*|\d+[.)]\s+|`+)")
_QUOTED_NAME_RE = re.compile(r"""^(["'])([^"']*)\1\s*[:：]\s*(["']?)(.*)\3$""")  # `"NAME": STEPS`, as models like to write a skill
# `#12`, `[#12] right`, `#12 button "NAME"` as the list has it, or `"NAME"`, and maybe a remark behind it: `# ...` or `(...)`
_CONTROL_RE = re.compile(
    r"""(?:\[?#(\d+)\]?(?:[\s,]+(?!left|right|middle)[a-z]+)?(?:[\s,]+(["']).*\2)?|(["'])((?:(?!\3).)+)\3)"""
    r"""(?:\s+(left|right|middle))?(?:\s+(?:#.*|\(.*\)))?""", re.IGNORECASE)
_DSML_INVOKE_RE = re.compile(r'^<[｜|]DSML[｜|]\s*invoke\s+name=["\']([A-Za-z_]+)["\']\s*>?\s*')
_DSML_CLOSE_RE = re.compile(r"</?[｜|]DSML[｜|][^>]*>")


_OVERLAY_ALIASES = {
    "draw": "pen", "ink_pen": "pen", "line": "pen", "polyline": "pen", "curve": "pen",
    "highlight": "marker", "ink_marker": "marker",
    "annotate": "label", "subtitle": "caption",
    "clear_ink": "clear", "clear_overlay": "clear", "clear_draw": "clear",
}
# Drawing tools, each with the command that carries it: a client that cannot draw the tool shows that plain stroke
INK_TOOLS = {
    "pencil": "pen", "charcoal": "pen", "crayon": "pen", "brush": "pen", "oil": "pen", "calligraphy": "pen",
    "neon": "pen", "highlighter": "marker", "watercolor": "marker", "airbrush": "marker",
}
INK_STYLE_KEYS = ("tool", "fill", "gradient", "opacity")
_ON_OFF = {"on": True, "true": True, "off": False, "false": False, "none": False, "transparent": False}
_NUMERIC_STYLE = {
    "size": (4, 10_000), "wrap": (10, 10_000), "spacing": (-200, 1000),
    "weight": (100, 900), "opacity": (0.05, 1), "rotate": (-360, 360),
}
_CHOICE_STYLE = {
    "align": {"left", "center", "right"},
    "anchor": {"nw", "n", "ne", "w", "center", "e", "sw", "s", "se"},
    "anim": {"none", "fade", "pop", "slide", "pulse", "shake"},
}
_FLAG_STYLE = {"italic", "underline", "strike"}
_COLOR_STYLE = {"gradient", "outline", "shadow", "glow"}
TEXT_STYLE_KEYS = ("font", *_NUMERIC_STYLE, *_CHOICE_STYLE, *sorted(_FLAG_STYLE), *sorted(_COLOR_STYLE), "bg_color")
_OVERLAY_OPTIONS = {
    "pen": {"color", "width", "ttl", *INK_STYLE_KEYS},
    "marker": {"color", "width", "ttl", *INK_STYLE_KEYS},
    "label": {"color", "bg", "ttl", *TEXT_STYLE_KEYS},
    "caption": {"ttl"},
    "clear": set(),
}
_FOREVER = {"forever", "infinite", "infinity", "inf", "permanent", "always"}  # travels as ttl=0
_INK_COLORS = {
    "coral", "amber", "sky", "mint", "violet", "white", "ink",
    "red", "crimson", "maroon", "yellow", "blue", "green", "lime", "purple",
    "pink", "magenta", "orange", "peach", "gold", "emerald", "rose",
    "cyan", "teal", "indigo", "navy", "brown", "chocolate", "tan", "beige", "cream",
    "gray", "grey", "silver", "black",
}


_MORE_COLOURS = {"amber": "#ffb547", "sky": "#38bdf8", "mint": "#34d399", "ink": "#162235", "peach": "#ffcba4", "emerald": "#10b981", "rose": "#f472b6",
                 "cream": "#fff5dc"}  # that are no names of CSS

# ` key=value` at the end of a line, where the value may be quoted (`font="Malgun Gothic"`).
_OPTION_TAIL_RE = re.compile(r"""(?:^|\s+)([A-Za-z_]+)=("[^"]*"|'[^']*'|[^\s"']+)$""")


# An unquoted font name with spaces, in the options after the text: `font=Malgun Gothic size=30`
_BARE_FONT_RE = re.compile(r"""\bfont=([^"'=\s][^"'=]*?)(?=(?:\s+[A-Za-z_]+=[^"']*)?$)""")
# Options written before the text: `size=40 "text"`
_LEADING_OPTIONS_RE = re.compile(r"""((?:[A-Za-z_]+=(?:"[^"]*"|'[^']*'|[^\s"']+)\s+)+)((["']).*\3)""", re.DOTALL)


def named_colour(name: str) -> list[int] | None:
    """Red, green and blue of a colour that CSS or the ink on the screen knows, None = it is none."""
    name = "".join(name.lower().split())
    try:
        return list(ImageColor.getrgb(_MORE_COLOURS.get(name, name))[:3])
    except ValueError:
        return None


def _ink_color(value: str) -> str | None:
    name = value.lower()
    if name in _INK_COLORS:
        return name
    if name in ImageColor.colormap:  # Other CSS names travel as hex, which every client can draw
        return "#%02x%02x%02x" % ImageColor.getrgb(name)
    return value if re.fullmatch(r"#[0-9a-fA-F]{6}", value) else None


def text_style(key: str, raw: object) -> object | None:
    """Validate one `label` styling option. None means unusable: the caller then skips the option,
    because a styling typo must not cost the user the text itself."""
    value = str(raw).strip()
    if key in _NUMERIC_STYLE:
        low, high = _NUMERIC_STYLE[key]
        if key == "weight":
            value = {"normal": "400", "bold": "700"}.get(value.lower(), value)
        try:
            number = float(re.sub(r"(?:px|pt|deg|°)$", "", value))
        except ValueError:
            return None
        return max(low, min(high, number)) if math.isfinite(number) else None
    if key in _CHOICE_STYLE:
        return value.lower() if value.lower() in _CHOICE_STYLE[key] else None
    if key in _FLAG_STYLE:
        return _ON_OFF.get(value.lower())
    if key == "font":
        return value[:64] or None
    color = _ink_color(value)
    return _ON_OFF.get(value.lower()) if color is None and key in ("outline", "shadow", "glow") else color


MAX_HOLD_MS = 3000  # Nothing on the screen is looked at meanwhile, and only the app's Stop button ends a hold early


def hold_ms(args: dict) -> int:
    """How long `press KEY MS` keeps the keys down. 0 = only a tap."""
    try:
        return max(0, min(MAX_HOLD_MS, int(args.get("ms") or 0)))
    except (TypeError, ValueError, OverflowError):
        return 0


def _parse_rhythm(text: str, line: str) -> ActionCommand:
    """`rhythm FROM_Y LINE_Y KEY=X ... [skip=COLOUR] [offset=MS]` or `rhythm osu "TITLE [DIFFICULTY]" [offset=MS]`"""
    words = text.split()
    if words[0].lower() == "osu":
        late = re.search(r"\s+offset=(\S+)$", text)
        name = text[: late.start() if late else None].strip()[3:].strip(" \"'")
        if not name:
            raise ValueError("rhythm osu needs the name of the map")
        return ActionCommand(verb="rhythm", args={"map": name, "offset": _offset(late[1]) if late else 0}, raw=line)
    offset, lanes, skip = 0, [], {}
    for word in re.sub(r"(\bskip=[a-z]+) +(?=[a-z]+( |$))", r"\1", " ".join(words[2:]), flags=re.IGNORECASE).split():  # skip=light blue
        key, _, value = word.rpartition("=")
        if key.lower() == "offset":
            offset = _offset(value)
        elif key.lower() == "skip":
            skip = {"skip": named_colour(value) or value}  # who plays is told that there is no such colour
        else:
            lanes.append([key.lower(), _clamp(value)])
    if not lanes or not all(key for key, _ in lanes):
        raise ValueError("rhythm needs KEY=X for every lane")
    return ActionCommand(verb="rhythm", args={"from": _clamp(words[0]), "line": _clamp(words[1]), "lanes": lanes, "offset": offset, **skip}, raw=line)


_CUES = r"""cues((?:\s+[^\s="]+="[^"]*")+)(?:\s+(\d+(?:\.\d+)?)[\s,]+(\d+(?:\.\d+)?))?"""


def _parse_cues(text: str, line: str) -> ActionCommand | None:
    """`cues KEY="what happens" ... [X Y]`. `ask=` at the end comes from the app itself: where the player may ask what it sees"""
    m = re.fullmatch(_CUES + r"(?:\s+ask=(\d+:\w+))?", text, re.IGNORECASE)
    if not m:
        return None
    cues = [[key.lower(), what.strip()] for key, what in re.findall(r'([^\s="]+)="([^"]*)"', m[1])]
    return ActionCommand(verb="rhythm", args={
        "cues": cues, **({"x": _clamp(m[2]), "y": _clamp(m[3])} if m[2] else {}), **({"ask": m[4]} if m[4] else {})}, raw=line)


def _offset(raw: str) -> int:
    return max(-500, min(500, int(float(raw))))


def _clamp(raw: str) -> int:
    cleaned = raw.strip().strip("(),[]")
    return max(0, min(10_000, int(round(float(cleaned)))))


def _parse_xy(raw_x: str, raw_y: str) -> tuple[int, int]:
    sx = raw_x.strip().strip("(),[]")
    sy = raw_y.strip().strip("(),[]")
    fx, fy = float(sx), float(sy)
    # Handle 0..1 fractional coordinates if a model emits decimals like `0.52 0.38`
    if "." in sx and "." in sy and 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
        fx *= 1000.0
        fy *= 1000.0
    return max(0, min(10_000, int(round(fx)))), max(0, min(10_000, int(round(fy))))


def _clean_line(raw: str) -> str:
    s = raw.strip()
    if "<｜DSML｜" in s or "<|DSML|" in s:
        s = _DSML_INVOKE_RE.sub(r"\1 ", s)
        s = _DSML_CLOSE_RE.sub("", s).strip()
    for a, b in (("“", '"'), ("”", '"'), ("„", '"'), ("‘", "'"), ("’", "'")):
        s = s.replace(a, b)
    s = _PREFIX_RE.sub("", s).strip()
    while s.endswith("`"):
        s = s[:-1].strip()
    return s


def _unquote(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        inner = t[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\'", "'")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\\\", "\\")
        )
    return t


def _strip_inline_comment(body: str) -> str:
    """Strip trailing `# ...` comments outside quoted strings (preserving `#RRGGBB` hex colors)."""
    in_quote: str | None = None
    for idx, ch in enumerate(body):
        if in_quote:
            if ch == in_quote and (idx == 0 or body[idx - 1] != "\\"):
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#" and (idx == 0 or body[idx - 1].isspace()):
            return body[:idx].rstrip()
    return body


def _parse_overlay_options(body: str, allowed: set[str]) -> tuple[str, dict] | None:
    """Peel trailing key=value overlay options from the right (stops at the text's closing quote)."""
    body = _strip_inline_comment(body)
    args: dict = {}
    while m := _OPTION_TAIL_RE.search(body):
        key, value, rest = m[1].lower(), m[2].strip("\"'"), body[:m.start()]
        if key not in allowed:
            if re.search(r"""["'](?:\s|$)""", rest):
                body = rest  # An option we do not know, after quoted text: never show it as text
                continue
            break
        if not rest or (key in args and key not in TEXT_STYLE_KEYS):
            return None
        body = rest
        if key in TEXT_STYLE_KEYS:
            if (style := text_style(key, value)) is not None:
                args.setdefault(key, style)
        elif key == "color":
            if (color := _ink_color(value)) is not None:
                args[key] = color
            elif "font" not in allowed:  # Text is worth showing without its color, a stroke is not
                return None
        elif key == "width":
            raw_w = value.lower().removesuffix("px")
            width = float(raw_w)
            if not math.isfinite(width) or width <= 0:
                return None
            args[key] = width
        elif key == "ttl":
            raw_t = value.lower().removesuffix("ms")
            ttl = 0 if raw_t in _FOREVER else int(round(float(raw_t)))
            if ttl < 0:
                return None
            args[key] = ttl
        elif key == "tool":
            if value.lower() in INK_TOOLS:
                args[key] = value.lower()
        elif key == "fill":
            if (color := _ink_color(value)) is not None:
                args[key] = color
        elif key == "bg":
            if (color := _ink_color(value)) is not None:
                args["bg_color"] = color
            elif value.lower() not in _ON_OFF:
                return None
            args[key] = _ON_OFF.get(value.lower(), True)
    if "fill" in args:
        args.setdefault("color", args["fill"])
    return body, args


def _sample_overlay_shape(verb: str, body: str, line: str) -> ActionCommand | None:
    """If a model emits `circle`/`ellipse` WITH overlay options (`color=`/`width=`/`ttl=`/`tool=`...),
    convert it into a smooth closed `pen`/`marker` overlay polyline so it renders on the
    transparent GPU canvas instead of dragging the OS mouse or getting dropped."""
    parsed = _parse_overlay_options(body, _OVERLAY_OPTIONS["pen"])
    if parsed is None:
        return None
    coord_body, opts = parsed
    if not opts:
        return None
    raw_tokens = [p for tok in coord_body.split() for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
    nums: list[str] = []
    for tok in raw_tokens:
        t = tok.strip().strip("()[]")
        if "=" in t:
            k, v = t.split("=", 1)
            if k.lower() in ("cx", "cy", "x", "y", "r", "rx", "ry", "angle", "deg", "segments", "segs"):
                t = v.strip().strip("()[]")
        if t:
            nums.append(t)
    if verb == "circle" and len(nums) >= 3:
        cx, cy = _parse_xy(nums[0], nums[1])
        r = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
        segs = max(12, min(48, int(round(float(nums[3].strip("()[]")))))) if len(nums) >= 4 else 24
        pts = [
            [int(round(cx + r * math.cos(2.0 * math.pi * i / segs))), int(round(cy + r * math.sin(2.0 * math.pi * i / segs)))]
            for i in range(segs + 1)
        ]
    elif verb == "ellipse" and len(nums) >= 4:
        cx, cy = _parse_xy(nums[0], nums[1])
        rx = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
        ry = max(2, min(2000, int(round(float(nums[3].strip("()[]"))))))
        angle = float(nums[4].strip("()[]")) if len(nums) >= 5 else 0.0
        segs = max(12, min(48, int(round(float(nums[5].strip("()[]")))))) if len(nums) >= 6 else 24
        rad = math.radians(angle)
        ca, sa = math.cos(rad), math.sin(rad)
        pts = []
        for i in range(segs + 1):
            theta = 2.0 * math.pi * i / segs
            lx, ly = rx * math.cos(theta), ry * math.sin(theta)
            pts.append([int(round(cx + lx * ca - ly * sa)), int(round(cy + lx * sa + ly * ca))])
    else:
        return None
    # Always render styled `circle`/`ellipse` on the opaque `pen` layer so they preserve exact
    # stroke draw order with `pen` lines (instead of getting demoted behind `pen` as translucent marker wash).
    opts["points"] = pts
    return ActionCommand(verb="pen", args=opts, raw=line)


def _parse_overlay(verb: str, body: str, line: str, tool: str | None = None) -> ActionCommand | None:
    if verb == "clear":
        return ActionCommand(verb=verb, args={}, raw=line) if not body else None

    # Peel options from the right. Stop at the closing quote so even literal
    # "ttl=500" inside a subtitle survives, along with spaces and contractions.
    if verb == "label":
        body = _BARE_FONT_RE.sub(r'font="\1"', _strip_inline_comment(body))
    parsed = _parse_overlay_options(body, _OVERLAY_OPTIONS[verb])
    if parsed is None:
        return None
    body, args = parsed

    if verb in ("pen", "marker"):
        # Tolerate SVG path letters (`M 610 420 L 590 445`, `L590`), arrows (`->`), and tuple brackets
        cleaned_body = re.sub(r"->|→", " ", body)
        raw_tokens = [tok for tok in re.split(r"[\s,;，]+", cleaned_body) if tok]
        nums: list[str] = []
        for tok in raw_tokens:
            t = tok.strip("()[]")
            if not t or re.fullmatch(r"[MLQCSZHVmlqcszhv]", t):
                continue
            if re.fullmatch(r"[MLQCSmlqcs][+-]?\d+(?:\.\d+)?", t):
                t = t[1:]
            nums.append(t)
        if len(nums) < 4 or len(nums) % 2:
            return None
        args["points"] = [list(_parse_xy(x, y)) for x, y in zip(nums[::2], nums[1::2])]
        if tool:
            args.setdefault("tool", tool)
        verb = INK_TOOLS.get(args.get("tool"), verb)
    else:
        if verb == "label":
            x, y, body = re.split(r"[\s,;，]+", body, maxsplit=2)
            args["x"], args["y"] = _parse_xy(x, y)
            if m := _LEADING_OPTIONS_RE.fullmatch(body):
                body = m[2]
                leading = _parse_overlay_options(f"{x} {m[1].strip()}", _OVERLAY_OPTIONS[verb])
                args = {**(leading[1] if leading else {}), **args}
            args.setdefault("bg", True)
        text = _unquote(body)
        if not text.strip():
            return None
        args["text"] = text
    return ActionCommand(verb=verb, args=args, raw=line)


def names_control(cmd: ActionCommand) -> bool:
    """Whether it says by number or name what to click, not where. Only the runtime of a task on Windows can find that."""
    return cmd.verb in ("click", "double_click", "right_click") and not {"x", "y"} <= cmd.args.keys()


def _parse_standing(verb: str, rest: str, line: str) -> ActionCommand | None:
    """`every MS COMMAND`, `when "WORDS" COMMAND`, `habit X1 Y1 X2 Y2`, or `off` instead. "When it is done, ..." is a sentence."""
    if _strip_inline_comment(rest).strip().lower() == "off":
        return ActionCommand(verb=verb, args={"do": "off"}, raw=line)
    if verb == "every":
        rest = re.sub(r"^(\d+)\s*s\b", r"\g<1>000", rest)  # `every 2s`
    if verb == "habit":
        m = re.fullmatch(r"(\d+)[\s,]+(\d+)[\s,]+(\d+)[\s,]+(\d+)", _strip_inline_comment(rest).strip())
        return ActionCommand(verb=verb, args={k: int(n) for k, n in zip(("x1", "y1", "x2", "y2"), m.groups())}, raw=line) if m else None
    if not (m := re.fullmatch(r"(\d+)\s*(?:ms)?\s*[:,]?\s+(.+)" if verb == "every" else r"""["'](.+?)["']\s*[:,]?\s+(.+)""", rest, re.IGNORECASE)):
        return None
    given = {"ms": max(100, int(m[1]))} if verb == "every" else {"words": m[1]}
    return ActionCommand(verb=verb, args={**given, "do": m[2].strip()}, raw=line)


def parse_action_line(raw_line: str) -> ActionCommand | None:
    line = _clean_line(raw_line)
    if not line or line.startswith("#") or line.startswith("```"):
        return None
    if line.startswith("{") and line.endswith("}"):
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and isinstance(obj.get("verb"), str):
                verb = obj["verb"].strip().lower()
                args = {k: v for k, v in obj.items() if k != "verb"}
                if verb in INK_TOOLS:
                    args.setdefault("tool", verb)
                    verb = INK_TOOLS[verb]
                if str(args.get("ttl")).lower() in _FOREVER:
                    args["ttl"] = 0
                if verb in ("label", "pen", "marker"):
                    styles = {k: text_style(k, args.pop(k)) for k in TEXT_STYLE_KEYS if k in args}
                    args.update({k: v for k, v in styles.items() if v is not None})
                return ActionCommand(verb=verb, args=args, raw=line)
        except json.JSONDecodeError:
            pass

    # Handle string-argument verbs BEFORE shlex.split so contractions (It's) or unclosed quotes never drop replies!
    parts = line.split(None, 1)
    first_verb = parts[0].lower()
    tool = first_verb if first_verb in INK_TOOLS else None
    overlay_verb = INK_TOOLS.get(first_verb) or _OVERLAY_ALIASES.get(first_verb, first_verb)
    if overlay_verb in _OVERLAY_OPTIONS:
        try:
            return _parse_overlay(overlay_verb, parts[1] if len(parts) == 2 else "", line, tool)
        except (ValueError, OverflowError):
            return None
    if first_verb == "rhythm":  # Not through shlex: a lane's key may be a quote or a semicolon
        try:
            return _parse_rhythm(parts[1] if len(parts) == 2 else "", line)
        except (ValueError, IndexError, OverflowError):
            return None
    if first_verb in ("track", "bridge"):  # Alone in its line: "Track the cup" is a sentence. They play by themselves, as `rhythm` does
        return None if _strip_inline_comment(parts[1] if len(parts) == 2 else "") else ActionCommand(verb="rhythm", args={first_verb: True}, raw=line)
    if first_verb in ("every", "when", "habit") and len(parts) == 2:
        return _parse_standing(first_verb, parts[1], line)
    if first_verb == "tune":  # `tune KEY` or `tune KEY X Y`, nothing else: "Tune the guitar" is a sentence
        m = re.fullmatch(r"(\S+)(?:\s+(\d+(?:\.\d+)?)[\s,]+(\d+(?:\.\d+)?))?", _strip_inline_comment(parts[1] if len(parts) == 2 else ""))
        where = {"x": _clamp(m[2]), "y": _clamp(m[3])} if m and m[2] else {}
        return ActionCommand(verb="rhythm", args={"tune": m[1].lower(), **where}, raw=line) if m else None
    if first_verb == "cues":
        return _parse_cues(_strip_inline_comment(line), line)
    if first_verb in ("circle", "ellipse") and len(parts) == 2 and "=" in parts[1]:
        try:
            if (sampled := _sample_overlay_shape(first_verb, parts[1], line)) is not None:
                return sampled
        except (ValueError, OverflowError):
            return None
    if first_verb == "remember" and len(parts) == 2:  # `remember "text"`, `remember skill "text"`, or `remember M3 "text"` to replace M3
        m = re.fullmatch(r"(?:(skill|[MS]\d+)\s+)?(.*)", parts[1], re.IGNORECASE)
        note_id, text = (m[1] or "").upper(), m[2]
        if note_id.startswith("S"):
            text = _QUOTED_NAME_RE.sub(r"\2: \4", text)
        return ActionCommand(verb="remember", args={"id": "S" if note_id == "SKILL" else note_id, "text": _unquote(text)}, raw=line)
    if first_verb == "quick_open" and len(parts) == 2:  # `quick_open "name, other name" X Y`, or "App Name" or "https://..." instead of X Y
        if not (m := re.fullmatch(r"""(["'])(.+?)\1\s+(?:([\d.]+)[\s,]+([\d.]+)|(["']?)(.+?)\5)""", parts[1])):
            return None
        names = [name.strip() for name in m[2].split(",") if name.strip()]
        where = {"text": m[6]} if m[6] else {"x": round(float(m[3])), "y": round(float(m[4]))}
        return ActionCommand(verb="quick_open", args={"names": names, **where}, raw=line)
    if first_verb in ("click", "double_click", "right_click") and len(parts) == 2:
        if m := _CONTROL_RE.fullmatch(parts[1]):
            args = {"control": m[1]} if m[1] else {"name": m[4]}
            if first_verb == "click" and m[5]:
                args["button"] = m[5].lower()
            return ActionCommand(verb=first_verb, args=args, raw=line)
        if re.match(r"\[?#\d|\d+$", parts[1]) and "DSML" not in raw_line:
            return ActionCommand(verb=first_verb, args={}, raw=line)  # it fails, or the lines after it would type and press somewhere else
    if first_verb in ("forget", "open_skill") and len(parts) == 2:
        return ActionCommand(verb=first_verb, args={"id": _unquote(parts[1]).upper()}, raw=line)
    if first_verb == "schedule" and len(parts) == 2:  # `schedule "WHEN" "WHAT"`
        m = re.fullmatch(r"""(["'])(.*?)\1\s+(.+)""", parts[1])
        # A remark comes only behind the closing quote: "Slack #general" belongs to WHAT
        what = re.sub(r"""^((["']).*\2)\s+#(?:(?!\2).)*$""", r"\1", m[3]) if m else ""
        return ActionCommand(verb="schedule", args={"when": m[2], "text": _unquote(what)} if m else {}, raw=line)
    if first_verb == "unschedule" and len(parts) == 2:
        return ActionCommand(verb="unschedule", args={"id": _unquote(_strip_inline_comment(parts[1]) or parts[1]).upper()}, raw=line)
    if first_verb == "find_old" and len(parts) == 2:
        return ActionCommand(verb="find_old", args={"text": _unquote(parts[1])}, raw=line)
    if first_verb == "move_old" and len(parts) == 2:
        return ActionCommand(verb="move_old", args={"ids": re.findall(r"M\d+", parts[1].upper())}, raw=line)
    if first_verb == "confirm":  # Only with quotes: "Confirm the order" is a sentence
        text = _unquote(parts[1]) if len(parts) == 2 and parts[1][0] in "\"'" else ""
        return ActionCommand(verb="confirm", args={"text": text}, raw=line) if text.strip() else None
    if first_verb in _STRING_VERBS and len(parts) == 2:
        text = _unquote(parts[1])
        if text:
            if first_verb in ("say", "reply", "answer", "popup", "speak"):
                norm_verb = "say"
            elif first_verb in ("escalate", "plan"):
                norm_verb = "escalate"
            else:
                norm_verb = first_verb
            return ActionCommand(verb=norm_verb, args={"text": text}, raw=line)
        return None

    try:
        tokens = shlex.split(line)
    except ValueError:  # an apostrophe in a remark behind it
        if first_verb not in ("wait", "follow"):
            return None
        tokens = line.split()
    if not tokens:
        return None
    verb, rest = tokens[0].lower(), tokens[1:]
    try:
        if verb in ("move", "click", "double_click", "right_click") and len(rest) >= 2:
            x, y = _parse_xy(rest[0], rest[1])
            args = {"x": x, "y": y}
            if verb == "click" and len(rest) >= 3 and rest[2].lower() in ("left", "right", "middle"):  # not a comment
                args["button"] = rest[2].lower()
            return ActionCommand(verb=verb, args=args, raw=line)
        if verb == "drag" and len(rest) >= 4:
            x1, y1 = _parse_xy(rest[0], rest[1])
            x2, y2 = _parse_xy(rest[2], rest[3])
            held = {"ms": int(ms[1])} if len(rest) > 4 and (ms := re.fullmatch(r"(\d{1,6})(?:ms)?", rest[4].lower())) else {}
            return ActionCommand(
                verb="drag",
                args={"x1": x1, "y1": y1, "x2": x2, "y2": y2} | held,
                raw=line,
            )
        if verb in ("stroke", "polyline", "path", "draw_path") and len(rest) >= 2:
            # Support `stroke x1 y1 x2 y2 ...` AND `stroke (x1,y1) (x2,y2) ...`
            nums: list[str] = []
            for tok in rest:
                for piece in re.split(r"[,;]+", tok):
                    p = piece.strip().strip("()[]")
                    if p:
                        nums.append(p)
            if len(nums) >= 4:
                pts: list[list[int]] = []
                for i in range(0, len(nums) - 1, 2):
                    px, py = _parse_xy(nums[i], nums[i + 1])
                    pts.append([px, py])
                if len(pts) >= 2:
                    return ActionCommand(verb="stroke", args={"points": pts}, raw=line)
        if verb == "circle" and len(rest) >= 1:
            nums = [p for tok in rest for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
            if len(nums) >= 3:
                cx, cy = _parse_xy(nums[0], nums[1])
                r = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
                segs = max(12, min(72, int(round(float(nums[3].strip("()[]")))))) if len(nums) >= 4 else 36
                return ActionCommand(verb="circle", args={"cx": cx, "cy": cy, "r": r, "segments": segs}, raw=line)
        if verb == "ellipse" and len(rest) >= 1:
            nums = [p for tok in rest for p in re.split(r"[,;]+", tok) if p.strip().strip("()[]")]
            if len(nums) >= 4:
                cx, cy = _parse_xy(nums[0], nums[1])
                rx = max(2, min(2000, int(round(float(nums[2].strip("()[]"))))))
                ry = max(2, min(2000, int(round(float(nums[3].strip("()[]"))))))
                angle = float(nums[4].strip("()[]")) if len(nums) >= 5 else 0.0
                segs = max(12, min(72, int(round(float(nums[5].strip("()[]")))))) if len(nums) >= 6 else 36
                return ActionCommand(
                    verb="ellipse",
                    args={"cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle": angle, "segments": segs},
                    raw=line,
                )
        if verb == "follow" and [word.lower() for word in rest[:1]] == ["off"]:
            return ActionCommand(verb=verb, args={}, raw=line)
        if verb in ("mouse_down", "mouse_up", "follow") and len(rest) >= 2:
            x, y = _parse_xy(rest[0], rest[1])
            return ActionCommand(verb=verb, args={"x": x, "y": y}, raw=line)
        if verb == "scroll" and len(rest) >= 4:
            x, y = _parse_xy(rest[0], rest[1])
            return ActionCommand(
                verb="scroll",
                args={
                    "x": x,
                    "y": y,
                    "dx": int(round(float(rest[2].strip("(),[]")))),
                    "dy": int(round(float(rest[3].strip("(),[]")))),
                },
                raw=line,
            )
        if verb in ("press", "hotkey") and len(rest) >= 1:
            args = {"keys": [k.strip().lower() for k in rest[0].split("+") if k.strip()]}
            if len(rest) >= 2 and (m := re.fullmatch(r"(\d{1,6})(?:ms)?", rest[1].lower())):
                args["ms"] = int(m[1])
            return ActionCommand(verb=verb, args=args, raw=line)
        if verb == "wait" and rest and rest[0].lower() == "rest":
            return ActionCommand(verb="wait", args={"rest": True}, raw=line)
        if verb == "monitor" and len(rest) == 1:
            return ActionCommand(verb="monitor", args={"number": int(rest[0])}, raw=line)
        if verb == "wait" and len(rest) >= 1:
            ms = max(0, int(round(float(rest[0]))))
            args = {"ms": min(10_000, ms)}
            if m := re.fullmatch(r"[(\[]?([\d.]+)[\s,]+([\d.]+)[\s,)\]]*(.*)", " ".join(rest[1:])):
                args["x"], args["y"] = _parse_xy(m[1], m[2])
                args["ms"] = min(60_000, ms)  # nothing is missed meanwhile, as it ends by itself
                if name := re.sub(r"(?:^|\s)#(?![0-9a-fA-F]{3,8}\b).*", "", m[3]).strip():
                    args["colour"] = named_colour(name) or name  # who waits is told that there is no such colour
            return ActionCommand(verb="wait", args=args, raw=line)
        if verb in ("noop", "standby", "hand_over"):
            return ActionCommand(verb=verb, args={}, raw=line)
        if verb in ("escalate", "plan"):
            return ActionCommand(verb="escalate", args={"text": " ".join(rest).strip() or "hand off to slow planner"}, raw=line)
    except (ValueError, TypeError):
        return None
    return None


_QUOTING_VERBS = {"remember", "schedule", "caption", "label", "confirm"}  # those may have something before or after the text
_QUOTE_RE = re.compile(r'(?<!\\)"')
_TEXT_BEGINS_RE = re.compile(r'(?:(?:skill|[MS]\d+|[-\d.,()]+|\w+=\S+)\s+)*"', re.IGNORECASE)

_DSML_BLOCK_INVOKE_RE = re.compile(
    r'<[｜|]DSML[｜|]\s*invoke\s+name=["\']([A-Za-z_]+)["\']\s*>(.*?)</[｜|]DSML[｜|]\s*invoke\s*>',
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<[｜|]DSML[｜|]\s*parameter\s+name=["\']([A-Za-z_]\w*)["\'][^>]*>(.*?)</[｜|]DSML[｜|]\s*parameter\s*>',
    re.DOTALL,
)


# `parse_action_line` is lenient: "Press Enter to submit" and "Type your answer in the box" are commands to it
_NOTHING_ELSE_RE = re.compile(
    r"(?:every|when|follow)\s+off|wait\s+\d+(?:\s+[\d.]+){2}\s+#?\w+"
    r"|(?:press|hotkey)\s+\S+(?:\s+\d+(?:ms)?)?|tune\s+\S+(?:\s+[\d.]+\s+[\d.]+)?|" + _CUES
    + r"""|[a-z_]+(?:\s+(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[-\d.,()]+(?:ms)?|left|right|middle|skill|[MSRT]\d+|#\d+(?:\s+[a-z]+(?=\s+["']))?|\w+=\S+))*""",
    re.IGNORECASE,
)
_ORDERED_RE = re.compile(r"""^(?:(?:every\s+\d+(?:ms)?|when\s+"[^"]+")\s+){1,2}(?=[a-z_]+\s+\S)""", re.IGNORECASE)


def command_lines(text: str) -> list[ActionCommand]:
    """The commands in `text`, if it is nothing else but them."""
    lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("```")]
    commands = [parse_action_line(line) if _NOTHING_ELSE_RE.fullmatch(_ORDERED_RE.sub("", _clean_line(line))) else None for line in lines]
    return [] if None in commands else commands  # type: ignore[return-value]


def parse_agents_directive(plan: str) -> list[str] | None:
    """The jobs of a planner's `run_agents`, one per line; [] for `stop_agents`. None = neither."""
    m = re.match(r"\s*`*(run_agents|stop_agents)\b[`:]*(.*)", plan or "", re.IGNORECASE | re.DOTALL)
    if m is None:
        return None
    if m[1].lower() == "stop_agents":
        return []
    lines = (re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip() for line in m[2].splitlines())
    return [line for line in lines if line] or None


def is_resting(cmd: ActionCommand) -> bool:
    """`done "resting"`: the prompts ask for these words when the user told the assistant to stop or rest."""
    return cmd.verb == "done" and str(cmd.args.get("text", "")).strip().lower().startswith("resting")


def _dsml_block_to_line(verb: str, inner: str) -> str | None:
    params = {k.strip().lower(): v.strip() for k, v in _DSML_PARAM_RE.findall(inner)}
    v = verb.strip().lower()
    if v in ("click", "double_click", "right_click", "move") and "x" in params and "y" in params:
        return f"{v} {params['x']} {params['y']}"
    if v in ("click", "double_click", "right_click") and (named := {k: p for k, p in params.items() if k not in ("x", "y", "button")}):
        key = next((k for k in ("control", "id", "number", "name", "text") if k in named), next(iter(named)))
        what = " ".join(named[key].split()).replace('"', "'")
        numbered = re.fullmatch(r"#\d+", what) or key not in ("name", "text") and re.match(r"#?\d", what)
        return f"{v} " + (f"#{what.lstrip('#')}" if numbered else f'"{what}"') + f" {params.get('button', '')}"
    if v in ("drag", "habit") and all(k in params for k in ("x1", "y1", "x2", "y2")):
        return f"{v} {params['x1']} {params['y1']} {params['x2']} {params['y2']}"
    if v == "scroll" and "x" in params and "y" in params:
        return f"scroll {params['x']} {params['y']} {params.get('dx', '0')} {params.get('dy', '0')}"
    if v in ("type", "say", "open_app", "open_url", "done", "escalate", "remember", "forget", "unschedule", "open_skill", "find_old", "move_old", "background", "confirm"):
        val = params.get("text") or params.get("url") or params.get("app") or params.get("message") or next(iter(params.values()), "")
        if val:
            return f"{v} {json.dumps(val, ensure_ascii=False)}"
    if v == "quick_open" and "name" in params:
        what = f"{params['x']} {params['y']}" if "x" in params and "y" in params else json.dumps(params.get("text", ""), ensure_ascii=False)
        return f'quick_open "{params["name"]}" {what}'
    if v == "schedule" and len(params) == 2:
        when = params.get("when") or next(iter(params.values()))
        return f'schedule "{when}" ' + json.dumps(next((text for text in params.values() if text != when), ""), ensure_ascii=False)
    if v in ("press", "hotkey"):
        val = params.get("keys") or params.get("key") or next(iter(params.values()), "")
        if val:
            return f"{v} {val} {params.get('ms', '')}"
    if v == "wait":
        val = params.get("ms") or params.get("duration") or next(iter(params.values()), "300")
        return f"wait {val}" + (f" {params['x']} {params['y']} {params.get('colour') or params.get('color') or ''}" if {"x", "y"} <= params.keys() else "")
    if v == "follow":
        return f"follow {params['x']} {params['y']}" if {"x", "y"} <= params.keys() else f"follow {' '.join(params.values())}"
    if v == "habit" and params:
        return f"habit {' '.join(params.values())}"
    if v in ("when", "every") and params:
        do = params.get("command") or params.get("do") or [*params.values()][-1]
        first = next((p for p in params.values() if p != do), "")
        return f"{v} off" if do == "off" else f'when "{first}" {do}' if v == "when" else f"every {first} {do}"
    if v == "monitor" and params:
        return f"monitor {next(iter(params.values()))}"
    if v in ("clear", "standby", "hand_over", "track", "bridge"):
        return v
    if v == "tune" and (key := params.get("key") or params.get("keys")):
        return f"tune {key} {params.get('x', '')} {params.get('y', '')}"
    return None


def _odd_quotes(text: str) -> bool:
    return len(_QUOTE_RE.findall(text)) % 2 == 1


def _left_open(line: str) -> bool:
    """Whether the quoted text of a command goes on in the next line, as models write a long report."""
    verb, _, body = _clean_line(line).partition(" ")
    body = body.strip()
    if verb.lower() not in _STRING_VERBS | _QUOTING_VERBS or not _TEXT_BEGINS_RE.match(body) or not _odd_quotes(body):
        return False
    return body == '"' or not body.endswith('"') or body.endswith('\\"')  # `say "a 5" pipe"` is whole


class LineActionParser:
    def __init__(self) -> None:
        self._buf = ""
        self._dsml_buf = ""
        self._text: list[str] = []  # the lines so far of a command whose quoted text is still open

    def _consume_line(self, line: str) -> list[ActionCommand]:
        if self._text:
            if command_lines(line):  # its quote was forgotten
                return [*self._close_text(), *self._consume_line(line)]
            self._text.append(line.rstrip())
            whole = _clean_line("\n".join(self._text))
            ends = whole.endswith('"') or whole.partition(" ")[0].lower() in _QUOTING_VERBS
            return self._close_text() if ends and not _odd_quotes(whole) else []
        if not self._dsml_buf and _left_open(line):
            self._text.append(line.rstrip())
            return []
        s = line.strip()
        if not s:
            return []
        if self._dsml_buf or ("DSML" in s and "<" in s and "invoke" in s and not parse_action_line(s)):
            self._dsml_buf += line + "\n"
            out: list[ActionCommand] = []
            while True:
                m = _DSML_BLOCK_INVOKE_RE.search(self._dsml_buf)
                if not m:
                    break
                synthesized = _dsml_block_to_line(m.group(1), m.group(2))
                if synthesized and (cmd := parse_action_line(synthesized)) is not None:
                    out.append(cmd)
                self._dsml_buf = self._dsml_buf[m.end() :]
            if "calls>" in s and "</" in s:
                self._dsml_buf = ""
            return out
        cmd = parse_action_line(line)
        return [cmd] if cmd is not None else []

    def _close_text(self) -> list[ActionCommand]:
        line, self._text = "\\n".join(self._text), []
        cmd = parse_action_line(line + '"' * _odd_quotes(_clean_line(line)))
        return [cmd] if cmd is not None else []

    def feed(self, chunk: str) -> list[ActionCommand]:
        self._buf += chunk
        out: list[ActionCommand] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            out.extend(self._consume_line(line))
        return out

    def open_lines(self) -> int:
        """How many lines at the end are of a command that is not whole yet. The last one always counts: its line break is missing."""
        return 1 + len(self._text) + self._dsml_buf.lstrip().count("\n")

    def flush(self) -> list[ActionCommand]:
        out: list[ActionCommand] = []
        if self._buf.strip():
            out.extend(self._consume_line(self._buf))
            self._buf = ""
        if self._text:
            out.extend(self._close_text())
        if self._dsml_buf.strip():
            for m in _DSML_BLOCK_INVOKE_RE.finditer(self._dsml_buf):
                synthesized = _dsml_block_to_line(m.group(1), m.group(2))
                if synthesized and (cmd := parse_action_line(synthesized)) is not None:
                    out.append(cmd)
            self._dsml_buf = ""
        return out


_INSTANT_CLEAR_RE = re.compile(
    r"(?:请?(?:帮我)?(?:(?:清除|清空|清屏|擦掉|清掉|删掉)(?:一下)?(?:这朵花|这幅画|屏幕上的画|画笔|涂鸦|字幕|标注|画)|擦掉画)(?:一下)?"
    r"|(?:please\s+)?clear\s+(?:the\s+)?(?:ink|drawing|overlay|captions|flower))[\s。.!！]*",
    re.IGNORECASE,
)
_DESTRUCTIVE_PARTIAL_RE = re.compile(
    r"(?:删|清空|卸载|发送|发出|提交|付款|支付|关闭|退出|重启|关机|"
    r"\b(?:delete|remove|rm|send|submit|pay|purchase|close|quit|exit|kill|shutdown)\b|"
    r"삭제|지우|지워|닫|종료|끄|꺼|보내|전송|제출|결제|구매|송금)",
    re.IGNORECASE,
)
_OPEN_VERB_RE = re.compile(
    r"(?:打开|启动|切到|切换|进入|回到|进一下|开一下|\b(?:open|launch|start|go to|visit|switch to)\b)",
    re.IGNORECASE,
)
# Korean names the app right before the verb: "계산기 좀 열어 줘". It has to come first, after fillers at most, because
# a word before it makes it another thing: "크롬 설정 열어 줘", "지메일 열어 줘". "열어 둔 ..." is not a request to open.
_KO_LEAD_RE = re.compile(r"(?:(?:어|음|자|야|그럼|그러면|일단|우선|먼저|지금|빨리|그냥)[\s,.~…]+)*")
_KO_OPEN_RE = re.compile(
    r"\s*(?:앱|어플|프로그램|창|사이트|홈페이지)?(?:을|를)?\s*(?:(?:좀|하나|빨리|다시)\s*)?"
    r"(?:열고|열자|띄우고|실행\s*(?:하고|시키고)|(?:열어|켜|띄워|실행\s*(?:해|시켜))(?!\s*(?:져|졌|진|둔|놓은|놨|도|봤|(?:주|두|놓)?는|달라[고는])"
    r"|\s*(?:줘|달라)?(?:라?고)?\s*(?:하면|했|그랬)))"  # "카톡 열어줘 했는데 왜 ..." talks about it
)
# What may follow that verb if opening it is all the user asks for
_KO_THAT_IS_ALL_RE = re.compile(
    r"\s*(?:줘|주라|주세요|주십시오|줄래|주실래|주겠니|주시겠어|달라|봐|봐\s*줘|라|줄\s*수\s*있(?:어|니|나|을까))?요?[\s.,!?~…]*"
)
_LEAD_RE = r"(?:(?:hey|ok|okay|now|please|can you|could you|请|帮我|麻烦)[\s,，]*)*"
_NAMING_RE = r"(?:\s*(?:up|the|my|一下)(?![a-z]))*\s*"
_THAT_IS_ALL_RE = r"(?:\s*(?:app|site|website|now|please|for me|一下|吧))*[\s.,!?~…。，！？]*"
_INSTANT_SITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:bilibili|b站|哔哩哔哩|beli\s*beli)", re.IGNORECASE), "https://www.bilibili.com"),
    (re.compile(r"(?:\bgithub\b|깃허브)", re.IGNORECASE), "https://github.com"),
    (re.compile(r"\barxiv\b", re.IGNORECASE), "https://arxiv.org"),
    (re.compile(r"(?:\byoutube\b|油管|유튜브)", re.IGNORECASE), "https://www.youtube.com"),
    (re.compile(r"(?:\bgoogle\b|谷歌搜索|구글)", re.IGNORECASE), "https://www.google.com"),
    (re.compile(r"(?:百度|\bbaidu\b)", re.IGNORECASE), "https://www.baidu.com"),
)
# Zero-LLM speculative app launch: one independent keyword table per device target.
# Each table lists only apps that the target's executor can actually open (see
# WINDOWS_APP_ALIASES / LINUX_APP_ALIASES / ANDROID_APP_PACKAGES), checked in order.
# Edit a platform's table freely without affecting the others.
_INSTANT_APP_KEYWORDS: dict[str, tuple[tuple[str, str], ...]] = {
    "macos": (
        (r"(?:vs\s*(?:code|코드)|visual\s*studio\s*code|비주얼\s*스튜디오\s*코드)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b|(?:구글\s*)?크롬(?:\s*브라우저)?|인터넷(?:\s*브라우저)?|(?:웹\s*)?브라우저)", "Google Chrome"),
        (r"\bsafari\b", "Safari"),
        (r"(?:终端|\bterminal\b|터미널)", "Terminal"),
        (r"(?:备忘录|\bnotes\b|메모(?:장)?)", "Notes"),
        (r"(?:计算器|\bcalculator\b|계[산상]기)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:无边记|画板|白板|\bfreeform\b)", "Freeform"),
        (r"(?:访达|\bfinder\b|파인더)", "Finder"),
        (r"(?:系统设置|\bsettings\b|(?:시스템\s*|윈도우\s*)?설정)", "System Settings"),
        (r"(?:邮件|\bmail\b|메일)", "Mail"),
        (r"(?:日历|\bcalendar\b|캘린더|달력)", "Calendar"),
    ),
    "windows": (
        (r"(?:vs\s*(?:code|코드)|visual\s*studio\s*code|비주얼\s*스튜디오\s*코드)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b|(?:구글\s*)?크롬(?:\s*브라우저)?|인터넷(?:\s*브라우저)?|(?:웹\s*)?브라우저)", "Google Chrome"),
        (r"(?:终端|\bterminal\b|터미널)", "Terminal"),
        (r"(?:记事本|备忘录|\bnotepad\b|\bnotes\b|메모장)", "Notepad"),
        (r"(?:计算器|\bcalculator\b|계[산상]기)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:画板|白板|画图|\bmspaint\b|\bpaint\b|그림판)", "Paint"),
        (r"(?:访达|\bfinder\b|(?:파일\s*|윈도우\s*)?탐색기)", "Explorer"),
        (r"(?:系统设置|\bsettings\b|(?:시스템\s*|윈도우\s*)?설정)", "Settings"),
    ),
    "linux": (
        (r"(?:vs\s*(?:code|코드)|visual\s*studio\s*code|비주얼\s*스튜디오\s*코드)", "Visual Studio Code"),
        (r"(?:谷歌浏览器|浏览器|\bchrome\b|(?:구글\s*)?크롬(?:\s*브라우저)?|인터넷(?:\s*브라우저)?|(?:웹\s*)?브라우저)", "Google Chrome"),
        (r"(?:终端|\bterminal\b|터미널)", "Terminal"),
        (r"(?:计算器|\bcalculator\b|계[산상]기)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:访达|\bfinder\b)", "Files"),
        (r"(?:系统设置|\bsettings\b|(?:시스템\s*|윈도우\s*)?설정)", "Settings"),
    ),
    "android": (
        (r"(?:谷歌浏览器|浏览器|\bchrome\b|(?:구글\s*)?크롬(?:\s*브라우저)?|인터넷(?:\s*브라우저)?|(?:웹\s*)?브라우저)", "Google Chrome"),
        (r"(?:计算器|\bcalculator\b|계[산상]기)", "Calculator"),
        (r"(?:微信|\bwechat\b)", "WeChat"),
        (r"(?:飞书|\blark\b|\bfeishu\b)", "Lark"),
        (r"(?:系统设置|\bsettings\b|(?:시스템\s*|윈도우\s*)?설정)", "Settings"),
        (r"(?:日历|\bcalendar\b|캘린더|달력)", "Calendar"),
        (r"(?<![a-z])qq(?![a-z]|音乐)", "QQ"),
        (r"(?:淘宝|\btaobao\b)", "Taobao"),
        (r"京东", "JD"),
        (r"(?:美团|\bmeituan\b)", "Meituan"),
        (r"(?:抖音|\bdouyin\b)", "Douyin"),
        (r"快手", "快手"),
        (r"(?:小红书|\brednote\b)", "RedNote"),
        (r"(?:高德地图|高德|\bamap\b)", "Amap"),
        (r"(?:钉钉|\bdingtalk\b)", "DingTalk"),
        (r"网易云音乐", "网易云音乐"),
    ),
}
_INSTANT_APPS_BY_TARGET: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    target: tuple((re.compile(pattern, re.IGNORECASE), app) for pattern, app in table)
    for target, table in _INSTANT_APP_KEYWORDS.items()
}


def _resolve_instant_target(target: str | None) -> str:
    if target is None:
        return "macos"
    t = target.strip().lower()
    if t in ("android", "phone", "mobile", "adb"):
        return "android"
    if t in ("windows", "win", "win32"):
        return "windows"
    if t in ("linux", "x11", "wayland", "ubuntu"):
        return "linux"
    if t in ("macos", "mac", "darwin"):
        return "macos"
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return "macos"


def known_app(name: str, *, target: str | None = None) -> str:
    """One name for an app, whichever of its names in the tables `name` is: "계산기" and "Calculator" are the same."""
    from ..context.saved_notes import quick_open, shown_target  # not above: `context` imports this module

    name = name.strip()
    if _resolve_instant_target(target) == "windows" and (kept := quick_open(name)):
        return shown_target(kept).lower()
    apps = _INSTANT_APPS_BY_TARGET[_resolve_instant_target(target)]
    return next((app for pat, app in apps if pat.fullmatch(name)), name).lower()


def match_instant_clear(text: str) -> ActionCommand | None:
    """Match only a standalone request to clear the overlay, never a general erase request."""
    if _INSTANT_CLEAR_RE.fullmatch(text.strip()):
        return ActionCommand(verb="clear", args={}, raw="clear")
    return None


def _asks_to_open(name: re.Pattern[str], text: str) -> bool:
    if _OPEN_VERB_RE.search(text):
        return name.search(text) is not None
    named = name.match(text, _KO_LEAD_RE.match(text).end())
    return named is not None and _KO_OPEN_RE.match(text, named.end()) is not None


def match_quick_open(text: str, *, target: str | None = None, whole: bool = False) -> ActionCommand | None:
    """What the user has given a name, and asks for by it. `whole`: only if they ask for nothing else."""
    if _resolve_instant_target(target) != "windows":
        return None  # the names are for the programs of this PC
    from ..context.saved_notes import is_action, quick_opens  # not above: `context` imports this module

    text = text.strip()
    for name, what in sorted(quick_opens().items(), key=lambda item: -len(item[0])):
        if is_action(what):  # nothing to open, see `quick_actions`
            continue
        said = r"\s*".join(map(re.escape, "".join(name.split()))) + r"(?![a-z0-9])"
        named = re.compile(said, re.IGNORECASE).match(text, _KO_LEAD_RE.match(text).end())  # type: ignore[union-attr]
        opens = _KO_OPEN_RE.match(text, named.end()) if named else None
        asked = opens is not None and (not whole or opens[0][-1] != "고" and _KO_THAT_IS_ALL_RE.fullmatch(text, opens.end()) is not None)
        if not asked:
            request = _OPEN_VERB_RE.pattern + _NAMING_RE + said
            asked = bool(re.fullmatch(_LEAD_RE + request + _THAT_IS_ALL_RE, text, re.IGNORECASE) if whole else re.search(request, text, re.IGNORECASE))
        if asked:
            verb, arg = ("open_url", what) if "://" in what else ("open_app", name)
            return ActionCommand(verb=verb, args={"text": arg}, raw=f'{verb} "{arg}"')
    return None


# "In ten minutes open YouTube" is for then, and Windows can schedule it
_LATER_RE = re.compile(
    r"\bin (?:\w+ ){1,3}(?:seconds?|minutes?|mins?|hours?|days?)\b|\b(?:tomorrow|tonight|every|daily|later|at \d|(?:next|on) \w+day\b"
    r"|at (?:noon|midnight|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b)"
    r"|明天|今晚|每[天周隔]|(?:分钟|小时|天)后|[\d一二三四五六七八九十]点|(?:초|분|시간)\s*(?:뒤|후)에",
    re.IGNORECASE,
)
# All that comes before the verb if it is to be done now. Else there is a time or a condition: "at nine", "remind me to"
_NOW_LEAD_RE = re.compile(
    r"(?:(?:hey|ok|okay|yes|yeah|so|now|then|and|please|just|(?:can|could|would|will) you|let['’]?s|go ahead and|(?:mini ?)?skydive"
    r"|i (?:want|need)(?: you)? to|i['’]d like(?: you)? to|i would like(?: you)? to|i wanna"
    r"|请|帮我|给我|麻烦你?|现在|那|好的?|快|我(?:想要?|要)|你?(?:能不能|可不可以|能|可以))[\s,，.。!！]*)*(?:[把用][^,，。]{1,12})?",
    re.IGNORECASE,
)


def match_instant_partial_prep(partial_text: str, *, target: str | None = None) -> ActionCommand | None:
    """Zero-LLM overlay clear or speculative reversible app/site open mid-sentence."""
    text = (partial_text or "").strip()
    if clear := match_instant_clear(text):
        return clear
    if not text or _DESTRUCTIVE_PARTIAL_RE.search(text):
        return None
    if _resolve_instant_target(target) == "windows":
        verb = _OPEN_VERB_RE.search(text)
        if _LATER_RE.search(text) or verb and not _NOW_LEAD_RE.fullmatch(text, 0, verb.start()):
            return None
    if named := match_quick_open(text, target=target):
        return named
    for pat, url in _INSTANT_SITES:
        if _asks_to_open(pat, text):
            return ActionCommand(verb="open_url", args={"text": url}, raw=f'open_url "{url}"')
    for pat, app in _INSTANT_APPS_BY_TARGET[_resolve_instant_target(target)]:
        if _asks_to_open(pat, text):
            return ActionCommand(verb="open_app", args={"text": app}, raw=f'open_app "{app}"')
    return None
