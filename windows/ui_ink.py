"""Drawing tools for the `pen` and `marker` commands.

Every stroke is rendered to its own image for a `ui_text.TextLayer`, so a tool can be translucent, soft or
grainy, which the color-keyed ink canvas cannot show.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

# width: default size in pixels on a 1080p screen; tip: round, square (chisel) or flat (a slanted nib, thin one way and thick the other)
# taper: how much the ends thin out; grain: how much paper shows through; bristles: hairs that leave streaks
# soft: blur, as a share of the width; alpha: opacity of the ink; fill: opacity of a filled area, when it differs
TOOLS: dict[str, dict[str, Any]] = {
    "pen": {"width": 5},
    "marker": {"width": 22, "alpha": .45},
    "highlighter": {"width": 26, "alpha": .4, "tip": "square"},
    "pencil": {"width": 4, "alpha": .9, "taper": .5, "grain": .3},
    "charcoal": {"width": 16, "alpha": .85, "taper": .35, "grain": .48, "soft": .03},
    "crayon": {"width": 14, "alpha": .95, "grain": .34},
    "brush": {"width": 20, "taper": .85, "bristles": 16},
    "oil": {"width": 30, "taper": .25, "bristles": 22, "relief": .35},
    "calligraphy": {"width": 16, "tip": "flat"},
    "watercolor": {"width": 44, "alpha": .75, "wash": True},
    "airbrush": {"width": 60, "alpha": .8, "soft": .3, "speckle": .5},
    "neon": {"width": 8, "glow": True, "fill": .3},
}
# A sharper turn than this is a corner to keep, not a curve to smooth. Shapes have more real corners than lines.
_LINE_CORNER, _SHAPE_CORNER = math.radians(70), math.radians(50)
_TILE = 512


@lru_cache(maxsize=None)
def _noise(across: float, down: float) -> np.ndarray:
    """A seamless tile of evenly distributed 0..1 values, in blobs of the given size."""
    freq_x, freq_y = np.fft.rfftfreq(_TILE), np.fft.fftfreq(_TILE)[:, None]
    waves = np.fft.rfft2(np.random.default_rng(7).normal(size=(_TILE, _TILE)))
    waves *= np.exp(-2 * math.pi ** 2 * ((freq_x * across) ** 2 + (freq_y * down) ** 2))
    values = np.fft.irfft2(waves, (_TILE, _TILE)).ravel()
    ranks = np.empty(values.size, np.float32)
    ranks[values.argsort()] = np.linspace(0, 1, values.size, dtype=np.float32)
    return ranks.reshape(_TILE, _TILE)


def _curve(points: list[tuple[float, float]], closed: bool) -> np.ndarray:
    """A smooth line through `points`. Bends scale with each segment, so uneven spacing does not make it bulge."""
    p = np.array(points, float)
    step = np.diff(p, axis=0)
    length = np.maximum(1e-6, np.hypot(*step.T))[:, None]
    unit = step / length
    turn = unit + np.roll(unit, 1, axis=0)  # Row i: the direction through point i (row 0 joins the two ends)
    turn /= np.maximum(1e-6, np.hypot(*turn.T))[:, None]
    ends = (turn[0], turn[0]) if closed else (2 * unit[0] - turn[1], 2 * unit[-1] - turn[-1]) if len(unit) > 1 else unit[[0, 0]]
    heading = np.vstack([ends[0], turn[1:], ends[1]])
    s = np.linspace(0, 1, 25)[1:, None, None]
    curve = ((2 * s ** 3 - 3 * s ** 2 + 1) * p[:-1] + (3 * s ** 2 - 2 * s ** 3) * p[1:]
             + length * ((s ** 3 - 2 * s ** 2 + s) * heading[:-1] + (s ** 3 - s ** 2) * heading[1:]))
    return np.vstack([p[:1], curve.transpose(1, 0, 2).reshape(-1, 2)])


def _path(points: list[tuple[float, float]]) -> tuple[np.ndarray, bool]:
    """The smoothed line through `points`, and whether it is a closed shape."""
    points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    if len(points) == 1:
        points *= 2
    closed = len(points) > 3 and math.dist(points[0], points[-1]) < 4
    if closed:
        points[-1] = points[0]

    def is_corner(i: int) -> bool:
        a, b, c = points[i - 1 if i else -2], points[i], points[i + 1 if i + 1 < len(points) else 1]
        turn = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0])
        return abs(math.remainder(turn, math.tau)) > (_SHAPE_CORNER if closed else _LINE_CORNER)

    corners = [i for i in range(1, len(points) - 1) if is_corner(i)]
    if closed and corners and not is_corner(0):  # Start at a corner, so the seam does not become one
        first = corners[0]
        points = points[first:-1] + points[:first + 1]
        corners = [i for i in range(1, len(points) - 1) if is_corner(i)]
    runs = zip([0, *corners], [*corners, len(points) - 1])
    return np.vstack([_curve(points[start:end + 1], closed and not corners) for start, end in runs]), closed


def _resample(path: np.ndarray, step: float) -> np.ndarray:
    along = np.concatenate([[0], np.hypot(*np.diff(path, axis=0).T).cumsum()])
    at = np.linspace(0, along[-1], max(2, min(6000, math.ceil(along[-1] / step) + 1)))
    return np.stack([np.interp(at, along, path[:, 0]), np.interp(at, along, path[:, 1])], 1)


def render(points: list[tuple[float, float]], area: tuple[int, int], style: dict[str, Any]) -> tuple[Image.Image, int, int]:
    """Draw one stroke on a screen of size `area`. Returns the image and its left and top position.

    `style` holds `tool`, `width` in pixels, and the #RRGGBB colors `color`, `fill` and `gradient`.
    """
    tool = TOOLS.get(style.get("tool"), TOOLS["pen"])
    width = max(1.0, min(area[1] / 2, style.get("width") or tool["width"] * area[1] / 1080))
    path, closed = _path([*points, points[0]] if style.get("fill") else points)
    pad = math.ceil(width * (.5 + 3 * max(tool.get("soft", 0), .9 if tool.get("glow") else 0))) + 3
    left, top = (max(0, math.floor(v) - pad) for v in path.min(0))
    right, bottom = (min(size, math.ceil(v) + pad) for size, v in zip(area, path.max(0)))
    size = w, h = max(1, right - left), max(1, bottom - top)
    ss = 4 if w * h < 400_000 else 2  # Shapes are drawn larger and scaled down for smooth edges

    taper, tip, bristles = tool.get("taper", 0), tool.get("tip"), tool.get("bristles", 0)
    if closed and tip == "square":  # A chisel cannot turn all the way around
        tip = None
    line = (_resample(path, 1.2 if taper or tip else max(.6, math.sqrt(width / 2))) - (left, top)) * ss
    line = line.round(3)  # Equal coordinates must not land on different pixels
    t = np.linspace(0, 1, len(line))
    press = np.ones(len(line))
    if taper and not closed:
        press -= taper * (1 - np.minimum(1, t / .12) ** .6 * np.minimum(1, (1 - t) / .35) ** .7)
    half = np.maximum(.5, width * press / 2) * ss
    mask = Image.new("L", (w * ss, h * ss))
    draw = ImageDraw.Draw(mask)
    if tip == "flat":
        nib = np.array([math.cos(.7), -math.sin(.7)])
        ends = np.stack([line + nib * half[:, None], line - nib * half[:, None]], 1)
        for a, b in zip(ends, ends[1:]):
            draw.polygon([*map(tuple, (a[0], a[1], b[1], b[0]))], 255, 255, width=max(1, round(width * ss * .1)))
    else:
        stamp = draw.rectangle if tip == "square" else draw.ellipse
        for (x, y), r in zip(line, half):
            stamp((x - r, y - r, x + r, y + r), 255)

    def shrink(image: Image.Image) -> np.ndarray:
        return np.asarray(image.reduce(ss), np.float32) / 255

    def blur(values: np.ndarray, radius: float) -> np.ndarray:
        image = Image.fromarray((np.clip(values, 0, 1) * 255).astype(np.uint8))
        return np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255

    def paper(across: float, down: float) -> np.ndarray:  # Fixed to the screen, so neighboring strokes share it
        return _noise(across, down)[np.ix_((np.arange(h) + top) % _TILE, (np.arange(w) + left) % _TILE)]

    stroke = shrink(mask)
    streaks = None
    if bristles:
        rng = np.random.default_rng(len(line))
        hairs = Image.new("L", mask.size)
        draw = ImageDraw.Draw(hairs)
        ahead = np.gradient(line, axis=0)
        normal = np.stack([-ahead[:, 1], ahead[:, 0]], 1) / np.maximum(1e-6, np.hypot(*ahead.T))[:, None]
        for offset in rng.permutation(np.linspace(-1, 1, bristles)):
            end = len(line) if closed else max(2, int(len(line) * rng.uniform(1 - taper * .3, 1)))
            hair = line + normal * (half * offset)[:, None]
            draw.line([*map(tuple, hair[:end])], int(rng.uniform(110, 255)), round(width * ss * 2.6 / bristles) + 1)
        streaks = blur(shrink(hairs), max(.4, width / bristles * .3))
        stroke = stroke * np.minimum(1, streaks * (2 if tool.get("relief") else 1.5))

    def texture(cover: np.ndarray) -> np.ndarray:
        if tool.get("wash"):  # Wandering edges, uneven pigment, and a darker rim where the water dries
            cloud = paper(24, 24)
            wet = np.clip((blur(cover, width * .07) + (cloud - .5) * .35 - .5) * max(2, width * .12) + .5, 0, 1)
            rim = np.clip(1 - blur(wet, max(1, width * .06)), 0, 1)
            return wet * (.4 + .3 * paper(40, 40) + .9 * rim)
        if tool.get("grain"):  # Lighter pressure towards the edges leaves more of the paper bare
            firm = blur(cover, max(.8, width * .2))
            tooth = .7 * paper(.7, .7) + .3 * paper(1.8, 1.8)
            cover = cover * np.clip((tooth - tool["grain"] + (firm - .7) * .5) * 3 + .5, 0, 1)
        if tool.get("soft"):
            cover = blur(cover, width * tool["soft"])
        if tool.get("speckle"):
            cover = cover * (1 - tool["speckle"] * paper(.8, .8) * (1 - cover))
        return cover

    image = Image.new("RGBA", size)

    def paint(cover: np.ndarray, color: str, blend: str | None = None) -> None:
        layer = Image.new("RGBA", size, color)
        if blend:  # Down a closed shape, along an open stroke
            low, high = path.min(0), path.max(0)
            (x0, y0), (x1, y1) = ((low[0], low[1]), (low[0], high[1])) if closed or style.get("fill") else (path[0], path[-1])
            length = max(1.0, (x1 - x0) ** 2 + (y1 - y0) ** 2)
            ramp = ((np.arange(w, dtype=np.float32) + left - x0) * (x1 - x0) / length
                    + ((np.arange(h, dtype=np.float32) + top - y0) * (y1 - y0) / length)[:, None])
            layer.paste(Image.new("RGBA", size, blend), mask=Image.fromarray((np.clip(ramp, 0, 1) * 255).astype(np.uint8)))
        layer.putalpha(Image.fromarray((np.clip(cover, 0, 1) * 255).astype(np.uint8)))
        image.alpha_composite(layer)

    def emboss(cover: np.ndarray, ridge: np.ndarray) -> None:  # Brushed paint catches the light on its ridges
        paint(cover * ridge, "#FFFFFF")
        paint(cover * -ridge, "#000000")

    alpha, color, blend = tool.get("alpha", 1), style["color"], style.get("gradient")
    if fill := style.get("fill"):
        ImageDraw.Draw(mask).polygon([*map(tuple, line)], 255)
        body = shrink(mask) if fill == color and not tool.get("glow") else np.maximum(0, shrink(mask) - stroke)
        paint(texture(body) * tool.get("fill", alpha), fill, blend)
        if bristles:
            emboss(body, (paper(30, 1.5) - .5) * .3)
        if fill == color and not tool.get("glow"):
            return image, left, top
        blend = None
    if tool.get("glow"):
        paint(blur(stroke, width * .9) * 1.1 + blur(stroke, width * .3) * .5, color, blend)
        light = "#%02x%02x%02x" % tuple(round(c * .25 + 255 * .75) for c in ImageColor.getrgb(color)[:3])
        paint(blur(stroke, width * .12) ** 2, light)
        return image, left, top
    cover = texture(stroke) * alpha
    paint(cover, color, blend)
    if tool.get("relief"):
        emboss(cover, (streaks - blur(streaks, max(1, width * .1))) * 4 * tool["relief"])
    return image, left, top
