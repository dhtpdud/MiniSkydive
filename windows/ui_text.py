"""Styled on-screen text for the `label` command.

Every label is its own click-through window with per-pixel opacity, which the color-keyed ink canvas
cannot offer. GDI draws the glyphs, so any installed font works by its name, with wrapping, synthetic
bold/italic and font fallback included. Pillow adds the effects.
"""
from __future__ import annotations

import ctypes as ct
import math
import time
from ctypes import wintypes as wt
from functools import lru_cache
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from skydive_agent.actions.windows_executor import mark_overlay_window

P = ct.c_void_p
_ALIGN = {"left": 0, "center": 1, "right": 2}
_FADE_OUT = 0.25


@lru_cache(maxsize=1)
def _api():
    user, gdi = ct.WinDLL("user32", use_last_error=True), ct.WinDLL("gdi32", use_last_error=True)
    user.CreateWindowExW.restype = P
    for name in ("CreateCompatibleDC", "CreateDIBSection", "CreateFontW", "SelectObject"):
        getattr(gdi, name).restype = P
    return user, gdi


class _Dib:
    """A memory DC with a top-down 32 bpp bitmap selected into it."""

    def __init__(self, width: int, height: int) -> None:
        _, gdi = _api()
        self.size, self.bits = (width, height), P()
        self.dc = P(gdi.CreateCompatibleDC(None))
        header = (ct.c_int32 * 10)(40, width, -height, 0x200001)
        self.bitmap = P(gdi.CreateDIBSection(self.dc, ct.byref(header), 0, ct.byref(self.bits), None, 0))
        if not self.bitmap:
            gdi.DeleteDC(self.dc)
            raise ct.WinError(ct.get_last_error())
        self.old = P(gdi.SelectObject(self.dc, self.bitmap))

    def close(self) -> None:
        _, gdi = _api()
        gdi.SelectObject(self.dc, self.old)
        gdi.DeleteObject(self.bitmap)
        gdi.DeleteDC(self.dc)


def _glyphs(text: str, px: int, wrap: int, style: dict[str, Any], pad: int | None = None):
    """The size of `text` or, given a margin, its coverage mask."""
    user, gdi = _api()
    hangul = any("\uac00" <= ch <= "\ud7a3" for ch in text)
    family = style.get("font") or ("Malgun Gothic" if hangul else "Segoe UI")
    spacing, align = round(style.get("spacing") or 0), _ALIGN.get(style.get("align"), 0)
    # TrueType only, antialiased. GDI takes the glyphs a font lacks from another font.
    font = P(gdi.CreateFontW(-px, 0, 0, 0, int(style.get("weight") or 600), bool(style.get("italic")),
                             bool(style.get("underline")), bool(style.get("strike")), 1, 7, 0, 4, 0x22,
                             ct.c_wchar_p(family[:31])))
    dib = _Dib(1, 1)

    def extent(chars: str) -> tuple[int, int]:
        size = wt.SIZE()
        gdi.GetTextExtentPoint32W(dib.dc, ct.c_wchar_p(chars), len(chars.encode("utf-16-le")) // 2, ct.byref(size))
        return size.cx, size.cy

    def advance(chars: str) -> int:
        return sum(extent(ch)[0] + spacing for ch in chars) - spacing

    try:
        gdi.SelectObject(dib.dc, font)
        # NOPREFIX | WORDBREAK, and keep Korean words whole (GDI otherwise breaks between any syllables)
        flags = 0x810 | (0x80000 if hangul else 0)
        lines: list[str] = []
        if spacing:  # GDI leaves letter spacing out of its own wrapping, so lay the characters out here
            for paragraph in text.split("\n"):
                line, *words = paragraph.split(" ")
                for word in words:
                    if advance(f"{line} {word}") > wrap:
                        lines.append(line)
                        line = word
                    else:
                        line += f" {word}"
                lines.append(line)
            step = extent("H")[1]
            width, height = max(map(advance, lines)), step * len(lines)
        else:
            rect = wt.RECT(0, 0, wrap, 0)
            user.DrawTextW(dib.dc, ct.c_wchar_p(text), -1, ct.byref(rect), flags | 0x400)  # CALCRECT
            width, height = rect.right, rect.bottom
        width, height = max(1, width), max(1, height)
        if pad is None:
            return width, height
        size = width + 2 * pad, height + 2 * pad
        dib.close()
        dib = _Dib(*size)
        gdi.SelectObject(dib.dc, font)
        gdi.SetTextColor(dib.dc, 0xFFFFFF)
        gdi.SetBkMode(dib.dc, 1)
        for row, line in enumerate(lines):
            x = pad + (width - advance(line)) * align // 2
            for ch in line:
                gdi.TextOutW(dib.dc, x, pad + row * step, ct.c_wchar_p(ch), len(ch.encode("utf-16-le")) // 2)
                x += extent(ch)[0] + spacing
        if not lines:
            rect = wt.RECT(pad, pad, pad + width, pad + height)
            user.DrawTextW(dib.dc, ct.c_wchar_p(text), -1, ct.byref(rect), flags | 0x100 | align)  # NOCLIP
        gdi.GdiFlush()
        return Image.frombytes("RGBA", size, ct.string_at(dib.bits, size[0] * size[1] * 4)).getchannel("G")
    finally:
        dib.close()
        gdi.DeleteObject(font)


def is_dark(color: str) -> bool:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return r * .21 + g * .72 + b * .07 < 122


def render(text: str, px: float, area: tuple[int, int], style: dict[str, Any]) -> tuple[Image.Image, int]:
    """Draw `text`, shrunk if needed to fit `area`. Returns the image and the margin its effects take on each side.

    `style` holds #RRGGBB colors (`color`, `gradient`, `bg`, `outline`, `shadow`, `glow`) and the
    `weight`, `italic`, `underline`, `strike`, `font`, `align`, `spacing`, `wrap` and `rotate` options.
    """
    px, angle = max(8, round(px)), math.radians(style.get("rotate") or 0)
    cos, sin = abs(math.cos(angle)), abs(math.sin(angle))
    longest = min(area[0] / max(cos, .01), area[1] / max(sin, .01))  # the longest line that fits at this angle
    column = style.get("wrap") or px * 30
    while True:
        inset = (round(px * .6), round(px * .3)) if style.get("bg") else (0, 0)
        wrap = max(px, round(min(column, longest - 2 * inset[0])))
        w, h = _glyphs(text, px, wrap, style)
        w, h = w + 2 * inset[0], h + 2 * inset[1]
        over = max((w * cos + h * sin) / area[0], (w * sin + h * cos) / area[1])
        if over <= 1 or px <= 8:
            break
        px = max(8, int(px * max(.5, min(.95, over ** -.5))))

    pad = math.ceil(px * (.5 if style.get("glow") else .25)) + 4
    # Small text is drawn larger and scaled down. GDI's own antialiasing is enough for big text.
    ss = max(1, min(4, 240 // px))
    big = {**style, "spacing": (style.get("spacing") or 0) * ss}
    mask = _glyphs(text, px * ss, wrap * ss, big, pad * ss)
    if ss > 1:
        mask = mask.resize((round(mask.width / ss), round(mask.height / ss)), Image.Resampling.LANCZOS)
    size = mask.width + 2 * inset[0], mask.height + 2 * inset[1]
    ink = Image.new("L", size)
    ink.paste(mask, inset)
    image = Image.new("RGBA", size)

    def paint(coverage, color):
        layer = Image.new("RGBA", size, color)
        layer.putalpha(coverage)
        image.alpha_composite(layer)

    def blur(source, radius, gain=1.0, floor=0):
        return source.filter(ImageFilter.GaussianBlur(radius)).point(lambda v: min(255, int(max(0, v - floor) * gain)))

    if style.get("bg"):
        plate = Image.new("L", (size[0] * 2, size[1] * 2))
        box = [pad * 2, pad * 2, (size[0] - pad) * 2 - 1, (size[1] - pad) * 2 - 1]
        ImageDraw.Draw(plate).rounded_rectangle(box, radius=min(px * 1.1, (box[3] - box[1]) / 2), fill=228)
        paint(plate.resize(size, Image.Resampling.LANCZOS), style["bg"])
    edge = ink
    if style.get("outline"):
        width = max(1.2, px * .055)
        edge = blur(ink, width / 1.5, 14, 12)  # A blur cut near its outer rim: grows the letters by about `width`
    if style.get("glow"):
        paint(blur(edge, px * .14, 1.9), style["glow"])
        paint(blur(edge, px * .05, 1.2), style["glow"])
    if style.get("shadow"):
        soft = Image.new("L", size)
        soft.paste(blur(edge, max(1.2, px * .05), 1.6), (0, max(1, round(px * .035))))
        paint(soft, style["shadow"])
    if style.get("outline"):
        paint(edge, style["outline"])
    paint(ink, style["color"])
    if style.get("gradient"):
        ramp = Image.new("L", size, 255)
        top, bottom = pad + inset[1], size[1] - pad - inset[1]
        ramp.paste(Image.linear_gradient("L").resize((size[0], bottom - top)), (0, top))
        ramp.paste(0, (0, 0, size[0], top))
        lower = Image.new("RGBA", size, style["gradient"])
        lower.putalpha(ink)
        image = Image.composite(Image.alpha_composite(image, lower), image, ramp)
    if style.get("rotate"):
        image = image.rotate(-style["rotate"], Image.Resampling.BICUBIC, expand=True)
    return image, pad


def place(x: float, y: float, w: int, h: int, area: tuple[int, int], taken: list[tuple]) -> tuple[int, int]:
    """The free spot nearest to the requested one, on screen and clear of `taken` (left, top, right, bottom) boxes."""
    gap = 8

    def on_screen(left, top):
        return round(max(0, min(left, area[0] - w))), round(max(0, min(top, area[1] - h)))

    spots = [on_screen(x, y)]
    for left, top, right, bottom in taken:
        spots += [on_screen(left - w - gap, y), on_screen(right + gap, y),
                  on_screen(x, top - h - gap), on_screen(x, bottom + gap)]
    free = [(sx, sy) for sx, sy in spots
            if all(sx >= r or sx + w <= l or sy >= b or sy + h <= t for l, t, r, b in taken)]
    return min(free or spots[:1], key=lambda s: math.hypot(s[0] - x, s[1] - y))


def motion(anim: str, t: float) -> tuple[float, float, float, float]:
    """(scale, dx, dy, opacity) `t` seconds after the label appeared. dx and dy are in units of its height."""
    p = min(1.0, t / .35)
    fade = min(1.0, t / .18)
    if anim == "none":
        return 1, 0, 0, 1
    if anim == "pop":
        return 1 + .45 * (2.7 * (p - 1) ** 3 + 1.7 * (p - 1) ** 2), 0, 0, fade
    if anim == "slide":
        return 1, 0, .6 * (1 - p) ** 3, fade
    if anim == "shake":
        return 1, .12 * math.sin(t * 42) * max(0.0, 1 - t / .6), 0, fade
    if anim == "pulse":
        return 1, 0, 0, fade * (.7 + .3 * math.cos(t * 4.5))
    return 1, 0, 0, fade


class TextLayer:
    """One label on screen. It animates, expires and frees its window by itself. Use it on the Tk thread only."""

    def __init__(self, root: Any, image: Image.Image, x: int, y: int, *, opacity: float = 1.0, anim: str = "fade",
                 ttl: float = 10.0, below: int | None = None) -> None:
        user, _ = _api()
        self.root, self.image, self.x, self.y = root, image, x, y
        self.opacity, self.anim, self.ttl = opacity, anim, ttl
        self.dib, self.scale, self.job = None, None, None
        # LAYERED | TRANSPARENT | TOOLWINDOW | NOACTIVATE | TOPMOST
        self.hwnd = user.CreateWindowExW(0x080800A8, "Static", "", 0x80000000, x, y, 1, 1, None, None, None, None)
        if not self.hwnd:
            raise ct.WinError(ct.get_last_error())
        mark_overlay_window(self.hwnd)  # The agent must not mistake its own text for the screen
        self.born = time.monotonic()
        try:
            self._show(*motion(anim, 0))
        except OSError:
            self.close()
            raise
        user.SetWindowPos(P(self.hwnd), P(below or -1), 0, 0, 0, 0, 0x53)  # NOSIZE | NOMOVE | NOACTIVATE | SHOWWINDOW
        self.job = root.after(16, self._tick)

    def _show(self, scale: float, dx: float, dy: float, opacity: float) -> None:
        user, _ = _api()
        if scale != self.scale:
            image = self.image
            if scale != 1:
                image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                                     Image.Resampling.BILINEAR)
            dib = _Dib(*image.size)
            pixels = image.tobytes("raw", "BGRa")  # premultiplied, as UpdateLayeredWindow expects
            ct.memmove(dib.bits, pixels, len(pixels))
            if self.dib:
                self.dib.close()
            self.dib, self.scale = dib, scale
        w, h = self.dib.size
        at = wt.POINT(round(self.x + (self.image.width - w) / 2 + dx * self.image.height),
                      round(self.y + (self.image.height - h) / 2 + dy * self.image.height))
        blend = (ct.c_ubyte * 4)(0, 0, round(255 * max(0.0, min(1.0, opacity * self.opacity))), 1)
        if not user.UpdateLayeredWindow(P(self.hwnd), None, ct.byref(at), ct.byref(wt.SIZE(w, h)), self.dib.dc,
                                        ct.byref(wt.POINT(0, 0)), 0, ct.byref(blend), 2):
            raise ct.WinError(ct.get_last_error())

    def absorb(self, above: list[TextLayer]) -> None:
        """Paint the layers lying on this one into it and close them. They then expire together, the last one decides."""
        layers = [self, *above]
        left, top = min(layer.x for layer in layers), min(layer.y for layer in layers)
        sheet = Image.new("RGBA", (max(layer.x + layer.image.width for layer in layers) - left,
                                   max(layer.y + layer.image.height for layer in layers) - top))
        for layer in layers:
            image = layer.image
            if layer.opacity < 1:
                image = image.copy()
                image.putalpha(image.getchannel("A").point(lambda a, share=layer.opacity: round(a * share)))
            sheet.alpha_composite(image, (layer.x - left, layer.y - top))
        self.ttl = max(layer.born + layer.ttl for layer in layers) - self.born
        self.image, self.x, self.y, self.opacity, self.scale = sheet, left, top, 1.0, None
        self._show(*motion(self.anim, time.monotonic() - self.born))
        for layer in above:
            layer.close()

    def _tick(self) -> None:
        self.job = None
        t = time.monotonic() - self.born
        left = self.ttl - t
        try:
            if left <= 0:
                self.close()
                return
            scale, dx, dy, opacity = motion(self.anim, t)
            self._show(scale, dx, dy, opacity * min(1.0, left / _FADE_OUT))
        except OSError:
            self.close()
            return
        if t < .7 or left <= _FADE_OUT or self.anim == "pulse":
            self.job = self.root.after(33 if t >= .7 and self.ttl == math.inf else 16, self._tick)
        elif left < math.inf:  # A label that stays has nothing left to do
            self.job = self.root.after(max(16, int((left - _FADE_OUT) * 1000)), self._tick)

    def close(self) -> None:
        if self.job:
            self.root.after_cancel(self.job)
            self.job = None
        if self.hwnd:
            _api()[0].DestroyWindow(P(self.hwnd))
            self.hwnd = None
        if self.dib:
            self.dib.close()
            self.dib = None
