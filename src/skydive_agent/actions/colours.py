"""What people call a colour: a game's green is seldom the green of CSS."""
from __future__ import annotations

from typing import Any

import numpy as np

# What games call orange or green lies up to 25 degrees of hue from what CSS calls so, the next name 32 or more
SAME_HUE = np.cos(np.radians(30))
GREY = 0.04  # less colour than this has no hue: white of games is under 0.02, pink 0.07


def lab(rgb: Any) -> np.ndarray:
    """OKLab, in which hues are as far apart as they look."""
    cones = (np.asarray(rgb, float) / 255) ** 2.2 @ [[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0515, 0.1074, 0.63]]
    return np.cbrt(cones) @ [[0.2105, 1.978, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]]


def share_of(colours: Any, name: tuple[int, int, int]) -> float:
    """Which part of these RGB colours somebody would call by the colour `name`."""
    seen, want = lab(np.asarray(colours).reshape(-1, 3)), lab(name)
    chroma, wanted = np.hypot(seen[:, 1], seen[:, 2]), np.hypot(want[1], want[2])
    if wanted < GREY:  # white, grey or black: 0.2 is half the way from white to grey
        return float(np.mean((chroma < GREY) & (np.abs(seen[:, 0] - want[0]) < 0.2)))
    return float(np.mean((chroma >= GREY) & (seen[:, 1:] @ want[1:] >= SAME_HUE * chroma * wanted)))
