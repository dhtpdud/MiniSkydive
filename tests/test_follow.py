"""Things that move, a mouse that is late, and an app that draws something over them: `follow` has to stay on the one that was named."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from skydive_agent.actions import follow as following

W, H = 720, 420


def texture(seed, height=H, width=W, rough=60):
    """Something like a photo: large and small patches of other brightness."""
    rng = np.random.default_rng(seed)
    out = np.full((height, width, 3), 120.0)
    for size, much in ((60, rough), (12, rough / 2), (4, rough / 3)):
        few = rng.uniform(-1, 1, (height // size + 2, width // size + 2)).astype(np.float32)
        out += much * np.asarray(Image.fromarray(few).resize((width, height), Image.BICUBIC))[..., None]
    return out.clip(0, 255).astype(np.uint8)


def card(colour, seed):
    """A label with a white field and something like writing."""
    out = np.full((60, 150, 3), colour, np.uint8)
    out[24:50, 20:130] = 250
    for row, x in zip((8, 32), (50, 40)):
        out[row:row + 9, x:x + 60] = np.where(np.random.default_rng(seed + row).random((3, 20)).repeat(3, 0).repeat(3, 1)[..., None] < 0.5, 40, out[row, x])
    return out


def ball(colour=(40, 60, 235), size=16):
    out = np.zeros((size, size, 3), np.uint8)
    y, x = np.mgrid[:size, :size] - (size - 1) / 2
    out[np.hypot(x, y) <= size / 2] = colour
    return out


def paste(screen, picture, at):
    """Black is clear."""
    h, w = picture.shape[:2]
    left, top = round(at[0]) - w // 2, round(at[1]) - h // 2
    into = screen[max(0, top):top + h, max(0, left):left + w]
    picture = picture[max(0, -top):, max(0, -left):][:into.shape[0], :into.shape[1]]
    shown = picture.any(axis=2)
    into[shown] = picture[shown]


def bounce(t, low, high, speed, start=0.0):
    return low + abs((start + speed * t) % (2 * (high - low)) - (high - low))


OVERLAY = np.where(np.indices((46, 134)).sum(0)[..., None] // 9 % 2, 70, 95).astype(np.uint8).repeat(3, 2)


class Scene:
    """`draw` paints the things at a time. Time passes only while the screen is looked at and while `follow` sleeps."""

    def __init__(self, draw, where, overlay=None, lag=0.035):
        self.draw, self.where, self.overlay, self.lag = draw, where, overlay, lag
        self.now, self.events = 10.0, []

    def picture(self, t, held=None):
        screen = np.zeros((H, W, 4), np.uint8)
        self.draw(screen[..., :3], t)
        if held and self.overlay is not None:
            paste(screen[..., :3], self.overlay, held)
        return screen

    def mouse(self, t):
        """Where the app believes the mouse to be, and None while it is up."""
        known = [at for when, at in self.events if when <= t - self.lag]
        return known[-1] if known else None

    def look(self, box, step):
        self.now += 0.08 if box is None else 0.003  # with what it takes to find something on the whole screen
        left, top, right, bottom = box or (0, 0, W, H)
        assert 0 <= left < right <= W and 0 <= top < bottom <= H
        return self.picture(self.now, self.mouse(self.now))[top:bottom:step, left:right:step, :3]

    def down(self, x, y):
        assert not self.held
        self.events.append((self.now, (x, y)))

    def move(self, x, y):
        assert self.held
        self.events.append((self.now, (x, y)))

    def up(self):
        self.events.append((self.now, None))

    @property
    def held(self):
        return bool(self.events) and self.events[-1][1] is not None

    def follow(self, monkeypatch, seconds=1.5, age=2.0, scale=1.0):
        """Names the thing on a screenshot that is `age` seconds old. Gives how far the mouse is from it at every picture of the app."""
        monkeypatch.setattr(following, "time", SimpleNamespace(perf_counter=lambda: self.now, sleep=self.sleep))
        file = io.BytesIO()
        old = Image.fromarray(self.picture(self.now - age)[..., 2::-1].copy())
        old.resize((round(W * scale), round(H * scale))).save(file, "JPEG", quality=60)
        seen, (x, y), end = np.asarray(Image.open(file))[..., ::-1], self.where(self.now - age), self.now + seconds
        following.follow(self.look, self, seen, (x * scale, y * scale), lambda: self.now < end)
        assert not self.held
        if not self.events:
            return np.empty((0, 2))
        times = np.arange(self.events[0][0] + 0.3, end - 0.05, 0.01)
        return np.array([np.subtract(self.mouse(t), self.where(t)) for t in times])

    def sleep(self, seconds):
        self.now += seconds + 0.001


def near(off, right=15, down=8):
    return ((abs(off[:, 0]) <= right) & (abs(off[:, 1]) <= down)).mean()


@pytest.mark.parametrize("of, scale, overlay", [(0, 1.0, None), (2, 1.0, OVERLAY), (0, 0.5, OVERLAY)])
def test_a_card_is_followed_although_the_app_hides_most_of_it(monkeypatch, of, scale, overlay):
    ground, cards = texture(1, rough=15), [card(colour, at) for at, colour in enumerate([(240, 170, 90), (120, 190, 240), (170, 230, 140)])]
    places = [lambda t: (bounce(t, 100, 620, 170), bounce(t, 60, 180, 45)), lambda t: (bounce(t, 100, 620, 120, 300), 210), lambda t: (bounce(t, 100, 620, 140, 700), 330)]

    def draw(screen, t):
        screen[:] = ground
        for one, place in zip(cards, places):
            paste(screen, one, place(t))

    scene = Scene(draw, places[of], overlay)
    off = scene.follow(monkeypatch, scale=scale)
    assert near(off) > 0.97
    assert scene.events[0][0] < 10.1


def test_a_small_ball_on_a_photo_turns_suddenly(monkeypatch):
    ground = texture(2)

    def where(t):
        return bounce(t, 60, 660, 260, 160), bounce(t, 40, 380, 150)

    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, ball(), where(t))), where)
    off = scene.follow(monkeypatch, seconds=2.5)
    assert np.median(np.hypot(*off.T)) < 6 and near(off, 25, 20) == 1


@pytest.mark.parametrize("grows", [0.2, -0.2], ids=["it comes nearer", "it goes away"])
def test_the_mouse_stays_on_its_part_of_a_thing_that_changes_its_size(monkeypatch, grows):
    ground, car = texture(9, rough=25), np.maximum(texture(10, 130, 220), 1)
    car[80:106, 140:200] = card((120, 190, 240), 3)[24:50, 50:110]  # a number plate, far from the middle

    def at(t):
        return 1 + grows * np.sin((t - 10) * 0.6), bounce(t, 220, 500, 110), 200 + 30 * np.sin(t)

    def where(t):
        size, x, y = at(t)
        return x + 60 * size, y + 28 * size

    def draw(screen, t):
        size, x, y = at(t)
        screen[:] = ground
        paste(screen, np.maximum(np.asarray(Image.fromarray(car).resize((round(220 * size), round(130 * size)))), 1), (x, y))

    off = Scene(draw, where, OVERLAY).follow(monkeypatch, seconds=2.5)
    assert near(off, 10, 8) > 0.95


def test_the_mouse_is_still_as_long_as_the_thing_is(monkeypatch):
    ground, picture = texture(3, rough=20), texture(4, 110, 160)

    def where(t):
        return 300 + 110 * max(0.0, t - 11), 200 - 50 * max(0.0, t - 11)

    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, picture, where(t))), where)
    off = scene.follow(monkeypatch, seconds=2.5)
    assert near(off) == 1
    assert sum(when < 11 for when, _ in scene.events) == 1


def test_it_goes_on_while_the_thing_is_hidden_but_not_for_ever(monkeypatch):
    ground, post = texture(5, rough=20), texture(6, H, 110) // 2 + 90

    def where(t, stays=np.inf):
        return 60 + 170 * (min(t, stays) - 8), 200

    def draw(screen, t, stays=np.inf):
        screen[:] = ground
        paste(screen, ball((60, 200, 240), 40), where(t, stays))
        screen[:, 480:590] = post

    assert near(Scene(draw, where).follow(monkeypatch, seconds=1.6), 25, 10) == 1
    monkeypatch.setattr(following, "_LOST_S", 0.7)
    scene = Scene(lambda screen, t: draw(screen, t, 10.8), where)
    with pytest.raises(RuntimeError, match="hidden for too long"):
        scene.follow(monkeypatch, seconds=9)
    assert scene.events and not scene.held and scene.now < 12.5


def test_nothing_is_pressed_if_the_thing_has_gone(monkeypatch):
    ground = texture(7)

    def draw(screen, t):
        screen[:] = ground
        if t < 9:
            paste(screen, ball(size=30), (300, 200))

    monkeypatch.setattr(following, "_FIND_S", 0.3)
    scene = Scene(draw, lambda t: (300, 200))
    with pytest.raises(RuntimeError, match="not on the screen any more"):
        scene.follow(monkeypatch)
    assert not scene.events and scene.now < 10.6


def test_the_button_comes_up_if_the_mouse_fails(monkeypatch):
    ground = texture(8)

    def where(t):
        return 100 + 100 * (t - 8), 200

    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, ball(size=30), where(t))), where)
    scene.move = lambda x, y: (_ for _ in ()).throw(OSError("the desktop is locked"))
    with pytest.raises(OSError):
        scene.follow(monkeypatch)
    assert scene.events and not scene.held


def test_nothing_is_pressed_if_it_is_told_to_stop_while_it_searches(monkeypatch):
    ground = texture(8)
    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, ball(size=30), (300 + 60 * (t - 10), 200))), lambda t: (300 + 60 * (t - 10), 200))
    scene.follow(monkeypatch, seconds=0.05)
    assert not scene.events


@pytest.mark.parametrize("seed", [0, 7, 10])
def test_a_picture_that_hardly_differs_from_the_photo_behind_it_is_found(seed):
    ground, picture = texture(seed + 5, rough=30), np.maximum(texture(seed + 50, 120, 170, rough=50), 1)
    seen, later = ground.copy(), ground.copy()
    paste(seen, picture, (200, 150))
    paste(later, picture, (430, 260))
    file = io.BytesIO()
    Image.fromarray(seen).save(file, "JPEG", quality=60)
    x, y = following.Search(np.asarray(Image.open(file)), (230, 130)).find(following._packed(later))
    assert abs(x - 460) < 3 and abs(y - 240) < 3


def test_a_dark_card_with_little_contrast_is_followed(monkeypatch):
    page, picture = np.full((H, W, 3), (34, 30, 30), np.uint8), np.full((90, 180, 3), (46, 46, 52), np.uint8)
    page[::40, 20:160] = 60
    picture[20:40, 20:160] = np.where(np.random.default_rng(2).random((5, 35)).repeat(4, 0).repeat(4, 1)[..., None] < 0.5, 70, 46)

    def where(t):
        return bounce(t, 120, 600, 200), bounce(t, 70, 350, 90)

    off = Scene(lambda screen, t: (screen.__setitem__(slice(None), page), paste(screen, picture, where(t))), where).follow(monkeypatch, seconds=1)
    assert near(off) > 0.95


def test_a_thing_that_gets_darker_when_it_is_pressed_is_followed(monkeypatch):
    ground, picture = texture(1, rough=15), card((240, 170, 90), 4)

    def where(t):
        return bounce(t, 100, 620, 150), 210

    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, picture // 4 * 3 if scene.mouse(t) else picture, where(t))), where)
    assert near(scene.follow(monkeypatch, seconds=1)) > 0.97


def test_it_is_told_if_a_thing_that_stood_still_has_gone(monkeypatch):
    ground, picture = texture(3, rough=20), texture(4, 110, 160)
    monkeypatch.setattr(following, "_LOST_S", 0.5)
    scene = Scene(lambda screen, t: (screen.__setitem__(slice(None), ground), paste(screen, picture, (300, 200)) if t < 10.5 else None), lambda t: (300, 200))
    with pytest.raises(RuntimeError, match="hidden for too long"):
        scene.follow(monkeypatch, seconds=3)
    assert scene.events and not scene.held
