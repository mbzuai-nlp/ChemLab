"""HOST2_CAP_HAND_PASSES (default 0): the lab's helper lays an open cap where the open hand that takes it up again passes the vessel (rua/host2/labtask/cap_passes.py)."""
import pathlib

import pytest

from rua.host2.labtask import cap_passes as CA

AHEAD, BOTTLE = (1.0, 0.0), (0.0, 0.0, 0.0305)


@pytest.mark.parametrize("xy,free", [((-0.105, 0), False), ((-0.120, 0), False), ((-0.135, 0), False), ((-0.150, 0), True),                    # straight before the bottle, as asked of the robot's picture
                                     ((0, -0.080), True), ((-0.030, -0.080), True), ((-0.030, 0.080), True), ((0.030, -0.080), False)])
def test_where_the_open_hand_passes_the_bottle(xy, free):
    assert CA.clear(xy, AHEAD, [BOTTLE]) is free


def test_the_same_seen_from_the_side():
    turned = lambda p: (-p[1], p[0])                                                                    # noqa: E731 - the bench's front looks the other way
    for xy in ((-0.105, 0), (-0.15, 0), (0, -0.08), (0.03, -0.08)):
        assert CA.clear(turned(xy), (0.0, 1.0), [BOTTLE]) is CA.clear(xy, AHEAD, [BOTTLE])


def test_the_order_of_the_places():
    front, right, left, low = (0, 0.105, -0.105, 0.0, 0.90), (0, 0.106, 0.0, -0.106, 0.90), (0, 0.107, 0.0, 0.107, 0.90), (1, 0.100, 0.0, 0.100, 0.80)
    rows, own = [front, right, left, low], (*BOTTLE, 1.02)
    post = [((0.10, -0.106), (0.10, -0.106), 0.90, 1.02, 0.03)]                                         # a second bottle straight on past the place on the right
    assert CA.first(rows, AHEAD, own, []) == [right, left, front, low]                                  # its own surface stays first; the nearest first among equals
    assert CA.first(rows, AHEAD, own, post) == [left, right, front, low]
    assert CA.first(rows, AHEAD, own, [((0.10, -0.106), (0.10, -0.106), 0.90, 0.93, 0.03)]) == [right, left, front, low]      # low: the open hand passes over it
    assert CA.first(rows[:3], AHEAD, (*BOTTLE, 0.93), []) == rows[:3]                                   # a low vessel: the order as before


def test_off_is_the_order_as_before(monkeypatch):
    monkeypatch.delenv(CA.ENV, raising=False)
    assert not CA.on()
    monkeypatch.setenv(CA.ENV, "1")
    assert CA.on()
    text = (pathlib.Path(CA.__file__).parent / "cap_spot.py").read_text()
    assert "    if CAP.on():\n        rows = CAP.first(rows," in text
