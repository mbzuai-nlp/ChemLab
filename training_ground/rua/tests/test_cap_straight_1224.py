"""HOST2_CAP_STRAIGHT: a held cap that comes down over its own container's mouth is not led around it (rua/bodies/_twohand/capstraight.py)."""
import numpy as np
import pytest

from rua.bodies._twohand import capstraight as CO

A = np.linspace(0, 2 * np.pi, 41)
TUBE = np.concatenate([np.column_stack([0.53 + 0.0025 * np.cos(A), 0.27 + 0.0025 * np.sin(A), np.full(41, z)]) for z in (0.95, 1.13)])
BOTTLE = np.concatenate([np.column_stack([r * np.cos(A), r * np.sin(A), np.full(41, z)]) for r, z in ((0.045, 0.0), (0.045, 0.12), (0.016, 0.13), (0.016, 0.15))])


def line(a, b, n=9):
    return np.linspace(a, b, n)


def test_the_mouth_is_the_rim_not_the_body():
    M, r = CO.mouth(TUBE)
    assert np.allclose(M, [0.53, 0.27, 1.13], atol=1e-4) and r == pytest.approx(0.0025, abs=1e-4)
    M, r = CO.mouth(BOTTLE)
    assert np.allclose(M, [0, 0, 0.15], atol=1e-4) and r == pytest.approx(0.016, abs=1e-3)


@pytest.mark.parametrize("a, b, yes", [
    ((0.53, 0.27, 1.18), (0.53, 0.27, 1.131), True),         # straight down
    ((0.55, 0.27, 1.18), (0.531, 0.27, 1.131), False),       # slanting in: beside the opening while it already touches
    ((0.55, 0.27, 1.05), (0.53, 0.27, 1.05), False),         # from the side into the glass
    ((0.53, 0.27, 1.18), (0.53, 0.27, 1.10), False),         # far down through it
])
def test_which_way_is_down_onto_it(a, b, yes):
    M, r = CO.mouth(TUBE)
    C = line(a, b)
    touch = (C[:, 2] < 1.13 + 0.012) & (np.linalg.norm(C[:, :2] - M[:2], axis=1) < 0.007)
    assert touch.any() and CO.over(C, touch, M, r, 0.0065) is yes


def test_the_height_is_the_caps_as_it_hangs_not_its_widest_side():
    """a bottle's cap is 46 mm wide and 17 tall: 23 mm would let its middle go 25 mm under the rim"""
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    s = np.array([[0.09 + 0.0205 * np.cos(x), 0.0205 * np.sin(x), z, 0.0025] for x in a for z in (-0.006, 0.0, 0.006)])          # 46 mm wide, 17 mm tall
    side = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])                                                       # lying on its side
    h = CO.halves(np.stack([np.eye(3), side]), s)
    assert h[0] == pytest.approx(0.0085, abs=1e-4) and h[1] == pytest.approx(0.023, abs=3e-4)
    M, r = CO.mouth(BOTTLE)
    touch = np.ones(9, bool)
    assert CO.over(line((0, 0, 0.17), (0, 0, 0.141)), touch, M, r, np.full(9, h[0])) is True            # on its seat: its middle just under the rim
    assert CO.over(line((0, 0, 0.17), (0, 0, 0.128)), touch, M, r, np.full(9, h[0])) is False           # 22 mm under it: through the bottle's neck


def test_a_wide_mouth_does_not_let_a_cap_down_onto_its_rim():
    M, r = CO.mouth(BOTTLE)
    touch = np.ones(9, bool)
    assert r > 0.015
    assert CO.over(line((0.004, 0, 0.18), (0.004, 0, 0.15)), touch, M, r, 0.0085) is True
    assert CO.over(line((0.012, 0, 0.18), (0.012, 0, 0.15)), touch, M, r, 0.0085) is False


def test_never_touching_is_not_asked():
    M, r = CO.mouth(TUBE)
    assert CO.over(line((0.53, 0.27, 1.3), (0.53, 0.27, 1.2)), np.zeros(9, bool), M, r, 0.0065) is False


def test_the_middle_is_counted_from_the_palm_not_from_the_grip_point():
    """the first draft was 89 mm beside the mouth in the room: the balls are in the palm link's frame, Moving.at gives the grip point"""
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    palm, point, c = np.array([1.0, 2.0, 3.0]), np.array([0.09, 0.0, 0.0]), np.array([0.088, 0.001, -0.004])
    R = np.stack([np.eye(3), Rz])
    p = palm + R @ point
    assert np.allclose(CO.middles(p, R, point, c), palm + R @ c)


def test_the_switch(monkeypatch):
    monkeypatch.delenv(CO.ENV, raising=False)
    assert not CO.on() and CO.pairs(None, None, None, None) is None
    monkeypatch.setenv(CO.ENV, "1")
    assert CO.on()
