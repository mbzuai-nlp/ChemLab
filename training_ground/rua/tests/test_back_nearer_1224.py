"""HOST2_BACK_NEARER: a goal inside something never takes a hand that stands near it further away (rua/bodies/_twohand/around.py _back, _nearer).
A vial held low over a pan, asked lower than the hand's palm can go; the real robot model; no simulator.  The fault: 12 mm over its place it was drawn up to 15, asked again to 20."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.tests import test_land_from_above_1223 as LA  # noqa: E402

TA, AR = LA.TA, LA.AR


def play(monkeypatch, value, dz, down, up=0.016, start=(0.40, 0.12)):
    """The foot dz over the pan, the hand asked `down` lower than it stands -> (mm from the goal before, after, info, the way's points)."""
    monkeypatch.setenv("HOST2_BACK_NEARER", value)
    F, q, kw, G = LA.scene(dz, start=start, thing=(0.008, 0.07, up))
    g = (G[0], G[1], G[2] + dz - down)
    w, joints, _x, _g = TA.go(F, q, "left", g, **kw)
    assert w is not None and w.Q is not None
    mv = AR.Moving(F.b["tree"], q, joints, *zip(*[F.b["limits"][n] for n in joints]))
    P = mv.at(mv.fk(w.Q[[0, -1]]), *F.b["palms"]["left"])[0] - (np.asarray(g) - [0, 0, TA.Z0])
    return (*(1e3 * np.linalg.norm(P, axis=1)), w.info, w.Q)


@pytest.mark.parametrize("dz", [0.004, 0.012])
def test_at_0_the_hand_is_drawn_away(monkeypatch, dz):
    before, after, info, _Q = play(monkeypatch, "0", dz, 0.012)
    assert "goal_inside" in info and after > before + 2.0


@pytest.mark.parametrize("dz", [0.004, 0.012])
def test_at_1_it_is_not(monkeypatch, dz):
    before, after, info, _Q = play(monkeypatch, "1", dz, 0.012)
    assert info["goal_inside"]["thing"] == "pan" and after <= before + 0.2
    if info["goal_inside"].get("back_mm") is not None:
        assert info["goal_inside"]["back_mm"] <= before + 1.0


def test_a_goal_that_has_room_is_reached_as_before(monkeypatch):
    for v in ("0", "1"):
        _b, after, info, _Q = play(monkeypatch, v, 0.004, 0.012, up=0.026)
        assert after < 1.0 and "goal_inside" not in info


def test_a_hand_that_comes_from_afar_goes_where_it_went(monkeypatch):
    a, b = (play(monkeypatch, v, 0.10, 0.108, start=(0.40, 0.30)) for v in ("0", "1"))      # 0.2 m away
    assert "goal_inside" in a[2] and "goal_inside" in b[2] and abs(a[1] - b[1]) < 1.0


def test_the_line_is_looked_at_only_near_the_goal(monkeypatch):
    monkeypatch.setenv("HOST2_BACK_NEARER", "1")
    J = type("J", (), {})()
    J.G, J.G0 = [(np.zeros(3), np.eye(3))], [(np.array([0.0, 0.0, AR.STAY_M + 0.01]), np.eye(3))]
    assert AR.Finder._nearer(None, J, None, None) is None
