"""12-22: a joint swing that touches nothing but turns over what the hand holds is not a free way (rua/bodies/_twohand/around.py, Finder._tips).
Seen in lab 3 (pour at pads_bench): a glass plate carried from one level pose to the next, 0.35 m away, leaned 158 deg on the way: its powder was gone."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies.unitree_g1d_dex3 import around as AW  # noqa: E402
from rua.tests.test_around_1222 import ROOT, finder, mover, palm_down, rod, swing, with_hand_at, Z0  # noqa: E402

GOAL = np.array([0.50, 0.30, 1.10]) - [0, 0, Z0]
OTHER_ELBOW = (-1.82, 0.64, 2.56, 0.71, -1.97, -0.82, 0.47)          # an arm pose with the same level hand at GOAL, the arm turned over on the way there


def _case():
    F = finder([rod("/r/bottle/glass", 0, (0.40, 0.38, 0.93), 0.02, 0.10)], ["/r/bottle"])
    J = F.b["arms"]["left"]
    q = with_hand_at(F, "left", (0.45, 0.30, 1.15))
    mv, h, R = mover(F, q, J), F.b["palms"]["left"], palm_down("left")
    x, ok = mv.solve(np.array([OTHER_ELBOW]), [h], [(GOAL[None], R[None])], np.array([F.b["cost"].get(n, 1.0) for n in J]), iters=100)
    assert ok[0]
    x0 = np.array([q[n] for n in J])
    p, Rp = mv.at(mv.fk(x0[None]), *h)
    up = Rp[0].T @ np.array([0.0, 0.0, 1.0])
    lean = lambda Q: float(np.degrees(F._tilt(mv, F._dense(mv, np.asarray(Q, float), np.array([F.b["lever"][n] for n in J]))[0], "left", up)).max())  # noqa: E731
    go = lambda **kw: F.way(J, q, swing(x0, x[0]), [("left", GOAL, R)], ROOT, limit_s=4.0, **kw)  # noqa: E731
    return go, lean, swing(x0, x[0]), dict(held={"left": ["/r/bottle"]}, palm_w={"left": (Rp[0], p[0])})


def test_a_full_hand_is_not_swung_over():
    go, lean, Q, full = _case()
    assert lean(Q) > 100.0                                             # the swing as the session plans it
    w = go(**full)
    assert w is not None and w.Q is not None and lean(w.Q) < 16.0 and not w.goals and "leans_deg" not in w.info and not w.info.get("went_around")
    out = AW.tell({"status": "reached", "message": "reached"}, w)
    assert out["message"] == "reached"                                 # nothing stood in the way: nothing to say


def test_an_empty_hand_swings_as_before(monkeypatch):
    go, _lean, _Q, full = _case()
    w = go()
    assert w is None or w.info["in_the_way"]                            # (only the bottle, which now stands in the room)
    monkeypatch.setenv("HOST2_SWING_LEVEL", "0")
    assert go(**full) is None


def test_no_level_way_is_said():
    out = AW.tell({"status": "reached", "message": "reached"}, type("W", (), dict(info={"in_the_way": [], "leans_deg": 140, "way": "none found"}, goals=None, Q=None))())
    assert out["status"] == "reached" and "leaned by up to 140 deg" in out["message"]


def test_without_a_level_way_it_goes_as_before(monkeypatch):
    go, _lean, _Q, full = _case()
    from rua.bodies._twohand import around as AR

    monkeypatch.setattr(AR.Finder, "_search", lambda self, *a, **k: (None, {}))
    w = go(**full)
    assert w is not None and w.Q is None and not w.goals and w.info["leans_deg"] > 100

    def near(self, mv, sc, joints, X, goals, Ds, held, lever, info, *a, **k):
        info["short"] = [("left", GOAL, np.eye(3))]                    # only a place near the goal was found: not a new dead end either
        return X, {}
    monkeypatch.setattr(AR.Finder, "_search", near)
    w = go(**full)
    assert w.Q is None and not w.goals and w.info["leans_deg"] > 100
