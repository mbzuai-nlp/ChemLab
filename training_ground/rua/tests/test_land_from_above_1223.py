"""HOST2_LAND_FROM_ABOVE: what a hand holds comes to the thing it will stand on from over it (rua/bodies/_twohand/around.py).
A made-up balance: a pan 80 mm wide on a stem, 0.2 m over a bench; a vial held near its top; the real robot model; no simulator.
The fault: the last centimetres of a way were as near to everything as the goal itself is, so the way came in level at the pan's height and the
vial went 0 to 2 mm deep along the pan's top for its last 30 to 50 mm (in the room: a crucible met the pan's edge 47 and 57 mm before its place)."""
import numpy as np
import pytest

pytest.importorskip("warp")
from rua.tests import test_around_1222 as TA  # noqa: E402

AR = TA.AR
PAN_TOP, R_PAN, R_VIAL, H_VIAL, GRIP_UP = 1.000, 0.04, 0.012, 0.07, 0.058
START, GOAL = (0.40, 0.38), (0.40, 0.12)


def scene(dz0=0.0, roof=None, start=START, goal=GOAL, thing=(R_VIAL, H_VIAL, GRIP_UP)):
    """The vial in the left hand beside the pan, its foot dz0 over the pan's height; roof: a board this far over the vial's top at its place."""
    r, h, up = thing
    rows = [TA.BENCH, TA.rod("/r/balance/stem", -1, (goal[0], goal[1], 0.89), 0.008, 0.18),
            TA.rod("/r/balance/pan", -1, (goal[0], goal[1], PAN_TOP - 0.006), R_PAN, 0.012),
            TA.rod("/r/vial/glass", 0, (start[0], start[1], PAN_TOP + dz0 + h / 2), r, h)]
    if roof is not None:
        rows.append(TA.box("/r/roof", -1, (goal[0] + 0.02, goal[1], PAN_TOP + h + roof + 0.005), (0.10, 0.10, 0.01)))
    F = TA.finder(rows, ["/r/vial"])
    q = TA.with_hand_at(F, "left", (start[0], start[1], PAN_TOP + dz0 + up))
    mv = TA.mover(F, q, F.b["arms"]["left"])
    p, R = mv.at(mv.fk(np.array([[q[n] for n in F.b["arms"]["left"]]])), "left_hand_palm_link", (0.0, 0.0, 0.0))
    return F, q, dict(held={"left": ["/r/vial"]}, palm_w={"left": (R[0], p[0])}), (goal[0], goal[1], PAN_TOP + up)


def over_the_pan(F, q, kw, G, Q, joints):
    """The least distance (m) of the held vial to the pan while the hand is 20 to 100 mm from its goal."""
    mv, sc = F.picture(joints, q, TA.ROOT, kw["held"], kw["palm_w"])
    D = sc.pairs(Q)
    hl = [i for i, l in enumerate(sc.links) if l.startswith("held ")]
    pan = [i for i in range(sc.n) if F.thing(sc, i) == "pan"]
    p = mv.at(mv.fk(Q), *F.b["palms"]["left"])[0]
    far = np.linalg.norm(p - (np.asarray(G) - [0, 0, TA.Z0]), axis=1)
    k = (far >= 0.02) & (far <= 0.10)
    assert k.any()
    return float(D[k][:, hl][:, :, pan].min())


def way(dz0, **kw_):
    F, q, kw, G = scene(dz0, **kw_)
    w, joints, x, _g = TA.go(F, q, "left", G, **kw)
    return F, q, kw, G, w, joints, x


@pytest.mark.parametrize("dz0", [0.0, -0.012, 0.03, 0.10])
def test_the_held_thing_comes_to_the_pan_from_over_it(monkeypatch, dz0):
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, q, kw, G, w, joints, _x = way(dz0)
    assert w is not None and w.Q is not None and F.last.get("land") == 1 and "land_free_way" not in F.last
    assert over_the_pan(F, q, kw, G, w.Q, joints) >= AR.LAND_M - 0.0005
    p = AR.Moving(F.b["tree"], q, joints, *zip(*[F.b["limits"][n] for n in joints]))
    end = p.at(p.fk(w.Q[[-1]]), *F.b["palms"]["left"])[0][0]
    assert np.linalg.norm(end - (np.asarray(G) - [0, 0, TA.Z0])) < 0.002          # and it ends at its place, not near it


@pytest.mark.parametrize("dz0", [0.0, 0.10])
def test_at_0_it_is_as_before(monkeypatch, dz0):
    monkeypatch.delenv("HOST2_LAND_FROM_ABOVE", raising=False)
    F, q, kw, G, w, joints, _x = way(dz0)
    assert w is not None and w.Q is not None and "land" not in F.last
    assert over_the_pan(F, q, kw, G, w.Q, joints) < 0.001      # (the fault itself: level along the pan's top)
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "0")
    F2, q2, kw2, G2, w2, joints2, _x2 = way(dz0)
    assert np.allclose(w.Q, w2.Q)


def test_a_way_straight_down_is_left_alone(monkeypatch):
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, q, kw, G = scene(0.0)
    J = F.b["arms"]["left"]
    hi, _g, R = TA.solve(F, q, "left", (GOAL[0], GOAL[1], PAN_TOP + GRIP_UP + 0.08), J)
    q.update(zip(J, hi))
    mv = TA.mover(F, q, J)
    p, Rp = mv.at(mv.fk(hi[None]), "left_hand_palm_link", (0.0, 0.0, 0.0))
    rows = [TA.BENCH, TA.rod("/r/balance/stem", -1, (GOAL[0], GOAL[1], 0.89), 0.008, 0.18), TA.rod("/r/balance/pan", -1, (GOAL[0], GOAL[1], PAN_TOP - 0.006), R_PAN, 0.012),
            TA.rod("/r/vial/glass", 0, (GOAL[0], GOAL[1], PAN_TOP + 0.08 + H_VIAL / 2), R_VIAL, H_VIAL)]
    F = TA.finder(rows, ["/r/vial"])
    kw = dict(held={"left": ["/r/vial"]}, palm_w={"left": (Rp[0], p[0])})
    lo, g, _R = TA.solve(F, q, "left", G, J, R)
    mvs = TA.mover(F, q, J)
    Q, x = [hi], hi
    for u in np.linspace(0.0, 1.0, 17)[1:]:                  # a straight hand line down, solved point by point
        x, ok = mvs.solve(x[None], [F.b["palms"]["left"]], [((g + [0, 0, 0.08 * (1 - u)])[None], R[None])], np.ones(len(J)), iters=60)
        assert ok[0]
        x = x[0]
        Q.append(x)
    w = F.way(J, q, np.array(Q), [("left", g, R)], TA.ROOT, limit_s=4.0, **kw)
    assert w is None and "land" not in F.last


def test_no_way_from_over_it_is_never_a_new_dead_end(monkeypatch):
    """A board 12 mm over the vial's top at its place: nothing comes down on the pan from 20 mm away; the search is the one of before, and so is the way's end.
    (At 30 mm of room the way stays 4 mm over the pan and comes down at the end.)"""
    monkeypatch.delenv("HOST2_LAND_FROM_ABOVE", raising=False)
    F, q, kw, G, w0, joints, _x = way(0.0, roof=0.012)
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F1, q1, kw1, G1, w1, joints1, _x1 = way(0.0, roof=0.012)
    assert w0 is not None and w0.Q is not None and w1 is not None and w1.Q is not None
    assert F1.last.get("land") == 0 and "land" not in F.last
    end = lambda F_, q_, w_, j_: (lambda m: m.at(m.fk(w_.Q[[-1]]), *F_.b["palms"]["left"])[0][0])(AR.Moving(F_.b["tree"], q_, j_, *zip(*[F_.b["limits"][n] for n in j_])))  # noqa: E731
    assert np.linalg.norm(end(F, q, w0, joints) - end(F1, q1, w1, joints1)) < 0.003
    assert w0.info.get("way") == w1.info.get("way") and w0.info.get("went_around") == w1.info.get("went_around")
    F2, q2, kw2, G2, w2, joints2, _x2 = way(0.0, roof=0.03)
    assert F2.last.get("land") == 1 and over_the_pan(F2, q2, kw2, G2, w2.Q, joints2) >= AR.LAND_M - 0.0005


def test_a_free_way_that_slides_in_along_the_pan_is_looked_for_too(monkeypatch):
    """From 0.1 m in front, level: the way as planned touches nothing by the old count (a held thing may overlap by its slim part) and was run as it is,
    0.4 mm deep along the pan's top.  With the switch a way from over the pan is looked for (none: the planned way stays, way() returns None as before)."""
    tube = dict(goal=(0.42, 0.10), start=(0.32, 0.13), thing=(0.014, 0.15, 0.14))      # a tube 150 mm long, held near its top
    monkeypatch.delenv("HOST2_LAND_FROM_ABOVE", raising=False)
    F, q, kw, G = scene(0.0, **tube)
    w, joints, x, _g = TA.go(F, q, "left", G, **kw)
    assert w is None
    assert over_the_pan(F, q, kw, G, TA.swing(np.array([q[n] for n in joints]), x, 60), joints) < 0.001
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, q, kw, G = scene(0.0, **tube)
    w, joints, x, _g = TA.go(F, q, "left", G, **kw)
    assert w is not None and w.Q is not None and not w.goals and F.last.get("land_free_way") == 1 and F.last.get("land") == 1
    assert over_the_pan(F, q, kw, G, w.Q, joints) >= AR.LAND_M - 0.0005
