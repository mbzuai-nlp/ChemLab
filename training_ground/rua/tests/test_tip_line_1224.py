"""HOST2_TIP_LINE: a pipette whose tip stands in the mouth of a vessel leaves it, and comes into it, along its own axis, whatever else the way goes round."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import around as AR  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.tests import test_around_1222 as T  # noqa: E402

RIM, SIDE = np.array([0.52, -0.15, 1.02]), "right"
RL = np.array(HW.rot_ypr(0, 0, 90.0)) @ np.array(T.S.PALM_IN_HAND[SIDE])          # fingers forward, palm left
TOOL, TIP_R = "/r/tool_pipette", 0.003
ASIDE, HOME = (0.14, 0.14, 0.10), (-0.08, 0.16, 0.08)


@pytest.fixture(autouse=True)
def _as_run6(monkeypatch):
    for k in ("HOST2_LAND_FROM_ABOVE", "HOST2_FINE_LINES", "HOST2_PIPETTE_BARE", "HOST2_LINE_TRUE"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setenv("HOST2_THIN_HELD", "2")
    monkeypatch.setenv("HOST2_HOLE_AXIS", "0")
    monkeypatch.setenv("HOST2_TIP_LINE", "1")


def _room(inner, tip):
    """A vial: a ring of sixteen walls 1.5 mm thick and 60 mm high, its rim at RIM; a pipette over `tip`: 60 mm of 6 mm across, a shaft, a handle."""
    rows = [T.box("/r/bench", -1, (RIM[0], RIM[1], RIM[2] - 0.08), (0.24, 0.24, 0.04))]
    for k in range(16):
        a, m = math.pi * k / 8, np.array(T.at(0, 0, 0), float)
        m[0, :3], m[1, :3], m[2, 2] = 0.0015 * np.array([math.cos(a), math.sin(a), 0]), 2 * (inner + 0.0015) * math.tan(math.pi / 16) * np.array([-math.sin(a), math.cos(a), 0]), 0.06
        m[3, :3] = RIM + [(inner + 0.00075) * math.cos(a), (inner + 0.00075) * math.sin(a), -0.03]
        rows.append((f"/r/vial/wall{k}", 0, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m))
    x, y, z = tip
    return rows + [T.rod(TOOL + "/tip", 1, (x, y, z + 0.03), TIP_R, 0.06), T.rod(TOOL + "/shaft", 1, (x, y, z + 0.13), 0.0085, 0.14), T.box(TOOL + "/handle", 1, (x, y, z + 0.235), (0.030, 0.026, 0.115))]


def test_the_thin_end_of_a_10_ml_pipette():
    """By hand 12-24 18:40, 18:51: its balls as the room fits them (mm from the tip's end, radius): the cone is 12 mm across 26 mm up, at the limit of "thin", and held on its shaft the knob is the end away from the hand."""
    along = [(0, 4.4), (2, 4.4), (7, 3.8), (12, 3.8), (16, 4.3), (19, 5.6), (26, 6.01), (28, 6.02), (33, 3.2), (35, 5.6), (120, 8.0), (190, 15.5), (260, 15.5), (300, 7.5), (312, 8.0), (324, 8.1)]
    ball, up = np.array([(0.0, 0.0, 1e-3 * z, 1e-3 * r) for z, r in along]), np.array([0.0, 0.0, 1.0])
    assert AR.thin_end(ball, up)[2] == 1.0 and AR.thin_end(ball, -up)[2] == 1.0
    assert AR.thin_end(np.array([(0.0, 0.0, 0.01 * k, 0.008) for k in range(12)]), up) is None       # a tube


def _ask_way(inner, a, b):
    """_ask() where the answer may be a way without a way."""
    try:
        return _ask(inner, a, b)
    except AssertionError as e:
        return e.args[0]


def _ask(inner, a, b, up=0.205, room_up=None, over=None):
    """The move of the tip's end from the rim's middle + a to + b -> (way, how far beside the middle it is while it is under the rim, m)."""
    a, b = np.array(a, float), np.array(b, float)
    F = T.finder(_room(inner, RIM + a) + ([] if over is None else [T.box("/r/sash", -1, over, (0.10, 0.10, 0.02))]), ["/r/vial", TOOL])
    q, J = T.rest(), list(F.b["torso"]) + F.b["arms"][SIDE]
    grip = RIM + [0.0135, -0.07, up]
    x0, _g, _R = T.solve(F, q, SIDE, grip + a, J, RL)
    q.update(zip(J, x0))
    x1, g1, _R = T.solve(F, q, SIDE, grip + b, J, RL)
    if room_up is not None:                                  # the lift stands so far under its top at the goal
        for n in [n for n in J if n.startswith("LZ_")]:
            v = max(x0[J.index(n)], x1[J.index(n)]) + room_up
            F.b["limits"] = {**F.b["limits"], n: (F.b["limits"][n][0], v)}
    mv, h = T.mover(F, q, J), F.b["palms"][SIDE]
    p, R = mv.at(mv.fk(np.stack([x0, x1])), *h)
    Q = [x0]
    for k in range(1, 25):                                   # the straight line, as the session plans it, else a swing
        y, ok = mv.solve(Q[-1][None], [h], [((p[0] + (p[1] - p[0]) * k / 24)[None], R[:1])], np.ones(len(x0)), iters=60)
        if not ok[0]:
            Q = list(T.swing(x0, x1))
            break
        Q.append(y[0])
    pp, _R = mv.at(mv.fk(x0[None]), h[0], (0.0, 0.0, 0.0))
    w = F.way(J, q, np.array(Q), [(SIDE, g1, RL)], T.ROOT, held={SIDE: [TOOL]}, palm_w={SIDE: (R[0], pp[0])}, speed=(0.15, 30.0), limit_s=4.0)
    W = np.array(Q) if w is None else w.Q
    assert W is not None, w.info
    Y, _s = F._dense(mv, W, np.array([F.b["lever"][n] for n in J]), 0.002)
    P, RR = mv.at(mv.fk(Y), h[0], (0.0, 0.0, 0.0))
    tip = P + np.einsum("nij,j->ni", RR, R[0].T @ (RIM + a - [0, 0, T.Z0] - pp[0])) - (RIM - [0, 0, T.Z0])
    k = tip[:, 2] < 0.0
    return w, float(np.linalg.norm(tip[k, :2], axis=1).max()) if k.any() else 0.0


@pytest.mark.parametrize("inner,a,b", [(0.0062, (0, 0, -0.009), ASIDE), (0.0062, (0.001, 0, -0.009), HOME), (0.0045, (0, 0, -0.009), ASIDE), (0.0045, ASIDE, (0, 0, -0.009)), (0.0062, (0.12, 0.10, 0.04), (0, 0, -0.009))])
def test_out_of_a_vial_and_into_it_along_its_own_axis(inner, a, b):
    w, off = _ask(inner, a, b)
    assert w is not None and w.goals is None and off < inner - TIP_R, (w and w.info, off)


@pytest.mark.parametrize("a,b", [(ASIDE, (0, 0, -0.009)), ((0, 0, -0.009), ASIDE)])
def test_held_low_on_its_shaft_too(a, b):
    """By hand 12-24 18:40: the hand on the shaft 190 mm over the tip has more of the pipette over it than under it; the look for a thin end was at the knob."""
    w, off = _ask(0.0045, a, b, up=0.12)
    assert w is not None and "along its own axis" in w.info.get("way", "") and off < 0.0045 - TIP_R, (w and w.info, off)


@pytest.mark.parametrize("inner", [0.0062, 0.016])
def test_what_does_not_touch_the_rim_stays_as_asked(inner):
    assert _ask(inner, (0, 0, -0.009), (0, 0, 0.010))[0] is None          # straight up
    assert _ask(inner, (0.12, 0.10, 0.04), ASIDE)[0] is None              # not in a mouth at all


def test_never_a_new_dead_end(monkeypatch):
    """No arm pose leads out along the axis: as planned, as before."""
    monkeypatch.setenv("HOST2_TIP_LINE", "0")
    was = _ask(0.0045, (0, 0, -0.009), ASIDE)[0]
    monkeypatch.setenv("HOST2_TIP_LINE", "1")
    monkeypatch.setattr(AR.Finder, "_mouth_out", lambda *a: None)
    now = _ask(0.0045, (0, 0, -0.009), ASIDE)[0]
    assert (was is None) == (now is None)


def test_off_is_as_before(monkeypatch):
    """The fault: out of a narrow mouth the way went round "the vial" level through the vial's wall, 9 mm under its rim (the tip's balls, 2.5 mm larger than it, touch that wall already where it starts)."""
    monkeypatch.setenv("HOST2_TIP_LINE", "0")
    monkeypatch.setattr(AR.Finder, "_mouth", lambda *a: pytest.fail("looked at with the switch off"))
    w, off = _ask(0.0045, (0, 0, -0.009), ASIDE)
    assert w is not None and w.info["went_around"] == ["vial"] and off > 0.0045 + TIP_R


def _rim_met_no_way(monkeypatch):
    """A way that touches nothing by the common look, whose tip the finer look finds in the rim, and no way along the axis."""
    monkeypatch.setattr(AR.Finder, "_mouth_out", lambda self, *a: (None, None))
    monkeypatch.setattr(AR.Finder, "_through_the_rim", lambda self, *a: (3, 0, 0))
    lines = []
    monkeypatch.setattr(AR.Finder, "_by_its_line", lambda self, *a, **k: lines.append(1))
    return lines


def test_without_a_way_along_the_axis_the_other_two_looks_are_still_asked(monkeypatch):
    """way() ended there, before _tips() (is the held thing turned over on this way?) and _slides_in()."""
    lines, asked = _rim_met_no_way(monkeypatch), []
    for n in ("_tips", "_slides_in"):
        was = getattr(AR.Finder, n)
        monkeypatch.setattr(AR.Finder, n, lambda self, *a, _n=n, _w=was: (asked.append(_n), _w(self, *a))[1])
    assert _ask(0.016, (0, 0, -0.009), (0, 0, 0.010))[0] is None                              # and where they find nothing: as planned
    assert lines and asked == ["_tips", "_slides_in"]


def test_a_way_that_would_turn_the_load_over_is_planned_level_as_before(monkeypatch):
    lines, seen = _rim_met_no_way(monkeypatch), []
    monkeypatch.setattr(AR.Finder, "_tips", lambda self, mv, X, *a: (len(X) // 2, 90.0))
    was = AR.Finder._search
    monkeypatch.setattr(AR.Finder, "_search", lambda self, *a, **k: (seen.append(dict(a[8])), was(self, *a, **k))[1])
    _ask_way(0.016, (0, 0, -0.009), (0, 0, 0.010))
    assert len(lines) == 2 and seen and seen[0]["leans_deg"] == 90 and seen[0]["in_the_way"] == []


@pytest.mark.parametrize("beside,up,ang", [(0.004, 0.006, 120), (0.005, 0.006, 0), (0.007, 0.006, 90), (0.007, 0.011, 180), (0.010, 0.011, 300)])
def test_from_beside_the_opening_the_tip_comes_over_the_middle_first(monkeypatch, beside, up, ang):
    """run6, 2 mL vials (inside 7 mm across): the tip hung 5 to 10 mm beside the middle and little over the rim, the next move asked for the place in it: led round the vial, through its wall."""
    monkeypatch.setenv("HOST2_TIP_LINE", "2")
    a = (beside * math.cos(math.radians(ang)), beside * math.sin(math.radians(ang)), up)
    w, off = _ask(0.0045, a, (0, 0, -0.009))
    assert w is not None and w.goals is None and off < 0.0045 - TIP_R + 0.0008, (w and w.info, off)


def test_from_over_the_middle_it_goes_down_as_asked():
    assert _ask(0.0045, (0.0004, 0, 0.010), (0, 0, -0.009))[0] is None
    assert _ask(0.016, (0.007, 0, 0.011), (0, 0, -0.009))[0] is None                          # a bottle's neck: nothing touched, nothing to lead


@pytest.mark.parametrize("value", ["1", "2", "0"])
def test_a_way_found_round_something_else_comes_in_along_the_axis_too(monkeypatch, value):
    """By hand 12-24 19:35: the last arm pose of the straight plan had the other hand in the sash: no line from there; the way then found round it came slanting through the rim, 9 mm beside the middle."""
    monkeypatch.setenv("HOST2_TIP_LINE", value)
    was_out, was_room, n = AR.Finder._mouth_out, _room, []
    block = T.box("/r/block", -1, tuple(RIM + 0.6 * np.array(ASIDE)), (0.03, 0.03, 0.03))
    monkeypatch.setitem(globals(), "_room", lambda inner, tip: was_room(inner, tip) + [block])
    monkeypatch.setattr(AR.Finder, "_mouth_out", lambda self, *a: (n.append(1), None if len(n) <= 2 else was_out(self, *a))[1])
    monkeypatch.setattr(AR.Finder, "_search", lambda self, mv, sc, joints, X, *a, **k: (np.array(X[np.unique(np.linspace(0, len(X) - 1, 24).astype(int))]), {}) if not n[3:] else (None, {}))
    w, off = _ask(0.0045, ASIDE, (0, 0, -0.009))
    assert w is not None
    if value == "0":
        assert not n and off > 0.0045                    # as before: through the glass
    else:
        assert "along its own axis into" in w.info.get("way", "") and off < 0.0045 - TIP_R, (w.info, off)


@pytest.mark.parametrize("a", [(0.0, 0.020, -0.009), (-0.018, 0.004, -0.009)])
@pytest.mark.parametrize("value", ["1", "2"])
def test_from_beside_a_narrow_vial_and_below_its_rim(monkeypatch, a, value):
    """By hand 12-24 19:55 (and 11 of the 35 toppled receivers of run6): the tip beside the vial, under its rim, the release place asked in one move: where it stands right its balls are 2 mm in the glass already, so no mouth was seen and the way went level through it."""
    monkeypatch.setenv("HOST2_TIP_LINE", value)
    w, _off = _ask(0.0040, a, (0, 0, -0.009))
    assert w is not None and "along its own axis into" in w.info.get("way", ""), w and w.info
    monkeypatch.setattr(AR, "MOUTH_MORE_M", 0.002)
    w = _ask_way(0.0040, a, (0, 0, -0.009))
    assert not isinstance(w, tuple) or w[0] is None or "along its own axis" not in w[0].info.get("way", "")          # (what it was before)


@pytest.mark.parametrize("a", [(0.005, 0.0, 0.0005), (0.0, 0.020, -0.009)])
def test_with_the_lift_almost_at_its_top(a):
    """By hand 12-24 20:55 (ester 239, right hand under the hood's sash): the lift stood 2 mm under its top; the solver pressed on against that end, no line out of the vial was found and the tip went through its
    neck.  Waist and arm have room for the 20 mm."""
    w, _off = _ask(0.0045, a, (0, 0, -0.009), room_up=0.001)
    assert w is not None and "along its own axis into" in w.info.get("way", ""), w and w.info


@pytest.mark.parametrize("high", [1.31, 1.318, 1.326])
def test_straight_up_with_the_arm_under_an_edge(high):
    """By hand 12-24 21:12 (ester 239, right hand, tip in the bottle under the hood's sash): the shoulder came up against the edge on the straight way out, 36 mm short, and no way was found: with another bend of the arm the
    same line goes on.  Here the elbow, that comes up from 1.19 to 1.24 m on it."""
    w, off = _ask(0.0062, (0, 0, -0.050), (0, 0, 0.012), over=(0.22, -0.187, high))
    assert w is not None and not w.goals and "along its own axis out of" in w.info.get("way", "") and off < 0.0032, (w and w.info, off)
