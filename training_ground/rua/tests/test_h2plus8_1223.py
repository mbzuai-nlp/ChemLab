"""what the H2 Plus answers beside a cap: both hands at once (both_hands.py, HOST2_WALL_FREE), a held cap over the mouth (held_over.py, HOST2_CAP_OVER), room to open (let_go.py,
HOST2_LET_GO_ROOM).  The body's own robot model in a made-up room of boxes, no simulator."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
from rua.bodies._twohand import roomshapes as RS  # noqa: E402
from rua.bodies.unitree_h2plus import around as AW, both_hands as BH, closing as CL, held_over as HO, let_go as LG, spec as S  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.tests.test_around_h2_1222 import _Body, box  # noqa: E402

BENCH = box("/r/bench/a", -1, (0.60, 0.0, 0.45), (0.5, 1.6, 0.9))
BOTTLE = [box("/r/bottle/a", 0, (0.50, 0.0, 0.98), (0.05, 0.05, 0.16)), box("/r/bottle_cap/a", 1, (0.50, 0.0, 1.075), (0.036, 0.036, 0.03))]


@pytest.fixture
def body(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")

    def made(*more):
        s = _Body(None, None, "/R", objects={}, stations={}).start([])
        room = RS.RoomShapes.of_rows([BENCH, *BOTTLE, *more], ["/r/bottle", "/r/bottle_cap"], [(np.eye(3), np.zeros(3))] * 2, ())
        s._finder = AW.AR.Finder(AW.body_of(s.M), lambda: room, name=lambda p: p.split("/")[-1], log=s.log)
        s.wc, s.name_of_path = types.SimpleNamespace(hands=False, root="/R"), lambda p: p.split("/")[-1]
        return s
    return made


def cand(h, shape, z, yaw, roll, wide, kind, way="palm sideways"):
    sg = 1.0 if h == "left" else -1.0
    R = np.array(HW.rot_ypr(yaw, 0.0, sg * roll))
    return dict(hand=h, shape=shape, R=R, p=np.array([0.5, 0.0, z]) - R @ np.array(CL.of_hand(CL.grip_from_point(shape), h)), wide_m=wide, kind=kind, way=way, yaw=yaw, z=z, ypr=(yaw, 0.0, sg * roll), off=0.0)


def palm_at(s, q, h):
    """(place of the grasp point, rotation of the hand) that these joints give, action frame."""
    T, _ = BH.NS.View(s).fk({**AW.qdict(s), **q})
    R, p = T[S.PALM_LINK.format(side=h)]
    Rp, pb = s._pelvis_R(), s._pelvis_b()
    return pb + Rp @ (p + R @ np.asarray(S.GRASP_POINT[h], float)), Rp @ R @ BH.R_REF.T


def test_a_wall_beside_the_vessel_takes_the_room_of_the_hand_on_that_side(body):
    cs = [cand(h, "power", 1.0, 0.0, -90.0, 0.05, "wall") for h in ("left", "right")]
    s = body()
    paths = BH.paths_of(s, ("bottle", "bottle_cap"))
    assert set(paths) == {"/r/bottle", "/r/bottle_cap"} and BH.alone(s, cs, paths).tolist() == [True, True]
    s = body(box("/r/shield/a", -1, (0.50, 0.09, 1.10), (0.40, 0.01, 0.40)))
    assert BH.alone(s, cs, BH.paths_of(s, ("bottle", "bottle_cap"))).tolist() == [False, True]


def test_both_hands_stand_where_the_pair_says(body):
    s = body()
    cap = [cand(h, "tripod", 1.075, y, 0.0, 0.036, "cap", "palm down") for h, y in (("left", -60.0), ("right", 60.0))]
    wall = [cand(h, "power", 1.0, y, -90.0, 0.05, "wall") for h, y in (("left", -60.0), ("right", 60.0))]
    r = BH.look(s, cap, wall, BH.paths_of(s, ("bottle", "bottle_cap")), (0.5, 0.0), limit_s=120.0)
    assert {(cap[i]["hand"], wall[j]["hand"]) for i, j, *_x in r["pairs"]} == {("left", "right"), ("right", "left")}      # the two sides are each other's mirror
    for i, j, gap, deg, _who in r["pairs"]:
        assert gap > 10.0 and deg > 60
    q, why = BH.two_moves(s, wall[1], cap[0], BH.paths_of(s, ("bottle", "bottle_cap")))
    assert why == ""
    for c in (wall[1], cap[0]):
        p, R = palm_at(s, q, c["hand"])
        assert np.linalg.norm(p - c["p"]) < 0.002 and np.linalg.norm(R - c["R"]) < 0.03
    assert BH.two_moves(s, dict(wall[1], p=np.array([2.0, 0.0, 1.0])), cap[0], ())[1] == "out of reach"


def test_the_fingers_have_room_up_to_the_wall(body):
    R = np.array(HW.rot_ypr(0.0, 0.0, 90.0))                                   # a right hand, palm to the left: thumb above .. the fingers' tips forward
    at = np.array([0.45, 0.0, 1.30])
    free = LG.room(body(), "right", at, R, "pinch", 0.02, ("bottle", "bottle_cap"))
    assert free["mm"] == free["most"] == round(1e3 * S.APERTURE_TABLE["pinch"][0]) and free["met"] is None and free["open"]
    s = body()
    tips = max((float(p[1]) for p in _tips(s, "right", at, R)), default=0.0)
    s = body(box("/r/tower/a", -1, (0.50, tips + 0.012 + 0.05, 1.30), (0.40, 0.10, 0.40)))
    near = LG.room(s, "right", at, R, "pinch", 0.02, ("bottle", "bottle_cap"))
    assert near["mm"] is None or near["mm"] < free["mm"]
    assert LG.room(body(), "right", at, R, "point", 0.02) is None                # (no opening of its own)


def _tips(s, h, at, R):
    """Ends of the fingers' balls of the hand closed to 20 mm at that place, action frame."""
    b = BH._balls(s, h, "pinch", 0.02, 1.0)
    Rh = R @ BH.R_REF
    return [at + Rh @ (np.asarray(x[:3], float) - np.asarray(S.GRASP_POINT[h], float)) + np.array([0.0, float(x[3]), 0.0]) for x in b]


def test_a_cap_that_lies_over_in_the_hand_comes_upright_over_the_mouth(body):
    s = body()
    h = "right"
    s.q_cmd[[s.idx[n] for n in s.arm[h]]] = [AW.arm_at(s, h, (0.45, -0.10, 1.25), np.array(HW.rot_ypr(0.0, 0.0, 90.0)) @ BH.R_REF, s.arm[h])[n] for n in s.arm[h]]
    s._tick()
    ph, Rh = s.hand_pose(h)
    assert np.linalg.norm(ph - np.array([0.45, -0.10, 1.25])) < 0.003
    goal, paths = np.array([0.50, 0.0, 1.11]), BH.paths_of(s, ("bottle_cap",))
    got, of, room = HO.look(s, h, ph, (0.0, 0.0, 1.0), goal, paths, level=True)
    assert got and of == len(HO.TURNS) and 0 < room <= of
    lean = math.radians(40.0)
    got, _of, _room = HO.look(s, h, ph, (math.sin(lean), 0.0, math.cos(lean)), goal, paths)
    if got:
        up = got[0][1] @ np.array([math.sin(lean), 0.0, math.cos(lean)])
        assert up[2] > 0.999
    assert not hasattr(HO, "take")                                              # (its table of grips is the other hand's)


def test_the_quicker_gap_is_the_same_gap(body):
    s = body()
    cap = [cand("left", sh, 1.075, y, r, 0.036, "cap", w) for sh in ("pinch", "tip") for y in (-60.0, 0.0, 45.0) for r, w in ((0.0, "palm down"), (-90.0, "palm sideways"))]
    wall = [cand("right", "power", z, y, -90.0, 0.05, "wall") for y in (-30.0, 0.0, 60.0) for z in (0.95, 1.0)]
    a, b = BH.Apart(BH.Here(s), cap, wall, (0.5, 0.0)), BH.Apart.__mro__[1](BH.Here(s), cap, wall, (0.5, 0.0))
    for i in range(len(cap)):
        for j in range(len(wall)):
            assert a.gap(i, j) == pytest.approx(b.gap(i, j), abs=1e-6)


def test_a_tube_that_leans_in_the_hand_is_set_upright(body, monkeypatch):
    from rua.host2 import bodies as BO
    from rua.host2.room.carry import R2q, q2R
    s = body()
    B, h, put = BO.H2Plus.__new__(BO.H2Plus), "right", []
    B.S, B.SM = S, __import__("rua.bodies.unitree_h2plus.session", fromlist=["x"])
    monkeypatch.setattr(B, "from_action", lambda ses, p: ses.RA @ np.asarray(p, float) + ses.oA, raising=False)

    def joints(ses, q, cmd):
        ses.q_cmd[:], ses.q[:] = cmd, q
    monkeypatch.setattr(B, "_set_joints", joints, raising=False)
    monkeypatch.setattr(B, "_ticks", lambda ses, n: ses._tick(), raising=False)
    s.q_cmd[[s.idx[n] for n in s.arm[h]]] = [AW.arm_at(s, h, (0.40, -0.20, 1.25), np.array(HW.rot_ypr(0.0, 0.0, 90.0)) @ BH.R_REF, s.arm[h])[n] for n in s.arm[h]]
    s._tick()
    grip = s.hand_pose(h)[0]
    lean = np.array(HW.rot_ypr(0.0, 4.0, 3.0))                                   # a tube, 5 deg askew, held 60 mm over its foot
    foot = s.RA @ grip + s.oA - lean @ np.array([0.0, 0.0, 0.06])
    before = s._hand_model(h, s.q, S.GRASP_POINT[h])[:2]
    r = B.straighten(s, "tube", h, [*foot, *R2q(lean)], lambda p: put.append(p))
    assert r["ok"] and 4.5 < r["turned_deg"] < 5.5 and len(put) == 1
    p, R = np.array(put[0][:3]), q2R(put[0][3:7])
    assert R[2, 2] > math.cos(math.radians(0.3))
    assert np.linalg.norm(p + R @ np.array([0.0, 0.0, 0.06]) - (s.RA @ grip + s.oA)) < 0.002      # it stays where it is held
    after = s._hand_model(h, s.q, S.GRASP_POINT[h])[:2]
    assert np.linalg.norm(after[0] - before[0]) < 0.002                          # and so does the hand
    assert B.straighten(s, "tube", h, put[0], lambda p: put.append(p))["ok"]


def test_how_far_the_hand_is_off_a_leaf_and_how_low_its_closed_fingers_end(body):
    from rua.host2 import bodies as BO
    s, h, at = body(), "right", np.array([0.42, -0.10, 1.25])
    s.q_cmd[[s.idx[n] for n in s.arm[h]]] = [AW.arm_at(s, h, at, np.array(HW.rot_ypr(0.0, 0.0, 90.0)) @ BH.R_REF, s.arm[h])[n] for n in s.arm[h]]
    s._tick()
    b = BO.H2Plus.hand_balls(None, s, h)
    d = np.linalg.norm(b[:, :3] - at, axis=1) - b[:, 3]
    assert b.shape[1] == 4 and 0.0 < d.min() < 0.05 and d.max() < 0.20           # the hand is round its grasp point, no arm in it
    tip = max(float(s._body_b(f"{h}_{f}_fingertip")[1][0]) if f"{h}_{f}_fingertip" in s.bidx else 0.0 for f in ("index", "middle"))
    assert tip == 0.0 or abs(float((b[:, 0] + b[:, 3]).max()) - tip) < 0.02
    low = CL.ends_shut()
    assert all(v > 0 for v in low.values()) and low["pinch"] >= CL._ends_below("pinch", 1.0)[1]


def test_an_open_nip_stands_round_a_tube_end(body):
    from rua.bodies.unitree_h2plus import nearstart as NE
    s, face = body(), np.array([0.60, -0.10, 1.00])
    for ax in (np.array([0.0, 0.0, 1.0]), np.array([-math.sin(0.4), 0.0, math.cos(0.4)])):
        got = NE.around_tube(s, face, ax, 0.0032, "tube_in")
        assert {next(iter(g["hands"])) for g in got} == {"left", "right"}
        for g in got:
            (h, w), = g["hands"].items()
            shut = NE.shape_q(h, "nip", NE.Session.s_of_opening("nip", 0.0032))
            wide, mid = NE._pads(s, h, shut, "nip")
            assert np.linalg.norm(w["p"] + w["R"] @ mid - (face + 0.036 * ax)) < 0.002 and wide < 0.004       # closed, the pads meet on the tube, 36 mm from its nut's face
            assert NE._pads(s, h, w["fingers"], "nip")[0] > 0.018                                              # open, it is well inside


def _bar(s, side, u, at, half):
    """A bar that does not move, across the line u, its middle at `at` along it: what it does to a pad that is in it, as a spring; the hand of the stand-in follows its targets exactly."""
    def force(sd, f, minus=None):
        if sd != side or f not in ("thumb", "index"):
            return np.zeros(3)
        q = float(s._pad(sd, f) @ u) - at
        return math.copysign(2000.0 * (half - abs(q)), q) * u if abs(q) < half else np.zeros(3)
    return force


def test_the_hand_goes_to_where_the_thumb_presses_on_a_bar_that_stands(body, monkeypatch):
    from rua.bodies.unitree_h2plus import close_on as CO
    from rua.bodies.unitree_h2plus.session import Session
    s, h = body(), "right"
    s.q_cmd[[s.idx[n] for n in s.arm[h]]] = [AW.arm_at(s, h, (0.42, -0.10, 1.25), np.array(HW.rot_ypr(0.0, 0.0, 90.0)) @ BH.R_REF, s.arm[h])[n] for n in s.arm[h]]
    for n, v in Session.shape_goal(None, h, "pinch", Session.s_of_opening("pinch", 0.018)).items():
        s.q_cmd[s.idx[n]] = v
    s._tick()
    a, b = s._pad(h, "thumb"), s._pad(h, "index")
    wide = float(np.linalg.norm(b - a))
    u, half = (b - a) / wide, 0.0065
    at = float(b @ u) - half + 0.0004                                            # the index finger is on the bar, the thumb off its other side
    gap = wide - 2 * half
    s.finger_cmd, s._drive_fingers = {"left": False, "right": False}, lambda *x, **k: (1, {}, False)
    monkeypatch.setattr(s, "_grp_force", _bar(s, h, u, at, half), raising=False)
    monkeypatch.setattr(s, "_finger_contact", lambda sd: {f: bool(np.linalg.norm(s._grp_force(sd, f)) > S.TOUCH_N) for f in S.FINGERS}, raising=False)
    goal = Session.shape_goal(None, h, "pinch", 1.0)
    assert 0.003 < gap < 0.007 and set(CO.on_part(s, h)) == {"index"}
    r = CO.close(s, h, "pinch", goal, {"index": None})
    assert r["part"] and r["why"] == "both" and 1e3 * gap - 1.0 < r["moved_mm"] < 1e3 * gap + 2.5, (r, gap)
    assert set(CO.on_part(s, h)) == {"thumb", "index"}
    assert CO.fixed(s, h, "pinch", goal) is None                                 # both on it: nothing to do
    monkeypatch.setattr(s, "_grp_force", lambda *x: np.zeros(3), raising=False)
    assert CO.fixed(s, h, "pinch", goal) is None                                 # on nothing: as before


def test_the_hand_feels_when_it_closes_for_the_next_stroke(monkeypatch):
    """turn(regrip=True): with HOST2_CLOSE_AT_TOUCH every further closing feels (as the G1-D's since 12-22), with HOST2_CLOSE_ON it goes on until both sides press; without, as before."""
    from rua.bodies.unitree_h2plus import regrip as RG
    from rua.tests.test_h2plus_1222 import H, _gripping
    a, got = {"hand": H, "axis": [0, 0, 1], "angle_deg": -450.0, "speed_deg_s": 60.0}, {}
    for touch, on in ((False, "0"), (True, "0"), (True, "1")):
        monkeypatch.setenv("HOST2_CLOSE_ON", on)
        ses, felt, more = _gripping(), [], []
        ses.AT_TOUCH, ses.met, drive = touch, {"index": "cap"}, ses._drive_fingers
        ses._drive_fingers = lambda side, goal, speed=None, **k: (felt.append(k.get("feel", False)), drive(side, goal, speed=speed))[1]
        monkeypatch.setattr(RG.CO, "go", lambda s, side, shape, goal, met: more.append((shape, dict(met))) or {"steps": 7})
        r = RG.turn(ses, a, 0.0)
        assert r["status"] == "reached" and r["grips"] > 1
        assert felt == [False, touch] * (r["grips"] - 1)                         # opens, closes ...
        assert more == ([("tripod", {"index": "cap"})] * (r["grips"] - 1) if on == "1" else [])
        got[touch, on] = (r["steps"], r["turned_deg"], r["grips"])
    assert got[True, "1"][0] == got[False, "0"][0] + 7 * (got[False, "0"][2] - 1) and got[True, "1"][1:] == got[False, "0"][1:]
