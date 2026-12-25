"""four of the first body's looks asked of the H2 Plus' own hand (closes_on, hand_room, tilt_clear, play_room), each with a switch of its own.  The body's own session on its URDF model in a
made-up room of boxes; no simulator."""
import importlib
import math

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
from rua.bodies.unitree_h2plus import around as AW, closes as CL, closing as CG, hand_room as RO, play_room as PR, spec as S, tilt_clear as TC, tilt_room as TR  # noqa: E402
from rua.host2 import bodies as HB, hand_words as HW  # noqa: E402
from rua.skills.regulator import holds as HO  # noqa: E402
from rua.tests.test_around_h2_1222 import R_REF, body, box      # noqa: E402, F401 - body is a fixture

SWITCH = {"closes_on": "HOST2_H2PLUS_KNOB_HOLDS", "hand_room": "HOST2_H2PLUS_BESIDE_ROOM"}
KNOB, OUT = np.array([0.50, -0.20, 1.10]), np.array([-1.0, 0.0, 0.0])      # a knob 40 mm wide and 30 long that stands out of a wall toward the robot


def wall(back=0.015):
    return (box("/World/reg/regulator_knob/a", -1, KNOB, (0.030, 0.040, 0.040)), box("/World/reg/base/b", -1, KNOB + [back + 0.05, 0.0, 0.0], (0.10, 0.30, 0.30)))


def grip(shape, hand="right"):
    return np.asarray(CG.of_hand(CG.grip_from_point(shape), hand), float)


def forward(s, xyz=(0.38, -0.28, 1.15)):
    """The right hand out in front, palm down, its fingers forward (carried it is folded at the chest)."""
    s.act({"control": "move", "hand": "right", "xyz": list(xyz), "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0})
    p, R = s.hand_pose("right")
    assert np.linalg.norm(p - xyz) < 0.01 and R[0, 2] > 0.99
    return s


def turn(ypr):
    return np.asarray(HW.rot_ypr(*ypr), float)


@pytest.mark.parametrize("name", sorted(SWITCH))
def test_without_its_switch_this_body_says_nothing_of_it(monkeypatch, name):
    monkeypatch.delenv(SWITCH[name], raising=False)
    ad = HB.get("unitree_h2plus")
    assert not hasattr(ad, name)
    monkeypatch.setenv(SWITCH[name], "1")
    assert callable(getattr(ad, name)) and hasattr(HB.get("unitree_g1d_dex3"), name)


def test_the_hand_that_points_at_the_wall_closes_on_it_and_the_one_along_it_on_the_knob(body, monkeypatch):
    s = body(*wall())
    fronts = (0.0, 0.010, 0.020)
    at = CL.closes_on(s, "right", "pinch", turn((0, 0, 0)), KNOB, OUT, grip("pinch"), fronts, "regulator_knob")
    assert [set(r) for r in at] == [set(S.FINGERS)] * 3
    assert any(v not in ("it", None) for d, v in at[0].items() if d != "thumb")      # palm down, fingers straight at the wall: with the grip point at the knob's middle they are in it
    along = {w: CL.closes_on(s, "right", "pinch", R, KNOB, OUT, grip("pinch"), HO.FRONTS, "regulator_knob") for w, R in HO._ways(OUT)}
    clean = {w: HO.places(r) for w, r in along.items() if HO.places(r)}
    assert clean, "no way at all ends on the knob alone"
    off = CL.closes_on(s, "right", "pinch", turn((0, 0, 0)), KNOB + [0.0, 0.0, 0.3], OUT, grip("pinch"), (0.10,), "regulator_knob")
    assert set(off[0].values()) == {None}


def test_the_picture_of_the_closed_hand_is_the_fingers_own(body):
    """A second count: the pads by the robot model.  Where a digit is told to end on the knob, its last link comes to the knob's box while the hand closes; where on nothing, it never does."""
    s, hand, shape = body(*wall()), "right", "pinch"
    lo, hi = KNOB - [0.015, 0.020, 0.020], KNOB + [0.015, 0.020, 0.020]
    for _w, R in HO._ways(OUT)[4:]:
        for y, on in zip((0.0, 0.015), CL.closes_on(s, hand, shape, R, KNOB, OUT, grip(shape), (0.0, 0.015), "regulator_knob")):
            Rp, near = R @ R_REF, {d: 9.0 for d in S.FINGERS}
            pp = KNOB + y * OUT - R @ grip(shape) - Rp @ np.asarray(S.GRASP_POINT[hand])
            for u in np.linspace(0.0, 1.0, 21):
                T = s.M.fk({**{n: 0.0 for n in s.rnames}, **s.shape_goal(hand, shape, float(u))})
                R0, p0 = (np.asarray(x)[0] for x in T[S.PALM_LINK.format(side=hand)])
                for d in S.FINGERS:
                    for l, b in s._finder.b["spheres"].items():
                        if l.startswith(f"{hand}_{d}_"):
                            Rl, pl = (np.asarray(x)[0] for x in T[l])
                            c = ((b[:, :3] @ Rl.T + pl) - p0) @ R0 @ Rp.T + pp
                            near[d] = min(near[d], float((np.linalg.norm(np.maximum(0.0, np.maximum(lo - c, c - hi)), axis=1) - b[:, 3]).min()))
            for d in S.FINGERS:
                assert on[d] != "it" or near[d] < 0.0
                assert on[d] is not None or near[d] > -0.003


def test_the_air_round_the_hand_is_the_boxs_distance(body):
    s = body(box("/World/jar", -1, (0.50, -0.20, 1.10), (0.10, 0.10, 0.20)))
    R, g = turn((0, 0, 0)), grip("power")
    X = np.array([[0.50 - 0.05 - d, -0.20, 1.10] for d in np.arange(0.0, 0.30, 0.005)])
    a = RO.room(s, "right", "power", 0.12, R, g, X)
    out = int(np.nonzero(a < 0.0)[0][-1])
    assert a[-1] == pytest.approx(0.02) and (np.diff(a[out:]) >= -1e-6).all()
    i = out + int(np.nonzero((a[out:] > 0.004) & (a[out:] < 0.014))[0][0])
    assert a[i + 1] - a[i] == pytest.approx(0.005, abs=1e-3)                         # straight back from a flat face: as much more air as it went
    one = RO.room(s, "right", "power", 0.12, R, g, X[i:i + 1], {})
    assert one[0] == pytest.approx(a[i], abs=1e-6)
    s.act({"control": "move", "hand": "left", "xyz": [0.35, 0.30, 1.20], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0})
    assert RO.room(s, "right", "power", 0.12, R, g, X[i:i + 1])[0] == pytest.approx(a[i], abs=1e-3)      # the hand alone: where the rest of the robot stands does not count


def test_the_hand_as_it_is_has_the_air_its_links_have(body, monkeypatch):
    s = forward(body(box("/World/jar", -1, (0.80, -0.30, 1.15), (0.10, 0.60, 0.40))))      # its face at x 0.75
    monkeypatch.delenv("HOST2_H2PLUS_PLACE_PLAY", raising=False)
    p, R = s.hand_pose("right")
    assert PR.room(s, "right", p[None], R) is None
    monkeypatch.setenv("HOST2_H2PLUS_PLACE_PLAY", "1")
    a = PR.room(s, "right", p + np.array([[0.005 * i, 0.0, 0.0] for i in range(80)]), R)
    k = int(np.nonzero(a < 0.018)[0][0])
    _mv, sc = s._finder.picture([*s.waist, *s.arm["right"]], AW.qdict(s), AW.root_w(s))
    hand = [i for i, l in enumerate(sc.links) if l.startswith("right_") and l.split("_")[1] in ("hand", *S.FINGERS)]
    now = float(sc.pairs([[s.q[s.idx[n]] for n in [*s.waist, *s.arm["right"]]]], far=0.6)[0][hand][:, ~sc.own].min())
    assert 0 < k and a[k] - a[k + 1] == pytest.approx(0.005, abs=1e-3)
    assert now - 0.005 * k == pytest.approx(a[k], abs=2e-3)                          # so far away now, so much nearer after k steps


def test_a_turn_ends_where_the_hand_meets_the_box_beside_it(body, monkeypatch):
    monkeypatch.setenv("HOST2_H2PLUS_POUR_CLEAR", "1")
    p, _R = forward(s := body()).hand_pose("right")
    tip = s.hand_pose("right", local=(0.0, 0.0, 0.18))[0]
    far = {a: TC.reach(s, "right", (0, 0, a), p, 40.0) for a in (-1, 1)}
    assert all(r["part"] is None and r["deg"] == r["joints"] == pytest.approx(TR.reach(s, "right", (0, 0, a), p, 40.0)) for a, r in far.items()) and far[-1]["deg"] > 20.0
    s = forward(body(box("/World/pump", -1, (tip[0], tip[1] - 0.18, tip[2]), (0.10, 0.20, 0.40))))      # beside the fingertips, to the right of them
    got = {a: TC.reach(s, "right", (0, 0, a), p, 40.0) for a in (-1, 1)}               # the fingers swing to the pump, and away from it
    assert got[-1]["part"].startswith("right_") and got[-1]["thing"] == "pump" and got[-1]["deg"] < got[-1]["joints"] == pytest.approx(far[-1]["joints"], abs=1.5)
    assert got[1]["part"] is None or got[1]["thing"] != "pump" or got[1]["deg"] > got[-1]["deg"]
    monkeypatch.setenv("HOST2_H2PLUS_POUR_CLEAR", "0")
    assert TC.reach(s, "right", (0, 0, -1), p, 40.0) is None and not TC.on()


def test_the_path_of_the_arc_changes_no_answer(body):
    s = body()
    p, _R = s.hand_pose("left")
    got, W = TR.arc(s, "left", np.array([1.0, 0.0, 0.0]), p, 90.0)
    assert W[0][0] == 0.0 and W[-1][0] == got and all(b > a for (a, _), (b, _) in zip(W, W[1:]))
    assert got == TR.reach(s, "left", (1, 0, 0), p, 90.0)


def test_the_pours_line_takes_the_reckoning_only_with_the_bodys_own_switch(monkeypatch):
    from rua.skills.pour import more as PM

    src = importlib.import_module("inspect").getsource(PM.room)
    assert 'getattr(TC, "on", lambda: True)()' in src and not hasattr(importlib.import_module("rua.bodies.unitree_g1d_dex3.tilt_clear"), "on")
