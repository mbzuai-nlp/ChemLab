"""12-23: near starts on the second body (rua/bodies/unitree_h2plus/nearstart.py), without a simulator: its own URDF model in a made-up room; and the empty hand's nearer walking pose."""
import json
import math
import os

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
N = pytest.importorskip("rua.bodies.unitree_h2plus.nearstart")
from rua.bodies.unitree_h2plus import spec as S  # noqa: E402
from rua.bodies.unitree_h2plus.session import R_REF, euler_H  # noqa: E402
from rua.tests.test_around_h2_1222 import _Body, box  # noqa: E402


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")


@pytest.fixture
def body():
    s = _Body(None, None, "/R", objects={}, stations={}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None)
    return s.start([box("/L/bench", -1, (0.80, 0.0, 0.45), (0.6, 1.6, 0.9))])


class _Robot:
    def __init__(self, s):
        self.s = s

    def write_joint_state_to_sim_index(self, position, velocity):
        self.s.q = position[0].numpy().astype(float)


def _root(s):
    return ("here", s.root_R, s.root_p)


def test_the_two_bodies_searches_are_apart():
    from rua.bodies.unitree_g1d_dex3 import nearstart as G
    assert N.N is not G and G.S.__name__.endswith("unitree_g1d_dex3.spec") and G._pads is not N._pads and G.CAP_GRIPS is not N.CAP_GRIPS


def test_the_finger_stands_before_the_key_and_points_at_it(body):
    c, n = np.array([0.55, -0.15, 1.10]), np.array([-1.0, 0.0, 0.0])
    goals = N.before_key(body, c, n, free=("right",), off_m=0.03)
    for g in goals[::4]:
        h = g["hands"]["right"]
        fk = body.M.fk(h["fingers"], ["right_hand_C_MC", "right_index_fingertip"])
        (R0, p0), (_r, t0) = fk["right_hand_C_MC"], fk["right_index_fingertip"]
        tip = h["p"] + h["R"] @ (R0[0].T @ (t0[0] - p0[0]))
        assert np.allclose(tip, c + 0.03 * n, atol=1e-6) and np.allclose(h["R"][:, 2], -n, atol=1e-6) and np.isclose(np.linalg.det(h["R"]), 1.0)


def test_a_posture_before_a_key_is_found_and_set(body):
    goals = N.before_key(body, np.array([0.55, -0.15, 1.15]), np.array([-1.0, 0.0, 0.0]), free=("right",))
    info = {}
    got = N.postures(body, goals, [_root(body)], limit_s=60.0, info=info)
    assert got, info
    body.robot = _Robot(body)
    tick, body._tick = body._tick, lambda *a, **k: None
    try:
        N.take_pose(body, got[0], "near2")
    finally:
        body._tick = tick
    R, p = N.palm(body, "right")
    h = got[0]["goal"]["hands"]["right"]
    assert np.linalg.norm(p - h["p"]) < 0.004 and np.linalg.norm(R - h["R"]) < 0.05
    assert np.allclose(body.q, body.q_cmd) and body.hand["right"]["shape"] == "point"


def test_every_door_pose_is_well_formed_and_reached(body):
    t = N.table()
    assert t["body"] == "unitree_h2plus" and {"flammables_cabinet", "acids_cabinet", "gas_cabinet_flammable", "fridge_4c"} <= {e["unit"] for e in t["parts"]}
    for e in t["parts"]:
        assert set(e) >= {"class", "unit", "to", "base", "hand", "xyz", "ypr", "back", "search_m", "shape", "from"} and (e["shape"] == "open" or e["shape"] in S.SHAPE_Q)
        gs = N.at_part(body, e, (body.RA, body.oA))
        if e.get("tip"):                                    # a finger before a key: the tip off the face, not the grip point on it
            h = gs[0]["hands"][e["hand"]]
            assert np.allclose(h["p"] + h["R"] @ N._TIP[e["hand"]](body.M), np.array(e["xyz"]) + e["search_m"][0] * np.array(e["back"]), atol=1e-6)
            continue
        R, p = N.frame_of(body, e["hand"], gs[0]["hands"][e["hand"]])
        assert np.allclose(p, e["xyz"], atol=1e-6) and np.allclose(R, euler_H(*e["ypr"]), atol=1e-6)


def test_a_low_handle_is_reached_with_bent_legs_and_the_stance_goes_back(body):
    s = _Body(None, None, "/R", objects={}, stations={}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None).start([box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2))])
    e = next(e for e in N.table()["parts"] if e["unit"] == "flammables_cabinet" and e["to"] == "open")
    root = ("here", s.root_R, s.root_p)
    got = N.postures(s, N.at_part(s, e, (s.RA, s.oA)), [root], limit_s=60.0, gap_m=0.0015)
    assert got and got[0]["height_m"] == e["height_m"] and np.allclose(got[0]["root"][2], root[2])
    s.robot, h0, q0 = _Robot(s), s.h_cmd, s.q.copy()
    N.take_pose(s, got[0], "near2")
    R, p = s._hand_meas(e["hand"])[1] @ R_REF.T, s._hand_meas(e["hand"])[0]
    assert abs(s.h_cmd - 0.96) < 1e-6 and np.linalg.norm(p - e["xyz"]) < 0.06 and np.allclose(R, euler_H(*e["ypr"]), atol=0.05)
    assert np.allclose(s.root_p[:2], root[2][:2], atol=1e-6)          # the feet have not moved
    s.tgt = q0
    assert abs(s.h_cmd - h0) < 1e-9


def test_the_hand_opens_round_a_standing_item_by_a_recorded_grip(body):
    grips = json.load(open(os.path.join(os.path.dirname(N.__file__), "grips.json")))["grips"]
    g = next(g for g in grips if g["hand"] == "right" and g["shape"] in ("tripod", "nip", "tip"))
    goals = N.around_item(body, np.eye(3), np.array([0.60, -0.15, 0.905]), [g], ["/L/none"], yaws=12)
    assert goals and all(abs(np.linalg.det(h["R"]) - 1.0) < 1e-6 for x in goals for h in x["hands"].values())
    a = goals[0]["hands"]["right"]                          # the item stands in the palm as the grip says, but for the lift
    at = a["p"] + a["R"] @ np.array(g["item_in_palm"]["p"])
    assert np.linalg.norm(at - (0.60, -0.15, 0.905 + goals[0]["lift_mm"] * 1e-3)) < N.THUMB_OFF_M + 1e-6          # .. and the thumb's few mm


def test_the_way_back_is_along_the_fingers():
    R = euler_H(0.0, 0.0, 0.0) @ R_REF
    b = dict(N.ways_back({"hands": {"right": {"R": R}}}))
    assert np.allclose(b["back"], (-1.0, 0.0, 0.0), atol=1e-6)


def test_the_opening_of_a_thin_nip():
    assert -1.0 < N.nip_value(0.0118) < 0.0 and N.nip_value(0.02) == -1.0


def test_a_move_that_fits_and_one_that_does_not(body):
    R = euler_H(0.0, 0.0, 0.0)
    p, _ = body._hand_meas("right")
    w = lambda x: body.RA @ np.array(x, float) + body.oA   # noqa: E731
    assert N.fits(body, "right", body.RA @ R, w((0.45, -0.20, 1.10))) == ""
    assert "bench" in N.fits(body, "right", body.RA @ R, w((0.58, -0.20, 0.84)))
    assert N.fits(body, "right", body.RA @ R, w((1.60, -0.20, 1.20))) == "out of reach"


def test_a_way_through_several_poses(body):
    R, w = body.RA @ euler_H(0.0, 0.0, 0.0), lambda x: body.RA @ np.array(x, float) + body.oA
    free = [(R, w((0.45, -0.20, z))) for z in (1.20, 1.15, 1.10)]
    assert N.through(body, "right", free[0], free) == ("", 3)
    why, at = N.through(body, "right", free[0], free + [(R, w((0.58, -0.20, 0.84)))])
    assert "bench" in why and at == 3


# ---- the empty hand on the walk
def _adapter():
    from rua.host2.bodies import H2Plus
    ad = H2Plus.__new__(H2Plus)
    from rua.bodies.unitree_h2plus import session as SM
    ad.S, ad.SM = S, SM
    return ad


def test_an_empty_hand_goes_nearer_where_a_door_stands_open():
    # the leaf of the open fridge as it stands: beside the right hand, at its height (12-22: the finger met it at (0.144, -0.326, 0.824))
    s = _Body(None, None, "/R", objects={}, stations={}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None)
    s.start([box("/L/leaf", -1, (0.30, -0.335, 0.95), (0.60, 0.03, 0.9))])
    from rua.bodies.unitree_h2plus import around as AW
    ad, q = _adapter(), s.q_cmd.copy()
    was = AW.room_at(s, q, None)
    g, more = ad._empty_pose(s, "right", q, None)
    assert was < 0.01 and AW.room_at(s, g, None) > 0.01 and s._reach_x_model("right", g) <= S.TUCK_X_MAX_M
    left = [s.idx[n] for n in s.arm["left"]]
    assert np.allclose(g[left], q[left]) and set(more) == {"right_empty"}
    assert s._margin(s._com_model(g)) > 0.0


def test_what_stands_beside_the_way_in_is_seen_too():
    # a door's handle that the hand passes on the last half metre; at the station itself, and where the body stands now, the hand is free of it (12-23: lab 4's fridge)
    from rua.bodies.unitree_h2plus import around as AW
    x0 = S.BASE_V_DEFAULT_M + S.FOOT_X_M[1]
    at = {"there": {"facing_yaw": 0.0, "origin_xy": (1.5 + x0, 0.0)}}
    s = _Body(None, None, "/R", objects={}, stations=at, base_xy=(0.0, 0.0), base_yaw=0.0, station=None)
    s.start([box("/L/handle", -1, (1.15, 0.33, 0.85), (0.05, 0.05, 0.3))])
    ad, q = _adapter(), s.q_cmd.copy()
    assert AW.room_at(s, q, "there") > 0.01 and AW.room_at(s, q, None) > 0.01
    way = [0.02 * i for i in range(26)]
    assert min(AW.rooms_at(s, [q], "there", b)[0] for b in way) < 0.01
    g, more = ad._empty_pose(s, "left", q, "there")
    assert set(more) == {"left_empty"} and min(AW.rooms_at(s, [g], "there", b)[0] for b in way) > 0.0


def test_a_thin_handle_between_two_places_looked_at_is_seen():
    from rua.bodies.unitree_h2plus import around as AW
    x0 = S.BASE_V_DEFAULT_M + S.FOOT_X_M[1]
    s = _Body(None, None, "/R", objects={}, stations={"there": {"facing_yaw": 0.0, "origin_xy": (1.5 + x0, 0.0)}}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None)
    s.start([])
    q, way = s.q_cmd.copy(), [0.01 * i for i in range(51)]
    seen = 0
    for x in np.arange(1.30, 1.42, 0.02):
        s.stage_boxes = None
        s.start([box("/L/handle", -1, (float(x), 0.30, 0.85), (0.02, 0.02, 0.3))])
        least = min(AW.rooms_at(s, [q], "there", b)[0] for b in way)
        if least < 0.0:
            seen += 1
            assert _adapter()._empty_pose(s, "left", q, "there")[1], x
    assert seen >= 3


def test_an_empty_hand_with_room_stays_as_it_is():
    s = _Body(None, None, "/R", objects={}, stations={}, base_xy=(0.0, 0.0), base_yaw=0.0, station=None).start([box("/L/far", -1, (3.0, 0.0, 1.0), (0.2, 0.2, 0.2))])
    q = s.q_cmd.copy()
    g, more = _adapter()._empty_pose(s, "right", q, None)
    assert g is q and more == {}
