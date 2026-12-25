"""settings that were made on the first body do the same on the second one (rua/bodies/unitree_h2plus): its own numbers, the same setting; off, nothing of it is there."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
from rua.bodies.unitree_h2plus import closing as C  # noqa: E402
from rua.bodies.unitree_h2plus.session import R_REF, euler_H  # noqa: E402
from rua.host2 import bodies as BD  # noqa: E402
from rua.tests.test_around_h2_1222 import _Body, box  # noqa: E402

BENCH, TOP = box("/L/bench", -1, (0.75, 0.0, 0.45), (0.7, 1.8, 0.9)), 0.90
ASK = ("HOST2_RACK_FACT", "HOST2_PICK_TURN", "HOST2_PICK_BESIDE", "HOST2_PLACE_TURN", "HOST2_TIP_HAND_AT", "HOST2_REACH_GRIP")


@pytest.fixture
def h2(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    for k in ASK:
        monkeypatch.setenv(k, "1")
    return BD.H2Plus(), lambda *rows: _Body(None, None, "/R", objects={}, stations={}).start(list(rows))


def rows(hand, *kk, way="pitch 15"):
    _w, p, r = next(w for w in C.ways_of(hand) if w[0] == way)
    return [(k, C.of_hand(C.grip_from_point(k), hand), euler_H(0.0, p, r)) for k in kk]


@pytest.mark.parametrize("way", ["palm down", "pitch 15", "pitch 45", "palm sideways"])
@pytest.mark.parametrize("hand", ["left", "right"])
def test_the_quick_look_stops_where_the_hand_meets_the_bench(h2, hand, way):
    ad, body = h2
    s = body(BENCH)
    zz = list(np.arange(TOP + 0.14, TOP, -0.002))
    y = 0.25 if hand == "left" else -0.25
    got = ad.low_clear(s, hand, (0.55, y), zz, rows(hand, "tripod", "pinch", "tip", way=way), 0.03)
    for k, z in zip(("tripod", "pinch", "tip"), got):
        if k in C.LOW_MM:                                    # the maker's meshes: closing.LOW_MM; the finder's balls reach a few mm further, closing brings a finger end a little lower
            assert z is not None and -3 <= 1e3 * (z - TOP) - C.LOW_MM[k][way] <= 25, (k, z, C.LOW_MM[k][way])


def test_the_quick_look_sees_a_wall_and_leaves_the_thing_out(h2):
    ad, body = h2
    thing, wall = box("/L/bottle", -1, (0.55, -0.25, 0.95), (0.03, 0.03, 0.10)), box("/L/wall", -1, (0.55, -0.285, 1.0), (0.30, 0.01, 0.20))
    zz = list(np.arange(1.08, 0.95, -0.002))
    ask = lambda s, **kw: ad.low_clear(s, "right", (0.55, -0.25), zz, rows("right", "tripod"), 0.03, **kw)[0]      # noqa: E731
    free, by_wall = ask(body(BENCH, thing), skip=("bottle",)), ask(body(BENCH, thing, wall), skip=("bottle",))
    assert free is not None and free < 0.96 and by_wall is not None and by_wall > free + 0.05          # the wall is 0.20 m high, 25 mm beside the thing
    assert ask(body(BENCH, thing), skip=("bottle",), over=True) is not None and ask(body(BENCH, thing), skip=("bottle",), opens={"tripod": 0.06}) is not None


def test_a_move_is_asked_and_not_made(h2):
    ad, body = h2
    wall = box("/r/wall", -1, (0.42, -0.23, 1.12), (0.20, 0.02, 0.30))
    R = euler_H(0.0, 30.0, 0.0) @ R_REF
    s = body()
    q = s.q_cmd.copy()
    assert ad.would(s, "right", (0.42, -0.42, 1.12), R) == {"free": True, "why": None}
    far = ad.would(s, "right", (1.6, -0.42, 1.12), R)
    assert far["free"] is False and far["why"] == "IK_UNREACHABLE" and far["mm"] > 100 and np.array_equal(q, s.q_cmd) and s.only_ask is False
    s = body(wall)
    inside = ad.would(s, "right", (0.42, -0.24, 1.12), R)
    assert inside["free"] is False and inside["why"] == "goal_inside" and "wall" in inside["thing"] and inside["part"].startswith("right_")
    assert ad.stands_clear(s, "right", (0.42, -0.42, 1.12), R) and not ad.stands_clear(s, "right", (0.42, -0.24, 1.12), R)
    assert ad.stands_clear(s, "right", (0.42, -0.24, 1.12), R, ("wall",)) and not ad.stands_clear(s, "right", (1.6, -0.42, 1.12), R)
    p, Rm = s.hand_pose("right")
    assert ad.would(s, "right", p, Rm)["free"] and np.allclose(s.to_action(s.RA @ p + s.oA), p)


def test_off_this_body_says_nothing_of_it(h2, monkeypatch):
    ad, body = h2
    for k in ASK:
        monkeypatch.setenv(k, "0")
    s = body(BENCH)
    assert ad.low_clear(s, "right", (0.55, -0.25), [1.0], rows("right", "tripod"), 0.03) is None
    assert not any(hasattr(ad, k) for k in ("would", "stands_clear")) and not any(hasattr(C, k) for k in ("meets", "ends_below", "under_top", "CAP_WAYS"))


# ------------------------------------------------------------------------------------------------ closing.py
def test_where_this_hands_digits_meet_a_cap(h2):
    from rua.skills import _levels as L
    hold = lambda k, pitch, wide, high: [o for o, r in C.meets(k, wide, high, tuple(C.up_in_hand(pitch, 0.0)))["rows"].items() if L.holds(r, high)[0]]      # noqa: E731
    big, small = hold("tripod", 38.0, 48.0, 27.0), hold("nip", 30.0, 11.8, 7.0)
    assert 0 in big and max(big) <= 6                        # as it had them: a GL45 cap turned off with the grip point at the cap's middle (evidence_91)
    assert 0 in small and small == list(range(min(small), max(small) + 1))
    assert C.meets("nip", 58.0, 27.0, (0.0, 0.0, 1.0)) is None                                                                              # it does not open that wide
    assert [w[0] for w in C.CAP_WAYS if w[0] not in [x[0] for x in C.WAYS]] == ["pitch 25", "pitch 35"]


def test_over_a_thing_and_under_the_grip_point(h2):
    assert C.under_top("tripod", "palm sideways", 0.02) is None
    assert 0.05 < C.under_top("tripod", "palm down", 0.02) < 0.09 and C.under_top("tripod", "palm down", 0.04) <= C.under_top("tripod", "palm down", 0.02)
    th, fi = C.ends_below("tripod", 40)
    assert 0 < th < 40 and 0 <= fi < 40
    low = {k: v["palm down"] for k, v in C.low_table().items()}
    assert all(C.ends_below(k, w)[0] <= low[k] + 20 for k, w in (("tripod", 40), ("tip", 15), ("nip", 12)))


# ------------------------------------------------------------------------------------------------ session.py
class _Bottle:
    """This body's own-bottle rule on made-up readings: one open bottle, its cap in the right hand (as Rig of test_own_bottle_1223.py on the first body)."""

    def __init__(self, on_thread):
        from rua.bodies.unitree_h2plus import session as SM, spec as S
        s = self.s = SM.Session.__new__(SM.Session)
        self.pose = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        thing = lambda get: types.SimpleNamespace(data=types.SimpleNamespace(root_link_pose_w=types.SimpleNamespace(torch=get)))      # noqa: E731
        s.onames, s.objects = ["b", "b_cap"], {"b": (thing(None), "/W/b"), "b_cap": (thing(None), "/W/b_cap")}
        s.gripped, s.wc = {"right": "b_cap", "left": None}, types.SimpleNamespace(pairs=lambda: [])
        s.cl = {(h, g): [i + 7 * (h == "left")] for h in ("right", "left") for i, g in enumerate(("palm", "forearm") + S.FINGERS)}
        s.mat, s.onet, s.cap_on_thread, self.c0 = np.zeros((14, 2, 3)), np.zeros((2, 3)), on_thread, {}

    def step(self, monkeypatch, x=0.0, tilt=0.0, n=0.0, n_cap=0.0):
        from rua.bodies.unitree_h2plus import session as SM
        a = math.radians(tilt) / 2
        monkeypatch.setattr(SM, "_np", lambda _v: np.array([[x, 0.0, 0.0, math.sin(a), 0.0, 0.0, math.cos(a)]]))
        self.s.mat[:], self.s.onet[:] = 0.0, 0.0
        self.s.mat[self.s.cl[("right", "ring")], 0], self.s.onet[1] = [n, 0, 0], [n_cap, 0, 0]
        return self.s._own_bottle(self.c0)


def test_a_loose_cap_stops_at_its_own_bottle_when_that_goes(monkeypatch):
    b = _Bottle(lambda cap: False)
    assert b.step(monkeypatch) is None and b.step(monkeypatch, n=4.5) is None
    i = b.step(monkeypatch, x=0.004, n=4.5)
    assert i["contact_with"] == "b" and i["contact_on"] == "right hand's ring" and i["contact_by"] == "right" and "gone 4 mm and 0 deg" in b.s._contact_msg(i)
    b = _Bottle(lambda cap: False)
    assert b.step(monkeypatch) is None and b.step(monkeypatch, tilt=3.5, n_cap=1.0)["contact_on"] == "held b_cap"
    b = _Bottle(lambda cap: False)
    assert b.step(monkeypatch) is None and b.step(monkeypatch, x=0.05) is None                                   # it goes and nothing of this hand is at it
    b = _Bottle(lambda cap: True)
    assert all(b.step(monkeypatch, x=x, n=9.0) is None for x in (0.0, 0.01, 0.05))                                # on its thread it goes with the hand
    assert type(b.s).cap_on_thread is None


def test_the_line_in_the_reply_and_in_the_text(h2, monkeypatch):
    from rua.bodies.unitree_g1d_dex3.manual import LINE_WORDS
    from rua.bodies.unitree_h2plus import manual as MA
    ad, body = h2
    s = body()
    s.stations = {"bench": {"origin_xy": (0.5, 1.0), "direction_xy": (0.0, -1.0), "facing_yaw": 0.0}}
    s.base = [0.1, 1.25, 0.0]
    out = {"message": "at bench"}
    s._say_where("bench", out)
    assert out["message"] == "at bench; the robot stands 0.25 m to the left of the middle of bench's line"
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_LINE_WORDS", on)
        assert (LINE_WORDS.strip() in str(MA.short("base"))) == (on == "1") and "{line}" not in str(MA.short("base"))


def test_a_slow_turn_is_summed_up_whole(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    from rua.bodies.unitree_h2plus import session as SM
    ax, d = np.array([0.0, 0.0, 1.0]), math.radians(0.02)
    R = [SM.rot_axis(ax, i * d).astype(np.float32).astype(float) for i in range(501)]
    total = lambda: math.degrees(sum(SM.step_about(b @ a.T, ax) for a, b in zip(R, R[1:])))      # noqa: E731
    monkeypatch.setattr(KM, "TURN_TRUE", True)
    assert abs(total() - 10.0) < 0.05
    monkeypatch.setattr(KM, "TURN_TRUE", False)
    assert total() == pytest.approx(math.degrees(sum(float(SM.log_R(b @ a.T) @ ax) for a, b in zip(R, R[1:]))))


# ------------------------------------------------------------------------------------------------ startreach.py
@pytest.fixture
def reach(h2):
    from rua.bodies.unitree_h2plus import startreach as SR
    return SR, h2[1]


def test_from_which_place_a_hand_gets_there(reach):
    SR, body = reach
    s = body(BENCH)
    here = ("here", s.root_R.copy(), s.root_p.copy())
    f, poses = SR.pinches(s, "right", np.array([0.55, -0.25, 1.10]), (0.0, 30.0, -30.0))
    good, why = SR.any_way(SR.Hand(s, "right", here, f), poses)
    assert good and why == ""
    far = ("back", here[1], here[2] - np.array([0.9, 0.0, 0.0]))
    assert SR.any_way(SR.Hand(s, "right", far, f), poses)[0] == []
    near = ("on", here[1], here[2] + np.array([0.5, 0.0, 0.0]))
    f2, p2 = SR.pinches(s, "right", np.array([1.05, -0.25, 1.10]), (0.0, 30.0, -30.0))
    assert SR.any_way(SR.Hand(s, "right", here, f2), p2)[0] == [] and SR.any_way(SR.Hand(body(), "right", near, f2), p2)[0]
    s = body(BENCH, box("/L/wall", -1, (0.50, -0.25, 1.10), (0.04, 0.5, 0.4)))
    good, why = SR.any_way(SR.Hand(s, "right", here, f), poses)
    assert good == [] and "wall" in why, why


def test_the_way_through_several_places_and_the_palm(reach):
    SR, body = reach
    s = body(BENCH)
    here = ("here", s.root_R.copy(), s.root_p.copy())
    f, a = SR.pinches(s, "right", np.array([0.52, -0.25, 1.10]), (0.0, 20.0))
    _f, b = SR.pinches(s, "right", np.array([0.52, -0.18, 1.14]), (0.0, 20.0))
    assert SR.along(SR.Hand(s, "right", here, f), [list(x) for x in zip(a, b)])[0] is not None
    p, R = s._hand_meas("right")
    Rp, pp = SR.palm_of(s, "right")(s.RA @ R @ R_REF.T, s.RA @ p + s.oA)
    w = BD.H2Plus()._palm_w(s, "right")
    assert np.allclose(pp, w[:3], atol=1e-6) and np.allclose(Rp, s.RA @ R) and set(SR.fingers_now(s, "right")) == set(s.fing["right"])


def test_the_last_step_in_keeps_the_arms(reach):
    SR, body = reach
    s = body(BENCH)
    q = s.q.copy()
    s.robot = types.SimpleNamespace(write_joint_state_to_sim_index=lambda position, velocity: None)
    SR.step_in(s, (0.05, 0.02, 0.0, 0.0), "bench")
    up = [s.idx[n] for h in ("left", "right") for n in s.arm[h]]
    assert s.station == "bench" and np.allclose(s.q[up], q[up]) and np.allclose(s._pelvis_b(), _Body._pelvis_b(s)) and s.base == [0.05, 0.02, 0.0]


# ------------------------------------------------------------------------------------------------ the hands before the bench, a cap on the bench, what a digit is
def test_the_waiting_hands_are_bent(h2, monkeypatch):
    ad, body = h2

    def least(on):
        monkeypatch.setenv("HOST2_READY_BENT", on)
        s = body(BENCH)
        s.robot = types.SimpleNamespace(write_joint_state_to_sim_index=lambda position, velocity: None)
        s._world_pairs = lambda: []
        out = ad.ready_pose(s, None, None, lambda: None)
        assert out["arrival"] == "ready"
        ids = [s.idx[n] for h in ("left", "right") for n in s.arm[h]]
        return out["hands"], math.degrees(float(np.minimum(s.q[ids] - s.lim[ids, 0], s.lim[ids, 1] - s.q[ids]).min()))
    (z0, a), (z1, b) = least("0"), least("1")
    assert z0 == z1 == {"left": 1.15, "right": 1.15} and a < 1.0 and b >= ad.READY_BENT_DEG
    ad._ready.clear()
    assert least("0") == (z0, a)


def test_the_room_a_hand_needs_over_a_cap_is_the_bodys(monkeypatch):
    first, second = BD.G1D.cap_room, BD.H2Plus.cap_room
    assert first(0.029)[0] == 0.036 and first(0.010)[0] == 0.018 and first(0.029)[1] == (1.0,)
    assert [(r, h) for rr, _t, h in first(0.029)[2] for r in rr] == [(-0.13, 0.11), (-0.09, 0.085), (-0.05, 0.085), (-0.01, 0.085), (0.03, 0.085)]          # as they stood in assist.py
    assert second(0.029)[1] == (1.0, -1.0) and max(t for _r, tt, _h in second(0.029)[2] for t in tt) == 0.07
    # its own meshes, the grip tripod at pitch 36 on a 50 mm cap: every hull point over the asked field is above the asked height
    from rua.bodies.unitree_h2plus.session import Session
    for shape, wide, pitch, foot, rc in (("tripod", 0.050, 36.0, 0.0135, 0.025), ("nip", 0.0118, 30.0, 0.0035, 0.006)):
        s = Session.s_of_opening(shape, wide)
        E, g = euler_H(0.0, pitch, 0.0), np.array(C.grip_from_point(shape))
        over = {k: (o + C._model()[1][k] @ M - g) @ E.T + [0.0, 0.0, foot] for k, (o, M) in C._links(shape, s).items()}
        for rr, tt, high in second(rc)[2]:
            for k in (k for k in over if k == "hand_C_MC" or k.split("_")[0] in ("ring", "pinky")):
                P = over[k]
                m = np.zeros(len(P), bool)
                for r in rr:
                    m |= np.abs(P[:, 0] - r) < 0.012
                assert not m.any() or P[m][:, 2].min() > high, (shape, k, rr, float(P[m][:, 2].min()))


def test_every_finger_is_a_finger():
    from rua.skills.door import facts as DF
    assert [DF.digit(k) for k in ("right_hand_thumb_2_link", "left_hand_index_1_link", "right_hand_middle_0_link", "right_hand_palm_link")] == ["thumb", "finger", "finger", None]
    assert [DF.digit(k) for k in ("left_ring_DP", "right_pinky_MCP_VL", "left_thumb_elastomer", "left_hand_C_MC", "left_wrist_yaw_link")] == ["finger", "finger", "thumb", None, None]


def test_the_masses_are_those_of_now():
    """HOST2_CONTENT_MASS writes a container's weight with its contents into the physics; Isaac Lab's data.body_mass is a copy from the start of the simulation."""
    from rua.bodies.unitree_h2plus.session import masses_now
    now = [[0.133]]
    a = types.SimpleNamespace(root_view=types.SimpleNamespace(get_masses=lambda: np.array(now)), data=types.SimpleNamespace(body_mass=np.array([[0.033]])))
    assert masses_now({"std": (a, "/World/std")}) == {"std": pytest.approx(0.133)}
    now[0][0] = 0.083
    assert masses_now({"std": (a, "/World/std")}) == {"std": pytest.approx(0.083)}


def test_where_the_digits_meet_a_cap_is_said_in_the_words_of_the_calls(monkeypatch):
    from rua.skills import _levels as LV
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    k = {"wide": 0.050, "lo": 1.000, "hi": 1.027, "on": True, "rim": None, "level": lambda *a, **kw: None}
    monkeypatch.setattr(LV, "window", lambda m, lo, hi, level, rim, give: ((lo, hi), None))
    said = [w for w, _g in LV.ways(C, k)[0]]
    assert "fingers forward, palm down with pitch_deg 35" in said and not [w for w in said if w.startswith("pitch")]


def test_the_openings_at_a_held_place_are_asked_with_the_grips_of_the_hand_there_is(monkeypatch):
    """The H2 Plus holds a pipette with thumb and two fingers (tripod): the line was asked with pinch and power only and said "not in either shape"."""
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power", "tripod")})
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "reach_ways", lambda s, p: ({"left": ["palm right"]}, 0.9))
    ad = types.SimpleNamespace(TRIED_MM=BD.H2Plus.TRIED_MM, openings=lambda bs, hand, poses: {k: [0.06, 0.09] if k == "tripod" else [] for k in poses})
    t = F.clear_open_line(types.SimpleNamespace(ad=ad, bs=None), [0.7, 0.0, 1.3], "the held place now")
    assert "tripod open 60 to 90 mm" in t and "tripod 60 to 167 mm" in t and "not in either" not in t
    assert F.free_shapes(types.SimpleNamespace(ad=types.SimpleNamespace(TRIED_MM=BD.G1D.TRIED_MM))) == ("pinch", "power")


def test_a_hand_call_without_a_shape_keeps_the_grip_the_hand_has():
    """hand(h, value=-1) with a tripod or a lateral grip on a thing went to power, which lets the thing go."""
    from rua.host2.step_session import hand_call
    for now in ("tripod", "lateral", "pinch"):
        assert hand_call(("left",), {"value": -0.4}, {"hands": {"left": {"shape": now}}})[1]["shape"] == now
    assert hand_call(("left",), {"value": -1}, {"hands": {"left": {"shape": "open"}}})[1]["shape"] == "power"
    held = {"hands": {"left": {"shape": "tripod", "at_grip": None, "holding": "x"}}}
    assert hand_call(("left", "tripod"), {}, held)[1]["value"] == -1.0


def test_the_hand_takes_a_tool_as_it_did_by_hand_and_may_stand_nearer(h2):
    """Lab 1's pipette, 12-23, 2 of 2: left tripod 70 mm open, yaw -60, the palm away from the middle, the grip point 53 mm above the held place."""
    from rua.bodies.unitree_g1d_dex3 import startreach as G1
    from rua.bodies.unitree_h2plus import startreach as SR
    from rua.host2.labtask import start_reach as HR
    s = h2[1](BENCH)
    f, poses = SR.pinches(s, "left", np.array([0.665, 0.325, 1.328]), (-60.0,), "away")
    R = s.RA @ euler_H(-60.0, 0.0, 90.0)
    x = np.array([0.665, 0.325, 1.328]) - R @ np.asarray(C.of_hand(C.grip_from_point("tripod"), "left"), float)
    want = SR.palm_of(s, "left")(R, x)
    assert np.allclose(poses[0][0], want[0]) and np.allclose(poses[0][1], want[1]) and SR.PINCHES[0] == ("away",) and SR.LOWER_M[0] == 0.053
    assert abs(s.opening("tripod", {n: f[n] for n in f}) - 0.070) < 0.002 if hasattr(s, "opening") else f
    r, l = (SR.pinches(s, h, np.array([0.5, 0.0, 1.1]), (0.0,), "in")[1][0][0] for h in ("right", "left"))
    assert not np.allclose(r, l)                                                  # the palms face each other
    assert HR.spots(0.24, SR.BACKS_M)[:2] == [(0.0, 0.24), (0.05, 0.24)] and (0.0, 0.17) in HR.spots(0.24, SR.BACKS_M)
    assert not any(v < 0.06 for _u, v in HR.spots(0.06)) and not any(hasattr(G1, k) for k in ("PINCHES", "LOWER_M", "BACKS_M"))      # the first body: as before


def test_how_far_the_arm_turns_a_cap_on_from_a_place(h2):
    """HOST2_HELD_WIND asks the body how far its hand can screw on from a place (12-23: the H2 Plus had no answer and the wrist was never wound up)."""
    from rua.bodies.unitree_h2plus import nearstart as NS
    s = h2[1](BENCH)
    c = s.RA @ np.array([0.55, -0.15, 1.00]) + s.oA
    R = {y: s.RA @ euler_H(y, 35.0, 0.0) for y in (75.0, -60.0)}
    far, short = (NS.wound(s, "right", c, at=(R[y], c)) for y in (75.0, -60.0))
    assert 0.0 <= short < far <= 150.0 and far >= 60.0, (far, short)
    assert NS.wound(s, "right", c + np.array([3.0, 0.0, 0.0]), at=(R[75.0], c + np.array([3.0, 0.0, 0.0]))) == 0.0            # out of reach
    q = s.q.copy()
    assert NS.wound(s, "right", c) >= 0.0 and np.allclose(s.q, q)
