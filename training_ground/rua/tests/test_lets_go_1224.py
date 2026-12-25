"""HOST2_TURN_LETS_GO (rua/host2/lets_go.py, regrip.py), HOST2_NIP_CAP_LIGHT (session._run_fingers), HOST2_FELT_UPRIGHT (thing_felt.py)"""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.bodies.unitree_g1d_dex3 import thing_felt as TF
from rua.host2 import lets_go as LG
from rua.tests.test_last_degrees_1223 import SIDE, _ses, _turn
from rua.tests.test_thing_felt_1223 import Ses


def test_off_by_default(monkeypatch):
    for e in (LG.ENV, LG.ENV_LIGHT, TF.ENV_UP):
        monkeypatch.delenv(e, raising=False)
    assert not LG.on("nip", "vial_cap")
    assert LG.press(types.SimpleNamespace(felt="vial"), "vial_cap", 0.07, 0.125) == 0.125


@pytest.mark.parametrize("shape, held, want", [("nip", "vial_cap", True), ("tip", "vial_cap", False), ("power", "vial_cap", False), ("pinch", "vial_cap", False), ("nip", "vial", False), ("nip", None, False)])
def test_nip_on_a_cap_only(monkeypatch, shape, held, want):
    monkeypatch.setenv(LG.ENV, "1")
    assert LG.on(shape, held) is want


def test_the_fingers_open_from_where_they_stand():
    got = LG.opened({"a": 0.50, "b": -0.30, "c": 0.10}, {"a": 0.40, "b": -0.20}, {"a": 0.30, "b": 0.00}, lambda n: (-0.35, 0.45))
    assert got == pytest.approx({"a": 0.40, "b": -0.10, "c": 0.10})
    assert LG.opened({"a": 0.44}, {"a": 0.1}, {"a": 0.3}, lambda n: (-1.0, 0.45)) == pytest.approx({"a": 0.45})


@pytest.mark.parametrize("felt, held, want", [("vial", "vial_cap", 0.07), (None, "vial_cap", 0.125), ("flask", "vial_cap", 0.125), ("vial", None, 0.125)])
def test_the_light_press_is_for_what_stands_free(monkeypatch, felt, held, want):
    monkeypatch.setenv(LG.ENV_LIGHT, "1")
    assert LG.press(types.SimpleNamespace(felt=felt), held, 0.07, 0.125) == want


class Arc:
    """an arm of one joint that is its own angle; it reaches the arc's places up to `end` deg once the arc is carried `far` m"""
    joints = ["j"]

    def __init__(self, end=60.0):
        self.p0, self.c, self.moved, self.end, self.axis = np.array([0.0, 0.0, 0.1]), np.zeros(3), False, math.radians(end), np.array([0, 0, 1.0])

    def solve(self, x, ang, pull=True):
        return np.array([ang]), not self.moved or abs(ang) <= self.end + 1e-9


def _over(arc, cap, lo=-60, hi=60, at=60, mid=None):
    A = np.radians(np.arange(lo, hi + 1, 4.0))
    m = mid or LG.Middle(arc, np.zeros(3))
    return m, m.over(arc, A, A[:, None].copy(), math.radians(at), math.radians(lo), math.radians(hi), cap, [math.radians(at)], S.REGRIP_JUMP_RAD)


def test_the_arc_goes_to_the_cap():
    arc = Arc()
    m, (A, Q, lo, hi, n) = _over(arc, [0.004, -0.003, 0.02])                    # what the cap stands higher or lower does not count
    assert n == pytest.approx(0.005) and arc.moved and arc.c == pytest.approx([0.004, -0.003, 0.0]) and arc.p0 == pytest.approx([0.004, -0.003, 0.1])
    assert (math.degrees(lo), math.degrees(hi)) == pytest.approx((-60, 60)) and len(A) == 31
    _m, r = _over(arc, [0.004, -0.003, 0.02], mid=m)                            # it stands there now: nothing more to do
    assert r[-1] == 0.0
    arc.p0, arc.c = np.array([0.002, 0.001, 0.1]), np.array([0.006, 0.0, 0.0])  # whatever laid the arc elsewhere meanwhile: the hand comes back to the cap as the first grip had it
    _over(arc, [0.004, -0.003, 0.0], mid=m)
    assert arc.p0 == pytest.approx([0.004, -0.003, 0.1]) and arc.c == pytest.approx([0.004, -0.003, 0.0])


def test_an_arc_that_ends_sooner_beside_is_cut_there():
    arc = Arc(end=40.0)
    _m, (A, Q, lo, hi, n) = _over(arc, [0.005, 0, 0], at=20)
    assert n and (math.degrees(lo), math.degrees(hi)) == pytest.approx((-40, 40)) and math.degrees(max(A)) == pytest.approx(40)


def test_cut_after_cut_it_never_gets_shorter_than_two_strokes():
    arc = Arc(end=14.0)
    _m, r = _over(arc, [0.005, 0, 0], lo=-20, hi=20, at=0)                       # 28 of 40 deg: more than KEEP, less than 30
    assert r[-1] == 0.0 and not arc.moved


@pytest.mark.parametrize("end, cap, at", [(20.0, [0.005, 0, 0], 0), (60.0, [0.016, 0, 0], 0), (60.0, [0.0003, 0, 0], 0), (30.0, [0.005, 0, 0], 60)])
def test_as_it_was(end, cap, at):
    """too little of the arc left there; knocked over; it has not moved; the arm does not reach the new place from here"""
    arc = Arc(end=end)
    _m, (A, Q, lo, hi, n) = _over(arc, cap, at=at)
    assert n == 0.0 and not arc.moved and arc.c == pytest.approx([0, 0, 0]) and (math.degrees(lo), math.degrees(hi)) == pytest.approx((-60, 60))


def test_the_hand_waits_until_it_stands():
    ses, xs = types.SimpleNamespace(dt=1 / 120, n=0), iter([0.0, 0.004, 0.002, 0.0021, 9.0])
    ses._step = lambda k: setattr(ses, "n", ses.n + k)
    assert LG.stands(ses, lambda: [next(xs), 0, 0]) == ses.n == 36
    ys = iter(range(1000))
    assert LG.stands(ses, lambda: [next(ys), 0, 0]) == 180                      # 1.5 s at most


def _rig(monkeypatch, v, shape="nip", back_on=0, away=0.0):
    """a turn of 300 deg; every letting go moves the cap 3 mm; back_on: the fingers come back onto the cap at the opening of that number"""
    monkeypatch.setenv(LG.ENV, v)
    ses, did = _ses(monkeypatch, -60.0, 60.0)
    st = types.SimpleNamespace(on=True, x=0.0, opens=0, arc=None)
    ses.dt, ses.shape = 1 / 120, {SIDE: shape}
    ses.opening = lambda s: 0.020
    ses._step = lambda k: None
    ses.finger_force = lambda s: {}
    ses.gripped = ses.holding = lambda s: "vial_cap" if st.on else None
    ses.turn_centre = lambda s, h: np.array([st.x, 0.0, 0.0])
    ses.q = ses.tgt + 0.05
    closed = ses.tgt.copy()

    def fingers(what, side, goal, **k):
        g = np.array([goal[n] for n in goal])
        if np.allclose(g, closed):
            st.on = True; did.append("close")
        elif np.allclose(g, ses.q):
            did.append("no press")
        else:
            st.opens += 1; st.on = st.opens == back_on; st.x += 0.0 if st.on else 0.003; did.append("open")
        return {"steps": 1}

    def over(self, arc, A, Q, at, lo, hi, now, x0, jump):
        did.append(("over", round(1e3 * float(now[0])))); return A, Q, lo, hi, 0.003
    ses._run_fingers = fingers
    monkeypatch.setattr(LG.Middle, "over", over)

    def arc(self, *a, best=RG._Arc.best):
        self.joints, self.axis, self.c, self.p0, self.moved = [], np.array([0.0, 0, 1]), np.array([away, 0.0, 0.0]), np.array([0.0, 0, 0.1]), False
    monkeypatch.setattr(RG._Arc, "__init__", arc)
    monkeypatch.setattr(RG.S, "REGRIP_TIGHTEN_MAX", 0)
    return ses, did


def test_a_turn_lets_go_and_takes_it_again(monkeypatch):
    ses, did = _rig(monkeypatch, "1")
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:7] == [60.0, "no press", "open", ("over", 3), -120.0, "close", 120.0], did
    ses, did = _rig(monkeypatch, "1", back_on=1)                                # put back onto the cap: once more before it swings back
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:7] == [60.0, "no press", "open", "open", ("over", 3), -120.0, "close"], did


@pytest.mark.parametrize("v, shape, away", [("0", "nip", 0.0), ("1", "power", 0.0), ("1", "tip", 0.0), ("1", "nip", 0.03)])
def test_as_before(monkeypatch, v, shape, away):
    """off; another grip; a turn about a line 30 mm beside the cap's"""
    ses, did = _rig(monkeypatch, v, shape, away=away)
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:5] == [60.0, "open", -120.0, "close", 120.0] and not [d for d in did if isinstance(d, tuple) or d == "no press"], did


@pytest.mark.parametrize("v, from_, by, stops", [("0", 6.0, -6.0, True), ("1", 6.0, -6.0, False), ("1", 0.0, 6.0, True), ("1", 6.0, 6.0, True), ("1", 6.0, -10.0, False), ("1", 6.0, -12.0, True)])
def test_what_rocks_upright_was_not_pushed(monkeypatch, v, from_, by, stops):
    """let go it leans 6 deg and a finger is still at it: back to upright, and 4 deg past it: nobody's push; further over, or 6 deg to the other side: the motion ends"""
    monkeypatch.setenv(TF.ENV, "1"); monkeypatch.setenv(TF.ENV_UP, v)
    monkeypatch.setattr(TF, "_pose", lambda s, k: s.felt_pose(k))
    s = Ses(lean=from_)
    m = TF.start(s)
    s.push(deg=by)
    assert (TF.look(s, m) is not None) is stops


@pytest.mark.parametrize("v,held,felt,uncap,want", [("0", "b_cap", "b", True, 0.125), ("1", "b_cap", "b", True, 0.125), ("2", "b_cap", "b", True, 0.07), ("2", "b_cap", "b", False, 0.125), ("2", "b_cap", None, True, 0.125),
                                                    ("2", "b", "b", True, 0.125), ("2", "c_cap", "b", True, 0.125)])
def test_the_light_press_of_the_wide_holds(monkeypatch, v, held, felt, uncap, want):
    """HOST2_NIP_CAP_LIGHT=2: only the cap of the step's own thing, that stands free, in an uncap"""
    monkeypatch.setenv("HOST2_NIP_CAP_LIGHT", v)
    assert LG.press_wide(types.SimpleNamespace(felt=felt, felt_uncap=uncap), held, 0.07, 0.125) == want


# ---------------- 12-24 15:35: values 2 and 3: tip too, the open hand up off the cap before it swings, the cap kept over the vessel's foot

def _rig2(monkeypatch, v, shape="tip", reach=180.0, down_ok=True, miss=0, above=True):
    """above: the raised swing goes without another elbow; miss: the closing of that number does not get the cap and pushes the vessel 10 mm along"""
    ses, did = _rig(monkeypatch, v, shape)
    heights, closed, plain, n = [], ses.tgt.copy(), ses._run_fingers, [0]

    def fingers(what, side, goal, **k):
        r = plain(what, side, goal, **k)
        if np.allclose(np.array([goal[m] for m in goal]), closed):
            n[0] += 1
            if n[0] == miss:
                ses.gripped = ses.holding = lambda s: None
                x = float(ses.turn_centre(side, "")[0]) + 0.010
                ses.turn_centre = lambda s, h: np.array([x, 0.0, 0.0])
                did[-1] = "missed"
            else:
                ses.gripped = ses.holding = lambda s: "vial_cap"
        return r
    if miss:
        ses._run_fingers = fingers

    def carry(ses, arc, at, speed, turned=0.0, dz0=0.0, to=None):
        assert (to is None) == bool(arc.dz)                      # down: onto the lower arc's own joints
        assert dz0 == (0.0 if arc.dz else LG.RISE_M)
        if arc.dz and math.degrees(at) > reach + 1e-6:
            return None
        did.append(("up" if arc.dz else "down", None if arc.off is None else round(1e3 * float(arc.off[0]))))
        if turned:
            did.append(("turned", round(math.degrees(turned))))
        return {"steps": 1, "status": "reached" if arc.dz or down_ok else "stopped", "reason": None if arc.dz or down_ok else "contact", "message": "met it"}

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, upright=None, ticks=1.0):
        did.append(round(math.degrees(b - a), 1)); heights.append((arc.dz, upright))
        if upright is not None:
            arc.off = np.array([0.004, 0.0, 0.0])
        return {"status": "reached", "steps": 1}, b, b - a
    ses.hand_pose = lambda s: (np.array([0.0, 0.0, 0.018]), np.eye(3))
    RG._Arc.pose = lambda self, a: (np.array([0.0, 0.0, self.dz]), np.eye(3))
    RG._Arc.side, RG._Arc.dz, RG._Arc.off = SIDE, 0.0, None                          # (the stand-in's class, made anew by each _ses)
    monkeypatch.setattr(RG, "_carry", carry)
    monkeypatch.setattr(RG, "_stretch", stretch)
    monkeypatch.setattr(RG, "_above", lambda ses, arc, A, Q, a, b: (A, Q) if above else None)
    monkeypatch.setattr(RG, "_up_of", lambda ses, name: np.array([0.0, 0.0, 1.0]))
    return ses, did, heights


@pytest.mark.parametrize("shape, pitch, over", [("tip", 15, 9), ("tip", 25, 4), ("nip", 15, 4), ("nip", 25, 5)])
def test_up_there_no_digit_hangs_beside_the_cap(shape, pitch, over):
    """The 20 mL vial's cap (20.5 mm wide, its top 5.3 mm over its middle), the grip `over` mm over its middle, both digits opened by REGRIP_OPEN_M from their touch: RISE_M higher every end is over the cap's top;
    at the grip's own height tip's are not"""
    from rua.bodies.unitree_g1d_dex3 import closing as C
    u, g = np.array(C.up_in_hand(float(pitch), 0.0), float), np.asarray(C._open_points(shape)[1], float)
    low = []
    for f in ("thumb", "index"):
        P, _N = C._skin(f)
        t = S.aperture_to_t(shape, 0.0195 + S.REGRIP_OPEN_M)
        at, link = C._links(shape, t), S.PAD_POINTS[f][0]
        o = np.asarray(at(link, (0.0, 0.0, 0.0)), float)
        M = np.array([np.asarray(at(link, e), float) - o for e in ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))])
        low.append(1e3 * float(((o + P @ M - g) @ u).min()) + over)
    assert min(low) + 1e3 * LG.RISE_M > 5.3 + 1.0, low
    if shape == "tip":
        assert min(low) < 0.0, low


@pytest.mark.parametrize("v, shape, want", [("1", "tip", False), ("2", "tip", True), ("2", "nip", True), ("3", "tip", True), ("3", "nip", True), ("4", "tip", True), ("4", "power", False), ("2", "pinch", False), ("3", "power", False), ("0", "tip", False)])
def test_which_shapes(monkeypatch, v, shape, want):
    monkeypatch.setenv(LG.ENV, v)
    assert LG.on(shape, "vial_cap") is want and not LG.on(shape, "vial")


def test_the_open_hand_goes_up_before_it_swings(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "2")
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:9] == [60.0, "no press", "open", ("up", None), ("over", 3), -120.0, ("down", None), "close", 120.0], did
    assert [z for z, _u in h][:3] == [0.0, LG.RISE_M, 0.0] and all(u is None for _z, u in h)


def test_out_of_reach_above_it_swings_at_its_height(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "2", reach=-180.0)
    r = _turn(ses, 300)
    assert r["status"] == "reached" and [z for z, _u in h][:3] == [0.0, 0.0, 0.0] and not [d for d in did if d == ("down", None)] and did[4] == -120.0, did


def test_at_the_end_of_the_arm_s_reach_it_rises_while_it_swings_back(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "2", reach=45.0)
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:8] == [60.0, "no press", "open", ("up", None), ("turned", -20), ("over", 3), -100.0, ("down", None)] and h[1][0] == LG.RISE_M, did


def test_the_way_up_turns_as_it_goes(monkeypatch):
    """_carry itself: a hand that also turns by -20 deg starts at its own turn and ends at the arc's"""
    got = {}
    ses = types.SimpleNamespace(dt=1 / 120, tgt=np.array([0.0]), J={"j": 0}, hand_pose=lambda s: (np.array([0.1, 0.0, 0.0]), RG.KM.rot_axis([0, 0, 1.0], math.radians(60))),
                                _servo=lambda *a, **k: got.update(k) or {"status": "reached", "steps": 1})
    asked = []
    arc = types.SimpleNamespace(joints=["j"], side=SIDE, axis=np.array([0, 0, 1.0]), task=None, dz=0.018, solve=lambda x, a, pull=True: asked.append((round(1e3 * arc.dz, 1), round(math.degrees(a)))) or (x + 0.1, True),
                                pose=lambda a: (np.array([0.1, 0.0, 0.018]), RG.KM.rot_axis([0, 0, 1.0], a)))
    RG._carry(ses, arc, math.radians(40), LG.RISE_MS, math.radians(-20))
    (p0, R0), (p1, R1) = got["ref_fn"](None, 0.0), got["ref_fn"](None, 1.0)
    assert p0 == pytest.approx([0.1, 0, 0]) and np.allclose(R0, RG.KM.rot_axis([0, 0, 1.0], math.radians(60))) and p1 == pytest.approx([0.1, 0, 0.018]) and np.allclose(R1, RG.KM.rot_axis([0, 0, 1.0], math.radians(40)))
    assert got["n_path"] == pytest.approx(max(20 / (S.REGRIP_BACK_DEGS / 120), 6 * 0.1 / (RG.CARRY_RADS / 120)))      # 0.1 rad a piece: no joint over 2 rad/s
    assert asked == [(3.0, 57), (6.0, 53), (9.0, 50), (12.0, 47), (15.0, 43), (18.0, 40)] and got["path"][:, 0] == pytest.approx([0.1 * i for i in range(7)]) and arc.dz == 0.018        # 3 mm at a time
    RG._carry(ses, arc, math.radians(40), LG.RISE_MS, to=[0.6])                                             # onto given joints: evenly there
    arc.solve = lambda x, a, pull=True: (x + 0.35, True)                                                    # other joints, too far away: not that way
    assert RG._carry(ses, arc, math.radians(40), LG.RISE_MS) is None and arc.dz == 0.018


def test_no_way_for_the_raised_swing_it_comes_down_first(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "2", above=False)
    r = _turn(ses, 300)
    assert r["status"] == "reached" and did[:8] == [60.0, "no press", "open", ("up", None), ("over", 3), ("down", None), -120.0, "close"] and h[1][0] == 0.0, did


@pytest.mark.parametrize("v", ["2", "3", "4"])
def test_nip_does_as_with_1(monkeypatch, v):
    """raised and following, nip lost a 15 mL tube in its holder 2 of 2; with 1 the same calls had the cap off (24 Dec 16:43 to 16:47)"""
    ses, did, h = _rig2(monkeypatch, "1", shape="nip")
    _turn(ses, 300)
    ses, did2, h2 = _rig2(monkeypatch, v, shape="nip")
    _turn(ses, 300)
    assert did and did2 == did and h2 == h and all(z == 0.0 and u is None for z, u in h2), did2


@pytest.mark.parametrize("sign", [1, -1])
def test_a_third_way_down_further_on(monkeypatch, sign):
    """left hand, 24 Dec 17:30: no way down at the far end of an arc of 136 deg: it goes on up there, 10 deg at a time, and the arc begins where it came down"""
    ses, did, h = _rig2(monkeypatch, "4" if sign > 0 else "3")               # (4 is for a cap that comes off only; the way up and down is the same in 3)
    plain = RG._carry
    monkeypatch.setattr(RG, "_carry", lambda ses, arc, at, *a, **k: None if not arc.dz and sign * math.degrees(at) < -45.0 else plain(ses, arc, at, *a, **k))
    r = _turn(ses, sign * 300)
    i = did.index(("up", 4))
    assert r["status"] == "reached" and did[i + 2:i + 6] == [sign * -120.0, sign * 10.0, sign * 10.0, ("down", None)] and did[i + 7] == sign * 100.0, did
    j = did.index(("up", 4), i + 1)
    assert did[j + 2:j + 4] == [sign * -100.0, ("down", None)], did[j:]                                      # the next time straight to there


def test_no_way_down_anywhere_it_says_where_it_stands(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "4")
    plain = RG._carry
    monkeypatch.setattr(RG, "_carry", lambda ses, arc, at, *a, **k: None if not arc.dz else plain(ses, arc, at, *a, **k))
    r = _turn(ses, 300)
    assert r["status"] == "stopped" and "out of the arm's reach" in r["message"] and "18 mm over" in r["message"] and did[-3:] == [10.0, 10.0, 10.0], (r["message"], did)


def test_two_ways_down(monkeypatch):
    """onto the low arc's own joints, or, where that is no straight way (right hand, 24 Dec 16:46: the call ended with the open hand 18 mm up), by the nearest joints"""
    did = []
    monkeypatch.setattr(RG, "_joints_at", lambda A, Q, at: "low arc")
    monkeypatch.setattr(RG, "_carry", lambda ses, arc, at, speed, turned=0.0, dz0=0.0, to=None: did.append((dz0, to)) or (None if to is not None else {"steps": 1}))
    assert RG._down(None, None, None, None, 0.0, 0.018) == {"steps": 1} and did == [(0.018, "low arc"), (0.018, None)]


@pytest.mark.parametrize("v, low", [("1", False), ("2", True)])
def test_after_a_rise_the_low_arc_is_laid_again_from_its_own_joints(monkeypatch, v, low):
    """from the raised ones it took up an elbow swing at every stroke (24 Dec: 0.28 rad from place to place in the first, 0.47 in the sixth)"""
    ses, did, h = _rig2(monkeypatch, v, shape="tip" if low else "nip")
    got, over = [], LG.Middle.over
    monkeypatch.setattr(RG, "_joints_at", lambda A, Q, at: ("low arc", at))
    monkeypatch.setattr(LG.Middle, "over", lambda self, arc, A, Q, at, lo, hi, now, x0, jump: got.append((x0, at)) or over(self, arc, A, Q, at, lo, hi, now, x0, jump))
    _turn(ses, 300)
    assert got and all(x == (("low arc", at) if low else []) for x, at in got), got


def test_the_raised_swing_is_solved_from_place_to_place():
    """each place from the one before; one that lands on another elbow, or an end far from the lower arc's joints: no such swing (15 mL tube, 24 Dec 16:30: the open hand 30 mm off its arc)"""
    A = np.radians(np.arange(-40, 41, 10.0))
    Q = np.stack([A, 0.5 * A], axis=1)
    ses, seen = types.SimpleNamespace(tgt=np.array([A[-1] + 0.1, 0.5 * A[-1] - 0.2]), J={"a": 0, "b": 1}), []
    arc = types.SimpleNamespace(joints=["a", "b"], solve=lambda x, a, pull=True: seen.append(x.copy()) or (x + 0.01, True))
    th, X = RG._above(ses, arc, A, Q, A[-1], math.radians(-35))
    assert np.degrees(th) == pytest.approx([40, 30, 20, 10, 0, -10, -20, -30, -35]) and X[0] == pytest.approx(ses.tgt) and X[-1] == pytest.approx([math.radians(-35) + 0.1 + 0.08, 0.5 * math.radians(-35) - 0.2 + 0.08])
    arc.solve = lambda x, a, pull=True: (x + (0.35 if a < 0 else 0.0), True)
    assert RG._above(ses, arc, A, Q, A[-1], A[0]) is None
    arc.solve = lambda x, a, pull=True: (x, a > -0.5)
    assert RG._above(ses, arc, A, Q, A[-1], A[0]) is None
    ses.tgt = np.array([A[-1] + 0.6, 0.0]); arc.solve = lambda x, a, pull=True: (x, True)
    assert RG._above(ses, arc, A, Q, A[-1], A[0]) is None


def test_met_on_the_way_down_the_call_says_so_and_nothing_closes(monkeypatch):
    ses, did, _h = _rig2(monkeypatch, "2", down_ok=False)
    r = _turn(ses, 300)
    assert r["status"] == "stopped" and r["reason"] == "contact" and "down over the cap again: met it; the open hand stands 18 mm over the height it gripped at" in r["message"] and "close" not in did


def test_pushed_along_by_a_closing_that_missed_it_is_kept_where_it_stands_now(monkeypatch):
    """24 Dec: the place from before that closing would have pulled the vial's cap 10 mm back: a lean made by the hand itself"""
    monkeypatch.setenv("HOST2_GRIP_AGAIN", "1")
    ses, did, h = _rig2(monkeypatch, "3", miss=1)
    r = _turn(ses, 300)
    u = [x for _z, x in h if x is not None]
    assert r["status"] == "reached" and "missed" in did and u[1].stand == pytest.approx([0.013, 0, 0]), (did, [x.stand for x in u])


def test_only_what_the_hand_still_has_is_followed():
    a = object.__new__(RG._Arc)
    a.axis, a.c, a.p0, a.R0, a.side, a.joints, a.task = np.array([0, 0, 1.0]), np.zeros(3), np.zeros(3), np.eye(3), SIDE, ["j"], None
    held, offs = ["vial_cap"], []

    def servo(what, tasks, joints, n, on_tick=None, **k):
        for i in range(20):
            held[0] = "vial_cap" if i < 10 else None
            assert on_tick(i, 0.0) is None
            offs.append(float(np.linalg.norm(a.off)))
        return {"status": "reached", "steps": 20}
    ses = types.SimpleNamespace(tgt=np.zeros(1), J={"j": 0}, dt=1 / 120, gripped=lambda s: held[0], on_fixed=lambda s: False, hand_pose=lambda s: (np.zeros(3), np.eye(3)), _servo=servo,
                                _timing=lambda *x, **k: np.array([0.0, 1.0]), turn_centre=lambda s, h: np.array([0.005, 0, 0]))
    RG._stretch(ses, a, np.array([0.0, 0.1]), np.zeros((2, 1)), 0.0, 0.1, 30.0, watch_turn="vial_cap", upright=LG.Upright([0, 0, 1], [0, 0, 0], 1 / 120))
    assert offs[9] > offs[0] > 0 and offs[19] == offs[9]


def test_stopped_on_the_way_up_it_says_where_it_is(monkeypatch):
    monkeypatch.setattr(RG, "_carry", lambda ses, arc, at, v, turned=0.0: {"status": "stopped", "steps": 1} if turned else None)
    turned = iter([0.0, math.radians(-4)])
    ses = types.SimpleNamespace(hand_pose=lambda s: (np.zeros(3), RG.KM.rot_axis([0, 0, 1.0], next(turned))))
    o, at = RG._up(ses, types.SimpleNamespace(side=SIDE, axis=np.array([0, 0, 1.0])), math.radians(40), math.radians(-40), 1.0)
    assert o["status"] == "stopped" and math.degrees(at) == pytest.approx(36.0, abs=0.05)


def test_the_hand_gives_way_and_rises_straight_from_there(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "3")
    r = _turn(ses, 300)
    assert r["status"] == "reached" and ("up", 4) in did and ("down", None) in did                       # up where it stood, then round the cap again
    u = [x for _z, x in h]
    assert u[0] is not None and u[1] is None and u[2] is not None and u[2] is not u[0]                   # only while it turns; anew in each grip
    assert u[0].stand == pytest.approx([0, 0, 0]) and u[2].stand == pytest.approx([0.003, 0, 0])         # where the cap stood when the open hand had let it go


@pytest.mark.parametrize("v, lean, gone, want", [("4", 5.0, 20.0, 5.0), ("4", 3.0, 60.0, None), ("4", 5.0, 10.0, None), ("4", 7.0, 0.0, 7.0), ("4", 5.0, -20.0, 5.0), ("3", 9.0, 60.0, None), ("0", 9.0, 60.0, None)])
def test_when_a_vessel_leans_too_far(monkeypatch, v, lean, gone, want):
    monkeypatch.setenv(LG.ENV, v)
    up = np.array([math.sin(math.radians(lean)), 0.0, math.cos(math.radians(lean))])
    for axis in ([0, 0, 2.0], [0, 0, -1.0]):
        got = LG.leans(lambda: up, axis, math.radians(gone))
        assert got is None if want is None else got == pytest.approx(want)


def test_a_vessel_that_leans_in_every_stroke_ends_at_the_most_grips(monkeypatch):
    """it does not go on for ever, and says so"""
    ses, did, h = _rig2(monkeypatch, "4")
    plain = RG._stretch
    monkeypatch.setattr(RG, "_stretch", lambda ses, arc, A, Q, a, b, speed, watch_turn=None, **k: plain(ses, arc, A, Q, a, b, speed, **k) if watch_turn is None else
                        ({"status": "stopped", "reason": LG.LEANS, "message": "", "steps": 1, "leans": 5.0}, a + math.radians(10), math.radians(10)))
    r = _turn(ses, 700)
    assert r["status"] == "stopped" and f"{S.REGRIP_GRIPS_MAX} grips" in r["message"] and f"; {S.REGRIP_GRIPS_MAX} of its strokes ended early, after 10 deg, because vial leaned 5 deg" in r["message"], r["message"]


def _tilted(deg):
    return np.array([math.sin(math.radians(deg)), 0.0, math.cos(math.radians(deg))])


def test_a_tube_that_leans_in_its_hole_is_measured_from_there(monkeypatch):
    """24 Dec: 20 of 68 15 mL tubes lean 4 to 9 deg in their hole when the uncap begins; against the turn's axis every stroke would end after 15 deg"""
    ses, did, h = _rig2(monkeypatch, "4")
    monkeypatch.setattr(RG, "_up_of", lambda ses, name: _tilted(6.0))
    r = _turn(ses, 300)
    u = [x for _z, x in h if x is not None]
    assert r["status"] == "reached" and len(u) >= 2 and all(np.allclose(x.up0, _tilted(6.0)) for x in u)
    assert LG.leans(lambda: _tilted(6.5), u[0].up0, 1.0) is None and LG.leans(lambda: _tilted(11.0), u[0].up0, 1.0) == pytest.approx(5.0)


def test_what_the_closing_hand_leaned_counts_in_the_first_grip(monkeypatch):
    """the cap is in the grip already when the call begins: a vial leaned 3 deg by the closing is measured from upright"""
    monkeypatch.setenv(LG.ENV, "4")
    assert LG.stood(lambda: _tilted(3.0), [0, 0, 2.0]) == pytest.approx([0, 0, 1.0]) and LG.stood(lambda: _tilted(6.0), [0, 0, 1.0]) == pytest.approx(_tilted(6.0))
    monkeypatch.setenv(LG.ENV, "3")
    assert LG.stood(lambda: 1 / 0, [0, 0, 1.0]) is None                                                   # 3 asks nothing new


def test_a_hold_that_leans_it_at_once_ends_after_three(monkeypatch):
    ses, did, h = _rig2(monkeypatch, "4")
    plain = RG._stretch
    monkeypatch.setattr(RG, "_stretch", lambda ses, arc, A, Q, a, b, speed, watch_turn=None, **k: plain(ses, arc, A, Q, a, b, speed, **k) if watch_turn is None else
                        ({"status": "stopped", "reason": LG.LEANS, "message": "", "steps": 1, "leans": 7.0}, a + math.radians(1), math.radians(1)))
    r = _turn(ses, 300)
    assert r["status"] == "stopped" and r["reason"] == "no_progress" and "it leans as soon as the hand has closed: 3 grips in a row" in r["message"] and did.count("open") == 2, (r["message"], did)


def test_a_stroke_ends_when_the_vessel_leans_and_the_turn_goes_on(monkeypatch):
    """value 4: opened, it stands up again; nothing was met, so the arc stays as long as it was, and what was turned counts"""
    ses, did, h = _rig2(monkeypatch, "4")
    plain, n = RG._stretch, [0]

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, **k):
        if watch_turn is None:
            return plain(ses, arc, A, Q, a, b, speed, **k)
        n[0] += 1
        if n[0] == 2:
            to = a + math.radians(20)
            did.append("leans")
            return {"status": "stopped", "reason": LG.LEANS, "message": "", "steps": 1, "leans": 4.2}, to, to - a
        return plain(ses, arc, A, Q, a, b, speed, watch_turn=watch_turn, **k)
    monkeypatch.setattr(RG, "_stretch", stretch)
    r = _turn(ses, 300)
    assert r["message"].endswith("; 1 of its strokes ended early, after 20 deg, because vial leaned 4 deg in the grip from where it stood"), r["message"]
    i = did.index("leans")
    assert r["status"] == "reached" and r["turned_deg"] == pytest.approx(300, abs=0.1) and did[i + 1:i + 3] == ["no press", "open"] and did[i + 3][0] == "up", (r, did)
    assert did[i + 4:i + 9] == [("over", did[i + 4][1]), -20.0, ("down", None), "close", 120.0], did[i:]


def test_value_4_leaves_a_cap_that_goes_on_in_tip_alone(monkeypatch):
    """24 Dec: value 4 is for a cap that comes off; a closing turn in tip goes as without it"""
    def run(v, deg):
        with monkeypatch.context() as m:
            ses, did, h = _rig2(m, v)
            r = _turn(ses, deg)
            return did, h, r["status"], r["turned_deg"]
    assert run("4", -300) == run("0", -300)
    assert run("4", 300) != run("0", 300)
    monkeypatch.setenv(LG.ENV, "4")
    assert [LG.goes_on(sh, "x_cap", up) for sh, up in (("tip", -1.0), ("tip", 1.0), ("nip", -1.0))] == [True, False, False]


def test_the_cap_is_brought_back_over_the_foot():
    u, x = LG.Upright([0, 0, 1], [0.5, 0.1, 1.0], 1 / 120), np.array([0.503, 0.098, 1.004])             # taken 3.6 mm aside and 4 mm higher
    p, most = x.copy(), 0.0
    for _ in range(120):
        was = u.off.copy()
        p = x + u.tick(p)
        most = max(most, float(np.linalg.norm(u.off - was)))
    assert p == pytest.approx([0.5, 0.1, 1.004], abs=2e-4) and most <= LG.GIVE_MS / 120 + 1e-9           # the height is not its business; no faster than 5 cm/s
    v = LG.Upright([0, 0, 1], [0, 0, 0], 1 / 120)
    for _ in range(300):
        v.tick([0.014, 0, 0])                                                                             # it does not come along: at most 12 mm
    assert float(np.linalg.norm(v.off)) == pytest.approx(LG.ASIDE_MOST_M)
    w = LG.Upright([0, 0, 1], [0, 0, 0], 1 / 120)
    assert float(np.linalg.norm(w.tick([0.02, 0, 0]))) == 0.0                                             # knocked over: nothing to hold upright


@pytest.mark.parametrize("v, centre, want", [("3", [0.004, 0.001, 0.02], [0.004, 0.001, 0.0]), ("3", [0.009, 0, 0], [0, 0, 0]), ("2", [0.004, 0, 0], None), ("1", [0.004, 0, 0], None)])
def test_where_it_stood(monkeypatch, v, centre, want):
    """the centre given is the cap's place before the grip; one that lies further off than closing fingers take a cap is not"""
    monkeypatch.setenv(LG.ENV, v)
    u = LG.upright(types.SimpleNamespace(axis=[0, 0, 1.0], c=np.array(centre, float)), np.zeros(3), 1 / 120, "tip")
    assert LG.upright(types.SimpleNamespace(axis=[0, 0, 1.0], c=np.array(centre, float)), np.zeros(3), 1 / 120, "nip") is None
    assert u is None if want is None else u.stand == pytest.approx(want)


def test_the_arc_gives_way_as_a_whole():
    a = object.__new__(RG._Arc)
    a.axis, a.c, a.p0, a.R0 = np.array([0, 0, 1.0]), np.zeros(3), np.array([0.1, 0, 0]), np.eye(3)
    p, R = a.pose(0.5)
    a.off = np.array([0.002, -0.001, 0.0])
    q, R1 = a.pose(0.5)
    assert q - p == pytest.approx([0.002, -0.001, 0.0]) and np.allclose(R, R1)


def test_the_nip_presses_light_with_two_as_with_one(monkeypatch):
    monkeypatch.setenv("HOST2_NIP_CAP_LIGHT", "2")
    assert LG.press(types.SimpleNamespace(felt="b"), "b_cap", 0.07, 0.125) == 0.07


@pytest.mark.parametrize("cls,want", [("uncap", True), ("recap", False), ("pick", False)])
def test_the_host_says_when_it_is_an_uncap(monkeypatch, cls, want):
    from rua.host2 import free_thing as FT
    monkeypatch.setattr(FT, "name", lambda sess, was: "b")
    s = types.SimpleNamespace(bs=types.SimpleNamespace(), step={"verb_class": cls})
    FT.tell(s, {})
    assert s.bs.felt == "b" and s.bs.felt_uncap is want


def test_value_4_in_tip_is_for_a_slim_vessel_that_can_fall(monkeypatch):
    """run6, 24 Dec: the 50 mL tube on the balance (17 of 18 with value 1, 6 of 12 with 4) and the NMR tube in its rack (13 turns of 0 deg) go as with 1; the 20 mL vial, free or in the other hand, as proven"""
    def run(v, wide=0.021, **k):
        with monkeypatch.context() as m:
            ses, did, h = _rig2(m, v)
            ses.opening = lambda s: wide
            for n, x in k.items():
                setattr(ses, n, x)
            r = _turn(ses, 300)
            return did, [(dz, u is not None) for dz, u in h], r["status"], r["turned_deg"]
    as_1 = run("1")
    assert run("4", felt="vial") == run("4") != as_1
    assert run("4", felt=None) == as_1                       # it stands in a hole: nothing is felt for
    assert run("4", wide=0.034, felt="vial") == run("1", wide=0.034)
    monkeypatch.setenv(LG.ENV, "4")
    held = types.SimpleNamespace(felt=None, opening=lambda s: 0.021, gripped=lambda s: "vial" if s == "left" else "vial_cap")
    assert LG.falls(held, "right", "tip", "vial_cap") and LG.falls(held, "right", "nip", "x_cap") and not LG.falls(held, "right", "tip", "x_cap")
