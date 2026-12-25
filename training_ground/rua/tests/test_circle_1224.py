"""HOST2_CIRCLE: circle(hand, radius_m, rounds).  The robot's own model, a made-up room, a motion loop that follows the plan exactly; no simulator, no physics: what the grip does is not tested here."""
import importlib
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import circle as CI  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import circle as GC  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import closing as CL  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import session as SM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.tests.test_around_1222 import finder, rod  # noqa: E402
from rua.tests.test_doors6_1223 import ses  # noqa: E402,F401

AT = {"right": np.array([0.42, -0.18, 1.12]), "left": np.array([0.42, 0.18, 1.12])}


def stand(ses, rows, monkeypatch, H, grips="flask", lose_at=None):  # noqa: F811
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    o = HW.orientation({"fingers": "forward", "palm": "left" if H == "right" else "right"}, [0, 0, 0, 1.0])
    p, R = np.array(HW.shift(list(AT[H]), o, CL.of_hand(CL.grip_from_point("pinch"), H), -1.0)), np.array(HW.rot(o)) @ np.array(S.PALM_IN_HAND[H])
    ok, q, _p, _r = s._ik_model([SM._Task(H, s.grasp_local, p, R, p, R)], s.torso + s.arm[H], s.qdict(s.tgt), seeds=s._seeds({H}))
    assert ok
    s.tgt = np.array([{**q, **S.shape_joint_q(H, "pinch", S.aperture_to_t("pinch", 0.05))}[n] for n in s.names])
    s.q, s.root_R, s.root_p, s._finder, s.logged = s.tgt.copy(), np.eye(3), s.pAc - [0, 0, S.FLOOR_BELOW_ORIGIN_M], finder(rows), []
    s.log, s.on_fixed, s.speed_cap, s.push_level, s.go_straight, s.objects, s.ran, s.held_now = s.logged.append, lambda h: None, None, {}, False, {}, [], grips
    s.gripped = lambda h: s.held_now if h == H else None
    s.fitted = lambda h: ()
    s.hand_pose = lambda side, local=None: s._model_pose(s.qdict(s.tgt), side, s.grasp_local)[:2]
    s._outcome = lambda c, st, n, reason=None, message="", **x: dict(control=c, status=st, steps=n, reason=reason, message=message, **x)

    def servo(control, tasks, joints, max_steps, *, watch, path, n_path, ref_fn, on_tick):
        n, ids = int(n_path[-1]), [s.J[j] for j in joints]
        assert n < max_steps
        for k in range(n):
            z = float(np.interp(k + 1, n_path, np.arange(len(n_path)))) / (len(n_path) - 1)
            x = z * (len(path) - 1)
            i = min(int(x), len(path) - 2)
            s.tgt[ids] = path[i] + (x - i) * (path[i + 1] - path[i])
            s.held_now = None if lose_at is not None and z > lose_at else s.held_now
            s.ran.append((s.hand_pose(H)[0], s.hand_pose(H)[1]))
            r = on_tick(k, z)
            if r is not None:
                return s._outcome(control, r[0], k + 1, reason=r[1], message=r[2])
        return s._outcome(control, "reached", n, message="reached")
    s._servo = servo
    from rua.bodies.unitree_g1d_dex3 import around as AW
    monkeypatch.setattr(AW, "_world", lambda x, side: (R, s.root_p + p))
    return s


def go(s, H, **k):
    return GC.run(s, dict(control="circle", hand=H, **{"radius_m": 0.02, "rounds": 3.0, **k}), SM._Task, SM.SIDES)


@pytest.mark.parametrize("deg", CI.SIDES_DEG)
def test_the_circle_begins_and_ends_at_the_hand_and_is_level(deg):
    p = np.array([0.5, -0.1, 1.0])
    c = CI.Circle(p, np.eye(3), 0.015, 2, deg)
    P = np.array([c.ref(z)[0] for z in np.linspace(0, 1, 97)])
    assert np.allclose(P[0], p) and np.allclose(P[-1], p) and np.ptp(P[:, 2]) < 1e-12
    assert np.allclose(np.linalg.norm(P - c.mid, axis=1), 0.015) and abs(c.length - 4 * math.pi * 0.015) < 1e-12


def test_which_way_round_and_how_fast():
    p = np.zeros(3)
    for sg in (1, -1):
        c = CI.Circle(p, np.eye(3), 0.02, 2 * sg, 180)
        n = CI.Count(c, None, 1 / 120)
        for z in np.linspace(0, 1, 200):
            assert n.see(c.ref(z)[0], z, None) is None
        assert abs(n.rounds - 2 * sg) < 1e-6
    assert CI.speed(0.15, 0.5, 0.02) == pytest.approx(0.1) and CI.speed(0.15, 0.5, 0.06) == pytest.approx(0.15), "never faster than a move, nor bent harder than a move speeds up"


@pytest.mark.parametrize("H", ["left", "right"])
def test_either_hand_goes_round_in_one_motion_turned_as_it_is(ses, monkeypatch, H):  # noqa: F811
    s = stand(ses, [], monkeypatch, H)
    p0, R0 = s.hand_pose(H)
    o = go(s, H)
    P, turn = np.array([p for p, _ in s.ran]), max(math.degrees(np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1))) for _, R in s.ran)
    assert not s.logged and o["status"] == "reached" and o["rounds_made"] == pytest.approx(3.0, abs=0.05)
    assert np.linalg.norm(P[-1] - p0) < 0.002 and np.ptp(P[:, 2]) < 0.003 and turn < 1.5
    assert np.ptp(P[:, 0]) == pytest.approx(0.04, abs=0.003) and np.ptp(P[:, 1]) == pytest.approx(0.04, abs=0.003)
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) / s.dt
    assert v.max() < S.HELD_V_MS + 0.01, "no faster than a held thing is moved"


def test_a_blocked_side_is_left_for_another_and_no_free_side_moves_nothing(ses, monkeypatch):  # noqa: F811
    free = stand(ses, [], monkeypatch, "right")
    side0 = go(free, "right")["circle_mid"]
    p = free.hand_pose("right")[0]
    ring = [rod(f"post {i}", -1, (p[0] + 0.115 * math.cos(a), p[1] + 0.115 * math.sin(a), p[2]), 0.012, 0.25) for i, a in enumerate(np.linspace(0, 2 * math.pi, 16, endpoint=False))]
    s = stand(ses, ring, monkeypatch, "right")
    before = s.tgt.copy()
    o = go(s, "right", radius_m=0.06)
    assert not s.logged and o["status"] in ("stopped", "refused") and o["steps" if "steps" in o else "status"] in (0, "refused") and np.array_equal(before, s.tgt) and not s.ran, "a circle that is not whole is not begun"
    assert "post" in o["message"] and side0


def test_it_ends_when_the_grip_is_gone(ses, monkeypatch):  # noqa: F811
    s = stand(ses, [], monkeypatch, "right", lose_at=0.5)
    o = go(s, "right")
    assert (o["status"], o["reason"]) == ("stopped", "grip_lost") and 1.3 < o["rounds_made"] < 1.8 and "no longer grips flask" in o["message"]


def test_off_the_contract_is_todays_and_on_it_checks_what_it_is_given(monkeypatch):
    from rua.bodies._twohand import contract as C
    from rua.bodies.unitree_h2plus import spec as H2

    try:
        monkeypatch.setenv("HOST2_CIRCLE", "0")
        C = importlib.reload(C)
        assert "circle" not in C.CONTROLS and "circle" not in C.FIELDS
        monkeypatch.setenv("HOST2_CIRCLE", "1")
        C = importlib.reload(C)
        from rua.host2 import step_session as SS
        assert SS.short_signature("circle") == "circle(hand, radius_m, [rounds, speed_m_s])" and SS.by_place("circle") == ("hand", "radius_m", "rounds")
        assert HW.loose("circle", ("right",), {"radius": 0.02, "rounds": 3}, C.FIELDS["circle"], [])[2].get("radius_m") == 0.02
        for sp in (S.SPEC, H2.SPEC):
            assert C.validate_action(dict(control="circle", hand="left", radius_m=0.02), sp)["rounds"] == 1.0
            for bad in (dict(radius_m=0.2), dict(radius_m=0.02, rounds=0.1), dict(radius_m=0.02, xyz=[0, 0, 1]), {}):
                with pytest.raises(C.ContractError):
                    C.validate_action(dict(control="circle", hand="left", **bad), sp)
    finally:
        monkeypatch.setenv("HOST2_CIRCLE", "0")
        importlib.reload(C)


def test_its_look_at_the_room_is_the_one_a_move_gets(ses, monkeypatch):  # noqa: F811
    """A post beside a straight way of the hand, nearer and nearer: the finder's own verdict on a move (way: None = free) and this look agree at every distance."""
    from rua.bodies.unitree_g1d_dex3 import around as AW
    said = []
    for off in (0.05, 0.06, 0.07, 0.075, 0.08, 0.085, 0.09, 0.095, 0.10, 0.11, 0.13, 0.16):
        s = stand(ses, [], monkeypatch, "right")
        p, R = s.hand_pose("right")
        s = stand(ses, [rod("post", -1, (p[0] + 0.02, p[1] + 0.10 + off, p[2]), 0.012, 0.4)], monkeypatch, "right")
        t = SM._Task("right", s.grasp_local, p, R, p + [0, 0.10, 0], R)
        js, q0 = list(s.arm["right"]), s.qdict(s.tgt)
        Q, ok = s._plan([t], js, q0, lambda x, z: x.ref(z))
        assert ok == 1.0
        monkeypatch.setattr(AW.AR.Finder, "_search", lambda self, *a, **k: (None, {}))         # only the look, no way round
        monkeypatch.setattr(AW.AR.Finder, "_by_its_line", lambda self, *a, **k: None)
        monkeypatch.setattr(AW.AR.Finder, "_tips", lambda self, *a, **k: None)
        w = AW.look(s, [t], js, q0, Q, (0.15, 45.0))
        mine = GC.look(s, "right", js, q0).share(Q)
        said.append((off, w is None, mine[0] >= 1.0))
        assert not s.logged and (w is None) == (mine[0] >= 1.0), (off, None if w is None else w.info, mine)
    assert {a for _o, a, _b in said} == {True, False}, f"both kinds must occur: {said}"


def test_both_hands_on_one_thing_moves_nothing(ses, monkeypatch):  # noqa: F811
    s = stand(ses, [], monkeypatch, "right")
    s.gripped = lambda h: "flask"
    o = go(s, "right")
    assert o["status"] == "stopped" and o["reason"] == "in_the_way" and "the left hand holds flask too" in o["message"] and not s.ran


def test_one_call_goes_no_longer_way_than_a_move():
    num = lambda n, v, lo, hi: float(v)  # noqa: E731
    out = {}
    CI.check(dict(radius_m=0.06, rounds=-3.9), out, num, None, S.SPEC, ValueError)
    assert out["rounds"] == -3.9
    with pytest.raises(ValueError, match="1.88 m; one call goes at most 1.5 m, that is 4.0 rounds"):
        CI.check(dict(radius_m=0.06, rounds=5), out, num, None, S.SPEC, ValueError)


def test_the_line_in_the_manual_says_what_the_control_does(monkeypatch):
    """A swirl's list of controls has the line, no other step's has; its numbers are the control's own; nothing of how the lab counts.  Four of its words are an earlier check's."""
    from rua.host2 import manual as M

    for b in ("unitree_g1d_dex3", "unitree_h2plus"):
        monkeypatch.setenv("HOST2_CIRCLE", "0")
        off = {c: M.serve(b, c)["controls"] for c in ("swirl", "pick")}
        monkeypatch.setenv("HOST2_CIRCLE", "1")
        assert M.serve(b, "pick")["controls"] == off["pick"]
        got = M.serve(b, "swirl")["controls"]
        line = got.pop("circle")
        assert got == off["swirl"] and "circle" not in off["swirl"]
        assert "0.005 .. 0.06" in line and "0.25 to 10" in line and "1.5 m of way" in line and all(w in line for w in ("contact", "grip_lost", "no_progress", "in_the_way", "IK_UNREACHABLE", "rounds_made"))
        assert not any(w in line for w in ("judge", "count of", "success", "should"))
