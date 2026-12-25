"""12-22: the second body (Unitree H2 Plus) with the training interface of the first: push_n, short manual, reach table, standing distance, ready
posture, the fingertip grips; and what the body-neutral seams say for each body.  No simulator."""
from __future__ import annotations

import json
import math
import re
import types
from pathlib import Path

import numpy as np
import pytest

from rua.bodies._twohand import contract as C
from rua.bodies.unitree_g1d_dex3 import manual as GM, spec as GS
from rua.bodies.unitree_h2plus import manual as M, spec as S

H = "right"


@pytest.fixture(scope="module")
def model():
    kin = pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
    return kin.Model()


# ---------------------------------------------------------------- controls
def test_push_n_is_taken_by_the_three_motions_inside_the_bodys_range():
    lo, hi = S.PUSH_RANGE_N
    mv = {"control": "move", "hand": "right", "xyz": [0.4, -0.2, 1.1]}
    assert C.validate_action({**mv, "push_n": 40}, S.SPEC)["push_n"] == 40
    pose = {"xyz": [0.4, 0.2, 1.1]}
    assert C.validate_action({"control": "move_both", "left": pose, "right": {"xyz": [0.4, -0.2, 1.1]}, "push_n": lo}, S.SPEC)["push_n"] == lo
    assert C.validate_action({"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 30, "push_n": hi}, S.SPEC)["push_n"] == hi
    for bad in (lo - 1, hi + 1):
        with pytest.raises(C.ContractError):
            C.validate_action({**mv, "push_n": bad}, S.SPEC)


def test_push_range_is_what_the_arm_motors_give():
    eff = {"shoulder_roll": 60.0, "shoulder_yaw": 60.0, "elbow": 60.0}
    assert S.PUSH_RANGE_N[1] <= min(eff.values()) / 0.72 and S.PUSH_RANGE_N[1] > S.CONTACT_STOP_N


def test_finger_joints_go_by_their_short_names_on_both_bodies():
    q = C.validate_action({"control": "fingers", "hand": "right", "q": {"index_PIP": 0.5, "thumb_IP": 0.1}}, S.SPEC)["q"]
    assert q == {"right_index_PIP": 0.5, "right_thumb_IP": 0.1}
    assert C.validate_action({"control": "fingers", "hand": "left", "q": {"thumb_1": 0.1}}, GS.SPEC)["q"] == {"left_hand_thumb_1_joint": 0.1}
    full = {"right_index_PIP": 0.5}
    assert C.validate_action({"control": "fingers", "hand": "right", "q": full}, S.SPEC)["q"] == full
    for bad in ("PIP", "index_9", "left_index_PIP"):                      # not one joint of this hand
        with pytest.raises(C.ContractError):
            C.validate_action({"control": "fingers", "hand": "right", "q": {bad: 0.1}}, S.SPEC)


# ---------------------------------------------------------------- the short manual
def test_short_manual_has_every_control_and_shape_and_no_open_field():
    s, g = M.short("pick"), GM.short("pick")
    assert set(s) == {"robot", "controls", "points"} == set(g) and set(s["controls"]) == set(g["controls"]) == set(C.CONTROLS)
    text = s["robot"] + "\n" + "\n".join(s["controls"].values())
    assert not re.search(r"\{[a-z_0-9]*(:[^}]*)?\}", text.replace("{'xyz': .., 'fingers': .., 'palm': ..}", "").replace("{'index_PIP': 0.5, ..}", "").replace("{link, object, at}", ""))
    for shape in S.SPEC.shapes:
        assert re.search(rf"\b{shape}\b", s["robot"]), shape
    assert "chassis" not in text and "column" not in text and "push_n (2 .. 80 N" in text
    assert len(text) < 1.25 * len(g["robot"] + "".join(g["controls"].values()))


def test_short_manual_is_what_the_host_serves():
    from rua.host2 import manual as HM
    r = HM.serve("unitree_h2plus", "door", "short")
    assert r["form"] == "short" and set(r["controls"]) == set(C.CONTROLS) and "Unitree H2 Plus" in r["text"]


def test_short_manual_numbers_are_the_bodys():
    n = M.numbers_short()
    assert n["front"] == S.FOOT_X_M[1] and n["pu1"] == S.PUSH_RANGE_N[1] and n["h0"] == S.POSTURE["height_m"][0]
    assert n["wp"] == pytest.approx(math.degrees(0.576), abs=0.6) and n["wy"] == pytest.approx(math.degrees(1.222), abs=0.6)
    assert n["ready_z"] - 0.063 > 0.9 + 0.03                                # ready hands: over the bench tops


# ---------------------------------------------------------------- the hand's shapes, on the maker's meshes and kinematics
def _pads(model, shape, s):
    a, b = S.SHAPE_Q[shape]["open"], S.SHAPE_Q[shape]["closed"]
    q = {k: a.get(k, 0.0) + s * (b.get(k, 0.0) - a.get(k, 0.0)) for k in set(a) | set(b)}
    T = model.fk({f"{H}_{k}": v for k, v in q.items()})
    Rp, pp = (x[0] for x in T[f"{H}_hand_C_MC"])

    def pad(f):
        R, p = (x[0] for x in T[f"{H}_{f}_DP"])
        return (R @ np.array(S.SHAPE_PADS.get(shape, S.PAD_IN_DP)[f]) + p - pp) @ Rp, R.T @ Rp
    return pad("thumb"), [pad(f) for f in S.OPPOSING[shape]], T, Rp, pp


def test_nip_brings_the_two_fingertips_together_face_to_face(model):
    tab = S.APERTURE_TABLE["nip"]
    n45 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)                       # the surface between the pad's and the finger's direction, in the finger's end link
    for i, want in enumerate(tab):
        (t, Rt), [(x, Rx)], *_ = _pads(model, "nip", i / (len(tab) - 1))
        assert np.linalg.norm(t - x) == pytest.approx(want, abs=0.0006)
        if 0 < i < len(tab) - 1:
            assert float((n45 @ Rt) @ -(n45 @ Rx)) > math.cos(math.radians(4)), i
    assert S.APERTURE_TABLE["nip"][0] < 0.05 and S.SPEC.shapes["nip"]["aperture_max_m"] == S.APERTURE_TABLE["nip"][0]


def test_tip_is_the_pinch_with_folded_fingers():
    for k in ("open", "closed"):
        assert {j: v for j, v in S.SHAPE_Q["tip"][k].items() if j.split("_")[0] in ("thumb", "index")} == {j: v for j, v in S.SHAPE_Q["pinch"][k].items() if j.split("_")[0] in ("thumb", "index")}
        assert {j: S.SHAPE_Q["tip"][k][j] for j in S.TIP_FOLD_RAD} == S.TIP_FOLD_RAD
    for sh in ("tip", "nip", "hook"):
        for k in ("open", "closed"):
            for j, v in (S.SHAPE_Q[sh][k] or {}).items():
                lo, hi = S.FINGER_LIMIT_RAD[j]
                assert lo - 1e-9 <= v <= hi + 1e-9, (sh, j)


def _cloud(model, T, Rp, pp, finger):
    out = [(model.mesh_vertices(l) @ T[l][0][0].T + T[l][1][0] - pp) @ Rp for l in model.links if l.startswith(f"{H}_{finger}_") and len(model.mesh_vertices(l))]
    return np.concatenate(out)


def test_what_hangs_lower_than_the_pads(model):
    """The numbers of the short manual: idle fingers straight down, the level line and the lowest points between the two pitches, the hook's bent part."""
    for shape, past in S.IDLE_FINGERS_PAST_PADS_M.items():
        s = 0.8 if shape == "nip" else 0.94                              # about 10 mm between the pads
        (t, _), xs, T, Rp, pp = _pads(model, shape, s)
        x = np.mean([p for p, _ in xs], axis=0)
        mid, line = (t + x) / 2, (x - t) / np.linalg.norm(x - t)
        idle = [f for f in ("middle", "ring", "pinky") if f not in S.OPPOSING[shape]]
        assert max(_cloud(model, T, Rp, pp, f)[:, 2].max() for f in idle) - mid[2] == pytest.approx(past, abs=0.0025), shape
        for pitch in S.PADS_LEVEL_PITCH_DEG:
            d = np.array([math.cos(math.radians(pitch)), 0.0, math.sin(math.radians(pitch))])          # straight down, in the palm link's axes
            assert abs(math.degrees(math.asin(line @ d))) < S.PADS_LEVEL_DEG + 0.6, (shape, pitch)
            low = {f: float((_cloud(model, T, Rp, pp, f) @ d).max() - mid @ d) for f in S.FINGERS}
            deepest = max(low.values())
            assert S.PADS_ABOVE_TIPS_M[0] - 0.001 <= deepest <= S.PADS_ABOVE_TIPS_M[1] + 0.001, (shape, pitch, low)
            assert all(low[f] < min(low["thumb"], low["index"]) for f in idle), (shape, pitch, low)
    T = model.fk({f"{H}_{k}": v for k, v in S.SHAPE_Q["hook"]["closed"].items()})
    Rp, pp = (x[0] for x in T[f"{H}_hand_C_MC"])
    v = np.concatenate([(model.mesh_vertices(l) @ T[l][0][0].T + T[l][1][0] - pp) @ Rp for l in (f"{H}_middle_MP", f"{H}_middle_DP", f"{H}_middle_elastomer") if len(model.mesh_vertices(l))])
    assert np.ptp(v[:, 2]) == pytest.approx(S.HOOK_BENT_M[0], abs=0.001) and v[:, 0].max() == pytest.approx(S.HOOK_BENT_M[1], abs=0.0015)
    assert S.HOOK_BENT_M[0] < 0.027 - 0.005                              # the room behind the labs' door bars


# ---------------------------------------------------------------- reach, standing distance, ready posture
def test_reach_table_has_the_first_bodys_format_and_says_so_in_the_facts(monkeypatch):
    from rua.skills import _facts as F, _terms as TM
    t, g = (json.loads((Path(F.__file__).resolve().parents[1] / "bodies" / b / "reach_table.json").read_text()) for b in ("unitree_h2plus", "unitree_g1d_dex3"))
    assert set(t) == set(g) and set(g["z_m"]) <= set(t["z_m"]) and t["y_own_side_m"] == g["y_own_side_m"] and set(t["max_x_m"]) == set(g["max_x_m"])
    assert all(len(rows) == len(t["z_m"]) for rows in t["max_x_m"].values())
    assert F.reach_x(t, "palm_down", 0.15, 1.0) > 0.8 and F.reach_x(t, "side", 0.15, 0.8) is None
    monkeypatch.setattr(F, "at", lambda s, p: np.asarray(p, float))
    monkeypatch.setattr(TM, "body_of", lambda s: s.ad.name)

    def ses(name, **kw):
        return types.SimpleNamespace(bs=None, inner=None, ad=types.SimpleNamespace(name=name, **kw))
    h = ses("unitree_h2plus", front_x=S.FOOT_X_M[1], front_name="the toes", reach_lower=lambda b: (0.0, 0.6))
    s = F.reach_line(h, (0.62, 0.1, 0.82), "the key")
    assert "ahead of the toes" in s and "nowhere palm right" in s and "cm lower than upright" in s
    low = ses("unitree_h2plus", front_x=S.FOOT_X_M[1], front_name="the toes", reach_lower=lambda b: (0.3, 0.6))
    assert "nowhere" not in F.reach_line(low, (0.62, 0.1, 0.82), "the key")
    s = F.reach_line(ses("unitree_g1d_dex3", front_x=GS.CHASSIS_FRONT_X_M), (0.62, 0.1, 0.82), "the key")
    assert "ahead of the chassis front" in s and "upright" not in s
    assert F.front_x(ses("unitree_h2plus", front_x=0.16)) == 0.16 and F.front_x(ses("unitree_g1d_dex3")) == GS.CHASSIS_FRONT_X_M


def _adapter(v=None):
    from rua.host2 import bodies as B
    a = object.__new__(B.H2Plus)
    src = __import__("inspect").getsource(B.H2Plus.__init__)
    a.S, a.spec, a.front_x = S, S.SPEC, float(S.FOOT_X_M[1])
    a.v_default = float(re.search(r'HOST2_H2PLUS_V_M"\) or ([0-9.]+)\)', src).group(1)) if v is None else v
    return a


def test_the_room_takes_this_body_at_its_standing_distance():
    from rua.host2.room import nav as N, tables as T
    try:
        room = T.load("lab1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no room table here: {e}")
    occ, fp = N.Occupancy(room), tuple(float(v) for v in S.FOOTPRINT_M)
    from rua.host2.scene import PATH_MARGIN_M
    r = max(-fp[2], fp[3]) + PATH_MARGIN_M

    def refused(a):
        st = {k: v for k, v in N.stations_for_body(room, occ, a, r, fp).items() if v}
        return [k for k, v in st.items() if v["approach_v_m"] is None or v["approach_v_m"] > a.v_default + 1e-9], len(st)
    bad, n = refused(_adapter())
    assert len(bad) <= 2 and n > 60, bad
    assert len(refused(_adapter(0.14))[0]) == n                          # where it stood before 12-22: no station took it


def test_ready_and_walking_poses_have_a_joint_solution():
    from rua.bodies.unitree_h2plus import session as SM
    from rua.bodies.unitree_h2plus.checks import reach_table as R
    from rua.host2.bodies import H2Plus as A
    s = R.model_session()
    (x, y), z = A.READY_XY_M[0], A.READY_Z_M[0]
    assert R.solved(s, x, y, z, 0.0, 0.0, -90.0)
    assert x + 0.105 < S.FOOT_X_M[1] + 0.24 + 0.02                       # the fingertips end about where the bench begins at the standing distance
    assert SM.Session is not None


# ---------------------------------------------------------------- the shared state line
def test_state_line_names_what_is_lowered():
    from rua.host2 import step_session as SS
    hands = {"left": {"xyz": [0.2, 0.3, 1.15], "holding": None}, "right": {"xyz": [0.2, -0.3, 1.15], "holding": None}}
    base = {"station": "mt_xpr204e", "u_m": 0.0, "v_m": 0.24}

    def line(post):
        return SS.state_line({"hands": hands, "base": base, "posture": post})
    h = {"height_of": "pelvis", "height_rest_m": 1.0388}
    assert "pelvis" not in line({**h, "height_m": 1.0388, "lean_deg": 0.0, "turn_deg": 0.0})
    assert "pelvis 0.85 m, lean 0.0" in line({**h, "height_m": 0.85, "lean_deg": 0.0, "turn_deg": 0.0})
    assert "column 0.3 m, lean 0.0" in line({"height_m": 0.3, "lean_deg": 0.0, "turn_deg": 0.0}) and "column" not in line({"height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0})


def test_a_gripped_thing_is_lifted_at_the_carrying_speed_from_the_start():
    """As the G1-D: the held speed counts from the grip on, not only once the thing is off the bench."""
    from rua.bodies.unitree_h2plus.session import Session
    s = object.__new__(Session)
    s.holding, s.gripped = {"left": None, "right": None}, {"left": None, "right": "bottle"}
    assert s._speeds(["right"])[0] == S.HELD_V_MS and s._speeds(["left"])[0] == S.FREE_V_MS
    assert s._speeds(["right"], {"speed_m_s": 0.3})[0] == S.HELD_V_MS and s._speeds(["right"], {"speed_m_s": 0.05})[0] == 0.05


def test_the_finger_skin_reaches_both_hands_and_nothing_else(monkeypatch):
    """HOST2_FINGER_SKIN=1 (the training launcher): the lab's pad friction on this body's fingers and palms too, the same numbers as on the G1-D."""
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics, UsdShade
    from rua.bodies._twohand import skin
    from rua.bodies.unitree_h2plus import session as SM
    from rua.bodies.unitree_h2plus.model import kin
    assert skin.SKIN == GS.FINGER_SKIN and skin.ENV == GS.FINGER_SKIN_ENV
    links = list(kin.Model().links)

    def stage():
        st = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(st, "/World/Robot")
        for l in links:
            UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(st, f"/World/Robot/{l}").GetPrim())
        return st
    monkeypatch.setenv(skin.ENV, "0")
    assert SM.finger_skin("/World/Robot", stage()) == 0
    monkeypatch.setenv(skin.ENV, "1")
    st = stage()
    n = SM.finger_skin("/World/Robot", st)
    got = [l for l in links if UsdShade.MaterialBindingAPI(st.GetPrimAtPath(f"/World/Robot/{l}")).GetDirectBinding("physics").GetMaterialPath()]
    assert len(got) == n > 40 and all(any(l.startswith(f"{s}_{g}") for s in ("left", "right") for g in ("hand", "thumb", "index", "middle", "ring", "pinky")) for l in got)
    assert not [l for l in got if "arm" in l or "wrist" in l or "elbow" in l] and "right_index_elastomer" in got and "left_hand_C_MC" in got


def test_the_fingers_of_a_shape_close_in_step():
    """Every joint reaches its goal at the same time, whatever its way; the closing takes what the longest way takes."""
    from rua.bodies.unitree_h2plus.session import Session
    s = object.__new__(Session)
    names = ["right_thumb_CMC_FE", "right_thumb_IP", "right_index_PIP"]
    s.idx = {n: i for i, n in enumerate(names)}
    s.q, s.qd, s.q_cmd = np.array([1.9, 0.6, 0.2]), np.zeros(3), np.array([1.9, 0.6, 0.2])
    s.finger_cmd, s.H_keep, seen = {"right": False}, {"right": None}, []

    def tick():
        s.qd = (s.q_cmd - s.q) / S.CONTROL_DT_S
        s.q = s.q_cmd.copy()
        seen.append(s.q.copy())
    s._tick = tick
    start, goal = s.q.copy(), dict(zip(names, (1.8, 0.1, 1.0)))
    k, short, moving = s._drive_fingers("right", goal)
    share = (np.array(seen) - start) / (np.array(list(goal.values())) - start)
    assert np.ptp(share[: k - 2], axis=1).max() < 0.02 and not any(short.values()) and not moving
    assert k * S.CONTROL_DT_S == pytest.approx(0.8 / S.FINGER_SPEED_RADS, abs=0.05)


def test_the_idle_fingers_of_nip_leave_the_index_finger_room():
    from scipy.spatial import cKDTree
    from rua.bodies.unitree_h2plus.model import kin
    m, sh = kin.Model(), S.SHAPE_Q["nip"]
    for s_ in (0.0, 0.5):
        q = {f"right_{k}": sh["open"].get(k, 0) + s_ * (sh["closed"].get(k, 0) - sh["open"].get(k, 0)) for k in set(sh["open"]) | set(sh["closed"])}
        T = m.fk(q)
        P = {f: np.concatenate([m.mesh_vertices(l)[::3] @ T[l][0][0].T + T[l][1][0] for l in m.links if l.startswith(f"right_{f}_") and len(m.mesh_vertices(l))]) for f in ("index", "middle")}
        assert cKDTree(P["middle"]).query(P["index"])[0].min() > 0.0008


def test_in_nip_the_thumb_stays_and_in_tip_both_pads_close(model):
    """What the manual says of the two small grips: over the last 20 mm of opening the thumb's tip of nip moves 3 mm, the index 19; in tip both pads move, 10 and 9 mm."""
    def way(shape):
        tab = np.array(S.APERTURE_TABLE[shape])
        at = [float(np.interp(-w, -tab, np.linspace(0, 1, len(tab)))) for w in (0.020, 0.002)]
        p = [_pads(model, shape, s) for s in at]
        return np.linalg.norm(p[1][0][0] - p[0][0][0]), np.linalg.norm(p[1][1][0][0] - p[0][1][0][0])
    thumb, index = way("nip")
    assert 0.002 < thumb < 0.004 and index > 0.017
    thumb, index = way("tip")
    assert thumb == pytest.approx(0.010, abs=0.001) and index == pytest.approx(0.009, abs=0.001)


# ---------------------------------------------------------------- the helper's hand-over
def _taking(monkeypatch):
    """The adapter with a session of the robot model only; what it would write is kept instead of written."""
    from rua.bodies.unitree_h2plus import session as SM
    from rua.bodies.unitree_h2plus.checks import reach_table as R
    from rua.host2 import bodies as B
    a = object.__new__(B.H2Plus)
    a.S, a.SM, a.spec, a._ready = S, SM, S.SPEC, {}
    ses = R.model_session()
    ses.base, ses.q = (12.0, 3.0, 0.7), ses.q_cmd.copy()
    ses.fing = {h: [f"{h}_{j}" for j in S.FINGER_LIMIT_RAD] for h in ("left", "right")}
    ses.hand, ses.gripped = {h: {"shape": "open", "value": None} for h in ("left", "right")}, {"left": None, "right": None}
    ses.robot = types.SimpleNamespace(data=types.SimpleNamespace(default_joint_pos=np.zeros((1, len(ses.names)))))
    kept = {}
    monkeypatch.setattr(a, "_set_joints", lambda s, q, cmd: kept.update(q=q.copy(), cmd=cmd.copy(), writes=kept.get("writes", 0) + 1), raising=False)
    monkeypatch.setattr(a, "_ticks", lambda s, n: kept.update(ticks=n), raising=False)
    return a, ses, kept


def test_take_puts_the_item_upright_into_the_hand_by_every_recorded_grip(monkeypatch):
    from rua.host2.labtask import assist as AS
    from rua.host2.room.carry import q2R
    lib = AS.grips("unitree_h2plus")
    assert lib["body"] == "unitree_h2plus" and lib["grips"]
    for g in lib["grips"]:
        assert g["shape"] in S.SHAPE_Q and g["hand"] in ("left", "right") and set(g["joints"]) == set(g["targets"]) and g["evidence"]
        for n, v in g["targets"].items():
            lo, hi = S.FINGER_LIMIT_RAD[n.split("_", 1)[1]]
            assert lo - 0.05 <= v <= hi + 0.05, n
        a, ses, kept = _taking(monkeypatch)
        put = []
        r = a.take(ses, "thing", g, put.append, lambda: True)
        assert r["ok"], r
        assert kept["writes"] == len(put) == 2 and kept["ticks"] == a.TAKE_TICKS                # once more after the sensing was re-made
        R = q2R(put[-1][3:])
        assert R[2, 2] > 0.9999                                                                    # the item stands upright in the hand
        p, side = a.to_action(ses, np.array(put[-1][:3])), 1.0 if g["hand"] == "left" else -1.0
        assert abs(p[0] - S.CARRY_HELD_M[0]) < 0.25 and side * p[1] > 0.1 and p[2] > 0.95          # beside the body, over the benches
        assert all(kept["q"][ses.idx[n]] == v for n, v in g["joints"].items()) and all(kept["cmd"][ses.idx[n]] == v for n, v in g["targets"].items())
        assert ses.hand[g["hand"]]["shape"] == g["shape"]


def test_every_grip_exists_for_both_hands():
    from rua.host2.labtask import assist as AS
    G = AS.grips("unitree_h2plus")["grips"]
    for k in {k for g in G for k in g["kinds"]}:
        assert {g["hand"] for g in G if k in g["kinds"]} == {"left", "right"}, k


# ---------------------------------------------------------------- the grip point: where a hand is said to be = where a thing is held
def test_grip_points_are_where_the_pads_meet_on_the_robot_model(model):
    from rua.bodies.unitree_h2plus import closing as CL, session as SM
    g = np.array(S.GRASP_POINT[H])
    assert set(CL.GRIP_M) == set(CL.HOLDS_MM) == {"pinch", "tip", "tripod", "nip", "lateral"}
    for shape, mm in CL.HOLDS_MM.items():
        tab = S.APERTURE_TABLE[shape]
        (t, _R), xs, *_ = _pads(model, shape, float(np.interp(-1e-3 * mm, [-v for v in tab], np.linspace(0, 1, len(tab)))))
        mid = SM.R_REF @ (0.5 * (t + np.mean([x for x, _R in xs], axis=0)) - g)
        off = CL.grip_from_point(shape)
        assert np.linalg.norm(mid - np.array([off[0], -off[1], off[2]])) < 0.0015, shape       # the right hand is the left one mirrored
    assert CL.grip_from_point("open") == CL.grip_from_point("power") == [0.0, 0.0, 0.0]


def test_the_things_own_place_is_the_hands_place_to_give(model):
    """What the driver sends for 'the tip at the vial': the point the body's move places, such that the pads end round the vial."""
    from rua.bodies.unitree_h2plus import session as SM
    from rua.host2 import hand_words as HW
    P, vial = M.short("pick")["points"], [0.645, -0.137, 0.945]
    for side, sg in (("left", 1.0), ("right", -1.0)):
        now = {"shape": "tip", "xyz": [0.2, sg * 0.3, 1.15], "quat_xyzw": [0, 0, 0, 1]}
        q = HW.orientation({"fingers": "forward-down", "palm": None}, now["quat_xyzw"])
        off = HW.offset(P, side, now)
        sent = HW.shift(vial, q, off, -1.0)
        assert 0.03 < np.linalg.norm(np.array(sent) - vial) < 0.05                                 # the pads meet 4 cm beside the point the move places
        back = HW.shift(sent, q, off)
        assert np.allclose(back, vial, atol=2e-4)
        closed = np.array(SM.R_REF) @ (np.array(S.PINCH_POINT_IN_PALM["tip"]) * [1, -sg, 1] - np.array(S.GRASP_POINT[side]))
        assert np.linalg.norm(np.array(off) - closed) < 0.004                                      # and near where the empty pads touch


def test_the_height_table_is_the_hands_own_and_the_facts_can_read_it():
    from rua.bodies.unitree_g1d_dex3 import closing as GC
    from rua.bodies.unitree_h2plus import closing as CL
    from rua.bodies.unitree_h2plus.checks import hand_low
    assert [w[0] for w in CL.WAYS] == [w[0] for w in GC.WAYS]
    assert hand_low.table() == CL.LOW_MM
    t = CL.low_table()
    assert t["power"]["palm down"] == pytest.approx(1e3 * S.SHAPE_OUT_M["power"], abs=1) and t["power"]["palm sideways"] == pytest.approx(1e3 * S.HAND_BELOW_GRASP_POINT_M, abs=1)
    assert all(set(r) == {"opens_mm", *(w[0] for w in CL.WAYS)} for r in t.values())


# ---------------------------------------------------------------- 12-22 evening: what a training on the ester task needed
def test_the_kinds_of_step_with_measured_facts_have_their_paragraph():
    plain = M.short()["robot"]
    for c in ("door", "part", "uncap", "recap", "pipette"):
        t = M.short(c)["robot"]
        assert t.startswith(plain) and "Measured with this hand" in t and "{" not in t
    assert M.short("press")["robot"] == plain


def test_base_text_follows_the_setting(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "0")
    assert "Refused ARMS_NOT_CLEAR while" in M.short()["controls"]["base"]
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    t = M.short()["controls"]["base"]
    assert "by itself" in t and f"{S.TUCK_X_MAX_M:.2f} m" in t and "{" not in t


def test_tucked_empty_hands_are_above_a_bench_top():
    from rua.bodies.unitree_h2plus.checks import reach_table as RT
    ses = RT.model_session()
    for h in C.HANDS:
        q = ses.q_cmd.copy()
        for n, v in zip(ses.arm[h], ses._carry_arm(h)):
            q[ses.idx[n]] = v
        p = ses._hand_model(h, q, S.GRASP_POINT[h])[0]
        assert p[2] > 0.90 + 0.10 and p[0] < S.TUCK_X_MAX_M, (h, p)              # the room's benches are 0.90 m high; the old hanging arm had the hand at 0.885


def _gripping(monkeypatch=None):
    """The session's kinematics with a hand that grips a cap at (0.55, -0.12, 1.0); the servo moves the joints straight to the reference."""
    from rua.bodies.unitree_h2plus import closing as CL, session as SM
    from rua.bodies.unitree_h2plus.checks import reach_table as RT
    ses = RT.model_session()
    g = np.array(CL.grip_from_point("tripod")); g[1] = -g[1]
    c, H0 = np.array([0.55, -0.12, 1.0]), SM.euler_H(0.0, 90.0, 0.0)
    p0, dofs = c - H0 @ g, ses.waist + ses.arm[H]
    t = SM.Task(H, S.GRASP_POINT[H], lambda s: (p0, H0))
    q = ses.q_cmd.copy()
    for _ in range(250):
        for n, d in zip(dofs, ses._ik(q, [t], ses._refs([t], 1.0), dofs)):
            q[ses.idx[n]] += d
    ses.q_cmd[:] = q
    ses.q = ses.q_cmd.copy()
    ses.fing = {h: [f"{h}_{j}" for j in S.FINGER_LIMIT_RAD] for h in C.HANDS}
    ses.hand = {h: {"shape": "tripod" if h == H else "open", "value": None} for h in C.HANDS}
    ses.gripped, ses.holding = {H: "cap", "left": None}, {H: None, "left": None}
    ses._hand_meas = lambda s, pt=None: ses._hand_model(s, ses.q_cmd, S.GRASP_POINT[s] if pt is None else pt)[:2]
    ses.grip_centre, ses._opening = lambda s: c, lambda s: 0.058
    n_open = []

    def drive(side, goal, max_steps=0, speed=None):
        ses.gripped[H] = "cap" if len(n_open) % 2 else None                    # opens, closes, opens ...
        n_open.append(goal)
        return 10, {}, False

    def servo(tasks, dofs, n, size, most, each=None, **k):
        for i in range(1, n + 1):
            for nm, d in zip(dofs, ses._ik(ses.q_cmd, tasks, ses._refs(tasks, i / n), dofs)):
                ses.q_cmd[ses.idx[nm]] += d
            if each:
                each(i, i / n)
        p, R = ses._hand_meas(H)
        (pr, Rr), = ses._refs(tasks, 1.0)
        ep, er = np.linalg.norm(p - pr), math.degrees(np.linalg.norm(SM.log_R(Rr @ R.T)))
        return ("reached", None, n, ep, er, {}) if ep < 0.004 and er < 2 else ("stopped", "joint_limit", n, ep, er, {"joints_at_end": ["x"], "msg": "x"})

    ses._drive_fingers, ses._servo = drive, servo
    ses._finger_contact = lambda s: {f: True for f in S.FINGERS}
    ses._watch0, ses.hit, ses._tick = (lambda leave=(): {}), None, (lambda **k: None)
    ses._outcome = lambda ctl, st, rs, n, t0, msg, **x: dict(status=st, reason=rs, steps=n, message=msg, **x)
    return ses


def test_regrip_turns_past_the_arms_arc_both_ways():
    from rua.bodies.unitree_h2plus import regrip as RG
    assert S.SPEC.turn_regrip
    for ang in (450.0, -450.0):
        r = RG.turn(_gripping(), {"hand": H, "axis": [0, 0, 1], "angle_deg": ang, "speed_deg_s": 60.0}, 0.0)
        assert r["status"] == "reached" and abs(r["turned_deg"] - ang) <= S.REGRIP_TOL_DEG and r["grips"] > 1, r


def test_regrip_wants_something_gripped():
    from rua.bodies.unitree_h2plus import regrip as RG, session as SM
    ses = _gripping()
    ses.gripped[H] = None
    ses._finger_contact = lambda s: {f: False for f in S.FINGERS}
    with pytest.raises(SM.Refused) as e:
        RG.turn(ses, {"hand": H, "axis": [0, 0, 1], "angle_deg": 90.0, "speed_deg_s": 60.0}, 0.0)
    assert e.value.reason == "NOT_GRIPPING"


def _folding(monkeypatch, on, tucked, waist=0.0, hip=0.0):
    from rua.bodies.unitree_h2plus import session as SM
    monkeypatch.setenv("HOST2_MOVE_AROUND", on)
    did, state = [], list(tucked)
    ses = SM.Session.__new__(SM.Session)
    ses.idx, ses.q, ses.hip_cmd = {"waist_pitch_joint": 0, "waist_yaw_joint": 1}, np.array([0.0, waist]), hip
    ses.tucked = lambda: (state[0], 0.2)
    ses._reach_x_model = lambda s, q: 0.5 if s == "right" else 0.1

    def tuck(a, t0):
        did.append(("tuck", a["hand"]))
        state.pop(0)
        return {"steps": 10, "status": "reached"}

    def posture(a, t0):
        did.append(("posture", a["lean_deg"], a["turn_deg"]))
        ses.hip_cmd, ses.q = 0.0, np.zeros(2)
        return {"steps": 5, "status": "reached"}
    ses._c_tuck, ses._c_posture = tuck, posture
    return ses, did


def test_base_brings_the_arms_in_and_the_torso_upright_by_itself(monkeypatch):
    ses, did = _folding(monkeypatch, "0", [False], waist=0.5)
    assert ses._fold(0.0) == (0, None) and not did                              # the old way: base is refused then
    ses, did = _folding(monkeypatch, "1", [True])
    assert ses._fold(0.0) == (0, None) and not did                              # nothing to do
    ses, did = _folding(monkeypatch, "1", [False, True])
    assert ses._fold(0.0)[0] == 10 and did == [("tuck", "right")]               # only the arm that is out
    ses, did = _folding(monkeypatch, "1", [False, True], waist=0.5)
    assert ses._fold(0.0)[0] == 25 and [d[0] for d in did] == ["tuck", "posture", "tuck"]      # a turned torso would keep the tucked hands ahead; the arms went round with it


def test_base_says_why_when_the_arms_find_no_way_back(monkeypatch):
    from rua.bodies.unitree_h2plus import session as SM
    ses, did = _folding(monkeypatch, "1", [False], waist=0.5)

    def tuck(a, t0):
        raise SM.Refused("IK_UNREACHABLE", "the right arm cannot follow the way")
    ses._c_tuck = tuck
    n, said = ses._fold(0.0)
    assert n == 0 and "IK_UNREACHABLE" in said and not did                      # the torso is not swung round with a hand still inside something
    ses.stations = {"bench": {"u_range": None}}
    with pytest.raises(SM.Refused) as e:
        ses._c_base({"station": "bench", "u_m": 0.0}, 0.0)
    assert e.value.reason == "ARMS_NOT_CLEAR" and "cannot follow" in e.value.message


def test_which_links_of_this_body_meet_when_the_hands_are_solid():
    from rua.host2.bodies import H2Plus
    solid = H2Plus.solid
    assert solid("left_index_DP", "right_thumb_DP") and solid("left_elbow_link", "right_wrist_yaw_link") and solid("right_hand_C_MC", "torso_link")
    for a, b in (("left_index_DP", "left_thumb_DP"), ("left_shoulder_yaw_link", "right_shoulder_yaw_link"), ("right_elbow_link", "torso_link"), ("pelvis", "right_index_DP")):
        assert not (solid(a, b) or solid(b, a)), (a, b)


def test_the_hands_of_this_body_are_solid_unless_the_setting_says_no(monkeypatch):
    from rua.bodies._twohand import worldcontact as W
    monkeypatch.delenv("HOST2_HANDS_COLLIDE", raising=False)
    assert S.HANDS_COLLIDE and W.hands_collide(S.HANDS_COLLIDE) and not W.hands_collide()
    for v, on in (("0", False), ("off", False), ("1", True)):
        monkeypatch.setenv("HOST2_HANDS_COLLIDE", v)
        assert W.hands_collide(S.HANDS_COLLIDE) is on
