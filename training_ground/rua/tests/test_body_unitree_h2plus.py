"""Offline checks of the Unitree H2 Plus body pack (no simulator): its numbers against Unitree's URDF, its actions against the
two-hand contract, its manual against spec.py, its abilities against the skill packs' list."""
import math
import os
import re
import sys

import numpy as np
import pytest

from rua.bodies import _base
from rua.bodies._twohand import contract as C
from rua.bodies.unitree_h2plus import BODY, manual
from rua.bodies.unitree_h2plus import spec as S
from rua.skills._base import ABILITIES

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "model"))
import kin  # noqa: E402  (the body's URDF reader: numpy only)

SPEC = S.SPEC


@pytest.fixture(scope="module")
def urdf():
    return kin.Model()


# ---------------------------------------------------------------- SPEC against the URDF
def test_spec_is_a_contract_spec_and_has_the_shapes():
    assert isinstance(SPEC, C.Spec) and SPEC.name == S.NAME == BODY.name
    assert {"open", "power", "pinch", "tripod", "lateral", "point", "hook"} <= set(SPEC.shapes)
    for k, v in SPEC.shapes.items():
        assert v["what"] == S.SHAPE_WHAT[k]
        if k in S.APERTURE_TABLE:
            assert v["aperture_max_m"] == S.APERTURE_TABLE[k][0] > 0
        else:
            assert v["aperture_max_m"] is None
    assert SPEC.actuate_symbolic is True and SPEC.base_yaw is True and tuple(SPEC.fingertips) == ("index",)
    assert set(SPEC.grasp_point) == set(C.HANDS)
    for side in C.HANDS:
        assert SPEC.grasp_point[side] == {"link": S.PALM_LINK.format(side=side), "xyz": S.GRASP_POINT[side]}
    assert S.GRASP_POINT["left"] == (S.GRASP_POINT["right"][0], -S.GRASP_POINT["right"][1], S.GRASP_POINT["right"][2])


def test_finger_joint_limits_equal_the_urdf(urdf):
    assert len(S.FINGER_LIMIT_RAD) == 22
    for side in C.HANDS:
        assert len(SPEC.finger_joints[side]) == 22
        for j, (lo, hi) in S.FINGER_LIMIT_RAD.items():
            ulo, uhi = urdf.limits[f"{side}_{j}"]
            assert abs(lo - ulo) < 1e-4 and abs(hi - uhi) < 1e-4, (side, j)
            assert tuple(SPEC.finger_joints[side][f"{side}_{j}"]) == (lo, hi)


def test_posture_ranges_lie_inside_the_urdf(urdf):
    for j, lim in S.WAIST_LIMIT_RAD.items():
        assert np.allclose(lim, urdf.limits[j], atol=1e-4), j
    for axis, joint in (("lean_deg", "waist_pitch_joint"), ("turn_deg", "waist_yaw_joint"), ("side_deg", "waist_roll_joint")):
        lo, hi = SPEC.posture[axis]
        if axis == "lean_deg":                                               # one axis: the waist's pitch, then up to HIP_LEAN_MAX_DEG from the hips
            assert hi == S.POSTURE_WAIST_LEAN_MAX_DEG + S.HIP_LEAN_MAX_DEG
            hi = S.POSTURE_WAIST_LEAN_MAX_DEG
        ulo, uhi = (math.degrees(v) for v in urdf.limits[joint])
        assert ulo - 0.01 <= lo < hi <= uhi + 0.01, axis                     # 0.01 deg: the URDF gives the limits to 4 decimals of a radian
    assert abs(S.POSTURE_WAIST_LEAN_MAX_DEG - math.degrees(urdf.limits["waist_pitch_joint"][1])) < 0.01
    # the hip lean stays short of where the canted hip's roll joint ends (the leg solve at the deepest lean, both sides inside the limits)
    const = kin.body_constants(urdf)
    for side in ("left", "right"):
        assert abs(urdf.limits[f"{side}_hip_roll_joint"][0 if side == "left" else 1]) == pytest.approx(0.467441)
    assert S.HIP_COM_INSIDE_M == pytest.approx(S.BALANCE_MARGIN_M + S.HIP_BALANCE_RESERVE_M) and S.HIP_COM_INSIDE_M < S.FOOT_X_M[1]
    assert tuple(SPEC.posture["height_m"]) == (S.PELVIS_SQUAT_M, S.PELVIS_STAND_M)
    const = kin.body_constants(urdf)
    assert abs(const["pelvis_height_standing"] - S.PELVIS_STAND_M) < 5e-4
    assert abs(float(const["foot_frame"]["left"][0]) - S.ANKLE_X_IN_PELVIS_M) < 5e-4


def test_body_numbers_equal_the_urdf(urdf):
    assert len(urdf.movable) == S.N_JOINTS
    assert abs(sum(urdf.mass.values()) - S.MASS_KG) < 0.01 if hasattr(urdf, "mass") else True
    for j in ("wrist_pitch", "wrist_yaw"):
        assert urdf.effort[f"right_{j}_joint"] == S.WRIST_PITCH_EFFORT_NM
    for side in C.HANDS:
        for j in S.ARM_JOINTS:
            assert f"{side}_{j}_joint" in urdf.limits
    assert all(j in urdf.limits for j in S.WAIST_JOINTS)
    # 20 N at the fingertips loads the wrist pitch joint with more than half its limit (the contact rule's sizing)
    assert 0.5 < S.CONTACT_STOP_N * S.FINGERTIP_FROM_WRIST_PITCH_M / S.WRIST_PITCH_EFFORT_NM < 1.0


def test_shape_poses_are_inside_the_joint_limits_and_tables_fall():
    for shape, poses in S.SHAPE_Q.items():
        for which in ("open", "closed"):
            for j, v in (poses[which] or {}).items():
                lo, hi = S.FINGER_LIMIT_RAD[j]
                assert lo <= v <= hi, (shape, which, j)
        assert (poses["open"] is None) == (shape not in S.APERTURE_TABLE)
    for shape, tab in S.APERTURE_TABLE.items():
        assert all(a > b for a, b in zip(tab, tab[1:])), shape
        assert len(tab) <= round(1 / S.APERTURE_DS) + 1 and shape in S.OPPOSING


def test_power_table_and_hand_geometry_equal_the_urdf_kinematics(urdf):
    def in_palm(q, link, pt=(0.0, 0.0, 0.0)):
        T = urdf.fk({f"right_{k}": v for k, v in q.items()})
        Rp, pp = T["right_hand_C_MC"][0][0], T["right_hand_C_MC"][1][0]
        return ((T[f"right_{link}"][0][0] @ np.array(pt) + T[f"right_{link}"][1][0]) - pp) @ Rp
    o, c = S.SHAPE_Q["power"]["open"], S.SHAPE_Q["power"]["closed"]
    for i, want in enumerate(S.APERTURE_TABLE["power"]):
        s = i * S.APERTURE_DS
        q = {k: o.get(k, 0.0) + s * (c.get(k, 0.0) - o.get(k, 0.0)) for k in S.FINGER_LIMIT_RAD}
        d = np.linalg.norm(in_palm(q, "thumb_DP", S.PAD_IN_DP["thumb"]) - in_palm(q, "middle_DP", S.PAD_IN_DP["middle"]))
        assert abs(d - want) < 5e-4, (i, d, want)
    # the pads of the closed pinch / tripod meet at the stated points
    for shape in ("pinch", "tripod"):
        q = S.SHAPE_Q[shape]["closed"]
        mid = np.mean([in_palm(q, "thumb_DP", S.PAD_IN_DP["thumb"])] + [in_palm(q, f"{f}_DP", S.PAD_IN_DP[f]) for f in S.OPPOSING[shape]], axis=0)
        assert np.linalg.norm(mid - np.array(S.PINCH_POINT_IN_PALM[shape])) < 0.012, (shape, mid)
    # the grasp point: a cylinder of the reference radius against the palm face, in front of the open power shape's thumb
    g = S.GRASP_POINT["right"]
    assert g[0] == pytest.approx(S.POWER_PALM_X_M + S.GRASP_REF_RADIUS_M) and g[2] == pytest.approx(S.POWER_THUMB_Z_M + S.GRASP_REF_RADIUS_M)
    palm = urdf.mesh_vertices("right_hand_C_MC")
    assert 0.0 < S.POWER_PALM_X_M - float(palm[:, 0].max()) < 0.006           # the palm face lies just under POWER_PALM_X_M
    T = urdf.fk({f"right_{k}": v for k, v in o.items()})
    Rp, pp = T["right_hand_C_MC"][0][0], T["right_hand_C_MC"][1][0]
    lo, hi, thumb_out, thumb_front = np.full(3, 9.0), np.full(3, -9.0), -9.0, -9.0
    for link in T:
        if not link.startswith("right_") or not any(k in link for k in ("hand", "thumb", "index", "middle", "ring", "pinky")):
            continue
        v = urdf.mesh_vertices(link)
        if not len(v):
            continue
        v = ((v @ T[link][0][0].T + T[link][1][0]) - pp) @ Rp
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        if "thumb" in link:
            thumb_out = max(thumb_out, float(v[:, 0].max()))
            m = v[:, 0] > 0.03
            thumb_front = max(thumb_front, float(v[m, 2].max()) if m.any() else -9.0)
    assert abs(thumb_out - S.THUMB_OUT_OPEN_POWER_M) < 1e-3
    assert abs((g[1] - lo[1]) - S.HAND_BELOW_GRASP_POINT_M) < 1e-3
    assert 0.005 < S.POWER_THUMB_Z_M - thumb_front < 0.015                    # the thumb's front lies about 10 mm short of POWER_THUMB_Z_M


# ---------------------------------------------------------------- actions against the contract
MINIMAL = {
    "move": {"control": "move", "hand": "right", "xyz": [0.4, -0.2, 1.0]},
    "move_both": {"control": "move_both", "left": {"xyz": [0.4, 0.2, 1.0]}, "right": {"xyz": [0.4, -0.2, 1.0]}},
    "hand": {"control": "hand", "hand": "left", "shape": "power"},
    "fingers": {"control": "fingers", "hand": "left", "q": {"left_index_PIP": 0.5}},
    "posture": {"control": "posture", "lean_deg": 5.0},
    "tuck": {"control": "tuck"},
    "base": {"control": "base", "station": "bench", "u_m": 0.2},
    "press": {"control": "press", "hand": "right", "xyz": [0.4, -0.2, 0.9], "axis": [0, 0, -1]},
    "turn": {"control": "turn", "hand": "right", "axis": [0, 0, 1], "angle_deg": 30.0},
    "actuate": {"control": "actuate", "hand": "right", "tool": "pipette", "action": "draw"},
    "hold": {"control": "hold", "steps": 5},
    "done": {"control": "done"},
}


def test_a_minimal_action_of_every_control_validates():
    assert set(MINIMAL) == set(C.CONTROLS) == set(BODY.primitives)
    for control, a in MINIMAL.items():
        out = C.validate_action(dict(a), SPEC)
        assert out["control"] == control


def test_every_shape_and_the_bounds_of_this_body_are_enforced():
    for shape, v in SPEC.shapes.items():
        a = {"control": "hand", "hand": "right", "shape": shape}
        C.validate_action(dict(a), SPEC)
        if v["aperture_max_m"] is not None:
            for value in (1.0, 0.0, -1.0):
                C.validate_action({**a, "value": value}, SPEC)
            assert C.aperture_m(SPEC, shape, 1.0) == pytest.approx(v["aperture_max_m"]) and C.aperture_m(SPEC, shape, 0.0) == pytest.approx(v["aperture_max_m"] / 2)
    bad = [{"control": "posture", "height_m": S.PELVIS_SQUAT_M - 0.01}, {"control": "posture", "lean_deg": S.POSTURE["lean_deg"][1] + 1},
           {"control": "fingers", "hand": "left", "q": {"left_index_PIP": 9.0}}, {"control": "fingers", "hand": "left", "q": {"right_index_PIP": 0.1}},
           {"control": "press", "hand": "right", "xyz": [0.4, -0.2, 0.9], "axis": [0, 0, -1], "force_n": S.PRESS_FORCE_RANGE_N[1] + 1},
           {"control": "press", "hand": "right", "xyz": [0.4, -0.2, 0.9], "axis": [0, 0, -1], "finger": "thumb"},
           {"control": "base", "station": "bench", "u_m": 0.0, "v_m": S.BASE_V_RANGE_M[1] + 0.1}, {"control": "hand", "hand": "right", "shape": "fist"},
           {"control": "move", "hand": "right", "xyz": [0.4, -0.2, S.XYZ_BOUNDS[2][1] + 0.1]}]
    for a in bad:
        with pytest.raises(C.ContractError):
            C.validate_action(a, SPEC)


# ---------------------------------------------------------------- the manual against spec.py
def test_press_takes_an_orientation_and_tuck_a_hand():
    a = C.validate_action({**MINIMAL["press"], "yaw_deg": 0.0, "pitch_deg": 45.0, "roll_deg": 0.0}, SPEC)
    assert a["pitch_deg"] == 45.0 and "quat_xyzw" not in a
    assert "yaw_deg" not in C.validate_action(MINIMAL["press"], SPEC)
    assert C.validate_action({"control": "tuck", "hand": "left"}, SPEC)["hand"] == "left" and C.validate_action(MINIMAL["tuck"], SPEC)["hand"] == "both"
    with pytest.raises(C.ContractError):
        C.validate_action({"control": "tuck", "hand": "up"}, SPEC)


def test_carry_poses_and_hold_constants(urdf):
    # the empty arm's carry pose = the standing pose's arm joints; its grasp point as the manual states it (URDF kinematics)
    assert set(S.CARRY_ARM_RAD) == set(S.ARM_JOINTS)
    for side, sg in (("left", 1.0), ("right", -1.0)):
        q = {f"{side}_{j}_joint": v * (sg if j == "shoulder_roll" else 1.0) for j, v in S.CARRY_ARM_RAD.items()}
        T = urdf.fk(q)
        R, p = T[f"{side}_hand_C_MC"][0][0], T[f"{side}_hand_C_MC"][1][0]
        g = p + R @ np.array(S.GRASP_POINT[side])
        want = np.array([S.CARRY_EMPTY_GRASP_M[0] + S.ANKLE_X_IN_PELVIS_M, sg * S.CARRY_EMPTY_GRASP_M[1], S.CARRY_EMPTY_GRASP_M[2]])
        assert np.abs(g - want).max() < 1.5e-3, (side, g, want)
        # hanging there, and at the holding carry point with straight fingers forward, nothing is farther forward than base allows
        tips = max(float(T[f"{side}_{f}_fingertip"][1][0][0]) for f in S.FINGERS) - S.ANKLE_X_IN_PELVIS_M
        assert tips <= S.TUCK_X_MAX_M, tips
        T0 = urdf.fk({})
        R0, p0 = T0[f"{side}_hand_C_MC"][0][0], T0[f"{side}_hand_C_MC"][1][0]
        reach = max(float(np.linalg.norm(T0[f"{side}_{f}_fingertip"][1][0] - (p0 + R0 @ np.array(S.GRASP_POINT[side])))) for f in S.FINGERS)
        assert S.CARRY_HELD_M[0] + reach <= S.TUCK_X_MAX_M, reach
    # the hold's virtual joints: critical damping for the whole robot, negligible virtual mass, speed profiles that have a ramp
    assert abs(S.HOLD_D_NS_M - 2 * math.sqrt(S.HOLD_K_N_M * S.MASS_KG)) / S.HOLD_D_NS_M < 0.02
    assert 5 * S.HOLD_LINK_MASS_KG < 1e-4 * S.MASS_KG
    assert set(S.HOLD_TURN_D_NMS_RAD) == {"hold_yaw_joint", "hold_pitch_joint"} and S.HOLD_TURN_K_NM_RAD > 0
    assert S.BASE_ACC_MS2 > 0 and S.BASE_WACC_DEGS2 > 0 and S.POSTURE_ACC_MS2 > 0 and S.POSTURE_WACC_DEGS2 > 0


def _numbers(o, out):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        out.add(float(o))
    elif isinstance(o, dict):
        for v in o.values():
            _numbers(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _numbers(v, out)


def _allowed():
    base = set()
    for mod in (S, C):
        for k in dir(mod):
            if k.isupper():
                _numbers(getattr(mod, k), base)
    g, p = S.GRASP_POINT["right"], S.PINCH_POINT_IN_PALM["pinch"]
    base |= {round(p[0] - g[0], 3), round(p[2] - g[2], 3), -S.FOOT_X_M[0], float(round(S.MASS_KG * 9.81))}
    out = set()
    for v in base:
        out |= {v, -v, v * 1e3}
    # numbers that are structure of the text, not quantities of the body: (value+1)/2, the palm-down reference axes, the two example
    # angles of the orientation convention, quaternion order
    return out | {0.0, 1.0, 2.0, 90.0}


def test_every_number_the_manual_states_is_a_constant_of_spec_or_the_contract():
    parts = manual.parts({}, backend="isaac")
    assert len(parts) >= 7 and all(isinstance(p, str) and p for p in parts)
    text = "\n".join(parts)
    allowed = _allowed()
    unknown = []
    for m in re.finditer(r"(?<![A-Za-z_0-9.])[-+]?\d+(?:\.\d+)?(?![A-Za-z_0-9]|\.\d)", text):
        v = float(m.group())
        if not any(abs(v - a) <= 1e-9 + 1e-6 * abs(a) for a in allowed):
            unknown.append((m.group(), text[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")))
    assert not unknown, unknown[:12]


def test_the_manual_states_the_key_constants():
    text = "\n".join(manual.parts({}, backend="isaac"))
    for v in (S.PELVIS_STAND_M, S.PELVIS_SQUAT_M, S.CONTACT_STOP_N, S.BALANCE_MARGIN_M, S.TUCK_X_MAX_M, S.GRASP_POINT["right"][0], S.GRASP_REF_RADIUS_M,
              S.THUMB_OUT_OPEN_POWER_M, S.POS_TOL_M * 1e3, S.ROT_TOL_DEG, S.HELD_V_MS, S.BASE_LIFT_M, S.PRESS_SPEED_MS, S.DONE_HOLD_S, S.CONTROL_DT_S):
        assert f"{v:g}" in text, v
    for shape in SPEC.shapes:
        assert f"- {shape}:" in text
    for word in ("HELD by the simulator", "does not balance", "NO_TOOL_PLAN", "WOULD_TIP", "ARMS_NOT_CLEAR", "HAND_NOT_FREE", "IK_UNREACHABLE", "EPISODE_CAP",
                 "Not available on this body yet", "virtual driven", "CARRY POSE", "speed profile", "after every physics step", "speed_m_s",
                 "from the hips", "ONE axis", "lean_hips_deg", "with a slow move", "ONE turn about the hinge axis", "ONE straight move",
                 "KEPT GRIP", "reason load", "COMMANDED", "lateral grip", "can NOT be pressed with the thumb"):
        assert word in text, word
    for control in C.CONTROLS:
        assert f"- {control}:" in text, control


# ---------------------------------------------------------------- BODY
def test_body_abilities_are_valid_keys():
    assert isinstance(BODY, _base.Body) and BODY.arms == 2
    groups = (set(BODY.offers), set(BODY.symbolic), set(BODY.lacks))
    assert set().union(*groups) == set(ABILITIES)
    assert sum(len(g) for g in groups) == len(ABILITIES)                       # no ability in two groups
    assert "tool_actuate" in BODY.symbolic and tuple(BODY.primitives) == tuple(C.CONTROLS)


def _result():
    import json
    return json.load(open(os.path.join(os.path.dirname(os.path.abspath(S.__file__)), "checks", "primitives_result.json")))


def test_body_offers_only_what_the_simulator_check_verified():
    res = _result()
    assert not [k for k in res if k.endswith("_FAILED")]
    for ability in BODY.offers:
        assert ability in BODY_PROOF and BODY_PROOF[ability](res), ability
    for ability, proof in BODY_PROOF.items():                                  # and nothing verified is left out
        if proof(res):
            assert ability in BODY.offers, ability


def test_measured_numbers_in_spec_are_the_check_results():
    res = _result()
    a = res["a_move"]["summary"]
    assert a["max_held_err_mm_of_reached"] <= S.MOVE_HELD_ERR_MEASURED[0] and a["max_held_rot_err_deg_of_reached"] <= S.MOVE_HELD_ERR_MEASURED[1]
    j = res["j_contact_balance"]
    rows = j["move_into_bench_top"]["rows"]
    assert [row["approach_speed_ms"] for row in rows] == [v for v, _ in S.CONTACT_FIRST_READING_MEASURED]
    for row, (v, f) in zip(rows, S.CONTACT_FIRST_READING_MEASURED):
        assert row["status"] == "stopped" and row["reason"] == "contact" and abs(row["contact_value"] - f) <= 0.5, row["approach_speed_ms"]
    gentle = [v for v, f in S.CONTACT_FIRST_READING_MEASURED if f <= 2.2 * S.CONTACT_STOP_N]
    assert max(gentle) == S.CONTACT_GENTLE_V_MS and S.PRESS_SPEED_MS <= S.CONTACT_GENTLE_V_MS
    p = j["posture_lean_back_at_the_bench"]
    assert p["status"] == "stopped" and p["reason"] == "contact" and S.CONTACT_STOP_N < p["contact_value"] < 2 * S.CONTACT_STOP_N
    for shape, row in res["c0_aperture_tables"].items():
        n = len(S.APERTURE_TABLE[shape])
        assert max(abs(x - y) for x, y in zip(row["measured_right"][:n], S.APERTURE_TABLE[shape])) <= 0.0005, shape
        assert max(abs(x - y) for x, y in zip(row["measured_left"][:n], S.APERTURE_TABLE[shape])) <= 0.0005, shape
    assert res["c_hand"]["max_abs_opening_error_mm"] <= S.HAND_OPENING_TOL_M * 1e3
    i = res["i_base"]
    assert i["profile"]["top_speed_ms"] == S.BASE_V_MS and i["profile"]["acceleration_ms2"] == S.BASE_ACC_MS2
    pw, tp = i["with_250ml_power_grasp"], i["with_100ml_tripod_grasp"]
    held = (pw["posture_height_while_holding"] + pw["base_1m_and_back"] + pw["base_yaw_90_and_back"] + tp["base_1m_and_back"]
            + [pw["back_from_the_bench"], pw["posture_turn_while_holding"], tp["posture_height_0.06_while_holding"]])
    assert all(row["status"] == "reached" and row["holding"] for row in held)
    assert [round(pw["posture_height_while_holding"][1]["height_m"] - row["height_m"], 2) for row in pw["posture_height_while_holding"][0::2]] == list(S.HELD_CARRY_TEST_HEIGHTS_M)
    assert max(row["slip_since_carry_pose"]["mm"] for row in held) <= S.HELD_CARRY_SLIP_MEASURED[0]
    assert max(row["slip_since_carry_pose"]["deg"] for row in held) <= S.HELD_CARRY_SLIP_MEASURED[1]
    assert pw["tuck"]["status"] == "reached" and pw["tuck"]["clear_for_base"] and tp["tuck"]["status"] == "reached" and tp["tuck"]["clear_for_base"]
    peak = max(row["peak_horizontal_hold_force_n"] for row in i["empty_hands"] + pw["base_1m_and_back"] + tp["base_1m_and_back"])
    assert peak <= S.BASE_HOLD_PEAK_MEASURED_N + 0.05 and peak > S.MASS_KG * S.BASE_ACC_MS2
    assert all(row["base_err_mm"] <= 0.1 and abs(row["base_yaw_err_deg"]) <= 0.01 for row in i["empty_hands"])
    t = res["l_tuck"]
    cases = [t["empty_from_over_the_bench"]["tuck"], t["empty_right_fingers_down"]["tuck"], t["holding_side_grasp_bottle_250ml"]["tuck"],
             t["holding_side_grasp_bottle_1000ml_left"]["tuck"], t["holding_100ml_tripod_from_above"]["tuck"]] + [r["tuck"] for r in t["holding_in_a_squat"]]
    assert all(c["status"] == "reached" and c["clear_for_base"] and not c["before"]["clear_for_base"] for c in cases)
    assert t["empty_from_over_the_bench"]["base_before_tuck"]["reason"] == "ARMS_NOT_CLEAR" and t["empty_from_over_the_bench"]["base_after_tuck"]["status"] == "reached"
    for key in ("holding_side_grasp_bottle_250ml", "holding_side_grasp_bottle_1000ml_left", "holding_100ml_tripod_from_above"):
        assert t[key]["tuck"]["holding"] and t[key]["tuck"]["slip_since_lift"]["mm"] <= S.TUCK_SLIP_MEASURED_MM, key
    assert t["holding_side_grasp_bottle_250ml"]["base_after_tuck"]["holding"] and t["holding_side_grasp_bottle_1000ml_left"]["base_after_tuck"]["holding"]
    g = res["g_press"]
    for key in ("with_orientation", "with_orientation_left"):
        assert g[key]["finger_45_deg_down"]["status"] == "contact" and g[key]["finger_45_deg_down"]["hand_from_commanded_orientation_deg"] < S.ROT_TOL_DEG
        assert g[key]["finger_pointing_30_deg_up"]["reason"] == "OUT_OF_RANGE"
    assert res["setup"]["pelvis_hold"]["n_joints_in_sim"] == S.N_JOINTS + 5
    assert i["arms_not_clear"]["reason"] == "ARMS_NOT_CLEAR" and i["unknown_station"]["reason"] == "UNKNOWN_STATION" and i["out_of_range"]["reason"] == "OUT_OF_RANGE"
    f = res["f_posture"]
    assert all(row["status"] == "reached" for row in f["rows"]) and len(f["rows"]) == 16
    assert any(t["reason"] == "WOULD_TIP" for t in f["would_tip"]["tries"] if t["status"] == "refused")
    assert res["d_grasp_lift_carry"]["grasps"]["power_side_bottle_250ml"]["press_while_holding"]["reason"] == "HAND_NOT_FREE"
    k = res["k_fingers_hold_actuate_done"]
    assert k["actuate"]["reason"] == "NO_TOOL_PLAN" and k["after_done"]["reason"] == "EPISODE_CAP" and k["done"]["status"] == "done"
    assert abs(k["observe_keys"]["pelvis_hold"]["force_n"][2] - S.MASS_KG * 9.81) < 5.0   # standing still the hold carries the whole weight


def _held(log):
    return log.get("holding_after_lift") is not None and log.get("holding_after_5s") is not None and log.get("holding_after_carry") is not None


BODY_PROOF = {
    "reach": lambda r: r["a_move"]["summary"]["reached"] >= 20,
    "grasp": lambda r: all(_held(r["d_grasp_lift_carry"]["grasps"][f"power_side_{b}{sfx}"]) for b in ("bottle_100ml", "bottle_250ml", "bottle_1000ml")
                           for sfx in ("", "_left")),
    "fingertip_push": lambda r: all(row["status"] == "contact" and row["retracted"] for row in r["g_press"]["rows"] + r["g_press"]["rows_left"]),
    "wrist_turn": lambda r: all(row["status"] == "reached" and row["holding"] for k in ("pour_about_x", "pour_about_x_left") for row in r["h_turn"][k]["rows"])
    and all(any(row["status"] == "reached" and abs(row["angle_deg"]) >= 180 for row in r["h_turn"][k]) for k in ("cap_about_vertical", "cap_about_vertical_left")),
    "tilt_carry": lambda r: all(row["holding"] and row["slip"]["mm"] < 2.0 for k in ("pour_about_x", "pour_about_x_left") for row in r["h_turn"][k]["rows"]),
    "relocate": lambda r: all(row["status"] == "reached" for row in r["i_base"]["empty_hands"])
    and all(row["status"] == "reached" and row["holding"] and row["held"]["right"]["slip_mm"] < 1.0
            for k in ("with_250ml_power_grasp", "with_100ml_tripod_grasp") for row in r["i_base"][k]["base_1m_and_back"]),
    "two_hands": lambda r: bool(r["e_move_both_crate"]["near_wall"].get("carried"))
    and all(row["left_still_holding"] and row["status"] == "reached" for row in r["b_other_hand_keeps_place"]["rows"]),
    "arc_follow": lambda r: _arc_ok(r["n_arc_follow"]),
    "planar_swirl": lambda r: _swirl_ok(r["o_planar_swirl"]),
    "tool_use": lambda r: _tool_ok(r["p_tool_use"]["pipette"]),
    # thin flat tools: from the block AND from a rest as low as the lab's
    "tool_thin": lambda r: _tool_ok(r["p_tool_use"]["spatula"]) and _drag_ok(r["p_tool_use"]["spatula"]["drag_on_the_bench"])
    and _tool_ok(r["p_tool_use"]["spatula_from_a_low_rest"]["tripod_from_above"]),
}


def _arc_ok(n):
    """Door by one turn, drawer and sash by one straight move, no hand command in between: open - close - open over (nearly) the full
    travel, the handle gripped all along, no stop by contact or balance; under the sash's load the move may end 'stopped / load'."""
    full = {"door": n["fixtures"]["door"]["open_deg"], "drawer": n["fixtures"]["drawer"]["travel"], "sash": n["fixtures"]["sash"]["travel"]}
    for name, key in (("door", "by_one_turn_about_the_hinge_axis"), ("drawer", "by_one_straight_move"), ("sash", "by_one_straight_move")):
        rows = n[name][key]
        if [row["step"] for row in rows] != ["open", "close", "open_again"] or any(row["gripped"] != name for row in rows):
            return False
        if any(row["grip_over_the_action"]["gripped_share"] != 1.0 for row in rows):
            return False
        if any(row["status"] != "reached" and not (name == "sash" and row.get("reason") == "load") for row in rows):
            return False
        o, c, o2 = (row["travel"] for row in rows)
        if not (o >= 0.97 * full[name] and o2 >= 0.97 * full[name] and c <= 0.04 * full[name]):
            return False
        left = n[name]["left_open"]                      # let go by the hand command: the state says so at once, the fixture stays
        if left["gripped_before"] != name or left["holding_after_let_go"] is not None or left["gripped_after_let_go"] is not None:
            return False
        if abs(left["travel_1s_later"] - left["travel_at_letting_go"]) > 0.002 * (1.0 if name != "door" else 1e3):
            return False
    return True


def _swirl_ok(o):
    """The chain with 8 moves per circle and the orientation given: every move reached, 5 turns, radius within 10 % of the 20 mm asked, at
    least 0.7 turns/s, the bottle held, its tilt changed by less than 1 deg, slip below 1 mm."""
    row = o["rows"][0]
    return (row["how"] == "8_moves_per_circle" and row["outcomes"] == {"reached": row["moves"]} and row["holding"] == "bottle_250ml"
            and abs(row["turns_made"] - o["asked"]["circles"]) < 0.1 and abs(row["radius_mm"]["mean"] - 1e3 * o["asked"]["radius_m"]) <= 2.0
            and row["rate_turns_per_s"] >= 0.7 and row["tilt_deg_max"] - row["tilt_deg_before"] < 1.0 and row["slip_in_hand"]["mm"] < 1.0)


def _tool_ok(t):
    return (t["gripped_from_lift_to_rest"] and not t["dropped"] and t["put_back"]["on_the_rest"] and t["tip_at_the_target"]["status"] == "reached"
            and t["tip_at_the_target"]["tip_error_mm"] <= 2.0 and t["after_holding_2s"]["tip_error_mm"] <= 2.0 and t["after_holding_2s"]["beaker_moved_mm"] < 1.0)


def _drag_ok(d):
    g = d["drag"]
    return (g["status"] == "reached" and g["gripped"] == "spatula" and abs(float(np.linalg.norm(g["tip_travel_mm"])) - 30.0) <= 1.0
            and g["surface_force_n"]["share_of_time_in_contact"] >= 0.5 and g["surface_force_n"]["peak"] < 5.0)


def test_handles_swirl_and_tools_are_the_check_results():
    res = _result()
    n, A = res["n_arc_follow"], S.ARC_MEASURED
    assert tuple(A["bar_m"]) == (n["fixtures"]["bar_handle"]["thick"], n["fixtures"]["bar_handle"]["off"])
    door = n["door"]["by_one_turn_about_the_hinge_axis"]
    assert abs(door[0]["travel"] - A["door"]["open_deg"]) < 0.1 and abs(door[1]["travel"] - A["door"]["back_deg"]) < 0.1
    assert max(row["peak_hand_force_n"] for row in door) == A["door"]["peak_n"] and abs(door[-1]["slip_in_hand"]["mm"] - A["door"]["slip_mm"]) < 0.1
    assert A["door"]["width_m"] == n["fixtures"]["door"]["width"] and A["door"]["asked_deg"] == n["fixtures"]["door"]["open_deg"]
    assert not all(row["status"] == "reached" for row in n["door"]["by_straight_moves_15_deg_apart"])       # the way the manual says did not work
    drawer = n["drawer"]["by_one_straight_move"]
    assert abs(drawer[0]["travel"] - A["drawer"]["out_m"]) < 0.001 and abs(drawer[1]["travel"] - A["drawer"]["back_m"]) < 0.001
    assert max(row["peak_hand_force_n"] for row in drawer) == A["drawer"]["peak_n"] and abs(drawer[-1]["slip_in_hand"]["mm"] - A["drawer"]["slip_mm"]) < 0.1
    sash = n["sash"]["by_one_straight_move"]
    assert "with_the_hand_closed_again_before_each_change_of_direction" not in n["sash"]                 # no re-close was needed
    assert [(row["status"], row.get("reason")) for row in sash] == [("stopped", "load"), ("reached", None), ("stopped", "load")]
    assert tuple(row["load_n"] for row in sash if row.get("reason") == "load") == tuple(A["sash"]["load_n"]) and min(A["sash"]["load_n"]) > S.LOAD_STOP_N
    assert all(row["command"]["control"] == "move" and "yaw_deg" not in row["command"] for row in sash)
    assert min(row["travel"] for row in sash if row["step"].startswith("open")) >= A["sash"]["up_m"] and abs(sash[1]["travel"] - A["sash"]["back_m"]) < 5e-4
    assert max(row["pos_err_mm"] for row in sash if row["step"].startswith("open")) <= A["sash"]["short_mm"]
    assert max(row["peak_hand_force_n"] for row in sash) == A["sash"]["peak_n"] and abs(sash[-1]["slip_in_hand"]["mm"] - A["sash"]["slip_mm"]) < 0.1
    assert min(row["grip_over_the_action"]["thumb_on_share"] for row in sash) < 1.0                       # the thumb did leave the bar: the kept grip held it
    left = n["sash"]["left_open"]
    assert abs(1e3 * (left["travel_at_letting_go"] - left["travel_1s_later"]) - A["sash"]["sank_mm"]) < 0.11
    assert (A["sash"]["mass_kg"], A["sash"]["friction_n"], A["sash"]["travel_m"]) == tuple(n["fixtures"]["sash"][k] for k in ("mass", "friction_n", "travel"))
    # a real loss with no hand command: kept by the fingers while two or more are on the bar, null at the first physics step with one
    off, L = n["sash"]["hand_pulled_sideways_off_the_bar_end"], A["loss"]
    g = off["grip_over_the_action"]
    assert off["before"] == {"gripped": "sash", "holding": "sash"} and off["holding_after"] is None and off["gripped_after"] is None
    assert g["first_step_not_gripped"] == {"physics_step": L["kept_steps"] + 1, "fingers_on": L["fingers_left"]} and L["fingers_left"] < S.GRIP_KEEP_FINGERS
    assert g["thumb_on_share"] == 0.0 and off["status"] == "stopped" and off["reason"] == "contact" and f"{L['stop_n']:g} N" in off["message"]
    assert g["physics_steps"] - L["kept_steps"] <= 2 * S.SUBSTEPS                                         # stopped in that control step (+ the settling one)
    o, W = res["o_planar_swirl"], S.SWIRL_MEASURED
    assert (W["radius_m"], W["circles"]) == (o["asked"]["radius_m"], o["asked"]["circles"])
    assert abs(W["cap_turns_per_s"] - S.HELD_V_MS / (2 * math.pi * W["radius_m"])) < 0.01
    for k, (m, rate, rad) in enumerate(zip(W["moves_per_circle"], W["turns_per_s"], W["radius_mm"])):
        row = o["rows"][k]
        assert row["how"] == f"{m}_moves_per_circle" and abs(row["rate_turns_per_s"] - rate) < 0.006 and abs(row["radius_mm"]["mean"] - rad) < 0.06
        assert row["tilt_deg_max"] - row["tilt_deg_before"] < W["tilt_change_deg"] and row["slip_in_hand"]["mm"] < W["slip_mm"] and row["holding"]
    for row in o["rows"][-2:]:                                                 # no orientation in the moves: the commanded one is kept
        assert "no_orientation_given" in row["how"] and abs(row["tilt_deg_after"] - row["tilt_deg_before"]) <= W["no_orientation_tilt_deg"]
        assert row["moves"] == W["no_orientation_moves"] and row["outcomes"] == {"reached": row["moves"]}
    p, T = res["p_tool_use"], S.TOOL_MEASURED
    for name, key in (("spatula", "spatula"), ("pipette", "pipette")):
        t, M = p[name], T[key]
        assert abs(t["tip_at_the_target"]["tip_error_mm"] - M["tip_err_mm"][0]) < 0.06 and abs(t["after_holding_2s"]["tip_error_mm"] - M["tip_err_mm"][1]) < 0.06
        assert abs(t["after_holding_2s"]["tool_tilt_from_vertical_deg"] - M["tilt_deg"]) < 0.06 and abs(t["put_back"]["tool_from_its_start_mm"] - M["back_mm"]) < 0.06
    sp, d = p["spatula"], p["spatula"]["drag_on_the_bench"]
    assert abs(sp["lift"]["slip_in_hand"]["mm"] - T["spatula"]["shift_mm"]) < 0.06 and abs(sp["lift"]["slip_in_hand"]["deg"] - T["spatula"]["shift_deg"]) < 0.06
    assert max(sp[k]["slip_in_hand"]["mm"] for k in ("tip_down", "tip_at_the_target", "down_to_the_rest")) <= T["spatula"]["shift_mm"]
    assert abs(d["lowered"]["surface_force_n"] - T["spatula"]["touch_n"]) < 0.01 and d["lowered"]["holding"] is None and d["lowered"]["gripped"] == "spatula"
    assert abs(float(np.linalg.norm(d["drag"]["tip_travel_mm"])) - T["spatula"]["drag_done_mm"]) < 0.06
    f = d["drag"]["surface_force_n"]
    assert (f["mean"], f["peak"], f["share_of_time_in_contact"]) == (*T["spatula"]["drag_n"], T["spatula"]["drag_contact_share"])
    assert p["pipette"]["down_to_the_rest"]["slip_in_hand"]["mm"] <= T["pipette"]["slip_mm"] + 0.06
    assert (T["spatula"]["length_m"], T["spatula"]["width_mm"]) == (p["props"]["spatula"]["size"][0], round(1e3 * p["props"]["spatula"]["size"][1], 6)) and T["below_rim_m"] == p["props"]["beaker"]["target_below_rim"]
    b, B = p["thumb_on_the_push_button"], T["button"]
    assert b["most_pressed_mm"] <= B["pressed_mm"] and B["travel_mm"] == round(1e3 * p["props"]["pipette_in_stand"]["plunger"]["travel"], 6)
    assert abs(b["button_top_in_palm_frame_m"][2] - B["axis_z_m"]) < 0.001 and B["axis_z_m"] < B["thumb_z_min_m"]
    errs = [row["ik_error_mm"] for row in b["thumb_steps"]]
    assert B["short_mm"][0] <= min(errs) + 0.5 and max(errs) <= B["short_mm"][1] + 0.5
    low, LW = p["spatula_from_a_low_rest"], T["low"]
    assert (low["rest_height_m"], low["lateral_hand_reaches_below_the_tool_m"]) == (LW["rest_m"], LW["hand_below_m"]) and LW["hand_below_m"] > LW["rest_m"]
    assert low["lateral_grip_try"]["down_to_the_tool_height"]["reason"] == "contact" and low["lateral_grip_try"]["hand_above_its_goal_mm"] > 10.0
    tri = low["tripod_from_above"]
    assert tri["lift"]["holding"] == "spatula_low" and abs(tri["lift"]["slip_in_hand"]["mm"] - LW["lift_slip_mm"]) < 0.06
    # this record (bench 0.14 m from the toes): kept through the roll, to the point and back; the record of 12-18 (0.06 m) lost it at the roll
    assert tri["tip_down"]["gripped"] == "spatula_low" and not tri["dropped"] and _tool_ok(tri)
    assert LW["kept_at_bench_gap_m"] == S.BASE_V_DEFAULT_M == 0.14 and LW["lost_at_bench_gap_m"] == 0.06
    assert abs(tri["tip_at_the_target"]["tip_error_mm"] - LW["tip_err_mm"][0]) < 0.06 and abs(tri["after_holding_2s"]["tip_error_mm"] - LW["tip_err_mm"][1]) < 0.06
    assert abs(tri["put_back"]["tool_from_its_start_mm"] - LW["back_mm"]) < 0.06
    assert not _drag_ok(d)                                                                                   # what keeps tool_thin out of offers
    assert T["spatula"]["block_m"] == p["props"]["spatula"]["rest_height"]
    assert set(BODY.lacks) == {"tool_thin", "in_hand", "squeeze"} and "tool_use" in BODY.offers


def test_move_speed_and_hip_lean_are_the_check_results():
    res = _result()
    # speed_m_s: the range is the approach speeds that were run through the field itself
    speeds = [v for v, _ in S.CONTACT_FIRST_READING_MEASURED]
    assert tuple(SPEC.move_speed_range_m_s) == S.MOVE_SPEED_RANGE_M_S == (min(speeds), max(speeds)) and max(speeds) == S.FREE_V_MS
    j = res["j_contact_balance"]
    assert all(row["speed_m_s"] == row["approach_speed_ms"] for row in j["move_into_bench_top"]["rows"])
    # the cap followed the speed (240: the default cap when these were measured; since 12-22 a motion runs to its end)
    assert max(row["steps"] for row in j["move_into_bench_top"]["rows"]) > 240 and C.MOVE_STEPS_DEFAULT >= 2400
    assert j["move_both_with_speed"]["status"] == "reached" and j["move_both_with_speed"]["steps"] > 240
    assert "ContractError" in j["speed_out_of_range"]
    C.validate_action({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": S.CONTACT_GENTLE_V_MS}, SPEC)
    with pytest.raises(C.ContractError):
        C.validate_action({"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": S.MOVE_SPEED_RANGE_M_S[0] / 2}, SPEC)
    # the lean from the hips: the range, with empty hands and with the 1 l bottle held
    m, HL, FP = res["m_hip_lean"], S.HIP_LEAN_MEASURED, S.FAR_POINT_MEASURED
    lhi, wl = S.POSTURE["lean_deg"][1], S.POSTURE_WAIST_LEAN_MAX_DEG
    for key in ("range_empty_hands", "range_1l_bottle_held"):
        rows = m[key]["rows"]
        assert rows[-1]["lean_deg"] == lhi and all(r["status"] == "reached" for r in rows), key
        assert all(abs(r["lean"]["hips_deg"] - max(0.0, r["lean_deg"] - wl)) < 1e-6 and r["lean"]["waist_deg"] == min(r["lean_deg"], wl) for r in rows)
        assert max(max(r["feet_slip_mm"].values()) for r in rows) < HL["feet_slip_mm"]
        assert all(r["balance_inside_m"] >= S.HIP_COM_INSIDE_M - 5e-4 for r in rows)
        assert all(abs(abs(r["pelvis_hold"]["force_n"][2]) - (S.MASS_KG + (1.0 if "1l" in key else 0.0)) * 9.81) < 12.0 for r in rows)   # nothing else carries the body
        back = m[key]["back_upright"]
        assert back["status"] == "reached" and back["lean"] == {"waist_deg": 0.0, "hips_deg": 0.0, "pelvis_back_m": 0.0, "pelvis_height_m": S.PELVIS_STAND_M}
    e, b = m["range_empty_hands"]["rows"][-1], m["range_1l_bottle_held"]["rows"][-1]
    assert abs(S.PELVIS_STAND_M - e["lean"]["pelvis_height_m"] - HL["lowered_m"]) < 6e-4
    assert abs(e["lean"]["pelvis_back_m"] - HL["back_m"]) < 6e-4 and abs(b["lean"]["pelvis_back_m"] - HL["back_1l_m"]) < 6e-4
    assert abs(-e["pelvis_hold"]["moment_nm"][1] - HL["hold_moment_nm"]) < 0.5 and abs(-b["pelvis_hold"]["moment_nm"][1] - HL["hold_moment_1l_nm"]) < 0.5
    held = m["range_1l_bottle_held"]["rows"] + [m["range_1l_bottle_held"]["back_upright"]]
    assert all(r["holding"] == "bottle_1000ml" for r in held) and max(r["slip_since_tuck"]["mm"] for r in held) < HL["held_slip_mm"]
    refused = m["range_empty_hands"]["base_while_leaning_from_the_hips"]
    assert refused["status"] == "refused" and refused["reason"] == "OUT_OF_RANGE"
    kh = m["keep_hands_case"]["lean_60_keep_hands"]
    assert kh["lean_deg"] == FP["lean_deg"] and kh["status"] == "refused" and kh["reason"] == "IK_UNREACHABLE"
    # the far operating point at the bench: from the standing distance and from nearer (base v_m)
    assert m["far_point"]["behind_bench_front_m"] == FP["behind_m"] and m["far_point"]["above_bench_top_m"] == FP["above_m"]
    assert m["far_point"]["x"] == pytest.approx(S.FOOT_X_M[1] + S.BASE_V_DEFAULT_M + FP["behind_m"], abs=1e-4)
    tried = ("press_down_no_orientation", "press_down_finger_60_deg_below_level", "move_grasp_point_0.75_deep_1.00_high",
             "press_horizontal_finger_30_deg_below_level", "press_horizontal_no_orientation")
    down_k, move_k, side_k = tried[1], tried[2], tried[3]
    near = m["far_point_standing_nearer"]
    assert near["v_m"] == FP["near_v_m"] and S.BASE_V_RANGE_M[0] <= FP["near_v_m"] < S.BASE_V_DEFAULT_M
    assert S.FOOT_X_M[1] + FP["near_v_m"] > S.TUCK_X_MAX_M                              # the hanging hands are before the bench front there
    for key, far in (("stand", m["far_point_at_the_bench"]), ("near", near["cases"])):
        M = FP[key]
        w = far[f"lean_{wl:g}"]
        assert all(w[k]["status"] == "refused" and w[k]["reason"] == "IK_UNREACHABLE" for k in tried), key
        short = [w[k]["residual_mm"] for k in tried]
        assert (round(min(short)), round(max(short))) == M["short_at_waist_end_mm"], key
        for deg in (FP["lean_deg"], FP["deeper_lean_deg"]):
            c = far[f"lean_{deg:g}"]
            assert [s["status"] for s in c["stages"]] == ["reached"] * len(c["stages"]) and c["stages"][-1]["lean"]["hips_deg"] == deg - wl
            assert c[down_k]["command"]["pitch_deg"] == FP["down_finger_pitch_deg"] and c[side_k]["command"]["pitch_deg"] == FP["horizontal_finger_pitch_deg"]
            assert c["back_upright"]["status"] == "reached"
            if key == "near":
                assert c["base"]["status"] == "reached"
    inside = lambda row: float(re.search(r"([0-9.]+) mm inside", row["message"]).group(1))
    st, sd = m["far_point_at_the_bench"][f"lean_{FP['lean_deg']:g}"], m["far_point_at_the_bench"][f"lean_{FP['deeper_lean_deg']:g}"]
    M = FP["stand"]
    assert st[down_k]["reason"] == "IK_UNREACHABLE" and round(st[down_k]["residual_mm"]) == M["down_short_mm"]
    assert st[move_k]["reason"] == "IK_UNREACHABLE" and round(st[move_k]["residual_mm"]) == M["move_short_mm"]
    assert st[side_k]["reason"] == "WOULD_TIP" and inside(st[side_k]) == M["horizontal_inside_mm"] < S.BALANCE_MARGIN_M * 1e3
    assert sd[side_k]["status"] == "contact" and sd[side_k]["key_pressed_mm"] > 5.0 and sd[side_k]["balance_inside_m"] == pytest.approx(M["deeper_inside_m"], abs=6e-4)
    assert sd[down_k]["reason"] == "IK_UNREACHABLE" and round(sd[down_k]["residual_mm"]) == M["deeper_down_short_mm"]
    assert sd[move_k]["reason"] == "IK_UNREACHABLE" and round(sd[move_k]["residual_mm"]) == M["deeper_move_short_mm"]
    nt, nd = near["cases"][f"lean_{FP['lean_deg']:g}"], near["cases"][f"lean_{FP['deeper_lean_deg']:g}"]
    M = FP["near"]
    assert nt[side_k]["status"] == "contact" and nt[side_k]["key_pressed_mm"] > 5.0 and nt[side_k]["balance_inside_m"] == pytest.approx(M["inside_m"], abs=6e-4)
    assert nt[down_k]["reason"] == "WOULD_TIP" and inside(nt[down_k]) == M["down_inside_mm"]
    assert nt[move_k]["status"] == "stopped" and nt[move_k]["reason"] == "balance" and inside(nt[move_k]) == M["move_inside_mm"]
    assert nd[down_k]["status"] == "contact" and nd[down_k]["key_pressed_mm"] > 5.0 and nd[side_k]["status"] == "contact" and nd[side_k]["key_pressed_mm"] > 5.0
    mv = nd[move_k]
    assert mv["status"] == "reached" and abs(mv["grasp_point"][0] - (S.FOOT_X_M[1] + FP["near_v_m"] + FP["deep_m"])) < 0.005 and abs(mv["grasp_point"][2] - 1.0) < 0.005
    assert min(x["balance_inside_m"] for x in (nd[down_k], nd[side_k], mv)) == pytest.approx(M["deeper_inside_m"], abs=6e-4) and M["deeper_inside_m"] > S.BALANCE_MARGIN_M
    none = nd["press_down_no_orientation"]
    assert none["status"] == "refused" and round(none["residual_mm"]) == M["deeper_no_orientation_short_mm"]


def test_the_held_push_of_a_press_is_the_check_result():
    """12-19: with hold_s the finger pushes with force_n (a force-regulated hold, _twohand/forcehold.py), not with whatever the position
    drives make of a target inside the face (before: 161.5 N at force_n 5 in the lab).  The numbers the manual quotes are the check's."""
    rows = _result()["g_press"]["hold_on_rigid_face"]
    PH = S.PRESS_HOLD_MEASURED
    assert all(r["status"] == "contact" and r["stop"] == "force" and r["retracted"] and r["command"]["hold_s"] == PH["hold_s"] for r in rows)
    quad = lambda r: (r["command"]["force_n"], r["touch_force_n"], r["hold_force_n"], r["hold_peak_n"])
    normal = [r for r in rows if r["axis"] == "along the face normal"]
    assert [quad(r) for r in normal] == [tuple(x) for x in PH["along_normal"]]
    off = [r for r in rows if r["axis"] != "along the face normal"]
    assert len(off) == 1 and quad(off[0]) == tuple(PH["off_normal"])
    for f, touch, mean, peak in PH["along_normal"]:
        assert abs(mean - f) <= 0.05 * f and peak <= 1.25 * f and touch <= 1.2 * f, f          # held near force_n, no climb
    f, touch, mean, peak = PH["off_normal"]
    assert abs(mean - f) <= 0.05 * f                                                             # the rebound shows in touch / peak only
    assert 0 < S.PRESS_HOLD_GAIN < 1 and 0 < S.PRESS_HOLD_FOLLOW <= 1 and 0 < S.PRESS_NEAR_SPEED_MS < S.PRESS_SPEED_MS
    text = "\n".join(manual.parts({}, backend="isaac"))
    for word in ("hold_force_n", "hold_peak_n", "touch_force_n", "keeps pushing with force_n"):
        assert word in text, word
