"""Unitree G1-D + Dex3-1 body, offline (no Isaac): the spec against the URDF, the contract against the spec, the manual against the
spec, the measured numbers against the check's result file, the body card against the ability list."""
import json
import math
import os
import re
import xml.etree.ElementTree as ET

import pytest

from rua.bodies import _base
from rua.bodies._twohand import contract as C
from rua.bodies.unitree_g1d_dex3 import BODY, manual as M, spec as S
from rua.bodies.unitree_g1d_dex3.checks import measured
from rua.skills._base import ABILITIES

HERE = os.path.dirname(os.path.abspath(S.__file__))
URDF = {j.get("name"): j for j in ET.parse(os.path.join(HERE, "model", "g1_d_with_dex3_1.urdf")).getroot().iter("joint")}


def lim(name):
    e = URDF[name].find("limit")
    return float(e.get("lower")), float(e.get("upper"))


def close(a, b, tol=1e-6):
    return all(math.isclose(x, y, abs_tol=tol) for x, y in zip(a, b)) and len(a) == len(b)


# ---------------------------------------------------------------------------------------------------------------- spec vs URDF
def test_spec_is_a_contract_spec_and_sane():
    assert isinstance(S.SPEC, C.Spec) and S.SPEC.name == BODY.name == "unitree_g1d_dex3"
    assert set(S.SPEC.grasp_point) == set(C.HANDS)
    for h in C.HANDS:
        assert S.SPEC.grasp_point[h] == {"link": f"{h}_hand_palm_link", "xyz": (S.GRASP_X_M, 0.0, 0.0)}
        for row in S.PALM_IN_HAND[h]:                               # a rotation: orthonormal rows
            assert math.isclose(sum(v * v for v in row), 1.0)
    assert set(S.SPEC.fingertips) <= {"thumb", "index", "middle"}
    assert S.SPEC.base_yaw is True and S.SPEC.actuate_symbolic is True
    lo, hi = S.SPEC.press_force_range_n
    assert lo < S.SPEC.press_force_default_n <= hi
    assert S.SPEC.base_v_range_m[0] <= S.SPEC.base_v_default_m <= S.SPEC.base_v_range_m[1]
    for (a, b) in S.SPEC.xyz_bounds:
        assert a < b


def test_every_shape():
    assert set(S.SPEC.shapes) == set(S.SHAPES) == {"open", "power", "pinch", "tip", "nip", "point", "hook"}
    for name, sh in S.SHAPES.items():
        assert S.SPEC.shapes[name]["what"] == sh["what"] and sh["what"]
        tab = sh["aperture"]
        if tab is None:
            assert S.SPEC.shapes[name]["aperture_max_m"] is None and sh["closed"] is None
            assert C.aperture_m(S.SPEC, name, 0.3) is None
        else:
            assert S.SPEC.shapes[name]["aperture_max_m"] == tab[0][1] and tab[0][0] == 0.0
            assert all(t1 > t0 and o1 < o0 for (t0, o0), (t1, o1) in zip(tab, tab[1:]))          # closing: t up, opening down
            assert math.isclose(C.aperture_m(S.SPEC, name, 1.0), tab[0][1]) and C.aperture_m(S.SPEC, name, -1.0) is None
            for v in (1.0, 0.5, 0.0, -0.5):                         # value -> opening -> t -> opening comes back
                want = C.aperture_m(S.SPEC, name, v)
                got = S.t_to_aperture(name, S.aperture_to_t(name, want))
                assert math.isclose(got, max(want, tab[-1][1]), abs_tol=1e-9)
        for side in C.HANDS:                                        # every shape, open and closed, inside the finger joints' limits
            for t in (0.0, 0.5, 1.0):
                for jn, q in S.shape_joint_q(side, name, t).items():
                    lo, hi = S.FINGER_LIMITS_RAD[side][jn]
                    assert lo - 1e-3 <= q <= hi + 1e-3, (name, jn, q)


def test_posture_ranges_are_the_urdf_limits():
    stages = [lim(n) for n in S.COLUMN_JOINTS]
    assert all(close(s, (0.0, S.COLUMN_STAGE_M)) for s in stages)
    assert close(S.SPEC.posture["height_m"], (0.0, sum(s[1] for s in stages)))
    assert close(S.SPEC.posture["lean_deg"], [math.degrees(v) for v in lim(S.WAIST_PITCH_JOINT)], 1e-3)
    assert close(S.SPEC.posture["turn_deg"], [math.degrees(v) for v in lim(S.WAIST_YAW_JOINT)], 1e-3)
    assert close(S.WAIST_PITCH_RAD, lim(S.WAIST_PITCH_JOINT), 1e-4) and close(S.WAIST_YAW_RAD, lim(S.WAIST_YAW_JOINT), 1e-4)
    assert "side_deg" not in S.SPEC.posture
    for n in S.COLUMN_JOINTS:
        assert math.isclose(float(URDF[n].find("limit").get("velocity")), S.COLUMN_STAGE_SPEED_MS)


def test_finger_and_arm_limits_are_the_urdf_limits():
    for side in C.HANDS:
        assert set(S.SPEC.finger_joints[side]) == {f"{side}_hand_{n}_joint" for n in S.FINGER_ORDER}
        for jn, pair in S.SPEC.finger_joints[side].items():
            assert close(pair, lim(jn), 1e-6), jn
        for suffix, pair, eff in zip(S.ARM_JOINT_SUFFIXES, S.ARM_LIMITS_RAD[side], S.ARM_EFFORT_NM):
            assert close(pair, lim(f"{side}_{suffix}"), 1e-6), suffix
            assert math.isclose(float(URDF[f"{side}_{suffix}"].find("limit").get("effort")), eff), suffix
        for n, q in zip(S.ARM_JOINT_SUFFIXES, S.TUCKED_ARM_RAD[side]):
            lo, hi = lim(f"{side}_{n}")
            assert lo <= q <= hi


# ---------------------------------------------------------------------------------------------------------------- contract vs spec
MINIMAL = {
    "move": {"hand": "left", "xyz": [0.4, 0.2, 1.0]},
    "move_both": {"left": {"xyz": [0.4, 0.2, 1.0]}, "right": {"xyz": [0.4, -0.2, 1.0]}},
    "hand": {"hand": "right", "shape": "power"},
    "fingers": {"hand": "left", "q": {"left_hand_index_0_joint": -0.5}},
    "posture": {"height_m": 0.1},
    "tuck": {},
    "base": {"station": "bench", "u_m": 0.0},
    "press": {"hand": "right", "xyz": [0.5, -0.2, 0.9], "axis": [0, 0, -1]},
    "turn": {"hand": "right", "axis": [1, 0, 0], "angle_deg": 30.0},
    "actuate": {"hand": "right", "tool": "pipette", "action": "draw"},
    "hold": {"steps": 10},
    "done": {},
}


def test_a_minimal_action_of_every_control_validates():
    assert set(MINIMAL) == set(C.CONTROLS) == set(BODY.primitives)
    for c, body in MINIMAL.items():
        a = C.validate_action({"control": c, **body}, S.SPEC)
        assert a["control"] == c
    a = C.validate_action({"control": "move", **MINIMAL["move"]}, S.SPEC)
    assert a["use"] == "whole" and a["max_steps"] == C.MOVE_STEPS_DEFAULT
    a = C.validate_action({"control": "press", **MINIMAL["press"]}, S.SPEC)
    assert a["force_n"] == S.PRESS_FORCE_DEFAULT_N and a["finger"] == "index"
    a = C.validate_action({"control": "base", **MINIMAL["base"]}, S.SPEC)
    assert a.get("v_m", S.SPEC.base_v_default_m) == S.BASE_V_DEFAULT_M
    assert C.validate_action({"control": "tuck"}, S.SPEC)["hand"] == "both"
    assert C.validate_action({"control": "tuck", "hand": "right"}, S.SPEC)["hand"] == "right"
    # the speed of a move: this body takes it, inside the range the check measured
    lo, hi = S.SPEC.move_speed_range_m_s
    assert (lo, hi) == S.MOVE_SPEED_RANGE_M_S and hi == S.FREE_V_MS and lo == min(v for v, _, _ in S.MEASURED["contact_first_reading_n"])
    assert C.validate_action({"control": "move", **MINIMAL["move"], "speed_m_s": lo}, S.SPEC)["speed_m_s"] == lo
    assert C.validate_action({"control": "move_both", **MINIMAL["move_both"], "speed_m_s": 0.05}, S.SPEC)["speed_m_s"] == 0.05
    assert "speed_m_s" not in C.validate_action({"control": "move", **MINIMAL["move"]}, S.SPEC)
    # press with an orientation of the hand
    a = C.validate_action({"control": "press", **MINIMAL["press"], "yaw_deg": 0, "pitch_deg": 45, "roll_deg": 0}, S.SPEC)
    assert a["pitch_deg"] == 45
    for shape in S.SHAPES:
        C.validate_action({"control": "hand", "hand": "left", "shape": shape}, S.SPEC)


def test_what_this_body_does_not_take_is_rejected():
    for bad in ({"control": "posture", "side_deg": 5.0}, {"control": "posture", "height_m": 0.5}, {"control": "posture", "lean_deg": 140.0},
                {"control": "hand", "hand": "left", "shape": "fist"}, {"control": "fingers", "hand": "left", "q": {"left_hand_index_0_joint": 0.5}},
                {"control": "press", "hand": "left", "xyz": [0.5, 0.2, 0.9], "axis": [0, 0, -1], "force_n": 40.0},
                {"control": "move", "hand": "left", "xyz": [0.4, 0.2, 9.0]}, {"control": "tuck", "hand": "both hands"},
                {"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": S.FREE_V_MS + 0.1},
                {"control": "move", "hand": "left", "xyz": [0.4, 0.2, 1.0], "speed_m_s": S.MOVE_SPEED_RANGE_M_S[0] / 2}):
        with pytest.raises(C.ContractError):
            C.validate_action(bad, S.SPEC)


# ---------------------------------------------------------------------------------------------------------------- manual vs spec
TEMPLATES = ("ROBOT", "FRAME", "HANDS", "STATE", "CONTROLS", "OUTCOME", "RULES", "WORK", "LIMITS")


def test_the_templates_hold_no_number_of_their_own():
    lits = sorted(M.LITERALS, key=len, reverse=True)
    for name in TEMPLATES:
        text = getattr(M, name).replace("{{", "").replace("}}", "")
        fields = re.findall(r"\{([a-z_0-9]+)(?::[^}]*)?\}", text)
        assert set(fields) <= set(M.numbers()), (name, set(fields) - set(M.numbers()))
        text = re.sub(r"\{[^}]*\}", " ", text)
        for lit in lits:
            text = text.replace(lit, " ")
        assert not re.search(r"\d", text), (name, re.findall(r"\S*\d\S*", text))


def test_every_number_the_manual_states_is_the_spec_constant():
    n = M.numbers()
    used = set()
    for name in TEMPLATES:
        used |= set(re.findall(r"\{([a-z_0-9]+)(?::[^}]*)?\}", getattr(M, name).replace("{{", "").replace("}}", "")))
    assert used == set(n), (used ^ set(n))                           # no dead entry, no missing one
    P, ms = S.SPEC.posture, S.MEASURED
    want = dict(
        grasp_x=S.GRASP_X_M, palm_face=S.PALM_FACE_M, tip_x=S.FINGERTIP_X_M, stage=S.COLUMN_STAGE_M, arm_k=S.ARM_STIFFNESS, dt_ms=1000.0 / 120.0,
        mdef=C.MOVE_STEPS_DEFAULT, mmax=C.MOVE_STEPS_MAX, fv=S.FREE_V_MS, fw=S.FREE_W_DEGS, hv=S.HELD_V_MS, hw=S.HELD_W_DEGS,
        col_v=S.COLUMN_STAGE_SPEED_MS, col_v2=2 * S.COLUMN_STAGE_SPEED_MS, pos_mm=S.MOVE_POS_TOL_M * 1000, rot=S.MOVE_ROT_TOL_DEG,
        h0=P["height_m"][0], h1=P["height_m"][1], l0=P["lean_deg"][0], l1=P["lean_deg"][1], t0=P["turn_deg"][0], t1=P["turn_deg"][1],
        lean_rate=S.POSTURE_LEAN_DEGS, turn_rate=S.POSTURE_TURN_DEGS,
        stop_n=S.CONTACT_STOP_N, flag_n=S.CONTACT_FLAG_N, wrist_n=S.ARM_EFFORT_NM[-1] / S.WRIST_TO_GRASP_M, wrist_arm=S.WRIST_TO_GRASP_M,
        v0=S.BASE_V_RANGE_M[0], v1=S.BASE_V_RANGE_M[1], vdef=S.BASE_V_DEFAULT_M, clear_mm=S.ARMS_CLEAR_MARGIN_M * 1000,
        pdd=C.PRESS_DEPTH_DEFAULT_M, pdm=C.PRESS_DEPTH_MAX_M, pf0=S.PRESS_FORCE_RANGE_N[0], pf1=S.PRESS_FORCE_RANGE_N[1], pfd=S.PRESS_FORCE_DEFAULT_N,
        ps0=C.PRESS_STANDOFF_RANGE_M[0], ps1=C.PRESS_STANDOFF_RANGE_M[1], psd=C.PRESS_STANDOFF_DEFAULT_M, phold=C.PRESS_HOLD_MAX_S,
        ts0=C.TURN_SPEED_RANGE_DEGS[0], ts1=C.TURN_SPEED_RANGE_DEGS[1], tsd=C.TURN_SPEED_DEFAULT_DEGS, tdef=C.TURN_STEPS_DEFAULT, tmax=C.TURN_STEPS_MAX,
        hmax=C.HOLD_STEPS_MAX, done_s=S.DONE_HOLD_S, hand_steps=S.HAND_STEPS_MAX, grip_nm=S.GRIP_LEAD_RAD * S.FINGER_STIFFNESS,
        ap_power=S.SHAPES["power"]["aperture"][0][1], ap_pinch=S.SHAPES["pinch"]["aperture"][0][1],
        m_pos=ms["move_worst_pos_mm"], m_rot=ms["move_worst_rot_deg"], other_mm=ms["other_hand_moved_mm"], clear_down=ms["clear_palm_down_m"],
        clear_side=ms["clear_palm_side_m"], keep_mm=ms["keep_hands_moved_mm"], base_mm=ms["base_worst_mm"], bh_mm=ms["base_hold_slip_mm"],
        pour_got=ms["pour_turned_deg"],
        sp0=S.MOVE_SPEED_RANGE_M_S[0], sp1=S.MOVE_SPEED_RANGE_M_S[1], hover_mm=S.BASE_HOVER_M * 1000, bv=S.BASE_V_MAX_MS, bw=S.BASE_W_MAX_DEGS, ba=S.BASE_LIN_ACC_MS2, bd=S.BASE_LIN_DEC_MS2,
        tuck_lift=S.TUCK_LIFT_M, carry_y=S.CARRY_Y_M, cz0=S.CARRY_Z_RANGE_M[0], cz1=S.CARRY_Z_RANGE_M[1], twice=2 * S.CONTACT_STOP_N,
        gentle=ms["contact_gentle_speed_m_s"], crate_lift_mm=ms["crate"]["lift_mm"], crate_fwd_mm=ms["crate"]["forward_mm"],
        crate_turn_mm=ms["crate"]["turn_carry_mm"], btol_mm=S.BASE_POS_TOL_M * 1000,
        pinch_back_mm=(S.GRASP_X_M - S.PINCH_POINT_HAND_M[0]) * 1000, pinch_below_mm=-S.PINCH_POINT_HAND_M[2] * 1000,
    )
    # the contact table of the manual is the measured one, row by row, and the gentle speed is what the table says
    rows = ms["contact_first_reading_n"]
    for v, a, b in rows:
        assert f"{v:.2f} m/s {a:.0f} / {b:.0f} N" in n["c_table"]
    under = [v for v, a, b in rows if max(a, b) < 2 * S.CONTACT_STOP_N]
    assert ms["contact_gentle_speed_m_s"] == max(v for v in under if all(w in under for w, _, _ in rows if w <= v))
    assert max(max(a, b) for v, a, b in rows if v == S.FREE_V_MS) > 2 * S.CONTACT_STOP_N     # at the free speed the stop is an impact
    for k, v in want.items():
        assert math.isclose(n[k], v, rel_tol=1e-12, abs_tol=1e-12), (k, n[k], v)
    for side in C.HANDS:                                             # the finger limits the manual lists
        for jn, (lo, hi) in S.FINGER_LIMITS_RAD[side].items():
            assert f"{jn.replace(side + '_hand_', '').replace('_joint', '')} {lo:.3f}..{hi:.3f}" in n["finger_limits"]


def test_the_manual_renders():
    parts = M.parts({}, backend="isaac")
    assert len(parts) == len(TEMPLATES) and all(isinstance(p, str) and len(p) > 200 for p in parts)
    text = "\n".join(parts)
    assert "{" not in text.replace("{joint: rad}", "") or re.search(r"\{[a-z_]+:\.", text) is None      # no unfilled placeholder
    for c in C.CONTROLS:
        assert re.search(rf"^- {c}\b", parts[4], re.M), c
    for r in C.STOP_REASONS:
        if r == "load":                                   # the shared contract's sixth reason: only the H2 Plus session emits it
            assert '"load"' not in open(S.__file__.replace("spec.py", "session.py")).read()
            continue
        assert re.search(rf"\b{r}\b", text), r
    for r in ("IK_UNREACHABLE", "ARMS_NOT_CLEAR", "OUT_OF_RANGE", "UNKNOWN_STATION", "EPISODE_CAP", "HAND_NOT_FREE", "NO_TOOL_PLAN"):
        assert r in C.REFUSE_REASONS and r in text, r
    for s in S.SHAPES:
        assert f"{s} = " in parts[2]
    assert "The base is CARRIED, as in Unitree's own simulation" in text and "does not tip" in text and S.BASE_MODE == "carried"
    assert "No balance rule" in text and "WOULD_TIP" not in text                                         # a carried base cannot tip
    assert "speed_m_s" in parts[4] and "approach it with a slow move" in parts[6]
    tuck = re.search(r"^- tuck .*$", parts[4], re.M).group(0)
    assert "grips nothing" in tuck and "grips something" in tuck and "keeps its orientation" in tuck      # the carry pose with and without an object
    assert "one turn about the hinge axis" in parts[7] and "NOT picked up" in parts[7] and "A faster swirl is not in this version" in parts[7]
    assert M.parts({}, backend="mock")[0].startswith("(This text describes the body as it runs in the Isaac simulator")


def test_measured_numbers_are_the_result_file():
    R = json.load(open(measured.RESULT))
    assert not R["errors"], R["errors"]
    assert set("abcdefghijklmnopqrs") <= set(R["done_sections"])
    got = measured.derive(R)
    assert set(got) == set(S.MEASURED)
    for k, v in got.items():
        w = S.MEASURED[k]
        if isinstance(v, dict):
            assert v == w, k
        elif isinstance(v, (tuple, list)):
            assert list(v) == list(w), (k, v, w)
        else:
            assert v == w, (k, v, w)
    assert got["grasps_dropped"] == 0
    assert got["move_worst_pos_mm"] <= S.MOVE_POS_TOL_M * 1000 and got["move_worst_rot_deg"] <= S.MOVE_ROT_TOL_DEG
    assert got["move_worst_tilt_deg"] < S.BALANCE_TILT_DEG                                              # carried: level throughout
    assert R["scene"]["dt"] == S.DT and R["scene"]["arm_drive"]["stiffness"] == S.ARM_STIFFNESS
    # the follow-up's four gaps, as the result file shows them
    assert R["i_base"]["mode"] == S.BASE_MODE == "carried" and all(r["status"] == "reached" for r in R["i_base"]["rows"])
    m = R["m_base_hold"]
    assert m["mode"] == "carried" and not m["dropped"] and all(r["status"] == "reached" and r["holding"] for r in m["rows"]) and len(m["rows"]) == 4
    assert got["base_hold_slip_mm"] < 1.0 and got["base_worst_tilt_deg"] < S.BALANCE_TILT_DEG
    assert {"i_base_relocate", "i_base_drive", "m_base_hold_relocate"} <= set(R)                    # the two other base modes stay on record
    lt = R["l_tuck"]
    assert lt["empty_over_bench"]["status"] == "reached" and lt["empty_over_bench"]["arms_clear"] and lt["empty_over_bench"]["base_after"]["status"] == "reached"
    assert lt["already_tucked"]["steps"] == 0 and lt["posture_then_tuck"]["status"] == "reached" and lt["both_after_whole_reach"]["status"] == "stopped"
    assert m["tuck_holding"]["status"] == "reached" and m["tuck_holding"]["arms_clear"] and m["tuck_holding"]["holding"]
    o = R["o_two_hand_grip"]
    assert o["held_by_both_throughout"] and not o["dropped"] and o["carry_sideways_0.20"]["reason"] == "IK_UNREACHABLE"
    assert o["carry_forward_0.20"]["status"] == "reached" and all(v == "crate" for v in o["carry_forward_0.20"]["lower"]["holding"].values())   # carried: no balance stop
    p = R["p_tip_load"]
    assert p["would_tip_with_load"]["status"] == "reached" and p["would_tip_with_load"]["held_load_kg"] and p["still_holding"]   # carried: no WOULD_TIP
    assert all(r["model_margin_with_bottle_m"] < r["model_margin_without_m"] for r in p["rows"])       # the load is in the model
    assert all(abs(r["model_margin_with_bottle_m"] - r["measured_margin_m"]) < 0.002 for r in p["rows"] if r["status"] == "reached")
    assert [r["orientation"] for r in R["g_press"]["orientation_given"]] == ["given", "given"]


# ---------------------------------------------------------------------------------------------------------------- the body card
def test_body_card():
    assert isinstance(BODY, _base.Body) and BODY.arms == 2
    groups = (BODY.offers, BODY.symbolic, BODY.lacks)
    for g in groups:
        assert set(g) <= set(ABILITIES), set(g) - set(ABILITIES)
    assert not (set(BODY.offers) & set(BODY.symbolic)) and not (set(BODY.offers) & set(BODY.lacks)) and not (set(BODY.symbolic) & set(BODY.lacks))
    assert BODY.primitives == tuple(C.CONTROLS)
    assert "carried" in BODY.base and "not driven by its wheels" in BODY.base and S.BASE_MODE == "carried"
    if S.SPEC.actuate_symbolic:
        assert "tool_actuate" in BODY.symbolic and "tool_actuate" not in BODY.offers
    # what the card offers is what the result file shows
    R = json.load(open(measured.RESULT))
    A, W, T = S.MEASURED["arc_follow"], S.MEASURED["planar_swirl"], S.MEASURED["tool_use"]
    shown = {
        "reach": R["a_move"]["n_reached"] > 0,
        "grasp": all(not v["dropped"] for v in R["d_grasp"].values()),
        "fingertip_push": all(r["status"] == "contact" for r in R["g_press"]["rows"]),
        "wrist_turn": R["h_turn"]["pour_tilt"]["out"]["status"] == "reached" and R["h_turn"]["pour_tilt"]["out"]["holding"] is not None,
        "tilt_carry": R["h_turn"]["pour_tilt"]["back"]["status"] == "reached" and R["h_turn"]["pour_tilt"]["back"]["holding"] is not None,
        "two_hands": (R["b_other_hand_stays"]["right_move"]["status"] == "reached" and R["b_other_hand_stays"]["left_still_holding"] is not None
                      and not R["e_move_both"]["dropped"] and R["o_two_hand_grip"]["held_by_both_throughout"]),
        "relocate": all(r["status"] == "reached" for r in R["i_base"]["rows"]) and not R["m_base_hold"]["dropped"],
        # round 3: a door, a drawer and a sash opened over their whole travel and closed again; a bottle round a circle; both hand tools.
        # round 4 (the caller's rule): every operation done in each of 3 repetitions, a control that ends with a factual stop
        # issued again (at most 3 issues an operation) - check section t; the single run's own stop (section q) stays in the notes
        "arc_follow": (A["reps_all_done"] and A["reps"] >= 3 and A["reps_issues_max"] <= 3 and all(v == (A["reps"], A["reps"]) for v in A["reps_done"].values())
                       and set(A["reps_done"]) == {"door_moves", "door_turn", "drawer", "sash"}
                       and min(A["door_turn_deg"], A["door_moves_deg"]) >= 89.0 and A["door_left_open_deg"] <= 1.0
                       and A["drawer_open_mm"] >= A["drawer_travel_m"] * 1000 - 2 and A["drawer_left_open_mm"] <= 2.0
                       and A["sash_open_mm"] >= A["sash_travel_m"] * 1000 - 2 and A["sash_left_open_mm"] <= 2.0 and A["sash_drift_5s_mm"] <= 1.0),
        "planar_swirl": (W["all_reached"] and W["radius_mm"][0] > 0.75 * W["radius_asked_mm"] and W["radius_mm"][1] < 1.25 * W["radius_asked_mm"]
                         and W["tilt_deg"] < 5.0 and W["slip_mm"] < 1.0),
        "tool_use": T["pipette_ok"],
        "tool_thin": T["spatula_ok"],
    }
    assert T["pipette_ok"] and not T["spatula_picked_up"]                # one tool of the two: the thin-tool ability stays out, the notes say so
    assert "tool_use" in BODY.offers and "tool_thin" in BODY.lacks and "tool_thin is NOT under offers" in BODY.notes
    assert W["turns_per_s"] < W["turns_per_s_asked"] and "1 turn a second is not reached" in BODY.notes
    assert set(BODY.offers) == {k for k, v in shown.items() if v}, shown


def test_the_held_push_of_a_press_stays_near_force_n():
    """12-19: in the hold of a press the finger pushes with force_n (a force-regulated hold, _twohand/forcehold.py) - before, the joint
    targets stayed up to PRESS_LEAD_MAX_M inside the face and the hold pushed with the drives' stiffness times that lead (in the lab:
    17.3 N on average, 34.1 N at most, for force_n 5).  Measured on the check scene's rigid bench top (section g)."""
    m = S.MEASURED
    rows = list(zip(m["press_rigid_asked_n"], m["press_rigid_touch_n"], m["press_rigid_hold_mean_n"], m["press_rigid_hold_peak_n"]))
    assert [r[0] for r in rows] == [5.0, 10.0, S.PRESS_FORCE_RANGE_N[1]] and m["press_rigid_hold_s"] == 1.0
    for f, touch, mean, peak in rows:
        assert abs(mean - f) <= 0.05 * f and peak <= 1.3 * f and touch <= 1.2 * f, f
    assert 0 < S.PRESS_HOLD_GAIN < 1 and 0 < S.PRESS_HOLD_INTEGRAL < 1 and 0 < S.PRESS_HOLD_FOLLOW <= 1 and 0 < S.PRESS_NEAR_SLOWDOWN < 1
    text = "\n".join(M.parts({}, backend="isaac"))
    for word in ("hold_peak_n", "touch_force_n", "keeps pushing with force_n", "Measured on the rigid bench top"):
        assert word in text, word
