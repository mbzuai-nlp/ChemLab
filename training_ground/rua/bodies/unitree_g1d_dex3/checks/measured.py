"""spec.MEASURED from checks/primitives_result.json: derive(result) recomputes every entry.  Standard library only.

    python -B -m rua.bodies.unitree_g1d_dex3.checks.measured        prints the dict to paste into spec.py

rua/tests/test_body_unitree_g1d_dex3.py asserts spec.MEASURED == derive(the result file), so a number the manual quotes as measured
cannot differ from what the check wrote.
"""
from __future__ import annotations

import json
import os

from .. import spec as S

RESULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "primitives_result.json")
MIN_OPEN_HAND_HEIGHT_M = 1.00          # the lowest test height over the 0.857 m bench at which an open hand touches it in neither orientation


def arc_reps(t: dict) -> dict:
    """Section t (round 4): every handle operation repeated; a control that ends with a factual stop is issued again (at most
    `issues` times an operation).  reps_done: {way: (opens done, closes done)}; reps_again: the operations that needed it."""
    again = []
    for way, w in t["ways"].items():
        for row in w["rows"]:
            for op in ("open", "close"):
                for st in row[op]["stops"]:
                    again.append((way, op, row["rep"], st["reason"], st.get("on"), st.get("met"), round(float(st.get("force_n") or 0.0), 1)))
    return {"reps": t["reps"], "reps_issues_max": t["issues_max"],
            "reps_done": {way: (w["open_done"], w["close_done"]) for way, w in t["ways"].items()},
            "reps_again": again, "reps_again_force_n": max([a[6] for a in again], default=0.0), "reps_all_done": bool(t["all_done"])}


def derive(R: dict) -> dict:
    a, gap = R["a_move"], R["scene"]["bench"]["chassis_front_gap_m"]
    rows = [r for r in a["rows"] if r["height_m"] >= MIN_OPEN_HAND_HEIGHT_M - 1e-9]
    ok = [r for r in rows if r["status"] == "reached"]
    every = [r for r in a["rows"] if r["status"] == "reached"]         # every reached move, the low heights included
    arm_ok = max(r["beyond_bench_front_m"] for r in ok if r["use"] == "arm")
    arm_no = min(r["beyond_bench_front_m"] for r in rows if r["use"] == "arm" and r["status"] == "refused")
    whole = [r for r in rows if r["use"] == "whole"]
    whole_ok = max(b for b in {r["beyond_bench_front_m"] for r in whole} if all(r["status"] == "reached" for r in whole if r["beyond_bench_front_m"] == b))
    heights = sorted({r["height_m"] for r in whole if all(x["status"] == "reached" for x in whole if x["height_m"] == r["height_m"])})
    c = R["c_hand"]["rows"]
    empty = {s: next(r["measured_opening_mm"] for r in c if r["hand"] == "left" and r["shape"] == s and r["value"] == -1.0) for s in ("power", "pinch")}
    d = R["d_grasp"]
    shift = [v["set_down"]["xy_err_mm"] for k, v in d.items() if k != "bottle_small_pinch_from_above"]
    f = R["f_posture"]
    ax = lambda name: max(abs(r["error"]) for r in f["axes"] if r["axis"] == name and r["status"] == "reached")
    keep = [max(r["hands_moved_mm"].values()) for r in f["keep_hands"] if r["status"] == "reached"]
    g = {r["case"]: r for r in R["g_press"]["rows"]}
    h = R["h_turn"]
    cap = {r["commanded_deg"]: abs(r["reachable_deg"]) for r in h["cap_turn"]}
    i, rel, drv = R["i_base"]["rows"], R["i_base_relocate"]["rows"], R["i_base_drive"]["rows"][0]
    mh, mr = R["m_base_hold"], R["m_base_hold_relocate"]
    q, sw, tu, fx, tools = R["q_arc_follow"], R["r_planar_swirl"], R["s_tool_use"], R["scene"]["fixtures"], R["scene"]["tools"]
    dm, dt_, dk, dw = q["door"]["moves_yaw_following"], q["door"]["turn_about_hinge"], q["door"]["moves_orientation_kept"], q["drawer"]
    sa, sp, pip, spa = q["sash"]["fingers_up"], q["sash"]["palm_down"], tu["pipette"], tu["spatula"]
    slip_mm = lambda *rs: max(r[leg]["slip_in_hand"]["mm"] for r in rs for leg in ("open", "close"))
    peak_n = lambda *rs: max([r[leg]["peak_hand_force_n"] for r in rs for leg in ("open", "close")] + [r["past_closed"]["peak_hand_force_n"] for r in rs])
    bar_x = fx["drawer"]["front_xy"][0] - fx["handle"]["standoff"] - fx["handle"]["bar_diameter"] / 2
    fast, slow = max(sw["rows"], key=lambda r: r["turns_per_s"]), min(sw["rows"], key=lambda r: r["turns_per_s"])
    lt, o, pt = R["l_tuck"], R["o_two_hand_grip"], R["p_tip_load"]
    crate = R["scene"]["crate"]
    speeds = sorted({r["top_speed_m_s"] for r in R["n_contact_speed"]["rows"]}, reverse=True)
    first = {(r["hand"], r["top_speed_m_s"]): r["first_reading_over_level_n"] for r in R["n_contact_speed"]["rows"]}
    table = [(v, first[("palm down", v)], first[("palm sideways", v)]) for v in speeds]
    under = [v for v, a_, b_ in table if max(a_, b_) < 2 * S.CONTACT_STOP_N]
    later = [r["force_1s_later_n"] for r in R["n_contact_speed"]["rows"]]
    worst = min(pt["rows"], key=lambda r: r["model_margin_with_bottle_m"])
    given = R["g_press"]["orientation_given"][1]
    side, fwd, turn = o["carry_sideways_0.05"], o["carry_forward_0.20"], o["carry_by_waist_turn"]
    j = R["j_contact_stop"]
    tk = R["rest"]["hands"]["left"]
    return {
        "bench_gap_m": gap,
        "tucked_grasp_xyz_m": (round(tk[0], 3), round(tk[1], 3), round(tk[2], 3)),
        "rest_balance_margin_m": round(R["rest"]["balance_margin_m"], 3),
        "rest_tilt_deg": round(R["rest"]["tilt_deg"], 2),
        "move_worst_pos_mm": max(r["pos_err_mm"] for r in every),
        "move_worst_rot_deg": max(r["rot_err_deg"] for r in every),
        "move_worst_after_1s_mm": max(r["pos_err_after_1s_mm"] for r in every),
        "move_worst_tilt_deg": max(r["tilt_max_deg"] for r in every),
        "move_rows_reached": (len(ok), len(rows)),
        "arm_alone_reached_ahead_m": round(gap + arm_ok, 2),
        "arm_alone_refused_ahead_m": round(gap + arm_no, 2),
        "whole_reached_ahead_m": round(gap + whole_ok, 2),
        "reach_heights_m": (heights[0], heights[-1]),
        "clear_palm_down_m": round(j["grasp_point_above_bench_at_contact_mm"] / 1000.0, 3),
        "clear_palm_side_m": round(R["j_contact_stop_palm_sideways"]["grasp_point_above_bench_at_contact_mm"] / 1000.0, 3),
        "contact_stop_force_n": j["est_force_n"],
        "contact_stop_force_1s_later_n": j["force_1s_later_n"],
        "opening_worst_diff_mm": R["c_hand"]["worst_abs_diff_mm"],
        "empty_close_opening_mm": empty,
        "power_grasp_shift_mm": (min(shift), max(shift)),
        "grasp_worst_slip_mm": max(v["carry_0.30"]["slip_since_grasp"]["mm"] for k, v in d.items() if k != "bottle_small_pinch_from_above"),
        "grasp_worst_slip_deg": max(v["carry_0.30"]["slip_since_grasp"]["deg"] for k, v in d.items() if k != "bottle_small_pinch_from_above"),
        "grasps_dropped": sum(1 for v in d.values() if v["dropped"]),
        "pinch_slip_mm": d["bottle_small_pinch_from_above"]["hold_5s"]["slip_since_grasp"]["mm"],
        "other_hand_moved_mm": R["b_other_hand_stays"]["left_moved_mm"],
        "tray_hands_distance_change_mm": R["e_move_both"]["hands_distance_change_mm"],
        "tray_tilt_deg": R["e_move_both"]["carry_0.20"]["tray_tilt_deg"],
        "tray_set_down_err_mm": R["e_move_both"]["set_down"]["xy_err_mm"],
        "posture_worst_height_mm": round(ax("height_m") * 1000.0, 2),
        "posture_worst_lean_deg": round(ax("lean_deg"), 3),
        "posture_worst_turn_deg": round(ax("turn_deg"), 3),
        "keep_hands_moved_mm": max(keep),
        "turn_at_bench_stopped_deg": round(abs(f["turn_at_bench"]["achieved"]), 1),
        "press_spring_n_per_m": R["g_press"]["spring_n_per_m"],
        "press_depth_asked_mm": g["to_depth"]["commanded"]["depth_m"] * 1000.0,
        "press_depth_got_mm": g["to_depth"]["depth_mm"],
        "press_depth_force_n": g["to_depth"]["peak_force_n"],
        "press_depth_spring_n": g["to_depth"]["spring_force_at_deepest_n"],
        "press_force_asked_n": g["to_force"]["commanded"]["force_n"],
        "press_force_got_n": g["to_force"]["peak_force_n"],
        "press_end_stop_asked_n": g["default"]["commanded"].get("force_n", S.PRESS_FORCE_DEFAULT_N),
        "press_end_stop_peak_n": g["default"]["peak_force_n"],
        "press_end_stop_travel_mm": g["default"]["button_pressed_mm"],
        "press_rigid_hold_s": R["g_press"]["hold_on_rigid_face"][0]["commanded"]["hold_s"],
        "press_rigid_asked_n": [r["commanded"]["force_n"] for r in R["g_press"]["hold_on_rigid_face"]],
        "press_rigid_touch_n": [r["touch_force_n"] for r in R["g_press"]["hold_on_rigid_face"]],
        "press_rigid_hold_mean_n": [r["hold_force_n"] for r in R["g_press"]["hold_on_rigid_face"]],
        "press_rigid_hold_peak_n": [r["hold_peak_n"] for r in R["g_press"]["hold_on_rigid_face"]],
        "pour_asked_deg": 90.0,
        "pour_turned_deg": abs(h["pour_tilt"]["out"]["turned_deg"]),
        "pour_slip_mm": h["pour_tilt"]["out"]["slip_since_grasp"]["mm"],
        "cap_turn_allowed_deg": (cap[180.0], cap[-180.0]),
        # base as shipped (BASE_MODE glide), empty and with a bottle held in the carry pose
        "base_worst_mm": max(r["true_pos_err_mm"] for r in i),
        "base_worst_deg": max(abs(r["true_yaw_err_deg"]) for r in i),
        "base_worst_drift_5s_mm": max(r["drift_5s_mm"] for r in i),
        "base_longest_s": round(max(r["seconds"] for r in i), 1),
        "base_worst_tilt_deg": max(r["tilt_max_deg"] for r in i),
        "base_hold_slip_mm": max(r["slip_this_move"]["mm"] for r in mh["rows"]),
        "base_hold_slip_deg": max(r["slip_this_move"]["deg"] for r in mh["rows"]),
        "base_hold_dropped": bool(mh["dropped"]),
        # the two modes that are not shipped: the chassis pose written (relocate), the wheels driven (drive)
        "relocate_worst_mm": max(r["true_pos_err_mm"] for r in rel),
        "relocate_worst_deg": max(abs(r["true_yaw_err_deg"]) for r in rel),
        "relocate_hold_dropped": bool(mr["dropped"]),
        "relocate_hold_moves_before_drop": sum(1 for r in mr["rows"] if r["holding"]),
        "drive_turn_stalled_deg": abs(drv["true_yaw_err_deg"]),
        "drive_pos_err_mm": drv["true_pos_err_mm"],
        # tuck
        "tuck_empty_s": round(lt["empty_over_bench"]["seconds"], 1),
        "tuck_held_s": round(mh["tuck_holding"]["seconds"], 1),
        "carry_point_xyz_m": tuple(round(v, 2) for v in mh["tuck_holding"]["arms"]["right"]["xyz"]),
        "tuck_held_slip_mm": mh["tuck_holding"]["slip_since_grasp"]["mm"],
        "tuck_leaning_lean_deg": round(lt["both_after_whole_reach"]["posture_before"]["lean_deg"], 0),
        "tuck_leaning_status": (lt["both_after_whole_reach"]["status"], lt["both_after_whole_reach"]["reason"]),
        # the contact stop against the speed of the move: (top speed, first reading over the level palm down, palm sideways)
        "contact_first_reading_n": tuple(table),
        "contact_gentle_speed_m_s": max(v for v in under if all(w in under for w in speeds if w <= v)),
        "contact_force_1s_later_n": (min(later), max(later)),
        # two hands on a crate
        "crate": {
            "mass_kg": crate["mass"], "outer_m": tuple(crate["outer"]), "wall_m": crate["wall"], "speed_m_s": o["speed_m_s"],
            "lift_mm": o["lift"]["crate_rose_mm"], "lift_tilt_deg": o["lift"]["crate_tilt_deg"], "lean_deg": round(o["lift"]["posture"]["lean_deg"], 1),
            "forward_asked_mm": fwd["commanded_m"] * 1000.0, "forward_mm": fwd["crate_moved_x_mm"], "forward_tilt_deg": fwd["crate_tilt_deg"], "forward_stop": fwd["reason"],
            "sideways_mm": side["commanded_m"] * 1000.0, "sideways_tilt_deg": side["crate_tilt_deg"], "sideways_refused_mm": 200.0,
            "sideways_hands_distance_mm": round(max(abs(side["hands_distance"][k] - side["hands_distance"]["start"]) for k in ("min", "max")) * 1000.0, 1),
            "turn_half_deg": abs(o["turn_to_start_of_carry"]["commanded"]["turn_deg"]), "turn_tilt_deg": o["turn_to_start_of_carry"]["crate_tilt_deg"],
            "turn_deg": turn["turned_deg"], "turn_carry_mm": turn["crate_moved_mm"], "turn_carry_tilt_deg": turn["crate_tilt_deg"],
            "turn_back_tilt_deg": o["turn_back_to_middle"]["crate_tilt_deg"], "hands_distance_change_mm": o["hands_distance_change_mm"],
            "held_by_both_throughout": bool(o["held_by_both_throughout"]), "set_down_moved_mm": o["set_down"]["moved_since_release_mm"],
        },
        # WOULD_TIP with a load
        "tip_load_kg": pt["bottle_kg"],
        "tip_margin_with_load_m": worst["model_margin_with_bottle_m"],
        "tip_margin_without_load_m": worst["model_margin_without_m"],
        "robot_mass_kg": pt["robot_mass_kg"],
        # round 3: bar handles (door, drawer, sash), a swirl, hand tools - right hand, test fixtures
        "arc_follow": {
            "bar_mm": fx["handle"]["bar_diameter"] * 1000.0, "standoff_mm": fx["handle"]["standoff"] * 1000.0,
            "bar_behind_grasp_mm": round((dw["grasp_point_world"][0] - bar_x) * 1000.0, 1),
            "bar_palm_side_mm": round((fx["drawer"]["front_xy"][1] - dw["grasp_point_world"][1]) * 1000.0, 1),
            "approach_m_s": q["approach_speed_m_s"], "move_m_s": q["move_speed_m_s"],
            "door_bar_from_hinge_m": fx["door"]["handle_from_hinge"], "door_kg": fx["door"]["mass"], "door_friction_nm": fx["door"]["friction_nm"],
            "door_turn_deg": round(dt_["open"]["travel"], 1), "door_turn_s": round(dt_["open"]["sim_s"], 1),
            "door_moves": dm["open"]["n_calls"], "door_step_deg": fx["door"]["range_deg"][1] / dm["open"]["n_calls"],
            "door_moves_deg": round(dm["open"]["travel"], 1), "door_moves_s": round(dm["open"]["sim_s"], 1),
            "door_left_open_deg": round(max(abs(dm["release"]["left_at"]), abs(dt_["release"]["left_at"])), 1),
            "door_fixed_hand_deg": round(dk["open"]["travel"], 0), "door_fixed_hand_stop": dk["open"]["stopped"][1],
            "door_slip_mm": slip_mm(dm, dt_), "door_peak_n": peak_n(dm, dt_),
            "drawer_travel_m": fx["drawer"]["travel"], "drawer_kg": fx["drawer"]["mass"], "drawer_friction_n": fx["drawer"]["friction_n"],
            "drawer_open_mm": round(dw["open"]["travel"] * 1000.0, 1), "drawer_left_open_mm": round(abs(dw["release"]["left_at"]) * 1000.0, 1),
            "drawer_s": round(dw["open"]["sim_s"], 1), "drawer_slip_mm": slip_mm(dw), "drawer_peak_n": peak_n(dw),
            "sash_travel_m": fx["sash"]["travel"], "sash_kg": fx["sash"]["mass"], "sash_friction_n": fx["sash"]["friction_n"],
            "sash_open_mm": round(sa["open"]["travel"] * 1000.0, 1), "sash_left_open_mm": round(abs(sa["release"]["left_at"]) * 1000.0, 1),
            "sash_s": round(sa["open"]["sim_s"], 1), "sash_drift_5s_mm": round(abs(sa["release"]["drift_in_5s"]) * 1000.0, 1),
            "sash_slip_mm": slip_mm(sa), "sash_peak_n": peak_n(sa),
            "sash_palm_down_left_open_mm": round(abs(sp["release"]["left_at"]) * 1000.0, 1),
            "stopped_on_the_way": [k for k, r in (("door_moves", dm), ("door_turn", dt_), ("drawer", dw), ("sash", sa)) if r["open"]["stopped"] or r["close"]["stopped"]],
            **arc_reps(R["t_arc_follow_reps"]),
        },
        "planar_swirl": {
            "bottle_kg": R["scene"]["bottles"]["bottle_typical"]["mass"], "radius_asked_mm": sw["asked"]["radius_m"] * 1000.0, "circles": sw["asked"]["circles"],
            "turns_per_s_asked": sw["asked"]["turns_per_s"], "moves_per_circle": fast["chords"], "turns_per_s": round(fast["turns_per_s"], 2),
            "radius_mm": (fast["bottle_radius_mm"]["min"], fast["bottle_radius_mm"]["max"]), "tilt_deg": max(r["bottle_tilt_max_deg"] for r in sw["rows"]),
            "slip_mm": max(r["slip_since_grasp"]["mm"] for r in sw["rows"]), "slower": (slow["chords"], round(slow["turns_per_s"], 2)),
            "all_reached": all(r["stopped"] is None and r["holding"] is not None for r in sw["rows"]),
        },
        "tool_use": {
            "pipette_kg": tools["pipette"]["mass"], "pipette_length_m": tools["pipette"]["length"], "pipette_pre_value": pip["pre_shape_value"], "pipette_yaw_deg": pip["hand_yaw_deg"],
            "pipette_drawn_in_mm": pip["grasp"]["tool_moved_by_closing"]["mm"], "pipette_turned_deg": pip["grasp"]["tool_moved_by_closing"]["deg"],
            "pipette_tilt_deg": pip["at_target"]["tool_tilt_deg"], "pipette_tip_err_mm": (pip["at_target"]["tip_err_mm"]["xy"], abs(pip["at_target"]["tip_err_mm"]["z"])),
            "pipette_slip_mm": max(pip["at_target"]["slip"]["mm"], pip["put_back"]["slip_before"]["mm"]), "pipette_inside_opening": pip["at_target"]["inside_opening"],
            "pipette_back_err_mm": pip["put_back"]["xy_err_mm"], "pipette_back_tilt_deg": pip["put_back"]["tilt_deg"],
            "pipette_ok": bool(not pip["dropped"] and pip["at_target"]["inside_opening"] and pip["put_back"]["back_in_place"]),
            "beaker_opening_mm": tools["beaker"]["inner_radius"] * 2000.0,
            "spatula_mm": tuple(round(v * 1000.0, 1) for v in (tools["spatula"]["size"][1], tools["spatula"]["size"][0], tools["spatula"]["size"][2])),
            "spatula_kg": tools["spatula"]["mass"], "spatula_picked_up": bool(spa["take_out"]["in_hand"]), "spatula_empty_close_mm": spa["grasp"]["opening_mm"],
            "spatula_ok": bool(not spa["dropped"] and spa["at_target"]["inside_opening"] and spa["put_back"]["back_in_place"] and spa["drag"]["in_hand"]),
        },
        # press with a given orientation
        "press_given_finger_to_axis_deg": given["finger_to_axis_deg"],
        "press_given_depth_mm": given["depth_mm"],
    }


if __name__ == "__main__":
    out = derive(json.load(open(RESULT)))
    print("MEASURED = {")
    for k, v in out.items():
        print(f"    {k!r}: {v!r},")
    print("}")
