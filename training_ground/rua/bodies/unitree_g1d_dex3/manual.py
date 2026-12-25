"""What the model is told about the Unitree G1-D + Dex3-1 body: the robot, the action frame, the hands, the state it reads, every
control with its fields / defaults / limits / stop rules, the outcomes, the contact and balance rules, and what is not there.

Standard library only.  Every number in the text comes from spec.py (URDF numbers, our choices, and spec.MEASURED = what
checks/primitives_check.py measured in the simulator) or from the two-handed contract; numbers() is the one table the templates
are filled from, and rua/tests/test_body_unitree_g1d_dex3.py checks that the templates hold no other number.  Every sentence is
about session.py as it was run by checks/primitives_check.py; what was not built or not verified is said in LIMITS.
"""
from __future__ import annotations

import os
import math

from .._twohand import contract as C
from . import closing as CLOSING
from . import spec as S
from rua.bodies._twohand.armfirst import ARM_FIRST_WORDS, arm_first

__all__ = ["ROBOT", "FRAME", "HANDS", "STATE", "CONTROLS", "OUTCOME", "RULES", "LIMITS", "LITERALS", "numbers", "parts"]

# Tokens with digits that are names or conventions, not robot numbers (the test lets these stand in the templates).
LITERALS = ("G1-D", "Dex3-1", "thumb_0", "m/s2", "deg/s2", "+1", "-1", "+90", "-90", "180", "90", "0", "1", "2", "3", "7")

ROBOT = (
    "The robot is a Unitree G1-D with two Dex3-1 hands: a wheeled chassis ({chassis_len:.3f} m long, {chassis_wid:.3f} m wide), a lifting "
    "column of 2 stages ({stage:.2f} m each), a waist that leans forward and turns (no sideways lean), two arms of 7 joints, and two "
    "hands of 3 fingers (thumb 3 joints, index 2, middle 2). One step = one physics step of {dt_ms:.3f} ms. The arm joints are position "
    "drives of {arm_k:.0f} N m/rad (stiff drives, not gravity compensation) inside the motors' torque limits "
    "({eff_big:.0f} N m, wrist pitch and yaw {eff_wrist:.0f} N m). The robot collides with everything in the scene but not with itself: "
    "its own links pass through each other (a closing empty hand lets the fingers cross; an arm can pass through the torso). What a "
    "hand holds is not one of its links: it does collide with the torso, the chassis and the other arm."
)

FRAME = (
    "Every xyz in actions and in the state is in the ACTION FRAME: origin on the floor under the middle of the chassis, x forward, "
    "y left, z up. It moves and turns with the base; the column and the waist do not move it. A hand's xyz is its GRASP POINT: "
    "{grasp_x:.2f} m in front of the palm link's origin along the fingers, on the hand's centre line. The palm's inner face is "
    "{palm_face:.4f} m from that line, so a cylinder of radius r held against the palm has its axis r + {palm_face:.4f} m from the grasp "
    "point; the straight index and middle fingertips are {tip_x:.4f} m from the palm link's origin. Orientation is yaw_deg, pitch_deg, "
    "roll_deg with R = Rz(yaw) Ry(pitch) Rx(roll), or quat_xyzw; the same convention for both hands: yaw = pitch = roll = 0 is palm "
    "down, fingers forward. Palm facing the robot's middle with the fingers forward (a side grasp of a standing bottle) is roll +90 for "
    "the right hand and roll -90 for the left; palm up is roll 180; fingers pointing down is pitch 90. Leaving the orientation out of "
    "a move keeps the hand's present orientation. An open hand needs room under it: palm down, the thumb tip is the lowest point and "
    "touches a flat surface when the grasp point is {clear_down:.3f} m above it; with the palm facing sideways the hand's lower edge "
    "touches at {clear_side:.3f} m (both measured). After a walk both hands are open in front of the chest, normally with the grasp points "
    "at x {ready_x:.2f}, y +-{ready_y:.2f}, z {ready_z:.2f} m (the state shows where they are). Tucked, they hang beside the chassis front, grasp points "
    "at x {tuck_x:.3f}, y +-{tuck_y:.3f}, z {tuck_z:.3f} m with the column down. A straight path from there to a point over a bench "
    "crosses the bench's front edge and is stopped by contact: raise the hand first (straight up beside the chassis to about bench "
    "height + {raise_above:.2f} m, hand levelled), then go forward. "
    "Each hand's grip_xyz (state and outcome) is where that hand holds: in the shapes whose thumb opposes the fingers (pinch, power, and "
    "after fingers) the point midway between the thumb pad and the pad of the opposing finger that touches something (the index and "
    "middle pads' midpoint when both or neither do), from the finger joints as they are now; in open, point and hook it is the grasp "
    "point. move and turn place the grasp point (xyz), not grip_xyz; the scene's rules that ask where a hand holds read grip_xyz."
)

HANDS = (
    "Hand shapes (hand control): {shapes}. For power and pinch, value +1 is fully open, value -1 closes every finger until it "
    "stops, and a value in between asks for the opening (value + 1) / 2 x the shape's largest opening, where the opening is the "
    "distance from the thumb pad to the point midway between the index and middle pads; the largest openings are power "
    "{ap_power:.4f} m and pinch {ap_pinch:.4f} m, and measured openings were within {open_diff_mm:.1f} mm of the commanded ones. "
    "Closing with nothing in the hand runs to the end of the shape (measured openings {empty_power_mm:.1f} mm power, "
    "{empty_pinch_mm:.1f} mm pinch). After a close that stopped on an object every joint of a stopped finger keeps pushing with its target "
    "{grip_lead:.3f} rad past where it stopped ({grip_nm:.1f} N m a joint at the hand's {finger_k:.0f} N m/rad; thumb_0 keeps its angle). Holding is physical "
    "only: friction between the fingers, the palm and the object; nothing is attached and nothing helps. The state's 'holding' names "
    "an object when the thumb and at least one more finger each press on it with more than {hold_n:.1f} N and nothing else carries "
    "it (less than {support_n:.1f} N from anything that is not this robot's hands or forearms); an object resting on open palms is "
    "carried but reads holding = null. The pinch closes along the hand's own x axis (fingers from the front, thumb from the back): the "
    "pads meet {pinch_back_mm:.0f} mm behind the grasp point and {pinch_below_mm:.0f} mm below it (palm down), so a thin wall or rim is gripped from above "
    "with the hand turned across it. The index and middle fingers stand {fz_mm:.1f} mm either side of the hand's centre line and the "
    "thumb closes on that line, between them (pinch and power alike): a thing narrower than the space between the two fingers that the "
    "thumb pushes there meets neither finger. thumb_0 (fingers control) swings the thumb across the hand, + towards the middle "
    "finger; at thumb_0 {t0i:.1f} rad with the rest of the pinch closed the thumb pad faces the index alone (robot model). In a power grasp the object settles towards the wrist: bottles ended {shift_lo_mm:.0f} to "
    "{shift_hi_mm:.0f} mm behind the grasp point's place when set down (measured). Finger joints (fingers control, rad): {finger_limits}."
)

STATE = (
    "State (obs): hands.left / hands.right = {{xyz, quat_xyzw, grip_xyz (where the hand holds, see above), shape (the last hand shape, 'custom' after fingers / press), opening_m, "
    "finger_q {{joint: rad}}, finger_contact {{thumb, index, middle: true when more than {touch_n:.1f} N on that finger}}, holding}}; "
    "posture = {{height_m (sum of the two column stages), lean_deg (waist forward), turn_deg (waist, + = to the left)}}; base = "
    "{{pose_world {{xyz, yaw_deg}}, braked, arms_clear, station, stations, u_m, v_m, yaw_deg (on the present station's line), "
    "tucked_hands {{left, right: xyz, quat_xyzw}} = where the grasp points are with the arms tucked in the present posture}}; joints "
    "= {{names, q, qd}} (casters left out); balance = {{margin_m, tilt_deg}}; remaining_steps (primitives left, null when the "
    "episode has no cap)."
)

CONTROLS = """Controls (one action = one primitive; an action that breaks the contract is rejected before anything moves):
- move {{hand, xyz, yaw_deg + pitch_deg + roll_deg | quat_xyzw, use 'whole' (default) | 'arm', max_steps (default {mdef}, at most {mmax}), speed_m_s ({sp0:.2f} .. {sp1:.2f}, optional), push_n ({pu0:.0f} .. {pu1:.0f}, optional)}}: the grasp point goes to xyz along a straight line while the hand turns evenly to the orientation. 'arm' moves that arm's 7 joints only; 'whole' adds the two column stages, the waist lean and the waist turn (the column is the dearest to move, then the turn, then the lean); the lean is moved only when the goal has no joint solution with the lean as it is (arm, column and turn first). The waist leans the torso and the head forward over what is in front of the robot. In a 'whole' move the other hand goes along with the torso unless it grips something: then it is kept where it is in the world by its own arm (measured: it moved {other_mm:.1f} mm). Before anything moves the pose is solved on the robot model; no joint solution within {ikp_mm:.0f} mm / {ikr:.0f} deg -> refused IK_UNREACHABLE with the model's nearest distance. Then the whole straight path is solved at points {plan_mm:.0f} mm / {plan_deg:.0f} deg apart; when the straight path has no joint solution all the way, the arm swings to the solved pose in joint space instead (outcome path 'joint', at most {jrate:.1f} rad/s a joint) and the hand does not follow a line. The path runs at up to {fv:.2f} m/s and {fw:.0f} deg/s with empty hands, {hv:.2f} m/s and {hw:.0f} deg/s when the moving hand grips something, never faster than the joints allow (each column stage {col_v:.2f} m/s, so the height changes by at most {col_v2:.2f} m/s; arm joints {arm_rate:.1f} rad/s; waist {waist_rate:.1f} rad/s), with {acc_s:.1f} s of speeding up and of slowing down. speed_m_s lowers the grasp point's top speed on a straight path for this one move (it never raises the speeds above, and a joint-space swing keeps its own rate); a slow move is how to meet something gently (see the contact rule). Ends: reached (within {pos_mm:.0f} mm and {rot:.0f} deg for {settle} steps; measured {m_pos:.2f} mm / {m_rot:.2f} deg at worst, {m_1s:.2f} mm one second later); stopped step_cap (max_steps used: the message says how many steps the path takes; call again to go on), no_progress (the error did not shrink by {np_mm:.0f} mm in {np_steps} steps), joint_limit (the same with a joint within {jend:.2f} rad of its end), contact. Reach (measured with the chassis front {gap:.2f} m from a bench): the arm alone reaches {arm_ok:.2f} m ahead of the chassis front and not {arm_no:.2f} m; with 'whole' the hand reached {whole_ok:.2f} m ahead of the chassis front at heights {h_lo:.2f} to {h_hi:.2f} m.
- move_both {{left: {{xyz, orientation}}, right: {{xyz, orientation}}, max_steps, speed_m_s}}: both grasp points go to their poses on straight lines at the same path fraction, so they arrive together and the distance between the hands follows the two lines (measured change over a lift, a sideways carry and a set-down of a tray on both palms: {both_mm:.1f} mm). Uses both arms, the column and the waist. Same refusals, speeds and stops as move; the outcome adds hands_distance_m {{start, end, min, max, goal}}. Measured with a {crate_kg:.0f} kg crate ({crate_dims} m, walls {crate_wall_mm:.0f} mm) gripped by a pinch of each hand on its two end walls (palms down, hands turned in, thumbs outside), every move at speed_m_s {crate_speed:.2f}: both hands read holding; lifted {crate_lift_mm:.0f} mm with the crate {crate_tilt:.1f} deg from level; carried forward {crate_fwd_mm:.0f} mm of an asked {crate_fwd_ask_mm:.0f} mm, crate {crate_fwd_tilt:.1f} deg from level, and set down from there; sideways {crate_side_mm:.0f} mm was reached ({crate_side_tilt:.1f} deg, the distance between the hands wandering {crate_side_dd_mm:.1f} mm on the way) and {crate_side_no_mm:.0f} mm has no joint solution with the hands turned in; the distance between the hands changed by {crate_dd_mm:.1f} mm over the lift, the carry by a waist turn (see posture) and the set-down.
- hand {{hand, shape, value (default +1)}}: sets a hand shape (see hand shapes). At most {hand_steps} steps, finger joint targets move at up to {finger_rate:.1f} rad/s. Ends: reached (opening within {open_tol_mm:.0f} mm of the commanded one), or for value -1: stopped contact when at least one finger stopped on something (fingers_stopped says which), reached when the shape closed to its end without meeting anything; stopped contact / no_progress when a commanded opening was not reached. Outcome: commanded_opening_m, measured_opening_m, fingers_stopped, fingers_short, finger_force_n, holding.
- fingers {{hand, q {{joint: rad}}}}: the named finger joints go to these angles (inside their limits); shape becomes 'custom'. Ends as hand: reached, or stopped contact / no_progress with fingers_short naming the fingers more than {lag:.2f} rad from their targets.
- posture {{height_m ({h0:.2f} .. {h1:.2f}), lean_deg ({l0:.1f} .. {l1:.1f}), turn_deg ({t0:.1f} .. {t1:.1f}), keep_hands (default false)}}: axes left out keep their value. The height is split evenly over the two stages, each moving at {col_v:.2f} m/s (so {col_v2:.2f} m/s of height); lean changes at {lean_rate:.0f} deg/s, turn at {turn_rate:.0f} deg/s. keep_hands false: the hands go with the torso, and what they hold tilts with it: by the change of lean, and in a turn too, because the waist's turn axis leans with the torso (a turn of t at lean l tilts it by about 2 asin(sin(t / 2) sin(l)); measured with the crate above held by both hands at lean {crate_lean:.1f} deg: {crate_turn_tilt:.1f} deg from level after a {crate_turn_half:.1f} deg turn, carried {crate_turn_mm:.0f} mm by a {crate_turn_deg:.0f} deg turn, both hands holding, {crate_back_tilt:.1f} deg from level again back in the middle). keep_hands true: both grasp points stay where they are in the world while the torso moves under them (measured: they moved {keep_mm:.1f} mm at most); refused IK_UNREACHABLE when the arms cannot keep them there all the way; stopped no_progress when a hand has been dragged {drag_mm:.0f} mm. Ends: reached (within {ph_mm:.0f} mm and {pa:.1f} deg; measured {m_h_mm:.1f} mm, lean {m_lean:.2f} deg, turn {m_turn:.2f} deg), stopped contact (tucked arms swing with the waist: standing {gap:.2f} m from a bench, a waist turn was stopped at {turn_bench:.0f} deg by a hand meeting the bench front), step_cap.
- tuck {{hand 'both' (default) | 'left' | 'right'}}: the arm goes to the carry pose that base asks for (one arm after the other for 'both'); the finger targets are not touched, so what a hand grips stays gripped. A hand that grips nothing goes to the tucked pose of reset (state base.tucked_hands): the grasp point first rises {tuck_lift:.2f} m straight up, clear of what is under it (half of that when the arm cannot), goes back at that height to the point above the tucked place while the hand levels, and comes straight down beside the chassis front (measured from over a bench: {tuck_empty_s:.1f} s). A hand that grips something keeps its orientation, so what it holds stays as upright as it is (level the hand with a move first): the grasp point rises {tuck_lift:.2f} m and then goes on a straight line to a carry point beside the chassis front, x {carry_xs} m (the first that works), y +-{carry_y:.2f} m, at the height it has after the rise kept inside {cz0:.2f} .. {cz1:.2f} m plus the column height (when none works there: at {carry_zs} m plus the column height); a point works when the model reaches it on a straight line with every arm link inside the chassis outline + {clear_mm:.0f} mm (only the arm is checked against the outline, not the held object, which can stick out of it) (measured with a held bottle: carried at {carry_pt} m, {tuck_held_s:.1f} s, the bottle slipped {tuck_slip_mm:.2f} mm in the hand). Needs the torso upright: with the torso leaning there may be no such path, the arm then swings in joint space and can meet what is under it (measured after a whole-body reach over a bench, lean {tuck_lean:.0f} deg: stopped by contact); posture lean 0, turn 0 first. Refused HAND_NOT_FREE when both hands grip the same object; IK_UNREACHABLE when a gripping hand has no carry point with the orientation it has. Ends: reached (an arm already there takes 0 steps); stopped contact, step_cap, no_progress as a move. Outcome: arms {{left, right: pose, legs, xyz}}, arms_clear, arms_out_mm, arms_out_at. Out of the carry pose: first straight forward with a move that uses 'arm' (a 'whole' move may lean the torso into what the hand holds).
- base {{station, u_m, v_m ({v0:.2f} .. {v1:.2f}, default {vdef:.2f}), yaw_deg (default 0)}}: brings the chassis to u_m along the station's line with its front v_m from the line, turned yaw_deg from the station's facing direction, and holds it there. The base is CARRIED, as in Unitree's own simulation of this robot: it hovers {hover_mm:.0f} mm above the floor (the wheels do not touch it), it is held level and at its place, it does not tip, and the arms cannot push it away (what the arms press on pushes back on the arms only). It is not driven by its wheels. The way: as a two-wheeled base, it turns on the spot and drives straight - straight back from the station's line, along the line, straight in - at most {bv:.2f} m/s and {bw:.0f} deg/s, speeding up at {ba:.2f} m/s2 and slowing down at {bd:.1f} m/s2 (the real G1-D's values); nothing on the way is looked for; the contact rule holds on the way (any link of the robot that meets something stops the base where it is: stopped contact, the message names the link and the object), and when it gets no nearer for {stall_s:.0f} s the move ends with no_progress. Measured: {base_mm:.1f} mm / {base_deg:.2f} deg from the goal at worst, {base_s:.0f} s at most for a move, chassis tilt {base_tilt:.2f} deg at most, {drift_mm:.1f} mm of drift in the {drift_s:.0f} s after; with a bottle held in the carry pose over 1 m and back and a 90 deg turn it stayed held and slipped {bh_mm:.2f} mm / {bh_deg:.2f} deg at most in a move. Refused UNKNOWN_STATION; OUT_OF_RANGE when u_m is off the station's line; ARMS_NOT_CLEAR unless every arm link origin from the elbow down and every fingertip is within the chassis outline + {clear_mm:.0f} mm (tuck does that; the message names the point that is out). Ends: reached (within {btol_mm:.0f} mm and {btol_deg:.1f} deg); stopped contact, no_progress, step_cap ({drive_s:.0f} s).
- press {{hand, xyz, axis, depth_m (default {pdd:.3f}, at most {pdm:.2f}), force_n ({pf0:.1f} .. {pf1:.0f}, default {pfd:.0f}), standoff_m ({ps0:.3f} .. {ps1:.2f}, default {psd:.2f}), hold_s (at most {phold:.0f}), finger 'index' (default) | 'middle', orientation (optional: yaw_deg + pitch_deg + roll_deg | quat_xyzw)}}: the hand takes the point shape (that finger straight), the fingertip goes to standoff_m before xyz along axis, then pushes along axis at {pspeed_mm:.0f} mm/s ({pnear_mm:.1f} mm/s from {pnm:.0f} mm before xyz until it touches, so give xyz on the face; {pslow_mm:.0f} mm/s once it touches) until depth_m past the first touch (first touch = more than {ptouch:.1f} N on the finger) or until the force on the finger along the axis reaches force_n, holds hold_s, and returns to the standoff point. The hold: after a stop on depth the pose the stroke ended in is held; after a stop on force (or a stall) the finger keeps pushing with force_n - the joint targets are set back to the measured joints and follow them, and the push is made by joint efforts: force_n along axis plus {phg:g} times what the measured tip force lacks or exceeds, and the force asked of that law moves by {phi:g} of the same difference every physics step (a constant offset is taken out within the hold). Without an orientation the finger is laid along axis (the hand may be turned about the finger; the least turning that the arm can reach is used). With one, the hand takes exactly that orientation and the tip still travels along axis, however the finger lies to it (outcome finger_to_axis_deg; measured with the finger {pg_deg:.0f} deg from the axis: asked {pd_ask_mm:.0f} mm -> {pg_mm:.1f} mm). Uses that arm, the column and the waist. Refused HAND_NOT_FREE when the hand grips something, IK_UNREACHABLE when the standoff pose has no joint solution. Ends: contact (stop 'depth' or 'force'), no_contact (nothing met within standoff + depth + {pextra_mm:.0f} mm), stopped no_progress (the tip stalled), stopped contact (the other arm or another link of the body met something: contact rule). Outcome: travel_m, depth_m, peak_force_n (the largest tip force of the stroke and the hold), touch_force_n (the tip force that ended the stroke), hold_force_n / hold_peak_n / hold_end_n (the tip force through the hold: its mean, its largest value, its last), hold_tip_moved_mm, stop, retracted, orientation ('given' | 'chosen'), finger_to_axis_deg, touched {{link, object, at}} (what the pressing arm pushed on at the end of the stroke: its link, the object's name, the contact point in the action frame; null when it met nothing). Measured on a spring button of {btn_k:.0f} N/m: asked {pd_ask_mm:.0f} mm -> {pd_got_mm:.1f} mm with {pd_f:.2f} N on the finger against {pd_spring:.2f} N of spring; asked {pfa:.0f} N -> stopped at {pfg:.2f} N; against a hard stop the force overshoots (the button's end stop at {pe_mm:.0f} mm, asked {pe_ask:.0f} N: peak {pe_peak:.1f} N). Measured on the rigid bench top, held {prh_s:.0f} s (asked {prh_ask} N): the stroke ended at {prh_touch} N, the held force was {prh_mean} N on average and {prh_peak} N at most.
- turn {{hand, axis, angle_deg (+ = right-handed about axis), center (default the grasp point), speed_deg_s ({ts0:.0f} .. {ts1:.0f}, default {tsd:.0f}), max_steps (default {tdef}, at most {tmax}), push_n (optional), regrip (true / false, default false)}}: the hand's pose is turned about the axis through center at speed_deg_s, by that arm's 7 joints only. The whole turn is solved on the model first: when the joints do not allow all of it, the turn is refused IK_UNREACHABLE and the message and reachable_deg say how much they allow from this pose. Ends: reached; stopped joint_limit / no_progress when the hand falls {tlag:.0f} deg behind or the grasp point is {tarc_mm:.0f} mm off the arc; contact; step_cap. Outcome: turned_deg. Measured: a held bottle tilted {pour_got:.1f} deg for a commanded {pour_ask:.0f} and back, slipping {pour_slip:.2f} mm in the hand; with the fingers pointing down the wrist allowed {cap_a:.0f} deg one way and {cap_b:.0f} deg the other about the vertical, so a cap takes several strokes with a re-grip in between. regrip true (angle_deg up to {trg:.0f}): for what the hand grips; where the arm's reach ends the hand opens, swings back about the same axis, grips again and goes on, until the asked angle is done (at most {rgn} grips); refused NOT_GRIPPING when the hand grips nothing; stopped grip_lost when closing again finds something else or nothing; outcome grips = how many.
- actuate {{hand, tool, action}}: the hand's thumb pushes on what it touches and comes back - thumb_1 and thumb_2 go {th_rad:.3f} rad further closed and back over {act_steps} steps ({act_s:.1f} s) - while the index and middle fingers keep their targets and the arm holds still; what that does to the tool (draw or release) is the scene's tool rule, the tool's mechanism itself is symbolic. Outcome thumb_stroke {{thumb_peak_n, gripped_before, gripped_after}}. With the thumb opposing the fingers the stroke presses the thumb harder on what the hand grips; a hand that grips nothing moves the thumb on nothing. Refused NO_TOOL_PLAN when the scene has no tool rule for this step (nothing moves).
- hold {{steps (at most {hmax})}}: everything keeps its targets for that many steps. Ends: reached.
- done: holds {done_s:.1f} s and ends the episode (status done); every later action is refused EPISODE_CAP."""

OUTCOME = (
    "Every outcome: {{control, status, reason?, steps, sim_s, pos_err_mm?, rot_err_deg?, hands {{left, right: xyz, quat_xyzw, "
    "grip_xyz, opening_m}}, contact {{left, right}}, est_force_n {{left, right}}, message}} plus the control's own fields. status is reached | "
    "stopped | refused | contact | no_contact | done; reason is one of step_cap, no_progress, contact, joint_limit, goal_inside, in_the_way for a "
    "stop, and the refusal's code for a refusal (nothing moved). est_force_n is the outside contact force on that arm from the elbow "
    "to the fingertips in N: the grip on what the hand grips is left out and what presses on the gripped object from elsewhere is "
    "put in; contact is true above {flag_n:.0f} N. Moves also give path ('straight' | 'joint'), tilt_max_deg, balance_margin_min_m, "
    "contact_peak_n (per arm), contact_peak_body_n (the largest change on any other link) and, after a contact stop, contact_by ('left' | "
    "'right': that arm; 'body': another link), contact_on (the link with the largest force, or 'held <object>'), contact_with (what it "
    "met: the object's name, or the last parts of its path when it has none), contact_at (the contact point, action frame), "
    "contact_force_n (the reading that stopped it), contact_value (its change since the motion began) and touching (named objects the arm touches)."
)

RULES = (
    "Contact rule (move, move_both, posture, turn, tuck, base and press): the motion stops with reason contact at the first "
    "physics step in which a watched contact force is more than {stop_n:.0f} N away from what it was when the motion began and "
    "larger than it was (a force that only falls, a hand leaving a surface, a link coming off what it leaned on, does not stop). "
    "Watched in every one of these motions, whichever hand acts: each arm (the outside force from the elbow to the fingertips, what "
    "the hand grips counted as part of the arm) and every other link of the robot one by one (chassis, wheels, column, torso, head, "
    "shoulders, upper arms) against anything that is not the robot and not what a hand grips. So a tucked arm or a shoulder that "
    "comes down on the bench while the other hand reaches stops the reach; the message says which link met what "
    "(contact_by, contact_on, contact_with, contact_at). Only the pressing arm in the stroke of a press and on its way back is left "
    "to the press's own force rule. {around}"
    "{stop_n:.0f} N is our level: half of the {wrist_n:.0f} N that the wrist's {eff_wrist:.0f} N m "
    "motors can hold at the grasp point ({wrist_arm:.4f} m from the wrist pitch axis). The joints then keep the angles the stop found "
    "them at. The first reading over the level is the impact itself and grows with the speed; measured with an open hand lowered onto "
    "a bench by a 'whole' move, palm down (thumb tip first) / palm sideways (the palm's edge first): {c_table}. To meet something "
    "gently, approach it with a slow move: at speed_m_s {gentle:.2f} and below the first reading stayed under {twice:.0f} N, twice the "
    "level. About the level itself stays on the hand after the stop ({c_after_lo:.0f} to {c_after_hi:.0f} N one second later): move "
    "away before going on (a motion that takes the link off what it met is not stopped by that contact again). A link (or an arm) that already presses on something with more than {stop_n:.0f} N when a motion begins is stopped only when the SIZE of that force grows by more than {stop_n:.0f} N, so a motion that takes it off can run. "
    "push_n (move, move_both, turn; {pu0:.0f} .. {pu1:.0f} N): how hard the acting arm may press during this motion. Left out: any new contact of "
    "{stop_n:.0f} N ends the motion. Given: the arm keeps pressing with up to about push_n; when a thing gives slowly the path waits for it, and the "
    "motion ends with reason contact only when the thing has not given for {pw_s:g} s (it is at its stop, or fixed); the outcome's push_waited_s is the "
    "time waited. All other links of the body keep the {stop_n:.0f} N rule. It is meant for a wanted contact: a door's handle or leaf, a sash, a valve, "
    "a lever. "
    "Setting a gripped object down counts: the force of the surface on the object is outside force. "
    "No balance rule: the base is carried (see base), so it cannot tip and no motion stops with reason balance. The state's balance "
    "still gives the centre of mass's distance from the edge of the area spanned by the six wheels and the chassis tilt, as "
    "information (at rest: {rest_mm:.0f} mm, {rest_tilt:.2f} deg)."
)

WORK = (
    "Handles, swirling and hand tools: what worked on test fixtures, right hand, one run each (the handles also repeated, see below). "
    "Bar handle ({bar_mm:.0f} mm thick, {standoff_mm:.0f} mm off its panel): the wide-open pinch does not fit behind the bar, so set hand "
    "pinch to value {h_pre:.1f} first, bring the hand along its palm's normal at speed_m_s {h_appr:.2f} to where the bar's axis is "
    "{bar_dx:.0f} mm behind the grasp point and {bar_dz:.0f} mm on the palm's side of it, then hand pinch value -1. A vertical bar is "
    "taken from its side with roll_deg +90 (right hand), a horizontal bar with pitch_deg -90 (fingers up, palm towards the panel, the "
    "thumb under the bar and the two fingers on it). The bar keeps some play in the pinch (it shifted up to {h_slip:.0f} mm in the "
    "hand), holding can read null while the panel still follows the hand, and the end of a hinge's or a slide's travel gives no contact "
    "stop (only what touches the arm or the gripped thing from outside does). So follow the panel's own path, aim the last move a "
    "little past the end of the travel, then open the hand and move it back along the palm's normal (that move can end with a contact "
    "stop when a finger brushes the bar). "
    "Door on a vertical hinge (bar {door_r:.3f} m from the hinge, {door_kg:.1f} kg): one turn about the hinge axis (center on the hinge "
    "line at the hand's height, axis [0, 0, 1]) opened it {door_turn:.1f} deg in {door_turn_s:.1f} s and the opposite turn closed it; "
    "{door_n} moves of {door_step:.0f} deg along the arc at speed_m_s {h_move:.2f}, yaw_deg following the door's angle, did the same in "
    "{door_moves_s:.1f} s. Keeping the hand's orientation fixed along the arc lost the handle at {door_fixed:.0f} deg (stopped, reason "
    "{door_fixed_stop}). Drawer ({drawer_m:.2f} m travel, {drawer_kg:.0f} kg): one straight move pulled it out {drawer_open:.0f} mm in "
    "{drawer_s:.1f} s, one pushed it back to {drawer_left:.0f} mm. Sash (a {sash_kg:.0f} kg panel sliding {sash_m:.2f} m up, held "
    "where it is left by its own friction): with the fingers-up grip one straight move up raised it {sash_open:.0f} mm in {sash_s:.1f} s, "
    "one move down closed it to {sash_left:.0f} mm; with a palm-down pinch from above the bar slid between the pads on the way down and "
    "the sash stayed {sash_pd_left:.1f} mm open. The largest hand force on a handle was {h_peak:.0f} N; no balance stop. Repeated "
    "{arc_reps} times each (the door both ways, the drawer, the sash with the fingers up), every opening and every closing ended with the "
    "panel at its end. {arc_again_n} of these {arc_ops} operations (closing the drawer) first ended with a contact stop - {arc_again_force:.0f} N "
    "on the middle finger against the drawer - with the drawer not yet shut, and the same move given again shut it. All of this "
    "needs the robot at a place from which the whole path can be reached: IK_UNREACHABLE, or a turn's reachable_deg, tells when it is not. "
    "Swirling: a bottle ({sw_kg:.2f} kg) held upright by a power grasp from the side goes round a horizontal circle as {sw_n} straight "
    "'arm' moves a circle. Every move starts and ends at rest, so the rate was {sw_rate:.2f} turns a second at a {sw_r:.0f} mm radius "
    "(the bottle's centre {sw_rmin:.1f} to {sw_rmax:.1f} mm from the circle's centre, tilt up to {sw_tilt:.1f} deg, slip in the hand "
    "{sw_slip:.1f} mm); {sw_n_slow} moves a circle gave {sw_rate_slow:.2f}. A faster swirl is not in this version. "
    "Hand tools: a pipette ({pip_kg:.3f} kg, {pip_len:.3f} m long) hanging in a fork stand was taken by a pinch on its handle (roll_deg "
    "+90, yaw_deg {pip_yaw:.0f}, pinch value {pip_pre:.2f} before closing). Closing draws the handle {pip_in:.0f} mm towards the palm "
    "and turns it {pip_turn:.0f} deg (the thumb's tip goes behind it); after that it is held: it hung {pip_tilt:.1f} deg off the "
    "vertical and shifted {pip_slip:.1f} mm in the hand over the whole use. The tip is therefore not where the grasp point suggests: "
    "in the check its place was read from the tool's pose and the hand moved by the difference, which put the tip {pip_err:.2f} mm from "
    "a point inside a beaker's opening ({bk_open:.1f} mm wide), where it stayed two seconds. Put back on its stand it ended "
    "{pip_back:.1f} mm from where it had hung, upright; open the hand to value +1 before moving it away. A flat spatula ({spa_w:.0f} mm "
    "wide, {spa_t:.1f} mm thick) standing in a holder was NOT picked up: the pinch closed without holding it. No way to take a "
    "thin flat tool with this hand was found in this version."
)

LIMITS = (
    "Not in this version: driving by the wheels and tipping over (the base is carried, see base); moving the base with something in both hands (tuck refuses, "
    "base refuses); a two-hand carry further than the arms allow from one place (see move_both); a tool mechanism moved by the hand (actuate's thumb stroke is real, the tool's draw / release is the scene's symbolic rule); a sideways lean (side_deg is rejected); self-collision; obstacle "
    "avoidance (paths are straight lines or joint-space swings, and only contact stops them); a turn through more than the wrist "
    "allows in one stroke; re-gripping an object inside one hand; a graded squeeze. Not verified: the pinch and hook shapes on "
    "anything but the smallest bottle (pinch, from above); press with the middle finger; objects other than rigid cylinders, a "
    "tray, a crate, a spring button, the bar handles and the pipette of the paragraph before; tuck and base with anything but a bottle in one hand; heights below {h_lo:.2f} m over a bench with an open hand (the hand touches the bench)."
)


def _finger_limits() -> str:
    out = []
    for side in ("left", "right"):
        out.append(side + " " + ", ".join(f"{n.replace(side + '_hand_', '').replace('_joint', '')} {lo:.3f}..{hi:.3f}"
                                         for n, (lo, hi) in S.FINGER_LIMITS_RAD[side].items()))
    return "; ".join(out)


def ready_hands() -> dict:
    """Where the hands wait after a walk (rua/host2/bodies.py: G1D.READY_*, the first choice; a thing in the way or in the hand lowers or raises them)."""
    from rua.host2.bodies import G1D

    (x, y), z = G1D.READY_XY_M[0], G1D.READY_Z_M[0]
    return {"ready_x": x, "ready_y": y, "ready_z": z}


def numbers() -> dict:
    """Every number the templates state, by placeholder name.  Left: where it comes from."""
    M, P = S.MEASURED, S.SPEC.posture
    A, W, T = M["arc_follow"], M["planar_swirl"], M["tool_use"]
    from rua.bodies._twohand.around import on

    return dict(
        around=AROUND[bool(on())].rstrip() + short_words() + " ",
        # ROBOT
        chassis_len=2 * S.CHASSIS_HALF_LENGTH_M, chassis_wid=2 * S.CHASSIS_HALF_WIDTH_M, stage=S.COLUMN_STAGE_M, dt_ms=S.DT * 1000.0,
        arm_k=S.ARM_STIFFNESS, eff_big=S.ARM_EFFORT_NM[0], eff_wrist=S.ARM_EFFORT_NM[-1],
        # FRAME
        grasp_x=S.GRASP_X_M, palm_face=S.PALM_FACE_M, tip_x=S.FINGERTIP_X_M, clear_down=M["clear_palm_down_m"], clear_side=M["clear_palm_side_m"],
        tuck_x=M["tucked_grasp_xyz_m"][0], tuck_y=abs(M["tucked_grasp_xyz_m"][1]), tuck_z=M["tucked_grasp_xyz_m"][2], raise_above=S.RAISE_ABOVE_BENCH_M, **ready_hands(),
        # HANDS
        shapes="; ".join(f"{n} = {s['what']}" for n, s in S.SHAPES.items()),
        ap_power=S.SPEC.shapes["power"]["aperture_max_m"], ap_pinch=S.SPEC.shapes["pinch"]["aperture_max_m"], open_diff_mm=M["opening_worst_diff_mm"],
        empty_power_mm=M["empty_close_opening_mm"]["power"], empty_pinch_mm=M["empty_close_opening_mm"]["pinch"],
        grip_lead=S.GRIP_LEAD_RAD, grip_nm=S.GRIP_LEAD_RAD * S.FINGER_STIFFNESS, finger_k=S.FINGER_STIFFNESS, hold_n=S.HOLD_FINGER_N,
        support_n=S.HOLD_SUPPORT_N, fz_mm=S.FINGER_Z_M * 1000, t0i=S.THUMB0_TO_INDEX_RAD, shift_lo_mm=M["power_grasp_shift_mm"][0], shift_hi_mm=M["power_grasp_shift_mm"][1], finger_limits=_finger_limits(),
        # STATE
        touch_n=S.FINGER_CONTACT_N,
        # CONTROLS: move
        mdef=C.MOVE_STEPS_DEFAULT, mmax=C.MOVE_STEPS_MAX, other_mm=M["other_hand_moved_mm"], ikp_mm=S.IK_CHECK_POS_M * 1000, ikr=S.IK_CHECK_ROT_DEG,
        plan_mm=S.PLAN_STEP_M * 1000, plan_deg=S.PLAN_STEP_DEG, jrate=S.JOINT_PATH_RATE_RADS, fv=S.FREE_V_MS, fw=S.FREE_W_DEGS, hv=S.HELD_V_MS,
        hw=S.HELD_W_DEGS, col_v=S.COLUMN_STAGE_SPEED_MS, col_v2=2 * S.COLUMN_STAGE_SPEED_MS, arm_rate=S.IK_ARM_RATE_RADS, waist_rate=S.IK_WAIST_RATE_RADS,
        acc_s=S.PATH_ACCEL_STEPS * S.DT, pos_mm=S.MOVE_POS_TOL_M * 1000, rot=S.MOVE_ROT_TOL_DEG, settle=S.MOVE_SETTLE_STEPS, m_pos=M["move_worst_pos_mm"],
        m_rot=M["move_worst_rot_deg"], m_1s=M["move_worst_after_1s_mm"], np_mm=S.NO_PROGRESS_M * 1000, np_steps=S.NO_PROGRESS_STEPS, jend=S.JOINT_END_RAD,
        gap=M["bench_gap_m"], arm_ok=M["arm_alone_reached_ahead_m"], arm_no=M["arm_alone_refused_ahead_m"], whole_ok=M["whole_reached_ahead_m"],
        h_lo=M["reach_heights_m"][0], h_hi=M["reach_heights_m"][1],
        sp0=S.MOVE_SPEED_RANGE_M_S[0], sp1=S.MOVE_SPEED_RANGE_M_S[1],
        pinch_back_mm=(S.GRASP_X_M - S.PINCH_POINT_HAND_M[0]) * 1000, pinch_below_mm=-S.PINCH_POINT_HAND_M[2] * 1000,
        # move_both with the crate
        crate_kg=M["crate"]["mass_kg"], crate_dims=" x ".join(f"{v:.2f}" for v in M["crate"]["outer_m"]), crate_wall_mm=M["crate"]["wall_m"] * 1000,
        crate_speed=M["crate"]["speed_m_s"], crate_lift_mm=M["crate"]["lift_mm"], crate_tilt=M["crate"]["lift_tilt_deg"], crate_fwd_mm=M["crate"]["forward_mm"],
        crate_fwd_ask_mm=M["crate"]["forward_asked_mm"], crate_fwd_tilt=M["crate"]["forward_tilt_deg"], crate_side_mm=M["crate"]["sideways_mm"],
        crate_side_tilt=M["crate"]["sideways_tilt_deg"], crate_side_dd_mm=M["crate"]["sideways_hands_distance_mm"], crate_side_no_mm=M["crate"]["sideways_refused_mm"],
        crate_dd_mm=M["crate"]["hands_distance_change_mm"], crate_lean=M["crate"]["lean_deg"], crate_turn_tilt=M["crate"]["turn_tilt_deg"],
        crate_turn_half=M["crate"]["turn_half_deg"], crate_back_tilt=M["crate"]["turn_back_tilt_deg"], crate_turn_mm=M["crate"]["turn_carry_mm"], crate_turn_deg=M["crate"]["turn_deg"],
        # tuck
        tuck_lift=S.TUCK_LIFT_M, tuck_empty_s=M["tuck_empty_s"], carry_xs=", ".join(f"{v:.2f}" for v in S.CARRY_X_TRY_M), carry_y=S.CARRY_Y_M, carry_zs=", ".join(f"{v:.2f}" for v in S.CARRY_Z_TRY_M),
        cz0=S.CARRY_Z_RANGE_M[0], cz1=S.CARRY_Z_RANGE_M[1], th_rad=S.thumb_press_rad(), act_steps=S.ACTUATE_STEPS, act_s=S.ACTUATE_STEPS * S.DT, carry_pt=", ".join(f"{v:.2f}" for v in M["carry_point_xyz_m"]), tuck_held_s=M["tuck_held_s"],
        tuck_slip_mm=M["tuck_held_slip_mm"], tuck_lean=M["tuck_leaning_lean_deg"],
        # move_both, hand, fingers
        both_mm=M["tray_hands_distance_change_mm"], hand_steps=S.HAND_STEPS_MAX, finger_rate=S.FINGER_RATE_RADS, open_tol_mm=S.OPENING_TOL_M * 1000,
        lag=S.FINGER_LAG_RAD,
        # posture
        h0=P["height_m"][0], h1=P["height_m"][1], l0=P["lean_deg"][0], l1=P["lean_deg"][1], t0=P["turn_deg"][0], t1=P["turn_deg"][1],
        lean_rate=S.POSTURE_LEAN_DEGS, turn_rate=S.POSTURE_TURN_DEGS, keep_mm=M["keep_hands_moved_mm"], drag_mm=S.KEEP_HANDS_DRAG_M * 1000,
        ph_mm=S.POSTURE_HEIGHT_TOL_M * 1000, pa=S.POSTURE_ANGLE_TOL_DEG,
        m_h_mm=M["posture_worst_height_mm"], m_lean=M["posture_worst_lean_deg"], m_turn=M["posture_worst_turn_deg"], turn_bench=M["turn_at_bench_stopped_deg"],
        # base
        v0=S.BASE_V_RANGE_M[0], v1=S.BASE_V_RANGE_M[1], vdef=S.BASE_V_DEFAULT_M, hover_mm=S.BASE_HOVER_M * 1000, bv=S.BASE_V_MAX_MS, bw=S.BASE_W_MAX_DEGS,
        ba=S.BASE_LIN_ACC_MS2, bd=S.BASE_LIN_DEC_MS2, stall_s=S.CARRY_STALL_STEPS * S.DT, base_mm=M["base_worst_mm"], base_deg=M["base_worst_deg"], base_s=M["base_longest_s"], base_tilt=M["base_worst_tilt_deg"],
        drift_mm=M["base_worst_drift_5s_mm"], drift_s=S.CHECK_DRIFT_S, bh_mm=M["base_hold_slip_mm"], bh_deg=M["base_hold_slip_deg"],
        btol_mm=S.BASE_POS_TOL_M * 1000, btol_deg=S.BASE_YAW_TOL_DEG, clear_mm=S.ARMS_CLEAR_MARGIN_M * 1000,
        # press
        pdd=C.PRESS_DEPTH_DEFAULT_M, pdm=C.PRESS_DEPTH_MAX_M, pf0=S.PRESS_FORCE_RANGE_N[0], pf1=S.PRESS_FORCE_RANGE_N[1], pfd=S.PRESS_FORCE_DEFAULT_N,
        ps0=C.PRESS_STANDOFF_RANGE_M[0], ps1=C.PRESS_STANDOFF_RANGE_M[1], psd=C.PRESS_STANDOFF_DEFAULT_M, phold=C.PRESS_HOLD_MAX_S,
        pspeed_mm=S.PRESS_STEP_M / S.DT * 1000, pslow_mm=S.PRESS_STEP_M * S.PRESS_TOUCH_SLOWDOWN / S.DT * 1000, pnear_mm=S.PRESS_STEP_M * S.PRESS_NEAR_SLOWDOWN / S.DT * 1000,
        pnm=S.PRESS_NEAR_M * 1000, phg=S.PRESS_HOLD_GAIN, phi=S.PRESS_HOLD_INTEGRAL, prh_s=M["press_rigid_hold_s"], prh_ask=" / ".join(f"{v:g}" for v in M["press_rigid_asked_n"]),
        prh_touch=" / ".join(f"{v:.1f}" for v in M["press_rigid_touch_n"]), prh_mean=" / ".join(f"{v:.1f}" for v in M["press_rigid_hold_mean_n"]),
        prh_peak=" / ".join(f"{v:.1f}" for v in M["press_rigid_hold_peak_n"]), ptouch=S.PRESS_TOUCH_N, pextra_mm=S.PRESS_EXTRA_TRAVEL_M * 1000, btn_k=M["press_spring_n_per_m"],
        pd_ask_mm=M["press_depth_asked_mm"], pd_got_mm=M["press_depth_got_mm"], pd_f=M["press_depth_force_n"], pd_spring=M["press_depth_spring_n"],
        pfa=M["press_force_asked_n"], pfg=M["press_force_got_n"], pe_mm=M["press_end_stop_travel_mm"], pe_ask=M["press_end_stop_asked_n"], pe_peak=M["press_end_stop_peak_n"],
        pg_deg=M["press_given_finger_to_axis_deg"], pg_mm=M["press_given_depth_mm"],
        # turn
        ts0=C.TURN_SPEED_RANGE_DEGS[0], ts1=C.TURN_SPEED_RANGE_DEGS[1], tsd=C.TURN_SPEED_DEFAULT_DEGS, tdef=C.TURN_STEPS_DEFAULT, tmax=C.TURN_STEPS_MAX,
        tlag=S.TURN_LAG_DEG, tarc_mm=S.TURN_ARC_TOL_M * 1000, pour_got=M["pour_turned_deg"], pour_ask=M["pour_asked_deg"], pour_slip=M["pour_slip_mm"],
        cap_a=M["cap_turn_allowed_deg"][0], cap_b=M["cap_turn_allowed_deg"][1], trg=C.TURN_REGRIP_MAX_DEG, rgn=S.REGRIP_GRIPS_MAX,
        pu0=S.PUSH_RANGE_N[0], pu1=S.PUSH_RANGE_N[1], pw_s=round(S.PUSH_WAIT_STEPS * S.DT, 2),
        # hold, done
        hmax=C.HOLD_STEPS_MAX, done_s=S.DONE_HOLD_S,
        # OUTCOME, RULES
        flag_n=S.CONTACT_FLAG_N, stop_n=S.CONTACT_STOP_N, wrist_n=S.ARM_EFFORT_NM[-1] / S.WRIST_TO_GRASP_M, wrist_arm=S.WRIST_TO_GRASP_M,
        c_table="; ".join(f"{v:.2f} m/s {a:.0f} / {b:.0f} N" for v, a, b in M["contact_first_reading_n"]), gentle=M["contact_gentle_speed_m_s"],
        twice=2 * S.CONTACT_STOP_N, c_after_lo=M["contact_force_1s_later_n"][0], c_after_hi=M["contact_force_1s_later_n"][1],
        rest_mm=M["rest_balance_margin_m"] * 1000, rest_tilt=M["rest_tilt_deg"],
        # WORK
        bar_mm=A["bar_mm"], standoff_mm=A["standoff_mm"], h_pre=S.HANDLE_PINCH_VALUE, h_appr=A["approach_m_s"], h_move=A["move_m_s"], bar_dx=A["bar_behind_grasp_mm"],
        bar_dz=A["bar_palm_side_mm"], h_slip=max(A["door_slip_mm"], A["drawer_slip_mm"], A["sash_slip_mm"]), h_peak=max(A["door_peak_n"], A["drawer_peak_n"], A["sash_peak_n"]),
        door_r=A["door_bar_from_hinge_m"], door_kg=A["door_kg"], door_turn=A["door_turn_deg"], door_turn_s=A["door_turn_s"], door_n=A["door_moves"], door_step=A["door_step_deg"],
        door_moves_s=A["door_moves_s"], door_fixed=A["door_fixed_hand_deg"], door_fixed_stop=A["door_fixed_hand_stop"],
        drawer_m=A["drawer_travel_m"], drawer_kg=A["drawer_kg"], drawer_open=A["drawer_open_mm"], drawer_s=A["drawer_s"], drawer_left=A["drawer_left_open_mm"],
        sash_kg=A["sash_kg"], sash_m=A["sash_travel_m"], sash_open=A["sash_open_mm"], sash_s=A["sash_s"], sash_left=A["sash_left_open_mm"], sash_pd_left=A["sash_palm_down_left_open_mm"],
        arc_reps=A["reps"], arc_ops=2 * A["reps"] * len(A["reps_done"]), arc_again_n=len(A["reps_again"]), arc_again_force=A["reps_again_force_n"],
        sw_kg=W["bottle_kg"], sw_n=W["moves_per_circle"], sw_rate=W["turns_per_s"], sw_r=W["radius_asked_mm"], sw_rmin=W["radius_mm"][0], sw_rmax=W["radius_mm"][1],
        sw_tilt=W["tilt_deg"], sw_slip=W["slip_mm"], sw_n_slow=W["slower"][0], sw_rate_slow=W["slower"][1],
        pip_kg=T["pipette_kg"], pip_len=T["pipette_length_m"], pip_yaw=T["pipette_yaw_deg"], pip_pre=T["pipette_pre_value"], pip_in=T["pipette_drawn_in_mm"],
        pip_turn=T["pipette_turned_deg"], pip_tilt=T["pipette_tilt_deg"], pip_slip=T["pipette_slip_mm"], pip_err=T["pipette_tip_err_mm"][0], bk_open=T["beaker_opening_mm"],
        pip_back=T["pipette_back_err_mm"], spa_w=T["spatula_mm"][1], spa_t=T["spatula_mm"][2],
        # LIMITS
        drive_s=S.BASE_TIMEOUT_S,
    )


def parts(info=None, *, backend="isaac") -> list:
    """The body's paragraphs for one episode.  info: the host's episode info (not used yet);
    backend: 'isaac' is the only one this body was run on - on any other backend the first paragraph says so."""
    n = numbers()
    out = [ROBOT.format(**n), FRAME.format(**n), HANDS.format(**n), STATE.format(**n), CONTROLS.format(**n), OUTCOME.format(**n),
           RULES.format(**n), WORK.format(**n), LIMITS.format(**n)]
    if not str(backend).startswith("isaac"):
        out[0] = (f"(This text describes the body as it runs in the Isaac simulator; it was never run on the backend {backend!r}: forces, "
                  "contact stops and holding may not exist there.) ") + out[0]
    return out


# ------------------------------------------------------------------------------------------------------ the short form
# What a small-context model is shown by default (rua/host2/manual.py serve(form="short"); RUA_MANUAL=full shows parts() above): the same
# facts, cut to what acting needs, no measured worked examples (they are parts' WORK).  Numbers: numbers_short(), the same constants.
ROBOT_SHORT = (
    "Robot: Unitree G1-D: a wheeled base, a lifting column ({h0:.0f} .. {h1:.2f} m up), a waist that turns and leans forward, two arms of 7 joints, two "
    "Dex3-1 hands with thumb, index and middle finger. It collides with everything except itself.\n"
    "Frame: every position is in the ACTION FRAME, in metres: origin on the floor under the middle of the chassis, x forward, y left, z up. It "
    "moves and turns with the base only (after a base call every other thing has new coordinates). The chassis front is at x {front:.2f}.\n"
    "Where a hand is: its xyz, in the state and in every call, is its GRIP POINT, the place where a thing is when the hand closes on it. The point "
    "goes with the shape: {pt_same}; tip closes {pt_tip:.0f} and nip {pt_nip:.0f} mm further out than power and {pt_side:.0f} mm toward the index finger. A hand that came in one shape and closes in another closes beside the thing by that much.\n"
    "How a hand is turned: fingers = the way the fingers point, palm = the way the palm faces: 'forward', 'back', 'left', 'right', 'up', 'down', two of "
    "them ('forward-down') or a vector [x, y, z]. One left out: the hand turns no further than the other one needs. Both left out: it stays as it "
    "is. The same as angles, R = Rz(yaw_deg) Ry(pitch_deg) Rx(roll_deg): all 0 = fingers forward, palm down; pitch 90 = fingers down, palm back (-90 = "
    "fingers UP); roll 90 = palm left, -90 = palm right; yaw + to the left. An angle given beside fingers / palm takes the place of theirs. With a thing in the hand, words that already say how the hand is turned (as the state has it) keep its turn exactly; words that differ from it only in the heading turn it about the vertical only, so how the thing leans stays.\n"
    "At the start of a step, after a walk, both hands are open in front of the chest at z {ready_z:.2f}, fingers forward, palms facing each other. Tucked "
    "arms hang beside the chassis front, the hands at z {tuck_z:.2f}, below the lab's bench tops."
)
HANDS_SHORT = (
    "Hand shapes and how far they open: power ({ap_power_mm:.0f} mm; fingers and thumb wrap a thing against the palm), pinch ({ap_pinch_mm:.0f} mm; the "
    "thumb's pad against the two finger pads), tip ({ap_tip_mm:.0f} mm; the thumb's pad against the index pad, the middle finger folded away), nip "
    "({ap_nip_mm:.0f} mm; the very tips of thumb and index finger, 5 mm of them reach past what they hold), point (index finger straight), open "
    "(flat), hook (fingers bent square at their second joint: goes behind a door's bar). In power and pinch the two fingers stand "
    "{fz_mm:.0f} mm either side of the grip point and the thumb closes between them; a thing narrower than {gap_mm:.0f} mm goes between them.\n"
    "The open hand is an L round its grip point{of_power}. The fingers go on past it by {of_ahead:.0f} mm (pinch {pf_ahead:.0f}, tip {tf_ahead:.0f}, nip "
    "{nf_ahead:.0f}). The thumb, at the wrist end, stands out from the palm and ends {ot_past:.0f} mm beyond it the way the palm faces (pinch "
    "{pt_past:.0f}, tip {tt_past:.0f}, nip {nt_past:.0f}). The palm is {palm_mm:.0f} mm from it on the other side (pinch, tip, nip {palm_pinch_mm:.0f}). Open "
    "are the side the fingers point to and the side the palm faces. Room an open hand needs under its grip point: palm down {lo_down} mm (pinch {lp_down}), "
    "palm sideways {lo_side} (pinch {lp_side}), fingers down {lo_point} (pinch {lp_point}).\n"
    "Holding is friction: 'holding' in the state names a thing while the thumb and one more finger press on it with more than {hold_n:g} N and nothing "
    "else carries it."
)
CONTACT_SHORT = (
    "{ways} A motion stops with reason contact when the outside force on an arm or on any other link grows by more than {stop_n:.0f} N{felt}; the outcome says "
    "which link met what, where, and how hard. The faster the harder: a hand coming down on a bench read {c_fast_n:.0f} N at {c_fast_v:.2f} m/s and "
    "{c_slow_n:.0f} N at {c_slow_v:.2f} m/s."
)
WAYS_SHORT = {                           # how a motion gets to its goal: with the way finder off / on (HOST2_MOVE_AROUND, rua/bodies/_twohand/around.py)
    False: "Motions are straight lines (or, where a line has no joint solution, joint swings); nothing is planned around obstacles.",
    True: "move, move_both, tuck and a posture that does not keep the hands go straight; where something stands in the line the arm goes around it when a way is found (the outcome says around "
          "what). Where the goal is inside something fixed, or no way to it is found, the arm stops as near to it as it gets clear of that thing (goal_inside, "
          "in_the_way); loose things at the goal are touched. With path='straight' or push_n nothing is avoided and the hand keeps to the straight line: it goes on until the contact, or as far as the arm can follow it (end_of_reach). A posture "
          "that keeps the hands, turn and press are not planned either.",
}
AROUND = {False: "Nothing is planned around obstacles: the stop is all there is. ",
          True: "move, move_both, tuck and a posture that does not keep the hands are looked at before they start (the arms, the head, the torso and what the hands hold against the room as it stands now): a "
                "straight way that is free is gone as it is; when something stands in it a way around is looked for, 12 mm clear of things (5 mm where it is "
                "narrow), and gone instead (outcome went_around, extra_m = how much longer the hand's way was). A goal at which the hand or the arm would be inside "
                "something fixed (goal_inside {part, thing, depth_mm}), or to which no way is found (in_the_way), is approached as near as the arm gets clear "
                "of it. The door, lid, sash or drawer of the open step gives way to the moving hand where the hand pushes it the asked way; pushed the other way, and in every other step, "
                "it is something in the way like any other. Loose things at the goal are touched. path='straight' and "
                "push_n: nothing is planned, the stop is all there is. "}


def short_words() -> str:
    """(HOST2_SHORT_STRAIGHT, around.py _stays_in; "" without it)."""
    from rua.bodies._twohand.around import SHORT_M, on, short_on, tubes_only

    return (f" A move of up to {SHORT_M * 1e3:.0f} mm to the side that keeps the hand's turn, of a hand that holds "
            + ("a 15 or 50 mL tube standing in the hole of a rack" if tubes_only() else "a long thing standing in an opening (a tool in the ring of its stand, a tube in the hole of a rack)") + ", "
            "is not planned when that thing meets only the opening and the arm and the hand meet nothing: it goes straight on until the contact.") if on() and short_on() else ""


LINE_WORDS = "u_m is metres along that station's line, 0 is its middle; not a place in the room. "      # HOST2_LINE_WORDS=1
ARMS_IN = {False: "Refused ARMS_NOT_CLEAR unless every link of both arms is inside the chassis outline: arms tucked, torso upright and not turned.",
           True: "The arms are tucked and the torso set upright first, by itself; ARMS_NOT_CLEAR when they do not come in."}
COME_IN = ("The arms are tucked and the torso set upright first, by itself (what a hand holds stays as upright as it is); where they have no room for that, the robot first goes "
           "straight back as it stands, as far as that way is free; ARMS_NOT_CLEAR when they do not come in.")           # HOST2_COME_IN=1 (comein.py)
PRESS_TURN_WORDS = "; with one it points where the fingers of that orientation point, along axis or not"      # HOST2_PRESS_TURN: 10 of run5's 11 presses with a named turn lay across the push
CONTROLS_SHORT = {
    "move": "the hand's grip point goes to xyz while the hand turns to fingers / palm (or the angles). use: 'whole' (default) = arm + column + waist, "
            "'arm' = the arm alone, which gets less far. {arm_first}speed_m_s {sp0:.2f} .. {sp1:.2f} (default: {fv:.2f}, holding something {hv:.2f}; height changes "
            "at most {col_v2:.2f} m/s). push_n ({pu0:.0f} .. {pu1:.0f} N, for a wanted contact: a door, a sash, a valve): the arm presses with up to that "
            "force and waits while the thing gives; it stops with contact when the thing has not given for {pw_s:g} s. A pose the hand "
            "misses by less than 50 mm: it goes as near as it gets (end_of_reach). Further off: refused IK_UNREACHABLE (nothing moves; the outcome says how near it gets); with push_n it goes along its line as far as it can. "
            "Ends: reached (within {pos_mm:.0f} mm, {rot:.0f} deg); stopped: contact, goal_inside, in_the_way, end_of_reach, joint_limit, no_progress.{arc}",
    "move_both": "both hands at once, each a dict {{'xyz': .., 'fingers': .., 'palm': ..}}, on straight lines, arriving together. Otherwise as move.",
    "hand": "sets a hand shape. For power, pinch, tip and nip: value -1 = close until every finger stops on something, 1 = fully open, in between = an "
            "opening of (value + 1) / 2 x the largest; left out = it closes when something is at its grip point (the state says what), else it takes the shape open. "
            "Closing on a thing ends 'stopped: contact' (that is the normal end of a grasp); 'reached' after value -1 = closed without meeting anything. It squeezes with about 13 N a finger, tip with about 5 N{tip_firm}. Outcome: measured_opening_m, fingers_stopped, holding.",
    "fingers": "single finger joints to angles in rad: q = {{'thumb_0': .., 'thumb_1': .., 'thumb_2': .., 'index_0': .., 'index_1': .., 'middle_0': .., "
               "'middle_1': ..}} (any of them).",
    "posture": "column height_m {h0:.0f} .. {h1:.2f}, waist lean_deg {l0:.0f} .. {l1:.0f} (forward +), turn_deg {t0:.0f} .. {t1:.0f} (left +); what is "
               "left out stays. The hands go with the torso; keep_hands=True keeps both where they are, keep_hands='right' (or 'left') that one alone.",
    "tuck": "brings an arm (default 'both') beside the chassis, the pose base asks for; what a hand grips stays gripped. The torso stays as it leans and is turned "
            "(posture changes that).",
    "base": "moves the robot along the front line of the station it stands at (u_m) and nearer to it or away from it (v_m = the gap between the "
            "chassis front and that line: {v0:.2f} is nearest, {v1:.2f} furthest away); u_m or v_m left out stays as the state shows it; yaw_deg from facing the station (default 0). A u_m larger by d puts it d "
            "further to its right, so every y in the action frame grows by d; a v_m larger by d puts it d further back, so every x grows by d. station = "
            "the name of another station of the lab takes it there. {line}{arms_in}{base_keep}",
    "press": "one fingertip push: the hand takes the point shape, the index fingertip goes to standoff_m ({ps0:.3f} .. {ps1:.2f}, default {psd:.2f}) before "
             "xyz, then along axis (a direction, the way the push goes) until it has moved depth_m (default {pdd:.3f}, at most {pdm:.2f}) past the first "
             "touch or presses with force_n ({pf0:g} .. {pf1:g}, default {pfd:g}), holds hold_s, and goes back. xyz = the point on the face. Without an "
             "orientation the finger is laid along axis{press_turn}. Refused: HAND_NOT_FREE, IK_UNREACHABLE. Ends: contact, no_contact. Outcome: touched {{link, "
             "object, at}}, depth_m, peak_force_n.",
    "turn": "turns the hand by angle_deg about axis (a direction; + = right-handed) through the point center (default its grip point; the cap's middle when it grips a cap), with the arm, "
            "and column and waist where the arm alone does not get round, at speed_deg_s ({ts0:.0f} .. {ts1:.0f}, default {tsd:.0f}); push_n as in move. When the joints allow only a part of it that part is made "
            "and the outcome says how much (under 5 deg: refused). Fingers down, about the vertical: {cap_a:.0f} deg one way, {cap_b:.0f} deg the other. regrip=True (up to "
            "{trg:.0f} deg): for a cap, a knob or a wheel the hand grips; where the arm's reach ends the hand opens, swings back, grips again and goes on. Refused then: "
            "NOT_GRIPPING; ends also: grip_lost. Outcome: turned_deg, grips, arc_deg (how far this hand can turn from there, each way), and for a cap the "
            "thread's own count, cap_count_deg of cap_needed_deg.",
    "actuate": "the thumb pushes once on the tool the hand holds: action 'draw' or 'release'; what the tool then does is the lab's tool rule. Refused "
               "NO_TOOL_PLAN when this step has no tool.",
    "hold": "keeps everything still for steps of {dt_ms:.1f} ms (at most {hmax}).",
    "done": "ends the step; it is judged {done_s:g} s later.",
}
PRESS_TIP = ("1 to 4 mm from where it stood with the hand on the handle, 3 to 6 mm",             # measured 12-22; [1]: HOST2_STROKE_SOFT=1, 12-24, 24 presses on the handle, 12 on the shaft
             "0 to 2 mm from where it stood with the hand on the handle, 2 to 3 mm")
CLASS_SHORT = {                          # facts of the hand that only these kinds of step need (measured; parts' WORK has the whole account)
    "door": "Measured with this hand: behind a bar {bar_mm:.0f} mm thick that stands {standoff_mm:.0f} mm off its panel a pinch opened to value 1 does not fit, "
            "one opened to value {h_pre:.1f} does. A bar keeps some play in the closed pinch (up to {h_slip:.0f} mm), and 'holding' can read null "
            "while the panel follows the hand. The end of a door's travel gives no contact stop.",
    "pipette": "A pipette in the hand turns with the hand: it stays as upright as it is while fingers and palm keep pointing the same way (or the hand turns about the "
               "vertical); from fingers forward to fingers down it lies on its side.\n"
               "Measured with this hand: closing a pinch on a hanging pipette's handle draws it {pip_in:.0f} mm towards the palm and turns it {pip_turn:.0f} "
               "deg; closed to the end (16 to 19 N a finger) it then stays in the hand ({pip_slip:.0f} mm of slip over a whole use). Round the 20 mm "
               "shaft with 3 to 7 N a finger it slid down by 49 mm in one use, until its handle rested on the fingers, and sprang out of the closing "
               "fingers in 8 of 43 grips. While "
               "actuate's thumb pushes, which is when the lab reads it, the tip is {press_tip} "
               "with the hand on the shaft 190 mm above the tip. A loaded pipette kept its load over tuck, base and a lean of 26 deg.",
               # measured in the uses driven by hand (dev_picks/evidence/pip_*.json)
}
CLASS_SHORT["uncap"] = (             # measured by driving these steps by hand
    "Measured with this hand: whatever a fingertip touches turns with the hand. Tips on the cap alone turn a small vial's cap 1 for 1; tips a few mm lower, on the "
    "glass too, turn the vial and the count stands still. A bottle nobody holds follows the hand by up to 45 %. During one long stroke a light vial leans: under 1 deg "
    "in strokes of 62 deg, up to 11 deg in strokes of 110 deg.")
CLASS_SHORT["recap"] = CLASS_SHORT["uncap"]
CLASS_SHORT["part"] = CLASS_SHORT["door"]


OPEN_LIKE = {"pipette": "pinch", "uncap": "pinch", "recap": "pinch"}         # the closing shape whose grip point the flat open hand has in that kind of step (else: power's)


def numbers_short(verb_class=None) -> dict:
    """The numbers of the short form: numbers() and a few of the same constants in other units."""
    n, M = numbers(), S.MEASURED
    rows = {v: max(a, b) for v, a, b in M["contact_first_reading_n"]}
    fast, slow = max(rows), M["contact_gentle_speed_m_s"]
    tip, nip = S.GRIP_AT["tip"], S.NIP_POINT_HAND_M
    n.update(ap_tip_mm=S.SHAPES["tip"]["aperture"][0][1] * 1000, ap_nip_mm=S.SHAPES["nip"]["aperture"][0][1] * 1000, gap_mm=S.FINGER_GAP_M * 1000,
             tip_side_mm=-tip[1] * 1000, tip_back_mm=(S.GRASP_X_M - tip[0]) * 1000, nip_back_mm=(S.GRASP_X_M - nip[0]) * 1000, tip_below_mm=-tip[2] * 1000,
             nip_below_mm=-nip[2] * 1000, tip_thumb_mm=S.TIP_THUMB_BELOW_M * 1000)
    n.update(_open_hand())
    from rua.bodies._twohand.around import on

    from .._twohand import keep_loose                         # (HOST2_KEEP_LOOSE)
    from . import basekeep, comein, thing_felt

    n.update(line=LINE_WORDS if os.environ.get("HOST2_LINE_WORDS", "0") == "1" else "")
    n.update(press_turn=PRESS_TURN_WORDS if os.environ.get("HOST2_PRESS_TURN", "0") == "1" else "")
    n.update(arm_first=ARM_FIRST_WORDS if arm_first() else "", felt=thing_felt.manual(near=True))      # (HOST2_THING_FELT)
    n.update(ways=WAYS_SHORT[bool(on())] + short_words(), tip_firm=__import__("rua.bodies.unitree_g1d_dex3.tip_firm", fromlist=["words"]).words(), arms_in=COME_IN if on() and comein.on() else ARMS_IN[bool(on())], base_keep=basekeep.MANUAL + keep_loose.manual() if basekeep.on() else "")
    pt = points(verb_class)
    n.update({f"pt_{k}": 1000 * (pt["power"][2] - pt[k][2]) for k in ("pinch", "tip", "nip")}, pt_side=1000 * (pt["power"][1] - pt["tip"][1]))
    n.update(pt_same=("open and pinch have the same one, power closes {:.0f} mm nearer the palm" if OPEN_LIKE.get(verb_class) == "pinch" else
                      "open and power have the same one, pinch closes {:.0f} mm further out from the palm").format(n["pt_pinch"]),
             of_power=" (of power)" if OPEN_LIKE.get(verb_class) == "pinch" else "")
    n.update(front=S.CHASSIS_FRONT_X_M, face_mm=S.PALM_FACE_M * 1000, ap_power_mm=n["ap_power"] * 1000, ap_pinch_mm=n["ap_pinch"] * 1000,
             clear_down_mm=n["clear_down"] * 1000, clear_side_mm=n["clear_side"] * 1000, c_fast_v=fast, c_fast_n=rows[fast], c_slow_v=slow,
             c_slow_n=rows[slow])
    return n


def points(verb_class=None) -> dict:
    """{shape: the grip point seen from the point the body's move places}, left hand, hand frame (12-22; the right hand is its mirror
    image): what the session adds to every hand position the model reads or gives (rua/host2/hand_words.py)."""
    p = {k: CLOSING.grip_from_point(k) for k in ("power", "pinch", "tip", "nip")}
    if verb_class in THIN or verb_class in THIN_TUBE and os.environ.get("HOST2_RARE_FACTS", "0") == "1":
        p["nip"] = list(CLOSING.SHUT_AT["nip"])
    return dict(p, open=p[OPEN_LIKE.get(verb_class, "power")])


THIN_TUBE = ("connect", "disconnect")                          # HOST2_RARE_FACTS=1: .. and the two whose tube end is 3.2 mm: the xyz the model aims with is where the closed tips meet, not 4 mm in front of and 5 mm over it
THIN = ("scrape",)                                            # 12-22: the verbs whose tool is 0.6 to 3 mm thin where the tips of nip hold it


def _open_hand() -> dict:
    """Where the open hand's parts are round its grip point (mm), from the hand's own model (closing.py)."""
    def of(shape):
        tips, g = CLOSING._open_points(shape)
        f = [t - g for k, t in tips.items() if k == "index" or (k == "middle" and shape in ("power", "pinch"))]
        return max(1e3 * float(v[0]) for v in f), -1e3 * float((tips["thumb"] - g)[2]), 1e3 * (S.PALM_FACE_M - float(g[2]))
    (oa, ot, op), (pa, pt, pp), (ta, tt, _tp), (na, nt, _np) = (of(k) for k in ("power", "pinch", "tip", "nip"))
    low = CLOSING.low_table()
    return dict(of_ahead=oa, pf_ahead=pa, tf_ahead=ta, nf_ahead=na, ot_past=ot, pt_past=pt, tt_past=tt, nt_past=nt, palm_mm=op, palm_pinch_mm=pp,
                **{f"l{a}_{b}": low[s_][w] for a, s_ in (("o", "power"), ("p", "pinch")) for b, w in (("down", "palm down"), ("side", "palm sideways"), ("point", "pointing down"))})


def short(verb_class=None) -> dict:
    """{"robot": text, "controls": {control: meaning}, "points": {shape: offset}}: the short manual, for one kind of step."""
    from rua.host2 import shape_place as SPL                 # (HOST2_SHAPE_KEEPS_PLACE)
    n = numbers_short(verb_class)
    from rua.skills.door import along
    n = dict(n, arc=" A hand that holds the bar of a hinged door goes round the hinge with it, its facing turning too, to the place of that arc nearest to xyz (held_part)." if verb_class == "door" and along.on() else "")
    robot = [t.format(**n) for t in (SPL.words(ROBOT_SHORT, "A hand that came in one shape and closes in another closes beside the thing by that much."), HANDS_SHORT, CONTACT_SHORT)]
    if verb_class in CLASS_SHORT:
        robot.append(CLASS_SHORT[verb_class].format(**n, press_tip=PRESS_TIP[S.thumb_press_rad() < S.THUMB_PRESS_RAD]))
    return {"robot": "\n".join(robot), "controls": {c: t.format(**n) for c, t in CONTROLS_SHORT.items()}, "points": points(verb_class)}


assert math.isclose(S.DT * 120.0, 1.0)
