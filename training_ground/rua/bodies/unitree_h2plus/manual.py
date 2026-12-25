"""What the model is told about THIS body (Unitree H2 Plus, pelvis held): the robot, the action frame, the hands, the state it reads,
every control with its fields / defaults / limits / stop rules, the outcome, the contact and balance rules, and what is not there yet.
Every sentence states what session.py does, with spec.py's numbers (rua/tests/test_body_unitree_h2plus.py checks that every number
in this text is a constant of spec.py or of the contract).  Standard library only.

parts(info, backend=) -> the body's paragraphs, in the order the model reads them.
"""
from __future__ import annotations

import os
import math

from . import closing as CLOSING, spec as S
from .._twohand import contract as C
from ..unitree_g1d_dex3 import manual as GM        # the words about ways around things: one text for every body
from rua.bodies._twohand.armfirst import ARM_FIRST_WORDS, arm_first

__all__ = ["parts", "short", "numbers_short", "ROBOT", "FRAME", "HANDS", "OBS", "CONTROLS", "OUTCOME", "RULES", "WORK", "NOT_YET"]

ROBOT = ("The robot is a Unitree H2 Plus: a humanoid with two legs, a waist that turns, leans forward and leans sideways, two arms of "
         "seven joints each and two five-finger hands (thumb with five joints, index / middle / ring with four, little finger with five). "
         "Its pelvis is HELD by the simulator: the robot does not balance and does not walk by itself. The hold is five virtual driven "
         "joints between the world and the pelvis - slides along x, y and z, a turn about the vertical and a forward pitch (used only when "
         "posture leans from the hips), no roll; they are not "
         "joints of the robot and are not in the state's joints. They carry its weight and move the pelvis with real velocity, so what the "
         "hands hold is carried along by physics. Two rules of this environment stand in for what the hold would hide: the balance rule (below) refuses and stops "
         "what a free-standing robot could not do, and the 'base' control moves the whole robot from place to place without steps. "
         "Standing, the pelvis is {stand:g} m above the floor; with both feet flat and in place it can be lowered to {squat:g} m.")
FRAME = ("Every xyz in actions and in the state is in the ACTION FRAME: origin on the floor at the midpoint between the two ankle joints, "
         "x forward, y to the robot's left, z up, metres. It moves and turns with the feet (the base), not with the pelvis height or the "
         "waist. The toes are {toe:g} m in front of the origin and the heels {heel:g} m behind it. Quaternions are (x, y, z, w). "
         "A hand's orientation is given relative to 'palm down, fingers pointing forward (+x)', the same for both hands: "
         "R = Rz(yaw_deg) Ry(pitch_deg) Rx(roll_deg) applied to that reference (angles in degrees; yaw in [{yaw[0]:g}, {yaw[1]:g}], pitch in "
         "[{pitch[0]:g}, {pitch[1]:g}], roll in [{roll[0]:g}, {roll[1]:g}]), or quat_xyzw = that same R. So with all three angles 0 the palm "
         "faces down; pitch_deg 90 points the fingers down; roll_deg 90 turns the palm to face the robot's left with the right hand's thumb up, "
         "and roll_deg -90 turns it to face the right with the left hand's thumb up. In the reference pose the palm link's own axes "
         "(<side>_hand_C_MC: z along the straight fingers, x out of the palm face) lie along x_palm = (0, 0, -1), y_palm = (0, 1, 0), "
         "z_palm = (1, 0, 0) of the action frame.")
HANDS = ("A hand's xyz is its GRASP POINT: the point {gx:g} m out of the palm link's origin plane on the palm face side, {gz:g} m along the fingers "
         "and {gy:g} m towards the index finger's side ({gr} in the right palm link's frame, y negated on the left). It is where the axis of a "
         "cylinder of radius {rr:g} m lies in a power grasp: against the palm face and the base of the fingers, just in front of the opposed "
         "thumb. A cylinder of another radius r lies (r - {rr:g}) m farther out of the palm AND (r - {rr:g}) m farther along the fingers than "
         "the grasp point. With the palm down the grasp point is {gx:g} m BELOW the palm link's origin; with the palm facing sideways the open "
         "hand's little-finger edge is {below:g} m below the grasp point. In the open power shape the thumb stands {tout:g} m out of the palm link's "
         "origin plane, on the wrist side of the grasp point: an object comes into that hand along the palm's normal, between the thumb and "
         "the fingers. The thumb and finger pads of a pinch or tripod meet somewhere else: at {pinch} (pinch) and {tripod} (tripod) in the "
         "right palm link's frame (y negated on the left), that is {dz:g} m farther out of the palm and {dx:g} m farther along the fingers "
         "than the grasp point; what they pinch lies across the fingers' direction.\n"
         "Hand shapes (the 'hand' control). Each shape is a pair of joint poses, open and closed; value +1 = the shape fully open, "
         "-1 = close until every finger joint has stopped (on something or at the shape's closed pose), in between an opening of "
         "(value+1)/2 x the shape's largest opening. The opening is the distance between the thumb's pad and the opposing pad(s), "
         "interpolated from a table with one row every {ds:g} of the way from open to closed (pinch, tripod, lateral: measured in the "
         "simulator; power: from the robot's kinematics):\n{shapes}")
OBS = ("State (returned with every outcome and by observe): hands.left / hands.right = {{xyz (grasp point), grip_xyz (where the hand "
       "holds: in a shape whose thumb opposes fingers - power, pinch, tripod, lateral - the point midway between the thumb pad and the "
       "mean of the pads of the opposing fingers that touch something (power: any of the four fingers; none touching: the shape's own "
       "opposing fingers - power the middle, pinch and lateral the index, tripod index and middle), from the finger joints as they are now; "
       "in open, point, hook and after a fingers command it is the grasp point; move and turn place the grasp point, not grip_xyz; the "
       "scene's rules that ask where a hand holds read grip_xyz), quat_xyzw (the hand's "
       "orientation as defined above), shape (the last commanded shape, or 'custom' after a fingers command), opening_m (measured, null "
       "for a shape without an opening), finger_q (joint name -> rad, the {nf} finger joints of that hand), finger_contact (finger -> true "
       "when the contact force on that finger's links is above {touch:g} N; it does not say what is touched, and another finger of the "
       "robot counts), holding}}. holding is the NAME of the scene object that the thumb and at least one other finger of that hand both "
       "press on with more than {touch:g} N while everything that is not a hand of the robot pushes on the object with less than {sup:g} N "
       "in total (so it is off its support); otherwise null. An object that rests on the palm or is clamped without the thumb reads null, with one "
       "exception - the KEPT GRIP: an object that was gripped (thumb and a finger) stays gripped after the thumb comes off it while the hand is in "
       "the power shape, no hand or fingers command is running, and at least {gk} of its four fingers still press on it with more than {touch:g} N "
       "each (a handle whose load lies on the fingers). No time limit; the first physics step with fewer fingers on it ends the grip, and only "
       "thumb and finger together start it again. "
       "posture = {{height_m (pelvis above the floor), lean_deg (the torso's forward lean = lean_waist_deg + lean_hips_deg, + forward), "
       "lean_waist_deg (the waist's pitch joint), lean_hips_deg (the pelvis pitched forward at the hips), pelvis_back_m (how far the pelvis "
       "stands behind its upright place while it leans from the hips), turn_deg (waist yaw, + to the left), side_deg "
       "(waist roll, + = the shoulders go to the right)}}; base = {{station, u_m, v_m, yaw_deg, T_world_base, stations}}; balance = "
       "{{com_xy (centre of mass of the robot and what it holds, action frame), inside_m (how far that point is inside the feet's "
       "outline)}}; joints = {{names, q, qd}} for all {nj} joints; pelvis_hold = the force (N) and the moment about the pelvis origin (N m) that "
       "the hold's virtual joints supply to the pelvis at this moment (action-frame axes); done = the episode is over.")
CONTROLS = """Controls (one action = one primitive). A control step is {cdt:g} s ({sub} physics steps of {pdt:g} s); every 'steps' and 'max_steps' counts control steps.
- move: {{"hand", "xyz", orientation: "quat_xyzw" OR yaw_deg/pitch_deg/roll_deg OR none (the orientation is kept, see below), "use"? ("whole" default | "arm"), "speed_m_s"? in [{vslo:g}, {vshi:g}], "max_steps"? (default {mdef}, <= {mmax})}}. The hand's grasp point goes to xyz along a straight line while the hand turns evenly, by differential inverse kinematics in physics: a target runs along the line at {fv:g} m/s and {fw:g} deg/s ({hv:g} m/s and {hw:g} deg/s when that hand holds something) and waits while the hand is more than {lagm:g} mm or {lagd:g} deg behind it. speed_m_s replaces that top speed for this move (a hand that holds something never goes faster than its held speed; the turning speed is scaled by the same factor), and a move with speed_m_s and no max_steps gets the control steps its path needs at that speed plus {vextra} (never fewer than the default), at most {mmax} - a slow move must be short, or it stops with step_cap. use "arm": only that arm's seven joints move. use "whole": the three waist joints help too (a waist joint is used {wc:g} times less readily than an arm joint) - so a "whole" move changes the posture's lean / turn / side; the pelvis height and the lean from the hips never change in a move (leaning from the hips is posture's). With "whole", the OTHER hand stays where it is in the world when it holds something (its arm compensates the waist's motion) and goes along with the torso when it is empty. push_n in [{pu0:g}, {pu1:g}] N is for a wanted contact (a door pulled by its handle, a sash lifted): the acting hand may then push with that force instead of the contact rule's {ld:g} N; when it pushes harder the path waits and gives way until the thing has moved, and {pwait:g} s of waiting, or of a hand that stands still after such a push, end the move with reason contact (every other link keeps {ld:g} N; outcome push_waited_s). move_both and turn take it too. Before anything moves the same path is solved without physics: when it does not end within {ptol:g} mm / {prot:g} deg of the goal the move is refused IK_UNREACHABLE, and when the centre of mass at the goal would break the balance rule it is refused WOULD_TIP. It does not plan around anything: a straight line can hit things. It ends 'reached' when the target is at the goal and the grasp point is within {pos:g} mm and {rot:g} deg, or 'stopped' with reason contact, balance, joint_limit (no progress while a joint of the moving set is within {jend:g} rad of its end; the message names it), no_progress (less than {np:g} mm closer in {nps} control steps), load (a no_progress with the target at the goal while the hand and the object it grips push on each other with more than {ld:g} N, mean of the last {nps} control steps: the hand is held back by what it grips - the end of a fixture's travel, or a load under which the arm stands short; the outcome adds load_n, load_on, load_hand; read the object's pose) or step_cap. After a stop the joints hold where they stopped. With no orientation given the hand keeps the orientation that its last move, move_both, turn or press COMMANDED (where that motion ended), not the measured one, so a chain of moves does not add up its tracking errors; it keeps the orientation it has now when nothing has commanded one since a hand or fingers command, a posture, base or tuck, or a motion of the other hand that did not hold this one in place, and when the hand is more than {ko:g} deg away from the commanded one. Tracking: the arm and waist joints get the simulator's gravity term of the robot's own links as feed-forward, and each control step {fb:g} of the measured pose error is added to the joint targets; measured on the test scene, the grasp point stayed within {herr:g} mm and {hrot:g} deg of the goal after a reached move.
- move_both: {{"left": {{xyz, orientation?}}, "right": {{xyz, orientation?}}, "speed_m_s"?, "max_steps"?}}. Both grasp points move at once with the waist and both arms (speed_m_s and the step cap as for move; the speed is that of the hand with the longer way); both are the same fraction of the way along their lines at every step, so what is held between the hands is not pulled apart. Refusals and stops as for move. The outcome adds hands_distance_start_m, hands_distance_goal_m and hands_distance_max_change_mm (the largest change of the distance between the two grasp points on the way).
- hand: {{"hand", "shape", "value"? in [-1, 1] (default +1; not accepted for a shape without an opening)}}. Every finger joint of that hand is driven to the shape's pose: its target moves at {fs:g} rad/s at most and never leads the joint by more than {lead:g} rad, which limits a finger joint's push to {share:g} of its motor's torque limit. A joint counts as stopped when it is slower than {stall:g} rad/s for {stalln} control steps with its target ahead of it; the command ends when every joint is within {ftol:g} rad of its goal or stopped, at most {hsteps} control steps. Stopped joints keep their targets {lead:g} rad ahead, so the grip keeps pressing. Outcome: commanded_opening_m (null for value -1), measured_opening_m, fingers_stopped, fingers_stopped_on_contact, finger_contact; status 'reached' (a commanded opening met within {otol:g} mm, or the closed pose reached with nothing in the way) or 'stopped' (reason contact: fingers stopped short; no_progress: nothing stopped a finger but the opening is not the commanded one; step_cap). Holding is physical only - friction between the fingers and the object; nothing is attached.
- fingers: {{"hand", "q": {{finger joint name: rad}}}} the named finger joints go to these angles (within the joint limits, else a contract error), driven and stopped like a hand command; the others keep their targets. The state's shape becomes 'custom'.
- posture: {{"height_m"? in [{hlo:g}, {hhi:g}], "lean_deg"? in [{llo:g}, {lhi:g}], "turn_deg"? in [{tlo:g}, {thi:g}], "side_deg"? in [{slo:g}, {shi:g}], "keep_hands"? (default false)}}; at least one axis; axes not given keep their commanded values. height_m: the hold drives the pelvis to that height along a speed profile (it speeds up at {pa:g} m/s2 to at most {pv:g} m/s and slows down the same way) and the leg joints follow by inverse kinematics so that both feet stay flat in place (the pelvis also moves forward, by {shift:g} m at the lowest height, in proportion to the lowering); turn / side are the waist's joints, at {pw:g} deg/s at most (reached with {pwa:g} deg/s2). lean_deg is ONE axis made of two parts: from {llo:g} to {wl:g} deg it is the waist's pitch joint alone; beyond {wl:g} deg the waist stays at its end and the rest, up to {hl:g} deg more, is the pelvis pitching forward at the hips (same speed limits). For that the hold pitches the pelvis, the leg joints keep both feet flat and in place by inverse kinematics, the pelvis is lowered (unless it already is that low) until the hips are {slack:g} m nearer the ankles than the straight legs are long, and it moves back just as far as is needed for the centre of mass (of the posture's goal, with what the hands hold) to stay {cin:g} m inside the toes' end of the feet's outline - the balance margin plus {res:g} m kept for what the arms do afterwards. Back at {wl:g} deg or less the pelvis returns to the height last asked for and to its upright place. Measured: the whole range to {lhi:g} deg was held with empty hands and with a 1 l bottle in a power grasp; at {lhi:g} deg the pelvis was {hdrop:g} m lower and {hback:g} m back ({hback1:g} m with the bottle), the feet had moved less than {hfeet:g} mm and the bottle less than {hslip:g} mm in the hand. A lean carries the hands along: hands hanging at the sides swing BACK, hands held up in front of the chest come forward and down. keep_hands false: the arms keep their joint angles, so the hands go with the torso. keep_hands true: both grasp points and both hand orientations stay where they are in the world (the arms compensate each control step; over a lean from the hips the arms can rarely do that - measured: both hands over a {flean:g} deg lean, refused - so raise the hands in front of the chest, lean, and then reach). What a hand holds goes along on every axis, the height included (measured: see base). Refused IK_UNREACHABLE when the legs cannot follow or (keep_hands) the arms cannot keep the hands there, WOULD_TIP when the centre of mass in the goal posture would break the balance rule. It stops on the way with reason contact or balance; after the motion it settles for {settle:g} s and is 'reached' when the pelvis height is within {ptolm:g} mm and the lean, turn and side within {ptold:g} deg, else 'stopped', no_progress. Outcome adds posture_err (height_mm and the three angles in deg), lean: {{waist_deg, hips_deg, pelvis_back_m, pelvis_height_m}} (the commanded split), feet_slip_mm, hands_moved_end_mm and hands_moved_max_mm. What the hip lean is for - measured at a bench on a key {fbehind:g} m behind the bench's front edge and {fabove:g} m above its top, and with a move of the grasp point to {fdeep:g} m behind the edge at 1 m height. With the toes {vdef:g} m from the bench (where base puts them without v_m): at lean_deg {wl:g} every press on the key and the move were refused IK_UNREACHABLE ({fs0:g} to {fs1:g} mm short); at lean_deg {flean:g} the press straight down with the finger pitched {fpd:g} deg stayed {fsd:g} mm short and the move {fsm:g} mm, and the horizontal push was refused WOULD_TIP (centre of mass {fsi:g} mm inside); at lean_deg {fdl:g} the key was pushed horizontally with the finger pitched {fph:g} deg (centre of mass {fsdi:g} m inside), the press down and the move were still {fsdd:g} and {fsdm:g} mm short. With the toes {fnv:g} m from the bench (base with v_m {fnv:g}; the hands of the carry pose then hang {fgap:g} m before the bench front): at lean_deg {wl:g} all were refused IK_UNREACHABLE ({fn0:g} to {fn1:g} mm short); at lean_deg {flean:g} the horizontal push reached the key ({fni:g} m inside), the press down was refused WOULD_TIP ({fndi:g} mm inside) and the move stopped with reason balance just before its goal ({fnmi:g} mm inside); at lean_deg {fdl:g} the key was pressed straight down with the finger pitched {fpd:g} deg and pushed horizontally with the finger pitched {fph:g} deg, and the move was reached, the centre of mass still {fnd:g} m inside. A press straight down with no orientation given (finger along the axis) stayed {fno:g} mm short even there, so give press an orientation. So for a point that far behind the edge: stand nearer, raise the hands in front of the chest, lean in stages, then reach. Nothing is planned around the scene for knees, legs and torso: a squat next to a bench brings the knees to it, and the contact rule stops the posture there.
- tuck: {{"hand"? ("both" default | "left" | "right")}}: the arm(s) go to the CARRY POSE that base asks for; the fingers keep their commands, so a gripped object stays gripped. A hand that grips something (thumb and another finger on an object, lifted or still resting): its grasp point goes to x {cx:g}, y {cy:g} m (left hand +, right hand -) and {cz:g} m above the pelvis origin, the hand's orientation unchanged, so what it holds is not tilted. An empty hand: its arm takes fixed joint angles (shoulder pitch {sp:g} rad back, shoulder roll {sr:g} rad outwards, the other five at zero) - the elbow is drawn back and the hand waits in front of the side of the belly, the grasp point at x {ex:g}, y {ey:g} m and {ez:g} m above the pelvis origin when the waist is at zero; when the torso leans or turns so far that this would leave the grasp point or a fingertip more than {tuck:g} m in front of the ankles, the empty hand goes to the holding hand's carry point instead, orientation free. The way there is made of straight legs: up by {tl:g} m (or to the carry height when that is higher; without the rise when the arm cannot make it), back to the carry pose's x and y at that height, then down; an empty arm then sets its joint angles. So a hand over a bench leaves it upwards before it comes back - but nothing is planned around obstacles, and the contact rule stops a leg that meets something. Only that arm's joints move; for a holding hand whose way the arm alone cannot follow, the waist helps as in a "whole" move (arms.<side>.joints_used in the outcome says "arm" or "whole"). With "both", a holding arm goes first, then the empty one; speeds as for move. Each arm's way is solved without physics just before it moves: refused IK_UNREACHABLE or WOULD_TIP when the first arm has no way (nothing moved); when the second has none after the first has moved, status 'stopped', no_progress, and arms.<side> says why. Refused HAND_NOT_FREE when both hands grip the same object (carry that with move_both). Stops as for move. Outcome adds arms: {{<side>: {{status, carry_pose ("holding" | "empty"), way, joints_used, legs, grasp_point_xyz}}}}, clear_for_base (the check base will make) and farthest_x_m. Measured on the test scene: from over the bench, an empty hand and a hand holding a bottle (side power grasp in a lowered stance, tripod grasp from above; also from in front of the body in squats down to the lowest height) reached the carry pose, the bottle moved less than {ts:g} mm in the hand on the way, and base then ran.
- base: {{"station", "u_m", "v_m"? in [{vlo:g}, {vhi:g}] (default {vdef:g}), "yaw_deg"? in [-180, 180] (default 0)}}: the whole robot is put on a station's line: u_m along the line, v_m = the distance of the toes from the line, yaw_deg = the turn away from facing the station. This is a relocation by the simulator's hold, not walking: the hold raises the robot {lift:g} m, carries it in a straight line while it turns, and sets it down. The pelvis follows a speed profile - it speeds up at {ba:g} m/s2 to at most {bv:g} m/s, cruises, and slows down the same way (the turn: {bwa:g} deg/s2 to at most {bw:g} deg/s) - so every link has the velocity of the motion and what a hand holds is carried by the grip as on any moving hand. Nothing is looked for on the way, but the contact rule holds while the body is lifted and carried: a hand or any link that meets something stops the relocation where it is ('stopped', reason 'contact', the message names the link and the object) and the body is set down there; base_err_mm then says how far from the goal it stands. Refused ARMS_NOT_CLEAR unless both hands are tucked: no grasp point, fingertip or held object more than {tuck:g} m in front of the ankles (0.06 m beyond the toes) - 'tuck' brings the arms there; UNKNOWN_STATION; OUT_OF_RANGE when u_m is outside the station's u_range, and while the body leans from the hips (posture lean_deg at most {wl:g} first). Measured on the test scene: over a 1 m relocation and back, a 90 deg turn of the base and back, and pelvis height changes of {h1:g} m and {h2:g} m and back, a bottle in a power grasp and a small bottle in a tripod grasp stayed in the hand and moved less than {bslip:g} mm and {brot:g} deg in it. The outcome adds base_err_mm and base_yaw_err_deg (the pelvis against its place after {bs:g} s of standing) and held: for each holding hand whether it still holds and how far the object moved in the hand (slip_mm, slip_deg).
- press: {{"hand", "xyz" (the point on the face), "axis" (unit push direction), "depth_m"? ({pdd:g}, <= {pdm:g}), "force_n"? ({pfd:g}, {pflo:g}..{pfhi:g}), "standoff_m"? ({psd:g}), "hold_s"? (0..{phs:g}), "finger"? (only "index"), orientation? ("quat_xyzw" OR yaw_deg/pitch_deg/roll_deg)}}. In order: the hand takes the 'point' shape; without an orientation the hand turns by the smallest turn that lays the index finger along axis; with one it takes that orientation (refused OUT_OF_RANGE when the finger would then point more than 90 deg away from axis) and the same fingertip point is pushed along axis, so the finger's pad or side meets the face when the finger lies across the axis; the index fingertip goes in a straight move to xyz - standoff_m * axis (when that move is not 'reached' and ends more than {pok:g} mm away, the press ends with the move's status); the stroke: the fingertip's target advances along axis at {ps:g} m/s - at {pns:g} m/s from {pnm:g} mm before xyz until the first touch, so give xyz ON the face - until the push on the hand along axis reaches force_n (stop 'force'; read after every physics step), the tip is {plag:g} mm behind its target (stop 'stall') or the tip is depth_m past xyz (stop 'depth'); with hold_s, after a force or stall stop, the finger keeps pushing with force_n for that long: the joint targets are set back to the measured joints and follow them ({phf:g} of the difference every control step), and the push is made by joint torques of the waist and that arm - force_n along axis plus {phg:g} times what the measured push lacks or exceeds (a reading of {ptouch:g} N or less means the tip is off the face: force_n alone); the tip returns to the stand-off point. Measured on the rigid bench top, held for {phs1:g} s along its normal: {phold}. Pushed {poff:g} deg off the normal (force_n {poff_f:g}) the tip left the face once after the first touch: {poff_touch:g} N at the touch, {poff_peak:g} N when it came back, {poff_mean:g} N on average over the hold. The fingertip point is the URDF's fingertip frame, which lies inside the finger: along the finger its skin and the last link's shell reach {tin0:g} and {tin1:g} mm further, so on a flat face the finger touches while the point is still short of the face (measured resting on a balance's flat touch key: {tshort:g} mm short). The stroke ends at that first touch, and without hold_s the tip leaves it in the same control step. Outcome: status 'contact' (stopped by force or stall, or a push above {ptouch:g} N was read) / 'no_contact' / 'stopped' with reason 'contact' (in the stroke the other hand or another link of the body met something: contact rule); travel_m (the tip's advance from the stand-off point), depth_m (how far the tip went on past the first touch), peak_force_n (the largest push of the stroke and the hold), touch_force_n (the push that ended the stroke), hold_force_n / hold_peak_n / hold_end_n (the push along axis through the hold, read after every physics step: its mean, its largest reading, its last), hold_tip_moved_mm, force_at_stop_n, stop, retracted, touched {{link, object, at}} (what the pressing hand pushed on at the end of the stroke: its link, the object's name, the contact point in the action frame; null when it met nothing). Refused HAND_NOT_FREE while that hand holds something, IK_UNREACHABLE / WOULD_TIP as for move.
- turn: {{"hand", "axis" (unit, action frame), "angle_deg" (signed, right-hand rule, |angle| <= {tmax:g}), "center"? (a point on the axis; default the grasp point), "speed_deg_s"? ({tsd:g}, {tslo:g}..{tshi:g}), "max_steps"? ({tdef}, <= {tcap})}}: the hand's pose is turned about that line in small steps of inverse kinematics (waist and that arm; the other hand is kept in place when it holds something); the fingers keep their targets, so what they hold turns with the hand if the grip holds. A turn is not refused beforehand: it runs as far as the arm allows and stops like a move (joint_limit names the joint that ran out). Outcome adds turned_deg (measured), commanded_deg, arc_deg (how far this hand can turn about that line from where it began, each way, by the joints alone) and wrist_joints_deg.
- actuate: {{"hand", "tool", "action" ("draw" | "release")}}: the hand's thumb pushes on what it touches and comes back - its thumb_MCP_FE and thumb_IP targets go {thr:.3f} rad further closed and back (half a sine) over the actuate's time - while the other fingers keep their targets and the arm holds still; what that does to the tool (draw or release) is the scene's tool rule, the tool's mechanism itself is symbolic. Outcome thumb_stroke {{thumb_peak_n, gripped_before, gripped_after}}. With the thumb opposing the fingers the stroke presses the thumb harder on what the hand grips; a hand that grips nothing moves the thumb on nothing. Refused NO_TOOL_PLAN when the scene has no tool rule for this step (nothing moves).
- hold: {{"steps"}} 1..{hmax} control steps with every target held.
- done: the step is complete; the robot holds for {done:g} s and every later action is refused EPISODE_CAP.
Bounds of any xyz: x {xb[0]}, y {xb[1]}, z {xb[2]} (sanity bounds, not reachability)."""
OUTCOME = ("Every outcome: {{control, status, reason?, steps, sim_s, pos_err_mm?, rot_err_deg?, hands: {{left, right: {{xyz, quat_xyzw, opening_m, "
           "holding}}}}, contact, est_force_n: {{left, right}}, balance_inside_m, pelvis_hold: {{force_n, moment_nm}}, message}}. status: 'reached'; "
           "'stopped' (reason step_cap, no_progress, load, contact, joint_limit, balance); 'refused' (IK_UNREACHABLE, WOULD_TIP, ARMS_NOT_CLEAR, "
           "OUT_OF_RANGE, UNKNOWN_STATION, HAND_NOT_FREE, NO_TOOL_PLAN, EPISODE_CAP: nothing moved); press: 'contact' / 'no_contact'; 'done'. "
           "est_force_n is the measured outside contact force on each hand and forearm (the palm, the fingers, the wrist and forearm links; "
           "a gripped object counted as the contact rule says); contact = one of them is above {flag:g} N. message says in plain words what stopped the "
           "primitive and by how much. An action that breaks the contract (unknown field, value out of bounds) is an error and has no outcome. "
           "After a contact stop the outcome names what met what: contact_by ('left' or 'right': that hand with its forearm; or 'body'), contact_on (the link), contact_with "
           "(the object's name, or the last parts of its path when it has none), contact_at (the contact point, action frame), contact_value (N grown); "
           "moves also give contact_peak_n (the hands) and contact_peak_body_n (any other link). Otherwise outcomes are proprioception: they give no object pose.")
RULES = ("Contact rule (move, move_both, turn, posture, tuck, base and press): the motion stops at once, status 'stopped', reason "
         "'contact', when a watched contact force has GROWN by more than {stop:g} N since the motion "
         "began (a force that got smaller never stops a motion; for a hand or link already pressed with more than {stop:g} N when the "
         "motion began, only the rise of the force's SIZE counts, so a motion that turns that force while easing it can run). Watched in every one of these motions, whichever hand acts: the outside "
         "contact force on each hand with its forearm, and every other link of the body one by one (pelvis, legs, feet, torso, head, "
         "shoulders, upper arms) against anything that is not the robot and not what a hand grips; what the feet stand on is their support "
         "and does not count. So a thigh that meets the bench front in a squat, or the other hand brushing a rack while one hand reaches, "
         "stops the motion; the message says which link met what. {around}An object gripped between the thumb and another finger of that hand (or still gripped by the kept grip, see holding) counts "
         "as part of the hand: its own push on the fingers is left out, and what the rest of the scene does to it (a bench it is set down "
         "on) is counted. The level is this environment's choice, sized from the robot's wrist: {stop:g} N at the fingertips loads the wrist "
         "pitch joint with more than half of its {wrist:g} N m torque limit. In the stroke of a press and on its return the pressing hand "
         "is left to the press's own force rule (the other hand and every other link still stop it). The force is read after every physics step ({pdt:g} s) and the motion stops at the first reading over the level. A "
         "stiff contact still arrives as an impact: measured, straight fingertips driven down onto a bench top gave a first reading of {first}. "
         "Such first readings scatter from run to run; at {gv:g} m/s or slower they stayed within about twice the level. A move runs at {fv:g} m/s ({hv:g} m/s with "
         "something held) unless it is given speed_m_s. So approach what must be met gently with a slow move (speed_m_s {gv:g} or less, "
         "over the last few centimetres), or meet it with press (its stroke runs at {ps:g} m/s and at {pns:g} m/s over the last {pnm:g} mm before the point it is given) or by closing the fingers on it.\n"
         "Balance rule: because the pelvis is held, physics would let the robot lean as far as its joints go; a real one would fall. So the "
         "centre of mass of the robot and of what its hands hold is computed every control step, and its point on the floor must stay at "
         "least {margin:g} m inside the rectangle around the two feet (x from {fx0:g} to {fx1:g} m, |y| up to {fy:g} m in the action frame). "
         "A move, posture or press whose goal breaks this is refused WOULD_TIP before anything moves; a motion that gets there on the way "
         "stops with reason 'balance' - but only a motion that takes the centre of mass further out: after such a stop, a command that "
         "brings it back in (a hand pulled back, a smaller lean) runs. balance_inside_m in every outcome is the present distance inside that rectangle. pelvis_hold shows "
         "how much the simulator's hold is doing: standing still it carries the robot's whole weight ({weight:.0f} N) and, when the body leans, the moment a free-standing robot "
         "would take at its ankles (measured {hmom:g} N m at lean_deg {lhi:g}, {hmom1:g} N m with a 1 l bottle held), and while "
         "the base speeds up or slows down it also supplies the force that accelerates the robot (measured peak {bpk:g} N).")
WORK = ("HANDLES, SWIRLING AND HAND TOOLS - how the controls above were used on test props in the check (one run each; no new control).\n"
        "- A bar handle ({bt:g} m thick, {bo:g} m clear of its panel): open the hand flat (hand, shape open), bring the grasp point to the bar with the "
        "palm facing the panel - first to a pre-pose {pre:g} m back along the palm's normal, then in with speed_m_s {pv:g} - and close with hand, shape "
        "power, value -1. The thumb must come round the bar too: a grip starts only between the thumb and another finger, and only a gripped object counts as part "
        "of the hand (contact rule), so that the fixture's pull on the hand does not stop the move. The state names the fixture under the hand's holding. As for "
        "any cylinder, the grasp point goes (r - {rr:g}) m out of the palm and along the fingers from the bar's axis (r = half the bar's thickness). "
        "A vertical bar: palm to the panel, thumb up. A horizontal bar: palm to the panel, fingers pointing down behind the bar (right hand: yaw 0, "
        "pitch 90, roll 180).\n"
        "- Hinged door: ONE turn about the hinge axis (turn with axis [0, 0, 1], center a point of the hinge line, angle_deg the door's angle; the hand "
        "turns with the door). A {dw:g} m wide door asked to {da:g} deg went to {do:g} deg, back to {db:g} deg and open again; largest force of the "
        "hand on the door {dp:g} N; the bar moved {ds:g} mm in the hand over the three turns. A chain of straight moves between points of the arc "
        "{dc:g} deg apart did not work in the one try: stops by contact and no_progress, and the bar slipped out of the hand.\n"
        "- Drawer: ONE straight move along the slide. {wt:g} m out ({wo:g} m reached), back to {wb:g} m, out again; largest force {wp:g} N; slip in "
        "the hand {ws:g} mm.\n"
        "- Vertical sash (a {sm:g} kg panel that friction of {sf:g} N holds where it is left, travel {st:g} m): ONE straight move up or down, no hand "
        "command in between. Under the load the hand ends about {ss:g} mm short of its goal and the move ends 'stopped' with reason load ({sl0:g} "
        "and {sl1:g} N) - the arm stands that short under the load, the grip has not failed: read the sash's pose. Up {su:g} m, down to {sb:g} m, up again; largest force "
        "{sp:g} N; slip {sl:g} mm; let go at the top (hand, shape open: holding reads null at once) the sash sank {sk:g} mm in one second. The "
        "kept grip carries the change of direction, where the thumb leaves the bar for a few physics steps. A real loss is still told: the hand "
        "pulled sideways along the bar and off its end stayed gripped, without the thumb, for {lk:g} physics steps; at the first step with {lf:g} "
        "finger left on the bar holding read null and the move stopped on the contact rule ({ln:g} N).\n"
        "- Swirl: a held container goes round a small horizontal circle as a chain of short moves between points of the circle. A {bml:g} ml bottle "
        "in a side power grasp went {sc:g} times round a circle of radius {sr0:g} m: {m8:g} moves per circle gave {r8:g} turns/s with a path radius "
        "of {p8:g} mm, {m6:g} moves {r6:g} turns/s and {p6:g} mm, {m4:g} moves {r4:g} turns/s and {p4:g} mm (fewer moves cut the corners); the "
        "bottle's tilt changed by less than {stl:g} deg and it moved less than {ssl:g} mm in the hand - with the orientation given in every move, "
        "and as well with none given ({nd:g} deg over {nm:g} moves). The speed with a held object ({hv:g} m/s) limits this circle to {cap:g} turns/s.\n"
        "- A flat tool (spatula, {spl:g} m long, {spw:g} mm wide) lying with its handle end free on a block {sbk:g} m high: lateral grip. Open the hand (hand, shape lateral, "
        "value 1), palm to the side and thumb up, and come along the tool from its handle end until the handle lies on the side of the index finger "
        "at about {lat} in the palm frame; close (lateral, value -1). The tool shifted {sps:g} mm / {spd:g} deg in the grip at pick-up and then "
        "stayed. A pipette ({pl:g} m long, handle {ph0:g} x {ph1:g} mm) lying on a rest with the handle free: tripod from above across the handle; "
        "it moved {pps:g} mm in the hand over the whole sequence. Tip down = one move with the orientation turned by 90 deg (pitch for the lateral "
        "grip, roll for the tripod). The tool's tip follows from the tool's pose in the state; to put the tip on a target move the hand by (target - "
        "tip). Tip {br:g} m below the rim on the axis of a beaker: {e0:g} mm off on arrival and {e1:g} mm after {hs:g} s for the spatula (tool "
        "{t0:g} deg from the vertical), {f0:g} and {f1:g} mm for the pipette ({t1:g} deg). Both were put back on their rest ({b0:g} and {b1:g} mm "
        "from where they lay); neither was dropped. From a rest only {lr:g} m high the spatula can NOT be counted on: the lateral grip reaches {lb:g} m "
        "below the tool (its way down stopped on the bench). A tripod grip from above lifted it ({lsl:g} mm slip); rolled tip down by {lro:g} deg "
        "it was lost in the check that stood {lrl:g} m from the bench, and in the check at {lrn:g} m it came to the point in the beaker ({le0:g} mm off on "
        "arrival, {le1:g} mm after {hs:g} s) and back onto its rest ({lbk:g} mm from where it lay). Thin flat tools therefore need a rest that leaves the hand room below them.\n"
        "- Light contact with a held tool: lower in steps of {ls:g} mm at speed_m_s {lv:g} until the hand's holding turns to none - the tool then "
        "rests on the surface (here with {tn:g} N on the bench) while the hand still grips it. A drag of {dg:g} mm across the bench at "
        "speed_m_s {dv:g}: tip travel {dgd:g} mm, push on the bench {dn0:g} N on average and {dn1:g} N at most, in contact {dcs:g} of the time.\n"
        "- A pipette's push button can NOT be pressed with the thumb of the hand that holds it: held by the four fingers with the thumb up, the "
        "button ({btr:g} mm travel) moved {bp:g} mm. Once the fingers have closed, the handle's axis lies {az:g} m along the fingers from the palm "
        "frame's origin; the thumb's tip does not come nearer than {tz:g} m there and pushes on the handle's side instead. Dispensing stays with "
        "'actuate' (the thumb stroke above plus the scene's tool rule).")
NOT_YET = ("Not available on this body yet: walking and balancing (the pelvis is held; 'base' relocates); a whole-body move that leans from the hips by itself (posture leans, then move reaches); a press with another finger than "
           "the index or with a held tool; a tool mechanism moved by the hand (actuate's thumb stroke is real, the tool's draw / release is the scene's symbolic rule); "
           "collisions of an upper arm with the torso, or of an arm with the legs (the hands are solid for each other, for the other forearm, the torso and the head); in-hand re-gripping as a control (the 'fingers' control "
           "moves joints, nothing more); pressing a tool's button with the thumb of the hand that holds the tool; tools that are squeezed "
           "(tweezers, tongs) were not tried.")


def _shape_lines():
    out = []
    for k, v in S.SPEC.shapes.items():
        a = v["aperture_max_m"]
        op = "no opening: leave value out" if a is None else f"largest opening {a:g} m" + (f" between the thumb pad and the {' and '.join(S.OPPOSING[k])} pad" + ("s" if len(S.OPPOSING[k]) > 1 else ""))
        if k == "lateral":
            op += f" (measured to the index finger's end joint, less the finger's half width {S.LATERAL_FINGER_HALF_WIDTH_M:g} m)"
        if k == "power":
            op += f"; a commanded opening below {S.APERTURE_TABLE['power'][-1]:g} m is run as that opening"
        out.append(f"- {k}: {v['what']}; {op}.")
    return "\n".join(out)


def _press_holds():
    rows = [f"force_n {f:g} -> the stroke ended at {t:g} N, the held push was {m:g} N on average and {p:g} N at most" for f, t, m, p in S.PRESS_HOLD_MEASURED["along_normal"]]
    return "; ".join(rows)


def _first_readings():
    rows = [f"{f:g} N at {v:g} m/s" for v, f in S.CONTACT_FIRST_READING_MEASURED]
    return ", ".join(rows[:-1]) + " and " + rows[-1]


def parts(info=None, *, backend="isaac") -> list:
    """The body's paragraphs for one episode.  info is not used yet (the host's stations and objects come with the state)."""
    g = S.GRASP_POINT["right"]
    p, t = S.PINCH_POINT_IN_PALM["pinch"], S.PINCH_POINT_IN_PALM["tripod"]
    P, HL, FP = S.POSTURE, S.HIP_LEAN_MEASURED, S.FAR_POINT_MEASURED
    A, W, T = S.ARC_MEASURED, S.SWIRL_MEASURED, S.TOOL_MEASURED
    TS, TP, PH = T["spatula"], T["pipette"], S.PRESS_HOLD_MEASURED
    out = [
        ROBOT.format(stand=S.PELVIS_STAND_M, squat=S.PELVIS_SQUAT_M),
        FRAME.format(toe=S.FOOT_X_M[1], heel=-S.FOOT_X_M[0], yaw=C.ANGLE_BOUNDS["yaw_deg"], pitch=C.ANGLE_BOUNDS["pitch_deg"], roll=C.ANGLE_BOUNDS["roll_deg"]),
        HANDS.format(gx=g[0], gy=g[1], gz=g[2], gr=list(g), rr=S.GRASP_REF_RADIUS_M, below=S.HAND_BELOW_GRASP_POINT_M, tout=S.THUMB_OUT_OPEN_POWER_M,
                     pinch=list(p), tripod=list(t), dz=round(p[0] - g[0], 3), dx=round(p[2] - g[2], 3), ds=S.APERTURE_DS, shapes=_shape_lines()),
        OBS.format(nf=len(S.FINGER_LIMIT_RAD), touch=S.TOUCH_N, sup=S.HOLD_SUPPORT_N, nj=S.N_JOINTS, gk=S.GRIP_KEEP_FINGERS),
        CONTROLS.format(pu0=S.PUSH_RANGE_N[0], pu1=S.PUSH_RANGE_N[1], pwait=S.PUSH_WAIT_S, ld=S.LOAD_STOP_N, ko=S.KEEP_ORIENTATION_MAX_DEG, cdt=S.CONTROL_DT_S, sub=S.SUBSTEPS, pdt=S.PHYSICS_DT_S, mdef=C.MOVE_STEPS_DEFAULT, mmax=C.MOVE_STEPS_MAX, fv=S.FREE_V_MS, fw=S.FREE_W_DEGS,
                        hv=S.HELD_V_MS, hw=S.HELD_W_DEGS, wc=S.IK_WAIST_COST, herr=S.MOVE_HELD_ERR_MEASURED[0], hrot=S.MOVE_HELD_ERR_MEASURED[1], lagm=S.REF_LAG_M * 1e3, lagd=S.REF_LAG_DEG, share=S.GRIP_EFFORT_SHARE, ptouch=S.PRESS_TOUCH_N, ptol=S.IK_PLAN_TOL_M * 1e3, prot=S.IK_PLAN_TOL_DEG, pos=S.POS_TOL_M * 1e3,
                        rot=S.ROT_TOL_DEG, jend=S.JOINT_END_RAD, np=S.NO_PROGRESS_M * 1e3, nps=S.NO_PROGRESS_STEPS, fb=S.IK_FEEDBACK, fs=S.FINGER_SPEED_RADS,
                        lead=S.GRIP_LEAD_RAD, stall=S.FINGER_STALL_RADS, stalln=S.FINGER_STALL_STEPS, ftol=S.FINGER_TOL_RAD, hsteps=S.HAND_STEPS_MAX,
                        otol=S.HAND_OPENING_TOL_M * 1e3, hlo=P["height_m"][0], hhi=P["height_m"][1], llo=P["lean_deg"][0], lhi=P["lean_deg"][1], wl=S.POSTURE_WAIST_LEAN_MAX_DEG, hl=S.HIP_LEAN_MAX_DEG,
                        slack=S.HIP_LEG_SLACK_M, cin=S.HIP_COM_INSIDE_M, res=S.HIP_BALANCE_RESERVE_M, hdrop=HL["lowered_m"], hback=HL["back_m"], hback1=HL["back_1l_m"],
                        hfeet=HL["feet_slip_mm"], hslip=HL["held_slip_mm"], flean=FP["lean_deg"], fbehind=FP["behind_m"], fabove=FP["above_m"], fdeep=FP["deep_m"],
                        fs0=FP["stand"]["short_at_waist_end_mm"][0], fs1=FP["stand"]["short_at_waist_end_mm"][1], fpd=FP["down_finger_pitch_deg"], fph=FP["horizontal_finger_pitch_deg"],
                        fsd=FP["stand"]["down_short_mm"], fsm=FP["stand"]["move_short_mm"], fsi=FP["stand"]["horizontal_inside_mm"], fsdi=FP["stand"]["deeper_inside_m"],
                        fsdd=FP["stand"]["deeper_down_short_mm"], fsdm=FP["stand"]["deeper_move_short_mm"], fnv=FP["near_v_m"],
                        fgap=round(S.FOOT_X_M[1] + FP["near_v_m"] - S.TUCK_X_MAX_M, 3), fn0=FP["near"]["short_at_waist_end_mm"][0], fn1=FP["near"]["short_at_waist_end_mm"][1],
                        fni=FP["near"]["inside_m"], fndi=FP["near"]["down_inside_mm"], fnmi=FP["near"]["move_inside_mm"], fnd=FP["near"]["deeper_inside_m"],
                        fno=FP["near"]["deeper_no_orientation_short_mm"], fdl=FP["deeper_lean_deg"], vslo=S.MOVE_SPEED_RANGE_M_S[0], vshi=S.MOVE_SPEED_RANGE_M_S[1], vextra=S.SLOW_MOVE_EXTRA_STEPS,
                        tlo=P["turn_deg"][0], thi=P["turn_deg"][1], slo=P["side_deg"][0], shi=P["side_deg"][1], settle=S.POSTURE_SETTLE_S, ptolm=S.POSTURE_TOL_M * 1e3, ptold=S.POSTURE_TOL_DEG, pv=S.POSTURE_V_MS, pw=S.POSTURE_W_DEGS, pa=S.POSTURE_ACC_MS2, pwa=S.POSTURE_WACC_DEGS2,
                        cx=S.CARRY_HELD_M[0], cy=S.CARRY_HELD_M[1], cz=S.CARRY_HELD_M[2], sr=S.CARRY_ARM_RAD["shoulder_roll"], sp=S.CARRY_ARM_RAD["shoulder_pitch"],
                        ex=S.CARRY_EMPTY_GRASP_M[0], ey=S.CARRY_EMPTY_GRASP_M[1], ez=S.CARRY_EMPTY_GRASP_M[2], tl=S.TUCK_LIFT_M, ts=S.TUCK_SLIP_MEASURED_MM,
                        ba=S.BASE_ACC_MS2, bwa=S.BASE_WACC_DEGS2, bs=S.BASE_SETTLE_S, h1=S.HELD_CARRY_TEST_HEIGHTS_M[0], h2=S.HELD_CARRY_TEST_HEIGHTS_M[1],
                        shift=S.PELVIS_SHIFT_AT_SQUAT_M, vlo=S.BASE_V_RANGE_M[0], vhi=S.BASE_V_RANGE_M[1], vdef=S.BASE_V_DEFAULT_M, lift=S.BASE_LIFT_M,
                        bslip=S.HELD_CARRY_SLIP_MEASURED[0], brot=S.HELD_CARRY_SLIP_MEASURED[1], bv=S.BASE_V_MS, bw=S.BASE_W_DEGS, tuck=S.TUCK_X_MAX_M, pdd=C.PRESS_DEPTH_DEFAULT_M, pdm=C.PRESS_DEPTH_MAX_M,
                        pfd=S.PRESS_FORCE_DEFAULT_N, pflo=S.PRESS_FORCE_RANGE_N[0], pfhi=S.PRESS_FORCE_RANGE_N[1], psd=C.PRESS_STANDOFF_DEFAULT_M,
                        phs=C.PRESS_HOLD_MAX_S, pok=S.PRESS_APPROACH_OK_M * 1e3, ps=S.PRESS_SPEED_MS, plag=S.PRESS_STALL_LAG_M * 1e3,
                        pns=S.PRESS_NEAR_SPEED_MS, pnm=S.PRESS_NEAR_M * 1e3, phf=S.PRESS_HOLD_FOLLOW, phg=S.PRESS_HOLD_GAIN, phs1=PH["hold_s"], phold=_press_holds(),
                        poff=PH["off_normal_deg"], poff_f=PH["off_normal"][0], poff_touch=PH["off_normal"][1], poff_mean=PH["off_normal"][2], poff_peak=PH["off_normal"][3],
                        tin0=S.TIP_INSIDE_SURFACE_MM[0], tin1=S.TIP_INSIDE_SURFACE_MM[1], tshort=S.PRESS_FLAT_FACE_SHORT_MEASURED_MM,
                        tmax=C.TURN_ANGLE_MAX_DEG, tsd=C.TURN_SPEED_DEFAULT_DEGS, tslo=C.TURN_SPEED_RANGE_DEGS[0], tshi=C.TURN_SPEED_RANGE_DEGS[1],
                        tdef=C.TURN_STEPS_DEFAULT, tcap=C.TURN_STEPS_MAX, hmax=C.HOLD_STEPS_MAX, thr=S.THUMB_PRESS_RAD, done=S.DONE_HOLD_S, xb=[list(b) for b in S.XYZ_BOUNDS]),
        OUTCOME.format(flag=S.CONTACT_FLAG_N),
        RULES.format(around=_ways(GM.AROUND), first=_first_readings(), gv=S.CONTACT_GENTLE_V_MS, pdt=S.PHYSICS_DT_S, fv=S.FREE_V_MS, hv=S.HELD_V_MS, ps=S.PRESS_SPEED_MS, pns=S.PRESS_NEAR_SPEED_MS, pnm=S.PRESS_NEAR_M * 1e3,
                     bpk=S.BASE_HOLD_PEAK_MEASURED_N, stop=S.CONTACT_STOP_N, wrist=S.WRIST_PITCH_EFFORT_NM, margin=S.BALANCE_MARGIN_M, fx0=S.FOOT_X_M[0], fx1=S.FOOT_X_M[1],
                     fy=S.FOOT_Y_OUTER_M, weight=S.MASS_KG * 9.81, hmom=HL["hold_moment_nm"], hmom1=HL["hold_moment_1l_nm"], lhi=P["lean_deg"][1]),
        WORK.format(bt=A["bar_m"][0], bo=A["bar_m"][1], pre=S.HANDLE_PRE_M, pv=S.HANDLE_APPROACH_V_MS, rr=S.GRASP_REF_RADIUS_M,
                    dw=A["door"]["width_m"], da=A["door"]["asked_deg"], do=A["door"]["open_deg"], db=A["door"]["back_deg"], dp=A["door"]["peak_n"],
                    ds=A["door"]["slip_mm"], dc=A["door"]["chord_deg"], wt=A["drawer"]["travel_m"], wo=A["drawer"]["out_m"], wb=A["drawer"]["back_m"],
                    wp=A["drawer"]["peak_n"], ws=A["drawer"]["slip_mm"], sm=A["sash"]["mass_kg"], sf=A["sash"]["friction_n"], st=A["sash"]["travel_m"],
                    ss=A["sash"]["short_mm"], sl0=A["sash"]["load_n"][0], sl1=A["sash"]["load_n"][1], su=A["sash"]["up_m"], sb=A["sash"]["back_m"],
                    sp=A["sash"]["peak_n"], sl=A["sash"]["slip_mm"], sk=A["sash"]["sank_mm"], lk=A["loss"]["kept_steps"], lf=A["loss"]["fingers_left"],
                    ln=A["loss"]["stop_n"], nd=W["no_orientation_tilt_deg"], nm=W["no_orientation_moves"], bml=W["bottle_ml"],
                    sc=W["circles"], sr0=W["radius_m"], m8=W["moves_per_circle"][0], m6=W["moves_per_circle"][1], m4=W["moves_per_circle"][2],
                    r8=W["turns_per_s"][0], r6=W["turns_per_s"][1], r4=W["turns_per_s"][2], p8=W["radius_mm"][0], p6=W["radius_mm"][1], p4=W["radius_mm"][2],
                    stl=W["tilt_change_deg"], ssl=W["slip_mm"], hv=S.HELD_V_MS, cap=W["cap_turns_per_s"], spl=TS["length_m"], spw=TS["width_mm"],
                    lat=list(S.LATERAL_POINT_IN_PALM), sps=TS["shift_mm"], spd=TS["shift_deg"], pl=TP["length_m"], ph0=TP["handle_mm"][0], ph1=TP["handle_mm"][1],
                    pps=TP["slip_mm"], br=T["below_rim_m"], sbk=TS["block_m"], lr=T["low"]["rest_m"], lb=T["low"]["hand_below_m"], lsl=T["low"]["lift_slip_mm"], lro=T["low"]["roll_deg"], lrl=T["low"]["lost_at_bench_gap_m"], lrn=T["low"]["kept_at_bench_gap_m"], le0=T["low"]["tip_err_mm"][0], le1=T["low"]["tip_err_mm"][1], lbk=T["low"]["back_mm"], e0=TS["tip_err_mm"][0], e1=TS["tip_err_mm"][1], hs=T["hold_s"], t0=TS["tilt_deg"],
                    f0=TP["tip_err_mm"][0], f1=TP["tip_err_mm"][1], t1=TP["tilt_deg"], b0=TS["back_mm"], b1=TP["back_mm"], ls=TS["lower_step_mm"],
                    lv=TS["lower_v_ms"], tn=TS["touch_n"], dg=TS["drag_mm"], dv=TS["drag_v_ms"], dgd=TS["drag_done_mm"], dn0=TS["drag_n"][0], dn1=TS["drag_n"][1],
                    dcs=TS["drag_contact_share"], btr=T["button"]["travel_mm"], bp=T["button"]["pressed_mm"], az=T["button"]["axis_z_m"], tz=T["button"]["thumb_z_min_m"]),
        NOT_YET,
    ]
    if not str(backend).startswith("isaac"):
        out.insert(0, "This text describes the body as it runs in the Isaac simulator; no other backend implements it.")
    return out


# ------------------------------------------------------------------------------------------------------ the short form
# What a small-context model is shown by default (rua/host2/manual.py serve(form="short"); RUA_MANUAL=full shows parts() above): the G1-D's short form
# (bodies/unitree_g1d_dex3/manual.py) said for this body, the same controls in the same words where they do the same.  Numbers: numbers_short().
ROBOT_SHORT = (
    "Robot: Unitree H2 Plus, a humanoid with two legs, a waist that turns, leans forward and leans sideways, two arms of 7 joints and two hands with a "
    "thumb and four fingers. It neither walks nor balances by itself: the pelvis is held, 'base' puts the robot somewhere else and 'posture' lowers it. It "
    "collides with everything except itself.\n"
    "Frame: every position is in the ACTION FRAME, in metres: origin on the floor midway between the ankles, x forward, y left, z up. It moves and turns "
    "with the feet only (after a base call every other thing has new coordinates). The toes are at x {front:.2f}.\n"
    "Where a hand is: its xyz, in the state and in every call, is its GRIP POINT, the place where a thing is when the hand closes on it: where the "
    "pads meet (pinch, tip, tripod, nip, lateral), between the thumb and the four fingers in front of the palm (power, open, hook, point). It "
    "goes with the shape: another shape has it up to {gp_far:.0f} mm elsewhere, the state shows where; a hand that came in one shape and closes in another closes beside the thing by that much.\n"
    "How a hand is turned: fingers = the way the fingers point, palm = the way the palm faces: 'forward', 'back', 'left', 'right', 'up', 'down', two of "
    "them ('forward-down') or a vector [x, y, z]. One left out: the hand turns no further than the other one needs. Both left out: it stays as it "
    "is. The same as angles: yaw_deg, pitch_deg, roll_deg (R = Rz(yaw) Ry(pitch) Rx(roll)); all 0 = fingers forward, palm down; pitch 90 = fingers "
    "down, palm back (pitch -90 = fingers UP); roll 90 = palm left, roll -90 = palm right; yaw turns about the vertical, + to the left. An angle given beside fingers / palm takes the place of theirs. With a thing in the hand, words that already say how the hand is turned (as the state has it) keep its turn exactly; words that differ from it only in the heading turn it about the vertical only, so how the thing leans stays. The wrist bends only {wp:.0f} deg up or down and {wy:.0f} deg sideways, so the forearm has to come from about where the fingers point away "
    "from: with the palm sideways and the fingers level a hand does not get below z {side_low:.2f} while the robot stands upright (lowering the pelvis lowers that by as much).\n"
    "At the start of a step, after a walk, both hands are open in front of the chest, normally at x {ready_x:.2f}, y +-{ready_y:.2f}, z {ready_z:.2f} (the "
    "state shows where they are). Tucked arms have the elbows drawn back and the hands at x {tuck_x:.2f}, y +-{tuck_y:.2f}, z {tuck_z:.2f}."
)
HANDS_SHORT = (
    "Hand shapes: power (four fingers and the thumb wrap a thing against the palm; opens to {ap_power:.0f} mm), pinch (thumb pad against the index pad, the other "
    "fingers straight; opens to {ap_pinch:.0f} mm), tripod (thumb pad against the index and middle pads; {ap_tripod:.0f} mm), tip (as pinch, the other three fingers "
    "folded away; {ap_tip:.0f} mm), nip (only the very tips of thumb and index finger, 4 mm of them reach past what they hold; {ap_nip:.0f} mm), lateral (thumb pad against the "
    "side of the curled index finger, as a key is held; {ap_lateral:.0f} mm), point (index finger straight), open (flat), hook (the fingers bent square at their middle joint, "
    "{hook_t:.0f} mm thick there and {hook_d:.0f} mm deep: goes behind a bar).\n"
    "In nip, over the last 20 mm of opening the thumb's tip moves only 3 mm: the index finger closes onto it (in pinch and tip both pads move, 10 and 9 mm). In all "
    "of pinch, tip, tripod and nip the pads close along the hand's own forward direction, the thumb from the wrist's side: palm "
    "down with pitch {lv0:.0f} .. {lv1:.0f} that line is level (within {lvd:.0f} deg) and the fingertips are the lowest points of the hand, {ab0:.0f} .. {ab1:.0f} mm below what they hold; "
    "with the fingers straight down the idle fingers hang {past_pinch:.0f} mm (pinch), {past_tripod:.0f} mm (tripod), {past_nip:.0f} mm (nip) or {past_tip:.0f} mm (tip) lower than the pads. Room a fully "
    "open hand needs under its grip point, in mm: palm down {lo_power_down} (power: the thumb is lowest), {lo_tripod_down} (tripod), {lo_tip_down} (tip), {lo_nip_down} (nip); palm sideways {lo_power_side}, "
    "{lo_tripod_side}, {lo_tip_side}, {lo_nip_side} (the little finger's edge); fingers down {lo_power_point}, {lo_tripod_point}, {lo_tip_point}, {lo_nip_point}.\n"
    "Holding is friction, nothing is attached: 'holding' in the state names a thing while the thumb and one more finger press on it with more than "
    "{touch:g} N and nothing else carries it."
)


def _ways(t) -> str:
    """The G1-D's words about ways around things (HOST2_MOVE_AROUND, rua/bodies/_twohand/around.py) for this body: a posture that moves the pelvis is not planned here."""
    from rua.bodies._twohand.around import on

    s = t[bool(on())]
    for a, b in (("a posture that does not keep the hands", "a posture that only turns or leans the waist and does not keep the hands"),
                 ("A posture that keeps the hands, turn and press", "Any other posture, turn and press")):
        s = s.replace(a, b)
    return s.rstrip() + GM.short_words() + " " * (len(s) - len(s.rstrip()))


CONTACT_SHORT = (
    "{ways} A motion stops with reason contact when the outside force on a hand with its forearm or on any "
    "other link grows by more than {stop:.0f} N{felt}; the outcome says which link met what, where, and how hard. The faster the harder: straight fingertips coming down on "
    "a bench read {c_fast_n:.0f} N at {c_fast_v:.2f} m/s and {c_slow_n:.0f} N at {c_slow_v:.2f} m/s.\n"
    "Balance: the centre of mass of the robot and of what it holds has to stay {margin_mm:.0f} mm inside the outline of the feet (x {fx0:.2f} .. {fx1:.2f}): a reach or a lean that "
    "breaks this is refused WOULD_TIP, one that gets there on the way stops with reason balance."
)
CONTROLS_SHORT = {
    "move": "the hand's grip point goes to xyz while the hand turns to fingers / palm (or the angles). use: 'whole' (default) = arm + waist, 'arm' = the arm alone; {arm_first}"
            "the pelvis stays where it is (posture lowers it). speed_m_s {sp0:.2f} .. {sp1:.2f} (default: {fv:.2f}, holding something {hv:.2f}). push_n ({pu0:.0f} .. {pu1:.0f} N, for a wanted "
            "contact: a door, a sash, a valve): the hand presses with up to that force and waits while the thing gives; it stops with contact when the thing has not given "
            "for {pw:g} s. A pose the hand misses by less than 50 mm: it goes as near as it gets (end_of_reach). Refused IK_UNREACHABLE when it is further off (nothing moves; ik_best_mm and ik_best_xyz say how near it gets) or WOULD_TIP. Ends: "
            "reached (within {pos:.0f} mm, {rot:.0f} deg); stopped: contact, goal_inside, in_the_way, joint_limit, no_progress, load, balance, step_cap. How far a hand gets depends on the height, the side "
            "and the hand's orientation (the facts say it for this step's things).",
    "move_both": "both grip points go to their poses, each a dict {{'xyz': .., 'fingers': .., 'palm': ..}} (or the angles), "
                 "arriving together. Otherwise as move.",
    "hand": "sets a hand shape. For power, pinch, tip, tripod, nip and lateral: value 1 = fully open, -1 = close until every finger stops on something, in between = an "
            "opening of (value + 1) / 2 x the largest; left out = it closes when something is at its grip point (the state says what), else it takes the shape open. "
            "Closing on a thing ends 'stopped: contact' (that is the normal end of a grasp); 'reached' after value -1 = closed without meeting anything. Outcome: measured_opening_m, fingers_stopped, holding.",
    "fingers": "single finger joints to angles in rad, by name without the side: q = {{'index_PIP': 0.5, ..}} (any of {finger_names}; the other three fingers as the index, the "
               "pinky also has CMC).",
    "posture": "pelvis height_m {h0:.2f} .. {h1:.2f} (the knees bend and come forward), lean_deg {l0:.0f} .. {l1:.0f} (forward +; beyond {wl:.0f} the hips lean too), turn_deg {t0:.0f} .. {t1:.0f} "
               "(left +), side_deg {s0:.0f} .. {s1:.0f} (right +); what is left out stays. The hands go with the torso; keep_hands=True keeps both where they are, keep_hands='right' (or 'left') that one alone.",
    "tuck": "brings an arm (default 'both') to the side of the body, the pose base asks for; what a hand grips stays gripped. The torso stays as it leans and is turned "
            "(posture changes that).",
    "base": "moves the robot along the front line of the station it stands at (u_m) and nearer to it or away from it (v_m = the gap between the "
            "toes and that line: {v0:.2f} is nearest, {v1:.2f} furthest away); u_m or v_m left out stays as the state shows it; yaw_deg from facing the station (default 0). A u_m larger by d puts it d "
            "further to its right, so every y in the action frame grows by d; a v_m larger by d puts it d further back, so every x grows by d. station = "
            "the name of another station of the lab takes it there. {line}{arms_in}{base_keep}",
    "press": "one fingertip push: the hand takes the point shape, the index fingertip goes to standoff_m ({ps0:.3f} .. {ps1:.2f}, default {psd:.2f}) before "
             "xyz, then along axis (a direction, the way the push goes) until it is depth_m (default {pdd:.3f}, at most {pdm:.2f}) past xyz "
             "or presses with force_n ({pf0:g} .. {pf1:g}, default {pfd:g}), holds hold_s, and goes back. xyz = the point on the face. Without an "
             "orientation the finger is laid along axis, the hand turned about it as the arm needs{press_turn}. Refused: HAND_NOT_FREE, IK_UNREACHABLE, WOULD_TIP. Ends: contact, no_contact. Outcome: touched {{link, "
             "object, at}}, depth_m (past the first touch), peak_force_n.",
    "turn": "turns the hand by angle_deg about axis (a direction; + = right-handed) through the point center (default its grip point), "
            "with that arm and the waist, at speed_deg_s ({ts0:.0f} .. {ts1:.0f}, default {tsd:.0f}); push_n as in move. It is not "
            "refused beforehand: it runs as far as the joints allow. regrip=True (up to {trg:.0f} deg; the arm alone): for what the hand grips; where the arm's reach ends the hand opens, "
            "swings back, grips again and goes on. Refused then: NOT_GRIPPING; ends also: grip_lost. Outcome: turned_deg, grips, arc_deg (how far this hand can turn from there, each way), and for a cap the "
            "thread's own count, cap_count_deg of cap_needed_deg.",
    "actuate": "the thumb pushes once on the tool the hand holds: action 'draw' or 'release'; what the tool then does is the lab's tool rule. Refused "
               "NO_TOOL_PLAN when this step has no tool.",
    "hold": "keeps everything still for steps of {dt_ms:.0f} ms (at most {hmax}).",
    "done": "ends the step; it is judged {done_s:g} s later.",
}


def ready_hands() -> dict:
    """Where the hands wait after a walk (rua/host2/bodies.py: H2Plus.READY_*, the first choice; a thing in the way or in the hand lowers or raises them)."""
    from rua.host2.bodies import H2Plus

    (x, y), z = H2Plus.READY_XY_M[0], H2Plus.READY_Z_M[0]
    return {"ready_x": x, "ready_y": y, "ready_z": z}


def numbers_short() -> dict:
    """The numbers of the short form, by placeholder name (all from spec.py, the contract, the reach table and the adapter's ready posture)."""
    import json
    from pathlib import Path

    P, mm = S.POSTURE, 1000.0
    rows = dict(S.CONTACT_FIRST_READING_MEASURED)
    fast, slow = max(rows), S.CONTACT_GENTLE_V_MS
    tab = json.loads((Path(__file__).with_name("reach_table.json")).read_text())
    low = min(z for z, r in zip(tab["z_m"], tab["max_x_m"]["side"]) if any(v is not None for v in r))
    past = S.IDLE_FINGERS_PAST_PADS_M
    return dict(
        front=S.FOOT_X_M[1], gp_far=max(math.dist(a, b) for a in points().values() for b in points().values()) * mm, wp=S.WRIST_RANGE_DEG["pitch"], wy=S.WRIST_RANGE_DEG["yaw"], side_low=low, **ready_hands(),
        tuck_x=S.CARRY_EMPTY_GRASP_M[0], tuck_y=S.CARRY_EMPTY_GRASP_M[1], tuck_z=S.PELVIS_STAND_M + S.CARRY_EMPTY_GRASP_M[2],
        **{f"ap_{k}": S.APERTURE_TABLE[k][0] * mm for k in ("power", "pinch", "tripod", "tip", "nip", "lateral")}, hook_t=S.HOOK_BENT_M[0] * mm, hook_d=S.HOOK_BENT_M[1] * mm,
        **{f"lo_{k}_{b}": v[w] for k, v in CLOSING.LOW_MM.items() for b, w in (("down", "palm down"), ("side", "palm sideways"), ("point", "pointing down"))}, lv0=S.PADS_LEVEL_PITCH_DEG[0], lv1=S.PADS_LEVEL_PITCH_DEG[1],
        lvd=S.PADS_LEVEL_DEG, ab0=S.PADS_ABOVE_TIPS_M[0] * mm, ab1=S.PADS_ABOVE_TIPS_M[1] * mm, past_pinch=past["pinch"] * mm, past_tripod=past["tripod"] * mm, past_nip=past["nip"] * mm,
        past_tip=past["tip"] * mm, touch=S.TOUCH_N,
        stop=S.CONTACT_STOP_N, c_fast_v=fast, c_fast_n=rows[fast], c_slow_v=slow, c_slow_n=rows[slow], margin_mm=S.BALANCE_MARGIN_M * mm, fx0=S.FOOT_X_M[0], fx1=S.FOOT_X_M[1],
        sp0=S.MOVE_SPEED_RANGE_M_S[0], sp1=S.MOVE_SPEED_RANGE_M_S[1], fv=S.FREE_V_MS, hv=S.HELD_V_MS, pu0=S.PUSH_RANGE_N[0], pu1=S.PUSH_RANGE_N[1], pw=S.PUSH_WAIT_S, pos=S.POS_TOL_M * mm, rot=S.ROT_TOL_DEG,
        finger_names=", ".join(k for k in S.FINGER_LIMIT_RAD if k.split("_")[0] in ("thumb", "index")), h0=P["height_m"][0], h1=P["height_m"][1], l0=P["lean_deg"][0], l1=P["lean_deg"][1],
        wl=S.POSTURE_WAIST_LEAN_MAX_DEG, t0=P["turn_deg"][0], t1=P["turn_deg"][1], s0=P["side_deg"][0], s1=P["side_deg"][1], v0=S.BASE_V_RANGE_M[0], v1=S.BASE_V_RANGE_M[1], tuck=S.TUCK_X_MAX_M,
        trg=C.TURN_REGRIP_MAX_DEG, ps0=C.PRESS_STANDOFF_RANGE_M[0], ps1=C.PRESS_STANDOFF_RANGE_M[1], psd=C.PRESS_STANDOFF_DEFAULT_M, pdd=C.PRESS_DEPTH_DEFAULT_M, pdm=C.PRESS_DEPTH_MAX_M,
        pf0=S.PRESS_FORCE_RANGE_N[0], pf1=S.PRESS_FORCE_RANGE_N[1], pfd=S.PRESS_FORCE_DEFAULT_N, ts0=C.TURN_SPEED_RANGE_DEGS[0], ts1=C.TURN_SPEED_RANGE_DEGS[1], tsd=C.TURN_SPEED_DEFAULT_DEGS,
        dt_ms=S.CONTROL_DT_S * mm, hmax=C.HOLD_STEPS_MAX, done_s=S.DONE_HOLD_S)


def points(verb_class=None) -> dict:
    """{shape: the grip point seen from the point the body's move places}, left hand, hand frame (the right hand is its mirror image): what the
    session adds to every hand position the model reads or gives (rua/host2/hand_words.py)."""
    p = {k: CLOSING.grip_from_point(k) for k in ("open", "power", "pinch", "tip", "tripod", "nip", "lateral")}
    if verb_class in THIN and os.environ.get("HOST2_RARE_FACTS", "0") == "1":         # as the first body's: where the closed tips meet
        p["nip"] = list(CLOSING.shut_at("nip", THIN[verb_class]))
    return p


THIN = {"connect": 3.2, "disconnect": 3.2, "scrape": 0.6}      # mm: what the tips of nip hold in these verbs (the gas tube's end, the spatula's rod); GRIP_M is for 12 mm, 7 mm beside it


ARMS_IN = {False: "Refused ARMS_NOT_CLEAR while a hand or what it holds is more than {tuck:.2f} m in front of the ankles: arms tucked, torso upright and not turned.",
           True: "The arms are tucked and the torso set upright first, by itself (a hand or what it holds may be at most {tuck:.2f} m in front of the ankles); "
                 "ARMS_NOT_CLEAR when they do not come in."}
CLASS_SHORT = {                          # facts of this hand that only these kinds of step need (measured by driving the steps by hand: rl_lab/doable/unitree_h2plus.json)
    "door": "Measured with this hand: the fingertips bent by the hook shape went all four behind a bar 16 mm thick that stands 27 mm off its panel, the hand level "
            "or tilted 9 deg up, with its grip point 17 mm past the bar; at the bar's end, where its post is, they stay in front of it. The hook does not form while "
            "the fingers press on the panel. 'holding' reads null for a hooked handle. The end of a door's travel gives no contact stop.",
    "uncap": "Measured with this hand: a tripod closed onto a 58 mm cap with the value of 53 mm turned the cap by 68 to 99 % of its own turn; closed as far as it goes, by "
             "21 %, and the free bottle turned with it. Palm down with the fingers 35 to 45 deg down it turns about the vertical by 360 to 460 deg in one grip with the cap "
             "0.38 to 0.44 m in front of the ankles, by 160 to 180 deg at 0.57 m. A bottle of 100 ml moved 5 to 9 mm on the bench at each new grip. A nip on a vial's 20 mm "
             "cap alone turned it by 45 to 52 deg in strokes of 54 deg; turned about the hand's point instead of the cap's axis the vial leaned 13 deg after two strokes.",
    "pipette": "A pipette in the hand turns with the hand: it stays as upright as it is while fingers and palm keep pointing the same way (or the hand turns about the "
               "vertical).\n"
               "Measured with this hand: a tripod closed to its end round the handle of a pipette in its stand, palm forward and fingers to the side, leaned it 6 deg "
               "(its tip went 24 mm); it then stayed as it was in the hand over a whole use, within 3 mm. With the thumb below, the folded fingers of tip lie up to 40 mm above "
               "its pads on the palm's side and meet what stands there; in tripod the ring and little finger stay straight, 40 and 60 mm above the pads.",
}
CLASS_SHORT["recap"] = CLASS_SHORT["uncap"]
CLASS_SHORT["part"] = CLASS_SHORT["door"]


def short(verb_class=None) -> dict:
    """{"robot": text, "controls": {control: meaning}, "points": {shape: offset}}: the short manual ; verb_class: the facts of the hand that this kind of step needs are added."""
    from rua.host2 import shape_place as SPL                 # (HOST2_SHAPE_KEEPS_PLACE)

    from .._twohand import keep_loose                         # (HOST2_KEEP_LOOSE)
    from . import basekeep
    n = numbers_short()
    from ..unitree_g1d_dex3 import thing_felt
    n.update(arm_first=ARM_FIRST_WORDS if arm_first() else "", felt=thing_felt.manual())      # (HOST2_THING_FELT)
    n.update(line=GM.LINE_WORDS if os.environ.get("HOST2_LINE_WORDS", "0") == "1" else "")
    n.update(press_turn=GM.PRESS_TURN_WORDS if os.environ.get("HOST2_PRESS_TURN", "0") == "1" else "")
    n.update(arms_in=ARMS_IN[os.environ.get("HOST2_MOVE_AROUND", "0") == "1"].format(**n), ways=_ways(GM.WAYS_SHORT), base_keep=basekeep.MANUAL + keep_loose.manual() if basekeep.on() else "")
    return {"robot": "\n".join(t.format(**n) for t in (SPL.words(ROBOT_SHORT, "a hand that came in one shape and closes in another closes beside the thing by that much."), HANDS_SHORT, CONTACT_SHORT) + ((CLASS_SHORT[verb_class],) if verb_class in CLASS_SHORT else ())), "controls": {c: t.format(**n) for c, t in CONTROLS_SHORT.items()},
            "points": points()}
