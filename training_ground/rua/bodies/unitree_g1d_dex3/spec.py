"""Spec of the Unitree G1-D + Dex3-1 body for the two-handed action contract (rua/bodies/_twohand/contract.py), and every number
session.py and manual.py share.  Standard library only (importable without Isaac).

Where a number comes from is said on its line:
  URDF      model/g1_d_with_dex3_1.urdf (Unitree's unitree_ros files; rua/tests/test_body_unitree_g1d_dex3.py compares)
  mesh      bounds of the vendor STL of that link
  measured  checks/primitives_check.py in the simulator (PhysX CPU, 1/120 s), result in checks/primitives_result.json
  earlier   checks/smoke_result.json / checks/reach_bench.json of this body
  ours      a choice of this pack, not a Unitree number
"""
from __future__ import annotations

import math
import os

from .._twohand.contract import Spec

NAME = "unitree_g1d_dex3"
DT = 1.0 / 120.0                       # ours: one physics step; every "step" of the contract is one of these

# ---------------------------------------------------------------------------------------------------------------- geometry
FLOOR_BELOW_ORIGIN_M = 0.1114          # earlier (smoke a_rest): the floor is this far below the AGV_link origin when the robot stands
CHASSIS_FRONT_X_M = 0.2727             # mesh: AGV_link.STL max x
CHASSIS_HALF_LENGTH_M = 0.269          # mesh: AGV_link.STL is 0.538 long (model/reach_envelope.json chassis_box_m)
CHASSIS_HALF_WIDTH_M = 0.2625          # mesh: AGV_link.STL is 0.525 wide
GRASP_X_M = 0.09                       # ours (same as model/reach.py and the reach checks): the grasp point on the palm link's +x axis
PALM_FACE_M = 0.0203                   # mesh: the palm's inner face is this far from the palm link's x axis (left: y = -0.0203, right: +0.0203)
FINGERTIP_X_M = 0.1755                 # URDF + mesh: the straight index / middle tip along the palm's x (0.0777 + 0.0458 + 0.052)
TIP_IN_DISTAL = (0.052, 0.0, 0.0)       # the fingertip point in the distal link's frame (<side>_hand_index_1_link / _middle_1_link): on the link's x axis at
                                        # the end of its URDF mesh (dex3_1 *_1_link.STL: farthest vertex x 0.0520 at y +-0.0028; the surface on the axis itself
                                        # is at x 0.0511).  The Dex3-1 URDF has no fingertip frame; this is the point a press puts on the key (session press).
FINGER_Z_M = 0.0285                    # URDF: the index finger is at palm z = +0.0285, the middle finger at -0.0285
FRAME_ORIGIN = "the point of the floor under the origin of AGV_link (the chassis), x along the chassis' forward axis, z up"

# Hand orientation.  yaw = pitch = roll = 0 means: palm facing down, fingers pointing forward (+x of the action frame), for both
# hands.  R_hand = Rz(yaw) Ry(pitch) Rx(roll).  The hand frame H that this R describes has x = along the fingers, z = out of the
# back of the hand, y = z cross x.  The palm link's own axes in H (URDF: the fingers of the left hand curl towards the palm link's
# -y, those of the right hand towards +y; the index finger is on +z of both palm links) - columns = palm x, y, z written in H:
PALM_IN_HAND = {"left": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),      # rows of the matrix M with R_palm = R_hand . M
                "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))}
# so: left  palm y = hand +z (back of the hand), left  palm z = hand -y;   right palm y = hand -z (palm side), right palm z = hand +y

# ---------------------------------------------------------------------------------------------------------------- joints (URDF)
COLUMN_JOINTS = ("LZ_mt_Joint", "LZ_it_Joint")
COLUMN_STAGE_M = 0.21                  # URDF: each stage 0 .. 0.21 m
COLUMN_STAGE_SPEED_MS = 0.05           # URDF <limit velocity> of each stage
WAIST_PITCH_JOINT, WAIST_YAW_JOINT = "Yaw_Joint", "torso_Joint"          # vendor naming: "Yaw_Joint" is the forward lean
WAIST_PITCH_RAD = (-0.04363, 2.3562)   # URDF
WAIST_YAW_RAD = (-2.7053, 2.7053)      # URDF
ARM_JOINT_SUFFIXES = ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint", "wrist_roll_joint",
                      "wrist_pitch_joint", "wrist_yaw_joint")
ARM_LIMITS_RAD = {                     # URDF
    "left": ((-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.972222054, 1.972222054),
             (-1.614429558, 1.614429558), (-1.614429558, 1.614429558)),
    "right": ((-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.972222054, 1.972222054),
              (-1.614429558, 1.614429558), (-1.614429558, 1.614429558))}
ARM_EFFORT_NM = (25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0)                  # URDF
FINGER_ORDER = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
FINGERS = {"thumb": ("thumb_0", "thumb_1", "thumb_2"), "index": ("index_0", "index_1"), "middle": ("middle_0", "middle_1")}
FINGER_LIMITS_RAD = {                  # URDF
    "left": {"left_hand_thumb_0_joint": (-1.04719755, 1.04719755), "left_hand_thumb_1_joint": (-0.61086523, 1.04719755),
             "left_hand_thumb_2_joint": (0.0, 1.74532925), "left_hand_index_0_joint": (-1.57079632, 0.0),
             "left_hand_index_1_joint": (-1.74532925, 0.0), "left_hand_middle_0_joint": (-1.57079632, 0.0),
             "left_hand_middle_1_joint": (-1.74532925, 0.0)},
    "right": {"right_hand_thumb_0_joint": (-1.04719755, 1.04719755), "right_hand_thumb_1_joint": (-1.04719755, 0.61086523),
              "right_hand_thumb_2_joint": (-1.74532925, 0.0), "right_hand_index_0_joint": (0.0, 1.57079632),
              "right_hand_index_1_joint": (0.0, 1.74532925), "right_hand_middle_0_joint": (0.0, 1.57079632),
              "right_hand_middle_1_joint": (0.0, 1.74532925)}}
FINGER_EFFORT_NM = 1.4                 # URDF (thumb_0: 2.45)
# "curl" coordinates of a hand shape: (thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1), the same numbers for both
# hands, + = closing.  The joint angle is curl * CURL_SIGN[side]: the two hands are mirror images, so the joints about the palm's z
# change sign and thumb_0 (about the palm's y: + swings the thumb towards the middle finger) does not.
CURL_SIGN = {"left": (1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0), "right": (1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)}
TUCKED_ARM_RAD = {"left": (0.0, 0.15, 0.0, 1.2, 0.0, 0.0, 0.0), "right": (0.0, -0.15, 0.0, 1.2, 0.0, 0.0, 0.0)}      # sim/cfg.py TUCKED

# ---------------------------------------------------------------------------------------------------------------- hand shapes (ours)
# A shape is a straight line in curl coordinates from "open" (t = 0) to "closed" (t = 1).  The opening is the distance from the
# thumb pad to the point midway between the index pad and the middle pad (PAD_POINTS, in the distal links).  "aperture": (t, opening)
# pairs from the URDF kinematics (kin.py) up to the t where the opening is smallest; checks/primitives_check.py section c compares
# them with the simulator.  A value between -1 and 1 asks for the opening (value + 1) / 2 * aperture_max_m and is turned into t by
# linear interpolation in this table; value -1 runs t to 1 (every finger closes until it stops).
PAD_POINTS = {"thumb": ("thumb_2", (0.0088, -0.035, 0.0)), "index": ("index_1", (0.035, -0.0088, 0.0)),
              "middle": ("middle_1", (0.035, -0.0088, 0.0))}      # left hand, link frame (mesh: on the inner face); right hand: y negated
TIP_POINTS = {"index": ("index_1", (0.052, 0.0, 0.0)), "middle": ("middle_1", (0.052, 0.0, 0.0)),
              "thumb": ("thumb_2", (0.0, -0.052, 0.0))}           # left hand, link frame (mesh: the far end); right hand: y negated
SHAPES = {
    "open": {"what": "flat hand: fingers straight, thumb leaning back, away from the fingers",
             "open": (0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0), "closed": None, "aperture": None},
    "power": {"what": "the two fingers and the thumb wrap an object against the palm (a bottle, a handle, a bar)",
              "open": (0.0, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0), "closed": (0.0, 1.047, 1.745, 1.5708, 1.745, 1.5708, 1.745),
              "aperture": ((0.0, 0.1767), (0.0719, 0.1569), (0.1438, 0.1346), (0.2156, 0.1109), (0.2875, 0.0866), (0.3594, 0.0629),
                           (0.4313, 0.0407), (0.5031, 0.0219), (0.575, 0.012))},
    "pinch": {"what": "the thumb pad against the index and middle pads (the thumb between the two), away from the palm",
              "open": (0.0, -0.45, 0.6, 0.35, 0.6, 0.35, 0.6), "closed": (0.0, 0.4225, 0.876, 1.559, 0.6, 1.559, 0.6),
              "aperture": ((0.0, 0.1257), (0.1, 0.1105), (0.2, 0.0947), (0.3, 0.0786), (0.4, 0.0623), (0.5, 0.0462), (0.6, 0.0302),
                           (0.7, 0.0148), (0.8, 0.0002))},
    "tip": {"what": "the thumb pad against the index pad alone, the middle finger folded away (a thin or small thing: in pinch and power the thumb "
                    "closes between the two fingers, whose free gap is 31 mm)",
            "open": (-0.5, 0.505, 0.0, 0.75, 0.6, 1.5708, 1.745), "closed": (-0.5, 0.895, 0.0, 1.11, 0.6, 1.5708, 1.745),
            "aperture": ((0.0, 0.0506), (0.1, 0.045), (0.2, 0.0395), (0.3, 0.034), (0.4, 0.0286), (0.5, 0.0234), (0.6, 0.0184), (0.7, 0.014),
                         (0.8, 0.0104), (0.9, 0.009))},
    # solved on the vendor's fingertip meshes: over the whole range the two tips face each other, both surfaces square to the line
    # between them, and only 5 mm of them reach past the contact (a vial's cap is 6.5 mm tall; pads further up touch the glass below it)
    "nip": {"what": "the very tips of the thumb and the index finger meet, the middle finger straight out of the way; only 5 mm of the tips reach past "
                    "what they hold (a small cap, a thing with something right below it)",
            "open": (-0.677, 0.040, 1.340, 0.143, 1.710, 0.0, 0.0), "closed": (-0.526, 0.459, 0.736, 0.973, 1.106, 0.0, 0.0),
            "aperture": ((0.0, 0.0465), (0.1818, 0.0385), (0.3636, 0.0296), (0.5309, 0.0209), (0.6364, 0.0151), (0.6945, 0.0119),
                         (0.7636, 0.0080), (0.8364, 0.0038), (0.8950, 0.0002))},
    "point": {"what": "index finger straight, middle finger curled, thumb folded over it (the shape press uses)",
              "open": (0.9, 0.8, 1.0, 0.0, 0.0, 1.5708, 1.745), "closed": None, "aperture": None},
    # bent square (was 0.5 + 1.6 rad: 46 mm deep, it did not go behind any door bar of the labs, which leave 27 mm)
    "hook": {"what": "both fingers straight, then bent square at their second joint, thumb leaning back: to go behind a bar, a bail or an edge and pull. "
                     "The bent ends are 18 mm thick, their middle 34 mm ahead of the hand's point, and reach 50 mm to the palm's side",
             "open": (0.0, -0.3, 0.0, 0.0, 1.5708, 0.0, 1.5708), "closed": None, "aperture": None},
}
# "tip" (ours): found on the URDF model with the finger links' convex hulls (= the colliders) against a standing cylinder: with the
# palm 15 deg below level the two pads meet it at the same height, below a small vial's cap, and for 6 .. 36 mm across the two contact normals
# miss being opposite by under 14 deg (needed friction 0.12; a pad pinch at thumb_0 -0.55 with a straight index: 33 deg measured, the vial slid out)
NIP_POINTS = {"thumb": ("thumb_2", (0.0009, -0.0491, -0.0057)), "index": ("index_1", (0.0498, -0.0015, -0.0008))}      # "nip": where the two fingertip meshes
#                                        touch a thing between them (left hand, link frame; right hand: y negated), the same within 0.2 mm over the range
SHAPE_PADS = {"nip": NIP_POINTS}       # the pad points of a shape that does not hold at PAD_POINTS
OPPOSED_PAD_M = 0.02                   # ours: in a "custom" shape the thumb faces the nearer finger alone when the other pad is this much further away
OPPOSING = {"tip": ("index",), "nip": ("index",)}         # the finger(s) the thumb pad faces in a shape; left out = index and middle.  opening and grip_xyz are taken to them
# Where a shape takes a thing standing between its fingers, hand frame (origin = the palm link, left hand; right hand: y negated).  "tip" (ours):
# the midpoint of its two PAD_POINTS is not where a thin thing is touched and it wanders 4 mm sideways and 6 mm up while the hand closes; the finger meshes
# touch a standing 11 .. 22 mm cylinder around this point.  Measured in the lab on a 2 ml vial (HOST2_FINGER_SKIN=1, two tries each), the vial's axis y mm
# beside the palm link: held 1 of 2 at 22.5, 24.0 and 30.0, 2 of 2 at 25.5, 27.0 and 28.5, straightest at 27.0 (6 and 8 deg off upright; the open hand's pad
# midpoint is at 24.9).  A shape left out: the live midpoint of the pads (Session.grip_centre)
GRIP_AT = {"tip": (0.0891, -0.0270, -0.0812)}
NIP_POINT_HAND_M = (0.0855, -0.0275, -0.072)       # URDF model (kin.py), "nip" half closed: the middle between the two tips, hand frame as in GRIP_AT (open 63, closed 76 mm below)
TIP_THUMB_BELOW_M = 0.0185             # measured (palm down): in "tip" the thumb's end is this much lower than where the pads hold (set 15 mm above a bench: 0 of 8, thumb on it)
FINGER_GAP_M = 0.031                   # URDF meshes: the free gap between the index and the middle finger, where the thumb closes in pinch and power
SLIPS_BELOW_M = {"pinch": 0.008, "power": 0.008}   # measured: a 5 mm NMR tube slips out from between the thumb and the two fingers, of the grips that had it: training rounds 1 .. 18
                                       # 0 of 22 kept (tip and nip 29 of 36), by hand at the hood clamp 0 of 6 (tip 5 of 5), also with a closing lead of 0.04 and 0.02 rad.  A 12 mm thing 1 of 1, 17 mm 4 of 7
SLIPS_BELOW_2_M = {"pinch": 0.014, "power": 0.014}   # the same with HOST2_THIN_FACT=2, run6 to 20:55: the 12 mm neck of a gas sorption tube in its rack: lifts in tip 33 of 44, in nip 4 of 8,
                                       # in pinch 0 of 27, in power 0 of 23.  Closed on nothing pinch ends with its pads 27 mm apart, power 32, tip 10, nip 6 (medians of 473, 296, 341, 256 closings)
GRIP_AT_PADS_SHAPES = ("pinch", "power", "tip", "nip", "custom")   # ours (12-21 body2): the shapes whose thumb opposes the fingers; their grip point (Session.grip_centre,
                                       # what the hand interface's grasp_w reports) is midway between the thumb pad and the opposing pad(s) (PAD_POINTS)
FINGER_RATE_RADS = 1.5                # ours: the fastest finger joint target moves at this rate in hand / fingers (URDF allows 12 rad/s)
HAND_STEPS_MAX = 360                   # ours: a hand / fingers primitive runs at most 3 s
FINGER_STOP_RADS = 0.05                # ours: a finger joint counts as standing still below this speed ...
FINGER_STOP_STEPS = 12                 # ... for this many physics steps in a row
FINGER_LAG_RAD = 0.06                  # ours: a finger "stopped short" when one of its joints stands this far from its target
FINGER_CONTACT_N = 0.3                 # ours: a finger "touches" when the contact force on its links is above this
GRIP_LEAD_RAD = 0.125                  # ours: after a close-until-stop, the target of a stopped joint is set this far beyond where it stopped
GRIP_LEAD_OF = {"tip": 0.04, "nip": 0.07}   # (nip: 12-22, a free 2 ml vial: 0.125 lost or leaned 15 .. 31 deg in 3 of 3, 0.07 held in 3 of 3; a cap: GRIP_LEAD_RAD, session._run_fingers)
                                       # ours: the same for one shape, rad.  A thin thing between two rounded pads is pushed out sideways the
                                       # harder they press.  2 ml vial, right hand: at 13 N a finger lost in 1 of 4 carries side by side and in 4 more that day,
                                       # 6 .. 23 deg off upright in the hand; at 5 N kept in 6 of 6 carries with 12 shakes each, 2 .. 7 deg off
THUMB_PRESS_RAD = GRIP_LEAD_RAD        # ours (12-21 body2): actuate's thumb stroke - thumb_1 and thumb_2 targets this much further closed and back
THUMB_PRESS_SOFT_RAD = 0.042           # ours, HOST2_STROKE_SOFT=1: a third of it.  The tool's plunger is not modelled: what the thumb goes in a plunger's travel goes, here, into the tool's
                                       # body, and it goes ACROSS the tool (measured: 0 to 1 N along it, 14 to 28 N across), against two fingers that stay: the tool turns in the pinch


def thumb_press_rad() -> float:
    """how far actuate's thumb stroke goes: HOST2_STROKE_SOFT=1 (default 0 = as before) a third as far"""
    return THUMB_PRESS_SOFT_RAD if os.environ.get("HOST2_STROKE_SOFT", "0") == "1" else THUMB_PRESS_RAD


ACTUATE_STEPS = 60                     # ours: the stroke's length in physics steps (0.5 s, the scene tool rule's ACTUATE_S: rua/isaac/tool_rua.py)
FINGER_STIFFNESS = 8.0                 # sim/cfg.py (Isaac Lab G129_CFG_WITH_DEX3_BASE_FIX): N m/rad -> the grip torque is 8 * 0.125 = 1.0 N m a joint
OPENING_TOL_M = 0.003                  # ours: hand status "reached" when the measured opening is within this of the commanded one

# ---------------------------------------------------------------------------------------------------------------- arm drives
# Stiff drives: Isaac Lab's other G1 reference (isaaclab_assets G1_INSPIRE_FTP_CFG) for all 14 arm joints, sim/cfg.py ARM_GAINS_STIFF.
# Effort limits stay the URDF's.  Unitree's own G1-D arm gains (300 / 400 N m/rad, damping 3 / 2.5, sim/cfg.py ARM_GAINS_UNITREE) were
# tried 12-18 with the carried base: this session's tuck stalled 57 mm short (rua/host2/checks/g1d_stand_carried_unitree_arm_gains.json);
# Unitree drives its arms with its own motor PD + feed-forward, not with these position servos.
ARM_STIFFNESS, ARM_DAMPING, ARM_ARMATURE = 3000.0, 100.0, 0.001
ROBOT_GRAVITY = False                  # vendor (unitree_sim_isaaclab robots/unitree_g1d.py: disable_gravity=True with the carried base)
WHEEL_BRAKE_STIFFNESS = 0.0            # vendor: wheels and casters roll freely (stiffness 0, damping 1); they do not touch the floor (BASE_MODE "carried")
WHEEL_BRAKE_DAMPING = 1.0              # vendor
WHEEL_EFFORT_NM = 8.0                  # URDF

# ---------------------------------------------------------------------------------------------------------------- move / turn
MOVE_POS_TOL_M = 0.004                 # ours (same as the one-arm body): "reached" inside this ...
MOVE_ROT_TOL_DEG = 3.0                 # ... and this,
MOVE_SETTLE_STEPS = 12                 # ... for this many physics steps in a row
FREE_V_MS, FREE_W_DEGS = 0.40, 90.0    # ours: full speed of the hand's reference along the path with empty hands
HELD_V_MS, HELD_W_DEGS = 0.15, 30.0    # ours: the same with something held in a moving hand
MOVE_SPEED_RANGE_M_S = (0.02, FREE_V_MS)   # speed_m_s of move / move_both: a cap on the grasp point's top speed (never above the two speeds above); 0.02 is the slowest measured
NO_PROGRESS_M, NO_PROGRESS_STEPS = 0.001, 60       # ours: stop when the error has not shrunk by 1 mm in 60 steps after the target stopped moving
PLAN_STEP_M, PLAN_STEP_DEG = 0.02, 4.0  # ours: a move's path is solved on the model at points this far apart before anything moves
PLAN_POS_M, PLAN_ROT_DEG, PLAN_ITERS = 0.0005, 0.2, 40        # ours: each of those points is solved to this accuracy in at most 40 rounds
JOINT_PATH_RATE_RADS = 1.2             # ours: fastest joint rate when a move swings in joint space (no straight path); half of it with something held
PATH_ACCEL_STEPS = 36                  # ours: a planned motion speeds up over 0.3 s and slows down over 0.3 s (constant acceleration)
IK_CORR_MAX_RAD = 0.5                  # ours: the most the measured-pose feedback may add to a planned joint angle
IK_GAIN = 0.15                         # ours: share of the measured pose error corrected per physics step
IK_DAMPING = 0.02                      # ours: damping of the least-squares step
IK_ARM_RATE_RADS = 2.5                 # ours: fastest arm joint target rate inside a move (URDF allows 22 .. 37 rad/s)
IK_WAIST_RATE_RADS = 0.6               # ours: fastest waist joint target rate inside a move (URDF allows 5 rad/s)
IK_TORSO_COST = {"column": 30.0, "waist_pitch": 4.0, "waist_yaw": 6.0}    # ours: how much dearer a torso joint is than an arm joint in "whole"
JOINT_END_RAD = 0.01                   # ours: a joint "stands at its end" within this of a URDF limit
IK_CHECK_POS_M, IK_CHECK_ROT_DEG = 0.002, 1.0      # ours: the pre-check (IK_UNREACHABLE) wants the model to reach the pose within these
TURN_LAG_DEG = 10.0                    # ours: a turn stops when the hand is this far behind the commanded angle
KEEP_HANDS_DRAG_M = 0.03               # ours: posture with keep_hands stops when a hand has been dragged this far
REGRIP_CENTRE = 0.05                   # ours (regrip.py): pull towards the middle of the arm joints' ranges while an arc is solved
REGRIP_JUMP_RAD = 0.5                  # ours: two neighbouring points of a solved arc are one motion only when no joint moves more than this between them
#                                        (0.15 was tried on 12-22: the GL45 uncap's arc then ended after 8 deg)
REGRIP_MIN_STROKE_DEG = 15.0           # ours: a grip that could turn less than this is not worth opening the hand for
REGRIP_OPEN_RAD = 0.20                 # ours: to swing back the thumb's and the fingers' root joints open by this much (about 18 mm at the pads)
REGRIP_SMALL_SHAPES = ("nip", "tip")   # ours: a small light thing between two fingertips (a vial's cap): a tip that arrives first pushes it over, so
REGRIP_OPEN_M = 0.016                  # ours: the tips open by this much, both along the shape's own closing curve,
REGRIP_SMALL_RADS = 0.5                # ours: at this joint rate (FINGER_RATE_RADS 1.5: 0.15 m/s at the tips)
REGRIP_SWIVEL_RADS = 1.0               # ours: joint rate of the elbow's own motion before the first stroke (the hand stays)
REGRIP_BACK_DEGS = 90.0                # ours: the open hand swings back at this rate (the turn control's own upper end)
REGRIP_GRIPS_MAX = 24                  # ours: grips one turn may take
REGRIP_TIGHTEN_RAD, REGRIP_TIGHTEN_MAX = 0.02, 8      # ours: closing again finds no grip at the first grip's finger places: the thumb's and fingers' root joints close
#                                        on by this much (about 2 mm at the pads) at a time, at most this often in one grip
REGRIP_EXTRA_STEPS = 240               # ours: steps a stretch may take beyond its planned length (settling)
REGRIP_TOL_DEG = 3.0                   # ours: a turn within this of the asked angle is done; a stroke that turned the thing by less has lost it
REGRIP_ARM_SEEDS = ((0.0, 0.15, 0.0, 1.2, 0.0, 0.0, 0.0), (-0.6, 0.3, 0.0, 1.4, -1.4, 0.0, 0.0), (-0.6, 0.5, 0.5, 1.0, -1.5, 0.5, 0.0),
                    (-1.0, 0.3, -0.5, 1.6, -1.2, -0.8, 0.0), (-0.3, 0.8, 0.8, 1.5, -1.5, 0.0, 0.6), (-1.2, 0.2, 0.0, 0.6, -1.6, 0.0, -0.8),
                    (-0.5, 0.6, -0.8, 1.8, -0.8, -1.0, 0.5), (-1.5, 0.5, 0.5, 1.8, 1.0, 0.5, 0.5))        # left arm (right: mirrored): elbow places tried
LINE_MIN_M, LINE_MIN_DEG = 0.01, 3.0     # ours: less of a push's straight line than this is not worth a motion
REGRIP_FIXED_OFF_M = 0.06              # ours: turn(regrip=True) lets go of a FIXED thing and takes it again only when it turns about a line this near (a knob, a wheel)
TURN_ARC_TOL_M = 0.03                  # ours: a turn stops ("no_progress") when the grasp point is this far off the commanded arc

# ---------------------------------------------------------------------------------------------------------------- posture
POSTURE_LEAN_DEGS = 20.0               # ours: waist pitch target rate (URDF allows 5 rad/s)
POSTURE_TURN_DEGS = 30.0               # ours: waist yaw target rate
POSTURE_HEIGHT_TOL_M = 0.002           # ours: "reached" within 2 mm ...
POSTURE_ANGLE_TOL_DEG = 0.5            # ... and 0.5 deg
POSTURE_SETTLE_S = 3.0                 # ours: time allowed after the ramp to get inside the tolerance

# ---------------------------------------------------------------------------------------------------------------- balance
BALANCE_MARGIN_M = 0.04                # ours (the "safe" level of checks/reach_bench.py): centre of mass to the support polygon's edge
BALANCE_TILT_DEG = 1.0                 # ours (the pass level of checks/reach_bench.py): chassis tilt; it stands at 0.04 deg at rest (earlier)
BALANCE_EVERY_STEPS = 4                # ours: the balance rule is evaluated every 4th physics step

# ---------------------------------------------------------------------------------------------------------------- contact
# URDF: the wrist pitch / yaw motors give 5 N m; the grasp point is 0.1775 m from the wrist pitch axis (0.046 + 0.0415 + 0.09), so
# 5 / 0.1775 = 28 N at the grasp point is all the wrist can hold.  Ours: stop at half of it.  Since 12-19 the same level stops a motion on
# the contact force of ANY link with the world (chassis, column, torso, head, shoulders, upper arms: session._contact_check), not only the arms'.
WRIST_TO_GRASP_M = 0.1775
CONTACT_STOP_N = 14.0
CONTACT_FLAG_N = 2.0                   # ours: outcome "contact" is true above this
# push_n of move / move_both / turn: how hard the ACTING arm may push in a motion whose contact is wanted (a door pulled by its handle: 12 N
# at the bar breaks the storage cabinets' leaves loose, a sash wants 11 N and its inertia).  While the outside force on that arm has changed by more
# than push_n the motion waits: the path stands still and the joint targets go back towards the measured joints (PUSH_YIELD of the lead each physics
# step), so the push falls back to push_n, then the path comes back to its speed over PUSH_WAIT_STEPS; after PUSH_WAIT_STEPS of waiting on end it
# stops with reason contact.  Every other link keeps CONTACT_STOP_N.
# Upper end, from the URDF's motors: 25 N m (shoulder, elbow) over the 0.5 m from the shoulder to
# the grasp point of a half stretched arm = 50 N; across the hand the wrist gives way at the 28 N above and the motion ends as no_progress.
PUSH_RANGE_N = (2.0, 50.0)
PRESSED_MEAN_STEPS = 8                 # ours: the contact force on an arm or link that is already pressed when a motion begins is taken as the mean of so many physics steps
PUSH_MEAN_STEPS = 6                    # ours: the push is read as the mean of the last 6 physics steps (0.05 s): one step's reading is the impulse of the
#                                        first touch (measured 12-22 on the flammables cabinet's bar at 0.1 m/s: 61 N in one step)
PUSH_WAIT_STEPS = 60                   # ours: 0.5 s
PUSH_YIELD = 0.1                       # ours: with the targets only standing still 141 N were measured on the arm at the sash's end stop (push_n 45)
CONTACT_MEAN_STEPS = 3                 # ours: holding / gripped / est_force_n read the mean of this many physics steps; the contact stop reads every step
HOLD_FINGER_N = 0.3                    # ours: "holding" wants at least this force from the thumb and from one other finger on the object ...
HOLD_SUPPORT_N = 0.3                   # ... and less than this on the object from anything that is not this robot's hands / forearms

# ---------------------------------------------------------------------------------------------------------------- press
PRESS_FORCE_RANGE_N = (0.5, 15.0)      # ours; URDF basis: 5 N m wrist / 0.263 m (wrist pitch axis to the straight index tip) = 19 N
PRESS_FORCE_DEFAULT_N = 5.0            # ours
HANDS_COLLIDE = True               # the two hands and forearms are solid for each other, the hands for torso and head (HOST2_HANDS_COLLIDE wins; 0 = they pass through each other, as before)
PRESS_TWISTS_DEG = (0.0, 45.0, -45.0, 90.0, -90.0)   # ours: twists of the hand about the pressing finger tried in this order (0 = least turning of the hand)
PRESS_STEP_M = 0.00025                 # ours: the tip target advances this far per physics step (0.03 m/s)
PRESS_TOUCH_SLOWDOWN = 0.4             # ours: ... times this once the finger touches
PRESS_NEAR_M, PRESS_NEAR_SLOWDOWN = 0.005, 0.25   # ours: ... and times this from PRESS_NEAR_M before the face point (the action's xyz) until the
#                                        first touch (0.0075 m/s), so that a stiff face is met gently
PRESS_EXTRA_TRAVEL_M = 0.01            # ours: the stroke gives up (no_contact) this far past standoff + depth
PRESS_LEAD_MAX_M = 0.006               # ours: ... but never further than this ahead of the measured tip (the push is K * lead)
PRESS_APPROACH_STEPS = 2400            # ours; 12-22 (eyes): the way to the standoff point runs to its end like a move (was 360: an ordinary one takes 530)
PRESS_APPROACH_OK_M = 0.008            # ours: the stroke starts when the approach ended within this of the standoff point
PRESS_TOUCH_N = 0.5                    # ours: the stroke's depth is counted from where the tip force first exceeds this
PRESS_HOLD_GAIN = 0.5                  # ours: K_f of the held push (session._do_press, _twohand/forcehold.py): commanded push = force_n + K_f (force_n - measured)
PRESS_HOLD_INTEGRAL = 0.1              # ours: ... and the force asked of that law moves by this share of (force_n - measured) every physics step (takes out a constant load)
PRESS_HOLD_FOLLOW = 0.05               # ours: in the hold the joint targets move this share of the way to the measured joints every physics step

# ---------------------------------------------------------------------------------------------------------------- base
BASE_V_RANGE_M = (0.02, 1.0)           # ours: distance of the chassis front from the station line
BASE_V_DEFAULT_M = 0.06                # ours (the test scene's standing distance)
BASE_POS_TOL_M = 0.01                  # ours
BASE_YAW_TOL_DEG = 0.5                 # ours
BASE_V_MAX_MS, BASE_W_MAX_DEGS = 1.0, 40.0         # speed: vendor robots/sysid/g1d.py (the real G1-D was recorded driving 0 .. 1.0 m/s; before 12-19
                                                   # ours 0.30); yaw rate: ours
BASE_ACC_MS2, BASE_WACC_DEGS2 = 0.5, 60.0          # ours
BASE_V_MIN_MS, BASE_W_MIN_DEGS = 0.0, 0.0          # ours: floor of the commanded speeds short of the goal in the driving loop (0 = none; 0.01 / 3.0 made turns stall, measured)
BASE_NEAR_KP_LIN, BASE_NEAR_KP_ANG = 8.0, 8.0      # ours (2.5 / 3.0 before): 1/s, the speed asked per metre / radian left once the
                                                   # slow-down curve (half the vendor deceleration, x 0.8) has brought the base near a way-point.
                                                   # With 2.5 / 3.0 the last 12 cm / 13 deg of EVERY leg were an exponential creep of 1.4 - 1.7 s
                                                   # (a 1 m move along a bench = 7 legs = 17.3 s, about 10 s of it creep); with 8 the curve is
                                                   # followed down to 12 mm / 2.3 deg.  The deceleration asked at the hand-over is the same for any
                                                   # gain (0.77 m/s2, 2.6 rad/s2: inside the vendor's 1.2 / 4.0), top speeds and accelerations unchanged.
BASE_TIMEOUT_S = 60.0                  # ours
BASE_LANE_V_M = 0.20                   # ours: the chassis turns only this far back from a station line (its corners are 0.376 m from its centre: mesh)
BASE_MODE = "carried"                  # vendor (unitree_sim_isaaclab action_provider_g1d_dds.py _apply_base): the base hovers BASE_HOVER_M above the
                                       # floor, its wheels and casters do not touch it, and its root velocity is written every physics step: the
                                       # commanded forward speed / yaw rate plus a pull back onto a held pose (x, y, yaw), its hover height and upright.
                                       # Physics integrates it, so an obstacle stops it; the held pose never runs ahead by more than BASE_HOLD_LEAD.
                                       # It does not tip and the arms cannot push it away.  Way: turn on the spot, drive straight, turn (a differential base).
                                       # Older modes, kept in the code:
                                       # "glide" (before 12-18) ours: "glide" = the chassis is pushed (a force and a yaw torque on the chassis link follow a ramped speed profile closed
                                       # on the true pose, the wheels' and casters' floor friction off and the casters held meanwhile; NOT driving); "relocate" =
                                       # the root pose is written in one step (what a hand holds is left behind: checks/primitives_result.json
                                       # m_base_hold_relocate); "drive" = differential drive closed on the true pose (does not settle: i_base_drive)
BASE_HOVER_M = 0.003                   # vendor: the chassis is held this far above its resting height
BASE_HOLD_GAIN = 0.5                   # vendor: fraction of the held-pose error taken out per control step (here per physics step)
BASE_HOLD_LEAD = (0.02, 0.05)          # vendor: m, rad the held pose may lead the base while it moves (blocked by an obstacle: no wind-up)
# HOST2_BASE_REAL_PUSH (_twohand/basehold.py): how hard the held base may push, from the URDF: mass of all links; inertia about the root (tipping: 19 with the
# column down and the arms in, about 40 with both out; turning 1 to 4); thrust 2 wheels x 8 N m / 0.0849 m; its weight; tipping: the weight about the casters 0.17 m out; turning: the thrust at half the track
BASE_PUSH = {"mass_kg": 71.6, "inertia_kgm2": (30.0, 2.5), "push_n": 188.0, "weight_n": 702.0, "tip_nm": 119.0, "turn_nm": 38.0}
# HOST2_ROBOT_GIVES (_twohand/robot_gives.py): on what a standing robot stands.  rim: where casters and wheels touch the floor (URDF, the casters' contact points as they stand; m, action frame);
# floor_n: along x what the wheel motors hold (BASE_PUSH push_n), along y its weight x WHEEL_FRICTION (ours: 0.5, PhysX's value; the real tyres on a lab floor are not published)
STAND = {"rim": ((0.142, 0.171), (0.142, -0.171), (0.0, -0.203), (-0.19, -0.171), (-0.19, 0.171), (0.0, 0.203)), "floor_n": (188.0, 351.0)}
BASE_LIN_ACC_MS2, BASE_LIN_DEC_MS2 = 0.35, 1.2     # vendor robots/sysid/g1d.py (identified on the real G1-D): forward acceleration / deceleration
BASE_ANG_ACC_RADS2, BASE_ANG_DEC_RADS2 = 1.8, 4.0  # vendor robots/sysid/g1d.py: yaw acceleration / deceleration
CARRY_STALL_STEPS = 240                # ours: no progress for this long (2 s) ends a carried base move with no_progress
GLIDE_V_MS, GLIDE_W_DEGS = 0.30, 40.0  # ours: the glide's speed limits
GLIDE_ACC_MS2, GLIDE_WACC_DEGS2 = 0.5, 60.0        # ours: the glide's acceleration limits
GLIDE_KV = 15.0                        # ours: 1/s, how hard the push closes the gap between the profile's speed and the measured one
GLIDE_KP = 3.0                         # ours: 1/s, speed asked per metre (rad) of remaining way near the goal
GLIDE_DONE_M, GLIDE_DONE_DEG = 0.002, 0.1          # ours: a way-point counts as reached inside these for 6 steps (the control's own tolerance is 10 mm / 0.5 deg)
GLIDE_STALL_STEPS = 240                # ours: no progress for this long (2 s) ends the glide with no_progress
FINGER_SKIN_ENV = "HOST2_FINGER_SKIN"  # setting, default "0" = as before: "1" gives the finger, thumb and palm colliders the lab's own
                                       # robot-pad material FINGER_SKIN when the robot is made.  Without it those links have no material: PhysX's
                                       # default 0.5 / 0.5, which the lab's table turns into 0.5 / 0.4 on glass and 0.30 / 0.26 on a PP cap
FINGER_SKIN = (0.75, 0.70, "max")      # the lab build's rule for a robot's gripping pad on anything (chemlab_embodied/phys1214_materials.py PAD_PAIR and its
                                       # combine mode: "the pad - anything pair is exactly 0.75 / 0.70"); it was bound to the old gripper's pads only
WHEEL_FRICTION = 0.5                   # ours: friction of the wheels' and casters' own physics material = PhysX's default value; combine mode "min" (ours)
WHEEL_RADIUS_M, WHEEL_TRACK_M = 0.0849, 0.4062     # sim/cfg.py WHEEL_RADIUS, WHEEL_TRACK (vendor mesh radius; URDF wheel joints at y = +-0.2031)
THUMB0_TO_INDEX_RAD = -0.6              # kin.py (12-20 handfeas): with the pinch closed and thumb_0 at this angle the thumb pad lies 29.6 mm off the
                                       # hand's centre line on the index side (index pad 28.5 mm): the thumb faces the index alone
PINCH_POINT_HAND_M = (0.069, 0.0, -0.073)          # URDF model (kin.py): where the pinch's pads meet, in the hand's frame from the palm link's origin
HANDLE_PINCH_VALUE = -0.1              # ours: the pinch is opened to this value before it goes round a bar handle (wide open the fingers do not fit behind the bar)
HANDLE_BAR_X_M = 0.072                 # ours: where a bar's axis is put between the pinch's pads, along the hand's x (the pads meet at 0.069)
TUCK_LIFT_M = 0.10                     # ours: tuck first lifts the hand straight up by this (half of it when the arm has no room for all)
TUCK_ABOVE_M = 0.385                   # ours: the height above the tucked place a hand goes back at when its own height has no joint solution there
TUCK_JOINT_TOL_RAD = 0.02              # ours: an arm counts as at the tucked angles inside this
CARRY_Y_M = 0.24                       # ours: a hand that grips something is carried at |y| = this (URDF model: the arm then stays inside the chassis outline)
CARRY_Y_TRY_M = (0.24, 0.20, 0.16)      # ... or nearer to the body (a pipette held upright by its shaft with the thumb down has no joint solution at
#                                        0.24; at 0.16 it was carried 0.6 m along the bench, dev_caps/logs/pip_all6.txt)
CARRY_X_TRY_M = (0.20, 0.15, 0.10)     # ours: ... at the first of these x that has a joint solution with the arm inside the outline
CARRY_Z_RANGE_M = (0.95, 1.05)         # ours: ... at the height it has after the lift, kept inside this range (+ the column height)
CARRY_Z_TRY_M = (1.00, 0.95, 1.10)     # ours: ... or else at one of these heights (+ the column height)
CHECK_DRIFT_S = 5.0                    # the check: how long the base is watched after a base primitive (drift)
RELOCATE_SETTLE_STEPS = 60             # ours: physics steps after a relocation before the outcome is read
RAISE_ABOVE_BENCH_M = 0.14             # ours: how far above a bench the checks raise a tucked hand before it goes forward (1.00 m over 0.857 m)
MODEL_MIN_MARGIN_EMPTY_M = 0.043       # URDF model (kin.py): smallest balance margin over lean 0..135 deg, column 0 / 0.42 m, arms tucked / stretched forward
ARMS_CLEAR_MARGIN_M = 0.03             # ours: arms count as tucked when every arm / hand link origin and fingertip is inside the chassis outline + this
DONE_HOLD_S = 0.5                      # the contract: done holds 0.5 s

XYZ_BOUNDS = ((-1.0, 1.6), (-1.5, 1.5), (0.0, 2.3))       # ours: sanity only

# ---------------------------------------------------------------------------------------------------------------- measured
MEASURED = {                           # measured: checks/primitives_result.json through checks/measured.py derive() (the test compares)
    'bench_gap_m': 0.06,
    'tucked_grasp_xyz_m': (0.178, 0.224, 0.619),
    'rest_balance_margin_m': 0.12,
    'rest_tilt_deg': 0.0,
    'move_worst_pos_mm': 1.02,
    'move_worst_rot_deg': 0.18,
    'move_worst_after_1s_mm': 1.01,
    'move_worst_tilt_deg': 0.0,
    'move_rows_reached': (32, 48),
    'arm_alone_reached_ahead_m': 0.21,
    'arm_alone_refused_ahead_m': 0.36,
    'whole_reached_ahead_m': 0.51,
    'reach_heights_m': (1.0, 1.2),
    'clear_palm_down_m': 0.117,
    'clear_palm_side_m': 0.044,
    'contact_stop_force_n': 26.14,
    'contact_stop_force_1s_later_n': 1.07,
    'opening_worst_diff_mm': 1.0,
    'empty_close_opening_mm': {'power': 31.8, 'pinch': 26.9},
    'power_grasp_shift_mm': (20.9, 34.9),
    'grasp_worst_slip_mm': 0.25,
    'grasp_worst_slip_deg': 0.26,
    'grasps_dropped': 0,
    'pinch_slip_mm': 1.87,
    'other_hand_moved_mm': 0.07,
    'tray_hands_distance_change_mm': 0.3,
    'tray_tilt_deg': 10.33,
    'tray_set_down_err_mm': 0.3,
    'posture_worst_height_mm': 0.0,
    'posture_worst_lean_deg': 0.009,
    'posture_worst_turn_deg': 0.0,
    'keep_hands_moved_mm': 0.29,
    'turn_at_bench_stopped_deg': 31.3,
    'press_spring_n_per_m': 400.0,
    'press_depth_asked_mm': 6.0,
    'press_depth_got_mm': 6.0,
    'press_depth_force_n': 2.93,
    'press_depth_spring_n': 2.93,
    'press_force_asked_n': 2.0,
    'press_force_got_n': 2.07,
    'press_end_stop_asked_n': 5.0,
    'press_end_stop_peak_n': 9.46,
    'press_end_stop_travel_mm': 12.0,
    'press_rigid_hold_s': 1.0,
    'press_rigid_asked_n': [5.0, 10.0, 15.0],
    'press_rigid_touch_n': [5.42, 10.8, 16.2],
    'press_rigid_hold_mean_n': [5.02, 10.06, 15.09],
    'press_rigid_hold_peak_n': [6.28, 12.8, 18.45],
    'pour_asked_deg': 90.0,
    'pour_turned_deg': 89.49,
    'pour_slip_mm': 0.04,
    'cap_turn_allowed_deg': (44.0, 76.0),
    'base_worst_mm': 1.99,
    'base_worst_deg': 0.198,
    'base_worst_drift_5s_mm': 0.0,
    'base_longest_s': 17.3,
    'base_worst_tilt_deg': 0.0,
    'base_hold_slip_mm': 0.03,
    'base_hold_slip_deg': 0.23,
    'base_hold_dropped': False,
    'relocate_worst_mm': 0.51,
    'relocate_worst_deg': 0.022,
    'relocate_hold_dropped': True,
    'relocate_hold_moves_before_drop': 0,
    'drive_turn_stalled_deg': 1.342,
    'drive_pos_err_mm': 138.36,
    'tuck_empty_s': 4.5,
    'tuck_held_s': 3.9,
    'carry_point_xyz_m': (0.2, -0.24, 1.05),
    'tuck_held_slip_mm': 0.02,
    'tuck_leaning_lean_deg': 36.0,
    'tuck_leaning_status': ('stopped', 'contact'),
    'contact_first_reading_n': ((0.4, 85.06, 15.3), (0.3, 59.38, 69.1), (0.15, 32.58, 37.1), (0.12, 29.41, 27.95), (0.1, 43.63, 20.67), (0.08, 35.05, 22.69), (0.05, 22.23, 14.6), (0.02, 15.14, 14.57)),
    'contact_gentle_speed_m_s': 0.05,
    'contact_force_1s_later_n': (0.06, 1.51),
    'crate': {'mass_kg': 1.0, 'outer_m': (0.2, 0.3, 0.1), 'wall_m': 0.006, 'speed_m_s': 0.05, 'lift_mm': 97.5, 'lift_tilt_deg': 0.84, 'lean_deg': 31.2, 'forward_asked_mm': 200.0, 'forward_mm': 200.1, 'forward_tilt_deg': 0.45, 'forward_stop': None, 'sideways_mm': 50.0, 'sideways_tilt_deg': 0.75, 'sideways_refused_mm': 200.0, 'sideways_hands_distance_mm': 1.8, 'turn_half_deg': 20.5, 'turn_tilt_deg': 9.85, 'turn_deg': 41.0, 'turn_carry_mm': 193.4, 'turn_carry_tilt_deg': 11.27, 'turn_back_tilt_deg': 0.79, 'hands_distance_change_mm': 0.1, 'held_by_both_throughout': True, 'set_down_moved_mm': 3.2},
    'tip_load_kg': 0.4809,
    'tip_margin_with_load_m': 0.0507,
    'tip_margin_without_load_m': 0.0525,
    'robot_mass_kg': 71.597,
    'arc_follow': {'bar_mm': 25.0, 'standoff_mm': 40.0, 'bar_behind_grasp_mm': 18.0, 'bar_palm_side_mm': 73.0, 'approach_m_s': 0.05, 'move_m_s': 0.08, 'door_bar_from_hinge_m': 0.285, 'door_kg': 1.5, 'door_friction_nm': 0.3, 'door_turn_deg': 90.0, 'door_turn_s': 4.9, 'door_moves': 6, 'door_step_deg': 15.0, 'door_moves_deg': 90.0, 'door_moves_s': 6.6, 'door_left_open_deg': 0.1, 'door_fixed_hand_deg': 51.0, 'door_fixed_hand_stop': 'contact', 'door_slip_mm': 1.34, 'door_peak_n': 69.0, 'drawer_travel_m': 0.3, 'drawer_kg': 2.0, 'drawer_friction_n': 5.0, 'drawer_open_mm': 300.0, 'drawer_left_open_mm': 0.0, 'drawer_s': 4.2, 'drawer_slip_mm': 22.37, 'drawer_peak_n': 59.4, 'sash_travel_m': 0.46, 'sash_kg': 2.0, 'sash_friction_n': 10.0, 'sash_open_mm': 460.0, 'sash_left_open_mm': 0.0, 'sash_s': 6.5, 'sash_drift_5s_mm': 0.0, 'sash_slip_mm': 33.3, 'sash_peak_n': 43.0, 'sash_palm_down_left_open_mm': 0.0, 'stopped_on_the_way': ['drawer'], 'reps': 3, 'reps_issues_max': 3, 'reps_done': {'door_moves': (3, 3), 'door_turn': (3, 3), 'drawer': (3, 3), 'sash': (3, 3)}, 'reps_again': [('drawer', 'close', 2, 'contact', 'hand_middle_1', 'drawer', 38.9)], 'reps_again_force_n': 38.9, 'reps_all_done': True},
    'planar_swirl': {'bottle_kg': 0.33041, 'radius_asked_mm': 20.0, 'circles': 5, 'turns_per_s_asked': 1.0, 'moves_per_circle': 6, 'turns_per_s': 0.46, 'radius_mm': (16.44, 23.56), 'tilt_deg': 0.34, 'slip_mm': 0.01, 'slower': (8, 0.43), 'all_reached': True},
    'tool_use': {'pipette_kg': 0.081, 'pipette_length_m': 0.304, 'pipette_pre_value': -0.35, 'pipette_yaw_deg': -5.0, 'pipette_drawn_in_mm': 33.66, 'pipette_turned_deg': 25.58, 'pipette_tilt_deg': 9.62, 'pipette_tip_err_mm': (0.05, 0.04), 'pipette_slip_mm': 3.77, 'pipette_inside_opening': True, 'pipette_back_err_mm': 0.85, 'pipette_back_tilt_deg': 0.0, 'pipette_ok': True, 'beaker_opening_mm': 71.5, 'spatula_mm': (150.0, 9.0, 3.5), 'spatula_kg': 0.00855, 'spatula_picked_up': False, 'spatula_empty_close_mm': 24.9, 'spatula_ok': False},
    'press_given_finger_to_axis_deg': 45.0,
    'press_given_depth_mm': 6.1,
}


def _deg(pair):
    return (math.degrees(pair[0]), math.degrees(pair[1]))


def shape_curl(shape: str, t: float) -> tuple:
    s = SHAPES[shape]
    if s["closed"] is None:
        return tuple(s["open"])
    return tuple(a + min(1.0, max(0.0, t)) * (b - a) for a, b in zip(s["open"], s["closed"]))


def shape_joint_q(side: str, shape: str, t: float) -> dict:
    """Finger joint angles (rad) of a shape at closing fraction t for one hand."""
    return {f"{side}_hand_{n}_joint": c * g for n, c, g in zip(FINGER_ORDER, shape_curl(shape, t), CURL_SIGN[side])}


def aperture_to_t(shape: str, opening_m: float) -> float:
    """Closing fraction t whose table opening is opening_m (clamped to the table's ends)."""
    tab = SHAPES[shape]["aperture"]
    if opening_m >= tab[0][1]:
        return tab[0][0]
    for (t0, o0), (t1, o1) in zip(tab, tab[1:]):
        if o1 <= opening_m <= o0:
            return t0 + (t1 - t0) * (o0 - opening_m) / (o0 - o1) if o0 > o1 else t0
    return tab[-1][0]


def t_to_aperture(shape: str, t: float):
    tab = SHAPES[shape]["aperture"]
    if tab is None:
        return None
    if t <= tab[0][0]:
        return tab[0][1]
    for (t0, o0), (t1, o1) in zip(tab, tab[1:]):
        if t0 <= t <= t1:
            return o0 + (o1 - o0) * (t - t0) / (t1 - t0)
    return None                        # past the table: the pads have passed each other


SPEC = Spec(
    name=NAME,
    frame_origin=FRAME_ORIGIN,
    xyz_bounds=XYZ_BOUNDS,
    grasp_point={s: {"link": f"{s}_hand_palm_link", "xyz": (GRASP_X_M, 0.0, 0.0)} for s in ("left", "right")},
    shapes={n: {"what": s["what"], "aperture_max_m": (s["aperture"][0][1] if s["aperture"] else None)} for n, s in SHAPES.items()},
    finger_joints={s: dict(FINGER_LIMITS_RAD[s]) for s in ("left", "right")},
    fingertips=("index", "middle"),
    posture={"height_m": (0.0, 2 * COLUMN_STAGE_M), "lean_deg": _deg(WAIST_PITCH_RAD), "turn_deg": _deg(WAIST_YAW_RAD)},
    press_force_range_n=PRESS_FORCE_RANGE_N,
    press_force_default_n=PRESS_FORCE_DEFAULT_N,
    base_v_range_m=BASE_V_RANGE_M,
    base_v_default_m=BASE_V_DEFAULT_M,
    base_yaw=True,
    actuate_symbolic=True,              # the tool's mechanism itself is the scene's (tool rule); the body makes the thumb stroke
    move_speed_range_m_s=MOVE_SPEED_RANGE_M_S,
    push_range_n=PUSH_RANGE_N,
    turn_regrip=True,
    notes={"side_deg": "this body has no sideways lean", "step": "one step = one physics step of 1/120 s"},
)
