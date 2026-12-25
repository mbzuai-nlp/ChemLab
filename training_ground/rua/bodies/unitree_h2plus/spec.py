"""The Unitree H2 Plus body's numbers for the two-hand action contract (rua/bodies/_twohand/contract.py) and for its manual.
Standard library only (importable without Isaac).  session.py runs on these constants and manual.py states them, so the two cannot
drift apart; rua/tests/test_body_unitree_h2plus.py keeps the URDF-derived ones equal to Unitree's H2_Plus.urdf.

Where a number comes from is said on its line:
  URDF      Unitree's H2_Plus.urdf (rua/bodies/_vendor/unitree_ros/robots/h2_plus), read through model/kin.py
  measured  measured in the simulator by checks/primitives_check.py (checks/primitives_result.json holds the run)
  ours      a choice of this body pack (a control constant or a threshold); the reason is given
"""
from __future__ import annotations

from .._twohand import contract as C

NAME = "unitree_h2plus"

# ---------------------------------------------------------------- the body (URDF)
PELVIS_STAND_M = 1.0388            # URDF + foot mesh: pelvis origin above the floor with straight legs (model/kin.py body_constants)
PELVIS_SQUAT_M = 0.43              # lowest pelvis height with both feet flat (model/reach_envelope.json; leg IK inside the URDF limits)
PELVIS_SHIFT_AT_SQUAT_M = 0.03     # ours: the pelvis moves this far forward, linearly with the lowering (the path checks/smoke.py verified)
ANKLE_X_IN_PELVIS_M = 0.0215       # URDF: the ankle joints lie this far in front of the pelvis origin (straight legs)
FOOT_X_M = (-0.080, 0.160)         # URDF foot collision mesh: heel and toe, measured from the ankle joint (= the action frame's origin)
FOOT_Y_OUTER_M = 0.159             # URDF: outer edge of each foot from the body's mid plane (ankle 0.0786 + mesh 0.0804)
MASS_KG = 77.24                    # URDF: sum of the link masses
# HOST2_ROBOT_GIVES (_twohand/robot_gives.py): on what the standing robot stands.  rim: the feet's outline (m, action frame); floor_n: its weight x 0.5 (ours: the friction of its soles is not
# published; PhysX's own value, as for the G1-D's wheels).  A biped that may step or swing its hips gives more than one that stands still: not counted
STAND = {"rim": tuple((x, y) for x in FOOT_X_M for y in (-FOOT_Y_OUTER_M, FOOT_Y_OUTER_M)), "floor_n": (379.0, 379.0)}
WAIST_LIMIT_RAD = {"waist_yaw_joint": (-1.7453, 1.7453), "waist_roll_joint": (-0.5236, 0.5236), "waist_pitch_joint": (-0.43633, 0.5236)}  # URDF
FINGER_LIMIT_RAD = {               # URDF, one hand (the two hands have the same limits); name without the side prefix
    "thumb_CMC_FE": (-0.1745, 1.9199), "thumb_CMC_AA": (-0.3491, 0.3491), "thumb_MCP_FE": (-0.5236, 1.3963), "thumb_MCP_AA": (-0.3491, 0.3491),
    "thumb_IP": (0.0, 1.7453),
    "index_MCP_FE": (-0.17453293, 1.5708), "index_MCP_AA": (-0.3491, 0.3491), "index_PIP": (0.0, 1.7453), "index_DIP": (0.0, 1.3963),
    "middle_MCP_FE": (-0.17453293, 1.5708), "middle_MCP_AA": (-0.3491, 0.3491), "middle_PIP": (0.0, 1.7453), "middle_DIP": (0.0, 1.3963),
    "ring_MCP_FE": (-0.17453293, 1.5708), "ring_MCP_AA": (-0.3491, 0.3491), "ring_PIP": (0.0, 1.7453), "ring_DIP": (0.0, 1.3963),
    "pinky_CMC": (0.0, 0.2618), "pinky_MCP_FE": (-0.17453293, 1.5708), "pinky_MCP_AA": (-0.3491, 0.3491), "pinky_PIP": (0.0, 1.7453),
    "pinky_DIP": (0.0, 1.3963),
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")   # URDF order, + "_joint"
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
PALM_LINK = "{side}_hand_C_MC"
N_JOINTS = 75                      # URDF: movable joints (12 leg, 3 waist, 2 head, 2 x 7 arm, 2 x 22 hand)
# The grasp point (ours), palm frame, metres: where the axis of a cylinder of GRASP_REF_RADIUS_M lies in a power grasp - against the palm
# face (surface POWER_PALM_X_M out of the palm frame's origin plane, URDF palm collision mesh + 3 mm) and just in front of the opposed
# thumb (whose front is POWER_THUMB_Z_M - 0.010 along the fingers in the open power shape, URDF kinematics).  A cylinder of radius r
# lies at (POWER_PALM_X_M + r, +-0.010, POWER_THUMB_Z_M + r).  Found with primitives_check.py (probe of 12-18): with the axis at the
# earlier point (0.060, 0.010, 0.060) of model/kin.py GRASP the closing thumb could not get behind the bottle and the fingers pushed
# it out of the hand; model/kin.py and its reach envelope still use that earlier point (4 cm nearer the wrist).
POWER_PALM_X_M, POWER_THUMB_Z_M, GRASP_REF_RADIUS_M = 0.028, 0.065, 0.035
GRASP_POINT = {"left": (0.063, -0.010, 0.100), "right": (0.063, 0.010, 0.100)}
THUMB_OUT_OPEN_POWER_M = 0.140     # URDF kinematics + collision mesh: in the open power shape the thumb stands this far out of the palm frame origin plane
HAND_BELOW_GRASP_POINT_M = 0.056   # URDF collision meshes: the little-finger edge of the open hand, measured from the grasp point across the palm
# palm frame (URDF): z along the straight fingers, +x out of the palm face, y = z cross x.  The hand's orientation is given relative
# to "palm down, fingers forward": there the palm frame's axes in the action frame are x_p = (0, 0, -1), y_p = (0, 1, 0), z_p = (1, 0, 0).
PALM_REF_COLUMNS = ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
# fingertip pad: the point on the fingertip elastomer's surface that faces the direction the finger closes in (URDF collision mesh)
PAD_IN_DP = {"thumb": (0.0220, 0.00663, 0.0), "index": (0.01818, 0.00616, 0.0), "middle": (0.01818, 0.00616, 0.0),
             "ring": (0.01818, 0.00616, 0.0), "pinky": (0.01818, 0.00616, 0.0)}      # in the finger's last link (<finger>_DP) frame
TIP_IN_DP = {"thumb": (0.0276, 0.0, 0.0), "index": (0.026, 0.0, 0.0), "middle": (0.026, 0.0, 0.0), "ring": (0.026, 0.0, 0.0),
             "pinky": (0.026, 0.0, 0.0)}                                             # URDF <finger>_fingertip frame
TIP_INSIDE_SURFACE_MM = (1.1, 1.6)    # URDF collision meshes, along the finger's last link: the index elastomer (elastomer_HB1_4F.STL) and the DP shell
                                      # (DP_HB1_4F.STL) reach 1.14 and 1.58 mm beyond the fingertip frame, so the finger touches before that point does
PRESS_FLAT_FACE_SHORT_MEASURED_MM = 2.2   # measured in the lab 12-19 (host2/checks/unitree_h2plus_r4_press.jsonl): resting on a balance terminal's
                                      # flat touch key, finger along the key's axis, the fingertip point stood this far before the key's face point
LATERAL_FINGER_HALF_WIDTH_M = 0.009   # URDF index_MP collision mesh: half its width (0.0088 .. 0.0098)
LATERAL_POINT_IN_PALM = (0.068, 0.044, 0.100)   # ours, from the URDF kinematics of the closed lateral shape: the thumb's tip frame comes down at (0.068, 0.043, 0.107)
#                                                 on the side of the index finger (centre line y 0.030); a flat tool is put here before the hand closes
PINCH_POINT_IN_PALM = {"pinch": (0.088, 0.030, 0.118), "tip": (0.088, 0.030, 0.118), "tripod": (0.088, 0.020, 0.118),   # where the pads meet (right hand; left: y negated)
                       "nip": (0.053, 0.019, 0.149)}                                     # ... the two fingertips, half closed (robot model)
# "nip": where the two fingertips touch a thing between them (outline of the maker's DP and elastomer meshes, the surface 45 deg between the pad's and the finger's
# direction): 3 mm (index) and 4 mm (thumb) short of the finger's end
NIP_IN_DP = {"thumb": (0.0281, 0.0012, 0.0), "index": (0.0247, 0.0036, 0.0)}
SHAPE_PADS = {"nip": NIP_IN_DP}       # the pad points of a shape that does not hold at PAD_IN_DP
WRIST_PITCH_EFFORT_NM = 10.0       # URDF effort limit of wrist pitch and wrist yaw
FINGERTIP_FROM_WRIST_PITCH_M = 0.292  # URDF: wrist pitch axis to the middle fingertip with the hand flat

# ---------------------------------------------------------------- hand shapes
# ours: each shape is two joint poses (rad; joints not listed are 0), found with the URDF kinematics so that the pads meet as the
# shape's name says; a hand command drives every finger joint to open + s * (closed - open).  The same numbers are used for both hands
# (the left hand's joint frames are the right hand's mirrored).  "open" None: the shape has one pose and no opening.
SHAPE_Q = {
    "power": {"open": {"thumb_CMC_FE": 1.57, "thumb_CMC_AA": -0.349, "thumb_MCP_FE": -0.52},
              "closed": {"index_MCP_FE": 1.45, "index_PIP": 1.6, "index_DIP": 1.2, "middle_MCP_FE": 1.45, "middle_PIP": 1.6, "middle_DIP": 1.2, "ring_MCP_FE": 1.45, "ring_PIP": 1.6, "ring_DIP": 1.2, "pinky_MCP_FE": 1.45, "pinky_PIP": 1.6, "pinky_DIP": 1.2, "pinky_CMC": 0.2, "thumb_CMC_FE": 1.57, "thumb_CMC_AA": 0.349, "thumb_MCP_FE": 0.9, "thumb_IP": 1.0}},
    "pinch": {"open": {"thumb_CMC_FE": 1.3, "thumb_CMC_AA": -0.349, "thumb_MCP_FE": -0.523, "index_MCP_FE": 0.25, "index_PIP": 0.2},
              "closed": {"thumb_CMC_FE": 1.644, "thumb_CMC_AA": 0.317, "thumb_MCP_FE": -0.523, "thumb_MCP_AA": 0.058, "thumb_IP": 0.0, "index_MCP_FE": 0.925, "index_PIP": 0.621, "index_DIP": 0.05}},
    "tripod": {"open": {"thumb_CMC_FE": 1.4, "thumb_CMC_AA": -0.349, "thumb_MCP_FE": -0.523, "index_MCP_FE": 0.25, "index_PIP": 0.2, "middle_MCP_FE": 0.25, "middle_PIP": 0.2},
               "closed": {"thumb_CMC_FE": 1.795, "thumb_CMC_AA": 0.308, "thumb_MCP_FE": -0.523, "thumb_MCP_AA": 0.089, "thumb_IP": 0.0, "index_MCP_FE": 0.927, "index_PIP": 0.627, "index_DIP": 0.037, "middle_MCP_FE": 0.966, "middle_PIP": 0.625, "middle_DIP": 0.016}},
    "lateral": {"open": {"index_MCP_FE": 1.0, "index_PIP": 1.3, "index_DIP": 0.6, "middle_MCP_FE": 1.0, "middle_PIP": 1.3, "middle_DIP": 0.6, "ring_MCP_FE": 1.0, "ring_PIP": 1.3, "ring_DIP": 0.6, "pinky_MCP_FE": 1.0, "pinky_PIP": 1.3, "pinky_DIP": 0.6, "thumb_CMC_FE": 0.448, "thumb_CMC_AA": -0.349, "thumb_MCP_FE": 0.2, "thumb_MCP_AA": -0.147},
                "closed": {"middle_MCP_FE": 1.0, "middle_PIP": 1.3, "middle_DIP": 0.6, "ring_MCP_FE": 1.0, "ring_PIP": 1.3, "ring_DIP": 0.6, "pinky_MCP_FE": 1.0, "pinky_PIP": 1.3, "pinky_DIP": 0.6, "index_MCP_FE": 1.0, "index_PIP": 1.3, "index_DIP": 0.6, "thumb_CMC_FE": 0.448, "thumb_CMC_AA": -0.133, "thumb_MCP_FE": 1.273, "thumb_MCP_AA": -0.147, "thumb_IP": 0.0}},
    "point": {"open": None,
              "closed": {"middle_MCP_FE": 1.4, "middle_PIP": 1.5, "middle_DIP": 0.7, "ring_MCP_FE": 1.4, "ring_PIP": 1.5, "ring_DIP": 0.7, "pinky_MCP_FE": 1.4, "pinky_PIP": 1.5, "pinky_DIP": 0.7, "thumb_CMC_FE": 0.3}},
    # 12-22 (h2plus): bent square, as the G1-D's hook (was MCP 0.2, PIP 1.5, DIP 1.1: the curled ends are deeper than the 27 mm behind the labs' door bars)
    "hook": {"open": None,
             "closed": {"index_PIP": 1.5708, "middle_PIP": 1.5708, "ring_PIP": 1.5708, "pinky_PIP": 1.5708}},
    # 12-22 (h2plus), solved on the maker's meshes and kinematics: over the whole range the two fingertips face each other (surfaces within 3 deg of square to the
    # line between them, 0.3 mm sideways); the other three fingers straight, spread 0.345 rad away from the index finger (0.25 left 0.1 mm to it when open: they rubbed).  A thumb and a folded middle finger
    # touch each other in any fingertip grip of this hand, so they are not folded away as in the G1-D's "tip" (whose use "pinch" has here: thumb and index pad alone)
    "nip": {"open": {"thumb_CMC_FE": 1.91, "thumb_CMC_AA": 0.286, "thumb_MCP_FE": -0.147, "thumb_MCP_AA": 0.339, "thumb_IP": 0.654, "index_MCP_FE": -0.165, "index_MCP_AA": 0.337, "index_PIP": 0.275, "index_DIP": 1.386,
                     "middle_MCP_AA": 0.345, "ring_MCP_AA": 0.345, "pinky_MCP_AA": 0.345},
            "closed": {"thumb_CMC_FE": 1.789, "thumb_CMC_AA": 0.339, "thumb_MCP_FE": -0.016, "thumb_MCP_AA": 0.308, "thumb_IP": 0.062, "index_MCP_FE": 0.193, "index_MCP_AA": 0.072, "index_PIP": 1.051, "index_DIP": 0.688,
                       "middle_MCP_AA": 0.345, "ring_MCP_AA": 0.345, "pinky_MCP_AA": 0.345}},
}
# "tip": the pinch with the other three fingers folded out of the way.  Fold searched on the maker's meshes: the thumb passes them with 7 mm to spare over
# the whole closing; folded further they meet the thumb
TIP_FOLD_RAD = {f"{f}_{j}": v for f in ("middle", "ring", "pinky") for j, v in (("MCP_FE", 0.75), ("PIP", 0.90), ("DIP", 0.80))}
SHAPE_Q["tip"] = {k: {**SHAPE_Q["pinch"][k], **TIP_FOLD_RAD} for k in ("open", "closed")}
OPPOSING = {"power": ("middle",), "pinch": ("index",), "tripod": ("index", "middle"), "lateral": ("index",), "nip": ("index",), "tip": ("index",)}
SHAPE_WHAT = {
    "open": "flat hand: every finger joint at 0, the thumb beside the palm",
    "power": "open: fingers straight, thumb turned out of the palm face, opposite the fingers; closing, the four fingers wrap the object against the palm and the thumb closes on it from the wrist side",
    "pinch": "thumb pad against the index pad (middle, ring and little finger stay straight)",
    "tripod": "thumb pad against the index and middle pads (ring and little finger stay straight)",
    "lateral": "thumb pad against the side of the curled index finger (a key grip; the other fingers are curled too)",
    "point": "index straight, middle / ring / little finger curled, thumb beside the palm (the shape press uses)",
    "hook": "the four fingers bent square at their middle joint, thumb beside the palm: to go behind a bar, a bail or an edge and pull",
    "tip": "thumb pad against the index pad, the middle, ring and little finger folded out of the way (a thing on a bench or between others)",
    "nip": "the very tips of the thumb and the index finger meet (the thumb's tip hardly moves, the index finger closes onto it), the other fingers straight; at most 4 mm of the tips reach past what they hold (a small cap, a thing with something right below it)",
}
# measured (checks/primitives_check.py, test c0): the opening in free air at s = 0, 0.1 .. 1 (m).  Opening = distance between the thumb
# pad and the opposing pad(s) (their mean for tripod; for lateral the distance to the index finger's end joint minus the finger's half width).
APERTURE_TABLE = {
    "power": (0.1950, 0.1589, 0.1190, 0.0783, 0.0402, 0.0079),             # URDF kinematics (c0 compares); beyond s = 0.5 the thumb passes the fingers
    "pinch": (0.1639, 0.1485, 0.1325, 0.1161, 0.0994, 0.0825, 0.0656, 0.0489, 0.0323, 0.0161, 0.0005),
    "tripod": (0.1672, 0.1514, 0.1351, 0.1183, 0.1014, 0.0843, 0.0673, 0.0505, 0.0342, 0.0192, 0.0102),
    "lateral": (0.0789, 0.0715, 0.0638, 0.0560, 0.0480, 0.0399, 0.0318, 0.0237, 0.0157, 0.0077, 0.0002),
    "nip": (0.0490, 0.0446, 0.0400, 0.0352, 0.0304, 0.0254, 0.0203, 0.0152, 0.0101, 0.0049, 0.0004),       # robot model
}
APERTURE_TABLE["tip"] = APERTURE_TABLE["pinch"]        # the same thumb and index finger
# how the hand lies round what it holds (URDF kinematics + the maker's meshes, a thing of 10 mm between the pads, checked by tests/test_h2plus_1222.py):
# the open shape's depth out of the palm from the grasp point (palm down: below it); palm down with the fingers pitched PADS_LEVEL_PITCH_DEG the line on
# which thumb and finger meet is level within PADS_LEVEL_DEG and the closed fingertips are the lowest points, PADS_ABOVE_TIPS_M above them; fingers
# straight down (pitch 90) the fingers that do not hold hang this much lower than the pads
SHAPE_OUT_M = {"power": 0.077, "pinch": 0.069, "tip": 0.069, "tripod": 0.073, "lateral": 0.021, "nip": 0.010}
PADS_LEVEL_PITCH_DEG, PADS_LEVEL_DEG, PADS_ABOVE_TIPS_M = (20, 35), 9, (0.007, 0.015)
IDLE_FINGERS_PAST_PADS_M = {"pinch": 0.086, "tripod": 0.080, "tip": 0.024, "nip": 0.055}
HOOK_BENT_M = (0.019, 0.060)       # the bent fingers of "hook": this thick along the fingers' direction, this far out of the palm frame's origin plane
WRIST_RANGE_DEG = {"pitch": 33.0, "yaw": 70.0}     # URDF: wrist_pitch +-0.576 rad, wrist_yaw +-1.222 rad
APERTURE_TABLE_SOURCE = ("pinch, tripod, lateral: measured in the simulator, right hand, free air (primitives_check c0); power: URDF kinematics, "
                         "compared with the simulator by c0 (primitives_result.json c0_aperture_tables has the differences)")
APERTURE_DS = 0.1                  # the table's step in s

# ---------------------------------------------------------------- control constants (ours unless said)
PHYSICS_DT_S = 0.005               # ours: 200 Hz physics, as in checks/smoke.py
SUBSTEPS = 4                       # ours: one control step = 4 physics steps
CONTROL_DT_S = PHYSICS_DT_S * SUBSTEPS
POS_TOL_M, ROT_TOL_DEG = 0.004, 3.0          # ours: "reached" (the one-arm body's tolerances; test a measures what is held)
FREE_V_MS, FREE_W_DEGS = 0.30, 60.0          # ours: the IK target's speed along the path, empty hand
HELD_V_MS, HELD_W_DEGS = 0.12, 24.0          # ours: the same with something held (the one-arm body's carried-load speeds)
MOVE_SPEED_RANGE_M_S = (0.02, 0.30)          # ours: what move / move_both take as speed_m_s = the slowest and fastest approach recorded in checks j
NO_PROGRESS_M, NO_PROGRESS_STEPS = 0.001, 30  # ours: target at the goal and the hand less than 1 mm closer in 30 control steps
LOAD_STOP_N = 20.0                 # ours (= CONTACT_STOP_N): a no-progress stop with the reference at the goal is reported as 'load' when the
#                                    hand and what it grips push on each other with more than this (mean of the last NO_PROGRESS_STEPS steps)
IK_DAMPING, IK_WAIST_COST, IK_ROT_SCALE_M = 0.03, 4.0, 0.20   # ours: damped least squares; a waist joint costs 4x an arm joint; 1 rad ~ 0.2 m
IK_LIMIT_BUFFER_RAD, IK_LIMIT_BUFFER_SHARE, IK_LIMIT_PUSH_RAD = 0.35, 0.2, 0.02   # ours: a joint closer to a limit than the buffer
                                   #       (0.35 rad or 20 % of its range) is pushed back by up to 0.02 rad a step where the hand's goal allows
IK_FEEDBACK = 0.10                 # ours: share of the measured pose error added to the joint targets each control step
IK_DQ_MAX_RAD = 0.06               # ours: largest joint target change in one control step
IK_PLAN_TOL_M, IK_PLAN_TOL_DEG = 0.002, 1.0   # ours: the kinematic pre-solve must end this close, else IK_UNREACHABLE
POSTURE_SETTLE_S = 0.5             # ours: a posture change settles this long before its errors are read (session: 25 control steps)
REF_LAG_M, REF_LAG_DEG = 0.03, 10.0   # ours: the path's target waits while the hand is this far behind it
GRIP_EFFORT_SHARE = 0.8            # = GRIP_LEAD_RAD / 0.05 rad: sim/cfg.py's finger gain is the URDF effort limit per 0.05 rad of error
PRESS_TOUCH_N = 0.5                # ours: a press that ended by depth still reports 'contact' when a push above this was read
JOINT_END_RAD = 0.01               # ours: a joint this close to its URDF limit counts as "at its end"
GRAVITY_COMP = True                # ours: the simulator's gravity term of the robot's own links is fed forward on waist + arm joints
HAND_ARMATURE = 0.001              # ours: armature on the finger joints (kg m2; Isaac Lab's value for the G1 Inspire hand)
HAND_SELF_COLLISION = True         # ours: collisions between the links of the hands are on (see session.filter_self_collision)
HANDS_COLLIDE = True               # the two hands and forearms are solid for each other, the hands for torso and head (HOST2_HANDS_COLLIDE wins)
FINGER_SPEED_RADS = 1.0            # ours: a finger joint target moves at most this fast
GRIP_LEAD_RAD = 0.04               # ours: a finger joint's target never leads its angle by more than this = 80 % of its URDF effort
                                   #       limit with the gains of sim/cfg.py (effort limit / 0.05 rad)
FINGER_STALL_RADS, FINGER_STALL_STEPS = 0.05, 8   # ours: a joint slower than this for 8 control steps with its target ahead has stopped
FINGER_TOL_RAD = 0.02              # ours: a finger joint within this of its goal has arrived
HAND_STEPS_MAX = 300               # ours: control steps of one hand / fingers command at most
HAND_OPENING_TOL_M = 0.003         # ours: "reached" for a commanded opening
TOUCH_N = 0.3                      # ours: a finger "touches" when the contact force on its links is above this
THUMB_STROKE_JOINTS = ("thumb_MCP_FE", "thumb_IP")   # ours (12-21 h2room): actuate's thumb stroke moves these (flexion = positive, URDF limits above)
THUMB_PRESS_RAD = GRIP_LEAD_RAD    # ours (12-21 h2room): the stroke's depth - the targets go this much further closed and back (= the G1-D's)
HOLD_SUPPORT_N = 0.3               # ours: an object is "off its support" when everything but the hands pushes on it with less
GRIP_KEEP_FINGERS = 2              # ours: an object once gripped (thumb + a finger) stays gripped without the thumb while the hand is in the
#                                    power shape and this many of its four fingers still press on it with more than TOUCH_N each
KEEP_ORIENTATION_MAX_DEG = 10.0    # ours: a move with no orientation keeps the last commanded one when the hand is within this of it
SLIPS_BELOW_M: dict = {}           # {shape: m} below which a thing slips out from between the pads (closing.slips): not measured yet on this hand, the first body: 8 mm in pinch and power
CONTACT_STOP_N = 20.0              # ours: a motion stops when the outside force on a hand and forearm - or, since 12-19, the contact force of any
                                   #       other link with the world (session._body_hit) - has grown by this much.
                                   #       Sized from the URDF: 20 N at the fingertips (0.292 m from the wrist pitch axis) loads the wrist
                                   #       pitch joint with 5.8 N m of its 10 N m effort limit; it is also the one-arm body's level.
# push_n of move / move_both / turn (the G1-D's rule and constants in this body's units): how hard the ACTING arm may push in a motion whose contact is
# wanted (a door pulled by its handle, a sash lifted).  Harder than push_n: the path stands still and the joint targets go back towards the measured
# joints; no longer: the yield fades and the path comes back to its speed over PUSH_WAIT_S; PUSH_WAIT_S of waiting on end, or of a hand that stands still
# after such a push, ends the motion with reason contact.  Every other link keeps CONTACT_STOP_N.
PUSH_RANGE_N = (2.0, 80.0)         # upper end, URDF: the 60 N m motors (shoulder roll / yaw, elbow) over the 0.72 m from the shoulder to the grasp point of the
                                   #       stretched arm = 83 N.  Across the hand the wrist (10 N m) gives way earlier: at 34 N at the fingertips
PUSH_MEAN_STEPS = 10               # ours: the push is the mean of the last 10 physics steps (0.05 s, as the G1-D's)
PUSH_WAIT_S = 0.5                  # ours: as the G1-D's PUSH_WAIT_STEPS
PUSH_YIELD, PUSH_BACK = 0.2, 0.1   # ours: per control step, the share of the targets' lead given up while waiting (the G1-D: 0.1 per 1/120 s), and the share of
                                   #       the yield taken back afterwards
CONTACT_FIRST_READING_MEASURED = ((0.30, 237.1), (0.12, 79.4), (0.05, 45.2), (0.03, 27.9), (0.02, 31.5))
#                                    measured (primitives_check j, the speed given as the move's speed_m_s): straight fingertips driven down onto
#                                    the bench top at (speed m/s, the first reading over the level, N).  The force is read after every physics step;
#                                    a stiff contact arrives as an impact, and its first reading scatters from run to run: the run before this
#                                    one (same day, the speed set through the constant) read 185.3 / 146.4 / 55.2 / 42.5 / 20.0 N
CONTACT_GENTLE_V_MS = 0.03         # measured: the fastest tested approach whose first reading stayed within 2.2 times CONTACT_STOP_N in both runs
MOVE_HELD_ERR_MEASURED = (0.9, 0.4)   # measured (primitives_check a): largest grasp-point error (mm) and hand rotation error (deg) 0.5 s after a
                                   #       'reached' move, over the 30 reached moves of the test (0.66 mm, 0.31 deg)
HELD_CARRY_SLIP_MEASURED = (0.1, 0.3)   # measured (primitives_check i): the most a held bottle moved in the hand (mm, deg) over ALL of: 1 m
                                   #       relocations and back, a 90 deg base turn and back, pelvis height changes of 0.06 and 0.30 m and back
                                   #       (250 ml bottle in a power grasp), and a 1 m relocation and back and a 0.06 m height change (100 ml
                                   #       bottle in a tripod grasp).  Before 12-18 (pelvis placed without velocity): 22 - 74 mm, bottle lost on
                                   #       a height change
HELD_CARRY_TEST_HEIGHTS_M = (0.06, 0.30)   # the two height changes of that test
BASE_HOLD_PEAK_MEASURED_N = 42.0   # measured (primitives_check i): the largest horizontal force of the hold during a relocation (77.24 kg * 0.5 m/s2 = 38.6)
TUCK_SLIP_MEASURED_MM = 0.5        # measured (primitives_check l, i): the most a held bottle moved in the hand between its lift and the end of tuck
CONTACT_FLAG_N = 2.0               # ours: outcome "contact" = the outside force on a hand is above this
BALANCE_MARGIN_M = 0.02            # ours: the centre of mass must stay this far inside the feet's outline.  Covers the shift of the
                                   #       ground reaction when an arm (7.2 kg beyond the shoulder, model/payload_static.json) speeds up
                                   #       at 1.5 m/s2 at 1.5 m height: 7.2 * 1.5 * 1.5 / (77.24 * 9.81) = 0.021 m
BALANCE_WORSE_M = 0.0005           # ours: below the margin a motion is stopped only once the centre of mass is this much nearer the edge than at its start
POSTURE_V_MS, POSTURE_W_DEGS = 0.10, 20.0     # ours: top pelvis height speed (the 6 s squat of checks/smoke.py), top waist speed
POSTURE_ACC_MS2, POSTURE_WACC_DEGS2 = 0.5, 100.0   # ours: the height and the waist reach their top speeds in 0.2 s (ramp up, cruise, ramp down)
POSTURE_STEPS_MAX = 900            # ours
POSTURE_TOL_M, POSTURE_TOL_DEG = 0.003, 0.5   # ours
BASE_V_MS, BASE_W_DEGS, BASE_LIFT_M = 0.25, 30.0, 0.010   # ours: top relocation speeds; the robot is raised this much while it is carried
BASE_ACC_MS2, BASE_WACC_DEGS2 = 0.5, 60.0     # ours: the relocation reaches its top speeds in 0.5 s (ramp up, cruise, ramp down)
BASE_SETTLE_S = 0.2                # ours: after the feet are set down the robot stands this long before the outcome is read
# Lean from the hips (posture lean_deg beyond the waist's forward end): the hold pitches the pelvis, the legs keep the feet flat in place
HIP_BALANCE_RESERVE_M = 0.03       # ours: the pelvis goes back until the centre of mass is BALANCE_MARGIN_M + this inside the toes' end of the feet
HIP_LEG_SLACK_M, HIP_DROP_MAX_M = 0.025, 0.25   # ours: leaning from the hips the pelvis is lowered (at most this much) until the hip is this much
#                                    nearer the ankle than the straight leg is long
HIP_COM_INSIDE_M = round(BALANCE_MARGIN_M + HIP_BALANCE_RESERVE_M, 4)   # = 0.05
HIP_LEAN_MAX_DEG = 60.0            # ours: the most that posture leans from the hips (see POSTURE["lean_deg"])
# measured (checks m, away from the bench, lean_deg 30 -> 90 in steps): at 90 deg the pelvis' lowering and backward shift (empty hands / 1 l bottle
# held), bounds of the largest foot slip of any step (0.93 mm) and of the bottle's motion in the hand (0.31 and 0.42 mm in two runs), the hold's
# moment about the pelvis origin
HIP_LEAN_MEASURED = {"lowered_m": 0.051, "back_m": 0.005, "back_1l_m": 0.019, "feet_slip_mm": 1.0, "held_slip_mm": 0.5, "hold_moment_nm": 101.6, "hold_moment_1l_nm": 113.0}
# measured 12-19 (checks m, at the bench): the far operating point - a key 0.733 m behind the bench front and 0.03 m above its top, and a move of the
# grasp point to 0.75 m deep at 1 m height - from the standing distance (BASE_V_DEFAULT_M, "stand") and from nearer (base v_m near_v_m, "near").
# Before 12-19 this was measured with the toes 0.06 m from the bench, where the hanging hands rest against it (not a stance the contact rule allows).
# short_at_waist_end_mm: every case refused IK_UNREACHABLE at the waist's end, the smallest and largest residual; *_short_mm: refused
# IK_UNREACHABLE, the residual; inside_mm: refused WOULD_TIP / stopped with reason balance, the centre of mass that far inside the feet's outline.
FAR_POINT_MEASURED = {
    "behind_m": 0.733, "above_m": 0.03, "deep_m": 0.75, "lean_deg": 60.0, "deeper_lean_deg": 75.0, "down_finger_pitch_deg": 60.0, "horizontal_finger_pitch_deg": 30.0,
    "near_v_m": 0.08,
    "stand": {"short_at_waist_end_mm": (86, 156), "down_short_mm": 26, "move_short_mm": 37, "horizontal_inside_mm": 18.4,
              "deeper_down_short_mm": 24, "deeper_move_short_mm": 33, "deeper_inside_m": 0.034},
    "near": {"short_at_waist_end_mm": (42, 104), "down_inside_mm": 18.8, "move_inside_mm": 19.0, "inside_m": 0.036,
             "deeper_inside_m": 0.032, "deeper_no_orientation_short_mm": 50}}
# ---- handles, swirl, hand tools: measured 12-18 on test props of the check scene (checks/primitives_check.py tests n, o, p; the props'
# own numbers are in that file and under "fixtures" / "props" in the result).  One run each.
HANDLE_PRE_M, HANDLE_APPROACH_V_MS = 0.10, 0.05      # ours: the check's pre-pose back along the palm's normal, and its approach speed
ARC_MEASURED = {
    "bar_m": (0.025, 0.04),                          # test prop: the bar's thickness and its clear distance from the panel
    "door": {"width_m": 0.30, "asked_deg": 90.0, "open_deg": 89.3, "back_deg": 0.3, "peak_n": 40.1, "slip_mm": 6.4, "chord_deg": 15.0},
    "drawer": {"travel_m": 0.30, "out_m": 0.299, "back_m": 0.004, "peak_n": 39.6, "slip_mm": 1.2},
    # sash: up - down - up with no hand command in between (before the kept grip of GRIP_KEEP_FINGERS the move back up stopped on the contact
    # rule after two control steps: the thumb leaves the bar for a few physics steps at the change of direction, 0.3 % of that stroke)
    "sash": {"mass_kg": 2.0, "friction_n": 22.0, "travel_m": 0.46, "up_m": 0.455, "back_m": 0.007, "short_mm": 9.0, "load_n": (42.0, 40.6), "peak_n": 52.2,
             "slip_mm": 0.5, "sank_mm": 0.5},
    # the hand, gripping the bar again, pulled sideways along it and off its end (no hand command): gripped without the thumb for 369 physics
    # steps with two or more fingers on the bar; null at step 370, the first with one finger left; contact stop (22.4 N) at the end of that control step
    "loss": {"kept_steps": 369, "fingers_left": 1, "stop_n": 22.4},
}
SWIRL_MEASURED = {                                   # 250 ml bottle in a side power grasp, 5 circles of radius 0.020 m, orientation given in every move
    "bottle_ml": 250, "radius_m": 0.02, "circles": 5,
    "moves_per_circle": (8, 6, 4), "turns_per_s": (0.73, 0.85, 0.98), "radius_mm": (18.5, 17.4, 15.4),
    "cap_turns_per_s": 0.95,                         # HELD_V_MS / (2 pi 0.020)
    "tilt_change_deg": 0.3, "slip_mm": 0.1,
    # the same chain with NO orientation in the moves: tilt change per 40 moves.  0.1 deg since a move keeps the last commanded orientation
    # (KEEP_ORIENTATION_MAX_DEG); it was 7.5 deg per 40 moves while a move kept the measured one
    "no_orientation_moves": 40, "no_orientation_tilt_deg": 0.1,
}
TOOL_MEASURED = {
    # the spatula taken in the lateral grip from a block 0.16 m high (ours); from a rest as low as the lab's it is "low" below
    "spatula": {"length_m": 0.150, "width_mm": 9.0, "block_m": 0.16, "shift_mm": 7.2, "shift_deg": 11.7, "tip_err_mm": (1.6, 0.5), "tilt_deg": 2.2,
                "lower_step_mm": 2.0, "lower_v_ms": 0.02, "touch_n": 1.66, "drag_mm": 30.0, "drag_done_mm": 28.9, "drag_v_ms": 0.03, "drag_n": (0.13, 1.8),
                "drag_contact_share": 0.76, "back_mm": 10.6},
    # the same spatula on a rest 0.0252 m high (the lab table's raise): the lateral grip reaches 0.09 m below the tool (palm frame y of the
    # lateral point less that of the grasp point, plus HAND_BELOW_GRASP_POINT_M) - its way down stopped on the bench; a tripod grip from above
    # (the thumb stopped on the bench 4 mm above the hand's goal) lifted it.  TWO stances, two outcomes: with the bench 0.06 m from the toes
    # (record of 12-18, lift slip 0.5 mm) it was lost while the hand rolled it tip down; with the bench at 0.14 m (this record, 12-19: lift
    # slip 1.3 mm; a second run gave the same numbers) it stayed gripped through the roll, came to the point in the beaker (tip_err_mm on
    # arrival and after hold_s) and was put back back_mm from where it lay.  Not dependable: see BODY.lacks (tool_thin).
    "low": {"rest_m": 0.0252, "hand_below_m": 0.09, "lift_slip_mm": 1.3, "roll_deg": 90.0, "tip_err_mm": (1.8, 0.3), "back_mm": 0.2, "lost_at_bench_gap_m": 0.06, "kept_at_bench_gap_m": 0.14},
    "pipette": {"length_m": 0.304, "handle_mm": (30.0, 26.0), "slip_mm": 1.5, "tip_err_mm": (0.7, 0.9), "tilt_deg": 3.3, "back_mm": 2.6},
    "below_rim_m": 0.030, "hold_s": 2.0,
    # the push button (sprung, 10 mm travel, 3 N at the end) of a pipette held by the four fingers, thumb up: not pressed.  The handle's axis
    # lies 0.049 m along the fingers from the palm frame's origin once the fingers have closed (measured); the thumb's tip frame cannot come
    # nearer than 0.068 m there (URDF kinematics, 20000 random thumb poses) - it reads 15 - 26 mm short and pushes on the handle's side
    "button": {"travel_mm": 10.0, "pressed_mm": 0.2, "axis_z_m": 0.049, "thumb_z_min_m": 0.068, "short_mm": (15.0, 26.0)},
}
SLOW_MOVE_EXTRA_STEPS = 60         # ours: a move with speed_m_s and no max_steps gets the steps its path needs at that speed plus these
# The simulator's hold of the pelvis: five VIRTUAL driven joints world -> pelvis (session.add_pelvis_hold).  None of this is robot data.
HOLD_LINK_MASS_KG, HOLD_LINK_INERTIA = 0.001, 1.0e-6   # ours: each of the five virtual links (kg, kg m2); no collision shape
HOLD_K_N_M = 1.0e7                 # ours: slide drives; the robot's whole weight (758 N) would move the pelvis 0.08 mm
HOLD_D_NS_M = 5.6e4                # ours: 2 * sqrt(HOLD_K_N_M * MASS_KG) = critical damping for the whole robot
HOLD_TURN_K_NM_RAD = 1.0e6         # ours: yaw and pitch drives
HOLD_TURN_D_NMS_RAD = {"hold_yaw_joint": 5.0e3, "hold_pitch_joint": 7.0e3}   # ours
HOLD_EFFORT_LIMIT, HOLD_VELOCITY_LIMIT = 1.0e6, 10.0    # ours: far above any use (N or N m; m/s or rad/s): the hold is never the weak part
BASE_V_RANGE_M, BASE_V_DEFAULT_M = (0.0, 1.0), 0.14      # ours: toes to the station line.  0.14 = the body's standing distance (12-19; it was
#                                    0.06): at 0.06 the hands of the standing pose rest at the edge of a 0.857 m bench (measured in the lab 12-18: a
#                                    move stopped by contact 26.8 N, tuck blocked) and the every-link contact rule stops whole-body moves on them;
#                                    0.14 also keeps the knees of the lowered stance (0.222 m in front of the ankles) clear of the bench front
# tuck: the carry pose the base control asks for, and the path to it (session._c_tuck)
CARRY_ARM_RAD = {"shoulder_pitch": 0.8, "shoulder_roll": 0.2, "shoulder_yaw": 0.0, "elbow": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}
#                                    ours: an EMPTY hand's carry pose (12-22 h2plus; before: shoulder pitch 0, elbow 1.3, the arm hanging with the hand
#                                    0.154 m under the pelvis = z 0.885, under a 0.90 m bench top: stepping up to a bench left the hands beneath its
#                                    edge and every lift ran into it).  Now the elbows are drawn back and the hands wait above the bench top
HANG_ARM_RAD = {"shoulder_pitch": 0.0, "shoulder_roll": 0.2, "shoulder_yaw": 0.0, "elbow": 1.3, "wrist_roll": 0.0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}
#                                    the arm of the standing pose (sim/cfg.py STAND), hanging with the forearm forward: where the solves of the ready posture and of the reach table start
CARRY_EMPTY_GRASP_M = (0.070, 0.2235, 0.015)   # URDF kinematics of CARRY_ARM_RAD, waist at zero: the grasp point's x, |y|, and z from the pelvis origin
CARRY_HELD_M = (0.08, 0.32, 0.16)  # ours: a HOLDING hand's carry pose = its grasp point at this x, |y| in the action frame and this far ABOVE the
#                                    pelvis origin, the hand's orientation unchanged (an empty hand under a leaning torso goes to the same
#                                    point, orientation free).  Straight open fingers then end 0.184 m in front of the ankles (URDF).  Checked
#                                    without physics (session's planner, arm joints only, from 0.12 m over the bench top): reachable at pelvis
#                                    1.0388 and 0.96 m for palm down, palm inwards (side grasp), fingers down and a 45 deg roll; at 0.80 m for
#                                    the first three; lower, only with the waist's help or from nearer the body (primitives_check l)
TUCK_LIFT_M = 0.05                 # ours: the hand first rises this much (or to the carry height when that is higher) before it comes back
TUCK_W_DEGS, TUCK_WACC_DEGS2 = 60.0, 240.0   # ours: top joint speed and acceleration of the empty arm's last leg (joint interpolation)
TUCK_SETTLE_S = 0.3                # ours
CARRY_NEAR_M = ((0.08, 0.27), (0.08, 0.23), (0.12, 0.23), (0.04, 0.25), (0.14, 0.20), (0.09, 0.16), (0.08, 0.15))   # ours: x, |y| of the carry pose of a holding hand nearer to the body's middle, for a place that has something beside
                                    #   the robot: in front of the open 4 C fridge its door (91 deg) took a bottle out of the right hand at |y| 0.32 (rua/bodies/unitree_h2plus/around.py room_at)
WALK_IN_BACK_M = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)          # where on the straight way into a station's place an empty hand's room is looked at (m before it)
CARRY_EMPTY_NEAR_M = ((0.07, 0.19, 0.0), (0.09, 0.16, 0.03), (0.10, 0.19, 0.08), (0.11, 0.15, 0.10), (0.11, 0.12, 0.16), (0.10, 0.18, 0.22), (0.06, 0.22, 0.05))      # ours: the same for an
                                    #   empty hand (HOST2_WALK_ROOM): the grasp point's x, |y|, and height over the usual carry pose's
TUCK_X_MAX_M = 0.22                # ours: "tucked" = no grasp point, fingertip or held object farther forward than the toes (0.160) plus
FOLD_TORSO_DEG = 5.0                           # ours, 12-22: base sets the torso upright first when it leans or turns by more than this (session._fold)
                                   #       0.06 (0.08 short of a station's front line when the robot stands at it at BASE_V_DEFAULT_M)
STAND_BOX_BEHIND_M = 0.120          # measured 12-21 (h2room): URDF collision meshes of model/usd/h2_plus.usd placed by the kinematics in the
STAND_BOX_HALF_WIDTH_M = 0.330      #   standing pose with the arms in the carry pose (sim/cfg.STAND): the torso reaches 0.120 m behind the ankles,
                                    #   the hanging hands' fingers 0.330 m to either side of the mid plane (the thumbs 0.214 m in front, inside
                                    #   TUCK_X_MAX_M)
FOOTPRINT_M = (-STAND_BOX_BEHIND_M, TUCK_X_MAX_M, -STAND_BOX_HALF_WIDTH_M, STAND_BOX_HALF_WIDTH_M)   # ours: the body-frame box (x_lo, x_hi,
                                    #   y_lo, y_hi) the body takes on the floor standing with its arms tucked (front = what tuck allows)
PRESS_TURNS_DEG = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0)      # ours: no orientation given = the finger along the axis with the smallest turn of the hand; when the
                                   #   arm has no solution for that, the hand turned about the finger by these (12-22: a key at z 0.92 with the palm inwards)
PRESS_SPEED_MS = 0.02              # ours: the fingertip's target advances this fast in the stroke
PRESS_NEAR_M, PRESS_NEAR_SPEED_MS = 0.005, 0.005   # ours: ... and this slowly from PRESS_NEAR_M before the face point (the action's xyz)
#                                    until the first touch, so that a stiff face is met gently
PRESS_FORCE_RANGE_N, PRESS_FORCE_DEFAULT_N = (1.0, CONTACT_STOP_N), 5.0   # ours: up to the contact level
PRESS_APPROACH_OK_M = 0.008        # ours: the approach may end this far from the stand-off point
PRESS_STALL_LAG_M = 0.006          # ours: the tip stopped while its target is this far ahead = it pushes on something
PRESS_HOLD_GAIN = 0.5              # ours: K_f of the held push (session._c_press, _twohand/forcehold.py): commanded push = force_n + K_f (force_n - measured)
PRESS_HOLD_FOLLOW = 0.2            # ours: in the hold the joint targets move this share of the way to the measured joints every control step
PRESS_HOLD_MEASURED = {            # measured 12-19 (primitives_check g, hold_on_rigid_face): the bench top, hold_s 1.0, the push along the axis read after
    "hold_s": 1.0,                 # every physics step.  along_normal: (force_n, the reading that ended the stroke, the hold's mean, its largest reading)
    "along_normal": ((5.0, 5.41, 5.15, 5.67), (10.0, 11.58, 10.16, 12.38), (20.0, 21.51, 20.12, 24.0)),
    "off_normal_deg": 12.3, "off_normal": (5.0, 15.34, 5.05, 14.93)}
DONE_HOLD_S = 0.5                  # the contract: done holds 0.5 s
XYZ_BOUNDS = ((-1.0, 1.5), (-1.5, 1.5), (-0.05, 2.4))   # ours: sanity bounds of any xyz in the action frame (not reachability)

POSTURE_WAIST_LEAN_MAX_DEG = 30.0   # URDF: the waist pitch's forward end; lean_deg beyond it comes from the hips
POSTURE = {                        # URDF: waist limits in degrees (the session clips to the URDF value in rad), heights as above
    "height_m": (PELVIS_SQUAT_M, PELVIS_STAND_M),
    "lean_deg": (-25.0, 90.0),     # + = forward.  -25 .. 30: waist_pitch_joint (URDF -0.43633 .. 0.5236 rad); beyond 30 the pelvis pitches at the hips,
    #                                up to 60 deg more (ours, from checks m).  The leg solve ends at 70: there the hip roll joints reach their URDF
    #                                limit (-0.467441 rad; the hip axes are canted), and at 65 and 70 a foot slipped 5-10 mm in three of four sweeps
    "turn_deg": (-100.0, 100.0),   # waist_yaw_joint +-1.7453 rad; + = to the left
    "side_deg": (-30.0, 30.0),     # waist_roll_joint +-0.5236 rad; + = the shoulders go to the right
}


def _finger_joints(side):
    return {f"{side}_{k}": tuple(v) for k, v in FINGER_LIMIT_RAD.items()}


def aperture_max(shape):
    return APERTURE_TABLE[shape][0] if shape in APERTURE_TABLE else None


# turn(regrip=True) (regrip.py; names and meaning as in rua/bodies/unitree_g1d_dex3/spec.py REGRIP_*, all ours)
REGRIP_ARC_STEP_DEG, REGRIP_JUMP_RAD = 10.0, 0.6      # the arc is solved on the robot model in these steps; neighbours further apart are not one motion
REGRIP_LONG_DEG = 200.0               # an arc this long is taken as it is; else the elbow is swung through the arm's free direction for a longer one,
REGRIP_ELBOWS, REGRIP_ELBOW_RAD = 8, 0.15      # ... up to this many steps of this size each way
REGRIP_SWIVEL_RADS = 1.0              # joint rate of the elbow's own motion before the first stroke (the hand stays)
REGRIP_MIN_STROKE_DEG, REGRIP_TOL_DEG = 15.0, 3.0      # a grip that could turn less is not worth opening the hand for; a turn within this is done
REGRIP_OPEN_M = {"tip": 0.020, "nip": 0.016}      # to swing back the fingers open by this much at the pads, along the shape's own curve ...
REGRIP_OPEN_WIDE_M = 0.040            # ... every other shape (measured 12-22: opened by 20 mm round a 58 mm cap the thumb met it, 58 N, in a swing at 90 deg/s)
REGRIP_SMALL_SHAPES, REGRIP_SMALL_RADS = ("nip", "tip"), 0.5      # a small light thing between two fingertips: opened and closed at this joint rate
REGRIP_BACK_DEGS, REGRIP_GRIPS_MAX = 60.0, 24
REGRIP_TIGHTEN_RAD, REGRIP_TIGHTEN_MAX = 0.02, 8      # closing again finds no grip at the first finger places: close on by this much, up to so often
REGRIP_CENTRE_M = 0.020               # a centre given this near the place the hand grips means the axis of the held thing: the turn is about the grip itself
REGRIP_EXTRA_STEPS = 100              # control steps a stretch may take beyond its planned length (settling)

SPEC = C.Spec(
    name=NAME,
    frame_origin="the midpoint between the two ankle joints, on the floor (it moves and turns with the feet, not with the pelvis or waist)",
    xyz_bounds=XYZ_BOUNDS,
    grasp_point={s: {"link": PALM_LINK.format(side=s), "xyz": GRASP_POINT[s]} for s in C.HANDS},
    shapes={k: {"what": SHAPE_WHAT[k], "aperture_max_m": aperture_max(k)} for k in SHAPE_WHAT},
    finger_joints={s: _finger_joints(s) for s in C.HANDS},
    fingertips=("index",),
    posture=dict(POSTURE),
    press_force_range_n=PRESS_FORCE_RANGE_N,
    press_force_default_n=PRESS_FORCE_DEFAULT_N,
    base_v_range_m=BASE_V_RANGE_M,
    base_v_default_m=BASE_V_DEFAULT_M,
    base_yaw=True,
    actuate_symbolic=True,
    move_speed_range_m_s=MOVE_SPEED_RANGE_M_S,
    push_range_n=PUSH_RANGE_N,
    turn_regrip=True,
    notes={"pelvis": "held by the simulator through five virtual driven joints, x / y / z / yaw / pitch (no balance controller, no walking); "
                     "the pitch joint only moves when posture leans from the hips", "aperture_table": APERTURE_TABLE_SOURCE},
)
