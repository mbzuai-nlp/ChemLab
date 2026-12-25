"""Isaac Lab articulation config of the Unitree G1-D + Dex3-1 body (USD built by model/build_usd.py from model/g1_d_with_dex3_1.urdf).

Used by this body's session.py, which rua/host2 runs; checks/smoke.py loads it by path.

Where every number comes from
  effort / velocity limits   the URDF <limit effort velocity> of each joint (Unitree's file), written into the simulator as hard limits
                             (effort_limit_sim / velocity_limit_sim).  EXCEPT the column's speed: with PhysX's joint speed limit set to the
                             URDF's 0.05 m/s the loaded column does not move at all (measured: 500 N drive, 269 N load, 0 mm in 2 s; it
                             moves as soon as the limit is 1 m/s).  So PhysX gets a wide 1 m/s and the real 0.05 m/s is COLUMN_MAX_SPEED,
                             to be kept by whoever commands the column (ramp the target; checks/smoke.py does).  (The URDF importer had
                             also written the 0.05 m/s as 2.86 m/s: it applied the rad->deg factor to a prismatic joint.)
  arm + hand stiffness / damping / armature
                             Isaac Lab's own config of the same arm joints with the same Dex3 hand,
                             isaaclab_assets/robots/unitree.py :: G129_CFG_WITH_DEX3_BASE_FIX (arms 100/100/40/40/20 N m/rad, 15/15/8/8/4 N m s/rad,
                             armature 0.03; hands 8 / 1.5, armature 0.03).  Starting values, not Unitree firmware gains.  That config uses
                             IdealPDActuatorCfg with joint friction 0.03 / 0.5; here the same PD law runs as PhysX's implicit drive
                             (ImplicitActuatorCfg) and no joint friction is set (the URDF has no <dynamics>).
                             ARM_GAINS_STIFF is the other Isaac Lab reference (G1_INSPIRE_FTP_CFG: 3000 / 100, armature 0.001), kept for comparison.
  CHANGED 12-19 (round 4): the column's and the waist's EFFORT limits are the URDF's again (500 N a stage, 80 / 30 N m), not the vendor
                             sim's 5000 N / 2000 N m; the wheels' 8 N m is written out; gains and the column's 1 m/s stay as below.
  CHANGED 12-18 (round 3): Unitree's own Isaac Lab sim of this robot (rua/bodies/_vendor/unitree_sim_isaaclab, Apache-2.0) now gives
                             the robot's gravity (off: the base is carried, see session.py), wheels/casters (0 / 1), column (1e5 / 1e3,
                             5000 N, 1 m/s), waist (1e5 / 1e3, 2000 N m) (ARM_GAINS_UNITREE is kept for reference but not used: the tuck stalled with it, spec.py).  The notes below are the
                             earlier values' history.
  column, waist, wheels      (before 12-18) no reference config exists.  Plain drives sized from the URDF limits:
                             column  position drive, 1e6 N/m (0.27 mm sag under the 269 N upper body; 1e5 sagged 2.5 mm), 2e3 N s/m.  Damping is kept
                             low on purpose: PhysX (TGS) reports a steady 0.02 m/s joint speed on the loaded, standing column, and the damping
                             term turns that into extra sag (1e4 N s/m: 1.05 mm short of target; 2e3: 0.46 mm; measured)
                             waist pitch (joint "Yaw_Joint", vendor naming)  4000 N m/rad (80 N m at 0.02 rad), 200 N m s/rad
                             waist yaw   (joint "torso_Joint")                1500 N m/rad (30 N m at 0.02 rad),  60 N m s/rad
                             wheels  velocity drive, stiffness 0, damping 40 N m s/rad (the 8 N m limit is reached at 0.2 rad/s error)
  casters                    passive: stiffness 0, damping 0, no limits (the URDF gives none)
                             A velocity drive does not hold a position: a controller that wants the base to stand still for long should
                             hold the wheel angles (stiffness > 0) while stopped; not done here.
  wheels' collision          cylinders (rear casters 5.6 mm smaller), authored in the USD entry file: see model/build_usd.py
  self-collision             off by default, as in both Isaac Lab G1 configs (convex hulls of neighbouring links overlap); see checks/smoke_result.json
  initial pose               chassis origin 0.113 m above the floor (drive wheel bottom is 0.1114 m below it), column down,
                             waist straight, arms hanging at the sides (elbow 1.2 rad = forearm pointing down-forward, inside the chassis footprint)
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

HERE = os.path.dirname(os.path.abspath(__file__))
USD_PATH = os.path.normpath(os.path.join(HERE, "..", "model", "usd", "g1_d_with_dex3_1.usd"))

# geometry constants read from the vendor URDF / meshes (model/reach.py, checks/smoke.py use them)
WHEEL_RADIUS = 0.0849          # Left_Wheel_Link.STL radius about its axle
WHEEL_TRACK = 0.4062           # distance between the two wheel joints (y = +-0.2031)
CASTER_WHEEL_RADIUS = 0.0315   # Caster_*_Wheel_Link.STL
CHASSIS_FRONT_X = 0.2727       # AGV_link.STL max x
FLOOR_BELOW_ORIGIN = 0.1114    # drive wheel bottom below the AGV_link origin
GRASP_X = 0.09                 # grasp point on the palm link's +x axis
COLUMN_MAX_SPEED = 0.05        # m/s per stage, URDF <limit velocity>; enforced by the commander, see above

WHEELS = ["Left_Wheel_Joint", "Right_Wheel_Joint"]
CASTERS = ["Caster_.*_Joint"]
COLUMN = ["LZ_mt_Joint", "LZ_it_Joint"]
WAIST_PITCH, WAIST_YAW = "Yaw_Joint", "torso_Joint"
ARM = [".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint", ".*_wrist_roll_joint",
       ".*_wrist_pitch_joint", ".*_wrist_yaw_joint"]
HAND = [".*_hand_.*_joint"]

ARM_GAINS_DEX3 = dict(                       # G129_CFG_WITH_DEX3_BASE_FIX
    stiffness={".*_shoulder_pitch_joint": 100.0, ".*_shoulder_roll_joint": 100.0, ".*_shoulder_yaw_joint": 40.0, ".*_elbow_joint": 40.0,
               ".*_wrist_.*_joint": 20.0},
    damping={".*_shoulder_pitch_joint": 15.0, ".*_shoulder_roll_joint": 15.0, ".*_shoulder_yaw_joint": 8.0, ".*_elbow_joint": 8.0,
             ".*_wrist_.*_joint": 4.0},
    armature=0.03)
ARM_GAINS_STIFF = dict(stiffness=3000.0, damping=100.0, armature=0.001)      # G1_INSPIRE_FTP_CFG (G1_29DOF_CFG with damping 100)
# Unitree's own G1-D arm drive (rua/bodies/_vendor/unitree_sim_isaaclab/robots/unitree_g1d.py G1D_ARM_ACTUATOR, Apache-2.0): with the
# robot's gravity off (the carried base, below) these gains hold the arm without sag.  No armature there: the joint keeps the URDF's.
ARM_GAINS_UNITREE = dict(stiffness={".*_shoulder_.*_joint": 300.0, ".*_elbow_joint": 400.0, ".*_wrist_.*_joint": 400.0},
                         damping={".*_shoulder_.*_joint": 3.0, ".*_elbow_joint": 2.5, ".*_wrist_.*_joint": 2.5}, armature=None)

# <limit effort> of model/g1_d_with_dex3_1.urdf (unitree_ros g1_d_description + dex3_1, BSD-3-Clause), N or N m:
# Left/Right_Wheel_Joint 8, LZ_mt_Joint / LZ_it_Joint 500 each, Yaw_Joint (waist pitch) 80, torso_Joint (waist yaw) 30; arms and hands below.
URDF_EFFORT = {"wheel": 8.0, "column": 500.0, "waist_pitch": 80.0, "waist_yaw": 30.0}

TUCKED = {
    "LZ_mt_Joint": 0.0, "LZ_it_Joint": 0.0, "Yaw_Joint": 0.0, "torso_Joint": 0.0,
    ".*_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.15, "right_shoulder_roll_joint": -0.15, ".*_shoulder_yaw_joint": 0.0,
    ".*_elbow_joint": 1.2, ".*_wrist_.*_joint": 0.0, ".*_hand_.*_joint": 0.0, ".*Wheel_Joint": 0.0, "Caster_.._Joint": 0.0,
}


def make_cfg(prim_path="/World/Robot", arm_gains=None, self_collision=False, pos=(0.0, 0.0, 0.113)):
    g = dict(ARM_GAINS_DEX3 if arm_gains is None else arm_gains)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, retain_accelerations=True, linear_damping=0.0, angular_damping=0.0,
                                                         max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=self_collision, fix_root_link=False,
                                                                       solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=(0.0, 0.0, 0.0, 1.0), joint_pos=dict(TUCKED), joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        # wheels / casters, column, waist: Unitree's G1-D drives (_vendor/unitree_sim_isaaclab/robots/unitree_g1d.py G1D_BASE_ACTUATORS)
        actuators={
            # effort limits (round 4): the URDF's <limit effort> wherever the URDF gives one (URDF_EFFORT below) - the real product's
            # data - in place of the vendor sim's convenience numbers (column 5000 N, waist 2000 N m); stiffness / damping stay the vendor sim's
            "wheels": ImplicitActuatorCfg(joint_names_expr=WHEELS, stiffness=0.0, damping=1.0, effort_limit_sim=URDF_EFFORT["wheel"]),
            "casters": ImplicitActuatorCfg(joint_names_expr=CASTERS, stiffness=0.0, damping=1.0),                 # the URDF gives the casters no limit
            "column": ImplicitActuatorCfg(joint_names_expr=COLUMN, stiffness=1.0e5, damping=1.0e3, effort_limit_sim=URDF_EFFORT["column"],
                                          velocity_limit_sim=1.0),
            "waist": ImplicitActuatorCfg(joint_names_expr=[WAIST_PITCH, WAIST_YAW], stiffness=1.0e5, damping=1.0e3,
                                         effort_limit_sim={WAIST_PITCH: URDF_EFFORT["waist_pitch"], WAIST_YAW: URDF_EFFORT["waist_yaw"]}),
            "arms": ImplicitActuatorCfg(joint_names_expr=ARM, stiffness=g["stiffness"], damping=g["damping"], armature=g["armature"],
                                        effort_limit_sim={".*_shoulder_.*_joint": 25.0, ".*_elbow_joint": 25.0, ".*_wrist_roll_joint": 25.0,
                                                          ".*_wrist_pitch_joint": 5.0, ".*_wrist_yaw_joint": 5.0},
                                        velocity_limit_sim={".*_shoulder_.*_joint": 37.0, ".*_elbow_joint": 37.0, ".*_wrist_roll_joint": 37.0,
                                                            ".*_wrist_pitch_joint": 22.0, ".*_wrist_yaw_joint": 22.0}),
            "hands": ImplicitActuatorCfg(joint_names_expr=HAND, stiffness=8.0, damping=1.5, armature=0.03,
                                         effort_limit_sim={".*_hand_thumb_0_joint": 2.45, ".*_hand_thumb_[12]_joint": 1.4,
                                                           ".*_hand_(index|middle)_._joint": 1.4},
                                         velocity_limit_sim={".*_hand_thumb_0_joint": 3.14, ".*_hand_thumb_[12]_joint": 12.0,
                                                             ".*_hand_(index|middle)_._joint": 12.0}),
        },
    )


G1D_DEX3_CFG = make_cfg()
