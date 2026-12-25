"""Isaac Lab articulation config of the Unitree H2 Plus body (USD built by model/build_usd.py from Unitree's H2_Plus.urdf).

Used by this body's session.py, which rua/host2 runs; checks/smoke.py loads it by path.

Where every number comes from
  effort / velocity limits   the URDF <limit effort velocity> of each of the 75 joints (Unitree's file, read at import time through
                             model/kin.py), written into the simulator as hard limits (effort_limit_sim / velocity_limit_sim).
  stiffness / damping        NOT Unitree data: the URDF has no gains and Isaac Lab ships no H2 config.  One plain rule for every joint,
                             sized from the URDF effort limit:
                               stiffness = effort_limit / 0.05 rad   (the drive saturates at a 0.05 rad position error)
                               damping   = stiffness * 0.05 s        (overdamped, time constant about 0.05 s)
                             e.g. hip / knee 360 N m -> 7200 N m/rad, 360 N m s/rad; shoulder pitch 130 -> 2600 / 130; elbow 60 -> 1200 / 60;
                             wrist pitch / yaw 10 -> 200 / 10; finger DIP 0.189 -> 3.8 / 0.19.  These are position-hold gains for a
                             body whose pelvis is held (like Isaac Lab's fixed-root G1 manipulation configs, 3000 / 5000 N m/rad there),
                             not walking gains (H1_CFG uses 150-200 N m/rad for the legs) and not Unitree firmware gains.
                             PhysX implicit PD drive (ImplicitActuatorCfg).
  armature / joint friction  none set by default (the URDF has no <dynamics>).  HAND_ARMATURE can be passed to make_cfg (Isaac Lab uses
                             0.001 for the hands of G1_INSPIRE_FTP_CFG); checks/smoke_result.json says which value the checks ran with.
  self-collision             off by default, as in Isaac Lab's H1 / G1 configs (convex hulls of neighbouring links overlap).
  initial pose               pelvis 1.0388 m above the floor = the lowest point of the foot collision mesh with all leg joints at 0
                             (model/kin.py body_constants), legs straight, waist and head 0, arms hanging at the sides:
                             shoulder roll 0.2 rad outwards, elbow 1.3 rad (URDF zero has the forearms pointing straight forward;
                             +1.57 rad on the elbow is a straight arm), hands open (all finger joints 0).
  pelvis held                not in the asset (the USD root is free).  make_cfg(fix_root=True) asks Isaac Lab to pin the root link to the
                             world at spawn time (ArticulationRootPropertiesCfg.fix_root_link); the held pelvis is then moved with
                             write_root_link_pose_to_sim_index.  finish_fix_root() must be called after spawning (see its docstring).
                             session.py does not move the pinned root: after spawning it switches that fixed joint off and puts
                             five virtual driven joints (x, y, z slides, a yaw and a pitch hinge; session.add_pelvis_hold, gains in spec.py HOLD_*)
                             between the world and the pelvis, so the pelvis moves with velocity.  checks/smoke.py still uses the pinned root.
"""
import os
import sys

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.normpath(os.path.join(HERE, "..", "model"))
USD_PATH = os.path.join(MODEL_DIR, "usd", "h2_plus.usd")

sys.path.insert(0, MODEL_DIR)
import kin  # noqa: E402

_M = kin.Model()
_C = kin.body_constants(_M)

# geometry constants read from the vendor URDF / meshes
PELVIS_HEIGHT_STANDING = round(_C["pelvis_height_standing"], 4)     # 1.0388
TOES_X = round(_C["toes_x"], 4)                                     # 0.1815 in front of the pelvis origin
HEEL_X = round(_C["heel_x"], 4)                                     # -0.0585
GRASP = {s: tuple(float(x) for x in v) for s, v in kin.GRASP.items()}          # grasp point in the <side>_hand_C_MC frame
PALM_LINK = "{side}_hand_C_MC"

POS_ERR_AT_LIMIT = 0.05      # rad
DAMPING_TIME = 0.05          # s


def _is(group):
    def f(j):
        if group == "legs":
            return any(k in j for k in ("_hip_", "_knee_", "_ankle_"))
        if group == "waist":
            return j.startswith("waist_")
        if group == "head":
            return j.startswith("head_")
        if group == "arms":
            return any(k in j for k in ("_shoulder_", "_elbow_", "_wrist_"))
        if group == "hands":
            return any(f"_{k}_" in j for k in kin.FINGERS)
    return f


GROUPS = {g: [j for j in _M.movable if _is(g)(j)] for g in ("legs", "waist", "head", "arms", "hands")}
assert sum(len(v) for v in GROUPS.values()) == len(_M.movable) == 75 and len(GROUPS["hands"]) == 44, {k: len(v) for k, v in GROUPS.items()}
EFFORT = dict(_M.effort)
VELOCITY = dict(_M.velocity)
STIFFNESS = {j: EFFORT[j] / POS_ERR_AT_LIMIT for j in _M.movable}
DAMPING = {j: STIFFNESS[j] * DAMPING_TIME for j in _M.movable}
LIMITS = dict(_M.limits)

STAND = {j: 0.0 for j in _M.movable}
STAND.update({"left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2, "left_elbow_joint": 1.3, "right_elbow_joint": 1.3})


def make_cfg(prim_path="/World/Robot", fix_root=False, self_collision=False, pos=(0.0, 0.0, PELVIS_HEIGHT_STANDING), hand_armature=None,
             joint_pos=None, contact_sensors=False, rot=(0.0, 0.0, 0.0, 1.0)):
    """contact_sensors=True puts PhysX contact reporting on every link (needed by Isaac Lab's ContactSensor; session.py uses it);
    rot = the pelvis quaternion (x, y, z, w) at spawn.  Both added 12-18 for session.py; the defaults are what the smoke checks ran."""
    def group(g, armature=None):
        js = GROUPS[g]
        return ImplicitActuatorCfg(joint_names_expr=list(js), stiffness={j: STIFFNESS[j] for j in js}, damping={j: DAMPING[j] for j in js},
                                   effort_limit_sim={j: EFFORT[j] for j in js}, velocity_limit_sim={j: VELOCITY[j] for j in js},
                                   armature=armature)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            activate_contact_sensors=bool(contact_sensors),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, retain_accelerations=False, linear_damping=0.0, angular_damping=0.0,
                                                         max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=self_collision, fix_root_link=fix_root,
                                                                       solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=tuple(rot), joint_pos=dict(STAND if joint_pos is None else joint_pos),
                                                   joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.0,
        actuators={"legs": group("legs"), "waist": group("waist"), "head": group("head"), "arms": group("arms"),
                   "hands": group("hands", hand_armature)},
    )


def finish_fix_root(prim_path, stage=None):
    """Call once after Articulation(make_cfg(..., fix_root=True)) and before sim.reset().
    Isaac Lab's fix_root_link creates the world-pelvis fixed joint and moves PhysicsArticulationRootAPI from `pelvis` to its parent prim,
    but the URDF importer also wrote NewtonArticulationRootAPI on `pelvis`, and with that schema left the prim still counts as an
    articulation root (Isaac Lab then finds two roots and refuses to initialise).  This removes the left-over root schemas from the
    spawned pelvis prim only (an edit on the stage of the running simulation, not on the asset files)."""
    from pxr import UsdPhysics

    from isaaclab.sim.utils.stage import get_current_stage
    stage = stage or get_current_stage()
    pelvis = stage.GetPrimAtPath(f"{prim_path}/Geometry/pelvis")
    for name in list(pelvis.GetAppliedSchemas()):
        if "ArticulationRoot" in name or name == "PhysxArticulationAPI":
            pelvis.RemoveAppliedSchema(name)
    return dict(pelvis_schemas=list(pelvis.GetAppliedSchemas()), parent_schemas=list(pelvis.GetParent().GetAppliedSchemas()),
                pelvis_still_root=bool(pelvis.HasAPI(UsdPhysics.ArticulationRootAPI)))


H2PLUS_CFG = make_cfg()
H2PLUS_HELD_CFG = make_cfg(fix_root=True)
