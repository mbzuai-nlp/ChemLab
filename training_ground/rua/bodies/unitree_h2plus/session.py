"""The primitives of the Unitree H2 Plus body: one Session owns the robot in an Isaac Lab scene and runs the two-hand action contract
(rua/bodies/_twohand/contract.py) on it.  act(action) -> {"outcome", "state"}, observe() -> state.  Not wired into rua/isaac/host.py.

The pelvis is HELD by the simulator: the robot does not balance or walk.  The hold is five virtual driven joints between the world
and the pelvis (x, y, z slides, a yaw hinge and a pitch hinge, stiff position drives; roll locked; the pitch hinge moves only when
posture leans from the hips, with the legs following by inverse kinematics so the feet stay flat in place), added to the spawned robot by
add_pelvis_hold() below - so the pelvis MOVES WITH VELOCITY and what the hands hold is carried by physics.  What the hold would hide
is put back as rules of this file: a centre-of-mass rule (balance), and the hold's force and moment are reported in every outcome.

Scene-specific things are arguments: `objects` (name -> (RigidObject, prim path); spawned with activate_contact_sensors=True),
`stations` (name -> {origin_xy, direction_xy, facing_yaw [, u_range]}), where the robot stands at the start.

Use:   robot = spawn(prim_path, base_xy, base_yaw)          # before sim.reset()
       sim.reset()
       ses = Session(sim, robot, prim_path, objects=..., stations=..., base_xy=..., base_yaw=..., extra_assets=[...]); ses.start()
Every constant is in spec.py; manual.py states the same numbers.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import around as AW
from . import close_on as CO
from . import link_words as LW
from . import regrip
from . import spec as S
from . import touch_load as TL
from ..unitree_g1d_dex3 import thing_felt as TF
from .._twohand import contract as C
from .._twohand import press as PRESS
from .._twohand import robot_gives as RG
from .._twohand import trace as TRACE
from .._twohand.forcehold import ForceHold
from .._twohand.worldcontact import WorldContact, own_part, short_name
from .sim import cfg as CFG

kin = CFG.kin
G = 9.81
R_REF = np.array(S.PALM_REF_COLUMNS, float).T          # palm frame axes (columns) in the action frame at "palm down, fingers forward"


# ---------------------------------------------------------------- small maths
def rot_axis(axis, ang):
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def quat_R(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_quat(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    return [float(v) for v in q]


def step_about(R, axis):
    """The angle (rad) of the small rotation R about the unit axis, what a turn sums up step by step: HOST2_TURN_TRUE=1 as the first body's kin.step_about; 0: by log_R as before."""
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    return KM.step_about(R, axis) if KM.TURN_TRUE else float(log_R(R) @ axis)


def log_R(R):
    """Rotation vector of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    ang = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(w)
    if n < 1e-9:
        if c > 0:
            return np.zeros(3)
        a = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))             # a turn of pi: the axis from the diagonal
        i = int(np.argmax(a))
        a = np.sign(R[i] + (np.arange(3) == i)) * a
        return a / max(np.linalg.norm(a), 1e-9) * math.pi
    return w / n * ang


def exp_R(w):
    a = float(np.linalg.norm(w))
    return np.eye(3) if a < 1e-12 else rot_axis(w / a, a)


def Rz(a):
    return rot_axis((0.0, 0.0, 1.0), a)


def euler_H(yaw_deg, pitch_deg, roll_deg):
    """The hand's orientation H = Rz(yaw) Ry(pitch) Rx(roll); H = identity is palm down, fingers forward."""
    return Rz(math.radians(yaw_deg)) @ rot_axis((0, 1, 0), math.radians(pitch_deg)) @ rot_axis((1, 0, 0), math.radians(roll_deg))


def _np(x):
    x = x.torch if hasattr(x, "torch") else x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def masses_now(objects) -> dict:
    """{name: kg} of scene objects ({name: (asset, path)}) as the physics has them now.  Isaac Lab's data.body_mass is a copy made when the simulation started: a container that
    weighs what is in it (HOST2_CONTENT_MASS), a cap made lighter or glass that the hood's clamp holds stood there with the old mass (the G1-D reads the physics too)."""
    out = {}
    for n, (a, _path) in objects.items():
        v = getattr(a, "root_view", None) or getattr(a, "root_physx_view", None)
        out[n] = float(np.asarray(_np(v.get_masses() if hasattr(v, "get_masses") else a.data.body_mass), float).reshape(-1).sum())
    return out


# ---------------------------------------------------------------- spawn
def filter_self_collision(prim_path, stage=None):
    """Self-collision is switched on for the articulation and then narrowed to the HANDS by filtered pairs:
      * every pair with a link that is not a hand link is filtered (arms / torso / legs behave as with self-collision off: their
        single convex hulls overlap at rest, sim/cfg.py);
      * inside a hand the palm is filtered against the links joined to it through a massless two-axis knuckle link (thumb metacarpal,
        the five proximal phalanges, the little finger's metacarpal): PhysX filters only direct parent-child pairs by itself, and the
        palm's hull overlaps the thumb metacarpal's at rest - that overlap is what made the hand jitter with self-collision on
        (checks/smoke_result.json b2: 4.5 rad/s at rest; with these pairs filtered 0.02 rad/s).
    Finger against finger, thumb against finger and hand against hand stay physical.  No mass, limit or offset is changed."""
    from pxr import Usd, UsdPhysics

    from isaaclab.sim.utils.stage import get_current_stage
    stage = stage or get_current_stage()
    bodies = [p for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    path = {p.GetName(): p.GetPath() for p in bodies}
    hand = {n for n in path if "hand_C_MC" in n or any(f"_{f}_" in n for f in S.FINGERS)}
    n_pairs = 0
    for p in bodies:
        n = p.GetName()
        if n not in hand:
            targets = [m for m in path if m != n]
        else:
            s = n.split("_")[0]
            targets = []
            if n.endswith("hand_C_MC"):
                targets = [f"{s}_{f}_PP" for f in S.FINGERS] + [f"{s}_thumb_MC", f"{s}_pinky_MC"] + [f"{s}_{f}_MCP_VL" for f in S.FINGERS[1:]]
            elif n.endswith("pinky_MC"):
                targets = [f"{s}_pinky_PP"]
        if targets:
            rel = UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
            for m in targets:
                if m in path:
                    rel.AddTarget(path[m])
                    n_pairs += 1
    return n_pairs


HOLD_LINKS = ("hold_base_link", "hold_x_link", "hold_y_link", "hold_z_link", "hold_yaw_link")              # virtual: not robot links
HOLD_JOINTS = ("hold_x_joint", "hold_y_joint", "hold_z_joint", "hold_yaw_joint", "hold_pitch_joint")       # virtual: not robot joints
HOLD_HINGES = ("hold_yaw_joint", "hold_pitch_joint")


def add_pelvis_hold(prim_path, stage=None):
    """Replace the world-pelvis fixed joint Isaac Lab made (fix_root_link) by the simulator's hold as driven joints:
        world =fixed= hold_base_link -x slide- hold_x_link -y slide- hold_y_link -z slide- hold_z_link -yaw hinge- hold_yaw_link
              -pitch hinge- pelvis
    The five virtual links lie at the pelvis origin, have no collision shape and S.HOLD_LINK_MASS_KG each; the robot's own links,
    masses, limits and joint offsets are not touched (an edit on the stage of the running simulation, not on the asset files).
    Roll of the pelvis stays locked (there is no joint for it); the pitch joint is what a lean from the hips turns."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.utils.stage import get_current_stage
    stage = stage or get_current_stage()
    pelvis = stage.GetPrimAtPath(f"{prim_path}/Geometry/pelvis")
    root = pelvis.GetParent()
    off = []
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(p)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            if pelvis.GetPath() in list(b0) + list(b1) and (not b0 or not b1):
                p.SetActive(False)
                off.append(str(p.GetPath()))
    if not off:
        raise RuntimeError("add_pelvis_hold: no world-pelvis fixed joint found (spawn with fix_root=True first)")
    local = UsdGeom.Xformable(pelvis).GetLocalTransformation()
    world = UsdGeom.Xformable(pelvis).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    links = []
    for name in HOLD_LINKS:
        x = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild(name))
        x.AddTransformOp().Set(local)
        prim = x.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        m = UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(float(S.HOLD_LINK_MASS_KG))
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(*([float(S.HOLD_LINK_INERTIA)] * 3)))
        m.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        links.append(prim.GetPath())
    fj = UsdPhysics.FixedJoint.Define(stage, root.GetPath().AppendChild("hold_world_joint"))
    fj.CreateBody1Rel().SetTargets([links[0]])
    fj.CreateLocalPos0Attr(Gf.Vec3f(world.ExtractTranslation()))
    fj.CreateLocalRot0Attr(Gf.Quatf(world.ExtractRotationQuat()))
    fj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    fj.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    chain = links + [pelvis.GetPath()]
    for i, (name, axis) in enumerate(zip(HOLD_JOINTS, ("X", "Y", "Z", "Z", "Y"))):
        hinge = name in HOLD_HINGES
        j = (UsdPhysics.RevoluteJoint if hinge else UsdPhysics.PrismaticJoint).Define(stage, root.GetPath().AppendChild(name))
        j.CreateAxisAttr(axis)
        j.CreateBody0Rel().SetTargets([chain[i]])
        j.CreateBody1Rel().SetTargets([chain[i + 1]])
        j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        lo, hi = (-1440.0, 1440.0) if hinge else (-1000.0, 1000.0)          # far outside any use (deg / m)
        j.CreateLowerLimitAttr(lo)
        j.CreateUpperLimitAttr(hi)
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular" if hinge else "linear")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(float(S.HOLD_TURN_K_NM_RAD * math.pi / 180.0 if hinge else S.HOLD_K_N_M))
        d.CreateDampingAttr(float(S.HOLD_TURN_D_NMS_RAD[name] * math.pi / 180.0 if hinge else S.HOLD_D_NS_M))
    return {"fixed_joint_switched_off": off, "links": [str(x) for x in links]}


def finger_skin(prim_path, stage) -> int:
    """The lab's robot-pad friction on both hands' links (palm and fingers), when HOST2_FINGER_SKIN=1 (_twohand/skin.py); returns the number of links."""
    from .._twohand import skin

    return skin.bind(stage, prim_path, lambda n: n.startswith(tuple(f"{s}_{g}" for s in C.HANDS for g in ("hand_",) + tuple(f"{f}_" for f in S.FINGERS))))


def spawn(prim_path="/World/Robot", base_xy=(0.0, 0.0), base_yaw=0.0):
    """The held robot standing with the action frame's origin at base_xy (world) facing base_yaw (rad).  Call before sim.reset()."""
    from pxr import Sdf, Usd, UsdPhysics

    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.app.settings_manager import get_settings_manager
    from isaaclab.assets import Articulation
    from isaaclab.sim.utils.stage import get_current_stage

    get_settings_manager().set_bool("/physics/disableContactProcessing", False)        # contact reports are read by the session
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    ax = float(kin.body_constants(kin.Model())["foot_frame"]["left"][0])
    # the robot is spawned at the world origin, unturned; where it stands is the start value of the virtual hold joints
    cfg = CFG.make_cfg(prim_path, fix_root=True, self_collision=bool(S.HAND_SELF_COLLISION), pos=(0.0, 0.0, CFG.PELVIS_HEIGHT_STANDING),
                       hand_armature=S.HAND_ARMATURE, contact_sensors=True)
    cfg.init_state.joint_pos = {**cfg.init_state.joint_pos, "hold_x_joint": base_xy[0] - ax * c, "hold_y_joint": base_xy[1] - ax * s,
                                "hold_z_joint": 0.0, "hold_yaw_joint": float(base_yaw), "hold_pitch_joint": 0.0}
    lin = HOLD_JOINTS[:3]
    cfg.actuators["pelvis_hold"] = ImplicitActuatorCfg(
        joint_names_expr=list(HOLD_JOINTS), stiffness={**{j: S.HOLD_K_N_M for j in lin}, **{j: S.HOLD_TURN_K_NM_RAD for j in HOLD_HINGES}},
        damping={**{j: S.HOLD_D_NS_M for j in lin}, **{j: S.HOLD_TURN_D_NMS_RAD[j] for j in HOLD_HINGES}}, effort_limit_sim={j: S.HOLD_EFFORT_LIMIT for j in HOLD_JOINTS},
        velocity_limit_sim={j: S.HOLD_VELOCITY_LIMIT for j in HOLD_JOINTS})
    robot = Articulation(cfg)
    CFG.finish_fix_root(prim_path)
    stage = get_current_stage()
    add_pelvis_hold(prim_path, stage)
    # Isaac Lab's activate_contact_sensors does not reach the nested link prims of this USD: put the contact report API on every link
    for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() not in HOLD_LINKS:
            if "PhysxContactReportAPI" not in p.GetAppliedSchemas():
                p.AddAppliedSchema("PhysxContactReportAPI")
            p.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    if S.HAND_SELF_COLLISION:
        filter_self_collision(prim_path, stage)
    finger_skin(prim_path, stage)
    return robot


# ---------------------------------------------------------------- kinematics of pelvis -> palm
class Chain:
    def __init__(self, model, side):
        self.side = side
        self.recs = [model.joint_of[l] for l in model.chain(S.PALM_LINK.format(side=side))]
        self.joints = [r["name"] for r in self.recs if r["type"] != "fixed"]

    def fk(self, q, pt):
        """q: {joint: rad}.  Returns point (pelvis frame), palm rotation, [(joint, axis, origin)]."""
        R, p, js = np.eye(3), np.zeros(3), []
        for r in self.recs:
            p = p + R @ r["xyz"]
            R = R @ r["R"]
            if r["type"] != "fixed":
                a = R @ r["axis"]
                js.append((r["name"], a, p))
                R = rot_axis(a, q[r["name"]]) @ R
        return p + R @ pt, R, js


class Task:
    """One hand's goal for the servo: ref(s) -> (point in the action frame, palm rotation or None); pt = the point's palm-frame offset."""

    def __init__(self, side, pt, ref, moving=True):
        self.side, self.pt, self.ref, self.moving = side, np.asarray(pt, float), ref, moving


class Refused(Exception):
    def __init__(self, reason, message, **extra):
        super().__init__(message)
        self.reason, self.message, self.extra = reason, message, extra


class _Eyes:
    """HOST2_THING_FELT: this body's readings under the names unitree_g1d_dex3/thing_felt.py asks for."""
    def __init__(self, ses):
        self.ses, self.felt, self.obj_names = ses, ses.felt, ses.onames
        self.sense_links = {s: [f"{s}_{g}" for g in ("palm", "forearm") + S.FINGERS] for s in C.HANDS}
        self.si = {l: i for i, l in enumerate(l for v in self.sense_links.values() for l in v)}

    @property
    def f_raw(self):
        return None, np.array([self.ses.mat[self.ses.cl[tuple(l.split("_", 1))]].sum(0) for l in self.si]), None

    q = property(lambda self: self.ses.q)
    substeps = S.SUBSTEPS
    felt_slim = property(lambda self: getattr(self.ses, "felt_slim", True))
    tgt = property(lambda self: self.ses.q_cmd)

    def to_action(self, p_w):
        return self.ses.to_action(p_w)

    def grip_centre(self, side):
        return self.ses.grip_centre(side)

    def _step(self, n):
        self.ses._step(n)

    def felt_mass(self, n):
        return self.ses.omass.get(n, 0.0)

    def felt_pose(self, k):
        t = _np(self.ses.objects[self.obj_names[k]][0].data.root_link_pose_w)[0].astype(float)
        return t[:3], quat_R(t[3:7])[:, 2]

    def gripped(self, side):
        return self.ses.gripped[side]

    def holding(self, side):
        return self.ses.holding[side]

    def _digits_on(self, side):
        return CO.digits_on(self.ses, side)

    def touching(self, side):
        return self._digits_on(side)


class Session:
    # 12-23 (the parts for this body; room/fitted.py sets them at the opening, only with HOST2_HAND_PARTS=2 or HOST2_GLASS_SCREWED=1)
    fitted = staticmethod(lambda name: ())       # other named things that sit on a vessel now (a reflux tube on its flask)
    screwed = staticmethod(lambda name: ())      # HOST2_GLASS_SCREWED=1: those of `fitted` that are screwed on: the two are one piece
    seated = staticmethod(lambda name: False)    # does a place's own seat have the named thing now

    def __init__(self, sim, robot, prim_path, *, objects=None, stations=None, base_xy=(0.0, 0.0), base_yaw=0.0, station=None,
                 extra_assets=(), on_step=None):
        self.sim, self.robot, self.prim_path = sim, robot, prim_path
        self.objects = dict(objects or {})                 # name -> (RigidObject, prim path)
        self.stations = dict(stations or {})
        self.assets = [robot] + [o for o, _ in self.objects.values()] + list(extra_assets)
        self.on_step = on_step
        self.M = kin.Model()
        self.const = kin.body_constants(self.M)
        self.ankle_x = float(self.const["foot_frame"]["left"][0])
        self.base = [float(base_xy[0]), float(base_xy[1]), float(base_yaw)]
        self.station = station
        self.chains = {s: Chain(self.M, s) for s in C.HANDS}
        self.h_cmd, self.lift = float(self.const["pelvis_height_standing"]), 0.0
        self.h_user = self.h_cmd                           # the height last asked for (a lean from the hips can lower the pelvis below it)
        self.hip_cmd, self.back_cmd = 0.0, 0.0             # lean from the hips: pelvis pitch (rad), and how far the pelvis has gone back (m)
        self.n_sub = S.SUBSTEPS
        self.m0 = 0.0
        self._raw = {}
        self.hand = {s: {"shape": "open", "value": None} for s in C.HANDS}
        self.grip_keep = {s: None for s in C.HANDS}          # the object each hand gripped at the last physics step (see _gripped)
        self.H_keep = {s: None for s in C.HANDS}             # the hand orientation the last hand motion commanded (see _goal_H)
        self.finger_cmd = {s: False for s in C.HANDS}        # True while a hand / fingers command moves this hand's finger targets
        self.steps, self.done, self.sim_t = 0, False, 0.0
        self.push_level = {}                                 # the running motion's push_n: {acting hand: its contact level (N)} (as the G1-D's)
        self._ff_on = False
        self.go_straight = False                             # path='straight' of the running action: no way around is looked for (around.py)
        self.log = lambda m: print(f"[{S.NAME}] {m}", flush=True)
        self.started = False

    # ------------------------------------------------------------ start-up
    def start(self):
        from pxr import Usd, UsdPhysics

        from isaaclab.sim.utils.stage import get_current_stage
        from isaaclab_physx.physics import PhysxManager

        r = self.robot
        self.names = list(r.joint_names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.bodies = list(r.body_names)
        self.bidx = {n: i for i, n in enumerate(self.bodies)}
        self.dev = r.data.joint_pos.torch.device
        self.env0 = torch.arange(1, device=self.dev)
        self.lim = np.array([self.M.limits.get(n, (-1e9, 1e9)) for n in self.names])
        self.rnames = [n for n in self.names if n not in HOLD_JOINTS]          # the robot's own joints (URDF)
        self.hold_ids = [self.idx[n] for n in HOLD_JOINTS]
        self.mass = _np(r.data.body_mass)[0].reshape(-1).astype(float)
        for n in HOLD_LINKS:                                 # the virtual links are not part of the robot: no weight in the centre of mass
            self.mass[self.bidx[n]] = 0.0
        # 12-21 h2room: the joint targets start from the joints as they are (as the G1-D's session does), so a session made again on a
        # body that already stands somewhere (the room's re-made contact sensing at a new station, room/port._rewatch) keeps its arms
        # and fingers where they are; before, they went back to the standing pose (default_joint_pos) and a held item was let go.  On a
        # freshly spawned body the two are the same (the spawn writes the standing pose).
        self.q_cmd = _np(r.data.joint_pos)[0].astype(float).copy()
        self.qd_cmd = np.zeros(len(self.names))
        self.q_cmd[self.hold_ids] = self._hold_q()
        self.hit, self.grow = None, {s: 0.0 for s in C.HANDS}
        self.grow_now = {s: 0.0 for s in C.HANDS}            # the same, in the last physics step
        self.tau_ff = np.zeros(len(self.names))             # feed-forward joint efforts on top of the gravity term (the held push of a press)
        self.waist = list(S.WAIST_JOINTS)
        self.arm = {s: [f"{s}_{j}_joint" for j in S.ARM_JOINTS] for s in C.HANDS}
        self.leg = {s: [f"{s}_{j}_joint" for j in kin.LEG] for s in C.HANDS}
        self.fing = {s: [f"{s}_{k}" for k in S.FINGER_LIMIT_RAD] for s in C.HANDS}
        self.gc_ids = [self.idx[n] for n in self.waist + self.arm["left"] + self.arm["right"]]
        self.ff_ids = self.gc_ids + self.hold_ids           # gravity feed-forward: waist, arms, and the hold (it carries the weight)
        stage = get_current_stage()
        path = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(self.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        with_col = [n for n in self.bodies if self.M.col.get(n)]
        self.cl = {}                                        # contact groups -> indices into the contact view
        watch = []
        for s in C.HANDS:
            for grp, links in ([("palm", [f"{s}_hand_C_MC"])] + [(f, [n for n in with_col if n.startswith(f"{s}_{f}_")]) for f in S.FINGERS]
                               + [("forearm", [f"{s}_elbow_link", f"{s}_wrist_yaw_link"])]):
                links = [n for n in links if n in with_col]
                self.cl[(s, grp)] = list(range(len(watch), len(watch) + len(links)))
                watch += links
            self.cl[(s, "foot")] = [len(watch)]
            watch.append(f"{s}_ankle_pitch_link")
        self.watch = watch
        self.onames = list(self.objects)
        sv = PhysxManager.get_physics_sim_view()
        opaths = [self.objects[n][1] for n in self.onames]
        self.cv = sv.create_rigid_contact_view([path[n] for n in watch], filter_patterns=[opaths] * len(watch)) if opaths else \
            sv.create_rigid_contact_view([path[n] for n in watch])
        self.ov = sv.create_rigid_contact_view(opaths) if opaths else None
        if getattr(self.cv, "_backend", None) is None or (self.ov is not None and getattr(self.ov, "_backend", None) is None):
            raise RuntimeError("contact views could not be made (contact report API missing on a link or an object)")
        self.omass = masses_now(self.objects)
        self.net = np.zeros((len(watch), 3))
        self.mat = np.zeros((len(watch), max(1, len(self.onames)), 3))
        self.onet = np.zeros((max(1, len(self.onames)), 3))
        # ---- every other link with a collision shape: pelvis, legs, feet, torso, head, shoulders, upper arms.  Their net
        # contact force is read every physics step too; the whole-body contact rule (_body_hit) stops a motion on them as on the hands.
        arms = {n for n in watch if "ankle" not in n}
        self.body_links = [n for n in with_col if n not in arms and n not in HOLD_LINKS]
        self.feet = {n for n in self.body_links if "ankle" in n}
        self.bv = sv.create_rigid_contact_view([path[n] for n in self.body_links])
        bp_ = [str(x) for x in getattr(self.bv, "sensor_paths", [])]
        self._bperm = [bp_.index(path[n]) for n in self.body_links] if len(bp_) == len(self.body_links) else list(range(len(self.body_links)))
        self._foot_ids = [i for i, n in enumerate(self.body_links) if n in self.feet]
        self.bnet = np.zeros((len(self.body_links), 3))
        self.arm_links = {sd: [n for n in watch if n.startswith(sd + "_") and "ankle" not in n] for sd in C.HANDS}
        self._rg = RG.edges(S.STAND["rim"]) if RG.on() else None      # HOST2_ROBOT_GIVES: the outline of its feet
        self.wc = WorldContact(self.prim_path, S.PHYSICS_DT_S, S.HANDS_COLLIDE)     # who touches whom, by name (PhysX contact report), read when a force is over the level
        self.name_of_path = None                             # a scene's own naming of a prim path (host2 gives the scene keys); else short_name
        self.hit_info = {}
        self.started = True
        self._apply()
        for _ in range(2):
            self._tick()
        self.foot0 = {s: self._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in C.HANDS}
        return self

    # ------------------------------------------------------------ physics plumbing
    def _apply(self):
        r = self.robot
        r.set_joint_position_target_index(target=torch.tensor(self.q_cmd[None], dtype=torch.float32, device=self.dev))
        r.set_joint_velocity_target_index(target=torch.tensor(self.qd_cmd[None], dtype=torch.float32, device=self.dev))
        push = bool(np.any(self.tau_ff))
        if S.GRAVITY_COMP or push or self._ff_on:
            eff = torch.tensor(self.tau_ff[None], dtype=torch.float32, device=self.dev)
            if S.GRAVITY_COMP:
                g = r.data.gravity_compensation_forces.torch[0]
                eff[0, self.ff_ids] += g[self.ff_ids].to(torch.float32)
            r.set_joint_effort_target_index(target=eff)
            self._ff_on = push                              # one more write after the push ends puts the effort targets back

    def _hold_q(self, h=None, lift=None, base=None, pitch=None, back=None):
        """Targets of the virtual hold joints (x, y, z above the standing height, yaw, pitch) for a pelvis height, lift, base pose,
        pelvis pitch and backward shift."""
        h = self.h_cmd if h is None else h
        lift = self.lift if lift is None else lift
        bx, by, yaw = self.base if base is None else base
        x = -self.ankle_x + self._shift(h) - (self.back_cmd if back is None else back)
        return np.array([bx + x * math.cos(yaw), by + x * math.sin(yaw), h + lift - float(self.const["pelvis_height_standing"]), yaw,
                         self.hip_cmd if pitch is None else pitch])

    @staticmethod
    def _profile(axes):
        """Common time law for several axes [(distance, top speed, acceleration)]: accelerate, cruise, decelerate, so that no axis
        passes its speed or its acceleration.  Returns the travelled fraction after each physics step (whole control steps)."""
        axes = [(float(L), v, a) for L, v, a in axes if L > 1e-9]
        if not axes:
            return np.ones(2 * S.SUBSTEPS)
        cruise, ramp = max(L / v for L, v, a in axes), max(v / a for L, v, a in axes)
        if cruise >= ramp:
            T = cruise + ramp
        else:
            ramp = max(math.sqrt(L / a) for L, v, a in axes)
            T = 2.0 * ramp
        n = max(2, math.ceil(T / S.CONTROL_DT_S - 1e-9)) * S.SUBSTEPS
        t = np.minimum(np.arange(1, n + 1) * S.PHYSICS_DT_S, T)
        vp = 1.0 / (T - ramp)
        return np.where(t < ramp, 0.5 * vp * t * t / ramp, np.where(t < T - ramp, vp * (t - 0.5 * ramp), 1.0 - 0.5 * vp * (T - t) ** 2 / ramp))

    def _tick(self, roots=None, watch=None, sub=None, until=None):
        """One control step = S.SUBSTEPS physics steps.  roots: the hold joints' targets for each physics step (the pelvis is driven
        along them, with their rate as velocity target).  watch: {hand: contact force at the start of the primitive}; the contact
        forces are read after EVERY physics step and the control step ends at the first one where a watched hand's outside force has
        grown past S.CONTACT_STOP_N (self.hit = (hand, growth); else None); a hand that is meant to push (self.push_level: push_n) has its
        own level and is read as the mean of the last S.PUSH_MEAN_STEPS physics steps.  sub(): called after every physics step; until() -> True ends
        the control step at that physics step (the press stroke's own force rule).  self.fext_mean: each hand's outside force averaged
        over the physics steps of this control step."""
        if roots is None:
            self.qd_cmd[self.hold_ids] = 0.0
        self._apply()
        self.hit = None
        self.hit_info = {}
        self.grow = {s: 0.0 for s in C.HANDS}
        self.grow_now = dict(self.grow)
        body0 = watch.get("_body") if watch is not None else None
        acc = {s: np.zeros(3) for s in C.HANDS}
        for k in range(S.SUBSTEPS):
            if roots is not None:
                new = np.asarray(roots[k], float)
                self.qd_cmd[self.hold_ids] = (new - self.q_cmd[self.hold_ids]) / S.PHYSICS_DT_S
                self.q_cmd[self.hold_ids] = new
                self._apply()
            for a in self.assets:
                a.write_data_to_sim()
            self.sim.step(render=False)
            for a in self.assets:
                a.update(S.PHYSICS_DT_S)
            self.sim_t += S.PHYSICS_DT_S
            self.net = _np(self.cv.get_net_contact_forces(dt=S.PHYSICS_DT_S)).reshape(len(self.watch), 3).astype(float)
            if self.onames:
                self.mat = _np(self.cv.get_contact_force_matrix(dt=S.PHYSICS_DT_S)).reshape(len(self.watch), len(self.onames), 3).astype(float)
                self.onet = _np(self.ov.get_net_contact_forces(dt=S.PHYSICS_DT_S)).reshape(len(self.onames), 3).astype(float)
            self.gripped = {s: self._gripped(s) for s in C.HANDS}
            self.fext = {s: self._ext_force(s) for s in C.HANDS}
            for s in C.HANDS:
                acc[s] += self.fext[s]
            if self.on_step is not None:
                self.on_step()
            if sub is not None:
                sub()
            self.n_sub = k + 1
            if until is not None and until():
                break
            self.bnet = _np(self.bv.get_net_contact_forces(dt=S.PHYSICS_DT_S)).reshape(len(self.body_links), 3).astype(float)[self._bperm]
            if watch is not None:
                over = None if watch.get("_gives") is None else (watch["_gives"].tick(self._gives_load()), )      # HOST2_ROBOT_GIVES: counted in every step, said when nothing else is
                for s, f0 in watch.items():
                    if s.startswith("_"):
                        continue
                    f, level = self.fext[s], self.push_level.get(s, S.CONTACT_STOP_N)
                    if s in self.push_level:
                        h = watch["_push"][s]
                        h.append(f.copy())
                        del h[0]
                        f = np.mean(h, axis=0)
                    g = self._grown(f, f0)
                    self.grow[s], self.grow_now[s] = max(self.grow[s], g), g
                    if g > level and self.hit is None and over is not None and over[0] is not None:      # both limits passed: the robot's own is said
                        self.hit_info = self._gives_hit(over[0])
                        self.hit = (self.hit_info["contact_by"], self.hit_info["contact_value"])
                    if g > level and self.hit is None:
                        self.hit = (s, g)
                        par = self._arm_partner(s)
                        n_ = float(np.linalg.norm(f)) if over is None else RG.number(float(np.linalg.norm(f)), self._arm_push(s), level)      # the arm's own push
                        self.hit_info = {"contact_by": s, "contact_value": round(g, 1), "contact_force_n": round(n_, 1), "contact_limit": level,
                                         "contact_on": par[0] if par else None, "contact_with": par[1] if par else None, "contact_at": par[2] if par else None}
                if self.hit is None and body0 is not None:
                    b = self._body_hit(body0)
                    if b is not None:
                        self.hit = ("body", b["grow_n"])
                        self.hit_info = {"contact_by": "body", "contact_on": b["link"], "contact_with": b["with"], "contact_at": b["at"],
                                         "contact_value": round(b["grow_n"], 1), "contact_force_n": round(b["force_n"], 1), "contact_limit": S.CONTACT_STOP_N}
                if self.hit is None and self.cap_on_thread is not None:
                    b = self._own_bottle(watch)
                    if b is not None:
                        self.hit, self.hit_info = ("bottle", b["contact_value"]), b
                if self.hit is None and watch.get("_felt"):       # HOST2_THING_FELT: the step's own thing begins to go over, pushed by a hand that does not hold it
                    b = TF.look(watch["_felt"]["eyes"], watch["_felt"])
                    if b is not None:
                        self.hit, self.hit_info = ("felt", b[1]["contact_value"]), dict(b[1], felt_words=b[0])
                if self.hit is None and over is not None and over[0] is not None:
                    self.hit_info = self._gives_hit(over[0])
                    self.hit = (self.hit_info["contact_by"], self.hit_info["contact_value"])
                if self.hit is not None:
                    break
        self.fext_mean = {s: acc[s] / self.n_sub for s in C.HANDS}
        d = self.robot.data
        self.q = _np(d.joint_pos)[0].astype(float)
        self.qd = _np(d.joint_vel)[0].astype(float)
        self.pose = _np(d.body_link_pose_w)[0].astype(float)
        self.com_w = _np(d.body_com_pos_w)[0].astype(float)
        self.holding = {s: self._holding(s) for s in C.HANDS}

    # ------------------------------------------------------------ frames and readings
    def _shift(self, h):
        h0 = self.const["pelvis_height_standing"]
        return S.PELVIS_SHIFT_AT_SQUAT_M * (h0 - h) / (h0 - S.PELVIS_SQUAT_M)

    def _to_base(self, p_w, base=None):
        bx, by, yaw = self.base if base is None else base
        return Rz(-yaw) @ (np.asarray(p_w, float) - np.array([bx, by, 0.0]))

    def _body_b(self, name):
        p = self.pose[self.bidx[name]]
        return Rz(-self.base[2]) @ quat_R(p[3:7]), self._to_base(p[:3])

    def _hand_meas(self, side, pt=None):
        """Measured (point, palm rotation) of a hand in the action frame."""
        R, p = self._body_b(S.PALM_LINK.format(side=side))
        return p + R @ (np.asarray(S.GRASP_POINT[side]) if pt is None else pt), R

    def _pel(self, P=None):
        """A pelvis placement (height m, pitch rad, backward shift m): None = the commanded one, a number = that height with the
        commanded pitch and shift, a tuple = all three."""
        if P is None:
            return self.h_cmd, self.hip_cmd, self.back_cmd
        if isinstance(P, tuple):
            return P
        return float(P), self.hip_cmd, self.back_cmd

    def _pelvis_b(self, P=None):
        h, _, back = self._pel(P)
        return np.array([-self.ankle_x + self._shift(h) - back, 0.0, h])

    def _pelvis_R(self, P=None):
        return rot_axis(np.array([0.0, 1.0, 0.0]), self._pel(P)[1])

    def _hand_model(self, side, q, pt, h=None):
        qd = {n: q[self.idx[n]] for n in self.chains[side].joints}
        p, R, js = self.chains[side].fk(qd, pt)
        off, Rp = self._pelvis_b(h), self._pelvis_R(h)
        return off + Rp @ p, Rp @ R, [(n, Rp @ a, off + Rp @ o) for n, a, o in js]

    def _pad(self, side, finger):
        R, p = self._body_b(f"{side}_{finger}_DP")
        return p + R @ np.array(S.SHAPE_PADS.get((self.hand.get(side) or {}).get("shape"), S.PAD_IN_DP)[finger])

    def grip_centre(self, side) -> np.ndarray:
        """Where this hand holds (action frame), from the live finger poses (12-21 h2room, as the G1-D's body2 grip point): for a shape
        whose thumb opposes fingers (spec.OPPOSING) the point midway between the thumb pad and the mean of the pads of the opposing
        fingers that touch something (power: any of the four fingers; none touching: the shape's OPPOSING fingers).  Any other shape
        (open, point, hook, custom: the thumb does not oppose the fingers) has no pad grip: the palm grasp point (GRASP_POINT)."""
        shape = (self.hand.get(side) or {}).get("shape")
        if shape not in S.OPPOSING:
            return self._hand_meas(side)[0]
        cand = S.FINGERS[1:] if shape == "power" else S.OPPOSING[shape]
        touch = self._finger_contact(side)
        on = [f for f in cand if touch.get(f)] or list(S.OPPOSING[shape])
        opp = np.mean([self._pad(side, f) for f in on], axis=0)
        return 0.5 * (self._pad(side, "thumb") + opp)

    def thumb_stroke(self, side, n):
        """The hand's thumb pushes on what it touches and comes back (12-21 h2room, what actuate does with this hand, as the G1-D's
        thumb stroke): over n physics steps the targets of S.THUMB_STROKE_JOINTS go S.THUMB_PRESS_RAD further towards closed (flexion)
        and back (half a sine, within the URDF limits); every other finger keeps its target.  -> {thumb_peak_n, gripped_before,
        gripped_after, steps}."""
        ids = np.array([self.idx[f"{side}_{j}"] for j in S.THUMB_STROKE_JOINTS])
        lo = np.array([S.FINGER_LIMIT_RAD[j][0] for j in S.THUMB_STROKE_JOINTS])
        hi = np.array([S.FINGER_LIMIT_RAD[j][1] for j in S.THUMB_STROKE_JOINTS])
        t0 = self.q_cmd[ids].copy()
        g0, peak = (self.gripped or {}).get(side), 0.0
        m = max(2, int(math.ceil(int(n) / S.SUBSTEPS)))
        self.finger_cmd[side] = True
        try:
            for k in range(m):
                x = math.sin(math.pi * (k + 1) / m)
                self.q_cmd[ids] = np.clip(t0 + x * S.THUMB_PRESS_RAD, lo, hi)
                self._tick()
                peak = max(peak, float(np.linalg.norm(self._grp_force(side, "thumb"))))
            self.q_cmd[ids] = t0
            self._tick()
        finally:
            self.finger_cmd[side] = False
        return {"thumb_peak_n": round(peak, 2), "gripped_before": g0, "gripped_after": (self.gripped or {}).get(side), "steps": (m + 1) * S.SUBSTEPS}

    def _opening(self, side, shape=None):
        shape = shape or self.hand[side]["shape"]
        if shape not in S.OPPOSING:
            return None
        t = self._pad(side, "thumb")
        if shape == "lateral":
            return float(np.linalg.norm(t - self._body_b(f"{side}_index_DP")[1]) - S.LATERAL_FINGER_HALF_WIDTH_M)
        return float(np.mean([np.linalg.norm(t - self._pad(side, f)) for f in S.OPPOSING[shape]]))

    def _grp_force(self, side, grp, minus=None):
        ids = self.cl[(side, grp)]
        f = self.net[ids].sum(0)
        for m in self._piece(minus):
            f = f - self.mat[ids, self.onames.index(m)].sum(0)
        return f

    def _piece(self, name) -> tuple:
        """The named object and what sits on it (a flask and its reflux tube: they press on each other with the tube's weight, which is nothing from outside)."""
        return tuple(o for o in ((name, *self.fitted(name)) if name is not None else ()) if o in self.onames)

    def _others_all(self, name):
        """_others_on of the named object and of what sits on it, together: what they do to each other cancels."""
        return sum((self._others_on(o) for o in self._piece(name)), np.zeros(3))

    def _on_vessel(self, side, name) -> tuple:
        """(the vessel the named piece is screwed on now, it hangs), (None, False) when it is on none.  Hangs: no seat has the vessel, the other hand does not hold it, nothing else
        touches it: only this hand carries it (unitree_g1d_dex3/session.py)."""
        v = next((o for o in self.onames if name in self.screwed(o)), None)
        if v is None:
            return None, False
        k = self.onames.index(v)
        other = max(float(np.linalg.norm(self.mat[self.cl[("right" if side == "left" else "left", f)], k].sum(0))) for f in S.FINGERS)
        alone = min(float(np.linalg.norm(self._others_on(v))), float(np.linalg.norm(self._others_all(v))))      # the tube's weight on it, or what only the tube meets, does not carry the flask
        return v, not self.seated(v) and other <= S.TOUCH_N and alone < S.HOLD_SUPPORT_N

    def _finger_contact(self, side):
        return {f: bool(np.linalg.norm(self._grp_force(side, f)) > S.TOUCH_N) for f in S.FINGERS}

    def _gripped(self, side):
        """The object the thumb and at least one other finger of this hand both press on (it may still rest on something).  Kept without
        the thumb: an object that was gripped at the physics step before stays gripped while the hand is in the power shape and at least
        GRIP_KEEP_FINGERS of its four fingers press on it - the fingers still enclose it (a handle whose load lies on the fingers).  No
        time limit and no bridging: one physics step with fewer fingers on it ends the grip, and it starts again only with the thumb.
        Not while a hand / fingers command moves the finger targets: an opening hand lets go by the thumb-and-finger rule alone."""
        def fingers_on(k):
            return sum(bool(np.linalg.norm(self.mat[self.cl[(side, f)], k].sum(0)) > S.TOUCH_N) for f in S.FINGERS[1:])
        out = None
        for k, name in enumerate(self.onames):
            if np.linalg.norm(self.mat[self.cl[(side, "thumb")], k].sum(0)) > S.TOUCH_N and fingers_on(k) >= 1:
                out = name
                break
        if out is not None:                              # glass on a vessel: a hand that has both has the vessel; screwed on, the piece comes off a vessel that stands or that the
            out = next((o for k, o in enumerate(self.onames) if o != out                      # other hand holds, and to a hand on the piece alone (as the G1-D)
                        and np.linalg.norm(self.mat[self.cl[(side, "thumb")], k].sum(0)) > S.TOUCH_N and fingers_on(k) >= 1 and out in self.fitted(o)), out)
            v, hangs = self._on_vessel(side, out)
            if v is not None and (hangs or any(np.linalg.norm(self.mat[self.cl[(side, f)], self.onames.index(v)].sum(0)) > S.TOUCH_N for f in S.FINGERS)):
                out = v
        keep = self.grip_keep[side]
        if (out is None and keep is not None and not self.finger_cmd[side] and self.hand[side]["shape"] == "power"
                and fingers_on(self.onames.index(keep)) >= S.GRIP_KEEP_FINGERS):
            out = keep
        self.grip_keep[side] = out
        return out

    def press_angle(self, side) -> dict:
        """HOST2_PRESS_ANGLE=1: as the G1-D: how far thumb and fingers press from straight against each other on the thing this hand grips."""
        o = self.gripped[side] if PRESS.on() else None
        if o is None:
            return {}
        ks = [self.onames.index(n) for n in self._piece(o)]
        return PRESS.outcome(self.hand[side]["shape"], {f: sum(self.mat[self.cl[(side, f)], k].sum(0) for k in ks) for f in S.FINGERS}, S.TOUCH_N)

    def _grip_load(self, side):
        """The force between this hand (palm, fingers, forearm) and the object it grips, N (0 with nothing gripped)."""
        g = self.gripped[side]
        if g is None:
            return 0.0
        return float(np.linalg.norm(sum(self.mat[self.cl[(side, grp)], self.onames.index(o)].sum(0) for o in self._piece(g) for grp in ("palm", "forearm") + S.FINGERS)))

    def _others_on(self, name):
        """Contact force on a scene object from everything but the watched robot links (hands, forearms, feet)."""
        k = self.onames.index(name)
        return self.onet[k] + self.mat[:, k].sum(0)

    def lifted_share(self, name) -> float:
        """12-23: the share of an object's weight that nothing but this robot carries: 1 in the air, also when it leans on something, 0 where it stands (the vertical part of the
        outside force alone); below 0: pressed down."""
        own = [o for o in dict.fromkeys((*self._piece(name), f"{name}_cap")) if o in self.onames]          # with its cap and what sits on it, as the G1-D counts
        w = 9.81 * sum(masses_now({o: self.objects[o] for o in own}).values())
        return 1.0 - float(sum((self._others_on(o) for o in own), np.zeros(3))[2]) / w if w > 0.0 else 0.0

    def _holding(self, side):
        """The gripped object, when nothing but the robot's hands pushes on it (it is off its support)."""
        name = self.gripped[side]
        return name if name is not None and np.linalg.norm(self._others_all(name)) < S.HOLD_SUPPORT_N else None

    def _ext_force(self, side):
        """Outside contact force on the hand and forearm (world axes).  A gripped object counts as part of the hand: its own push on the
        hand is left out and what the rest of the scene does to it is added."""
        g = self.gripped[side]
        f = sum(self._grp_force(side, grp, g) for grp in ("palm", "forearm") + S.FINGERS)
        return f + self._others_all(g) if g is not None else f

    # ------------------------------------------------------------ the whole-body contact rule
    def _name(self, path):
        if self.wc.hands and path.startswith(self.prim_path + "/") and own_part(path):      # 12-22: the other hand or forearm; the scene's own name for it is the whole robot
            return own_part(path)
        if self.name_of_path is not None:
            try:
                n_ = self.name_of_path(path)
                if n_:
                    return str(n_)
            except Exception:  # noqa: BLE001
                pass
        return short_name(path, {p: o for o, (_a, p) in self.objects.items()})

    def _world_pairs(self):
        """This physics step's contacts of the robot's links with the world (PhysX contact report): the pairs with something that is
        not the robot and not an object a hand grips.  What the feet stand on is their support, not a contact to stop on: a pair of a
        foot link whose contact normal is nearer the vertical than 45 deg and whose point lies below the ankle is left out."""
        hp = {self.objects[o][1] for h in (getattr(self, "gripped", None) or {}).values() if h for o in (h, *self.fitted(h)) if o in self.objects}
        out = []
        for e in self.wc.pairs():
            if e["other"] in hp or any(e["other"].startswith(p + "/") for p in hp):
                continue
            if e["link"] in self.feet and abs(e["normal_z"]) > 0.7 and e["at"] is not None and e["at"][2] < self.pose[self.bidx[e["link"]], 2]:
                continue
            out.append(e)
        return out

    def _at(self, e):
        return None if e["at"] is None else [round(float(v), 3) for v in self._to_base(e["at"])]

    def _watch0(self, leave=()):
        """What a motion's contact rule compares against, read now: each hand's outside force (hands in `leave` are left to the
        primitive's own force rule - the pressing hand) and, under '_body', every other link's contact force."""
        w = {s: self.fext[s].copy() for s in C.HANDS if s not in leave}
        w["_body"] = {"net": self.bnet.copy(), "world": WorldContact.by_link(self._world_pairs()), "peak": 0.0}
        w["_push"] = {s: [self.fext[s].copy()] * S.PUSH_MEAN_STEPS for s in self.push_level}
        w["_felt"] = self._feel((*leave, *self.push_level))
        return w

    felt = None                                # HOST2_THING_FELT: the scene name of the thing the step works on (host2/session.py, per call)

    def _feel(self, skip=()):
        """HOST2_THING_FELT (unitree_g1d_dex3/thing_felt.py): what a motion that starts now feels; None: nothing."""
        if not TF.on() or self.felt not in self.onames:
            return None
        eyes = _Eyes(self)
        m = TF.start(eyes)
        return m and dict(m, skip=tuple(skip), eyes=eyes)

    cap_on_thread = None                       # HOST2_OWN_BOTTLE=1: (cap) -> it is on its container's thread (host2/own_bottle.py sets it for an open verb); None: off
    BOTTLE_M, BOTTLE_DEG = 0.003, 3.0          # as the G1-D: from there on the lab's own words are "was moved 3 mm" and no longer "stands upright"

    def _own_bottle(self, c0):
        """HOST2_OWN_BOTTLE=1, as the G1-D (session.py _own_bottle): the open bottle whose loose cap a hand carries begins to go: None, or the contact's fields.  It counts by what it does:
        3 mm or 3 deg since the motion began (or since the cap left the thread), with this hand or the cap in it touching something.  Not while the cap is on its thread, not when the
        other hand has the bottle, not for one that lies already."""
        for s in C.HANDS:
            cap = str(self.gripped[s] or "")
            n = cap[:-4]
            if not cap.endswith("_cap") or n not in self.onames or cap not in self.onames or self.gripped["left" if s == "right" else "right"] == n:
                continue
            k = self.onames.index(n)
            on = {g: float(np.linalg.norm(self.mat[self.cl[(s, g)], k].sum(0))) for g in ("palm", "forearm") + S.FINGERS}
            g, by_cap = max(on, key=on.get), float(np.linalg.norm(self._others_on(cap)))
            b = c0.setdefault("_bottle", {}).get(s)
            if b is not None and b["touch"] is None and max(on[g], by_cap) < S.TOUCH_N:
                continue
            t = _np(self.objects[n][0].data.root_link_pose_w)[0].astype(float)
            up = quat_R(t[3:7])[:, 2]
            if b is None or self.cap_on_thread(cap):
                c0["_bottle"][s] = {"p": t[:3].copy(), "up": up, "touch": None}
                continue
            if on[g] >= S.TOUCH_N:
                e = next((e for e in self.wc.pairs() if e["link"].startswith(f"{s}_") and (e["other"] == self.objects[n][1] or e["other"].startswith(self.objects[n][1] + "/"))), None)
                b["touch"] = {"on": f"{s} hand's {g}" if g != "forearm" else f"{s} forearm", "n": on[g], "at": None if e is None else self._at(e)}
            elif by_cap >= S.TOUCH_N and (b["touch"] is None or b["touch"]["on"].startswith("held ")):
                b["touch"] = {"on": f"held {cap}", "n": by_cap, "at": None}
            way = float(np.linalg.norm((t[:3] - b["p"])[:2]))
            tilt = [math.degrees(math.acos(max(-1.0, min(1.0, float(u[2]))))) for u in (b["up"], up)]
            if b["touch"] is None or tilt[0] > 45.0 or way < self.BOTTLE_M and tilt[1] - tilt[0] < self.BOTTLE_DEG:
                continue
            q = b["touch"]
            return {"contact_by": s, "contact_value": round(1e3 * way, 2), "contact_force_n": round(q["n"], 2), "contact_limit": 1e3 * self.BOTTLE_M, "contact_unit": "mm", "contact_on": q["on"],
                    "contact_with": n, "contact_at": q["at"], "contact_tilt_deg": round(max(0.0, tilt[1] - tilt[0]), 1)}
        return None

    def _body_hit(self, c0):
        """The contact rule for the links outside the hands' own rule (pelvis, legs, feet, torso, head, shoulders, upper arms): None,
        or the link whose contact force from the world has, in this physics step, grown by more than CONTACT_STOP_N since the motion
        began - with what it touches and where.  The feet's load on the floor changes with every posture: for a foot only the
        horizontal part of its force starts the look at the contact report, and its support pairs are left out there."""
        d = self.bnet - c0["net"]
        grow = np.linalg.norm(d, axis=1)
        if self._foot_ids:
            grow[self._foot_ids] = np.linalg.norm(d[self._foot_ids, :2], axis=1)
        c0["peak"] = max(c0["peak"], float(np.delete(grow, self._foot_ids).max()) if len(grow) > len(self._foot_ids) else 0.0)
        if not len(grow) or float(grow.max()) <= S.CONTACT_STOP_N:
            return None
        pairs = self._world_pairs()
        best = None
        for link, f in WorldContact.by_link(pairs).items():
            if link not in self.body_links:
                continue
            g = self._grown(f, c0["world"].get(link, np.zeros(3)))
            if g > S.CONTACT_STOP_N and (best is None or g > best[2]):
                best = (link, float(np.linalg.norm(f)), g)
        if best is None:
            return None
        e = next(x for x in pairs if x["link"] == best[0])
        return {"link": best[0], "force_n": best[1], "grow_n": best[2], "with": self._name(e["other"]), "at": self._at(e)}

    def _arm_partner(self, side):
        """(link, object, point) of the strongest contact of this hand / forearm with the world in this physics step."""
        for e in self._world_pairs():
            if e["link"] in self.arm_links[side]:
                return (e["link"], self._name(e["other"]), self._at(e))
        return None

    def _tipping(self, com):
        """The running balance stop: the centre of mass is less than the margin inside the feet AND nearer the edge than when the
        action began.  A motion that brings it back in is never stopped (else a body stopped at the margin could not move again)."""
        m = self._margin(com)
        return m < S.BALANCE_MARGIN_M and m < self.m0 - S.BALANCE_WORSE_M

    @staticmethod
    def _grown(f, f0):
        """How much a contact force has grown since f0 (0 when it got smaller: unloading never stops a motion).  A link already pressed
        with more than CONTACT_STOP_N when the motion began (pinned, 12-21 h2room as the G1-D's body2 rule): only the rise of the
        force's size counts, so a motion that turns the force while easing it can run."""
        n, n0 = float(np.linalg.norm(f)), float(np.linalg.norm(f0))
        if n <= n0:
            return 0.0
        return n - n0 if n0 > S.CONTACT_STOP_N else float(np.linalg.norm(f - f0))

    def _obj_pose_b(self, name):
        p = _np(self.objects[name][0].data.root_link_pose_w)[0].astype(float)
        return self._to_base(p[:3]), Rz(-self.base[2]) @ quat_R(p[3:7])

    def _com_b(self):
        m, c = self.mass.sum(), (self.com_w * self.mass[:, None]).sum(0)
        for s in C.HANDS:
            o = self.holding.get(s)
            if o and not (s == "right" and self.holding.get("left") == o):
                p = _np(self.objects[o][0].data.root_link_pose_w)[0, :3].astype(float)
                m, c = m + self.omass[o], c + self.omass[o] * p
        return self._to_base(c / m)

    def _com_model(self, q, h=None):
        """Centre of mass (action frame) of a joint set, from the URDF, plus what the hands hold at their grasp points."""
        T = self.M.fk({n: q[self.idx[n]] for n in self.rnames})
        c, m = self.M.com_of(T)[0] * sum(self.M.mass.values()), sum(self.M.mass.values())
        for s in C.HANDS:
            o = self.holding.get(s)
            if o and not (s == "right" and self.holding.get("left") == o):
                R, p = T[S.PALM_LINK.format(side=s)]
                m, c = m + self.omass[o], c + self.omass[o] * (p[0] + R[0] @ np.array(S.GRASP_POINT[s]))
        return self._pelvis_R(h) @ (c / m) + self._pelvis_b(h)

    @staticmethod
    def _margin(com):
        """How far the centre of mass is inside the feet's outline (m; negative = outside)."""
        return float(min(com[0] - S.FOOT_X_M[0], S.FOOT_X_M[1] - com[0], S.FOOT_Y_OUTER_M - abs(com[1])))

    def _pelvis_hold(self):
        """Force (N) and moment about the pelvis origin (N m) the simulator's hold supplies to the pelvis, action-frame axes: what the
        virtual hold joints transmit (PhysX incoming joint force of the pelvis link: drives and the locked roll / pitch together)."""
        try:
            w = _np(self.robot.root_view.get_link_incoming_joint_force()).reshape(-1, len(self.bodies), 6)[0].astype(float)
        except Exception:  # noqa: BLE001
            return None
        i = self.bidx["pelvis"]
        R = Rz(-self.base[2]) @ quat_R(self.pose[i, 3:7])
        return {"force_n": [round(float(v), 1) for v in R @ w[i, :3]], "moment_nm": [round(float(v), 1) for v in R @ w[i, 3:]]}

    # ------------------------------------------------------------ 12-23: HOST2_ROBOT_GIVES=1 (_twohand/robot_gives.py): a standing robot pushes and pulls no harder than it can stand
    _rg = None

    def _joint_forces(self):
        """PhysX's incoming joint force of every link (what its parent puts on it, N and N m, the link's axes), or None."""
        try:
            return _np(self.robot.root_view.get_link_incoming_joint_force()).reshape(-1, len(self.bodies), 6)[0].astype(float)
        except Exception:  # noqa: BLE001
            return None

    def _gives_load(self):
        """The load the world puts on this standing robot (robot_gives.load), of the last physics step; None while nothing touches it: what the pelvis hold and the floor under the feet carry, less the weight."""
        rest = np.delete(self.bnet, self._foot_ids, axis=0)
        if max(float(np.abs(self.net[["ankle" not in n for n in self.watch]]).max(initial=0.0)), float(np.abs(rest).max(initial=0.0))) < RG.TOUCH_N:
            return None
        if TL.on():                                         # HOST2_H2PLUS_TOUCH_LOAD: the joint force below is false on this body; what touches the robot, added up
            p, m = self._body_b("pelvis")[1], float(self.mass.sum())
            return RG.load(*TL.of(self, p, Rz(-self.base[2])), p, self._to_base((self.com_w * self.mass[:, None]).sum(0) / m), RG.G * m, self._rg, S.STAND["floor_n"])
        w = self._joint_forces()
        if w is None:
            return None
        i, (R, p), W = self.bidx["pelvis"], self._body_b("pelvis"), RG.G * float(self.mass.sum())
        F, M = R @ w[i, :3], R @ w[i, 3:]
        for e in self.wc.pairs():
            if e["link"] in self.feet and e["at"] is not None and abs(e["normal_z"]) > 0.7:
                f = Rz(-self.base[2]) @ e["force"]
                F, M = F + f, M + np.cross(self._to_base(e["at"]) - p, f)
        com = self._to_base((self.com_w * self.mass[:, None]).sum(0) / float(self.mass.sum()))
        return RG.load(W * RG.UP - F, np.cross(com - p, W * RG.UP) - M, p, com, W, self._rg, S.STAND["floor_n"])

    def _arm_push(self, side):
        """What this arm pushes or pulls with (N), friction too: what its shoulder carries, less the arm's weight."""
        w, n = self._joint_forces(), f"{side}_shoulder_pitch_link"
        if w is None or n not in self.bidx:
            return None
        own = float(sum(self.mass[i] for x, i in self.bidx.items() if x.startswith(f"{side}_") and not any(k in x for k in ("hip", "knee", "ankle"))))
        return float(np.linalg.norm(quat_R(self.pose[self.bidx[n], 3:7]) @ w[self.bidx[n], :3] - RG.G * own * RG.UP))

    def _gives_hit(self, q):
        """The stop at the robot's own limit, as the contact rule's fields."""
        on = {s: sum(float(np.linalg.norm(self._grp_force(s, g, None))) for g in ("palm", "forearm") + S.FINGERS) for s in C.HANDS}
        s, g = max(on, key=on.get), RG.fields(q)
        rest = np.linalg.norm(self.bnet, axis=1)
        rest[self._foot_ids] = 0.0
        body = len(rest) > 0 and float(rest.max()) > max(float(np.linalg.norm(self.fext[x])) for x in C.HANDS)
        par = None if body else self._arm_partner(s)
        return {"contact_by": "body" if body else s, "contact_value": g["n"], "contact_force_n": g["n"], "contact_limit": g["n"], "contact_on": self.body_links[int(np.argmax(rest))] if body else par[0] if par else None,
                "contact_with": par[1] if par else None, "contact_at": par[2] if par else None, "robot_gives": g}

    # ------------------------------------------------------------ state
    def observe(self):
        hands = {}
        for s in C.HANDS:
            p, R = self._hand_meas(s)
            hands[s] = {"xyz": [round(float(v), 4) for v in p], "quat_xyzw": [round(v, 5) for v in R_quat(R @ R_REF.T)],
                        "shape": self.hand[s]["shape"], "value": self.hand[s].get("value"), "opening_m": None if self._opening(s) is None else round(self._opening(s), 4),
                        "finger_q": {n: round(float(self.q[self.idx[n]]), 4) for n in self.fing[s]},
                        "finger_contact": self._finger_contact(s), "holding": self.holding[s], "gripped": self.gripped[s],
                        **({"turn_a_grip_deg": d, **({} if (c := regrip.closes(self, s)) is None else {"turn_closes_deg": c})} if regrip.told() and (d := regrip.room(self, s)) is not None else {}),
                        "grip_xyz": [round(float(v), 4) for v in self.grip_centre(s)]}
        com = self._com_b()
        return {"hands": hands,
                "posture": {"height_m": round(float(self._body_b("pelvis")[1][2]), 4), "height_of": "pelvis", "height_rest_m": round(float(self.const["pelvis_height_standing"]), 4),
                            "lean_deg": round(math.degrees(self.q[self.idx["waist_pitch_joint"]] + self.q[self.idx["hold_pitch_joint"]]), 2),
                            "lean_waist_deg": round(math.degrees(self.q[self.idx["waist_pitch_joint"]]), 2),
                            "lean_hips_deg": round(math.degrees(self.q[self.idx["hold_pitch_joint"]]), 2),
                            "pelvis_back_m": round(self.back_cmd, 4),
                            "turn_deg": round(math.degrees(self.q[self.idx["waist_yaw_joint"]]), 2),
                            "side_deg": round(math.degrees(self.q[self.idx["waist_roll_joint"]]), 2)},
                "base": {"station": self.station, "arms_clear": self.tucked()[0], "T_world_base": {"xy": [round(self.base[0], 4), round(self.base[1], 4)],
                                                                    "yaw_deg": round(math.degrees(self.base[2]), 2)},
                         **self._station_coords(), "stations": {k: {a: (list(b) if isinstance(b, (list, tuple)) else b) for a, b in v.items()}
                                                                 for k, v in self.stations.items()}},
                "balance": {"com_xy": [round(float(com[0]), 4), round(float(com[1]), 4)], "inside_m": round(self._margin(com), 4)},
                "joints": {"names": list(self.rnames), "q": [round(float(self.q[self.idx[n]]), 4) for n in self.rnames],
                           "qd": [round(float(self.qd[self.idx[n]]), 4) for n in self.rnames]},
                "pelvis_hold": self._pelvis_hold(), "done": self.done}

    def _station_coords(self):
        st = self.stations.get(self.station)
        if not st:
            return {"u_m": None, "v_m": None, "yaw_deg": None}
        d, f = np.array(st["direction_xy"], float), float(st["facing_yaw"])
        rel = np.array(self.base[:2]) - np.array(st["origin_xy"], float)
        return {"u_m": round(float(rel @ d), 4), "v_m": round(float(-(rel @ np.array([math.cos(f), math.sin(f)])) - S.FOOT_X_M[1]), 4),
                "yaw_deg": round(math.degrees((self.base[2] - f + math.pi) % (2 * math.pi) - math.pi), 2)}

    def _outcome(self, control, status, reason, n, t0, message, **extra):
        out = {"control": control, "status": status}
        if reason:
            out["reason"] = reason
        out.update({"steps": n, "sim_s": round(self.sim_t - t0, 3)})
        out.update(extra)
        hands = {}
        for s in C.HANDS:
            p, R = self._hand_meas(s)
            op = self._opening(s)
            hands[s] = {"xyz": [round(float(v), 4) for v in p], "quat_xyzw": [round(v, 5) for v in R_quat(R @ R_REF.T)],
                        "opening_m": None if op is None else round(op, 4), "holding": self.holding[s],
                        "grip_xyz": [round(float(v), 4) for v in self.grip_centre(s)]}
        f = {s: float(np.linalg.norm(self.fext[s])) for s in C.HANDS}
        com = self._com_b()
        out.update({"hands": hands, "contact": bool(max(f.values()) > S.CONTACT_FLAG_N), "est_force_n": {s: round(v, 2) for s, v in f.items()},
                    "balance_inside_m": round(self._margin(com), 4), "pelvis_hold": self._pelvis_hold(), "message": message})
        return out

    # ------------------------------------------------------------ IK
    def _ik(self, q, tasks, refs, dofs, h=None):
        """One damped-least-squares step: joint changes (array over dofs) that take each task's point / palm rotation towards its ref."""
        col = {n: i for i, n in enumerate(dofs)}
        cost = np.array([S.IK_WAIST_COST if n in self.waist else 1.0 for n in dofs])
        locked = np.zeros(len(dofs), bool)
        qv = np.array([q[self.idx[n]] for n in dofs])
        lo, hi = np.array([self.lim[self.idx[n], 0] for n in dofs]), np.array([self.lim[self.idx[n], 1] for n in dofs])
        dq = np.zeros(len(dofs))
        for _ in range(3):
            rows, errs = [], []
            for t, (p_ref, R_ref) in zip(tasks, refs):
                p, R, js = self._hand_model(t.side, q, t.pt, h)
                Jp, Jr = np.zeros((3, len(dofs))), np.zeros((3, len(dofs)))
                for n, a, o in js:
                    if n in col and not locked[col[n]]:
                        Jp[:, col[n]], Jr[:, col[n]] = np.cross(a, p - o), a
                rows.append(Jp)
                errs.append(p_ref - p)
                if R_ref is not None:
                    rows.append(Jr * S.IK_ROT_SCALE_M)
                    errs.append(log_R(R_ref @ R.T) * S.IK_ROT_SCALE_M)
            J, e = np.concatenate(rows), np.concatenate(errs)
            Wi = 1.0 / cost
            A = (J * Wi) @ J.T + S.IK_DAMPING ** 2 * np.eye(len(e))
            dq = Wi * (J.T @ np.linalg.solve(A, e))
            # the joints the task leaves free are used to stay away from the ends of range: a joint inside the buffer next to a limit
            # is pushed back, through the task's null space (the hand's goal is not traded for it)
            buf = np.minimum(S.IK_LIMIT_BUFFER_RAD, S.IK_LIMIT_BUFFER_SHARE * (hi - lo))
            z = S.IK_LIMIT_PUSH_RAD * (np.clip((buf - (qv - lo)) / buf, 0, 1) - np.clip((buf - (hi - qv)) / buf, 0, 1))
            z[locked] = 0.0
            dq = dq + z - Wi * (J.T @ np.linalg.solve(A, J @ z))
            m = np.abs(dq).max()
            if m > S.IK_DQ_MAX_RAD:
                dq *= S.IK_DQ_MAX_RAD / m
            over = (~locked) & (((qv + dq) > hi + 1e-9) | ((qv + dq) < lo - 1e-9))
            if not over.any():
                break
            locked |= over
        return np.clip(qv + dq, lo, hi) - qv

    def _refs(self, tasks, s):
        out = []
        for t in tasks:
            p, H = t.ref(s)
            out.append((np.asarray(p, float), None if H is None else H @ R_REF))
        return out

    def _plan(self, tasks, dofs, n_path, q=None, h=None, rec=None):
        """Kinematic pre-solve along the same path (no physics): (q at the goal, position error m, rotation error deg).  rec: a list that gets the dofs' angles along it."""
        q = (self.q_cmd if q is None else q).copy()
        ids = [self.idx[n] for n in dofs]
        if rec is not None and not rec:
            rec.append(q[ids].copy())
        for k in range(n_path + 60):
            refs = self._refs(tasks, min(1.0, (k + 1) / n_path))
            dq = self._ik(q, tasks, refs, dofs, h)
            for n, d in zip(dofs, dq):
                q[self.idx[n]] += d
            if rec is not None and (k < n_path or float(np.abs(q[ids] - rec[-1]).max()) > 1e-3):
                rec.append(q[ids].copy())
        ep = er = 0.0
        for t, (p_ref, R_ref) in zip(tasks, self._refs(tasks, 1.0)):
            p, R, _ = self._hand_model(t.side, q, t.pt, h)
            ep = max(ep, float(np.linalg.norm(p_ref - p)))
            if R_ref is not None:
                er = max(er, math.degrees(float(np.linalg.norm(log_R(R_ref @ R.T)))))
        return q, ep, er

    def _path_steps(self, tasks, v, w):
        """Control steps the reference needs for the longest / widest of the tasks' paths, and that path's size."""
        n, size = 1, 0.0
        for t in tasks:
            if not t.moving:
                continue
            (p0, H0), (p1, H1) = t.ref(0.0), t.ref(1.0)
            L = float(getattr(t, "length", np.linalg.norm(np.asarray(p1) - np.asarray(p0))))
            th = float(getattr(t, "angle", 0.0 if H0 is None else np.linalg.norm(log_R(H1 @ H0.T))))
            n = max(n, math.ceil(L / (v * S.CONTROL_DT_S)), math.ceil(th / (math.radians(w) * S.CONTROL_DT_S)))
            size = max(size, L + S.IK_ROT_SCALE_M * th)
        return n, size

    def _servo(self, tasks, dofs, n_path, size, max_steps, *, feedback=S.IK_FEEDBACK, watch_contact=True, each=None, path=None):
        """Differential IK in physics.  The reference runs along the path in n_path control steps; every control step the joint targets
        take one IK step towards it (plus a share of the measured error).  path (around.py Along): the joint targets are that way's own
        until its end, from there on as ever.  Returns (status, reason, steps, pos_err m, rot_err deg, info)."""
        # the contact rule: both hands and every other link in every motion; watch_contact False (the return of a press) leaves
        # the moving hand(s) out
        f0 = self._watch0(leave=() if watch_contact else tuple(t.side for t in tasks if t.moving))
        if self._rg is not None:
            f0["_gives"] = RG.Watch(S.PHYSICS_DT_S)
        best, last_gain, s, info = float("inf"), 0, 0.0, {"contact_peak_n": 0.0}
        loads = {t.side: [] for t in tasks if t.moving}      # per control step: the force between each moving hand and what it grips
        status, reason = "stopped", "step_cap"
        ep = er = 0.0
        k = 0
        # push_n (as the G1-D's motion loop): while the acting hand pushes harder than its level the path stands still and the joint targets
        # yield (go back towards the measured joints); then the yield fades and the path comes back to its speed.  The time is counted in seconds of
        # physics: a control step that meets the level ends at that physics step.
        ids = [self.idx[n] for n in dofs]
        waited, wait_run, waiting, pace, give = 0.0, 0.0, False, 1.0, np.zeros(len(dofs))
        pushed, stood = None, []                             # ... the last reading over the level, and where the hands were in the last S.PUSH_WAIT_S
        for k in range(1, max_steps + 1):
            # the reference waits while the hand is more than 30 mm / 10 deg behind it
            lagging = False
            if k > 1:
                for t, (p_ref, R_ref) in zip(tasks, self._refs(tasks, s)):
                    p, R = self._hand_meas(t.side, t.pt)
                    if t.moving and (np.linalg.norm(p_ref - p) > S.REF_LAG_M or (R_ref is not None and np.linalg.norm(log_R(R_ref @ R.T)) > math.radians(S.REF_LAG_DEG))):
                        lagging = True
            if not lagging:
                s = min(1.0, s + pace / n_path)
            refs = self._refs(tasks, s)
            if feedback:
                fb = []
                for t, (p_ref, R_ref) in zip(tasks, refs):
                    p, R = self._hand_meas(t.side, t.pt)
                    # a share of the measured error is added to the goal of the step, so the targets absorb sag and tracking offsets
                    fb.append((p_ref + feedback * (p_ref - p),
                               None if R_ref is None else exp_R(feedback * log_R(R_ref @ R.T)) @ R_ref))
                refs_cmd = fb
            else:
                refs_cmd = refs
            if pushed is not None:                           # the path's own targets, without what they had yielded
                self.q_cmd[ids] -= give
            dq = self._ik(self.q_cmd, tasks, refs_cmd, dofs) if path is None or s >= 1.0 else path.at(s) - self.q_cmd[ids]
            for n, d in zip(dofs, dq):
                self.q_cmd[self.idx[n]] += d
            if pushed is not None:
                give = give - S.PUSH_YIELD * (self.q_cmd[ids] + give - self.q[ids]) if waiting else give * (1.0 - S.PUSH_BACK)
                t_ = np.clip(self.q_cmd[ids] + give, self.lim[ids, 0], self.lim[ids, 1])
                give, self.q_cmd[ids] = t_ - self.q_cmd[ids], t_
            self._tick(watch=f0)
            ended = each(k, s) if each is not None else None
            if ended is not None:                            # the caller's own reason to end it (a circle: the grip is gone)
                status, reason, info["ended"] = ended
                break
            if self.push_level:
                dt_ = self.n_sub * S.PHYSICS_DT_S
                waiting = self.hit is not None and self.hit[0] in self.push_level and wait_run < S.PUSH_WAIT_S - 1e-9
                wait_run = wait_run + dt_ if waiting else 0.0
                pace = 0.0 if waiting else min(1.0, pace + dt_ / S.PUSH_WAIT_S)
                waited += (1.0 - pace) * dt_
                if waiting:
                    pushed, self.hit, last_gain = dict(self.hit_info), None, k
                if pushed is not None and self.hit is None:
                    stood.append((self.sim_t, np.concatenate([self._hand_meas(t.side, t.pt)[0] for t in tasks if t.moving])))
                    if self.sim_t - stood[0][0] >= S.PUSH_WAIT_S and float(np.max(np.abs(stood.pop(0)[1] - stood[-1][1]))) < S.NO_PROGRESS_M:
                        sd = pushed["contact_by"]           # 12-22: only while it still presses: a door it had swung away was said to be met, where it had been, by a hand at the end of its way
                        if self.grow_now.get(sd, 0.0) >= 0.5 * self.push_level.get(sd, S.CONTACT_STOP_N):
                            par = self._arm_partner(sd)
                            self.hit = (sd, pushed["contact_value"])     # it pushes on something that does not give
                            self.hit_info = dict(pushed, gives=False, **(dict(zip(("contact_on", "contact_with", "contact_at"), par)) if par else {}))
            for sd in loads:
                loads[sd].append(self._grip_load(sd))
            # errors to the end of the path, and progress
            ep = er = lag = 0.0
            for t, (p_goal, R_goal), (p_ref, R_ref) in zip(tasks, self._refs(tasks, 1.0), refs):
                if not t.moving:
                    continue
                p, R = self._hand_meas(t.side, t.pt)
                ep = max(ep, float(np.linalg.norm(p_goal - p)))
                lag = max(lag, float(np.linalg.norm(p_ref - p)))
                if R_goal is not None:
                    er = max(er, math.degrees(float(np.linalg.norm(log_R(R_goal @ R.T)))))
                    lag = max(lag, float(np.linalg.norm(p_ref - p)) + S.IK_ROT_SCALE_M * float(np.linalg.norm(log_R(R_ref @ R.T))))
            left = (1.0 - s) * size + lag
            if left < best - S.NO_PROGRESS_M:
                best, last_gain = left, k
            grow = {t.side: self.grow[t.side] for t in tasks}
            info["contact_peak_n"] = max(info["contact_peak_n"], max(grow.values()))
            com = self._com_b()
            if s >= 1.0 and ep <= S.POS_TOL_M and er <= S.ROT_TOL_DEG:
                status, reason = "reached", None
                break
            if self.hit is not None:
                status, reason = "stopped", "contact"
                info.update(self.hit_info)
                break
            if self._tipping(com):
                status, reason = "stopped", "balance"
                info.update(com_xy=[round(float(com[0]), 4), round(float(com[1]), 4)], inside_m=round(self._margin(com), 4))
                break
            if k - last_gain >= S.NO_PROGRESS_STEPS:
                ends = [n for n in dofs if min(self.q[self.idx[n]] - self.lim[self.idx[n], 0], self.lim[self.idx[n], 1] - self.q[self.idx[n]]) < S.JOINT_END_RAD]
                status, reason = "stopped", ("joint_limit" if ends else "no_progress")
                if ends:
                    info["joints_at_end"] = ends
                elif s >= 1.0:
                    # the reference is at the goal and the hand stands short of it: under a steady load on what it grips?
                    mean = {sd: float(np.mean(v[-S.NO_PROGRESS_STEPS:])) for sd, v in loads.items()}
                    sd = max(mean, key=mean.get) if mean else None
                    if sd is not None and mean[sd] > S.LOAD_STOP_N and self.gripped[sd] is not None:
                        reason = "load"
                        info.update(load_n=round(mean[sd], 1), load_on=self.gripped[sd], load_hand=sd)
                break
        info["contact_peak_body_n"] = round(f0["_body"]["peak"], 1)
        if status != "reached":                              # stay where the hand stopped: the targets go back to the measured joints
            for n in dofs:
                self.q_cmd[self.idx[n]] = float(np.clip(self.q[self.idx[n]], *self.lim[self.idx[n]]))
            self._tick()
        if reason == "contact" and TF.on_it(f0.get("_felt"), info):      # (HOST2_THING_FELT)
            info["went_back"] = TF.back(f0["_felt"]["eyes"], f0["_felt"], ids)
        # the orientation this motion commanded for each hand it moved (at the point of the path where it ended); a hand with no task
        # here may have been carried along by the waist: nothing is kept for it
        tasked = {t.side for t in tasks}
        for t in tasks:
            if t.moving:
                H = t.ref(s)[1]
                self.H_keep[t.side] = None if H is None else np.array(H, float)
        for sd in C.HANDS:
            if sd not in tasked:
                self.H_keep[sd] = None
        info["path_done"] = round(s, 3)
        if self.push_level:
            info["push_waited_s"] = round(waited, 2)
        return status, reason, k, ep, er, info

    def _goal_H(self, a, side):
        if "quat_xyzw" in a:
            return quat_R(a["quat_xyzw"])
        if "yaw_deg" in a:
            return euler_H(a["yaw_deg"], a["pitch_deg"], a["roll_deg"])
        # none given: the orientation the last motion of this hand COMMANDED (so a chain of moves does not add up its tracking errors),
        # unless the hand has since been turned away from it by something else - then the orientation it has now
        Hm, Hk = self._hand_meas(side)[1] @ R_REF.T, self.H_keep[side]
        if Hk is not None and float(np.linalg.norm(log_R(Hk @ Hm.T))) <= math.radians(S.KEEP_ORIENTATION_MAX_DEG):
            return Hk
        return Hm

    def _line(self, side, p1, H1, pt=None):
        p0, R0 = self._hand_meas(side, pt)
        H0 = R0 @ R_REF.T
        w = log_R(H1 @ H0.T)
        p1 = np.asarray(p1, float)
        return lambda s: (p0 + s * (p1 - p0), exp_R(s * w) @ H0)

    def _stays(self, side) -> bool:
        """Does this hand keep its place while the torso moves for the other one: it holds or grips something, or it presses on a loose thing (12-22: a vial's glass
        steadied between two straight fingers was carried off with the waist when the other hand turned its cap)."""
        if self.holding[side] or self.gripped[side]:
            return True
        return any(np.linalg.norm(self.mat[self.cl[(side, g)], k].sum(0)) > S.TOUCH_N for k in range(len(self.onames)) for g in ("palm",) + tuple(S.FINGERS))

    def _keep(self, side):
        p, R = self._hand_meas(side)
        H = R @ R_REF.T
        return Task(side, S.GRASP_POINT[side], lambda s: (p, H), moving=False)

    def _check_goal(self, tasks, dofs, n_path, q=None, h=None, tol=(S.IK_PLAN_TOL_M, S.IK_PLAN_TOL_DEG), rec=None):
        """tol: how far (m, deg) the solve on the model may end from the goal.  A move asks for what counts as reached (12-22: a lift whose solve ended
        5 mm / 2 deg off was refused, and asked again for that nearest place it was refused again)."""
        q_goal, ep, er = self._plan(tasks, dofs, n_path, q, h, rec)
        if ep > tol[0] or er > tol[1]:
            ends = [n for n in dofs if min(q_goal[self.idx[n]] - self.lim[self.idx[n], 0], self.lim[self.idx[n], 1] - q_goal[self.idx[n]]) < 1e-4]
            raise Refused("IK_UNREACHABLE", f"no joint solution: the kinematic solve along the path ends {ep * 1e3:.0f} mm / {er:.1f} deg from the goal"
                          + (f" with {', '.join(ends)} at the end of range" if ends else ""), residual_mm=round(ep * 1e3, 1), residual_deg=round(er, 2),
                          ik_best_mm=round(ep * 1e3, 1), ik_best_deg=round(er, 1),
                          **({"ik_best_xyz": [round(float(v), 3) for v in self._hand_model(tasks[0].side, q_goal, tasks[0].pt, h)[0]]} if len(tasks) == 1 else {}))
        self._balanced(q_goal, h)
        return q_goal

    def _balanced(self, q_goal, h=None):
        com = self._com_model(q_goal, h)
        if self._margin(com) < S.BALANCE_MARGIN_M:
            raise Refused("WOULD_TIP", f"at the goal the centre of mass would be at x {com[0]:.3f}, y {com[1]:.3f} m: {self._margin(com) * 1e3:.1f} mm inside "
                          f"the feet's outline (needed: {S.BALANCE_MARGIN_M * 1e3:.0f} mm)", com_xy=[round(float(com[0]), 4), round(float(com[1]), 4)])

    def _run_move(self, tasks, dofs, n_path, size, cap, speed, each=None):
        """A hand motion, solved on the model before anything moves.  With HOST2_MOVE_AROUND (around.py) its way there is looked at: free: as solved; something in it: the way
        around it; no arm pose along the straight line: one with another place of the elbow, the joints straight there.  -> (_servo's answer, what the finder said or None)."""
        q0, rec, w, run = self.q_cmd.copy(), [], None, None
        try:
            self._check_goal(tasks, dofs, max(20, min(n_path, 150)), tol=(S.POS_TOL_M, S.ROT_TOL_DEG), rec=rec)
            w = AW.look(self, tasks, dofs, q0, np.array(rec), speed)
            run = w if w is not None and w.Q is not None else None
        except Refused as r:
            run = AW.swing(self, tasks, dofs, speed) if r.reason == "IK_UNREACHABLE" else None
            if run is None:
                raise
            w = AW.look(self, tasks, dofs, q0, run.Q, speed)
            if w is not None and w.Q is None and not w.info.get("goal_inside"):
                raise                                         # ... and that way is not free either
            run = w if w is not None and w.Q is not None else run
        if run is not None:
            q1 = q0.copy()
            q1[[self.idx[n] for n in run.joints]] = run.Q[-1]
            self._balanced(q1)
        if self.only_ask:                                     # asked before anything moves (bodies.py would): the same checks, no motion
            self.asked_way = w
            return ("asked", None, 0, 0.0, 0.0, {}), w
        if run is None:
            return self._servo(tasks, dofs, n_path, size, cap, each=each), w
        along, tasks = AW.follow(self, tasks, run)
        got = self._servo(tasks, along.joints, along.n, max(size, 0.5, float(run.info.get("hand_path_m") or 0.0)), max(cap, along.n + 2 * S.NO_PROGRESS_STEPS), each=each, path=along)
        got[5]["path"] = "around" if run.info else "joint"
        return got, w

    # ------------------------------------------------------------ the controls
    def act(self, action):
        a = C.validate_action(action, S.SPEC)
        self._raw = action
        t0 = self.sim_t
        self.m0 = self._margin(self._com_b())               # the balance reserve this action starts with (see _tipping)
        if self.done:
            return {"outcome": self._outcome(a["control"], "refused", "EPISODE_CAP", 0, t0, "the episode is over (done was called)"), "state": self.observe()}
        try:
            if a.get("push_n") is not None:                   # the acting hand's own level in this motion; every other link keeps CONTACT_STOP_N
                self.push_level = {s: a["push_n"] for s in (C.HANDS if a["control"] == "move_both" else (a["hand"],))}
            self.go_straight = a.get("path") == "straight"
            out = getattr(self, "_c_" + a["control"])(a, t0)
            if a["control"] == "base" and os.environ.get("HOST2_LINE_WORDS", "0") == "1":
                self._say_where(a["station"], out)
            if a["control"] in ("posture", "base", "tuck"):    # these move the hands by other means than a commanded hand orientation
                self.H_keep = {s: None for s in C.HANDS}
        except Refused as r:
            out = self._outcome(a["control"], "refused", r.reason, 0, t0, r.message, **r.extra)
        finally:
            self.push_level, self.go_straight = {}, False
        self.steps += 1
        return {"outcome": out, "state": self.observe()}

    def _say_where(self, name, out):
        """HOST2_LINE_WORDS=1, as the G1-D (session.py): the base's reply says where on the station's line the robot stands now."""
        if name not in self.stations or name.startswith("_"):     # (route.py's own points on the way)
            return
        st = self.stations[name]
        u = float((np.array(self.base[:2]) - np.array(st["origin_xy"], float)) @ np.array(st["direction_xy"], float))
        where = "at the middle" if abs(u) < 0.005 else f"{abs(u):.2f} m to the {'right' if u > 0 else 'left'} of the middle"
        out["message"] = f"{out.get('message') or ''}; the robot stands {where} of {name}'s line".lstrip("; ")

    def _speeds(self, sides, a=None):
        """(top speed m/s, top turning speed deg/s) of a hand's reference.  speed_m_s of the action replaces the body's speed
        (never above the held speed while one of these hands grips something); the turning speed is scaled with it.  12-22 h2plus:
        from the grip on, as the G1-D (was: once the object is off its support - the lift tore a bottle off the bench at full speed
        and it slipped out of three fingers that carry it at the held speed)."""
        held = any(self.gripped[s] or self.holding[s] for s in sides)
        v0, w0 = (S.HELD_V_MS, S.HELD_W_DEGS) if held else (S.FREE_V_MS, S.FREE_W_DEGS)
        if a is None or a.get("speed_m_s") is None:
            return v0, w0
        v = min(float(a["speed_m_s"]), v0)
        return v, w0 * v / v0

    def _cap(self, a, n_path):
        """The step cap of a move: max_steps; with speed_m_s and no max_steps given, what the path needs at that speed."""
        if a.get("speed_m_s") is not None and self._raw.get("max_steps") is None:
            return min(C.MOVE_STEPS_MAX, max(a["max_steps"], n_path + S.SLOW_MOVE_EXTRA_STEPS))
        return a["max_steps"]

    def _arm_will_do(self, task, a) -> bool:
        """(around.arm_first): the arm alone gets there along the straight way with nothing in it.  Nothing moves.  Not for a push or path='straight'."""
        if self.go_straight or self.push_level:
            return False
        arm, rec, v = list(self.arm[task.side]), [], self._speeds([task.side], a)
        try:
            self._check_goal([task], arm, max(20, min(self._path_steps([task], *v)[0], 150)), tol=(S.POS_TOL_M, S.ROT_TOL_DEG), rec=rec)
        except Refused:
            return False
        return AW.look(self, [task], arm, self.q_cmd.copy(), np.array(rec), v) is None

    def _c_move(self, a, t0):
        side, other = a["hand"], ("left" if a["hand"] == "right" else "right")
        task = Task(side, S.GRASP_POINT[side], self._line(side, a["xyz"], self._goal_H(a, side)))
        tasks, dofs = [task], list(self.arm[side])
        alone = a["use"] == "whole" and AW.AR.arm_first() and self._stays(other) and self._arm_will_do(task, a)
        if a["use"] == "whole" and not alone:
            dofs = self.waist + dofs
            if self._stays(other):
                tasks.append(self._keep(other))
                dofs = dofs + self.arm[other]
        v, w = self._speeds([side], a)
        n_path, size = self._path_steps(tasks, v, w)
        (status, reason, k, ep, er, info), way = self._run_move(tasks, dofs, n_path, size, self._cap(a, n_path), (v, w))
        return AW.tell(self._outcome("move", status, reason, k, t0, self._msg(status, reason, ep, er, info), pos_err_mm=round(ep * 1e3, 2),
                                     rot_err_deg=round(er, 2), use="arm" if alone else a["use"], speed_m_s=round(v, 4), **info), way)

    def _c_circle(self, a, t0):                              # (HOST2_CIRCLE)
        from . import circle
        return circle.run(self, a, t0, Task, Refused, R_REF)

    def _c_move_both(self, a, t0):
        tasks = [Task(s, S.GRASP_POINT[s], self._line(s, a[s]["xyz"], self._goal_H(a[s], s))) for s in C.HANDS]
        dofs = self.waist + self.arm["left"] + self.arm["right"]
        d0 = float(np.linalg.norm(self._hand_meas("left")[0] - self._hand_meas("right")[0]))
        dev = [0.0]

        def each(k, s):
            dev[0] = max(dev[0], abs(float(np.linalg.norm(self._hand_meas("left")[0] - self._hand_meas("right")[0])) - d0))
        speed = self._speeds(C.HANDS, a)
        n_path, size = self._path_steps(tasks, *speed)
        (status, reason, k, ep, er, info), way = self._run_move(tasks, dofs, n_path, size, self._cap(a, n_path), speed, each=each)
        d1 = float(np.linalg.norm(np.array(a["left"]["xyz"]) - np.array(a["right"]["xyz"])))
        return AW.tell(self._outcome("move_both", status, reason, k, t0, self._msg(status, reason, ep, er, info), pos_err_mm=round(ep * 1e3, 2),
                                     rot_err_deg=round(er, 2), hands_distance_start_m=round(d0, 4), hands_distance_goal_m=round(d1, 4),
                                     hands_distance_max_change_mm=round(dev[0] * 1e3, 2), **info), way)

    @staticmethod
    def _contact_msg(info):
        """A contact stop in words: which link met what, and by how much the force grew."""
        if info.get("robot_gives"):                           # 12-23 an earlier check
            return "stopped: " + RG.words(info["robot_gives"], RG.who(info["contact_by"], info.get("contact_on")), info.get("contact_with"))
        met = f"{LW.say(info.get('contact_on')) or info.get('contact_on') or 'a link'} met {info.get('contact_with') or 'something'}"
        if info.get("felt"):                                  # 12-23 an earlier check
            return "stopped: " + info["felt_words"]
        if info.get("contact_unit") == "mm":                  # _own_bottle
            return (f"stopped: {met}: the open bottle of the cap in this hand has gone {info['contact_value']:.0f} mm and {info['contact_tilt_deg']:.0f} deg since the motion began, "
                    f"pressed on with {info['contact_force_n']:.1f} N")
        if info.get("contact_by") == "body":
            return (f"stopped: {met}" + (f" at {info['contact_at']}" if info.get("contact_at") else "") + f": the contact force on this link grew by "
                    f"{info['contact_value']} N (level {info['contact_limit']:g} N; every link of the body is watched)")
        return (f"stopped: the outside force on the {info['contact_by']} hand / forearm grew by {info['contact_value']} N (level {info['contact_limit']:g} N)"
                + (f"; {met}" if info.get("contact_on") else "")
                + (f"; it does not give: the hand has stood still for {S.PUSH_WAIT_S:g} s" if info.get("gives") is False else ""))

    @staticmethod
    def _msg(status, reason, ep, er, info):
        if status == "reached":
            return f"reached within {ep * 1e3:.1f} mm / {er:.1f} deg"
        tail = f"; the hand is {ep * 1e3:.0f} mm / {er:.1f} deg from the goal, {info.get('path_done', 0) * 100:.0f} % of the path done"
        if reason == "contact":
            return Session._contact_msg(info) + tail
        if reason == "balance":
            return f"stopped: the centre of mass came to {info['inside_m'] * 1e3:.1f} mm inside the feet's outline (needed: {S.BALANCE_MARGIN_M * 1e3:.0f} mm)" + tail
        if reason == "joint_limit":
            return f"stopped: no progress with {', '.join(info['joints_at_end'])} at the end of range" + tail
        if reason == "load":
            return (f"stopped short under a load: the {info['load_hand']} hand and {info['load_on']} push on each other with {info['load_n']:.1f} N "
                    f"(mean of the last {S.NO_PROGRESS_STEPS} control steps, level {S.LOAD_STOP_N:g} N) and the hand has stopped moving") + tail
        if reason == "no_progress":
            return f"stopped: less than {S.NO_PROGRESS_M * 1e3:.0f} mm closer in {S.NO_PROGRESS_STEPS} control steps" + tail
        return "stopped: the step cap was reached" + tail

    # ---- fingers
    def shape_goal(self, side, shape, s):
        o, c = (S.SHAPE_Q[shape]["open"] or {}, S.SHAPE_Q[shape]["closed"]) if shape != "open" else ({}, {})
        return {f"{side}_{k}": o.get(k, 0.0) + s * (c.get(k, 0.0) - o.get(k, 0.0)) for k in S.FINGER_LIMIT_RAD}

    @staticmethod
    def s_of_opening(shape, opening):
        tab = S.APERTURE_TABLE[shape]
        if opening >= tab[0]:
            return 0.0
        for i in range(len(tab) - 1):
            if tab[i] >= opening >= tab[i + 1]:
                return (i + (tab[i] - opening) / max(tab[i] - tab[i + 1], 1e-9)) * S.APERTURE_DS
        return (len(tab) - 1) * S.APERTURE_DS

    # 12-22 (HOST2_CLOSE_AT_TOUCH=1, default 0): the G1-D's rule on this hand: closing as far as it goes (value -1), a digit that touches something waits there until the others have met
    # something or are at their end; then all tighten.  Measured (tripod round a 100 ml bottle standing 0 / +-10 mm off the hand's grip point along x and y; tip round a 2 ml vial in its tray,
    # +-5 mm; each once, slot 54): the bottle was shoved 1 .. 5 mm instead of 1 .. 13, the vial 1 .. 5 mm either way; all 20 were held after a lift of 130 mm
    thread_left = None                       # HOST2_TURN_TO_FREE=1: (cap) -> rad until its thread lets go (rua/host2/turn_to_free.py)
    AT_TOUCH = os.environ.get("HOST2_CLOSE_AT_TOUCH", "0") != "0"

    def _drive_fingers(self, side, goal, max_steps=S.HAND_STEPS_MAX, speed=None, feel=False, lets_go=False):
        names = list(goal)
        ids = np.array([self.idx[n] for n in names])
        g = np.array([goal[n] for n in names])
        stall = np.zeros(len(names), int)
        stopped = np.zeros(len(names), bool)
        k = 0
        # all joints of a shape move in step (each at its share of the longest way, as the G1-D's ramp and as the opening table
        # assumes).  At one speed for every joint the short ways were done first: in "nip" the thumb touched a 2 ml vial 0.4 s before the
        # index finger and pushed it over.
        way = np.abs(g - self.q_cmd[ids])
        rate = (speed or S.FINGER_SPEED_RADS) * S.CONTROL_DT_S * (way / way.max() if way.size and way.max() > 1e-6 else np.ones(len(names)))
        # fingers that close on or leave an object shift the hand and change what holds the object: the kept grip (see _gripped) is off
        # while they move, and the next move without an orientation keeps the orientation the hand then has (see _goal_H)
        self.finger_cmd[side], self.H_keep[side] = True, None
        rows = {f: np.array([i for i, n in enumerate(names) if f"_{f}_" in n and way[i] > 0.02], int) for f in S.FINGERS} if feel else {}
        rows = {f: r for f, r in rows.items() if len(r)}                       # the digits that have a way to go
        had = {f for f, on in self._finger_contact(side).items() if on} if rows else set()
        waits = {}
        if rows:
            self.met = {}                                                      # {digit: the thing it touched first} (close_on.py)
        felt, self.pushed = self._feel() if lets_go else None, None             # HOST2_THING_FELT: an opening hand feels the step's own thing
        if felt and (pace := TF.finger_pace(felt["eyes"], felt, side)) < 1.0:
            rate, max_steps = rate * pace, int(max_steps / pace)
        for k in range(1, max_steps + 1):
            q = self.q[ids]
            t = self.q_cmd[ids]
            t = t + np.clip(g - t, -rate, rate)
            if rows:
                on = self._finger_contact(side)
                for f, r in rows.items():
                    if on.get(f) and f not in waits and f not in had:
                        waits[f] = q[r].copy()                                 # where it is
                        if CO.on():
                            self.met[f] = CO.digits_on(self, side).get(f)
                if all(f in waits or f in had or stopped[r].all() or (np.abs(q[r] - g[r]) < S.FINGER_TOL_RAD).all() for f, r in rows.items()):
                    if waits and not ("thumb" in {*waits, *had} and len({*waits, *had}) > 1):
                        for f, at in waits.items():                            # nothing opposite it: a digit alone on a thing rests on it
                            stopped[rows[f]], self.q_cmd[ids[rows[f]]] = True, at
                    rows, waits = {}, {}                                       # all have met something or are at their end: they tighten
                for f, at in waits.items():
                    t[rows[f]] = at
            t = np.clip(t, q - S.GRIP_LEAD_RAD, q + S.GRIP_LEAD_RAD)        # the target never leads the joint by more than the grip lead
            self.q_cmd[ids] = np.where(stopped, self.q_cmd[ids], t)
            self._tick()
            self.pushed = TF.look(felt["eyes"], felt) if felt else None
            if self.pushed is not None:
                TF.back(felt["eyes"], felt, ids)
                g = self.q_cmd[ids].copy()
                break
            q, qd = self.q[ids], self.qd[ids]
            arrived = np.abs(q - g) < S.FINGER_TOL_RAD
            slow = (np.abs(qd) < S.FINGER_STALL_RADS) & ~arrived & (np.abs(self.q_cmd[ids] - q) > 0.5 * S.GRIP_LEAD_RAD)
            stall = np.where(slow, stall + 1, 0)
            stopped |= stall >= S.FINGER_STALL_STEPS
            if (arrived | stopped).all():
                break
        self.q_cmd[ids] = np.where(np.abs(self.q[ids] - g) < S.FINGER_TOL_RAD, g, self.q_cmd[ids])
        self._tick()
        self.finger_cmd[side] = False
        short = {f: bool(any(stopped[i] for i, n in enumerate(names) if f"_{f}_" in n)) for f in S.FINGERS}
        moving = bool(not (np.abs(self.q[ids] - g) < S.FINGER_TOL_RAD).all() and not stopped.any() and k >= max_steps)
        return k, short, moving

    def _c_hand(self, a, t0):
        side, shape, value = a["hand"], a["shape"], a.get("value")
        want = C.aperture_m(S.SPEC, shape, value) if value is not None else None
        s = 1.0 if shape not in S.APERTURE_TABLE or want is None else self.s_of_opening(shape, want)
        self.hand[side] = {"shape": shape, "value": value}
        feel = self.AT_TOUCH and value is not None and value <= -1.0 + 1e-9
        k, short, moving = self._drive_fingers(side, self.shape_goal(side, shape, s), feel=feel, lets_go=value is None or value > -1.0 + 1e-9)
        if self.pushed is not None:                             # (HOST2_THING_FELT)
            got = self._opening(side)
            return self._outcome("hand", "stopped", "contact", k, t0, "stopped: " + self.pushed[0], shape=shape, commanded_opening_m=None if want is None else round(want, 4), measured_opening_m=None if got is None else round(got, 4),
                                 fingers_stopped=dict(short), finger_contact=self._finger_contact(side), holding=self.holding[side], **self.pushed[1])
        more = CO.close(self, side, shape, self.shape_goal(side, shape, s), self.met) if feel and CO.on() else None      # HOST2_CLOSE_ON: not both sides on it: the closing goes on until they are
        touch = self._finger_contact(side)
        if more is not None:
            k += more["steps"]
            short = {f: bool(touch[f] or (short[f] and f not in self.met)) for f in S.FINGERS}
        on_contact = [f for f in S.FINGERS if short[f] and touch[f]]
        got = self._opening(side)
        if moving:
            status, reason, msg = "stopped", "step_cap", "the fingers were still moving at the step cap"
        elif want is not None:
            ok = abs(got - want) <= S.HAND_OPENING_TOL_M and not any(short.values())
            status, reason = ("reached", None) if ok else ("stopped", "contact" if any(short.values()) else "no_progress")
            msg = f"opening {got * 1e3:.1f} mm, commanded {want * 1e3:.1f} mm" + (f"; stopped on contact: {', '.join(on_contact)}" if on_contact else "")
        elif any(short.values()):
            status, reason = "stopped", "contact"
            msg = "fingers stopped before the end of the shape: " + ", ".join(f + (" (touching)" if touch[f] else " (no contact force read)") for f in S.FINGERS if short[f])
        else:
            status, reason, msg = "reached", None, "the shape's end pose was reached with nothing in the way"
        return self._outcome("hand", status, reason, k, t0, msg, shape=shape, commanded_opening_m=None if want is None else round(want, 4),
                             measured_opening_m=None if got is None else round(got, 4), fingers_stopped=dict(short),
                             fingers_stopped_on_contact=on_contact, finger_contact=touch, holding=self.holding[side], **({"closed_on": more} if more else {}),
                             **(self.press_angle(side) if PRESS.on() and value is not None and value <= -1.0 + 1e-9 else {}))

    def _c_fingers(self, a, t0):
        side = a["hand"]
        self.hand[side] = {"shape": "custom", "value": None}
        k, short, moving = self._drive_fingers(side, dict(a["q"]))
        err = max(abs(self.q[self.idx[n]] - v) for n, v in a["q"].items())
        status, reason = ("reached", None) if not any(short.values()) and not moving else ("stopped", "step_cap" if moving else "contact")
        return self._outcome("fingers", status, reason, k, t0, f"largest joint error {err:.3f} rad" + ("; stopped: " + ", ".join(f for f in S.FINGERS if short[f]) if any(short.values()) else ""),
                             max_joint_err_rad=round(float(err), 4), fingers_stopped=dict(short), finger_contact=self._finger_contact(side))

    only_ask, asked_way = False, None                        # bodies.py H2Plus.would: a move is looked at and not made; what the finder said

    def hand_pose(self, side, local=None):
        """Measured (grasp point, or the point `local` of the palm link; rotation of the palm link), action frame: the name rua/skills/_clear_turn.py asks a body by."""
        return self._hand_meas(side, None if local is None else np.asarray(local, float))

    def to_action(self, p_w):
        return self._to_base(p_w)

    # ---- the names the near starts ask a body for (rua/host2/labtask/nearstart.py, heldstart.py): the action frame and the finder's root in the world, the targets, the shapes
    K = property(lambda self: self.M)
    RA = property(lambda self: Rz(self.base[2]))
    oA = property(lambda self: np.array([self.base[0], self.base[1], 0.0]))
    root_R = property(lambda self: quat_R(self.pose[self.bidx["pelvis"]][3:7]))
    root_p = property(lambda self: np.array(self.pose[self.bidx["pelvis"]][:3], float) - self.pelvis_off(self.h_cmd))      # the pelvis without its few mm of shift at this height
    shape = property(lambda self: self.hand)

    tick_s = S.CONTROL_DT_S                  # how often a motion of this body looks and steers, s (rua/host2/turn_follows.py)
    met: dict = {}

    @property
    def tgt(self):
        return self.q_cmd

    @tgt.setter
    def tgt(self, q):
        self.q_cmd[:], self.qd_cmd[:] = q, 0.0
        self.H_keep = {s: None for s in C.HANDS}
        h = float(self.q_cmd[self.hold_ids[2]]) + float(self.const["pelvis_height_standing"]) - self.lift          # the stance goes with the joints
        if abs(h - self.h_cmd) > 1e-6:
            self.h_cmd = self.h_user = h

    def pelvis_off(self, h):
        """How far the pelvis at height h is from its place over the feet (world)."""
        return self.RA @ np.array([self._shift(h) - self.back_cmd, 0.0, 0.0])

    def _step(self, n):
        """n physics steps (whole control steps)."""
        for _ in range(max(1, int(math.ceil(n / S.SUBSTEPS)))):
            self._tick()

    # ---- posture
    def _leg_geo(self, sd):
        """(hip pitch axis in the pelvis frame, thigh length, shank length, ankle in the world relative to the standing pelvis place):
        the leg as two links in the sagittal plane, from the URDF's zero pose."""
        T0 = self.M.fk({})
        hip, knee, ank = (T0[f"{sd}_{n}_link"][1][0] for n in ("hip_pitch", "knee", "ankle_pitch"))
        fw = self.const["foot_frame"][sd] + np.array([0.0, 0.0, self.const["pelvis_height_standing"]])
        return hip, float(np.linalg.norm((knee - hip)[[0, 2]])), float(np.linalg.norm((ank - knee)[[0, 2]])), fw + (ank - self.const["foot_frame"][sd])

    def _leg_span(self, sd, xs, zs, ths):
        """Hip-to-ankle vector (x, z) for pelvis placements (arrays)."""
        hip, L1, L2, ank = self._leg_geo(sd)
        c, s_ = np.cos(ths), np.sin(ths)
        hx = xs + c * hip[0] + s_ * hip[2]
        hz = zs - s_ * hip[0] + c * hip[2]
        return ank[0] - hx, ank[2] - hz, L1, L2

    def _leg_solve(self, sd, xs, zs, ths):
        """Leg joints (n, 6) for pelvis placements with a pitch: kin.leg_ik started from the two-link solution with the knee forward."""
        xs, zs, ths = (np.atleast_1d(np.asarray(v, float)) for v in (xs, zs, ths))
        xs, zs, ths = np.broadcast_arrays(xs, zs, ths)
        vx, vz, L1, L2 = self._leg_span(sd, xs, zs, ths)
        d = np.clip(np.hypot(vx, vz), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-5)
        knee = np.pi - np.arccos(np.clip((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1.0, 1.0))
        bt = np.arctan2(-vx, -vz) - np.arccos(np.clip((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1.0, 1.0))
        q0 = np.zeros((len(xs), 6))
        q0[:, kin.LEG.index("hip_pitch")], q0[:, kin.LEG.index("knee")], q0[:, kin.LEG.index("ankle_pitch")] = bt - ths, knee, -(bt + knee)
        q, _, ok = kin.leg_ik(self.M, sd, xs, zs, ths, const=self.const, q0=q0)
        return q, ok

    def _legs_at(self, h_t, th, back):
        """Leg joints that keep both feet flat in place with the pelvis pitched th and `back` behind its place: at height h_t, or -
        when the pelvis leans from the hips - at the highest height below it where the hip is S.HIP_LEG_SLACK_M nearer the ankle
        than the straight leg is long (the knee clearly bent: the hip axes of this robot are canted, so a pitched pelvis also needs
        hip roll and yaw, and the leg is solved by the full inverse kinematics).  (height, {side: joints}) or None."""
        if th <= 1e-9 and back <= 1e-9:
            out = {}
            for sd in C.HANDS:
                q, _, ok = kin.leg_ik(self.M, sd, np.array([self._shift(h_t)]), np.array([h_t]), 0.0, const=self.const)
                if not bool(ok[0]):
                    return None
                out[sd] = q[0]
            return float(h_t), out
        zs = h_t - np.arange(0.0, S.HIP_DROP_MAX_M + 1e-9, 0.001)
        zs = zs[zs >= S.PELVIS_SQUAT_M - 1e-9]
        xs = np.array([self._shift(z) for z in zs]) - back
        fits = np.ones(len(zs), bool)
        for sd in C.HANDS:
            vx, vz, L1, L2 = self._leg_span(sd, xs, zs, np.full(len(zs), th))
            fits &= np.hypot(vx, vz) <= L1 + L2 - S.HIP_LEG_SLACK_M
        if not fits.any():
            return None
        zs = zs[int(np.argmax(fits))::5][:10]                 # that height, and lower ones in case the full solve does not close there
        xs = np.array([self._shift(z) for z in zs]) - back
        qs, oks = {}, np.ones(len(zs), bool)
        for sd in C.HANDS:
            qs[sd], ok = self._leg_solve(sd, xs, zs, np.full(len(zs), th))
            oks &= ok
        if not oks.any():
            return None
        i = int(np.argmax(oks))
        return float(zs[i]), {sd: qs[sd][i] for sd in C.HANDS}

    def _hip_goal(self, q_goal, h_t, th):
        """Where the pelvis goes for a lean of th from the hips: (height, backward shift, leg joints).  The pelvis goes back just far
        enough that the centre of mass of q_goal (and of what the hands hold) stays S.HIP_COM_INSIDE_M
        inside the toes' end of the foot area.  Without a hip lean nothing is shifted."""
        lim = S.FOOT_X_M[1] - S.HIP_COM_INSIDE_M
        b, out = 0.0, None
        for _ in range(12):
            got = self._legs_at(h_t, th, b)
            if got is None:
                if out is None:
                    raise Refused("IK_UNREACHABLE", "the legs cannot hold the feet flat in place in that posture")
                raise Refused("WOULD_TIP", f"leaning {math.degrees(th):.1f} deg from the hips, the pelvis would have to go more than {out[1]:.3f} m back to keep "
                              "the centre of mass over the feet, and the legs cannot hold the feet flat there")
            h, legs = got
            if th <= 1e-9:
                return h, 0.0, legs
            q = q_goal.copy()
            for sd in C.HANDS:
                for i, nm in enumerate(self.leg[sd]):
                    q[self.idx[nm]] = legs[sd][i]
            e = float(self._com_model(q, (h, th, b))[0]) - lim
            out = (h, b, legs)
            if e <= 1e-4 and (b <= 0.0 or e >= -0.002):
                break
            b = max(0.0, b + e)
        return out

    def _c_posture(self, a, t0):
        h0, th0, b0 = self.h_cmd, self.hip_cmd, self.back_cmd
        h_t = min(a.get("height_m", self.h_user), float(self.const["pelvis_height_standing"]))
        ax = {"lean_deg": "waist_pitch_joint", "turn_deg": "waist_yaw_joint", "side_deg": "waist_roll_joint"}
        w0 = {j: self.q_cmd[self.idx[j]] for j in ax.values()}
        w1 = dict(w0)
        for k, j in ax.items():
            if k in a:
                w1[j] = float(np.clip(math.radians(a[k]), *self.lim[self.idx[j]]))
        th1 = th0
        if "lean_deg" in a:                                  # one axis: the waist's pitch first, what is beyond its forward end comes from the hips
            th1 = max(0.0, math.radians(a["lean_deg"]) - float(self.lim[self.idx["waist_pitch_joint"]][1]))
        q_goal = self.q_cmd.copy()
        for j in w1:
            q_goal[self.idx[j]] = w1[j]
        h1, b1, leg1 = self._hip_goal(q_goal, h_t, th1)
        P1 = (h1, th1, b1)
        legs_move = abs(h1 - h0) > 1e-6 or abs(th1 - th0) > 1e-9 or abs(b1 - b0) > 1e-9
        aw = AW.posture_way(self, w0, w1) if not legs_move and not a["keep_hands"] else None      # 12-22: something stands in the way of the body or an arm: around it
        along = AW.Along(aw) if aw is not None and aw.Q is not None else None
        sp = np.ones(along.n * S.SUBSTEPS) if along is not None else self._profile([(abs(h1 - h0), S.POSTURE_V_MS, S.POSTURE_ACC_MS2), (abs(b1 - b0), S.POSTURE_V_MS, S.POSTURE_ACC_MS2),
                            (abs(th1 - th0), math.radians(S.POSTURE_W_DEGS), math.radians(S.POSTURE_WACC_DEGS2))]
                           + [(abs(w1[j] - w0[j]), math.radians(S.POSTURE_W_DEGS), math.radians(S.POSTURE_WACC_DEGS2)) for j in w0])
        n = len(sp) // S.SUBSTEPS
        if n > S.POSTURE_STEPS_MAX:
            raise Refused("OUT_OF_RANGE", "the posture change needs more control steps than one action may take")
        hs, ths, bs = h0 + sp * (h1 - h0), th0 + sp * (th1 - th0), b0 + sp * (b1 - b0)
        legq = {}
        for sd in C.HANDS:
            if not legs_move:                                # the pelvis stays: the legs keep their targets
                legq[sd] = np.tile(np.array([self.q_cmd[self.idx[nm]] for nm in self.leg[sd]]), (len(hs), 1))
                continue
            if float(np.abs(ths).max()) > 1e-9 or float(np.abs(bs).max()) > 1e-9:
                q, ok = self._leg_solve(sd, np.array([self._shift(h) for h in hs]) - bs, hs, ths)
            else:
                q, r, ok = kin.leg_ik(self.M, sd, np.array([self._shift(h) for h in hs]), hs, 0.0, const=self.const)
            if not bool(ok.all()):
                raise Refused("IK_UNREACHABLE", "the legs cannot hold the feet flat in place along this posture change")
            legq[sd] = q
        # the goal: joints, hands kept or not, balance
        for sd in C.HANDS:
            for i, nm in enumerate(self.leg[sd]):
                q_goal[self.idx[nm]] = legq[sd][-1, i]
        keep = [self._keep(sd) for sd in C.HANDS if a["keep_hands"] is True or a["keep_hands"] == sd]      # one hand's name keeps that one
        adofs = [n for sd in C.HANDS if len(keep) != 1 or keep[0].side == sd for n in self.arm[sd]]
        if keep:
            # arms that keep both grasp points where they are while pelvis and waist go to the goal
            q_mid = self.q_cmd.copy()
            for f in np.linspace(0, 1, 21)[1:]:
                for j in w1:
                    q_mid[self.idx[j]] = w0[j] + f * (w1[j] - w0[j])
                hf = (h0 + f * (h1 - h0), th0 + f * (th1 - th0), b0 + f * (b1 - b0))
                for _ in range(4):
                    dq = self._ik(q_mid, keep, self._refs(keep, 1.0), adofs, hf)
                    for nm, d in zip(adofs, dq):
                        q_mid[self.idx[nm]] += d
            ep = max(float(np.linalg.norm(t.ref(1.0)[0] - self._hand_model(t.side, q_mid, t.pt, P1)[0])) for t in keep)
            if ep > S.IK_PLAN_TOL_M:
                raise Refused("IK_UNREACHABLE", f"the arms cannot keep {'both hands' if len(keep) == 2 else 'that hand'} in place over this posture change (a hand would end {ep * 1e3:.0f} mm away)")
            for nm in adofs:
                q_goal[self.idx[nm]] = q_mid[self.idx[nm]]
        com = self._com_model(q_goal, P1)
        if self._margin(com) < S.BALANCE_MARGIN_M:
            raise Refused("WOULD_TIP", f"in that posture the centre of mass would be at x {com[0]:.3f}, y {com[1]:.3f} m: {self._margin(com) * 1e3:.1f} mm inside "
                          f"the feet's outline (needed: {S.BALANCE_MARGIN_M * 1e3:.0f} mm)", com_xy=[round(float(com[0]), 4), round(float(com[1]), 4)])
        hand0 = {sd: self._hand_meas(sd)[0].copy() for sd in C.HANDS}
        f0 = self._watch0()
        moved = {sd: 0.0 for sd in C.HANDS}
        status, reason, info, k = "reached", None, {}, 0
        for k in range(1, n + 1):
            i1 = k * S.SUBSTEPS - 1
            for j in w1:
                self.q_cmd[self.idx[j]] = w0[j] + (sp[i1] if along is None else 0.0) * (w1[j] - w0[j])
            if along is not None:
                self.q_cmd[[self.idx[j] for j in along.joints]] = along.at(k / n)
            for sd in C.HANDS:
                for i, nm in enumerate(self.leg[sd]):
                    self.q_cmd[self.idx[nm]] = legq[sd][i1, i]
            P_next = (float(hs[i1]), float(ths[i1]), float(bs[i1]))
            if keep:
                refs = [(p + S.IK_FEEDBACK * (p - self._hand_meas(t.side)[0]), R) for t, (p, R) in zip(keep, self._refs(keep, 1.0))]
                dq = self._ik(self.q_cmd, keep, refs, adofs, P_next)
                for nm, d in zip(adofs, dq):
                    self.q_cmd[self.idx[nm]] += d
            i0 = (k - 1) * S.SUBSTEPS
            roots = [self._hold_q(h=float(hs[i0 + i]), pitch=float(ths[i0 + i]), back=float(bs[i0 + i])) for i in range(S.SUBSTEPS)]
            self.h_cmd, self.hip_cmd, self.back_cmd = P_next
            self._tick(roots, watch=f0)
            for sd in C.HANDS:
                moved[sd] = max(moved[sd], float(np.linalg.norm(self._hand_meas(sd)[0] - hand0[sd])))
            com = self._com_b()
            if self.hit is not None:
                status, reason, info = "stopped", "contact", dict(self.hit_info)
                break
            if self._tipping(com):
                status, reason, info = "stopped", "balance", {"com_xy": [round(float(com[0]), 4), round(float(com[1]), 4)], "inside_m": round(self._margin(com), 4)}
                break
        if status != "reached":                              # stop where it is: waist and legs hold their last targets
            for j in w1:
                w1[j] = self.q_cmd[self.idx[j]]
            ist = (k - 1) * S.SUBSTEPS + self.n_sub - 1           # the last physics step that ran: the hold stays at its target
            h1, th1, b1 = self.h_cmd, self.hip_cmd, self.back_cmd = float(hs[ist]), float(ths[ist]), float(bs[ist])
            self.q_cmd[self.hold_ids] = self._hold_q()
            if "height_m" in a:                              # the height asked for stays the one to come back to after a hip lean
                self.h_user = h_t if th1 > 1e-9 else h1
        elif "height_m" in a:
            self.h_user = h_t
        for _ in range(round(S.POSTURE_SETTLE_S / S.CONTROL_DT_S)):   # settle (with the hands kept, the arms go on correcting)
            if keep:
                refs = [(p + S.IK_FEEDBACK * (p - self._hand_meas(t.side)[0]), R) for t, (p, R) in zip(keep, self._refs(keep, 1.0))]
                dq = self._ik(self.q_cmd, keep, refs, adofs)
                for nm, d in zip(adofs, dq):
                    self.q_cmd[self.idx[nm]] += d
            self._tick()
            k += 1
        err = {"height_mm": round((float(self._body_b("pelvis")[1][2]) - h1) * 1e3, 2)}
        for key, j in ax.items():
            err[key] = round(math.degrees(self.q[self.idx[j]] - w1[j]), 3)
        err["lean_deg"] = round(err["lean_deg"] + math.degrees(self.q[self.idx["hold_pitch_joint"]] - th1), 3)
        slip = {sd: round(float(np.linalg.norm((self._body_b(f"{sd}_ankle_pitch_link")[1] - self.foot0[sd])[:2])) * 1e3, 2) for sd in C.HANDS}
        end = {sd: round(float(np.linalg.norm(self._hand_meas(sd)[0] - hand0[sd])) * 1e3, 2) for sd in C.HANDS}
        if status == "reached" and (abs(err["height_mm"]) > S.POSTURE_TOL_M * 1e3 or max(abs(err[key]) for key in ax) > S.POSTURE_TOL_DEG):
            status, reason = "stopped", "no_progress"
        msg = (f"posture reached: height error {err['height_mm']} mm, lean / turn / side errors {[err[key] for key in ax]} deg" if status == "reached" else
               f"posture stopped ({reason}): " + (self._contact_msg(info)[9:] if reason == "contact" else
                                                  f"centre of mass {info.get('inside_m')} m inside the feet" if reason == "balance" else f"errors {err}"))
        return AW.tell(self._outcome("posture", status, reason, k, t0, msg, posture_err=err, feet_slip_mm=slip, keep_hands=a["keep_hands"],
                             lean={"waist_deg": round(math.degrees(w1["waist_pitch_joint"]), 2), "hips_deg": round(math.degrees(th1), 2),
                                   "pelvis_back_m": round(b1, 4), "pelvis_height_m": round(h1, 4)},
                             hands_moved_end_mm=end, hands_moved_max_mm={sd: round(v * 1e3, 2) for sd, v in moved.items()}, **info), aw)

    # ---- tuck
    def _carry_arm(self, side, pose=None):
        """The arm joints of `pose` (default: the empty hand's carry pose, S.CARRY_ARM_RAD; S.HANG_ARM_RAD = the standing pose's hanging arm)."""
        sg = 1.0 if side == "left" else -1.0
        return np.array([(pose or S.CARRY_ARM_RAD)[j] * (sg if j == "shoulder_roll" else 1.0) for j in S.ARM_JOINTS])

    def _reach_x_model(self, side, q):
        """The farthest-forward x (action frame) of a hand's grasp point and fingertips in a joint set, from the URDF."""
        T = self.M.fk({n: q[self.idx[n]] for n in self.rnames})
        xs = [float((self._pelvis_R() @ np.asarray(T[f"{side}_{f}_fingertip"][1]).reshape(-1, 3)[0] + self._pelvis_b())[0]) for f in S.FINGERS]
        return max(xs + [float(self._hand_model(side, q, S.GRASP_POINT[side])[0][0])])

    def _tuck_plan(self, side):
        """The legs of one arm's way to its carry pose, solved without physics before that arm moves.  Raises Refused.
        way: 'holding' (grasp point to the carry point, orientation kept), 'hang' (empty: the arm's carry joints, reached as a pose),
        'hang_point' (the same, the hand only brought back as a point before the joints go to their values), 'point' (empty with the
        torso leaning: the carry point, orientation free)."""
        other = "left" if side == "right" else "right"
        held = self.holding[side] or self.gripped[side]
        sg = 1.0 if side == "left" else -1.0
        arm = list(self.arm[side])
        ids = [self.idx[n] for n in arm]
        gp = S.GRASP_POINT[side]
        q0 = self.q_cmd.copy()
        p0, R0 = self._hand_model(side, q0, gp)[:2]
        H0 = R0 @ R_REF.T
        cx, cy, zc = S.CARRY_HELD_M[0], sg * S.CARRY_HELD_M[1], self.h_cmd + S.CARRY_HELD_M[2]
        point = np.array([cx, cy, zc])
        qc = q0.copy()
        qc[ids] = self._carry_arm(side)
        nothing = {"held": held, "way": "already there", "use": None, "legs": [], "joints": None}
        if held:
            if float(np.linalg.norm(p0 - point)) <= S.POS_TOL_M:
                return nothing
            variants = [("holding", use, lift) for use in ("arm", "whole") for lift in (S.TUCK_LIFT_M, 0.0)]
        elif self._reach_x_model(side, qc) <= S.TUCK_X_MAX_M:
            if float(np.abs(q0[ids] - qc[ids]).max()) <= S.FINGER_TOL_RAD:
                return nothing
            variants = [(way, "arm", lift) for way in ("hang", "hang_point") for lift in (S.TUCK_LIFT_M, 0.0)]
        else:
            if float(np.linalg.norm(p0 - point)) <= S.POS_TOL_M:
                return nothing
            variants = [("point", "arm", lift) for lift in (S.TUCK_LIFT_M, 0.0)]
        v, w = (S.HELD_V_MS, S.HELD_W_DEGS) if held else (S.FREE_V_MS, S.FREE_W_DEGS)

        def line(pa, pb, Ha, Hb):
            if Ha is None:
                return lambda u: (pa + u * (pb - pa), None)
            wv = log_R(Hb @ Ha.T)
            return lambda u: (pa + u * (pb - pa), exp_R(u * wv) @ Ha)
        why, first = "", ""
        for way, use, lift in variants:
            dofs = arm if use == "arm" else self.waist + arm
            keep = []
            if use == "whole" and self._stays(other):
                keep, dofs = [self._keep(other)], dofs + self.arm[other]
            up = np.array([p0[0], p0[1], p0[2] + lift])
            if way == "holding":
                up[2] = max(up[2], zc)
                pts = [(p0, H0), (up, H0), (np.array([min(p0[0], cx), cy, up[2]]), H0), (point, H0)]
            elif way == "hang":
                pc, Rc = self._hand_model(side, qc, gp)[:2]
                Hc = Rc @ R_REF.T
                up[2] = max(up[2], pc[2])
                pts = [(p0, H0), (up, H0), (np.array([pc[0], pc[1], up[2]]), Hc), (pc, Hc)]
            elif way == "hang_point":
                pts = [(p0, None), (up, None), (np.array([min(p0[0], cx), cy, up[2]]), None)]
            else:
                up[2] = max(up[2], zc)
                pts = [(p0, None), (up, None), (np.array([min(p0[0], cx), cy, up[2]]), None), (point, None)]
            legs, q, why, rec = [], q0.copy(), "", []
            for name, (pa, Ha), (pb, Hb) in zip(("up", "back", "down"), pts[:-1], pts[1:]):
                if float(np.linalg.norm(pb - pa)) < 1e-4 and (Ha is None or float(np.linalg.norm(log_R(Hb @ Ha.T))) < 1e-4):
                    continue
                task = Task(side, gp, line(pa, pb, Ha, Hb))
                n, size = self._path_steps([task], v, w)
                q, ep, er = self._plan([task] + keep, dofs, max(20, min(n, 150)), q=q, rec=rec)
                if ep > S.IK_PLAN_TOL_M or er > S.IK_PLAN_TOL_DEG:
                    why = (f"the {side} arm cannot follow the '{name}' leg of the way to its carry pose"
                           + (" with the hand's orientation kept, with or without the waist's help" if held else "")
                           + f" (the solve ends {ep * 1e3:.0f} mm / {er:.1f} deg from it)")
                    break
                legs.append((name, [task] + keep, dofs, n, size))
            first = first or why
            if not why:
                break
        if why:
            raise Refused("IK_UNREACHABLE", (why if held else first) + "; this arm did not move")
        joints = None
        if way in ("hang", "hang_point"):
            joints = qc[ids].copy()
            q[ids] = joints
        com = self._com_model(q)
        if self._margin(com) < S.BALANCE_MARGIN_M:
            raise Refused("WOULD_TIP", f"with the {side} arm in its carry pose the centre of mass would be {self._margin(com) * 1e3:.1f} mm inside the feet's "
                          f"outline (needed: {S.BALANCE_MARGIN_M * 1e3:.0f} mm)", com_xy=[round(float(com[0]), 4), round(float(com[1]), 4)])
        return {"held": held, "way": way, "use": use, "legs": legs, "joints": joints, "dofs": list(dofs), "keep": keep, "Q": rec + ([joints] if joints is not None else [])}

    def _swing(self, ids, at, n, leg="joints"):
        """Joints along at(share of the time) in n control steps, under the contact and balance rules.  -> (status, reason, steps, info)."""
        f0 = self._watch0()
        for i in range(1, n + 1):
            self.q_cmd[ids] = at(i / n)
            self._tick(watch=f0)
            com = self._com_b()
            if self.hit is not None:
                got = ("contact", {"leg": leg, **self.hit_info})
            elif self._tipping(com):
                got = ("balance", {"leg": leg, "com_xy": [round(float(com[0]), 4), round(float(com[1]), 4)], "inside_m": round(self._margin(com), 4)})
            else:
                continue
            self.q_cmd[ids] = np.clip(self.q[ids], self.lim[ids, 0], self.lim[ids, 1])
            return ("stopped", got[0], i, got[1])
        return "reached", None, n, {}

    def _tuck_run(self, side, plan, w=None):
        """w: the way finder's way to the plan's end (around.py), run instead of the plan's legs."""
        ids = [self.idx[n] for n in self.arm[side]]
        k, status, reason, info = 0, "reached", None, {}
        if w is not None:
            along = AW.Along(w)
            status, reason, k, info = self._swing([self.idx[n] for n in along.joints], along.at, along.n, "around")
            plan = dict(plan, legs=[], way=plan["way"] + " (around)")
        for name, tasks, dofs, n, size in plan["legs"]:
            status, reason, nk, ep, er, info = self._servo(tasks, dofs, n, size, C.MOVE_STEPS_MAX)
            k += nk
            if status != "reached":
                info = {**info, "leg": name}
                break
        if status == "reached" and plan["joints"] is not None and float(np.abs(self.q_cmd[ids] - plan["joints"]).max()) > 1e-3:
            q0, q1 = self.q_cmd[ids].copy(), plan["joints"]
            sp = self._profile([(float(np.abs(q1 - q0).max()), math.radians(S.TUCK_W_DEGS), math.radians(S.TUCK_WACC_DEGS2))])
            n = len(sp) // S.SUBSTEPS
            status, reason, nk, info = self._swing(ids, lambda u: q0 + float(sp[max(0, round(u * n) * S.SUBSTEPS - 1)]) * (q1 - q0), n)
            k += nk
        for _ in range(round(S.TUCK_SETTLE_S / S.CONTROL_DT_S)):
            self._tick()
            k += 1
        p = self._hand_meas(side)[0]
        row = {"status": status, "reason": reason, "carry_pose": "holding" if plan["held"] else "empty", "way": plan["way"], "joints_used": plan["use"],
               "holding": self.holding[side], "legs": [leg[0] for leg in plan["legs"]] + (["joints"] if plan["joints"] is not None else []),
               "grasp_point_xyz": [round(float(v), 4) for v in p],
               **{kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in info.items() if kk != "path_done"}}
        if plan["joints"] is not None and status == "reached":
            row["joint_err_rad"] = round(float(np.abs(self.q[ids] - plan["joints"]).max()), 4)
        return status, reason, k, row

    def _c_tuck(self, a, t0):
        sides = list(C.HANDS) if a["hand"] == "both" else [a["hand"]]
        if len(sides) == 2 and self.gripped["left"] and self.gripped["left"] == self.gripped["right"]:
            raise Refused("HAND_NOT_FREE", f"both hands hold the same object ({self.gripped['left']}): tuck moves each arm on its own; carry it with move_both",
                          holding=self.gripped["left"])
        # a holding arm first (it may use the waist), then the empty one(s): each arm is solved just before it moves
        sides.sort(key=lambda sd: 0 if (self.holding[sd] or self.gripped[sd]) else 1)
        rows, k, status, reason, ways = {}, 0, "reached", None, []
        for side in sides:
            w = None
            try:
                try:
                    plan = self._tuck_plan(side)
                    w = AW.tuck_way(self, side, plan)
                except Refused as r:
                    # 12-22: no straight legs back (a hand deep in a hood, the torso leaning): the joints straight to the carry pose, around what stands there
                    plan = self._tuck_swing(side) if AW.on() and not self.go_straight and r.reason == "IK_UNREACHABLE" else None
                    if plan is None:
                        raise
                    w = AW.tuck_way(self, side, plan)
                    if w is not None and w.Q is None:
                        raise
            except Refused as r:
                if k == 0 and not rows:
                    raise
                rows[side] = {"status": "refused", "reason": r.reason, "message": r.message}
                status, reason = "stopped", "no_progress"
                break
            if AW.blocked(w) and not AW.shut(w) and plan["way"] != "swing":          # not free, by little: an empty hand's joints straight in, when that way is
                p2 = self._tuck_swing(side)
                w2 = AW.tuck_way(self, side, p2) if p2 is not None else w
                if w2 is None or w2.Q is not None and not w2.goals:
                    plan, w = p2, w2
            if AW.shut(w):                                   # no free way in: not begun (an empty hand's joints straight in are looked at too)
                p2 = self._tuck_swing(side) if plan["way"] != "swing" else None
                w2 = AW.tuck_way(self, side, p2) if p2 is not None else w
                if AW.shut(w2):
                    ways.append(w)
                    rows[side] = {"status": "stopped", "reason": "in_the_way", "carry_pose": "it stays where it is", "holding": self.holding[side], "legs": []}
                    status, reason = "stopped", "in_the_way"
                    break
                plan, w = p2, w2
            ways += [w] if w is not None else []
            st, rs, n, rows[side] = self._tuck_run(side, plan, w if w is not None and w.Q is not None else None)
            k += n
            if rs in ("no_progress", "joint_limit") and AW.on() and not self.go_straight:      # 12-22: stuck on the legs without a contact (seen once, the torso leaning 20 deg): the joints on from there
                plan = self._tuck_swing(side)
                w = AW.tuck_way(self, side, plan) if plan is not None else None
                if plan is not None and (w is None or w.Q is not None):
                    st, rs, n, rows[side] = self._tuck_run(side, plan, w)
                    k += n
            if st != "reached":
                status, reason = st, rs
                break
        ok, xmax = self.tucked()
        msg = "; ".join(f"{sd} arm ({r.get('carry_pose', 'not solved: ' + str(r.get('message')))}): {r['status']}" + (f" ({r['reason']})" if r.get("reason") else "")
                        for sd, r in rows.items())
        msg += (f"; clear for base (farthest point {xmax:.3f} m in front of the ankles)" if ok else
                f"; NOT clear for base: a hand or what it holds is {xmax:.3f} m in front of the ankles (limit {S.TUCK_X_MAX_M:.3f} m)")
        out = self._outcome("tuck", status, reason, k, t0, msg, arms=rows, clear_for_base=ok, farthest_x_m=round(xmax, 4))
        for w in ways:
            AW.tell(out, w)
        return out

    def _tuck_swing(self, side):
        """An empty hand's plan of joints alone: the arm straight in joint space to its carry pose (None for a hand that holds something: its turn is kept)."""
        if self.holding[side] or self.gripped[side]:
            return None
        ids = [self.idx[n] for n in self.arm[side]]
        q0, q1 = self.q_cmd[ids].copy(), self._carry_arm(side)
        m = max(2, int(math.ceil(float(np.abs(q1 - q0).max()) / 0.1)))
        return {"held": None, "way": "swing", "use": "arm", "legs": [], "joints": q1, "dofs": list(self.arm[side]), "keep": [], "Q": [q0 + (q1 - q0) * i / m for i in range(m + 1)]}

    def warm(self):
        """What the first motion would otherwise wait for: the way finder reads the room (the host calls it while a task opens)."""
        return AW.warm(self)

    # ---- base
    def tucked(self):
        """(ok, the farthest-forward x of the grasp points, fingertips and held objects, in the action frame)."""
        xs = []
        for s in C.HANDS:
            xs.append(self._hand_meas(s)[0][0])
            xs += [self._body_b(f"{s}_{f}_fingertip")[1][0] for f in S.FINGERS]
            if self.holding[s]:
                xs.append(self._obj_pose_b(self.holding[s])[0][0])
        return bool(max(xs) <= S.TUCK_X_MAX_M), float(max(xs))

    def _fold(self, t0):
        """The arms in and the torso upright before the base moves, as tuck and posture do it (the G1-D does the same, setting HOST2_MOVE_AROUND):
        -> (control steps, what was done; None: nothing had to be done or the setting is off)."""
        if os.environ.get("HOST2_MOVE_AROUND", "0") != "1" or (self.tucked()[0] and self.hip_cmd <= 1e-6 and not any(
                abs(float(self.q[self.idx[j]])) > math.radians(S.FOLD_TORSO_DEG) for j in ("waist_pitch_joint", "waist_yaw_joint"))):
            return 0, None
        n, said = 0, []

        def note(what, o):
            nonlocal n
            n += o["steps"]
            said.append(f"{what} {o['status']}" + (f" ({o.get('reason')}: {o['message']})" if o["status"] != "reached" else ""))
            return o["status"] == "reached"

        def arms():
            out = [s for s in C.HANDS if self._reach_x_model(s, self.q) > S.TUCK_X_MAX_M] or list(C.HANDS)
            try:
                return note("arms in", self._c_tuck({"hand": "both" if len(out) == 2 else out[0]}, t0))
            except Refused as r:                             # a hand deep in a hood: no way back for the arm from there
                said.append(f"arms in refused ({r.reason}: {r.message})")
                return False

        turned = self.hip_cmd > 1e-6 or any(abs(float(self.q[self.idx[j]])) > math.radians(S.FOLD_TORSO_DEG) for j in ("waist_pitch_joint", "waist_yaw_joint"))
        came = self.tucked()[0] or arms()
        if came and (turned or not self.tucked()[0]):        # a leaning or turned torso keeps the tucked hands further forward (12-22: 0.222 m, 2 mm too far)
            if note("torso upright", self._c_posture({"lean_deg": 0.0, "turn_deg": 0.0, "side_deg": 0.0, "keep_hands": False}, t0)) or not self.tucked()[0]:
                arms()                                       # tucked beside a turned torso, the arms went round with it (12-22: a hand 0.2 m behind the body): to their carry pose
        return n, "; ".join(said)

    def _c_base(self, a, t0):
        st = self.stations.get(a["station"])
        if st is None:
            raise Refused("UNKNOWN_STATION", f"no station {a['station']!r} (stations: {sorted(self.stations)})")
        ur = st.get("u_range")
        if ur is not None and not ur[0] <= a["u_m"] <= ur[1]:
            raise Refused("OUT_OF_RANGE", f"u_m {a['u_m']:g} is outside the station's line [{ur[0]:g}, {ur[1]:g}]")
        if a.get("keep_hands"):                               # HOST2_BASE_KEEP: the hands stay where they are in the room, nothing is folded
            from . import basekeep as BK
            f = float(st["facing_yaw"])
            return BK.run(self, a, np.array(st["origin_xy"], float) + a["u_m"] * np.array(st["direction_xy"], float)
                          - (a.get("v_m", S.BASE_V_DEFAULT_M) + S.FOOT_X_M[1]) * np.array([math.cos(f), math.sin(f)]), f + math.radians(a.get("yaw_deg", 0.0)), t0)
        k, folded = self._fold(t0)
        if self.hip_cmd > 1e-6:
            raise Refused("OUT_OF_RANGE", f"the body leans {math.degrees(self.hip_cmd):.1f} deg from the hips; the base moves only with the pelvis upright "
                          f"(posture lean_deg at most {S.POSTURE_WAIST_LEAN_MAX_DEG:g} first)")
        ok, xmax = self.tucked()
        if not ok and folded and not k:
            raise Refused("ARMS_NOT_CLEAR", f"{folded}; a hand (or what it holds) is {xmax:.3f} m in front of the ankles; it must be at most {S.TUCK_X_MAX_M:.3f} m "
                          "before the base moves", farthest_x_m=round(xmax, 4))
        if not ok and folded:
            return self._outcome("base", "stopped", "ARMS_NOT_CLEAR", k, t0, f"nothing relocated: {folded}; a hand (or what it holds) is {xmax:.3f} m in front of the "
                                 f"ankles; it must be at most {S.TUCK_X_MAX_M:.3f} m before the base moves", farthest_x_m=round(xmax, 4), **self._station_coords())
        if not ok:
            raise Refused("ARMS_NOT_CLEAR", f"a hand (or what it holds) is {xmax:.3f} m in front of the ankles; it must be at most {S.TUCK_X_MAX_M:.3f} m "
                          "(0.06 m beyond the toes) before the base moves", farthest_x_m=round(xmax, 4))
        f = float(st["facing_yaw"])
        v = a.get("v_m", S.BASE_V_DEFAULT_M)
        d = np.array(st["direction_xy"], float)
        xy1 = np.array(st["origin_xy"], float) + a["u_m"] * d - (v + S.FOOT_X_M[1]) * np.array([math.cos(f), math.sin(f)])
        yaw1 = f + math.radians(a.get("yaw_deg", 0.0))
        b0 = list(self.base)
        dyaw = (yaw1 - b0[2] + math.pi) % (2 * math.pi) - math.pi
        held0 = {s: self.holding[s] for s in C.HANDS}
        rel0 = {s: self._held_rel(s) for s in C.HANDS if held0[s]}
        up = self._profile([(S.BASE_LIFT_M, S.BASE_V_MS, S.BASE_ACC_MS2)])
        slide = self._profile([(float(np.linalg.norm(xy1 - np.array(b0[:2]))), S.BASE_V_MS, S.BASE_ACC_MS2),
                               (abs(dyaw), math.radians(S.BASE_W_DEGS), math.radians(S.BASE_WACC_DEGS2))])
        # the contact rule while the body is lifted and carried: a link (or a hand) that meets something stops the slide where
        # it is; the body is then lowered there.  The lowering itself is not stopped (the feet meet the floor).
        f0 = self._watch0()
        hit, lift_top = None, S.BASE_LIFT_M
        placed = bool(getattr(self, "base_place", False))     # a training walk is not driven (rua/host2/room/route.py)
        moved = self._place_base(b0, xy1, b0[2] + dyaw, held0) if placed else None
        for phase, sp in (() if placed else (("lift", up), ("slide", slide), ("lower", up))):
            if hit is not None and phase == "slide":
                continue
            for i in range(len(sp) // S.SUBSTEPS):
                roots = []
                for j in range(S.SUBSTEPS):
                    u = float(sp[i * S.SUBSTEPS + j])
                    if phase == "lift":
                        self.lift = S.BASE_LIFT_M * u
                    elif phase == "lower":
                        self.lift = lift_top * (1 - u)
                    else:
                        self.base = [b0[0] + u * (xy1[0] - b0[0]), b0[1] + u * (xy1[1] - b0[1]), b0[2] + u * dyaw]
                    roots.append(self._hold_q())
                self._tick(roots, watch=f0 if phase != "lower" else None)
                k += 1
                if self.hit is not None and phase != "lower":
                    hit = dict(self.hit_info, phase=phase)
                    ist = i * S.SUBSTEPS + self.n_sub - 1          # the last physics step that ran: the hold stays at its target
                    u = float(sp[ist])
                    if phase == "lift":
                        self.lift = lift_top = S.BASE_LIFT_M * u
                    else:
                        self.base = [b0[0] + u * (xy1[0] - b0[0]), b0[1] + u * (xy1[1] - b0[1]), b0[2] + u * dyaw]
                    self.q_cmd[self.hold_ids] = self._hold_q()
                    break
        self.lift = 0.0
        self.station = a["station"]
        for _ in range(round(S.BASE_SETTLE_S / S.CONTROL_DT_S)):
            self._tick()
            k += 1
        self.foot0 = {s: self._body_b(f"{s}_ankle_pitch_link")[1].copy() for s in C.HANDS}
        pw = self.pose[self.bidx["pelvis"]]
        want = self._hold_q()
        err = float(np.linalg.norm(pw[:2] - want[:2]))
        yaw_err = math.degrees(float(self.q[self.idx["hold_yaw_joint"]] - want[3]))
        held = {}
        for s, rel in rel0.items():
            now = self._held_rel(s) if self.holding[s] == held0[s] else None
            held[s] = {"object": held0[s], "still_held": now is not None,
                       "slip_mm": None if now is None else round(float(np.linalg.norm(now[0] - rel[0])) * 1e3, 2),
                       "slip_deg": None if now is None else round(math.degrees(float(np.linalg.norm(log_R(now[1] @ rel[1].T)))), 2)}
        if hit is not None:
            left = float(np.linalg.norm(xy1 - np.array(self.base[:2])))
            return self._outcome("base", "stopped", "contact", k, t0, f"the relocation stopped while the body was carried ({hit['phase']}), {left * 1e3:.0f} mm from "
                                 f"its goal, and the body was set down there: " + self._contact_msg(hit)[9:], base_err_mm=round(left * 1e3, 2),
                                 base_yaw_err_deg=round(math.degrees(abs((yaw1 - self.base[2] + math.pi) % (2 * math.pi) - math.pi)), 3),
                                 held=held, **{k_: v_ for k_, v_ in hit.items() if k_ != "phase"}, **self._station_coords())
        return self._outcome("base", "reached", None, k, t0, f"relocated (carried by the hold, no walking): pelvis {err * 1e3:.1f} mm / {yaw_err:.2f} deg from its place", base_err_mm=round(err * 1e3, 2),
                             base_yaw_err_deg=round(yaw_err, 3),
                             held=held, **({"placed": True, "moved_with": moved} if placed else {}), **self._station_coords())

    def _place_base(self, b0, xy1, yaw1, held):
        """The held pelvis placed at the goal (setting HOST2_WALK_PLACE): the hold joints are set to the goal pose in one step (the
        other joints keep their angles), what the hands hold is moved by the same planar motion by the scene (self.on_place(root_before,
        root_after, held) -> what it moved).  No lift, no slide, no contact rule on the way; the settle of the base control follows."""
        self.base = [float(xy1[0]), float(xy1[1]), float(yaw1)]
        self.q_cmd[self.hold_ids] = self._hold_q()
        self.qd_cmd[self.hold_ids] = 0.0
        q = np.array(self.q, dtype=np.float64)
        q[self.hold_ids] = self.q_cmd[self.hold_ids]
        qt = torch.tensor(q[None], dtype=torch.float32, device=self.dev)
        self.robot.write_joint_position_to_sim_index(position=qt)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qt))
        fn = getattr(self, "on_place", None)
        if fn is None:
            return None
        pose = lambda b: [b[0], b[1], 0.0, 0.0, 0.0, math.sin(b[2] / 2), math.cos(b[2] / 2)]   # noqa: E731 - the base frame on the floor
        return fn(pose(b0), pose(self.base), held)

    def _held_rel(self, side):
        """Pose of the held object in the palm frame."""
        R, p = self._body_b(S.PALM_LINK.format(side=side))
        po, Ro = self._obj_pose_b(self.holding[side])
        return R.T @ (po - p), R.T @ Ro

    # ---- press
    def _tip_pt(self, side, finger):
        T = self.M.fk({n: self.q_cmd[self.idx[n]] for n in self.fing[side]}, links=[f"{side}_{finger}_fingertip", S.PALM_LINK.format(side=side)])
        Rp, pp = T[S.PALM_LINK.format(side=side)]
        return Rp[0].T @ (T[f"{side}_{finger}_fingertip"][1][0] - pp[0])

    def _push(self, side, axis, mean=False):
        """The outside force on this hand / forearm against the press direction (N; axis in the action frame, the force read in the world)."""
        return -float((Rz(-self.base[2]) @ (self.fext_mean if mean else self.fext)[side]) @ axis)

    def _tip_jac(self, side, pt, dofs):
        """3 x n Jacobian of a hand's point (action frame) for the joints `dofs`, at the measured joint angles."""
        p, _R, js = self._hand_model(side, self.q, pt)
        col = {n: i for i, n in enumerate(dofs)}
        J = np.zeros((3, len(dofs)))
        for n, ax, o in js:
            if n in col:
                J[:, col[n]] = np.cross(ax, p - o)
        return J

    def _c_press(self, a, t0):
        side, axis = a["hand"], np.array(a["axis"])
        if self.holding[side]:
            raise Refused("HAND_NOT_FREE", f"the {side} hand holds {self.holding[side]}: a press needs the hand's fingers", holding=self.holding[side])
        k = 0
        if self.hand[side]["shape"] != "point":
            self.hand[side] = {"shape": "point", "value": None}
            k += self._drive_fingers(side, self.shape_goal(side, "point", 1.0))[0]
        pt = self._tip_pt(side, a["finger"])
        if "quat_xyzw" in a or "yaw_deg" in a:                # the caller's orientation of the hand
            H1 = self._goal_H(a, side)
            if float((H1 @ R_REF)[:, 2] @ axis) < -1e-6:
                raise Refused("OUT_OF_RANGE", "in that orientation the finger points away from the press direction (more than 90 deg between the "
                              "finger's direction and the axis): the fingertip cannot push backwards")
        else:                                                 # none given: the smallest turn that lays the finger along the axis
            R = self._hand_meas(side)[1]
            z = R[:, 2]                                       # the finger's direction now
            c = np.cross(z, axis)
            ang = math.atan2(float(np.linalg.norm(c)), float(z @ axis))
            Ra = np.eye(3) if ang < 1e-6 else (rot_axis(c / np.linalg.norm(c), ang) if np.linalg.norm(c) > 1e-6 else rot_axis(R[:, 0], math.pi))
            H1 = Ra @ R @ R_REF.T
        xyz = np.array(a["xyz"])
        p_start = xyz - a["standoff_m"] * axis
        dofs = self.waist + self.arm[side]

        def way(H):
            t_ = Task(side, pt, self._line(side, p_start, H, pt))
            st_ = Task(side, pt, lambda s: (p_start + s * (a["standoff_m"] + a["depth_m"]) * axis, H))
            n_, size_ = self._path_steps([t_], S.FREE_V_MS, S.FREE_W_DEGS)
            self._check_goal([t_], dofs, max(20, min(n_, 150)))
            self._check_goal([st_], dofs, 20, q=self._plan([t_], dofs, max(20, min(n_, 150)))[0])
            return t_, st_, n_, size_
        why = None
        for turn in ((0.0,) if "quat_xyzw" in a or "yaw_deg" in a else S.PRESS_TURNS_DEG):      # none given: the hand turned about the finger as the arm needs it
            try:
                H_ = H1 if turn == 0.0 else rot_axis(axis, math.radians(turn)) @ H1
                task, stroke, n_path, size = way(H_)
                H1, why = H_, None
                break
            except Refused as r:
                why = why or r
        if why is not None:
            raise why
        status, reason, n, ep, er, info = self._servo([task], dofs, n_path, size, 300)
        k += n
        if status != "reached" and ep > S.PRESS_APPROACH_OK_M:
            return self._outcome("press", status, reason, k, t0, "the approach to the stand-off point ended: " + self._msg(status, reason, ep, er, info),
                                 travel_m=0.0, peak_force_n=0.0, retracted=False, stop=None, pos_err_mm=round(ep * 1e3, 2), **info)
        # the stroke: the tip's target advances along the axis; no feedback term (it would wind up against the face).  From
        # PRESS_NEAR_M before the face point until the first touch it advances at PRESS_NEAR_SPEED_MS: the first touch of a stiff
        # face is an impact that grows with the speed (at PRESS_SPEED_MS it read 34 - 46 N whatever force_n was)
        total = a["standoff_m"] + a["depth_m"]
        s_t, touched_once, at_touch = 0.0, False, None
        p_begin = self._hand_meas(side, pt)[0].copy()
        peak, stop, travel = 0.0, "depth", 0.0
        w0 = self._watch0(leave=(side,))                      # the contact rule in the stroke: the other hand and every other link
        met, hit = None, None
        rows = []                                             # diagnosis (RUA_BODY_TRACE_DIR): the stroke and the hold step by step
        fh = [None]

        def row(phase):
            if TRACE.on():
                pm_ = self._hand_meas(side, pt)[0]
                pc_ = self._hand_model(side, self.q_cmd, pt)[0]
                par = self._arm_partner(side)
                rows.append({"phase": phase, "push_n": round(self._push(side, axis), 2), "force_n": round(float(np.linalg.norm(self.fext[side])), 2),
                             "push_mean_n": round(self._push(side, axis, mean=True), 2), "cmd_n": None if fh[0] is None else round(fh[0].commanded_n, 2),
                             "travel_mm": round(float((pm_ - p_begin) @ axis) * 1e3, 3), "lead_mm": round(float((pc_ - pm_) @ axis) * 1e3, 3),
                             "side_mm": round(float(np.linalg.norm((pc_ - pm_) - ((pc_ - pm_) @ axis) * axis)) * 1e3, 3),
                             "groups_n": {g: round(float(np.linalg.norm(self._grp_force(side, g))), 1) for g in ("palm", "forearm") + S.FINGERS
                                          if np.linalg.norm(self._grp_force(side, g)) > 0.05},
                             "on": None if par is None else [par[0], par[1]],
                             "finger_q": [round(float(self.q[self.idx[n]] - self.q_cmd[self.idx[n]]), 4) for n in self.fing[side] if a["finger"] in n]})

        while s_t < total - 1e-9:
            near = not touched_once and s_t >= a["standoff_m"] - S.PRESS_NEAR_M
            s_t = min(total, s_t + (S.PRESS_NEAR_SPEED_MS if near else S.PRESS_SPEED_MS) * S.CONTROL_DT_S)
            ref = self._refs([stroke], s_t / total)
            dq = self._ik(self.q_cmd, [stroke], ref, dofs)
            for nm, d in zip(dofs, dq):
                self.q_cmd[self.idx[nm]] += d
            self._tick(watch=w0, until=lambda: self._push(side, axis) >= a["force_n"])     # the force rule reads every physics step
            k += 1
            f = max(0.0, self._push(side, axis))
            peak = max(peak, f)
            travel = float((self._hand_meas(side, pt)[0] - p_begin) @ axis)
            row("stroke")
            if f > S.PRESS_TOUCH_N:                          # what the pressing hand touches, by name (the last control step with a push)
                met = self._arm_partner(side) or met
                if not touched_once:
                    at_touch = travel
                touched_once = True
            if self.hit is not None:
                stop, hit = "contact", dict(self.hit_info)
                for nm in dofs:
                    self.q_cmd[self.idx[nm]] = float(np.clip(self.q[self.idx[nm]], *self.lim[self.idx[nm]]))
                break
            if f >= a["force_n"]:
                stop = "force"
                break
            if s_t - travel > S.PRESS_STALL_LAG_M:
                stop = "stall"
                break
        held_s = 0.0
        f_touch, f_hold = f if stop in ("force", "stall") else None, []
        tip_moved = None
        if a.get("hold_s") and stop in ("force", "stall"):
            # The hold: the stroke's joint targets ran ahead of the fingertip - their point lies inside the pressed face and the
            # position drives would push with stiffness x that lead for as long as the hold lasts (measured: 161.5 N at force_n 5).
            # So the targets go back to the measured joints (the drives hold the pose the stroke ended in and add no push) and the push
            # is made by force: force_n along the axis, closed on the measured push (_twohand/forcehold.py: Isaac Lab's operational-space
            # controller in its contact-force mode), as feed-forward efforts of the waist and this arm.  The first step has no
            # reading but the first touch's impact: it pushes with force_n alone.  Through the hold the targets keep following the
            # measured joints (PRESS_HOLD_FOLLOW of the difference each control step): what the fingers and joints were compressed
            # by at the touch would otherwise stay in the held push.
            ids = [self.idx[nm] for nm in dofs]
            for nm in dofs:
                self.q_cmd[self.idx[nm]] = float(np.clip(self.q[self.idx[nm]], *self.lim[self.idx[nm]]))
            fh[0] = ForceHold(axis, a["force_n"], S.PRESS_HOLD_GAIN, S.PRESS_TOUCH_N)
            p_hold0 = self._hand_meas(side, pt)[0].copy()
            push = None
            for _ in range(math.ceil(a["hold_s"] / S.CONTROL_DT_S)):
                self.tau_ff[ids] = fh[0].efforts(self._tip_jac(side, pt, dofs), None if push is None else push * axis)
                self._tick(sub=lambda: f_hold.append(max(0.0, self._push(side, axis))))
                k += 1
                push = max(0.0, self._push(side, axis, mean=True))
                for nm in dofs:                              # the targets follow the measured joints: the drives keep no push of their own
                    j = self.idx[nm]
                    self.q_cmd[j] = float(np.clip(self.q_cmd[j] + S.PRESS_HOLD_FOLLOW * (self.q[j] - self.q_cmd[j]), *self.lim[j]))
                row("hold")
            self.tau_ff[ids] = 0.0
            peak = max(peak, max(f_hold))
            tip_moved = float((self._hand_meas(side, pt)[0] - p_hold0) @ axis)
            held_s = a["hold_s"]
        f_end = max(0.0, self._push(side, axis))
        TRACE.dump("h2_press", rows, action=a, stop=stop)
        hold = {"touch_force_n": None if f_touch is None else round(f_touch, 2),
                "hold_force_n": round(float(np.mean(f_hold)), 2) if f_hold else None, "hold_peak_n": round(float(np.max(f_hold)), 2) if f_hold else None,
                "hold_end_n": round(float(np.mean(f_hold[-S.SUBSTEPS:])), 2) if f_hold else None,
                "hold_tip_moved_mm": None if tip_moved is None else round(tip_moved * 1e3, 2)}
        back = Task(side, pt, self._line(side, p_start, H1, pt))
        deep = 0.0 if at_touch is None else max(0.0, travel - at_touch)          # past the first touch (depth_m of the outcome, as on the G1-D)
        nb, sb = self._path_steps([back], S.FREE_V_MS, S.FREE_W_DEGS)
        st2, rs2, n2, ep2, er2, _ = self._servo([back], dofs, nb, sb, 300, watch_contact=False)
        k += n2
        touched = stop in ("force", "stall") or peak > S.PRESS_TOUCH_N
        tw = None if met is None else {"link": met[0], "object": met[1], "at": met[2]}
        if hit is not None:                                   # the stroke was ended by the contact rule on another link than the pressing hand
            return self._outcome("press", "stopped", "contact", k, t0, f"the stroke was stopped after {travel * 1e3:.1f} mm: " + self._contact_msg(hit)[9:],
                                 travel_m=round(travel, 4), depth_m=round(deep, 4), peak_force_n=round(peak, 2), force_at_stop_n=round(f_end, 2), stop=stop,
                                 retracted=bool(st2 == "reached"), held_s=held_s, finger=a["finger"], touched=tw, **hold, **hit)
        return self._outcome("press", "contact" if touched else "no_contact", None, k, t0,
                             f"stroke ended by {stop} after {travel * 1e3:.1f} mm from the stand-off point; largest push {peak:.1f} N"
                             + (f"; touched: {met[0]} on {met[1]}" if met is not None and touched else "")
                             + ("" if st2 == "reached" else f"; the return ended {ep2 * 1e3:.0f} mm from the stand-off point ({rs2})"),
                             travel_m=round(travel, 4), depth_m=round(deep, 4), peak_force_n=round(peak, 2), force_at_stop_n=round(f_end, 2), stop=stop,
                             retracted=bool(st2 == "reached"), held_s=held_s, finger=a["finger"], touched=tw, **hold)

    # ---- turn
    def _c_turn(self, a, t0):
        if a.get("regrip"):                                      # 12-22: beyond one grip's reach (regrip.py)
            from . import regrip as RG
            return RG.turn(self, a, t0)
        if regrip.TF.on() and not a.get("_rest"):                # HOST2_TURN_TO_FREE: the last degrees of a cap's thread belong to the turn that asked for them
            return regrip.TF.plain(self, a, self.gripped[a["hand"]], lambda b: self._c_turn(dict(b, _rest=True), self.sim_t))
        side, axis, ang = a["hand"], np.array(a["axis"]), math.radians(a["angle_deg"])
        p0, R0 = self._hand_meas(side)
        H0 = R0 @ R_REF.T
        c = np.array(a["center"]) if "center" in a else p0.copy()

        def ref(s):
            Rs = rot_axis(axis, s * ang)
            return c + Rs @ (p0 - c), Rs @ H0
        task = Task(side, S.GRASP_POINT[side], ref)
        task.angle, task.length = abs(ang), abs(ang) * float(np.linalg.norm(np.cross(axis, p0 - c)))
        other = "left" if side == "right" else "right"
        tasks, dofs = [task], self.waist + self.arm[side]
        if self._stays(other):
            tasks.append(self._keep(other))
            dofs = dofs + self.arm[other]
        n_path = max(1, math.ceil(abs(a["angle_deg"]) / (a["speed_deg_s"] * S.CONTROL_DT_S)))
        size = task.length + S.IK_ROT_SCALE_M * abs(ang)
        turned, prev = [0.0], [R0.copy()]

        def each(k, s):
            R = self._hand_meas(side)[1]
            turned[0] += step_about(R @ prev[0].T, axis)
            prev[0] = R
        reach = self._arc_deg(side, axis, c, p0, H0, tasks[1:], dofs)
        # no kinematic refusal for a turn: it runs as far as the wrist and arm allow, and says where it ended
        status, reason, k, ep, er, info = self._servo(tasks, dofs, n_path, size, a["max_steps"], each=each)
        td = math.degrees(turned[0])
        msg = (f"turned {td:.1f} deg of {a['angle_deg']:g}" if status == "reached" else
               f"turned {td:.1f} deg of {a['angle_deg']:g}, then " + self._msg(status, reason, ep, er, info))
        wr = {n: round(math.degrees(self.q[self.idx[n]]), 1) for n in self.arm[side][4:]}
        return self._outcome("turn", status, reason, k, t0, msg, turned_deg=round(td, 2), commanded_deg=a["angle_deg"], pos_err_mm=round(ep * 1e3, 2),
                             rot_err_deg=round(er, 2), wrist_joints_deg=wr, arc_deg=reach, **info)

    def _arc_deg(self, side, axis, c, p0, H0, keep, dofs, step=10.0, most=180.0):
        """[most negative, most positive] angle this hand can turn about the axis from where it is, by the joints alone (in steps of `step`)."""
        out = []
        for sg in (-1.0, 1.0):
            q, got = self.q_cmd.copy(), 0.0
            while got < most:
                Rs = rot_axis(axis, sg * math.radians(got + step))
                tasks = [Task(side, S.GRASP_POINT[side], lambda _s, p=c + Rs @ (p0 - c), H=Rs @ H0: (p, H))] + keep
                ref = self._refs(tasks, 1.0)
                for _ in range(12):
                    for n, d in zip(dofs, self._ik(q, tasks, ref, dofs)):
                        q[self.idx[n]] += d
                p, R, _ = self._hand_model(side, q, S.GRASP_POINT[side])
                if np.linalg.norm(ref[0][0] - p) > S.IK_PLAN_TOL_M or math.degrees(float(np.linalg.norm(log_R(ref[0][1] @ R.T)))) > S.IK_PLAN_TOL_DEG:
                    break
                got += step
            out.append(round(sg * got, 1) + 0.0)
        return out

    # ---- the rest
    def _c_actuate(self, a, t0):
        raise Refused("NO_TOOL_PLAN", "actuate is symbolic on this body and no tool rule is connected to this session: nothing was actuated")

    def _c_hold(self, a, t0):
        for _ in range(a["steps"]):
            self._tick()
        return self._outcome("hold", "reached", None, a["steps"], t0, f"held {a['steps'] * S.CONTROL_DT_S:.2f} s")

    def _c_done(self, a, t0):
        n = math.ceil(S.DONE_HOLD_S / S.CONTROL_DT_S)
        for _ in range(n):
            self._tick()
        self.done = True
        return self._outcome("done", "done", None, n, t0, "the episode is over")

    # ------------------------------------------------------------ for checks only (not a control)
    def teleport(self, joint_pos=None, h=None, base=None):
        """Put the robot into a joint set at once (test set-up; no physics path)."""
        if joint_pos is not None:
            for n, v in joint_pos.items():
                self.q_cmd[self.idx[n]] = v
        if h is not None:
            self.h_cmd = h
        if base is not None:
            self.base = list(base)
        self.lift, self.hip_cmd, self.back_cmd, self.h_user = 0.0, 0.0, 0.0, self.h_cmd
        self.H_keep = {s: None for s in C.HANDS}
        self.grip_keep = {s: None for s in C.HANDS}
        self.finger_cmd = {s: False for s in C.HANDS}
        self.q_cmd[self.hold_ids] = self._hold_q()
        self.qd_cmd[:] = 0.0
        q = torch.tensor(self.q_cmd[None], dtype=torch.float32, device=self.dev)
        self.robot.write_joint_position_to_sim_index(position=q)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        for _ in range(10):
            self._tick()
        self.done = False
