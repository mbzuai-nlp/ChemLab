"""The primitives of the Unitree G1-D + Dex3-1 body in Isaac Lab (PhysX on CPU): Session.act(action) / Session.observe().

Not wired into the RUA host (rua/isaac/host.py).  What is scene-specific comes in as arguments:
  stations  {name: {"origin_xy": (x, y), "direction_xy": (dx, dy) unit - the robot line, "facing_yaw": rad - the direction the robot
            faces when it stands at the station, "u_range": (lo, hi) optional}}
  objects   {name: prim path} of the rigid bodies a hand can hold or touch by name; each needs PhysX contact reporting
            (spawned with activate_contact_sensors=True)
  on_step   called after every physics step (the scene updates its own assets there)

Use:    robot = Articulation(Session.robot_cfg())      # before sim.reset()
        Session.enable_contact_reports("/World/Robot") # before sim.reset(): contact reporting on every (nested) link
        sim.reset()
        ses = Session(sim, robot, stations=..., objects=...)
        out = ses.act({"control": "move", "hand": "right", "xyz": [0.6, -0.2, 1.0]})      # {"outcome": {...}, "state": {...}}

Everything a primitive does is physics: joint position targets on the arm, torso and finger drives.  The base is CARRIED (spec.BASE_MODE
"carried", 12-18, Unitree's own method in unitree_sim_isaaclab, _vendor/unitree_sim_isaaclab): the robot has no gravity in the simulator,
the chassis hovers BASE_HOVER_M above the floor and its root velocity is written every physics step (command + pull back onto a held pose,
height and upright, _carry_write), so it does not tip and contacts cannot push it away; an obstacle stops it.  Nothing is attached and
nothing else is teleported.  The older modes stay in the code: "glide" (a force and a torque on the chassis, wheels' friction off),
"relocate" (the root pose written) and "drive" (the wheels driven).  Numbers: spec.py.  What the model is told: manual.py.
"""
from __future__ import annotations

import importlib.util
import math
import os

import numpy as np

from .._twohand import basehold as BH
from .._twohand import contract
from .._twohand import press as PRESS
from .._twohand import robot_gives as RG
from .._twohand import trace as TRACE
from .._twohand.forcehold import ForceHold
from .._twohand.worldcontact import WorldContact, own_part, short_name
from . import around as AW
from . import close_on as CO
from . import off_soft as OS_
from . import thing_felt as TF
from . import comein as CI
from . import kin as KM
from . import line_fine as LF
from . import pair_held as PH
from . import regrip, turn_small
from rua.host2 import cap_other_hand as OTH  # (HOST2_CAP_OTHER_HAND)
from . import straight as ST  # (HOST2_NIP_STRAIGHT)
from . import spec as S

HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = ("left", "right")
OTHER = {"left": "right", "right": "left"}


def _load_cfg():
    sp = importlib.util.spec_from_file_location("g1d_cfg", os.path.join(HERE, "sim", "cfg.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def rides_on(path: str, held: str) -> bool:
    """12-20 (handfeas): True when the prim at path is a part that rides on the held object - its screw cap, its own rigid body named
    '<object>_cap' (the lab's thread rule keeps it on the container's seat).  The contact rule counts such a part as part of what the
    hand holds, not as the world: a hand gripping a capped bottle near its neck touches the cap."""
    tag = f"{held}_cap"
    return any(seg == tag or seg.endswith("_" + tag) for seg in str(path).split("/"))


def _np(v):
    if hasattr(v, "torch"):
        v = v.torch
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    if hasattr(v, "numpy"):
        return np.asarray(v.numpy())
    return np.asarray(v)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def hand_rotation(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """R_hand = Rz(yaw) Ry(pitch) Rx(roll); identity = palm down, fingers forward."""
    return _rz(math.radians(yaw_deg)) @ _ry(math.radians(pitch_deg)) @ _rx(math.radians(roll_deg))


def _slew(cur, target, accel, decel, dt):
    """Unitree's base response limit (_vendor/unitree_sim_isaaclab/action_provider/base_response.py slew): accel while speeding up,
    decel while slowing down or reversing."""
    up = abs(target) > abs(cur) and (cur == 0.0 or (target > 0) == (cur > 0))
    step = (accel if up else decel) * dt
    return cur + max(-step, min(step, target - cur))


def _hull(pts):
    pts = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]                  # counter-clockwise


def support_margin(pts, c):
    """Distance of point c from the nearest edge of the convex hull of pts; + inside, - outside."""
    h = _hull(pts)
    best = 1e9
    for a, b in zip(h, h[1:] + h[:1]):
        ex, ey = b[0] - a[0], b[1] - a[1]
        n = math.hypot(ex, ey)
        best = min(best, (ex * (c[1] - a[1]) - ey * (c[0] - a[0])) / n)
    return best


class _Task:
    """One hand's pose task: a point of the palm link (palm frame) and the palm link's rotation, both in the action frame."""

    def __init__(self, side, local, p0, R0, p1, R1):
        self.side, self.local = side, np.asarray(local, float)
        self.p0, self.R0, self.p1, self.R1 = p0, R0, p1, R1
        self.w = KM.rotvec(R0.T @ R1)
        self.dist, self.ang = float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(self.w))

    def ref(self, s):
        return self.p0 + s * (self.p1 - self.p0), self.R0 @ KM.rotvec_to_mat(s * self.w)


class Session:
    screwed = staticmethod(lambda name: ())  # HOST2_GLASS_SCREWED=1: those of `fitted` that are screwed on, not only set in (room/fitted.py)
    seated = staticmethod(lambda name: False)    # ... and does a place's own seat have the named thing now
    thread_open = None                       # HOST2_TURN_TO_CLOSED=1: (cap) -> rad until its thread is closed (rua/host2/turn_to_closed.py)
    thread_left = None                       # HOST2_TURN_TO_FREE=1: (cap) -> rad until its thread lets go (rua/host2/turn_to_free.py)
    felt = None                              # HOST2_THING_FELT: the scene name of the thing the step works on (host2/session.py, per call)
    close_felt = None                        # HOST2_SCREW_UPRIGHT
    cap_on_thread = None                     # HOST2_OWN_BOTTLE=1: (cap) -> it is on its container's thread (host2/own_bottle.py, per open verb)
    fitted = staticmethod(lambda name: ())    # other named things fixed on a vessel now (room/fitted.py: a reflux tube screwed on its flask)

    @staticmethod
    def robot_cfg(prim_path="/World/Robot", pos=(0.0, 0.0, S.FLOOR_BELOW_ORIGIN_M + 0.0016)):
        """sim/cfg.py's articulation with the two changes this session needs: the stiff arm drives (spec.ARM_STIFFNESS ...) and
        contact reporting on every link.  (Unitree's own arm gains, sim/cfg.py ARM_GAINS_UNITREE, were tried 12-18: the tuck stalled
        57 mm short of its goal - rua/host2/checks/g1d_stand_carried_unitree_arm_gains.json; with these it reached.)"""
        C = _load_cfg()
        cfg = C.make_cfg(prim_path=prim_path, arm_gains=C.ARM_GAINS_STIFF, pos=pos)
        cfg.spawn.activate_contact_sensors = True
        return cfg

    @staticmethod
    def enable_contact_reports(robot_prim="/World/Robot", stage=None) -> int:
        """PhysX contact reporting on every link of the robot.  Call after the Articulation is made and BEFORE sim.reset().  Isaac Lab's
        activate_contact_sensors stops at the first rigid body it meets (AGV_link) and this USD nests the links inside each other, so
        the spawn flag alone reaches only the chassis.  Returns the number of links."""
        from pxr import Sdf, Usd, UsdPhysics, UsdShade

        if stage is None:
            import omni.usd
            stage = omni.usd.get_context().get_stage()
        n = 0
        # The wheels' and casters' colliders get a physics material of their own (ours; the URDF gives none): friction as PhysX's default
        # (WHEEL_FRICTION), combine mode "min", so that the base glide can take their grip on the floor away (friction 0 while it glides)
        # whatever the floor is made of.
        mat = UsdShade.Material.Define(stage, robot_prim.rstrip("/") + "_wheel_material")
        mp = mat.GetPrim()
        api = UsdPhysics.MaterialAPI.Apply(mp)
        api.CreateStaticFrictionAttr(S.WHEEL_FRICTION)
        api.CreateDynamicFrictionAttr(S.WHEEL_FRICTION)
        api.CreateRestitutionAttr(0.0)
        mp.AddAppliedSchema("PhysxMaterialAPI")
        mp.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("min")
        skin, n_skin = None, 0
        if os.environ.get(S.FINGER_SKIN_ENV, "0") == "1":        # the lab's robot-pad material on the hands (spec.FINGER_SKIN)
            skin = UsdShade.Material.Define(stage, robot_prim.rstrip("/") + "_finger_material")
            sp = skin.GetPrim()
            sa = UsdPhysics.MaterialAPI.Apply(sp)
            sa.CreateStaticFrictionAttr(S.FINGER_SKIN[0])
            sa.CreateDynamicFrictionAttr(S.FINGER_SKIN[1])
            sa.CreateRestitutionAttr(0.0)
            sp.AddAppliedSchema("PhysxMaterialAPI")
            sp.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(S.FINGER_SKIN[2])
        for p in Usd.PrimRange(stage.GetPrimAtPath(robot_prim)):
            # on the link prims: the finger meshes are inside instances (no binding can be written there), they take it from their link
            if skin is not None and p.HasAPI(UsdPhysics.RigidBodyAPI) and "_hand_" in p.GetName():
                UsdShade.MaterialBindingAPI.Apply(p).Bind(skin, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
                n_skin += 1
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                if "PhysxContactReportAPI" not in p.GetAppliedSchemas():
                    p.AddAppliedSchema("PhysxContactReportAPI")
                p.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
                # the cfg's rigid-body properties reach only the chassis too (measured 12-18: disableGravity on AGV_link only, the arms
                # sagged under the vendor gains): every link gets them (sim/cfg.py: gravity off, as Unitree's own G1-D sim)
                if "PhysxRigidBodyAPI" not in p.GetAppliedSchemas():
                    p.AddAppliedSchema("PhysxRigidBodyAPI")
                p.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(not S.ROBOT_GRAVITY)
                p.CreateAttribute("physxRigidBody:retainAccelerations", Sdf.ValueTypeNames.Bool).Set(True)
                p.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(1.0)
                n += 1
                if "Wheel" in p.GetName() or "Caster" in p.GetName():
                    for c in Usd.PrimRange(p):
                        if c.HasAPI(UsdPhysics.CollisionAPI):
                            UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
        # Isaac Lab's PhysX manager switches contact processing off; its own ContactSensor switches it back on.  Without this every
        # contact force reads 0 (measured: bottles standing on the bench and the wheels on the floor read 0.0 N).
        import carb
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        return n

    # ------------------------------------------------------------------------------------------------------------ set-up
    def __init__(self, sim, robot, *, stations, objects=None, station=None, floor_z=0.0, on_step=None, max_primitives=None, log=None):
        import torch
        from isaaclab_physx.physics import PhysxManager

        self._torch, self.sim, self.robot = torch, sim, robot
        self.stations = {k: dict(v) for k, v in stations.items()}
        self.objects = dict(objects or {})
        self.floor_z, self.on_step, self.max_primitives = float(floor_z), on_step, max_primitives
        self.log = log or (lambda m: None)
        self.K = KM.Kin()
        self.names, self.bodies = list(robot.joint_names), list(robot.body_names)
        self.J = {n: i for i, n in enumerate(self.names)}
        self.B = {n: i for i, n in enumerate(self.bodies)}
        lim = _np(robot.data.joint_pos_limits)[0]
        self.lo, self.hi = lim[:, 0].copy(), lim[:, 1].copy()
        self.mass = _np(robot.data.body_mass)[0].reshape(-1).astype(float)
        self.arm = {s: [f"{s}_{x}" for x in S.ARM_JOINT_SUFFIXES] for s in SIDES}
        self.fing = {s: [f"{s}_hand_{x}_joint" for x in S.FINGER_ORDER] for s in SIDES}
        self.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
        self.wheels = ["Left_Wheel_Joint", "Right_Wheel_Joint"]
        self.wheel_sign = {"Left_Wheel_Joint": -1.0, "Right_Wheel_Joint": 1.0}       # URDF axes: forward roll = + rotation about y
        self.wheel_ids = [self.J[n] for n in self.wheels]
        self.wheel_links = [b for b in self.bodies if "Wheel_Link" in b]
        self.palm = {s: f"{s}_hand_palm_link" for s in SIDES}
        self.M = {s: np.array(S.PALM_IN_HAND[s]) for s in SIDES}
        self.grasp_local = np.array([S.GRASP_X_M, 0.0, 0.0])
        self.tgt = _np(robot.data.joint_pos)[0].astype(np.float64).copy()
        self.wheel_v = np.zeros(2)
        self.step_count, self.n_primitives, self.finished = 0, 0, False
        self.go_straight, self.folded = False, None    # path='straight' of the running action; what the last base did with the arms first (around.py)
        self.shape = {s: "custom" for s in SIDES}      # the last hand shape commanded; "custom" before any and after fingers
        self._root0 = _np(robot.data.root_link_pose_w)[0].astype(np.float64).copy()
        self.station = station                 # the station whose line the robot stands at now (None: unknown)
        # ---- contact views (raw PhysX tensor API: Isaac Lab's ContactSensor wants its bodies under one parent prim, the links are nested)
        from pxr import Usd, UsdPhysics

        stage = sim.stage if hasattr(sim, "stage") else None
        if stage is None:
            import omni.usd
            stage = omni.usd.get_context().get_stage()
        root_path = robot.cfg.prim_path
        self.link_path = {}
        for p in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                self.link_path[p.GetName()] = p.GetPath().pathString
        self.sense_links = {s: [f"{s}_elbow_link", f"{s}_wrist_roll_link", f"{s}_wrist_pitch_link", f"{s}_wrist_yaw_link", f"{s}_hand_palm_link"]
                            + [f"{s}_hand_{x}_link" for x in S.FINGER_ORDER] for s in SIDES}
        self.finger_links = {s: {f: [f"{s}_hand_{x}_link" for x in js] for f, js in S.FINGERS.items()} for s in SIDES}
        self.sensed = self.sense_links["left"] + self.sense_links["right"]
        self.si = {n: i for i, n in enumerate(self.sensed)}
        self.obj_names = list(self.objects)
        view = PhysxManager.get_physics_sim_view()
        self.grip = True
        paths = [self.link_path[n] for n in self.sensed]
        self.dt = S.DT
        if self.obj_names:
            self.cv_hand = view.create_rigid_contact_view(paths, filter_patterns=[[self.objects[o] for o in self.obj_names] for _ in paths],
                                                          max_contact_data_count=0)
            self.cv_obj = view.create_rigid_contact_view([self.objects[o] for o in self.obj_names])
        else:
            self.cv_hand, self.cv_obj = view.create_rigid_contact_view(paths), None
        # the view lists its bodies in its own order: map our link / object lists onto it by prim path
        sp = [str(x) for x in self.cv_hand.sensor_paths]
        self._perm = [sp.index(self.link_path[n]) for n in self.sensed]
        self._operm = None
        if self.cv_obj is not None:
            op = [str(x) for x in self.cv_obj.sensor_paths]
            self._operm = [op.index(self.objects[o]) for o in self.obj_names]
            fp = list(self.cv_hand.filter_paths)
            fp = [str(x) for x in (fp[self._perm[0]] if fp and not isinstance(fp[0], str) else fp)]
            self._fperm = [fp.index(self.objects[o]) for o in self.obj_names]
        self.contact_order = {"sensor_paths_as_given": sp == paths}
        # ---- every other link of the body: chassis, wheels, column, torso, head, shoulders, upper arms.  Their net contact
        # force is read every physics step too; the whole-body contact rule (_contact_hit) stops a motion on them as on the arms.
        self.body_links = [b for b in self.bodies if b in self.link_path and b not in self.sensed]
        self.cv_body = view.create_rigid_contact_view([self.link_path[b] for b in self.body_links])
        bp_ = [str(x) for x in self.cv_body.sensor_paths]
        self._bperm = [bp_.index(self.link_path[b]) for b in self.body_links]
        self.f_body = np.zeros((len(self.body_links), 3))
        self.wc = WorldContact(root_path, S.DT, S.HANDS_COLLIDE)             # who touches whom, by name (PhysX contact report), read when a force is over the level
        self.name_of_path = None                            # a scene's own naming of a prim path (host2 gives the scene keys); else short_name
        # the named objects' poses and masses (for the load a hand holds: balance and WOULD_TIP count it)
        self.rv_obj, self.obj_mass, self._rperm, self.obj_com_local = None, {}, None, None
        if self.obj_names:
            self.rv_obj = view.create_rigid_body_view([self.objects[o] for o in self.obj_names])
            rp = [str(x) for x in self.rv_obj.prim_paths]
            self._rperm = [rp.index(self.objects[o]) for o in self.obj_names]
            m = _np(self.rv_obj.get_masses()).reshape(-1).astype(float)[self._rperm]
            self.obj_com_local = _np(self.rv_obj.get_coms()).reshape(-1, 7).astype(float)[self._rperm][:, :3]
            self.obj_mass = {o: float(m[k]) for k, o in enumerate(self.obj_names)}
        self.speed_cap = None                           # the running move's speed_m_s: caps the grasp point's top speed (m/s)
        self.push_level = {}                            # the running motion's push_n: {side of the acting arm: its contact level (N)}
        self.base_mode = S.BASE_MODE
        self._push = BH.BaseHold(S.BASE_PUSH["mass_kg"], S.BASE_PUSH["inertia_kgm2"], {k: S.BASE_PUSH[k] for k in ("push_n", "turn_nm")}, S.DT) if BH.on() else None      # how hard the driving base may push
        self._rg = RG.edges(S.STAND["rim"]) if RG.on() else None      # HOST2_ROBOT_GIVES: the outline of its wheels
        self._hold, self._cmd = None, [0.0, 0.0]        # carried base: the held pose (x, y, yaw) and the commanded forward speed / yaw rate
        self._base_z = self.floor_z + S.FLOOR_BELOW_ORIGIN_M + S.BASE_HOVER_M
        n_s, n_o = len(self.sensed), len(self.obj_names)
        self.f_net = np.zeros((n_s, 3))                 # contact force on each sensed link (all contacts), mean of the last few steps
        self.f_mat = np.zeros((n_s, n_o, 3))            # ... from each named object
        self.f_obj = np.zeros((n_o, 3))                 # contact force on each named object (all contacts)
        self._hist = []
        self.f_raw = (self.f_net.copy(), self.f_mat.copy(), self.f_obj.copy())
        self.brake(True)
        self._read()

    def reset(self, root_pose=None, joint_q=None, station=None):
        """Episode reset (the scene's business, not a primitive): the robot back to a root pose (x, y, z, qx, qy, qz, qw; default the
        articulation's own) and joint angles (default the tucked pose), at rest, brake on."""
        t, r = self._torch, self.robot
        if root_pose is None:
            root_pose = self._root0                         # where the robot stood when the session was made
        q = _np(r.data.default_joint_pos)[0].astype(np.float64).copy()
        for n, v in (joint_q or {}).items():
            q[self.J[n]] = v
        root_pose = np.asarray(root_pose, dtype=np.float64).copy()
        if self.carried:                                    # the carried base hovers (vendor: _apply_base), level, at the pose given
            root_pose[2] = self._base_z
            yaw0 = math.atan2(2 * (root_pose[6] * root_pose[5] + root_pose[3] * root_pose[4]), 1 - 2 * (root_pose[4] ** 2 + root_pose[5] ** 2))
            root_pose[3:7] = [0.0, 0.0, math.sin(yaw0 / 2), math.cos(yaw0 / 2)]
            self._hold, self._cmd = [float(root_pose[0]), float(root_pose[1]), yaw0], [0.0, 0.0]
        r.write_root_pose_to_sim_index(root_pose=t.tensor(root_pose, dtype=t.float32).unsqueeze(0))
        r.write_root_velocity_to_sim_index(root_velocity=t.zeros(1, 6))
        r.write_joint_state_to_sim_index(position=t.tensor(q, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(self.names)))
        self.tgt = q.copy()
        self.finished, self.n_primitives, self.station = False, 0, station
        self.shape = {s: "custom" for s in SIDES}
        self._hist = []
        self.brake(True)
        for i in self.wheel_ids:
            self.tgt[i] = q[i]
        self._step(2)

    # ------------------------------------------------------------------------------------------------------------ low level
    def brake(self, on: bool):
        """Position hold of the two drive wheels at their present angles (on) / plain speed drive (off)."""
        r = self.robot
        q = _np(r.data.joint_pos)[0]
        if not self.carried:                            # carried: the wheels roll freely and do not touch the floor (vendor)
            r.write_joint_stiffness_to_sim_index(stiffness=S.WHEEL_BRAKE_STIFFNESS if on else 0.0, joint_ids=self.wheel_ids)
        for i in self.wheel_ids:
            self.tgt[i] = float(q[i])
        self.wheel_v[:] = 0.0
        self.braked = bool(on)

    def floor_grip(self, on: bool) -> None:
        """The friction of the wheels' and casters' own physics material: as built (on) / 0 (off, while the base glides).  Written on
        the material's USD attributes, which PhysX follows while it runs and which keeps the material's combine mode "min" (the tensor
        API's per-shape materials come back with the combine mode "average": measured, half the friction stayed)."""
        from pxr import UsdPhysics

        stage = self.sim.stage if hasattr(self.sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
        api = UsdPhysics.MaterialAPI(stage.GetPrimAtPath(self.robot.cfg.prim_path.rstrip("/") + "_wheel_material"))
        v = S.WHEEL_FRICTION if on else 0.0
        api.GetStaticFrictionAttr().Set(v)
        api.GetDynamicFrictionAttr().Set(v)
        self.grip = bool(on)

    def _step(self, n=1):
        t, r = self._torch, self.robot
        for _ in range(n):
            if self.carried:
                self._carry_write()
            r.set_joint_position_target_index(target=t.tensor(self.tgt, dtype=t.float32).unsqueeze(0))
            r.set_joint_velocity_target_index(target=t.tensor(self.wheel_v, dtype=t.float32).unsqueeze(0), joint_ids=self.wheel_ids)
            ff = getattr(self, "tau_ff", None)              # feed-forward joint efforts (the held push of a press); None = none
            if ff is not None or getattr(self, "_ff_on", False):
                r.set_joint_effort_target_index(target=t.tensor(np.zeros(len(self.tgt)) if ff is None else ff, dtype=t.float32).unsqueeze(0))
                self._ff_on = ff is not None                # one more write after the push ends puts the effort targets back to zero
            r.write_data_to_sim()
            self.sim.step(render=False)
            r.update(self.dt)
            self.step_count += 1
            if self.on_step is not None:
                self.on_step()
            fn = _np(self.cv_hand.get_net_contact_forces(self.dt)).reshape(len(self.sensed), 3).astype(float)[self._perm]
            if self.obj_names:
                fm = _np(self.cv_hand.get_contact_force_matrix(self.dt)).reshape(len(self.sensed), len(self.obj_names), 3).astype(float)[self._perm][:, self._fperm]
                fo = _np(self.cv_obj.get_net_contact_forces(self.dt)).reshape(len(self.obj_names), 3).astype(float)[self._operm]
            else:
                fm, fo = np.zeros((len(self.sensed), 0, 3)), np.zeros((0, 3))
            self._hist.append((fn, fm, fo))
            if len(self._hist) > S.CONTACT_MEAN_STEPS:
                self._hist.pop(0)
            self.f_net = sum(h[0] for h in self._hist) / len(self._hist)
            self.f_mat = sum(h[1] for h in self._hist) / len(self._hist)
            self.f_obj = sum(h[2] for h in self._hist) / len(self._hist)
            self.f_raw = (fn, fm, fo)
            self.f_body = _np(self.cv_body.get_net_contact_forces(self.dt)).reshape(len(self.body_links), 3).astype(float)[self._bperm]
        self._read()

    arm_follow, base_speed = None, None     # (basekeep.py): what sets the arms' targets before each step of a drive, and the drive's own top speeds

    def _step_kept(self, n=1):
        if self.arm_follow is None:
            return self._step(n)
        for _ in range(n):
            self.arm_follow()
            self._step()

    @property
    def carried(self) -> bool:
        return getattr(self, "base_mode", S.BASE_MODE) == "carried"

    def _carry_write(self):
        """The carried base (Unitree's own G1-D sim: _vendor/unitree_sim_isaaclab/action_provider/action_provider_g1d_dds.py
        _apply_base, Apache-2.0), once per physics step: the root link's velocity = the commanded forward speed / yaw rate, plus a pull
        back onto the held pose (x, y, yaw), the hover height and upright.  The held pose integrates the command; while the base moves
        it never leads the true pose by more than BASE_HOLD_LEAD, so an obstacle stops the base without wind-up."""
        t, r = self._torch, self.robot
        pose = _np(r.data.root_link_pose_w)[0].astype(np.float64)
        px, py, z = float(pose[0]), float(pose[1]), float(pose[2])
        x, y, qz, qw = (float(c) for c in pose[3:7])
        yaw = math.atan2(2.0 * (qw * qz + x * y), 1.0 - 2.0 * (y * y + qz * qz))
        if self._hold is None:
            self._hold = [px, py, yaw]
        v, w = self._cmd
        dt = self.dt
        hx, hy, hyaw = self._hold
        hyaw += w * dt
        hx += v * math.cos(hyaw) * dt
        hy += v * math.sin(hyaw) * dt
        if abs(v) > 1e-6 or abs(w) > 1e-6:
            lead_xy, lead_yaw = S.BASE_HOLD_LEAD
            ex, ey = hx - px, hy - py
            d = math.hypot(ex, ey)
            if d > lead_xy:
                hx, hy = px + ex * lead_xy / d, py + ey * lead_xy / d
            eyaw = math.atan2(math.sin(hyaw - yaw), math.cos(hyaw - yaw))
            if abs(eyaw) > lead_yaw:
                hyaw = yaw + math.copysign(lead_yaw, eyaw)
        self._hold = [hx, hy, hyaw]
        roll = math.atan2(2.0 * (qw * x + y * qz), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * y - qz * x))))
        k = 1.0 / (2.0 * dt)
        cy, sy = math.cos(yaw), math.sin(yaw)
        wx_b, wy_b = -k * roll, -k * pitch
        kh = S.BASE_HOLD_GAIN / dt
        e_yaw = math.atan2(math.sin(hyaw - yaw), math.cos(hyaw - yaw))
        want = [v * cy + kh * (hx - px), v * sy + kh * (hy - py), k * (self._base_z - z), cy * wx_b - sy * wy_b, sy * wx_b + cy * wy_b, w + kh * e_yaw]
        if self._push is not None and (abs(v) > 1e-6 or abs(w) > 1e-6):
            want = self._push.write(_np(r.data.root_link_vel_w)[0], want, (v * cy, v * sy, 0.0, 0.0, 0.0, w), {"push_n": kh, "weight_n": k, "tip_nm": k, "turn_nm": kh}).tolist()
        if self._rg is not None:                                # what this writing takes out is what the world put in (_gives_load)
            self._taken = np.asarray(want, float) - _np(r.data.root_link_vel_w)[0].astype(float)
        vel = t.tensor([want], dtype=t.float32)
        r.write_root_link_velocity_to_sim_index(root_velocity=vel)

    # ---- 12-23: HOST2_ROBOT_GIVES=1 (_twohand/robot_gives.py): a standing robot pushes and pulls no harder than it can stand
    _rg, _taken, _own_inertia = None, None, None

    def _gives_load(self):
        """The load the world puts on this standing robot, of the last physics step (robot_gives.load), None while nothing touches it.  The held base's velocity is written before every step: what that takes out,
        times the robot's mass and inertia, is what the world put in, friction too."""
        if self._taken is None or not self.carried or max(float(np.abs(self.f_raw[0]).max(initial=0.0)), float(np.abs(self.f_body).max(initial=0.0))) < RG.TOUCH_N:
            return None
        d = self.robot.data
        if self._own_inertia is None:
            self._own_inertia = _np(d.body_inertia)[0].reshape(-1, 3, 3).astype(float)
        com, I = RG.whole(self.mass, _np(d.body_com_pos_w)[0].astype(float), np.stack([KM.quat_to_mat(q) for q in _np(d.body_com_quat_w)[0].astype(float)]), self._own_inertia)
        F, M = RG.of_writing(self._taken, self.root_p, com, float(self.mass.sum()), I, self.dt)
        c = self.to_action(com)
        return RG.load(self.RA.T @ F, self.RA.T @ M, c, c, RG.G * float(self.mass.sum()), self._rg, S.STAND["floor_n"])

    def _arm_push(self, side):
        """What this arm pushes or pulls with in the last physics step (N), friction too: the force its shoulder passes on (None: not to be read).  The base is free within a step, so the arm's own share of the
        robot's mass is missing from it."""
        try:
            w = _np(self.robot.root_view.get_link_incoming_joint_force()).reshape(-1, len(self.bodies), 6)[0].astype(float)
        except Exception:  # noqa: BLE001
            return None
        own = float(sum(self.mass[i] for n, i in self.B.items() if n.startswith(f"{side}_")))
        return float(np.linalg.norm(w[self.B[f"{side}_shoulder_pitch_link"], :3])) / (1.0 - own / float(self.mass.sum()))

    def _gives_hit(self, q, held):
        """The stop at the robot's own limit, as the contact rule gives its stops: (message, info)."""
        f, g, rest = self.f_raw[0], RG.fields(q), np.linalg.norm(self.f_body, axis=1)
        s = max(SIDES, key=lambda x: float(sum(np.linalg.norm(f[self.si[l]]) for l in self.sense_links[x])))
        body = len(rest) > 0 and float(rest.max()) > max(float(np.linalg.norm(self.ext_force(x, held[x], raw=True))) for x in SIDES)
        where = self.body_links[int(np.argmax(rest))].replace("_link", "") if body else self.contact_where(s, held[s])
        par = None if body else self._arm_partner(s, held[s])
        wth = par[1] if par else None
        return RG.words(g, RG.who("body" if body else s, where), wth), dict(contact_by="body" if body else s, contact_on=where, contact_with=wth, contact_at=par[2] if par else None, contact_value=g["n"], contact_force_n=g["n"],
                                           contact_limit=g["n"], contact_unit="N", touching=[] if body else self.touching(s), robot_gives=g)

    def _read(self):
        d = self.robot.data
        self.q = _np(d.joint_pos)[0].astype(np.float64)
        self.qd = _np(d.joint_vel)[0].astype(np.float64)
        self.bp = _np(d.body_link_pose_w)[0].astype(np.float64)
        root = _np(d.root_link_pose_w)[0].astype(np.float64)
        self.root_p, self.root_R = root[:3].copy(), KM.quat_to_mat(root[3:7])
        self.yaw = math.atan2(self.root_R[1, 0], self.root_R[0, 0])
        self.RA = _rz(self.yaw)                                               # action frame in the world
        self.oA = np.array([self.root_p[0], self.root_p[1], self.floor_z])
        self.RAc = self.RA.T @ self.root_R                                    # chassis frame -> action frame (identity when level)
        self.pAc = self.RA.T @ (self.root_p - self.oA)

    def to_action(self, p_w):
        return self.RA.T @ (np.asarray(p_w, float) - self.oA)

    def link_pose(self, name):
        """(R, p) of a link in the action frame, measured."""
        b = self.bp[self.B[name]]
        return self.RA.T @ KM.quat_to_mat(b[3:7]), self.to_action(b[:3])

    def hand_pose(self, side, local=None):
        """Measured (point, palm rotation) in the action frame; the point is the grasp point unless `local` (palm frame) is given."""
        R, p = self.link_pose(self.palm[side])
        return p + R @ (self.grasp_local if local is None else local), R

    def qdict(self, q=None):
        q = self.q if q is None else q
        return {n: float(q[i]) for n, i in self.J.items()}

    # ---- fingers
    def _pad(self, side, finger, table=S.PAD_POINTS):
        link, loc = table[finger]
        R, p = self.link_pose(f"{side}_hand_{link}_link")
        loc = np.array(loc) * np.array([1.0, 1.0 if side == "left" else -1.0, 1.0])
        return p + R @ loc

    def _faced(self, side):
        """(pad table, the finger(s) the thumb faces) of the hand's shape now.  A shape of the caller's own (fingers): the finger whose pad
        is nearest the thumb's (a finger held straight out counted too, and a thumb-and-index grip read 68 mm open)."""
        shape = self.shape.get(side)
        table, faced = S.SHAPE_PADS.get(shape, S.PAD_POINTS), S.OPPOSING.get(shape, ("index", "middle"))
        if shape == "custom":
            t = self._pad(side, "thumb")
            d = {f: float(np.linalg.norm(self._pad(side, f) - t)) for f in faced}
            faced = tuple(f for f in faced if d[f] <= min(d.values()) + S.OPPOSED_PAD_M)
        return table, faced

    def opening(self, side) -> float:
        table, opp = self._faced(side)
        return float(np.linalg.norm(self._pad(side, "thumb", table) - sum(self._pad(side, f, table) for f in opp) / len(opp)))

    def turn_centre(self, side, held=None) -> np.ndarray:
        """The point a turn without a centre goes through (action frame): the grip point; when the hand grips a cap, the cap's own middle (12-22: the live middle of the pads lay 14 .. 57 mm
        beside the axis of a 58 mm cap in "power": every stroke swept a standing bottle that much sideways)."""
        held = held or self.gripped(side)
        return self.to_action(self.obj_com(held)) if str(held or "").endswith("_cap") and held in self.obj_names else self.grip_centre(side)

    def grip_centre(self, side) -> np.ndarray:
        """Where this hand holds (action frame), from the live finger poses (12-21 body2): for a shape whose thumb opposes the fingers
        (spec.GRIP_AT_PADS_SHAPES) the point midway between the thumb pad and the pad of the opposing finger that touches something
        (both touching or neither: the midpoint of the index and middle pads; PAD_POINTS on the links' inner faces; a shape whose thumb
        faces one finger alone, spec.OPPOSING: that finger's pad).  Any other shape
        (open, point, hook: the thumb does not oppose the fingers) has no pad grip: the palm grasp point (hand_pose)."""
        if self.shape.get(side) not in S.GRIP_AT_PADS_SHAPES:
            return self.hand_pose(side)[0]
        at = S.GRIP_AT.get(self.shape.get(side))
        if at is not None:                                  # a fixed point of the hand (spec.GRIP_AT)
            p, R = self.hand_pose(side, np.zeros(3))
            return p + R @ self.M[side].T @ (np.array(at) * np.array([1.0, 1.0 if side == "left" else -1.0, 1.0]))
        ff = self.finger_force(side)
        table, faced = self._faced(side)
        on = [f for f in ("index", "middle") if ff[f] > S.FINGER_CONTACT_N and (f in faced or self.shape.get(side) == "custom")]
        opp = self._pad(side, on[0], table) if len(on) == 1 else sum(self._pad(side, f, table) for f in faced) / len(faced)
        return 0.5 * (self._pad(side, "thumb", table) + opp)

    def finger_force(self, side) -> dict:
        return {f: float(np.linalg.norm(sum(self.f_net[self.si[l]] for l in ls))) for f, ls in self.finger_links[side].items()}

    CONTACT_MEMO = True                # False: holding / gripped worked out at every question (as before 12-19; timing comparison)

    def _contact_memo(self, kind, side, fn):
        """holding / gripped of a hand, worked out once per contact reading (an earlier check; as the H2 Plus session, which keeps both per
        physics tick): the answer depends only on the contact arrays of the last reading (new array objects at every reading, never
        written in place) and the list of named objects, and the lab's cap rule asks it once per cap of the scene before every
        physics step (measured: 94 gripped questions per physics step, 0.8 ms each)."""
        if not self.CONTACT_MEMO:
            return fn(side)
        c = self.__dict__.get("_cmemo")
        if c is None or c[0] is not self.f_mat or c[1] is not self.f_obj or c[2] is not self.obj_names:
            c = self._cmemo = (self.f_mat, self.f_obj, self.obj_names, {})
        k = (kind, side)
        if k not in c[3]:
            c[3][k] = fn(side)
        return c[3][k]

    def press_angle(self, side) -> dict:
        """HOST2_PRESS_ANGLE=1: how far thumb and fingers press from straight against each other on the thing this hand grips (press.py); {} otherwise."""
        o = self.gripped(side) if PRESS.on() else None
        if o is None:
            return {}
        ks = self._parts(o)
        return PRESS.outcome(self.shape.get(side), {f: sum(self.f_mat[self.si[l], k] for l in ls for k in ks) for f, ls in self.finger_links[side].items()}, S.HOLD_FINGER_N)

    def _parts(self, name) -> list:
        """the rows of a named object in the contact table: itself and the cap that rides on it (its own rigid body, a named object of
        its own in the lab room).  What the two press on each other is inside the thing a hand holds: summed over both it cancels.  A cap lying
        elsewhere adds only its own weight (< 0.1 N)."""
        return [self.obj_names.index(n) for n in (name, f"{name}_cap", *self.fitted(name)) if n in self.obj_names]

    def _finger_on(self, side, name) -> dict:
        """N by which each finger of the hand presses on a named object.  12-22 picks: a container that nothing but this hand carries and that a finger
        presses on is one thing with its own cap (thumb on the cap, two fingers behind the shoulder: the bottle in the air was "not held").  While it
        stands somewhere or the other hand holds it, container and cap stay two things: a hand on the cap grips the cap."""
        ks = self._parts(name)
        on = lambda s, k: {f: float(np.linalg.norm(sum(self.f_mat[self.si[l], k] for l in ls))) for f, ls in self.finger_links[s].items()}
        own = on(side, ks[0])
        if len(ks) < 2 or max(own.values()) < S.HOLD_FINGER_N or max(on(OTHER[side], ks[0]).values()) >= S.HOLD_FINGER_N \
                or float(np.linalg.norm(self._outside(name, self.f_mat, self.f_obj))) >= S.HOLD_SUPPORT_N:
            return own
        cap = on(side, ks[1])
        return {f: own[f] + cap[f] for f in own}

    def _outside(self, name, f_mat, f_obj) -> np.ndarray:
        """The force on a named object (with its own cap) from anything that is not one of the sensed links (world frame, N)."""
        return sum((f_obj[k] + f_mat[:, k].sum(0) for k in self._parts(name)), np.zeros(3))        # a thing without a body of its own: no force, not the number 0

    def lifted_share(self, name) -> float:
        """12-23: the share of a named object's weight (with its own cap and what is fitted on it) that nothing but this robot carries: 1 in the air, also when it leans on something, 0 where
        it stands.  From the vertical part of the outside force alone; below 0: pressed down.  The masses as they are now: the hood's clamp makes what it holds a thousand times heavier
        (an NMR tube 2.3 kg), and obj_mass is from the step's begin."""
        m = self.obj_mass if self.rv_obj is None else dict(zip(self.obj_names, _np(self.rv_obj.get_masses()).reshape(-1).astype(float)[self._rperm]))
        w = 9.81 * sum(m.get(self.obj_names[k], 0.0) for k in self._parts(name))
        return 1.0 - float(self._outside(name, self.f_mat, self.f_obj)[2]) / w if w > 0.0 else 0.0

    def holding(self, side):
        """The named object held between the thumb and one more finger of this hand, with nothing else carrying it; else None."""
        return self._contact_memo("holding", side, self._holding_now)

    def gripped(self, side):
        """The named object the thumb and one more finger of this hand press on (it may still stand on something); else None."""
        return self._contact_memo("gripped", side, self._gripped_now)

    def _on_vessel(self, side, name) -> tuple:
        """HOST2_GLASS_SCREWED=1: (the vessel the named piece is screwed on now, it hangs), (None, False) when it is on none.  Hangs: no seat
        has the vessel, the other hand does not hold it, nothing else touches it: only this hand carries it."""
        v = next((o for o in self.obj_names if name in self.screwed(o)), None)
        if v is None:
            return None, False
        k = self.obj_names.index(v)
        other = max(float(np.linalg.norm(sum(self.f_mat[self.si[l], k] for l in ls))) for ls in self.finger_links[OTHER[side]].values())
        return v, not self.seated(v) and other < S.HOLD_FINGER_N and float(np.linalg.norm(self._outside(v, self.f_mat, self.f_obj))) < S.HOLD_SUPPORT_N

    def _holding_now(self, side):
        for o in self.obj_names:
            ff = self._finger_on(side, o)
            if ff["thumb"] < S.HOLD_FINGER_N or max(ff["index"], ff["middle"]) < S.HOLD_FINGER_N:
                continue
            other = self._outside(o, self.f_mat, self.f_obj)          # all contacts on the object (its own cap is part of it) minus those of the sensed links
            if float(np.linalg.norm(other)) < S.HOLD_SUPPORT_N:
                v, hangs = self._on_vessel(side, o)
                if v is None or hangs:
                    return v or o                        # a piece screwed on a vessel that hangs on it: the hand carries the vessel
        return None

    def _gripped_now(self, side):
        best, name, on = 0.0, None, {}
        for o in self.obj_names:
            ff = self._finger_on(side, o)
            g = min(ff["thumb"], max(ff["index"], ff["middle"]))
            on[o] = g
            if g >= S.HOLD_FINGER_N and g > best:
                best, name = g, o
        # a hand from above that presses on a container and harder on its cap grips the container (it was told it held the cap, and the
        # container it carried then counted as the world: the contact rule stopped every carry of a bottle taken from above)
        if name is not None and name.endswith("_cap") and on.get(name[:-4], 0.0) >= S.HOLD_FINGER_N:
            name = name[:-4]
        name = OTH.cap_of(self, side, on, S.HOLD_FINGER_N) or name       # HOST2_CAP_OTHER_HAND=1: thumb and finger on the cap of a vessel the other hand has: this hand grips the cap; 0: None
        if name is not None:                           # the same for glass fitted on a vessel (a walk took the reflux tube along and left its flask)
            name = next((o for o, g in on.items() if g >= S.HOLD_FINGER_N and name in self.fitted(o)), name)
            v, hangs = self._on_vessel(side, name)       # 12-23: screwed on, it comes off a vessel that stands or that the other hand holds, and to a hand on the piece alone
            if v is not None and (hangs or max(self._finger_on(side, v).values()) >= S.HOLD_FINGER_N):
                name = v
        return name

    def touching(self, side) -> list:
        """Named objects any sensed link of this arm touches."""
        ids = [self.si[l] for l in self.sense_links[side]]
        return [o for k, o in enumerate(self.obj_names) if float(np.linalg.norm(self.f_mat[ids, k].sum(0))) > S.HOLD_FINGER_N]

    def ext_force(self, side, held=None, raw=False) -> np.ndarray:
        """External contact force on this arm from elbow to fingertips (action frame, N), the grip on the held object left out and what
        presses on the held object from elsewhere put in.  raw: the last physics step's reading instead of the mean of the last few."""
        f_net, f_mat, f_obj = self.f_raw if raw else (self.f_net, self.f_mat, self.f_obj)
        ids = [self.si[l] for l in self.sense_links[side]]
        f = f_net[ids].sum(0)
        if held is not None and held in self.obj_names:
            f = f - sum(f_mat[ids, k].sum(0) for k in self._parts(held)) + self._outside(held, f_mat, f_obj)
            if held.endswith("_cap") and held[:-4] in self.obj_names:  # the container under a gripped cap is not met by the hand that grips
                own = f_mat[ids, self.obj_names.index(held[:-4])].sum(0)       # the cap (a vial lifted by its cap, index on its shoulder: 17 N, the lift ended)
                if own.any() and (self.cap_on_thread is None or self.cap_on_thread(held)):       # HOST2_OWN_BOTTLE=1: only while the cap is on its thread
                    f = f - own
        if held is not None and f"{held}_cap" not in self.obj_names:   # 12-20 handfeas: a part riding on the held object is part of what is held
            links = set(self.sense_links[side])                        # (a cap that is a named object of its own is in the table: above)
            for e in self.wc.pairs():
                if e["link"] in links and rides_on(e["other"], held):
                    f = f - e["force"]
        return self.RA.T @ f

    # ---- what the hands carry
    def obj_com(self, name) -> np.ndarray:
        """World position of a named object's centre of mass, measured."""
        k = self.obj_names.index(name)
        tr = _np(self.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[self._rperm][k]
        return tr[:3] + KM.quat_to_mat(tr[3:7]) @ self.obj_com_local[k]

    def held_loads(self) -> list:
        """[(object, kg, side)] for what the hands hold with nothing else carrying it (an object in both hands is listed once)."""
        out, seen = [], set()
        for s in SIDES:
            o = self.holding(s)
            if o and o not in seen:
                seen.add(o)
                out.append((o, self.obj_mass.get(o, 0.0), s))
        return out

    def contact_where(self, side, held=None) -> str:
        """Which part carries the largest outside contact force of this arm: a link's name (side prefix dropped), or 'held <object>'
        when what presses on the held object from elsewhere is larger."""
        ids = [self.si[l] for l in self.sense_links[side]]
        f = self.f_net[ids].copy()
        best_obj = 0.0
        if held is not None and held in self.obj_names:
            f = f - sum(self.f_mat[ids, k] for k in self._parts(held))
            best_obj = float(np.linalg.norm(self._outside(held, self.f_mat, self.f_obj)))
        n = np.linalg.norm(f, axis=1)
        i = int(np.argmax(n))
        if best_obj > float(n[i]):
            return f"held {held}"
        return self.sense_links[side][i].replace(f"{side}_", "").replace("_link", "")

    # ---- the whole-body contact rule
    def _name(self, path) -> str:
        if self.wc.hands and path.startswith(self.wc.root + "/") and own_part(path):       # 12-22: the other hand or forearm; the scene's own name for it is the whole robot's
            return own_part(path)
        if self.name_of_path is not None:
            try:
                n_ = self.name_of_path(path)
                if n_:
                    return str(n_)
            except Exception:  # noqa: BLE001
                pass
        return short_name(path, {p: o for o, p in self.objects.items()})

    def _world_pairs(self, held=()):
        """This physics step's contacts of the robot's links with the world (PhysX contact report): the pairs with something that is
        not the robot and not an object a hand grips (held: names).  A driven (not carried) base stands on its wheels: their own
        contacts are then its support and are left out."""
        hp = {self.objects[o] for h in held for o in (h, *self.screwed(h)) if o in self.objects}    # what is screwed on it is part of it
        out = []
        for e in self.wc.pairs():
            if e["other"] in hp or any(e["other"].startswith(p + "/") for p in hp) or any(rides_on(e["other"], h) for h in held):
                continue
            if not self.carried and ("Wheel" in e["link"] or "Caster" in e["link"]):
                continue
            out.append(e)
        return out

    def _contact_start(self, held):
        """What the whole-body contact rule compares against: every body link's net contact force and its force from the world, now."""
        return {"net": self.f_body.copy(), "world": WorldContact.by_link(self._world_pairs([h for h in held.values() if h])), "peak": 0.0, "felt": TF.start(self)}

    def _contact_hit(self, c0, held):
        """The whole-body contact rule for the links outside the arms' own rule (chassis, wheels, column, torso, head, shoulders,
        upper arms): None, or the link whose contact force from the world is, in this physics step, more than CONTACT_STOP_N away from
        what it was when the motion began and larger than it was - with what it touches and where."""
        grow = np.linalg.norm(self.f_body - c0["net"], axis=1)
        c0["peak"] = max(c0["peak"], float(grow.max()) if len(grow) else 0.0)
        if not len(grow) or float(grow.max()) <= S.CONTACT_STOP_N:
            return None
        pairs = self._world_pairs([h for h in held.values() if h])
        now = WorldContact.by_link(pairs)
        best = None
        for link, f in now.items():
            if link not in self.body_links:
                continue
            f0 = c0["world"].get(link, np.zeros(3))
            g = float(np.linalg.norm(f - f0))
            if AW.on() and float(np.linalg.norm(f0)) > S.CONTACT_STOP_N:          # (its mean, as in _contact_check)
                h = c0.setdefault("pressed_hist", {}).setdefault(link, [f0] * S.PRESSED_MEAN_STEPS)
                h.append(f)
                del h[0]
                f = np.mean(h, axis=0)
            if float(np.linalg.norm(f0)) > S.CONTACT_STOP_N:          # 12-21 body2: a link already pressed when the motion began (pinned):
                g = float(np.linalg.norm(f)) - float(np.linalg.norm(f0))  # only a rise of the force's size counts, so a retreat can run
            if g > S.CONTACT_STOP_N and float(np.linalg.norm(f)) > float(np.linalg.norm(f0)) and (best is None or g > best[2]):
                best = (link, float(np.linalg.norm(f)), g)
        if best is None:
            return None
        e = next(x for x in pairs if x["link"] == best[0])           # the strongest pair of that link (pairs are sorted)
        return {"link": best[0], "force_n": best[1], "grow_n": best[2], "with": self._name(e["other"]),
                "at": None if e["at"] is None else [round(float(v), 3) for v in self.to_action(e["at"])]}

    def _arm_partner(self, side, held=None):
        """(link, object, point) of the strongest contact of this arm (elbow to fingertips) with the world in this physics step."""
        for e in self._world_pairs([held] if held else []):
            if e["link"] in self.sense_links[side]:
                return (e["link"].replace(f"{side}_", "").replace("_link", ""), self._name(e["other"]),
                        None if e["at"] is None else [round(float(v), 3) for v in self.to_action(e["at"])])
        return None

    BOTTLE_M, BOTTLE_DEG = 0.003, 3.0     # from there on the lab's own words are "was moved 3 mm" and no longer "stands upright"

    def _own_bottle(self, c0, held):
        """HOST2_OWN_BOTTLE=1: the open bottle whose loose cap a hand carries begins to go: None, or (message, info) as the contact rule gives them.  A standing 500 mL bottle
        tips from 2 N at its mouth, far under the 14 N of the contact rule: the exam's own move of Parr k 48 pushed it over with 4.5 N and was told "reached".  So here the touch counts by
        what it does: 3 mm or 3 deg since the motion began (or since the cap left the thread), with this arm or the cap in its hand touching something.  Not while the cap is on its
        thread, not when the other hand has the bottle, not for one that lies already."""
        for s in SIDES:
            cap = str(held.get(s) or "")
            n = cap[:-4]
            if self.cap_on_thread is None or not cap.endswith("_cap") or n not in self.obj_names or cap not in self.obj_names or self.gripped(OTHER[s]) == n:
                continue
            f_net, f_mat, f_obj = self.f_raw
            ids, k, kc = [self.si[l] for l in self.sense_links[s]], self.obj_names.index(n), self.obj_names.index(cap)
            on = np.linalg.norm(f_mat[ids, k], axis=1)
            by_cap = float(np.linalg.norm(f_obj[kc] + f_mat[:, kc].sum(0)))
            b = c0.setdefault("bottle", {}).get(s)
            if b is not None and b["touch"] is None and max(float(on.max()), by_cap) < S.HOLD_FINGER_N:
                continue
            t = _np(self.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[self._rperm][k]
            up = KM.quat_to_mat(t[3:7])[:, 2]
            if b is None or self.cap_on_thread(cap):
                c0["bottle"][s] = {"p": t[:3], "up": up, "touch": None}
                continue
            if float(on.max()) >= S.HOLD_FINGER_N or by_cap >= S.HOLD_FINGER_N:
                i, last = int(on.argmax()), b["touch"]
                l = self.sense_links[s][i]
                if float(on[i]) >= S.HOLD_FINGER_N:
                    e = next((e for e in self.wc.pairs() if e["link"] == l and (e["other"] == self.objects[n] or e["other"].startswith(self.objects[n] + "/"))), None)
                    b["touch"] = {"on": l.replace(f"{s}_", "").replace("_link", ""), "n": float(on[i]), "at": None if e is None or e["at"] is None else [round(float(v), 3) for v in self.to_action(e["at"])]}
                elif last is None or last["on"].startswith("held "):
                    b["touch"] = {"on": f"held {cap}", "n": by_cap, "at": None}
            way = float(np.linalg.norm((t[:3] - b["p"])[:2]))
            tilt = [math.degrees(math.acos(max(-1.0, min(1.0, float(u[2]))))) for u in (b["up"], up)]
            if b["touch"] is None or tilt[0] > 45.0 or way < self.BOTTLE_M and tilt[1] - tilt[0] < self.BOTTLE_DEG:
                continue
            q = b["touch"]
            msg = (f"the {s} arm met {n} (on: {q['on']}): the open bottle of the cap in this hand has gone {1e3 * way:.0f} mm and {max(0.0, tilt[1] - tilt[0]):.0f} deg since the motion began, "
                   f"pressed on with {q['n']:.1f} N")
            return msg, dict(contact_by=s, contact_on=q["on"], contact_with=n, contact_at=q["at"], contact_value=round(1e3 * way, 2), contact_force_n=round(q["n"], 2),
                             contact_limit=1e3 * self.BOTTLE_M, contact_unit="mm", touching=self.touching(s))
        return None

    def _contact_check(self, c0, f0, held, contact_free=()):
        """One physics step of the contact rule for a running motion: the arms (both, whichever hand acts; an arm in contact_free -
        the pressing arm in its stroke - is left to the primitive's own force rule), then every other link.  f0: {side: the arm's outside
        force when the motion began}.  Returns None or (message, info)."""
        over = c0["gives"].tick(self._gives_load()) if c0.get("gives") is not None else None      # HOST2_ROBOT_GIVES: counted in every step, said when nothing else is
        hit = self._own_bottle(c0, held) if self.cap_on_thread is not None else None
        if hit is None and c0.get("felt"):                               # HOST2_THING_FELT: the step's own thing begins to go over, pushed by a hand that does not hold it
            c0["felt"]["skip"] = (*contact_free, *self.push_level)      # an arm that is meant to push goes by its own rule
            hit = TF.look(self, c0["felt"])
        if hit is not None:
            return hit
        for s in SIDES:
            if s in contact_free:
                continue
            level = self.push_level.get(s, S.CONTACT_STOP_N)
            fv = self.ext_force(s, held[s], raw=True)   # this physics step's reading: the first one over the level stops the motion
            if s in self.push_level:                    # a motion that is meant to push: the mean of the last PUSH_MEAN_STEPS readings
                h = c0.setdefault("push_hist", {}).setdefault(s, [f0[s]] * S.PUSH_MEAN_STEPS)
                h.append(fv)
                del h[0]
                fv = np.mean(h, axis=0)
            if AW.on() and s not in self.push_level and float(np.linalg.norm(f0[s])) > S.CONTACT_STOP_N:      # a pressed arm chatters by more than the
                h = c0.setdefault("pressed_hist", {}).setdefault(s, [f0[s]] * S.PRESSED_MEAN_STEPS)        # level from one physics step to the next: the mean
                h.append(fv)                                                                       # of the last few counts, or it could not even leave
                del h[0]
                fv = np.mean(h, axis=0)
            grow = float(np.linalg.norm(fv - f0[s]))    # how much the outside force on the arm has changed since the motion began
            if float(np.linalg.norm(f0[s])) > S.CONTACT_STOP_N:      # 12-21 body2: pressed when the motion began: only a rise of its size counts
                grow = float(np.linalg.norm(fv)) - float(np.linalg.norm(f0[s]))
            c0.setdefault("arm_peak", {s_: 0.0 for s_ in SIDES})
            c0["arm_peak"][s] = max(c0["arm_peak"][s], grow)
            if grow > level and float(np.linalg.norm(fv)) > float(np.linalg.norm(f0[s])):       # a force that only falls (a hand leaving a surface) does not stop
                if over is not None:                    # both limits passed: the robot's own is said (12 of 45 such motions had named the other)
                    return self._gives_hit(over, held)
                where = self.contact_where(s, held[s])
                par = self._arm_partner(s, held[s])
                wth = par[1] if par else None
                n_ = float(np.linalg.norm(fv))
                if c0.get("gives") is not None:         # the arm's own push, not the normal forces of a hand that is wedged
                    n_ = RG.number(n_, self._arm_push(s), level)
                msg = (f"the {s} arm met {wth or 'something'} (largest force on: {where}): the contact force on it is {n_:.1f} N and has "
                       f"changed by {grow:.1f} N since the motion began (level {level:g} N)")
                return msg, dict(contact_by=s, contact_on=where, contact_with=wth, contact_at=par[2] if par else None, contact_value=round(grow, 2),
                                 contact_force_n=round(n_, 2), contact_limit=level, contact_unit="N", touching=self.touching(s))
        hit = self._contact_hit(c0, held)
        if hit is not None:
            link = hit["link"].replace("_link", "")
            msg = (f"{link} met {hit['with']}" + (f" at {hit['at']}" if hit["at"] else "") + f": the contact force on this link is {hit['force_n']:.1f} N and has "
                   f"changed by {hit['grow_n']:.1f} N since the motion began (level {S.CONTACT_STOP_N:g} N; every link of the body is watched)")
            return msg, dict(contact_by="body", contact_on=link, contact_with=hit["with"], contact_at=hit["at"], contact_value=round(hit["grow_n"], 2),
                             contact_force_n=round(hit["force_n"], 2), contact_limit=S.CONTACT_STOP_N, contact_unit="N", touching=[])
        return self._gives_hit(over, held) if over is not None else None

    # ---- balance
    def balance(self):
        """(margin of the measured centre of mass inside the wheels' support polygon in m, chassis tilt in deg)."""
        s, m = (_np(self.robot.data.body_com_pos_w)[0].astype(float) * self.mass[:, None]).sum(0), float(self.mass.sum())
        for o, kg, _ in self.held_loads():                  # what the hands hold is carried by the robot
            s, m = s + kg * self.obj_com(o), m + kg
        com = s / m
        pts = [self.bp[self.B[w]][:2] for w in self.wheel_links]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, self.root_R[2, 2]))))
        return support_margin(pts, com[:2]), tilt

    def model_margin(self, q: dict, loads=True) -> float:
        """Balance margin the URDF model gives for joint angles q, on the wheels as they stand now.  loads: what the hands hold now
        is added at the place it has in the hand (its measured position in the palm frame, carried to the palm's pose at q)."""
        T, _ = self.K.fk(q)
        extra = []
        for o, kg, s in (self.held_loads() if loads else []):
            b = self.bp[self.B[self.palm[s]]]
            rel = KM.quat_to_mat(b[3:7]).T @ (self.obj_com(o) - b[:3])
            Rm, pm = T[self.palm[s]]
            extra.append((kg, pm + Rm @ rel))
        com, _ = self.K.com(T, extra)
        pts = [(self.root_R.T @ (self.bp[self.B[w]][:3] - self.root_p))[:2] for w in self.wheel_links]
        return support_margin(pts, com[:2])

    def arms_out(self):
        """(how far the worst checked arm point is outside the chassis outline in m, its name), measured."""
        worst, name = -1e9, ""
        for s in SIDES:
            pts = {x: self.link_pose(f"{s}_{x}")[1] for x in ("elbow_link", "wrist_roll_link", "wrist_yaw_link", "hand_palm_link")}
            pts.update({f + "_tip": self._pad(s, f, S.TIP_POINTS) for f in ("thumb", "index", "middle")})
            for k, p in pts.items():
                d = max(abs(p[0]) - S.CHASSIS_HALF_LENGTH_M, abs(p[1]) - S.CHASSIS_HALF_WIDTH_M)
                if d > worst:
                    worst, name = float(d), f"{s} {k.replace('_link', '')}"
        return worst, name

    def arms_clear(self) -> bool:
        return self.arms_out()[0] <= S.ARMS_CLEAR_MARGIN_M

    def _clear_model(self, q: dict, side) -> float:
        """How far the worst checked point of one arm is outside the chassis outline at joint angles q (m; <= the margin = clear)."""
        T, _ = self.K.fk(q)
        pts = [T[f"{side}_{x}"][1] for x in ("elbow_link", "wrist_roll_link", "wrist_yaw_link", "hand_palm_link")]
        for f in ("thumb", "index", "middle"):
            link, loc = S.TIP_POINTS[f]
            R, p = T[f"{side}_hand_{link}_link"]
            pts.append(p + R @ (np.array(loc) * np.array([1.0, 1.0 if side == "left" else -1.0, 1.0])))
        return max(max(abs(p[0]) - S.CHASSIS_HALF_LENGTH_M, abs(p[1]) - S.CHASSIS_HALF_WIDTH_M) for p in pts)

    # ------------------------------------------------------------------------------------------------------------ state
    def base_state(self) -> dict:
        out = {"pose_world": {"xyz": [round(float(v), 4) for v in self.root_p], "yaw_deg": round(math.degrees(self.yaw), 3)},
               "braked": self.braked, "arms_clear": self.arms_clear(), "station": self.station, "stations": {}}
        for k, st in self.stations.items():
            out["stations"][k] = {kk: (list(vv) if isinstance(vv, (tuple, list)) else vv) for kk, vv in st.items()}
        if self.station in self.stations:
            u, v, yaw = self._station_coords(self.station)
            out.update(u_m=round(u, 4), v_m=round(v, 4), yaw_deg=round(yaw, 3))
        q = self.qdict()
        out["tucked_hands"] = {}
        for s in SIDES:                                   # where the grasp points are with the arms tucked, in the present posture
            q.update({n: v for n, v in zip(self.arm[s], S.TUCKED_ARM_RAD[s])})
            p, R, _, _ = self._model_pose(q, s, self.grasp_local)
            out["tucked_hands"][s] = {"xyz": [round(float(v), 4) for v in p], "quat_xyzw": [round(v, 5) for v in KM.mat_to_quat(R @ self.M[s].T)]}
        return out

    def _say_where(self, name, out):
        """HOST2_LINE_WORDS=1: the base's reply says where on the station's line the robot stands now (30 moves of the training asked 11 to 12 m along it,
        the room's x; the reply said "reached")."""
        if name not in self.stations or name.startswith("_"):     # (route.py's own points on the way)
            return
        u = self._station_coords(name)[0]
        where = "at the middle" if abs(u) < 0.005 else f"{abs(u):.2f} m to the {'right' if u > 0 else 'left'} of the middle"
        out["message"] = f"{out.get('message') or ''}; the robot stands {where} of {name}'s line".lstrip("; ")

    def _station_coords(self, name):
        st = self.stations[name]
        o, d = np.array(st["origin_xy"], float), np.array(st["direction_xy"], float)
        f = np.array([math.cos(st["facing_yaw"]), math.sin(st["facing_yaw"])])
        rel = self.root_p[:2] - o
        yaw = math.degrees((self.yaw - st["facing_yaw"] + math.pi) % (2 * math.pi) - math.pi)
        return float(rel @ d), float(-(rel @ f) - S.CHASSIS_FRONT_X_M), yaw

    def observe(self) -> dict:
        hands = {}
        for s in SIDES:
            p, R = self.hand_pose(s)
            ff = self.finger_force(s)
            hands[s] = {"xyz": [round(float(v), 4) for v in p], "quat_xyzw": [round(v, 5) for v in KM.mat_to_quat(R @ self.M[s].T)],
                        "grip_xyz": [round(float(v), 4) for v in self.grip_centre(s)],
                        "shape": self.shape[s], "opening_m": round(self.opening(s), 4),
                        "finger_q": {n: round(float(self.q[self.J[n]]), 4) for n in self.fing[s]},
                        "finger_contact": {f: bool(v > S.FINGER_CONTACT_N) for f, v in ff.items()}, "holding": self.holding(s),
                        **({"turn_a_grip_deg": d, **({} if (c := regrip.closes(self, s)) is None else {"turn_closes_deg": c})} if regrip.told() and (d := regrip.room(self, s, _Task)) is not None else {}),
                        "gripped": self.gripped(s)}      # 12-22: after a good closing the state said "holding nothing" (the thing still stood), and the policy opened again
        ids = [i for n, i in self.J.items() if "Caster" not in n]
        margin, tilt = self.balance()
        return {"hands": hands,
                "posture": {"height_m": round(float(self.q[self.J[S.COLUMN_JOINTS[0]]] + self.q[self.J[S.COLUMN_JOINTS[1]]]), 4),
                            "lean_deg": round(math.degrees(self.q[self.J[S.WAIST_PITCH_JOINT]]), 3),
                            "turn_deg": round(math.degrees(self.q[self.J[S.WAIST_YAW_JOINT]]), 3)},
                "base": self.base_state(),
                "joints": {"names": [self.names[i] for i in ids], "q": [round(float(self.q[i]), 4) for i in ids],
                           "qd": [round(float(self.qd[i]), 4) for i in ids]},
                "balance": {"margin_m": round(margin, 4), "tilt_deg": round(tilt, 3)},
                "remaining_steps": None if self.max_primitives is None else max(0, self.max_primitives - self.n_primitives)}

    def _outcome(self, control, status, steps, reason=None, message="", **extra) -> dict:
        out = {"control": control, "status": status}
        if reason is not None:
            out["reason"] = reason
        out.update(steps=int(steps), sim_s=round(steps * self.dt, 4))
        hands, est, flag = {}, {}, {}
        for s in SIDES:
            p, R = self.hand_pose(s)
            hands[s] = {"xyz": [round(float(v), 4) for v in p], "quat_xyzw": [round(v, 5) for v in KM.mat_to_quat(R @ self.M[s].T)],
                        "grip_xyz": [round(float(v), 4) for v in self.grip_centre(s)],
                        "opening_m": round(self.opening(s), 4)}
            f = float(np.linalg.norm(self.ext_force(s, self.gripped(s))))
            est[s], flag[s] = round(f, 2), bool(f > S.CONTACT_FLAG_N)
        out.update(hands=hands, contact=flag, est_force_n=est, message=message)
        out.update(extra)
        return out

    def _refuse(self, control, reason, message, **extra):
        return self._outcome(control, "refused", 0, reason=reason, message=message, **extra)

    # ------------------------------------------------------------------------------------------------------------ act
    def act(self, action: dict) -> dict:
        a = contract.validate_action(action, S.SPEC)                       # ContractError goes to the caller: nothing reached physics
        c = a["control"]
        if self.finished:
            out = self._refuse(c, "EPISODE_CAP", "the episode is over (done was called)")
        elif self.max_primitives is not None and self.n_primitives >= self.max_primitives:
            out = self._refuse(c, "EPISODE_CAP", f"the episode's {self.max_primitives} primitives are used up")
        else:
            self.n_primitives += 1
            self.speed_cap = a.get("speed_m_s") if c in ("move", "move_both") else None       # the action's own top speed of the grasp point
            self.go_straight = a.get("path") == "straight"      # no way around is looked for (around.py)
            if a.get("push_n") is not None:             # the acting arm's own contact level for this motion; every other link keeps CONTACT_STOP_N
                self.push_level = {s: a["push_n"] for s in (SIDES if c == "move_both" else (a["hand"],))}
            try:
                out = getattr(self, "_do_" + c)(a)
                if c == "base" and os.environ.get("HOST2_LINE_WORDS", "0") == "1":
                    self._say_where(a["station"], out)
            finally:
                self.speed_cap, self.push_level, self.go_straight = None, {}, False
        return {"outcome": out, "state": self.observe()}

    # ---- IK machinery
    def _model_pose(self, q: dict, side, local):
        """(point, palm rotation) of the URDF model in the ACTION frame for joint angles q (the chassis as it stands now)."""
        T, F = self.K.fk(q, [self.palm[side]])
        R, p = T[self.palm[side]]
        return self.pAc + self.RAc @ (p + R @ local), self.RAc @ R, T, F

    def _led(self, t, at: dict, end: dict):
        """Where a planned arm pose (at) has the task's hand, the way moved so that its last pose (end) is the task's goal: the plan's own end is up to a millimetre beside it."""
        q = self.qdict()
        p, R, _T, _F = self._model_pose({**q, **{n: float(v) for n, v in at.items()}}, t.side, t.local)
        pe, Re, _T, _F = self._model_pose({**q, **{n: float(v) for n, v in end.items()}}, t.side, t.local)
        return p + (t.p1 - pe), (t.R1 @ Re.T) @ R

    def _jac(self, q: dict, tasks, joints):
        """Stacked 6 x n Jacobians of the tasks' points in the action frame, at joint angles q (URDF model)."""
        T, F = self.K.fk(q, [self.palm[t.side] for t in tasks])
        rows = []
        for t in tasks:
            R, p = T[self.palm[t.side]]
            Jc = self.K.jac(F, self.palm[t.side], p + R @ t.local, joints)
            rows.append(np.vstack([self.RAc @ Jc[:3], self.RAc @ Jc[3:]]))
        return np.vstack(rows)

    def _cost(self, joints):
        w = np.ones(len(joints))
        for k, n in enumerate(joints):
            if n in S.COLUMN_JOINTS:
                w[k] = S.IK_TORSO_COST["column"]
            elif n == S.WAIST_PITCH_JOINT:
                w[k] = S.IK_TORSO_COST["waist_pitch"]
            elif n == S.WAIST_YAW_JOINT:
                w[k] = S.IK_TORSO_COST["waist_yaw"]
        return w

    def _rate(self, joints):
        r = np.empty(len(joints))
        for k, n in enumerate(joints):
            r[k] = (S.COLUMN_STAGE_SPEED_MS if n in S.COLUMN_JOINTS else S.IK_WAIST_RATE_RADS if n in (S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT)
                    else S.IK_ARM_RATE_RADS) * self.dt
        return r

    @staticmethod
    def _wdls(J, e, w, lam):
        Wi = 1.0 / w
        JW = J * Wi[None, :]
        A = JW @ J.T + (lam ** 2) * np.eye(J.shape[0])
        Jp = JW.T @ np.linalg.inv(A)
        return Jp @ e, Jp

    def _solve(self, J, e, w, lam, dlo, dhi, null=None):
        """Weighted damped least-squares step with per-joint step bounds [dlo, dhi]: a joint that would leave its bounds is set on
        the bound, its share of the motion is taken out of the error, and the rest is solved again (up to 4 rounds)."""
        n = J.shape[1]
        free, dq, e = np.ones(n, bool), np.zeros(n), e.copy()
        for _ in range(4):
            if not free.any():
                break
            Jf = J[:, free]
            d, Jp = self._wdls(Jf, e, w[free], lam)
            if null is not None:
                d = d + (np.eye(int(free.sum())) - Jp @ Jf) @ null[free]
            idx = np.where(free)[0]
            bad = (d < dlo[idx] - 1e-12) | (d > dhi[idx] + 1e-12)
            if not bad.any():
                dq[idx] = d
                break
            for k in idx[bad]:
                dq[k] = min(max(d[list(idx).index(k)], dlo[k]), dhi[k])
                e = e - J[:, k] * dq[k]
                free[k] = False
            dq[idx[~bad]] = d[~bad]
        return np.minimum(np.maximum(dq, dlo), dhi)

    def _ik_model(self, tasks, joints, q0: dict, iters=200, seeds=(), settle=25):
        """Solve the tasks' goals on the URDF model.  Returns (ok, q dict, worst position error m, worst rotation error deg).
        Among the arm poses that reach the goal the one nearest the tucked arm is preferred (a null-space pull, so the elbows stay
        low and the same goal gives the same arm pose); torso joints are pulled back to where they are now."""
        ids = [self.J[n] for n in joints]
        lo, hi, w = self.lo[ids], self.hi[ids], self._cost(joints)
        nom = np.array([q0[n] for n in joints])
        for s in SIDES:
            for n, v in zip(self.arm[s], S.TUCKED_ARM_RAD[s]):
                if n in joints:
                    nom[joints.index(n)] = v
        best = (False, dict(q0), 1e9, 1e9)
        starts = [np.array([q0[n] for n in joints])] + [np.array([sd.get(n, q0[n]) for n in joints]) for sd in seeds]
        for x in starts:
            x = np.clip(x, lo, hi)
            q, left = dict(q0), None
            for it in range(iters + settle):
                q.update({n: float(v) for n, v in zip(joints, x)})
                T, F = self.K.fk(q, [self.palm[t.side] for t in tasks])
                e, rows, pe, re = [], [], 0.0, 0.0
                for t in tasks:
                    R, p = T[self.palm[t.side]]
                    pa, Ra = self.pAc + self.RAc @ (p + R @ t.local), self.RAc @ R
                    dp, dw = t.p1 - pa, KM.rotvec(t.R1 @ Ra.T)
                    pe, re = max(pe, float(np.linalg.norm(dp))), max(re, math.degrees(float(np.linalg.norm(dw))))
                    e += [dp, dw]
                    Jc = self.K.jac(F, self.palm[t.side], p + R @ t.local, joints)
                    rows.append(np.vstack([self.RAc @ Jc[:3], self.RAc @ Jc[3:]]))
                ok = pe < S.IK_CHECK_POS_M and re < S.IK_CHECK_ROT_DEG
                if pe + math.radians(re) * 0.2 < best[2] + math.radians(best[3]) * 0.2 or (ok and not best[0]):
                    best = (ok, dict(q), pe, re)
                if ok:
                    left = settle if left is None else left - 1
                    if left <= 0:
                        return (True, dict(q), pe, re)
                elif it >= iters:
                    break
                J = np.vstack(rows)
                near = pe < 0.02 and re < 5.0                 # close to the goal: little damping, a weak pull to the nominal pose
                dq = self._solve(J, np.concatenate(e), w, 0.004 if near else 0.03, np.maximum(lo - x, -0.25), np.minimum(hi - x, 0.25),
                                 null=(0.05 if near else 0.15) * (nom - x))
                x = np.clip(x + dq, lo, hi)
            if best[0]:
                return best
        return best

    def _goal_rotation(self, side, a: dict, R_now):
        """The palm link's goal rotation (action frame) from an action's orientation fields; none given = keep."""
        if "quat_xyzw" in a:
            return KM.quat_to_mat(a["quat_xyzw"]) @ self.M[side]
        if "yaw_deg" in a:
            return hand_rotation(a["yaw_deg"], a["pitch_deg"], a["roll_deg"]) @ self.M[side]
        return R_now.copy()

    def on_fixed(self, side) -> bool:
        """thumb and a finger of this hand press on something that is no loose thing (a door's bar, a knob, a handwheel)."""
        if self.gripped(side) is not None:
            return False
        f = self.finger_force(side)
        return min(f["thumb"], max(f["index"], f["middle"])) >= S.HOLD_FINGER_N

    def _held_speed(self, sides):
        held = any(PH.of(self, s) or self.on_fixed(s) for s in sides)      # (a door's bar between the fingers was pulled at the empty hand's 0.40 m/s, and slipped out)
        v, w = (S.HELD_V_MS, S.HELD_W_DEGS) if held else (S.FREE_V_MS, S.FREE_W_DEGS)
        return (min(v, self.speed_cap), w) if self.speed_cap else (v, w)

    def _plan(self, tasks, joints, q0: dict, ref_at, q_goal=None, torso_at=None, m=None):
        """The path solved on the URDF model before anything moves: joint angles at m + 1 evenly spaced points of the tasks' reference
        (ref_at(task, s), s = 0 .. 1), each solved from the one before (so the arm never jumps between poses).  torso_at(s) gives
        joints that move on their own ramp.  Returns (Q [k + 1, n joints], s reached): s reached < 1 when the model finds no joint
        solution further along the reference."""
        ids = [self.J[n] for n in joints]
        lo, hi, w = self.lo[ids], self.hi[ids], self._cost(joints)
        if m is None:
            m = 1
            for t in tasks:
                m = max(m, int(math.ceil(t.dist / S.PLAN_STEP_M)), int(math.ceil(math.degrees(t.ang) / S.PLAN_STEP_DEG)))
        x = np.array([q0[n] for n in joints])
        goal = None if q_goal is None else np.array([q_goal[n] for n in joints])
        Q, q = [x.copy()], dict(q0)
        for i in range(1, m + 1):
            s = i / m
            if torso_at is not None:
                q.update(torso_at(s))
            refs = [ref_at(t, s) for t in tasks]
            nom = x.copy() if goal is None else x + (goal - x) / (m - i + 1)
            ok = False
            for it in range(S.PLAN_ITERS):
                q.update({n: float(v) for n, v in zip(joints, x)})
                T, F = self.K.fk(q, [self.palm[t.side] for t in tasks])
                e, rows, pe, re = [], [], 0.0, 0.0
                for t, (pr, Rr) in zip(tasks, refs):
                    R, p = T[self.palm[t.side]]
                    pa, Ra = self.pAc + self.RAc @ (p + R @ t.local), self.RAc @ R
                    dp, dw = pr - pa, KM.rotvec(Rr @ Ra.T)
                    pe, re = max(pe, float(np.linalg.norm(dp))), max(re, math.degrees(float(np.linalg.norm(dw))))
                    e += [dp, dw]
                    Jc = self.K.jac(F, self.palm[t.side], p + R @ t.local, joints)
                    rows.append(np.vstack([self.RAc @ Jc[:3], self.RAc @ Jc[3:]]))
                if pe < S.PLAN_POS_M and re < S.PLAN_ROT_DEG and it > 0:
                    ok = True
                    break
                dq = self._solve(np.vstack(rows), np.concatenate(e), w, 0.004, np.maximum(lo - x, -0.15), np.minimum(hi - x, 0.15), null=0.3 * (nom - x))
                x = np.clip(x + dq, lo, hi)
            if not ok:
                return np.array(Q), (i - 1) / m
            Q.append(x.copy())
        return np.array(Q), 1.0

    def _timing(self, tasks, joints, Q, speed, joint_rate=None, min_total=0.0):
        """Physics steps at which each planned point is due when the path runs at full speed: every segment takes as long as the
        hand speed limit (speed = (m/s, deg/s)) or its slowest joint needs.  Returns the cumulative step counts [len(Q)]."""
        m = max(1, len(Q) - 1)
        v, wdeg = speed
        per = max(1e-6, min_total / m)
        for t in tasks:
            per = max(per, t.dist / m / (v * self.dt), math.degrees(t.ang) / m / (wdeg * self.dt))
        rate = self._rate(joints) if joint_rate is None else np.minimum(self._rate(joints), joint_rate * self.dt)
        seg = np.max(np.abs(np.diff(Q, axis=0)) / rate[None, :], axis=1) if len(Q) > 1 else np.zeros(1)
        return np.concatenate([[0.0], np.cumsum(np.maximum(seg, per))])

    def _servo(self, control, tasks, joints, max_steps, *, watch, path=None, n_path=1, straight=True, ref_fn=None,
               torso_ramp=None, contact_free=(), on_tick=None, tol=None, extra=None, free_run=False, led_from=None):
        """The one motion loop.  tasks: hand pose tasks; their reference at path fraction s is task.ref(s) (or ref_fn(task, s)).
        path: the joint path planned on the model (_plan): the joint targets are path(s) plus a correction that the measured hand pose
        feeds back (IK_GAIN of the error per step).  Without a path (press stroke) the targets are stepped by the Jacobian alone.
        n_path: steps the path takes at full speed (a number, or _timing's array for a planned path); the motion speeds up and slows
        down over PATH_ACCEL_STEPS at its two ends.  torso_ramp(s) -> {joint: target} sets joints outside `joints` (posture).
        watch: kept for the callers' wording only - since 12-19 the contact rule watches both arms and every other link of the body in
        every motion (_contact_check); contact_free: the arm whose own force rule ends the motion (the pressing arm in its stroke).
        Returns the outcome."""
        ids = [self.J[n] for n in joints]
        w, rate = self._cost(joints), self._rate(joints)
        cum = n_path if isinstance(n_path, np.ndarray) else None
        n0 = max(1.0, float(cum[-1] if cum is not None else n_path))
        n_acc = min(float(S.PATH_ACCEL_STEPS), n0)
        n_all = n0 + n_acc
        tilt_max, margin_min = 0.0, 1e9
        held = {s: PH.of(self, s) for s in SIDES}          # what a hand grips is part of the arm for the contact rule (PH: HOST2_PAIR_HELD)
        f0 = {s: self.ext_force(s, held[s]) for s in SIDES}
        c0 = self._contact_start(held)
        if self._rg is not None:
            c0["gives"] = RG.Watch(self.dt)
        pos_tol, rot_tol = tol or (S.MOVE_POS_TOL_M, S.MOVE_ROT_TOL_DEG)
        best_err, best_k, ok_run, steps = 1e9, 0, 0, 0
        status, reason, msg, info = "stopped", "step_cap", "", (extra if extra is not None else {})
        corr = np.zeros(len(joints))
        refof = (lambda t, s: t.ref(s)) if ref_fn is None else ref_fn
        prev_ref = [refof(t, 0.0) for t in tasks]
        pe = re = 0.0
        bal0 = None
        waited, wait_run, waiting, pace = 0.0, 0, False, 1.0     # push_n: path time given up because the arm pushed as hard as it may
        pushed, stood = None, []                            # ... the last such reading, and where the hands were in the last NO_PROGRESS_STEPS
        for k in range(max_steps):
            kk = k + 1.0 - waited                           # time along the path: constant acceleration in, full speed, constant deceleration out
            u = min(1.0, kk / n_all)
            tau = n0 if kk >= n_all else 0.5 * kk * kk / n_acc if kk < n_acc else kk - n_acc / 2 if kk <= n0 else n0 - 0.5 * (n_all - kk) ** 2 / n_acc
            s_new = tau / n0 if cum is None else float(np.interp(tau, cum, np.arange(len(cum)))) / (len(cum) - 1)
            refs = [refof(t, s_new) for t in tasks]
            ramp = torso_ramp(s_new) if torso_ramp is not None else None
            if path is not None:
                x = s_new * (len(path) - 1)
                i0 = min(int(x), len(path) - 2) if len(path) > 1 else 0
                q_ff = path[i0] + (x - i0) * (path[i0 + 1] - path[i0]) if len(path) > 1 else path[0]
                led = led_from is not None and bool(tasks) and x >= led_from
                if led:                                     # HOST2_PORT_AXIS: into an opening the hand keeps to its line as measured, as on a straight way (a way round things
                    refs = [self._led(t, dict(zip(joints, q_ff)), dict(zip(joints, path[-1]))) for t in tasks]            # is gone by the joints alone: 10 to 15 mrad behind, 1.7 to 3.3 mm beside)
                if tasks and (straight or led or u >= 1.0) and not waiting:
                    e = []
                    for t, (pr, Rr) in zip(tasks, refs):
                        pm, Rm = self.hand_pose(t.side, t.local)
                        e += [S.IK_GAIN * (pr - pm), S.IK_GAIN * KM.rotvec(Rr @ Rm.T)]
                    J = self._jac(self.qdict(), tasks, joints)
                    dq = self._solve(J, np.concatenate(e), w, S.IK_DAMPING, np.maximum(self.lo[ids] - q_ff - corr, -rate),
                                     np.minimum(self.hi[ids] - q_ff - corr, rate))
                    corr = np.clip(corr + dq, -S.IK_CORR_MAX_RAD, S.IK_CORR_MAX_RAD)
                elif waiting:                               # push_n: yield until the push is back at its level
                    corr = np.clip(corr - S.PUSH_YIELD * (self.tgt[ids] - self.q[ids]), -S.IK_CORR_MAX_RAD, S.IK_CORR_MAX_RAD)
                self.tgt[ids] = np.clip(q_ff + corr, self.lo[ids], self.hi[ids])
            elif tasks:
                e = []
                for t, (pr, Rr), (pp, Rp) in zip(tasks, refs, prev_ref):
                    pm, Rm = self.hand_pose(t.side, t.local)
                    e += [(pr - pp) + S.IK_GAIN * (pp - pm), KM.rotvec(Rr @ Rp.T) + S.IK_GAIN * KM.rotvec(Rp @ Rm.T)]
                J = self._jac(self.qdict(), tasks, joints)
                dq = self._solve(J, np.concatenate(e), w, S.IK_DAMPING, np.maximum(self.lo[ids] - self.tgt[ids], -rate),
                                 np.minimum(self.hi[ids] - self.tgt[ids], rate))
                self.tgt[ids] = np.clip(self.tgt[ids] + dq, self.lo[ids], self.hi[ids])
            if ramp is not None:
                for n, val in ramp.items():
                    self.tgt[self.J[n]] = val
            prev_ref = refs
            self._step()
            steps = k + 1
            if on_tick is not None:
                r = on_tick(k, s_new)
                if r is not None:
                    status, reason, msg = r
                    break
            hit = self._contact_check(c0, f0, held, contact_free)        # the contact rule: both arms and every other link
            waiting = hit is not None and hit[1].get("contact_by") in self.push_level and wait_run < S.PUSH_WAIT_STEPS
            wait_run = wait_run + 1 if waiting else 0
            pace = 0.0 if waiting else min(1.0, pace + 1.0 / S.PUSH_WAIT_STEPS)     # after a wait the path comes back to its speed in 0.5 s
            waited += 1.0 - pace
            if waiting:
                hit, pushed = None, hit
            if pushed is not None and hit is None and tasks:    # it pushes against something that does not give: the motion is over
                stood.append(np.concatenate([self.hand_pose(t.side, t.local)[0] for t in tasks]))
                if len(stood) > S.NO_PROGRESS_STEPS and float(np.max(np.abs(stood.pop(0) - stood[-1]))) < S.NO_PROGRESS_M:
                    hit = (pushed[0] + f"; it does not give: the hand has stood still for {S.NO_PROGRESS_STEPS * self.dt:g} s", pushed[1])
            if hit is not None:
                status, reason = "stopped", "contact"
                msg = hit[0]
                info.update(hit[1])
                break
            if not self.carried and k % S.BALANCE_EVERY_STEPS == 0:              # the balance rule (a carried base cannot tip)
                margin, tilt = self.balance()
                tilt_max, margin_min = max(tilt_max, tilt), min(margin_min, margin)
                if bal0 is None:
                    bal0 = (margin, tilt)
                # beyond a limit and worse than when the motion began: a motion that brings the robot back from a limit is let through
                if (margin < S.BALANCE_MARGIN_M and margin < bal0[0] - 5e-4) or (tilt > S.BALANCE_TILT_DEG and tilt > bal0[1] + 0.02):
                    status, reason = "stopped", "balance"
                    msg = (f"balance: the centre of mass is {margin * 1000:.0f} mm inside the wheels' support edge (limit "
                           f"{S.BALANCE_MARGIN_M * 1000:.0f} mm), chassis tilt {tilt:.2f} deg (limit {S.BALANCE_TILT_DEG:g} deg)")
                    info.update(balance_margin_m=round(margin, 4), tilt_deg=round(tilt, 3))
                    break
            if not tasks:
                continue
            pe = re = 0.0                                   # where the hands are now, against the end of the reference (or the moving one)
            for t, (pr, Rr) in zip(tasks, refs):
                pm, Rm = self.hand_pose(t.side, t.local)
                gp, gR = refof(t, 1.0) if not free_run else (pr, Rr)
                pe = max(pe, float(np.linalg.norm(gp - pm)))
                re = max(re, math.degrees(float(np.linalg.norm(KM.rotvec(gR @ Rm.T)))))
            if free_run or u < 1.0 or info.get("wait"):
                continue
            ok_run = ok_run + 1 if (pe <= pos_tol and re <= rot_tol) else 0
            if ok_run >= S.MOVE_SETTLE_STEPS:
                status, reason = "reached", None
                break
            score = pe + math.radians(re) * 0.1
            if score < best_err - S.NO_PROGRESS_M:
                best_err, best_k = score, k
            elif k - best_k >= S.NO_PROGRESS_STEPS:
                at_end = [n for n in joints if self.q[self.J[n]] <= self.lo[self.J[n]] + S.JOINT_END_RAD or self.q[self.J[n]] >= self.hi[self.J[n]] - S.JOINT_END_RAD]
                if at_end:
                    status, reason = "stopped", "joint_limit"
                    msg = f"joint at the end of its range: {', '.join(at_end)}; the hand is {pe * 1000:.1f} mm / {re:.1f} deg from the goal"
                    info["joints_at_end"] = at_end
                else:
                    status, reason = "stopped", "no_progress"
                    msg = f"no progress: the hand stays {pe * 1000:.1f} mm / {re:.1f} deg from the goal (less than 1 mm gained in {S.NO_PROGRESS_STEPS} steps)"
                break
        if reason in ("contact", "balance") or (torso_ramp is not None and status == "stopped" and reason != "step_cap"):
            for n in list(joints) + (list(torso_ramp(0.0)) if torso_ramp is not None else []):      # stay where the stop found the robot
                self.tgt[self.J[n]] = float(self.q[self.J[n]])
        if reason == "contact" and TF.on_it(c0.get("felt"), info):   # HOST2_THING_FELT: it ends at the step's own thing, by its lean or by the 14 N (a finger on a vial's top)
            info["went_back"] = TF.back(self, c0["felt"], [self.J[n] for n in joints])
        if status == "stopped" and reason == "step_cap":
            msg = (f"step cap: {steps} steps used" + (f" of the {int(math.ceil(n_all))} this path takes at the speed limits" if steps < n_all else "")
                   + (f"; the hand is {pe * 1000:.1f} mm / {re:.1f} deg from the goal" if tasks else ""))
            info["path_steps"] = int(math.ceil(n_all))
        if status == "stopped" and joints:
            lag = {n: round(math.degrees(self.tgt[self.J[n]] - self.q[self.J[n]]), 1) for n in joints if n not in S.COLUMN_JOINTS}
            lag = {n: v for n, v in lag.items() if abs(v) > 3.0}
            if lag:
                info["joint_behind_deg"] = lag
        if status == "reached":
            msg = f"reached: {pe * 1000:.1f} mm / {re:.1f} deg from the goal"
        if tasks and reason in ("contact", "balance") and not free_run:      # these end the step before its error is taken; a stop
            pe = re = 0.0                                                    # in the first step said "0 mm short of the goal" 0.7 m away from it
            for t in tasks:
                (gp, gR), (pm, Rm) = refof(t, 1.0), self.hand_pose(t.side, t.local)
                pe = max(pe, float(np.linalg.norm(gp - pm)))
                re = max(re, math.degrees(float(np.linalg.norm(KM.rotvec(gR @ Rm.T)))))
        if tasks:
            info.update(pos_err_mm=round(pe * 1000, 2), rot_err_deg=round(re, 2))
        info["contact_peak_n"] = {s: round(v, 2) for s, v in c0.get("arm_peak", {}).items() if s not in contact_free}
        info["contact_peak_body_n"] = round(c0["peak"], 2)
        if self.push_level:
            info["push_waited_s"] = round(waited * self.dt, 2)
        info["tilt_max_deg"] = round(tilt_max, 3)
        info["balance_margin_min_m"] = round(margin_min, 4) if margin_min < 1e8 else None
        info.pop("wait", None)
        return self._outcome(control, status, steps, reason=reason, message=msg, **info)

    def _hand_task(self, side, p_goal, R_goal, local=None):
        local = self.grasp_local if local is None else np.asarray(local, float)
        p0, R0 = self.hand_pose(side, local)
        return _Task(side, local, p0, R0, np.asarray(p_goal, float), R_goal)

    def _keep_task(self, side):
        p0, R0 = self.hand_pose(side)
        return _Task(side, self.grasp_local, p0, R0, p0.copy(), R0.copy())

    def _seeds(self, sides):
        """Extra starting points of the reach pre-check: arms forward at bench height, and the tucked arms."""
        fwd, tuck = {}, {}
        for s in sides:
            sg = 1.0 if s == "left" else -1.0
            for n, v in zip(self.arm[s], (-0.6, 0.25 * sg, 0.0, 0.6, 0.0, 0.0, 0.0)):
                fwd[n] = v
            for n, v in zip(self.arm[s], S.TUCKED_ARM_RAD[s]):
                tuck[n] = v
        return [fwd, tuck]

    def _elbow_seeds(self, sides):
        """Starting points with other places of the elbow (S.REGRIP_ARM_SEEDS, left arm; the right arm mirrored)."""
        mir = {"left": (1.0,) * 7, "right": (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)}
        return [{n: v * m for s in sides for n, v, m in zip(self.arm[s], sd, mir[s])} for sd in S.REGRIP_ARM_SEEDS]

    def _go(self, control, tasks, joints, max_steps, *, watch, what, contact_free=(), on_tick=None, look=True, more=None):
        """Pre-check, plan and run a hand motion to the tasks' goals.  Returns the outcome (a refusal when the model has no joint
        solution for the goal).  more: further joints that may help to stay on the line of a push / path='straight' (_do_move: the waist's lean)."""
        q0 = self.qdict(self.tgt)
        ok, qg, pe, re = self._ik_model(tasks, joints, q0, seeds=self._seeds({t.side for t in tasks}))
        if not ok:                                          # 12-22: "no joint solution" is said only after the turn control's elbow places were tried too
            again = self._ik_model(tasks, joints, q0, seeds=self._elbow_seeds({t.side for t in tasks}))
            if again[0]:
                ok, qg, pe, re = again
        if getattr(self, "go_straight", False) or getattr(self, "push_level", None):      # these keep their line (as the manual says), as far as the arm can follow it
            out = self._on_line(control, tasks, joints, max_steps, q0, qg, ok, more, watch=watch, contact_free=contact_free, on_tick=on_tick)
            if out is not None:
                return out
        if not ok:
            T, _ = self.K.fk(qg, [self.palm[t.side] for t in tasks])
            near = {t.side: [round(float(c), 3) for c in self.pAc + self.RAc @ (T[self.palm[t.side]][1] + T[self.palm[t.side]][0] @ t.local)] for t in tasks}
            return self._refuse(control, "IK_UNREACHABLE", f"no joint solution for {what}: the model's best is {pe * 1000:.0f} mm / {re:.0f} deg away",
                                ik_best_mm=round(pe * 1000, 1), ik_best_deg=round(re, 1), ik_best_xyz=near[tasks[0].side] if len(tasks) == 1 else near)
        Q, s_ok = self._plan(tasks, joints, q0, lambda t, s: t.ref(s), q_goal=qg)
        if s_ok >= 1.0 and LF.on():                          # HOST2_LINE_FINE: straight between its points too
            Q = LF.finer(self, tasks, joints, q0, Q, qg)
        speed = self._held_speed([t.side for t in tasks])
        if s_ok < 1.0:
            m = max(2, int(math.ceil(max(abs(qg[n] - q0[n]) for n in joints) / 0.1)))
            Q = np.array([[q0[n] + (qg[n] - q0[n]) * i / m for n in joints] for i in range(m + 1)])
        w = AW.look(self, tasks, joints, q0, Q, speed, exact=control == "press") if look else None        # does something stand in the way?  (None: no)
        if w is not None and s_ok >= 1.0 and LF.on():
            Q1 = LF.kept(self, tasks, joints, q0, Q, lambda P: AW.look(self, tasks, joints, q0, P, speed, exact=control == "press") is None)
            Q, w = (Q, w) if Q1 is None else (Q1, None)
        if getattr(self, "only_ask", False):                # asked before anything moves (bodies.py would): the same check, no motion
            qe = dict(zip(joints, Q[-1])) if w is None or w.Q is None else dict(zip(w.joints, w.Q[-1]))      # HOST2_POUR_THERE: the joints it would come to stand in
            return dict(self._outcome(control, "asked", 0), way=w, arrives={n: float(v) for n, v in qe.items()})
        if w is not None and w.Q is not None:               # the way around it, as a joint path (to a clear place near a goal that is inside something)
            out = self._servo(control, AW.ends(self, tasks, w), w.joints, AW.steps(max_steps, w), watch=watch, path=w.Q, straight=False, contact_free=contact_free, on_tick=on_tick, n_path=w.cum, led_from=getattr(w, "led_from", None))
            out["path"] = "around"
        elif s_ok >= 1.0:
            out = self._servo(control, tasks, joints, max_steps, watch=watch, path=Q, n_path=self._timing(tasks, joints, Q, speed),
                              contact_free=contact_free, on_tick=on_tick)
            out["path"] = "straight"
        else:                                               # no joint solution all along the straight line: swing to the solved goal pose in joint space
            out = self._servo(control, tasks, joints, max_steps, watch=watch, path=Q, straight=False, contact_free=contact_free, on_tick=on_tick,
                              n_path=self._timing([], joints, Q, speed, joint_rate=S.JOINT_PATH_RATE_RADS * (0.5 if speed[1] == S.HELD_W_DEGS else 1.0)))
            out["path"] = "joint"
            out["straight_path_solved_to"] = round(s_ok, 2)
        return AW.tell(out, w)

    def _on_line(self, control, tasks, joints, max_steps, q0, qg, ok, more, *, watch, contact_free=(), on_tick=None):
        """A push (push_n) or path='straight': the straight line to the goal, or as much of it as the arm can follow (then stopped, end_of_reach).  None: the line has a
        joint solution all along (go as every motion does), or nothing of it has and the goal has none either (the refusal says what is missing).
        such a move used to swing to the goal in joint space when the line could not be solved all along (47 of 884 recorded ones): a door's bar was
        pulled out of the fingers or pushed the wrong way; and it was refused, the door untouched, when only the end of the line was out of reach (90 of 579 pushes at doors)."""
        ref = lambda t, s: t.ref(s)  # noqa: E731
        Q, s_ok = self._plan(tasks, joints, q0, ref, q_goal=qg)
        if ok and s_ok >= 1.0:
            return None
        for js, to in ((joints, None), (more, None), (more, qg)):                # without the pull to the goal's own arm pose; with the lean
            if js and s_ok < 1.0:
                Q2, s2 = self._plan(tasks, js, q0, ref, q_goal=to)
                if s2 > s_ok + 1e-9:
                    Q, s_ok, joints = Q2, s2, list(js)
        d, w = max(t.dist for t in tasks), math.degrees(max(t.ang for t in tasks))
        if s_ok * d < S.LINE_MIN_M and s_ok * w < S.LINE_MIN_DEG:
            if not ok:
                return None
            return self._refuse(control, "OFF_THE_LINE", "the arm cannot follow the straight line to that pose from the one it has now; the pose itself it can take, by another way "
                                "(a move without push_n and without path='straight' looks for one)", line_m=[0.0, round(d, 3)])
        part = tasks if s_ok >= 1.0 else [_Task(t.side, t.local, t.p0, t.R0, *t.ref(s_ok)) for t in tasks]
        out = self._servo(control, part, joints, max_steps, watch=watch, path=Q, n_path=self._timing(part, joints, Q, self._held_speed([t.side for t in tasks])),
                          contact_free=contact_free, on_tick=on_tick)
        out["path"] = "straight"
        if s_ok < 1.0:
            out["line_m"], out["line_deg"] = [round(s_ok * d, 3), round(d, 3)], [round(s_ok * w), round(w)]
            if out["status"] == "reached" or out.get("reason") in ("joint_limit", "no_progress"):
                out.update(status="stopped", reason="end_of_reach", message=f"from here the arm can follow that straight line for {s_ok * d:.2f} of its {d:.2f} m"
                           + (f" ({s_ok * w:.0f} of its {w:.0f} deg)" if w > 5.0 else ""))
        return out

    # ---- move
    def _do_move(self, a):
        side = a["hand"]
        p0, R0 = self.hand_pose(side)
        task = self._hand_task(side, a["xyz"], self._goal_rotation(side, a, R0))
        tasks, joints, more = [task], list(self.arm[side]), None
        note = ""
        alone = a["use"] == "whole" and self.gripped(OTHER[side]) and AW.AR.arm_first() and self._arm_will_do(task)
        if a["use"] == "whole" and not alone:
            joints = self.torso + joints
            if self.gripped(OTHER[side]):
                tasks.append(self._keep_task(OTHER[side]))
                joints = joints + self.arm[OTHER[side]]
                note = f" (the {OTHER[side]} hand holds {self.gripped(OTHER[side])} and is kept where it is)"
            unlean = [j for j in joints if j != S.WAIST_PITCH_JOINT]     # 12-21 body2: the waist leans only when the goal needs it
            if self._ik_model(tasks, unlean, self.qdict(self.tgt), seeds=self._seeds({t.side for t in tasks}))[0]:
                joints, more = unlean, joints                            # (the lean stays where it is)
        other0 = self.hand_pose(OTHER[side])[0]
        out = self._go("move", tasks, joints, a["max_steps"], watch=SIDES if len(tasks) > 1 or a["use"] == "whole" else (side,),
                       what=f"the {side} hand at {[round(v, 3) for v in a['xyz']]} with that orientation using "
                            f"{'arm + column + waist' if a['use'] == 'whole' and not alone else 'the arm alone'}" + note, more=more)
        out["use"] = "arm" if alone else a["use"]
        out["other_hand_moved_mm"] = round(float(np.linalg.norm(self.hand_pose(OTHER[side])[0] - other0)) * 1000, 2)
        return out

    def _arm_will_do(self, task) -> bool:
        """(around.arm_first): the arm alone gets there: a joint solution all along the straight way, nothing in it.  Nothing moves.  Not for a push or
        path='straight': these keep their line with the whole body as before."""
        if getattr(self, "go_straight", False) or getattr(self, "push_level", None):
            return False
        arm, q0 = list(self.arm[task.side]), self.qdict(self.tgt)
        ok, qg, _pe, _re = self._ik_model([task], arm, q0, seeds=self._seeds({task.side}))
        if not ok:
            return False
        Q, s_ok = self._plan([task], arm, q0, lambda t, s: t.ref(s), q_goal=qg)
        return s_ok >= 1.0 and AW.look(self, [task], arm, q0, Q, self._held_speed([task.side])) is None

    def _do_circle(self, a):                                 # (HOST2_CIRCLE)
        from . import circle
        return circle.run(self, a, _Task, SIDES)

    def _do_move_both(self, a):
        tasks = []
        for s in SIDES:
            p0, R0 = self.hand_pose(s)
            tasks.append(self._hand_task(s, a[s]["xyz"], self._goal_rotation(s, a[s], R0)))
        joints = self.torso + self.arm["left"] + self.arm["right"]
        d0 = float(np.linalg.norm(tasks[0].p0 - tasks[1].p0))
        track = {"min": d0, "max": d0}

        def tick(k, s):
            d = float(np.linalg.norm(self.hand_pose("left")[0] - self.hand_pose("right")[0]))
            track["min"], track["max"] = min(track["min"], d), max(track["max"], d)

        out = self._go("move_both", tasks, joints, a["max_steps"], watch=SIDES, what="both hands at their poses", on_tick=tick)
        d1 = float(np.linalg.norm(self.hand_pose("left")[0] - self.hand_pose("right")[0]))
        out.update(hands_distance_m={"start": round(d0, 4), "end": round(d1, 4), "min": round(track["min"], 4), "max": round(track["max"], 4),
                                     "goal": round(float(np.linalg.norm(tasks[0].p1 - tasks[1].p1)), 4)})
        return out

    # ---- tuck
    def _do_tuck(self, a):
        sides = SIDES if a["hand"] == "both" else (a["hand"],)
        gl, gr = self.gripped("left"), self.gripped("right")
        if gl and gl == gr and len(sides) > 0:
            return self._refuse("tuck", "HAND_NOT_FREE", f"both hands grip {gl}: tuck moves one arm at a time and cannot carry it; set it down first", holding=gl)
        steps, per, status, reason, msg = 0, {}, "reached", None, ""
        for s in sides:
            o = self._tuck_one(s)
            steps += o["steps"]
            per[s] = o
            if o["status"] != "reached" and status == "reached":
                status, reason, msg = o["status"], o.get("reason"), f"{s} arm: {o['message']}"
        far, what = self.arms_out()
        clear = far <= S.ARMS_CLEAR_MARGIN_M
        if status == "reached":
            msg = "; ".join(f"{s} arm {per[s]['pose']}" for s in sides) + ("" if clear else
                  f"; the {what} is {far * 1000:.0f} mm outside the chassis outline (the torso leans or turns, or the other arm is out): base will refuse")
        out = self._outcome("tuck", status, steps, reason=reason, message=msg, arms=per, arms_clear=clear, arms_out_mm=round(far * 1000, 1), arms_out_at=what)
        for k in ("ik_best_mm", "ik_best_deg", "contact_by", "contact_on", "contact_with", "contact_at", "contact_value", "contact_force_n", "robot_gives", "touching") + AW.KEYS:
            for s in sides:
                if k in per[s]:
                    out[k] = per[s][k]
        return out

    def warm(self):
        """what the first motion would otherwise wait for (host2 calls it while a task opens)."""
        return AW.warm(self)

    def level_hand(self, side):
        """The palm's rotation with the hand level, fingers forward (action frame)."""
        return hand_rotation(0.0, 0.0, 0.0) @ self.M[side]

    def _joint_swing(self, control, side, q_end: dict, way=None):
        """One arm's joints from where they are to the angles q_end, straight in joint space (way: along that path, around.py)."""
        joints = list(q_end)
        ids = [self.J[n] for n in joints]
        q_now, q_e = self.tgt[ids].copy(), np.array([q_end[n] for n in joints])
        if float(np.max(np.abs(q_e - self.q[ids]))) < S.TUCK_JOINT_TOL_RAD / 2:
            return self._outcome(control, "reached", 0)
        m = max(2, int(math.ceil(float(np.max(np.abs(q_e - q_now))) / 0.1)))
        Q = np.array([q_now + (q_e - q_now) * i / m for i in range(m + 1)])
        cum = self._timing([], joints, Q, (S.FREE_V_MS, S.FREE_W_DEGS), joint_rate=S.JOINT_PATH_RATE_RADS * (0.5 if self.gripped(side) else 1.0))
        if way is not None:
            Q, cum = way.Q, way.cum
        st = {"ok": 0}

        def tick(k, s_):
            if s_ >= 1.0:
                st["ok"] = st["ok"] + 1 if float(np.max(np.abs(self.q[ids] - q_e))) < S.TUCK_JOINT_TOL_RAD else 0
                if st["ok"] >= S.MOVE_SETTLE_STEPS:
                    return ("reached", None, "")
            return None

        return self._servo(control, [], joints, int(cum[-1]) + S.PATH_ACCEL_STEPS + 240, watch=(side,), path=Q, straight=False, n_path=cum, on_tick=tick)

    def _tuck_one(self, side) -> dict:
        """One arm to the carry pose, arm joints only.
        Empty hand: straight up TUCK_LIFT_M; back at that height to the point above the tucked place; down the straight line the
        model finds from the tucked pose up to that point, run backwards; the arm joints exactly to the tucked angles.
        A hand that grips something: straight up, then a straight line to a carry point beside the chassis front, orientation kept."""
        joints = list(self.arm[side])
        ids = [self.J[n] for n in joints]
        held = self.gripped(side)
        tucked = dict(zip(self.arm[side], S.TUCKED_ARM_RAD[side]))
        legs, steps = [], [0]
        KEYS = ("ik_best_mm", "ik_best_deg", "contact_by", "contact_on", "contact_with", "contact_at", "contact_value", "contact_force_n", "robot_gives", "touching") + AW.KEYS

        def note(phase, o, **kw):
            legs.append(dict(phase=phase, status=o["status"], reason=o.get("reason"), steps=o["steps"], path=kw.get("path", o.get("path"))))
            steps[0] += o["steps"]
            return o

        def leg(phase, p, R, what):
            return note(phase, self._go("tuck", [self._hand_task(side, p, R)], joints, contract.MOVE_STEPS_MAX, watch=(side,), what=what, look=False))

        def result(status, reason, message, pose, last=None):
            out = dict(status=status, steps=steps[0], message=message, pose=pose, legs=legs, holding=self.gripped(side),
                       xyz=[round(float(v), 4) for v in self.hand_pose(side)[0]])
            if reason:
                out["reason"] = reason
            for k in KEYS:
                if last is not None and k in last:
                    out[k] = last[k]
            return AW.tell(out, w)

        def model_line(q_from: dict, p_to, R_to, q_goal=None):
            """The straight line from the model's hand pose at q_from to (p_to, R_to), solved on the model: (task, Q, fraction solved)."""
            pa, Ra, _, _ = self._model_pose(q_from, side, self.grasp_local)
            task = _Task(side, self.grasp_local, pa, Ra, np.asarray(p_to, float), R_to)
            Q, s_ok = self._plan([task], joints, q_from, lambda t_, s_: t_.ref(s_), q_goal=q_goal)
            return task, Q, s_ok

        w = None
        if not held and max(abs(self.q[self.J[n]] - v) for n, v in tucked.items()) < S.TUCK_JOINT_TOL_RAD:
            return result("reached", None, "already tucked", "tucked")
        p0, R0 = self.hand_pose(side)
        sy = 1.0 if side == "left" else -1.0
        h = float(self.q[self.J[S.COLUMN_JOINTS[0]]] + self.q[self.J[S.COLUMN_JOINTS[1]]])
        q0 = self.qdict(self.tgt)
        lift, qa = 0.0, dict(q0)                              # how far straight up the model lets the hand go
        for cand in (S.TUCK_LIFT_M, S.TUCK_LIFT_M / 2):
            _, Q1, s1 = model_line(q0, p0 + np.array([0.0, 0.0, cand]), R0)
            if s1 >= 1.0:
                lift = cand
                qa.update({n: float(v) for n, v in zip(joints, Q1[-1])})
                break
        choice = None
        if held:                                              # the carry point is found on the model before anything moves
            fallback = None
            pa, Ra, _, _ = self._model_pose(qa, side, self.grasp_local)
            heights = [float(np.clip(p0[2] + lift - h, *S.CARRY_Z_RANGE_M))] + list(S.CARRY_Z_TRY_M)
            for y, z, x in ((y, z, x) for y in S.CARRY_Y_TRY_M for z in heights for x in S.CARRY_X_TRY_M):     # y was one number
                p = np.array([x, sy * y, z + h])
                ok, qg, pe, re = self._ik_model([_Task(side, self.grasp_local, pa, Ra, p, R0)], joints, qa, seeds=self._seeds({side}))
                if not ok:
                    continue
                _, Q2, s2 = model_line(qa, p, R0, q_goal=qg)
                qq = dict(qa)
                qq.update({n: float(v) for n, v in zip(joints, Q2[-1])})
                if s2 >= 1.0 and self._clear_model(qq, side) <= S.ARMS_CLEAR_MARGIN_M:       # a straight line all the way, ending inside the outline: taken
                    choice = (p, {n: qq[n] for n in joints})
                    break
                qq.update(qg)
                if fallback is None and self._clear_model(qq, side) <= S.ARMS_CLEAR_MARGIN_M:
                    fallback = (p, {n: float(qg[n]) for n in joints})
            choice = fallback if choice is None else choice
            if choice is None:
                if CI.on() and AW.leaning(self):              # the true reason: it is the torso, not the hand
                    return result("refused", "IK_UNREACHABLE", f"no carry pose for the {side} hand with the torso as it leans and is turned now ({AW.leaning(self)}): no point beside the "
                                  "chassis front has a joint solution that keeps the arm inside the chassis outline", "not tucked")
                return result("refused", "IK_UNREACHABLE", f"no carry pose for the {side} hand with the orientation it has now: no point beside the chassis front "
                              "has a joint solution that keeps the arm inside the chassis outline (torso upright? posture lean 0, turn 0)", "not tucked")
        w = AW.tuck_way(self, side, joints, held, choice, tucked, lift, qa, model_line)      # something stands in the usual way: around it
        if not held and AW.blocked(w):                        # the way with the lift first is not free: the joints straight in, when that way is
            w1 = AW.swing_way(self, side, joints, tucked)
            if w1 is None:
                o = note("joints", self._joint_swing("tuck", side, tucked))
                return result("reached", None, "tucked", "tucked") if o["status"] == "reached" else result(
                    o["status"], o.get("reason"), "while the arm went to the tucked angles: " + o["message"], "not tucked", o)
            if w1.Q is not None and not w1.goals:
                w = w1
        if getattr(self, "only_free", False) and w is not None and (w.Q is None or w.goals):          # asked only when the way is free
            return result("refused", "IN_THE_WAY", f"the {side} arm has no free way in", "not tucked")
        if AW.shut(w):                                        # no free way in: not begun (the joints straight in are looked at too)
            w1 = None if held else AW.swing_way(self, side, joints, tucked)
            if held or AW.shut(w1):
                return result("stopped", "in_the_way", f"the {side} arm stays where it is", "not tucked")
            w = w1
            if w is None or w.Q is None:
                o = note("joints", self._joint_swing("tuck", side, tucked))
                return result("reached", None, "tucked", "tucked") if o["status"] == "reached" else result(
                    o["status"], o.get("reason"), "while the arm went to the tucked angles: " + o["message"], "not tucked", o)
        if w is not None and w.Q is not None:
            o = note("around", self._joint_swing("tuck", side, choice[1] if held else tucked, way=w), path="around")
            if o["status"] != "reached":
                return result(o["status"], o.get("reason"), "on the way around: " + o["message"], "not tucked", o)
            return result("reached", None, "carry pose" if held else "tucked",
                          f"carrying {held} at {[round(float(v), 3) for v in self.hand_pose(side)[0]]}" if held else "tucked")
        if lift > 0.0:                                        # first straight up, clear of what is under the hand
            o = leg("lift", p0 + np.array([0.0, 0.0, lift]), R0, f"the {side} hand {lift * 1000:.0f} mm straight up")
            if o["status"] != "reached":
                return result(o["status"], o.get("reason"), "while lifting the hand: " + o["message"], "not tucked", o)
        p1, R1 = self.hand_pose(side)
        if held:
            pc, q_end = choice
            task, Qb, s_ok = model_line(self.qdict(self.tgt), pc, R1, q_goal=q_end)
            task = self._hand_task(side, pc, R1)
            if s_ok >= 1.0:
                o = note("carry", self._servo("tuck", [task], joints, contract.MOVE_STEPS_MAX, watch=(side,), path=Qb,
                                              n_path=self._timing([task], joints, Qb, self._held_speed([side]))), path="straight")
            else:
                o = note("carry", self._joint_swing("tuck", side, q_end), path="joint")
            if o["status"] != "reached":
                return result(o["status"], o.get("reason"), "on the way to the carry point: " + o["message"], "not tucked", o)
            if self._clear_model(self.qdict(), side) > S.ARMS_CLEAR_MARGIN_M:                   # the elbow as the model had it inside the outline
                o = note("elbow", self._joint_swing("tuck", side, q_end))
                if o["status"] != "reached":
                    return result(o["status"], o.get("reason"), "while the elbow came in: " + o["message"], "not tucked", o)
            return result("reached", None, "carry pose", f"carrying {held} at {[round(float(v), 3) for v in self.hand_pose(side)[0]]}")
        qt = self.qdict(self.tgt)
        qt.update(tucked)
        pt, Rt, _, _ = self._model_pose(qt, side, self.grasp_local)            # where the tucked hand is in the present posture
        level = hand_rotation(0.0, 0.0, 0.0) @ self.M[side]
        Qup, W = None, None
        for zw in (p1[2], pt[2] + S.TUCK_ABOVE_M, pt[2] + S.TUCK_ABOVE_M / 2):  # the way up from the tucked pose, solved on the model
            W = np.array([pt[0], pt[1], max(zw, pt[2] + 0.02)])
            _, Q, s_ok = model_line(qt, W, level)
            if s_ok >= 1.0:
                Qup = Q
                break
        if Qup is None:                                       # no straight way down beside the chassis in this posture: joints only
            o = note("joints", self._joint_swing("tuck", side, tucked))
            if o["status"] != "reached":
                return result(o["status"], o.get("reason"), "while the arm went to the tucked angles: " + o["message"], "not tucked", o)
            return result("reached", None, "tucked", "tucked")
        q_top = dict(zip(joints, [float(v) for v in Qup[-1]]))
        task, Qb, s_ok = model_line(self.qdict(self.tgt), W, level, q_goal=q_top)       # back, above the tucked place
        task = self._hand_task(side, W, level)
        if s_ok >= 1.0:
            o = note("back", self._servo("tuck", [task], joints, contract.MOVE_STEPS_MAX, watch=(side,), path=Qb,
                                         n_path=self._timing([task], joints, Qb, self._held_speed([side]))), path="straight")
            if o["status"] != "reached":
                return result(o["status"], o.get("reason"), "on the way back: " + o["message"], "not tucked", o)
        o = note("top", self._joint_swing("tuck", side, q_top))                # the arm exactly as the way down starts (a joint-space way back when no line was found)
        if o["status"] != "reached":
            return result(o["status"], o.get("reason"), "on the way back: " + o["message"], "not tucked", o)
        down = self._hand_task(side, pt, Rt)
        Qd = Qup[::-1].copy()
        o = note("down", self._servo("tuck", [down], joints, contract.MOVE_STEPS_MAX, watch=(side,), path=Qd,
                                     n_path=self._timing([down], joints, Qd, self._held_speed([side]))), path="straight")
        if o["status"] != "reached":
            return result(o["status"], o.get("reason"), "on the way down to the tucked place: " + o["message"], "not tucked", o)
        o = note("joints", self._joint_swing("tuck", side, tucked))
        if o["status"] != "reached":
            return result(o["status"], o.get("reason"), "while the arm went to the tucked angles: " + o["message"], "not tucked", o)
        return result("reached", None, "tucked", "tucked")

    # ---- hand / fingers
    # (HOST2_CLOSE_AT_TOUCH=1; default 0 = as before): a closing hand feels what it meets.  A digit that touches a named thing waits there while the others come on; when all have
    # met something or are at their end, and the thumb and a finger that faces it touch the same thing, they tighten by GRIP_LEAD_OF / GRIP_LEAD_RAD as ever.  Before, every digit was driven to the end of the
    # shape, so the first to arrive pushed the thing with all the joint error of the way left until the hand was blocked: a bottle whose 58 mm cap stood exactly at the grip point of "power" was
    # shoved 14 .. 27 mm toward the wrist, a bottle's body 23 .. 45 mm, with 15 .. 37 N (14 recorded grips of 14)
    AT_TOUCH = os.environ.get("HOST2_CLOSE_AT_TOUCH", "0") != "0"

    def _digits_on(self, side) -> dict:
        """{digit: the named object it presses on most}, at the last physics step (a cap that sits on its container is its own object here)."""
        m, out = self.f_raw[1], {}
        for f, ls in self.finger_links[side].items():
            n = np.linalg.norm(sum(m[self.si[l]] for l in ls), axis=1) if len(self.obj_names) else np.zeros(0)
            if len(n) and float(n.max()) > S.FINGER_CONTACT_N:
                out[f] = self.obj_names[int(n.argmax())]
        return out

    @staticmethod
    def _both_sides(shape, on: dict):
        """The thing (a container and its cap are one) that the thumb and a finger facing it in this shape both touch, else None."""
        root = {f: o[:-4] if o.endswith("_cap") else o for f, o in on.items()}
        return next((on[f] for f in S.OPPOSING.get(shape, ("index", "middle")) if f in on and root.get("thumb") == root[f]), None)

    def _run_fingers(self, control, side, goal: dict, close_to_stop=False, commanded=None, shape=None, rate=None):
        ids = [self.J[n] for n in goal]
        start = self.tgt[ids].copy()
        end = np.array([goal[n] for n in goal])
        n_ramp = max(1, int(math.ceil(float(np.max(np.abs(end - start))) / ((rate or S.FINGER_RATE_RADS) * self.dt))))
        still, steps, met = 0, 0, False
        # 12-22: two fingertips on a small thing stop closing as soon as both touch it.  Driven on to the end of the shape they pressed with all the joint error
        # of the way left: a 2 ml vial standing free was squeezed out from between the tips of "nip" 5 times of 5, in "tip" it came to lean 11 .. 25 deg (now 3 of 3 held; 5 deg)
        # (with HOST2_CLOSE_AT_TOUCH=1 this is part of the one rule for all shapes: see AT_TOUCH)
        feel = close_to_stop and getattr(self, "AT_TOUCH", False)
        tips = ("thumb", *S.OPPOSING.get(shape, ("index", "middle"))) if close_to_stop and not feel and shape in S.REGRIP_SMALL_SHAPES else ()
        rows = {f: [i for i, n in enumerate(goal) if n in {f"{side}_hand_{x}_joint" for x in js}] for f, js in S.FINGERS.items()} if feel else {}
        rows = {f: r for f, r in rows.items() if r and float(np.max(np.abs((end - start)[r]))) > 0.02}      # the digits that have a way to go
        waits, had = {}, set(self._digits_on(side)) if feel else set()
        felt, pushed = TF.start(self, side if close_to_stop else None), None      # (HOST2_NEAR_FELT; 0: a closing hand feels nothing); 12-23 (HOST2_THING_FELT): an opening hand feels the step's own thing
        pace = TF.finger_pace(self, felt, side)
        felt = getattr(self, "close_felt", None) or felt      # (HOST2_SCREW_UPRIGHT, regrip.py): one look for a turn's whole closing, from where the vessel stood under the open hand
        for k in range(S.HAND_STEPS_MAX if pace >= 1.0 else int(S.HAND_STEPS_MAX / pace)):
            a_ = min(1.0, (k + 1) * pace / n_ramp)
            want = start + a_ * (end - start)
            if feel:
                for f, o in self._digits_on(side).items():
                    if f in rows and f not in waits:                     # where it is; a digit that pressed on the thing before keeps its target (a carried thing stays held)
                        waits[f] = (o, start[rows[f]] if f in had else self.q[[ids[i] for i in rows[f]]].copy())
                for f, (_o, at) in waits.items():
                    want[rows[f]] = at
                if rows and all(f in waits for f in rows):
                    self.tgt[ids] = want
                    break
            self.tgt[ids] = want
            self._step()
            steps = k + 1
            if felt:
                pushed = TF.look(self, felt)
                if pushed is not None:
                    TF.back(self, felt, ids)
                    break
            if tips:
                now = self.finger_force(side)
                if all(now[f] > S.FINGER_CONTACT_N for f in tips):
                    met = True
                    break
            still = still + 1 if float(np.max(np.abs(self.qd[ids]))) < S.FINGER_STOP_RADS else 0
            if a_ >= 1.0 and still >= S.FINGER_STOP_STEPS:
                break
        force = self.finger_force(side)
        short, stopped = {}, {}
        for f, js in S.FINGERS.items():
            jn = [f"{side}_hand_{x}_joint" for x in js if f"{side}_hand_{x}_joint" in goal]
            short[f] = bool(jn) and (any(abs(self.q[self.J[n]] - self.tgt[self.J[n]]) > S.FINGER_LAG_RAD for n in jn) or (met and f in tips))
            stopped[f] = bool(short[f] and force[f] > S.FINGER_CONTACT_N)
        both = None
        if feel:
            for f in waits:
                short[f] = stopped[f] = True
            both = self._both_sides(shape, {f: o for f, (o, _at) in waits.items()})
        if close_to_stop and pushed is None and (not waits or both is not None):          # a digit alone on a thing rests on it
            from . import tip_firm
            lead = tip_firm.lead(self, side, shape, S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD))          # (HOST2_TIP_FIRM); 0: as before
            if shape == "nip" and str(self.gripped(side) or "").endswith("_cap"):      # what the cap sits on keeps it between the tips, and turning it needs the grip
                lead = regrip.LG.press(self, self.gripped(side), S.GRIP_LEAD_OF["nip"], S.GRIP_LEAD_RAD)          # (HOST2_NIP_CAP_LIGHT); 0: GRIP_LEAD_RAD
            elif shape in ("pinch", "power"):
                lead = regrip.LG.press_wide(self, self.gripped(side), S.GRIP_LEAD_OF["nip"], lead)               # (HOST2_NIP_CAP_LIGHT=2)
            lead_s = OTH.LEAD_RAD if OTH.on() and OTH.has_it(self, side, self.gripped(side), S.HOLD_FINGER_N) else lead
            straight = ST.on(shape) and ST.press(self, side, shape, lead_s, [f for f in S.FINGERS if short[f]], S)      # (HOST2_NIP_STRAIGHT)
            soft = straight or OTH.press(self, side, shape, goal, [x for f, js in S.FINGERS.items() if short[f] for x in js if x != "thumb_0" and f"{side}_hand_{x}_joint" in goal], S)      # (HOST2_CAP_OTHER_HAND)
            for f, js in S.FINGERS.items():
                if soft or not short[f]:
                    continue
                for x in js:
                    n = f"{side}_hand_{x}_joint"
                    if n in goal and x != "thumb_0":
                        d = math.copysign(1.0, goal[n] - self.q[self.J[n]]) if abs(goal[n] - self.q[self.J[n]]) > 1e-3 else 0.0
                        self.tgt[self.J[n]] = float(np.clip(self.q[self.J[n]] + d * lead, self.lo[self.J[n]], self.hi[self.J[n]]))
            self._step(S.FINGER_STOP_STEPS)
            if straight:
                steps += ST.settle(self, side, shape, lead_s, S)
        more = None
        if feel and pushed is None and waits and CO.on():                       # HOST2_CLOSE_ON: not both sides on it: the closing goes on until they are
            more = CO.close(self, side, shape, goal, {f: o for f, (o, _at) in waits.items()})
            steps += more["steps"] if more else 0
            force, on_ = self.finger_force(side), self._digits_on(side)
            stopped = {f: f in on_ or bool(short[f] and force[f] > S.FINGER_CONTACT_N) for f in S.FINGERS}          # force: also what a digit meets of the room
            short = {f: bool(short[f] and (f not in waits or stopped[f])) for f in S.FINGERS}
        if shape is not None:
            self.shape[side] = shape                         # before the opening is measured: it depends on the shape (spec.OPPOSING)
        measured = self.opening(side)
        any_stop = any(stopped.values())
        if pushed is not None:
            return self._outcome(control, "stopped", steps, reason="contact", message=pushed[0], hand=side, shape=self.shape[side], commanded_opening_m=None if commanded is None else round(commanded, 4),
                                 measured_opening_m=round(measured, 4), fingers_stopped=stopped, fingers_short=short, finger_force_n={f: round(v, 2) for f, v in force.items()}, holding=self.holding(side), **pushed[1])
        if close_to_stop:
            status, reason = ("stopped", "contact") if any_stop else ("reached", None)
            msg = ("closed until the fingers stopped: " + ", ".join(f for f, v in stopped.items() if v) + f" on contact; opening {measured * 1000:.1f} mm"
                   if any_stop else f"closed to the end of the shape without meeting anything; opening {measured * 1000:.1f} mm")
        elif commanded is not None:
            okay = abs(measured - commanded) <= S.OPENING_TOL_M
            status, reason = ("reached", None) if okay else ("stopped", "contact" if any_stop else ("step_cap" if steps >= S.HAND_STEPS_MAX else "no_progress"))
            msg = f"opening {measured * 1000:.1f} mm for a commanded {commanded * 1000:.1f} mm" + ("" if okay else "; stopped short: " + ", ".join(f for f, v in short.items() if v))
        else:
            okay = not any(short.values())
            status, reason = ("reached", None) if okay else ("stopped", "contact" if any_stop else "no_progress")
            msg = "finger joints at their targets" if okay else "stopped short: " + ", ".join(f for f, v in short.items() if v)
        return self._outcome(control, status, steps, reason=reason, message=msg, hand=side, shape=self.shape[side],
                             commanded_opening_m=None if commanded is None else round(commanded, 4), measured_opening_m=round(measured, 4),
                             fingers_stopped=stopped, fingers_short=short, finger_force_n={f: round(v, 2) for f, v in force.items()},
                             holding=self.holding(side), **({"closed_on": more} if more else {}), **(self.press_angle(side) if close_to_stop and PRESS.on() else {}))

    def _do_hand(self, a):
        side, shape = a["hand"], a["shape"]
        tab = S.SHAPES[shape]["aperture"]
        if tab is None:
            return self._run_fingers("hand", side, S.shape_joint_q(side, shape, 0.0), shape=shape)
        if a["value"] <= -1.0 + 1e-9:
            return self._run_fingers("hand", side, S.shape_joint_q(side, shape, 1.0), close_to_stop=True, shape=shape)
        want = contract.aperture_m(S.SPEC, shape, a["value"])
        t = S.aperture_to_t(shape, want)
        want = max(want, tab[-1][1])                     # the pads cannot come closer than the table's last row
        soft = OS_.first(self, side, shape, want)        # (HOST2_OFF_SOFT; 0: nothing): off a slim standing vessel: the press off first, then slowly
        o = self._run_fingers("hand", side, S.shape_joint_q(side, shape, t), commanded=want, shape=shape, rate=OS_.rate(soft))
        return dict(o, steps=o["steps"] + soft) if soft else o

    def _do_fingers(self, a):
        return self._run_fingers("fingers", a["hand"], dict(a["q"]), shape="custom")

    # ---- posture
    def _do_posture(self, a):
        goal = {}
        if "height_m" in a:
            goal[S.COLUMN_JOINTS[0]] = goal[S.COLUMN_JOINTS[1]] = a["height_m"] / 2.0
        if "lean_deg" in a:
            goal[S.WAIST_PITCH_JOINT] = math.radians(a["lean_deg"])
        if "turn_deg" in a:
            goal[S.WAIST_YAW_JOINT] = math.radians(a["turn_deg"])
        for n in goal:
            goal[n] = float(np.clip(goal[n], self.lo[self.J[n]], self.hi[self.J[n]]))
        keep = a["keep_hands"]
        kept = [s for s in SIDES if keep is True or keep == s]                # keep_hands = one hand's name keeps that one, the other goes with the torso
        q_t = self.qdict(self.tgt)
        q_t.update(goal)
        rate = {n: (S.COLUMN_STAGE_SPEED_MS if n in S.COLUMN_JOINTS else math.radians(S.POSTURE_LEAN_DEGS if n == S.WAIST_PITCH_JOINT else S.POSTURE_TURN_DEGS))
                for n in goal}
        start = {n: float(self.tgt[self.J[n]]) for n in goal}
        n_ramp = max(1, max(int(math.ceil(abs(goal[n] - start[n]) / (rate[n] * self.dt))) for n in goal))

        def ramp(s):                                        # every joint at its own rate: the slowest one sets the length
            out = {}
            for n in goal:
                d = goal[n] - start[n]
                lim = rate[n] * self.dt * s * n_ramp
                out[n] = start[n] + (d if abs(d) <= lim else math.copysign(lim, d))
            return out

        tasks, joints, Q = [], [], None
        if keep:
            q0 = self.qdict(self.tgt)

            def way(sides):
                ts, js = [self._keep_task(s) for s in sides], [n for s in sides for n in self.arm[s]]
                return (ts, js) + self._plan(ts, js, dict(q0), lambda t, s: (t.p1, t.R1), torso_at=ramp, m=max(2, min(80, n_ramp // 8)))
            tasks, joints, Q, s_ok = way(kept)
            if s_ok < 1.0:
                one = [s for s in kept if way([s])[3] >= 1.0] if len(kept) == 2 else []
                return self._refuse("posture", "IK_UNREACHABLE", (f"the arms cannot keep both hands where they are" if len(kept) == 2 else f"the {kept[0]} arm cannot keep its hand where it is")
                                    + f" all the way to that posture: the model finds joint solutions for the first {s_ok * 100:.0f} % of the change only"
                                    + (f"; the {' or the '.join(one)} hand alone can be kept (keep_hands='{one[0]}')" if one else ""), keep_solved_to=round(s_ok, 2), can_keep=one)
            q_t.update({n: float(v) for n, v in zip(joints, Q[-1])})
        margin = self.model_margin(q_t)
        load = {o: round(kg, 4) for o, kg, _ in self.held_loads()}
        if not self.carried and margin < S.BALANCE_MARGIN_M:
            return self._refuse("posture", "WOULD_TIP", f"in that posture the centre of mass would be {margin * 1000:.0f} mm inside the wheels' "
                                f"support edge (limit {S.BALANCE_MARGIN_M * 1000:.0f} mm)" + (f", counting what the hands hold: {load} kg" if load else ""),
                                balance_margin_m=round(margin, 4), balance_margin_without_load_m=round(self.model_margin(q_t, loads=False), 4), held_load_kg=load)
        state = {"wait": True}
        hands0 = {s: self.hand_pose(s)[0] for s in SIDES}
        tilt_max = [0.0]

        def err():
            eh = abs(sum(self.q[self.J[n]] - goal[n] for n in S.COLUMN_JOINTS if n in goal))
            ea = max([abs(math.degrees(self.q[self.J[n]] - goal[n])) for n in goal if n not in S.COLUMN_JOINTS] or [0.0])
            return eh, ea

        def tick(k, s):
            tilt_max[0] = max(tilt_max[0], math.degrees(math.acos(max(-1.0, min(1.0, self.root_R[2, 2])))))
            if keep:
                d = max(float(np.linalg.norm(self.hand_pose(s)[0] - hands0[s])) for s in kept)
                if d > S.KEEP_HANDS_DRAG_M:
                    return ("stopped", "no_progress", f"the arms could not keep the hands in place: one has been dragged {d * 1000:.0f} mm")
            if k + 1 >= n_ramp:
                eh, ea = err()
                if eh <= S.POSTURE_HEIGHT_TOL_M and ea <= S.POSTURE_ANGLE_TOL_DEG:
                    state["in_tol"] = state.get("in_tol", 0) + 1
                    if state["in_tol"] >= S.MOVE_SETTLE_STEPS and not keep:
                        return ("reached", None, "")
                    if state["in_tol"] >= S.MOVE_SETTLE_STEPS:
                        state["wait"] = False
                else:
                    state["in_tol"] = 0
            return None

        cap = n_ramp + S.PATH_ACCEL_STEPS + int(S.POSTURE_SETTLE_S / self.dt)
        if keep:                                            # the servo waits on state["wait"] (the same dict) before it judges the hands
            out = self._servo("posture", tasks, joints, cap, watch=SIDES, path=Q, torso_ramp=ramp, on_tick=tick, extra=state,
                              n_path=self._timing([], joints, Q, (1.0, 1.0), min_total=n_ramp), ref_fn=lambda t, s: (t.p1, t.R1))
        else:
            aw = AW.posture_way(self, goal, rate, ramp)         # something stands in the way of the body or an arm: around it
            if getattr(self, "only_free", False) and aw is not None and (aw.Q is None or aw.goals):      # asked only when the way is free
                return AW.tell(self._refuse("posture", "IN_THE_WAY", "the torso has no free way upright"), aw)
            if aw is not None and aw.Q is not None:
                goal.update(zip(list(goal), (float(v) for v in aw.Q[-1])))          # (where the way ends: short of it when nothing leads there)
                cap, n_ramp = cap - n_ramp + int(aw.cum[-1]), int(aw.cum[-1])
                out = self._servo("posture", [], list(goal), cap, watch=SIDES, path=aw.Q, straight=False, n_path=aw.cum, on_tick=tick)
            else:
                out = self._servo("posture", [], [], cap, watch=SIDES, n_path=n_ramp, torso_ramp=ramp, on_tick=tick)
        eh, ea = err()
        out.pop("in_tol", None)
        if out["status"] == "reached" or (out["status"] == "stopped" and out.get("reason") == "step_cap" and eh <= S.POSTURE_HEIGHT_TOL_M and ea <= S.POSTURE_ANGLE_TOL_DEG and not keep):
            out["status"] = "reached"
            out.pop("reason", None)
        moved = {s: round(float(np.linalg.norm(self.hand_pose(s)[0] - hands0[s])) * 1000, 2) for s in SIDES}
        out.update(keep_hands=keep, height_err_mm=round(eh * 1000, 2), angle_err_deg=round(ea, 3), tilt_max_deg=round(tilt_max[0], 3),
                   hands_moved_mm=moved, model_balance_margin_m=round(margin, 4), held_load_kg=load)
        if out["status"] == "reached":
            out["message"] = (f"posture reached within {eh * 1000:.1f} mm / {ea:.2f} deg" + (f"; the hands moved {moved['left']:.1f} / {moved['right']:.1f} mm "
                              "(left / right)" if keep else ""))
        elif out.get("reason") == "step_cap":
            out["message"] = f"posture not inside the tolerance after {out['steps']} steps: {eh * 1000:.1f} mm / {ea:.2f} deg off"
        return out if keep else AW.tell(out, aw)

    # ---- press
    def _do_press(self, a):
        side, finger = a["hand"], a["finger"]
        h = self.gripped(side)
        if h:
            return self._refuse("press", "HAND_NOT_FREE", f"the {side} hand holds {h}: a press pushes with a straight fingertip, the hand must be empty", holding=h)
        curl = list(S.SHAPES["point"]["open"])
        if finger == "middle":
            curl = [-curl[0], curl[1], curl[2], curl[5], curl[6], curl[3], curl[4]]
        self._run_fingers("press", side, {f"{side}_hand_{n}_joint": c * g for n, c, g in zip(S.FINGER_ORDER, curl, S.CURL_SIGN[side])},
                          shape="point" if finger == "index" else "custom")
        sy = 1.0 if side == "left" else -1.0
        tip = np.array([S.FINGERTIP_X_M, 0.0016 * sy, S.FINGER_Z_M if finger == "index" else -S.FINGER_Z_M])
        axis = np.array(a["axis"])
        p_now, R_now = self.hand_pose(side, tip)
        rv = np.cross(R_now[:, 0], axis)                    # smallest rotation that lays the finger (palm x) along the axis
        sn, cs = float(np.linalg.norm(rv)), float(R_now[:, 0] @ axis)
        if sn < 1e-6:
            Rg = R_now.copy() if cs > 0 else KM.rot_axis(R_now[:, 2], math.pi) @ R_now
        else:
            Rg = KM.rot_axis(rv / sn, math.atan2(sn, cs)) @ R_now
        xyz = np.array(a["xyz"])
        start = xyz - a["standoff_m"] * axis
        joints = self.torso + self.arm[side]
        keep = []
        if self.gripped(OTHER[side]):
            keep = [self._keep_task(OTHER[side])]
            joints = joints + self.arm[OTHER[side]]
        given = "quat_xyzw" in a or "yaw_deg" in a
        Rg0 = self._goal_rotation(side, a, R_now) if given else Rg          # an orientation in the action is taken as it is
        for twist in ((0.0,) if given else S.PRESS_TWISTS_DEG):             # else the finger may be turned about its own axis: the first twist the model can reach is used
            Rg = KM.rot_axis(axis, math.radians(twist)) @ Rg0
            task = self._hand_task(side, start, Rg, local=tip)
            tasks = [task] + keep
            out = self._go("press", tasks, joints, S.PRESS_APPROACH_STEPS, watch=(side,),
                           what=f"the {side} {finger} tip at the standoff point with " + ("the hand orientation asked for" if given else "the finger along the axis"))
            if out["status"] != "refused":
                break
        if out["status"] == "refused":
            return out
        steps = out["steps"]
        if out["status"] != "reached" and (out.get("reason") in ("goal_inside", "in_the_way") or out.get("pos_err_mm", 1e9) > S.PRESS_APPROACH_OK_M * 1000):      # a
            # way that ended short of the standoff point (its pos_err_mm is that of the nearer place it went to): the stroke would run beside the key
            out.update(travel_m=0.0, peak_force_n=0.0, retracted=False, phase="approach")
            return out
        # the stroke
        flinks = [self.si[l] for l in self.finger_links[side][finger]]
        p_start, _ = self.hand_pose(side, tip)
        lead_goal = p_start.copy()
        st = {"touch": None, "peak": 0.0, "travel": 0.0, "depth": 0.0, "stop": None, "still": 0, "last": 0.0, "met": None}
        limit = a["standoff_m"] + a["depth_m"] + S.PRESS_EXTRA_TRAVEL_M

        def push_force():
            return float(-(self.RA.T @ self.f_net[flinks].sum(0)) @ axis)

        task2 = _Task(side, tip, p_start, Rg, p_start + limit * axis, Rg)
        adv = [0.0]

        def ref(t, s):
            if t is not task2:
                return t.p1, t.R1
            return p_start + adv[0] * axis, Rg

        rows, cmd = [], [None]                              # diagnosis (RUA_BODY_TRACE_DIR): the stroke and the hold step by step

        def row(phase):
            if TRACE.on():
                pm_, _ = self.hand_pose(side, tip)
                par = self._arm_partner(side)
                rows.append({"phase": phase, "push_n": round(push_force(), 2), "push_raw_n": round(float(-(self.RA.T @ self.f_raw[0][flinks].sum(0)) @ axis), 2),
                             "arm_n": round(float(np.linalg.norm(self.ext_force(side, None))), 2),
                             "travel_mm": round(float((pm_ - p_start) @ axis) * 1e3, 3),
                             "lead_mm": round((adv[0] - float((pm_ - p_start) @ axis)) * 1e3, 3) if phase == "stroke" else None, "cmd_n": cmd[0],
                             "on": None if par is None else [par[0], par[1]],
                             "dq": [round(float(self.tgt[self.J[n]] - self.q[self.J[n]]), 4) for n in joints]})

        def tick(k, s):
            pm, _ = self.hand_pose(side, tip)
            st["travel"] = float((pm - p_start) @ axis)
            f = push_force()
            st["peak"] = max(st["peak"], f)
            st["f"] = f
            row("stroke")
            if st["touch"] is None and f > S.PRESS_TOUCH_N:
                st["touch"] = st["travel"]
            st["depth"] = 0.0 if st["touch"] is None else st["travel"] - st["touch"]
            if f > S.PRESS_TOUCH_N:                          # what the pressing arm touches, by name (the last physics step with a push)
                st["met"] = self._arm_partner(side) or st["met"]
            if f >= a["force_n"]:
                st["stop"] = "force"
                return ("contact", None, "")
            if st["touch"] is not None and st["depth"] >= a["depth_m"]:
                st["stop"] = "depth"
                return ("contact", None, "")
            if st["travel"] >= limit:
                st["stop"] = "end"
                return ("no_contact", None, "")
            # full speed up to PRESS_NEAR_M before the face point, slowly from there until the first touch (a stiff face is an impact
            # that grows with the speed, 12-19), then at the touch speed
            near = st["touch"] is None and adv[0] >= a["standoff_m"] - S.PRESS_NEAR_M
            step = S.PRESS_STEP_M * (S.PRESS_NEAR_SLOWDOWN if near else 1.0 if st["touch"] is None else S.PRESS_TOUCH_SLOWDOWN)
            adv[0] = min(adv[0] + step, st["travel"] + S.PRESS_LEAD_MAX_M, limit + 0.002)
            st["still"] = st["still"] + 1 if st["travel"] - st["last"] < 1e-5 else 0
            st["last"] = max(st["last"], st["travel"])
            if st["still"] >= 120:
                st["stop"] = "stall"
                return ("stopped", "no_progress", "")
            return None

        tasks2 = [task2] + tasks[1:]
        o2 = self._servo("press", tasks2, joints, int(limit / (S.PRESS_STEP_M * min(S.PRESS_TOUCH_SLOWDOWN, S.PRESS_NEAR_SLOWDOWN))) + 240, watch=(side,), contact_free=(side,), on_tick=tick,
                         ref_fn=ref, free_run=True)
        steps += o2["steps"]
        status, reason = o2["status"], o2.get("reason")
        hold_n = int(round(a.get("hold_s", 0.0) / self.dt))
        f_hold = []
        tip_moved = None
        if hold_n:
            # The hold: the stroke's joint targets lead the fingertip by up to PRESS_LEAD_MAX_M - a point inside the pressed
            # face, and the position drives would keep pushing with stiffness x that lead for the whole hold.  So the targets go back
            # to the measured joints (the drives hold the pose the stroke ended in, no push of their own) and, when the stroke ended on
            # force or on a stall, the push is made by force: force_n along the axis, closed on the measured tip force
            # (_twohand/forcehold.py: Isaac Lab's operational-space controller in its contact-force mode), as feed-forward efforts of
            # the joints the stroke used.  Through such a hold the targets keep following the measured joints (PRESS_HOLD_FOLLOW of the
            # difference each physics step): what the finger was compressed by at the touch would otherwise stay in the held push.
            # After a stop on depth the pose the stroke ended in is held as it is.
            ids = [self.J[n] for n in joints]
            self.tgt[ids] = np.clip(self.q[ids], self.lo[ids], self.hi[ids])
            fh = ForceHold(axis, a["force_n"], S.PRESS_HOLD_GAIN, S.PRESS_TOUCH_N, S.PRESS_HOLD_INTEGRAL) if st["stop"] in ("force", "stall") else None
            p_hold0, _ = self.hand_pose(side, tip)
            for i_ in range(hold_n):
                if fh is not None:
                    ff = np.zeros(len(self.tgt))
                    # the tip force is a mean of CONTACT_MEAN_STEPS physics steps: until the first touch's impact has left it, force_n alone
                    ff[ids] = fh.efforts(self._jac(self.qdict(), [task2], joints)[:3], None if i_ < S.CONTACT_MEAN_STEPS else max(0.0, push_force()) * axis)
                    self.tau_ff = ff
                    cmd[0] = round(fh.commanded_n, 2)
                self._step()
                f_hold.append(push_force())
                st["peak"] = max(st["peak"], f_hold[-1])
                if fh is not None:                          # the targets follow the measured joints: the drives keep no push of their own
                    self.tgt[ids] = np.clip(self.tgt[ids] + S.PRESS_HOLD_FOLLOW * (self.q[ids] - self.tgt[ids]), self.lo[ids], self.hi[ids])
                row("hold")
            self.tau_ff = None
            tip_moved = float((self.hand_pose(side, tip)[0] - p_hold0) @ axis)
        steps += hold_n
        TRACE.dump("g1d_press", rows, action=a, stop=st["stop"])
        pm, _ = self.hand_pose(side, tip)
        travel = float((pm - p_start) @ axis)
        back = _Task(side, tip, pm, self.hand_pose(side, tip)[1], p_start, Rg)
        o3 = self._go("press", [back] + tasks[1:], joints, S.PRESS_APPROACH_STEPS, watch=(side,), contact_free=(side,), what="the way back to the standoff point", look=False)
        steps += o3["steps"]
        msg = {"force": f"the tip force reached {st['peak']:.1f} N (force_n {a['force_n']:g}) after {st['depth'] * 1000:.1f} mm of pressed travel",
               "depth": f"pressed {st['depth'] * 1000:.1f} mm past first touch (depth_m {a['depth_m'] * 1000:g} mm), peak tip force {st['peak']:.1f} N",
               "end": f"nothing met within {limit * 1000:.0f} mm of travel", "stall": f"the tip stopped advancing after {travel * 1000:.1f} mm, peak tip force {st['peak']:.1f} N",
               None: o2.get("message", "")}[st["stop"]]
        met = st["met"]
        if met is not None and st["stop"] in ("force", "depth", "stall"):
            msg += f"; touched: {met[0]} on {met[1]}"
        out = self._outcome("press", status, steps, reason=reason, message=msg, travel_m=round(travel, 4), depth_m=round(st["depth"], 4),
                            peak_force_n=round(st["peak"], 2), hold_force_n=round(float(np.mean(f_hold)), 2) if f_hold else None,
                            hold_peak_n=round(float(np.max(f_hold)), 2) if f_hold else None,
                            hold_end_n=round(float(f_hold[-1]), 2) if f_hold else None,
                            hold_tip_moved_mm=None if tip_moved is None else round(tip_moved * 1e3, 2),
                            touch_force_n=round(st["f"], 2) if st["stop"] in ("force", "depth", "stall") and "f" in st else None,
                            stop=st["stop"], retracted=bool(o3["status"] == "reached"), finger=finger, orientation="given" if given else "chosen",
                            finger_to_axis_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, float(Rg[:, 0] @ axis))))), 1),
                            touched=None if met is None else {"link": met[0], "object": met[1], "at": met[2]})
        if st["stop"] is None:                              # the stroke was ended by the contact rule (another link than the pressing arm): say which
            for k_ in ("contact_by", "contact_on", "contact_with", "contact_at", "contact_value", "contact_force_n", "contact_limit", "robot_gives", "touching"):
                if k_ in o2:
                    out[k_] = o2[k_]
        return out

    # ---- turn
    def _do_turn(self, a):
        g0 = self.grip_centre(a["hand"])                    # how far the line it turns about lies from the grip point
        off = float(np.linalg.norm(np.cross(np.array(a["axis"]), g0 - np.array(a["center"])))) if "center" in a else 0.0
        if a.get("regrip") and not (off > S.REGRIP_FIXED_OFF_M and self.on_fixed(a["hand"])):     # more than one grip's reach (regrip.py)
            return regrip.turn(self, a, _Task)              # (a door's bar comes along with the hand, letting go of it gains nothing: one grip's turn is made)
        side = a["hand"]
        if regrip.TF.on() and not a.get("_rest"):          # HOST2_TURN_TO_FREE: the last degrees of a cap's thread belong to the turn that asked for them
            return regrip.TF.plain(self, a, self.gripped(side), lambda b: self._do_turn(dict(b, _rest=True)))
        axis = np.array(a["axis"])
        p0, R0 = self.hand_pose(side)
        c = np.array(a["center"]) if "center" in a else self.turn_centre(side) if str(self.gripped(side) or "").endswith("_cap") else p0.copy()
        ang = math.radians(a["angle_deg"])
        n_path = max(1, int(math.ceil(abs(a["angle_deg"]) / (a["speed_deg_s"] * self.dt))))
        if self.on_fixed(side) or self.gripped(side):       # what is held goes round at a held thing's speed at most
            n_path = max(n_path, int(math.ceil(abs(ang) * off / (S.HELD_V_MS * self.dt))))
        task = _Task(side, self.grasp_local, p0, R0, c + KM.rot_axis(axis, ang) @ (p0 - c), KM.rot_axis(axis, ang) @ R0)

        def ref(t, s):
            Rs = KM.rot_axis(axis, s * ang)
            return c + Rs @ (p0 - c), Rs @ R0

        st = {"turned": 0.0, "Rprev": R0.copy()}
        shut_at = regrip.TC.begin(self, side, self.gripped(side), math.copysign(1.0, ang) * float(axis[2]) / float(np.linalg.norm(axis)), S.HOLD_FINGER_N)      # 12-25 (HOST2_TURN_TO_CLOSED); None: as before

        def tick(k, s):
            _, Rm = self.hand_pose(side)
            st["turned"] += KM.step_about(Rm @ st["Rprev"].T, axis)
            st["Rprev"] = Rm
            if shut_at is not None and shut_at.gone():
                return ("stopped", *shut_at.END)
            pr, _ = ref(task, s)
            if float(np.linalg.norm(self.hand_pose(side)[0] - pr)) > S.TURN_ARC_TOL_M:
                return ("stopped", "no_progress", f"the grasp point is more than {S.TURN_ARC_TOL_M * 1000:.0f} mm off the commanded arc")
            lag = abs(math.degrees(s * ang - st["turned"]))
            at_lip = getattr(self, "lip_watch", None)       # HOST2_POUR_LIP: a pour's turn ends once, where what the vessel holds stands at its lip
            if at_lip is not None and at_lip(lag):
                return ("stopped", "liquid_at_lip", "what it holds stands at the lip")
            if lag > S.TURN_LAG_DEG:
                ends = [n for n in self.arm[side] if self.q[self.J[n]] <= self.lo[self.J[n]] + S.JOINT_END_RAD or self.q[self.J[n]] >= self.hi[self.J[n]] - S.JOINT_END_RAD]
                return ("stopped", "joint_limit" if ends else "no_progress",
                        f"the hand is {lag:.0f} deg behind the commanded turn" + (f"; joint at the end of its range: {', '.join(ends)}" if ends else ""))
            return None

        joints = list(self.arm[side])
        arc = abs(ang) * float(np.linalg.norm(np.cross(axis, p0 - c)))
        Q, s_ok = self._plan([task], joints, self.qdict(self.tgt), turn_small.arc(self, side, axis, c, ang, ref), m=max(2, int(math.ceil(abs(a["angle_deg"]) / S.PLAN_STEP_DEG)), int(math.ceil(arc / S.PLAN_STEP_M))))
        if s_ok < 1.0:                                      # the same arc with the elbow giving way, before the turn is refused
            Q2, s2 = regrip.arc_path(self, side, task, axis, c, ang)
            Q, s_ok = (Q2, s2) if s2 > s_ok else (Q, s_ok)
        tasks = [task]
        if s_ok < 1.0:                                      # what the arm alone does not get round, column and waist help with, as in move (a door's bar about its hinge:
            joints2 = self.torso + joints                   # 20 -> 76, 15 -> 35 deg; valves 0 -> 36 .. 86, pours 16 -> 60, on the robot model); the other hand's grip is kept where it is
            tasks2 = [task] + ([self._keep_task(OTHER[side])] if self.gripped(OTHER[side]) else [])
            joints2 += self.arm[OTHER[side]] if len(tasks2) > 1 else []
            m2 = max(2, int(math.ceil(abs(a["angle_deg"]) / S.PLAN_STEP_DEG)), int(math.ceil(arc / S.PLAN_STEP_M)))
            Q2, s2 = self._plan(tasks2, joints2, self.qdict(self.tgt), lambda t, s: ref(t, s) if t is task else t.ref(s), m=m2)
            if s2 > s_ok + 1e-9:
                Q, s_ok, joints, tasks = Q2, s2, joints2, tasks2
        from . import led as LED
        plain, own = (Q, s_ok, joints, tasks), None
        if LED.on():                                        # HOST2_TURN_LED: the same arc, planned toward a joint solution of its far end, and clear of the other arm
            from . import leafway as LW                     # what goes round with the hand, a door's leaf, against head and trunk
            swing = off > S.REGRIP_FIXED_OFF_M and not self.gripped(side)      # (a leaf's swing only: a pour gained 1.6 deg by it and paid with 63 deg of the waist, the idle arm out over the bench: an earlier check)
            leaf = LW.in_hand(self, side, axis, c, ang) if swing else None
            told = self.__dict__.get("_led_told")
            kept = LED.recall(self, side, task, axis, c, ang)
            if kept:
                Q, s_ok, joints, tasks = kept
            elif swing:
                Q, s_ok, joints, tasks, own = LED.longer(self, side, task, ref, max(2, int(math.ceil(abs(a["angle_deg"]) / S.PLAN_STEP_DEG)), int(math.ceil(arc / S.PLAN_STEP_M))), (Q, s_ok, joints, tasks),
                                                         swing=True, leaf=leaf)
                more = LED.told_more(self, side, task, axis, c, ang, told, s_ok) if s_ok < 1.0 else None      # HOST2_HELD_ASKED: no less than the closing was told
                if more:
                    Q, s_ok, joints, tasks, own = *more, None
                if s_ok < 1.0:
                    LED.remember(self, side, axis, c, ang, (Q, s_ok, joints, tasks))
        was = (Q, s_ok, joints, tasks, own)
        from . import turn_room as TR
        if TR.on() and not (off > S.REGRIP_FIXED_OFF_M and self.on_fixed(side)):      # HOST2_ARM_ROOM: of the arm's ways round with the hand the one on which elbow, head and trunk have room (a door's bar: not looked at)
            Q, s_ok, joints, tasks = TR.clearer(self, side, task, ref, max(2, int(math.ceil(abs(a["angle_deg"]) / S.PLAN_STEP_DEG)), int(math.ceil(arc / S.PLAN_STEP_M))),
                                                (Q, s_ok, joints, tasks), a["angle_deg"])
            if LED.on() and Q is not was[0]:                # (that way looks at elbow, head and trunk; here the turning hand against the robot itself; the one of before when that ends it earlier)
                Q, s_ok, joints, tasks, own = LED.again(self, side, (Q, s_ok, joints, tasks), leaf)
                Q, s_ok, joints, tasks, own = was if own and s_ok < was[1] else (Q, s_ok, joints, tasks, own)
            if s_ok < 1.0 and Q is not plain[0]:
                LED.remember(self, side, axis, c, ang, (Q, s_ok, joints, tasks))
        if getattr(self, "only_ask", False):                # (HOST2_HELD_ASKED; bodies.py goes_now): the turn's own plan, asked before anything moves
            if LED.on() and leaf is not None:
                LED.remember(self, side, axis, c, ang, (Q, s_ok, joints, tasks))
                self._led_told["asked"] = True
            return dict(self._outcome("turn", "asked", 0), reachable_deg=s_ok * a["angle_deg"])
        self_met = f"the {side} hand would meet the robot's own {own}" if own else None
        if s_ok < 1.0 <= plain[1]:                          # (the joints have the whole way, but on it the hand meets the robot itself: made as far as it is free, not refused)
            part = math.copysign(math.floor(abs(s_ok * a["angle_deg"])), a["angle_deg"])
            if not a.get("_led_part") and abs(part) >= S.PLAN_STEP_DEG:
                out = self._do_turn(dict(a, angle_deg=part, _led_part=True))
                if out["status"] == "reached":
                    out.update(status="stopped", reason="in_the_way" if own else "joint_limit",
                               message=f"turned {out['turned_deg']:.1f} of {a['angle_deg']:g} deg: on from there " + (self_met or f"the {side} arm comes to the end of a joint"))
                return dict(out, commanded_deg=a["angle_deg"], **({"own_part": own} if own else {}))
        if s_ok < 1.0:
            return self._refuse("turn", "IK_UNREACHABLE", (f"{self_met} after {abs(s_ok * a['angle_deg']):.0f} deg of that turn from this pose, not " if own else
                                f"the {side} arm's joints, with column and waist, allow {s_ok * a['angle_deg']:.0f} deg of that turn from this pose, not ") + f"{a['angle_deg']:g} deg",
                                reachable_deg=round(s_ok * a["angle_deg"], 1), **({"own_part": own} if own else {}))
        from . import idle as IA                            # HOST2_IDLE_ARM: the empty other arm comes in before the leaf meets it
        came = IA.comes_in(self, side, joints, Q, s_ok, leaf) if IA.on() and LED.on() and leaf is not None else None
        out = self._servo("turn", tasks, joints, a["max_steps"], watch=(side,) if joints == self.arm[side] else SIDES, path=Q, on_tick=tick,
                          ref_fn=lambda t, s: ref(t, s) if t is task else t.ref(s),
                          n_path=self._timing([], joints, Q, (1.0, 1.0), min_total=n_path))
        if came:
            out["idle_arm"] = came
        if shut_at is not None and out.get("reason") == shut_at.END[0]:      # (the thread ended it, nothing that was met: as asked)
            out.update(status="reached", reason=None, **shut_at.said())
        turned = math.degrees(st["turned"])
        at_end = [n for n in joints if self.q[self.J[n]] <= self.lo[self.J[n]] + S.JOINT_END_RAD or self.q[self.J[n]] >= self.hi[self.J[n]] - S.JOINT_END_RAD]
        out.update(turned_deg=round(turned, 2), commanded_deg=a["angle_deg"], joints_at_end=at_end, axis_off_m=round(off, 3),
                   wrist_deg={n.replace(f"{side}_", ""): round(math.degrees(self.q[self.J[n]]), 1) for n in self.arm[side][4:]})
        if out["status"] != "reached":
            out["message"] = (out.get("message", "") + f"; turned {turned:.1f} of {a['angle_deg']:g} deg").lstrip("; ")
        else:
            out["message"] = f"turned {turned:.1f} deg (commanded {a['angle_deg']:g})"
        return out

    # ---- base
    def _do_base(self, a):
        name = a["station"]
        if name not in self.stations:
            return self._refuse("base", "UNKNOWN_STATION", f"no station {name!r} (stations: {sorted(self.stations)})")
        st = self.stations[name]
        if "u_range" in st and not st["u_range"][0] - 1e-9 <= a["u_m"] <= st["u_range"][1] + 1e-9:
            return self._refuse("base", "OUT_OF_RANGE", f"u_m {a['u_m']:g} is outside the station's line {list(st['u_range'])}")
        if a.get("keep_hands"):                               # HOST2_BASE_KEEP: the hands stay where they are in the room, nothing is folded
            from . import basekeep as BK
            f = np.array([math.cos(st["facing_yaw"]), math.sin(st["facing_yaw"])])
            out = BK.run(self, a, np.array(st["origin_xy"], float) + a["u_m"] * np.array(st["direction_xy"], float) - (a.get("v_m", S.BASE_V_DEFAULT_M) + S.CHASSIS_FRONT_X_M) * f,
                         st["facing_yaw"] + math.radians(a.get("yaw_deg", 0.0)))
            if out["status"] == "refused":
                return out
            self.station = name
            u, vv, yy = self._station_coords(name)
            out.update(station=name, u_m=round(u, 4), v_m=round(vv, 4), yaw_deg=round(yy, 3), mode=self.base_mode, holding={s_: self.holding(s_) for s_ in SIDES})
            return out
        fold = AW.fold(self)                                  # the arms come in and the torso upright by themselves (what tuck and posture do); None: nothing to do
        if fold is not None and not fold["done"] and self.arms_clear():
            return self._refuse("base", "ARMS_NOT_CLEAR", f"the torso did not come upright: {fold['message']}")
        if not self.arms_clear():
            far, what = self.arms_out()
            return self._refuse("base", "ARMS_NOT_CLEAR", ("" if fold is None else f"the arms did not come in: {fold['message']}. ") + "the base does not move unless both arms are in the carry pose (tuck): every arm and hand link inside the "
                                f"chassis outline (+ {S.ARMS_CLEAR_MARGIN_M * 1000:.0f} mm); now the {what} is {far * 1000:.0f} mm outside it",
                                arms_out_mm=round(far * 1000, 1), arms_out_at=what)
        v = a.get("v_m", S.BASE_V_DEFAULT_M)
        o, d = np.array(st["origin_xy"], float), np.array(st["direction_xy"], float)
        f = np.array([math.cos(st["facing_yaw"]), math.sin(st["facing_yaw"])])
        goal_xy = o + a["u_m"] * d - (v + S.CHASSIS_FRONT_X_M) * f
        goal_yaw = st["facing_yaw"] + math.radians(a.get("yaw_deg", 0.0))
        lane = S.BASE_LANE_V_M
        if getattr(self, "base_place", False) and self.carried:
            out = self._place(goal_xy, goal_yaw)
            if out["status"] == "refused":                    # set into something: it stands where it stood, at the station it stood at
                return out
        elif self.base_mode == "relocate":
            out = self._relocate(goal_xy, goal_yaw)
        elif self.carried:
            # way-points as for driving (a differential base turns on the spot): straight back to the lane, the point on the lane behind
            # the goal, straight in
            legs = []
            if self.station in self.stations:
                _, v0, _ = self._station_coords(self.station)
                if v0 < lane:
                    st0 = self.stations[self.station]
                    legs.append(self.root_p[:2] - (lane - v0) * np.array([math.cos(st0["facing_yaw"]), math.sin(st0["facing_yaw"])]))
            if v < lane:
                legs.append(o + a["u_m"] * d - (lane + S.CHASSIS_FRONT_X_M) * f)
            legs.append(goal_xy)
            out = self._drive(legs, goal_yaw)
        elif self.base_mode == "glide":
            # way-points as for driving: straight back to the lane, along the lane, the turn on the lane, straight in
            # way-points as for driving: straight back to the lane, along the lane, the turn on the lane, straight in
            legs, yaw0 = [], self.yaw
            if self.station in self.stations:
                _, v0, _ = self._station_coords(self.station)
                if v0 < lane:
                    st0 = self.stations[self.station]
                    legs.append((self.root_p[:2] - (lane - v0) * np.array([math.cos(st0["facing_yaw"]), math.sin(st0["facing_yaw"])]), yaw0))
            behind = o + a["u_m"] * d - (max(lane, v) + S.CHASSIS_FRONT_X_M) * f
            legs += [(behind, yaw0), (behind, goal_yaw), (goal_xy, goal_yaw)]
            out = self._glide(legs)
        else:
            # way-points: straight back from the present station's line to the lane, along the lane to the point behind the goal,
            # straight in.  The chassis turns only on the lane (its corners need the room).
            legs = []
            if self.station in self.stations:
                _, v0, _ = self._station_coords(self.station)
                if v0 < lane:
                    st0 = self.stations[self.station]
                    legs.append(self.root_p[:2] - (lane - v0) * np.array([math.cos(st0["facing_yaw"]), math.sin(st0["facing_yaw"])]))
            if v < lane:
                legs.append(o + a["u_m"] * d - (lane + S.CHASSIS_FRONT_X_M) * f)
            legs.append(goal_xy)
            out = self._drive(legs, goal_yaw)
        self.station = name
        u, vv, yy = self._station_coords(name)
        out.update(station=name, u_m=round(u, 4), v_m=round(vv, 4), yaw_deg=round(yy, 3), mode=self.base_mode,
                   holding={s_: self.holding(s_) for s_ in SIDES})
        return out

    def _wrap(self, x):
        return (x + math.pi) % (2 * math.pi) - math.pi

    def _drive(self, legs, goal_yaw):
        """Differential drive closed on the base's true pose.  Each leg: turn on the spot towards the way-point (or away from it and
        drive backwards, whichever is the smaller turn), drive the straight line to it; after the last leg turn to the goal yaw;
        then the brake."""
        C_R, C_T = S.WHEEL_RADIUS_M, S.WHEEL_TRACK_M
        vmax, wmax = self.base_speed or (S.BASE_V_MAX_MS, math.radians(S.BASE_W_MAX_DEGS))
        acc, wacc = S.BASE_ACC_MS2, math.radians(S.BASE_WACC_DEGS2)
        carried = self.carried
        if carried:                                    # vendor robots/sysid/g1d.py: the real base's acceleration / deceleration
            acc, wacc = S.BASE_LIN_DEC_MS2 * 0.5, S.BASE_ANG_DEC_RADS2 * 0.5      # planning the slow-down: half the deceleration
        goal_xy = np.asarray(legs[-1], float)
        self.brake(False)
        st = {"v": 0.0, "w": 0.0, "steps": 0, "tilt": 0.0}
        cap = int(S.BASE_TIMEOUT_S / self.dt)
        status, reason, msg = "reached", None, ""
        log = []
        held = {s: self.gripped(s) for s in SIDES}
        f0 = {s: self.ext_force(s, held[s]) for s in SIDES}
        c0 = self._contact_start(held)
        cinfo = {}

        def run(kind, target, line=None, rev=False):
            """kind 'turn': target = yaw; kind 'drive': target = point, along `line`.  Returns a stop (status, reason, msg) or None."""
            quiet, k0 = 0, st["steps"]
            best, best_k = 1e9, st["steps"]
            while st["steps"] < cap:
                xy = self.root_p[:2]
                if kind == "drive":
                    along = float((target - xy) @ line)
                    cross = float(line[0] * (xy[1] - target[1]) - line[1] * (xy[0] - target[0]))      # + = left of the line
                    head = self._wrap(math.atan2(line[1], line[0]) + (math.pi if rev else 0.0))
                    he = self._wrap(head - self.yaw)
                    v_cap = min(vmax, math.sqrt(2 * acc * abs(along)) * 0.8 + 0.005)
                    v_line = max(-v_cap, min(v_cap, (S.BASE_NEAR_KP_LIN if carried else 2.5) * along))   # speed along the line (+ = towards the way-point)
                    if abs(along) >= 0.002 and abs(v_line) < S.BASE_V_MIN_MS:     # never slower than the wheels can still move the chassis
                        v_line = math.copysign(S.BASE_V_MIN_MS, along)
                    v_want = -v_line if rev else v_line                           # the chassis's own forward speed: backwards when it faces away
                    sgn = 1.0 if v_line >= 0 else -1.0
                    w_want = max(-wmax, min(wmax, 4.0 * he - 8.0 * cross * sgn * min(1.0, abs(st["v"]) / 0.05)))
                    done = abs(along) < 0.002
                else:
                    ye = self._wrap(target - self.yaw)
                    v_want = 0.0
                    w_cap = min(wmax, math.sqrt(2 * wacc * abs(ye)) * 0.8 + 0.003)
                    w_want = max(-w_cap, min(w_cap, (S.BASE_NEAR_KP_ANG if carried else 3.0) * ye))
                    done = abs(ye) < math.radians(0.2)
                    if not done and abs(w_want) < math.radians(S.BASE_W_MIN_DEGS):
                        w_want = math.copysign(math.radians(S.BASE_W_MIN_DEGS), ye)
                if done:
                    v_want = w_want = 0.0
                if carried:
                    st["v"] = _slew(st["v"], v_want, S.BASE_LIN_ACC_MS2, S.BASE_LIN_DEC_MS2, self.dt)
                    st["w"] = _slew(st["w"], w_want, S.BASE_ANG_ACC_RADS2, S.BASE_ANG_DEC_RADS2, self.dt)
                    self._cmd = [st["v"], st["w"]]
                else:
                    st["v"] += max(-acc * self.dt, min(acc * self.dt, v_want - st["v"]))
                    st["w"] += max(-wacc * self.dt, min(wacc * self.dt, w_want - st["w"]))
                    vl, vr = st["v"] - st["w"] * C_T / 2, st["v"] + st["w"] * C_T / 2
                    self.wheel_v[0] = self.wheel_sign["Left_Wheel_Joint"] * vl / C_R
                    self.wheel_v[1] = self.wheel_sign["Right_Wheel_Joint"] * vr / C_R
                self._step_kept()
                st["steps"] += 1
                st["tilt"] = max(st["tilt"], math.degrees(math.acos(max(-1.0, min(1.0, self.root_R[2, 2])))))
                hit = self._contact_check(c0, f0, held)                  # the contact rule: any link of the robot
                if hit is not None:
                    self._cmd = [0.0, 0.0]
                    self.wheel_v[:] = 0.0
                    if carried:                        # the hold stays where the stop found the base (no pull further into the obstacle)
                        self._hold = [float(self.root_p[0]), float(self.root_p[1]), float(self.yaw)]
                    cinfo.update(hit[1])
                    return ("stopped", "contact", f"while the base {'drove' if kind == 'drive' else 'turned'}: " + hit[0])
                if carried:                            # an obstacle holds the base: no progress for CARRY_STALL_STEPS
                    score = (abs(float((target - self.root_p[:2]) @ line)) if kind == "drive" else abs(self._wrap(target - self.yaw)) * 0.3)
                    if score < best - 1e-3:
                        best, best_k = score, st["steps"]
                    elif st["steps"] - best_k >= S.CARRY_STALL_STEPS and not done:
                        self._cmd = [0.0, 0.0]
                        return ("stopped", "no_progress", f"the base made no progress for {S.CARRY_STALL_STEPS * self.dt:.1f} s while it "
                                f"{'drove' if kind == 'drive' else 'turned'}, {score * 1000:.0f} mm from its way-point: it is held by an obstacle")
                elif st["steps"] % S.BALANCE_EVERY_STEPS == 0:
                    margin, tilt = self.balance()
                    if margin < S.BALANCE_MARGIN_M or tilt > S.BALANCE_TILT_DEG:
                        return ("stopped", "balance", f"balance while driving: margin {margin * 1000:.0f} mm, tilt {tilt:.2f} deg")
                quiet = quiet + 1 if (done and abs(st["v"]) < 1e-3 and abs(st["w"]) < 1e-3) else 0
                if quiet >= 12:
                    break
            log.append((kind, round((st["steps"] - k0) * self.dt, 2)))
            return None

        stop = None
        for wp in legs:
            wp = np.asarray(wp, float)
            dvec = wp - self.root_p[:2]
            dist = float(np.linalg.norm(dvec))
            if dist < 0.004:
                continue
            line = dvec / dist
            line_yaw = math.atan2(line[1], line[0])
            rev = abs(self._wrap(line_yaw - self.yaw)) > math.pi / 2 + 0.05     # forwards unless backwards is clearly the smaller turn
            stop = run("turn", self._wrap(line_yaw + math.pi) if rev else line_yaw) or run("drive", wp, line, rev)
            if stop:
                break
        if not stop:
            stop = run("turn", goal_yaw)
        if stop:
            status, reason, msg = stop
        self.wheel_v[:] = 0.0
        self._cmd = [0.0, 0.0]
        steps = st["steps"]
        if steps >= cap and reason is None:
            status, reason, msg = "stopped", "step_cap", f"the drive did not settle in {S.BASE_TIMEOUT_S:g} s"
        self._step_kept(12)
        self.brake(True)
        self._step_kept(60)
        steps += 72
        err = float(np.linalg.norm(self.root_p[:2] - goal_xy))
        yerr = math.degrees(abs(self._wrap(goal_yaw - self.yaw)))
        if status == "reached" and (err > S.BASE_POS_TOL_M or yerr > S.BASE_YAW_TOL_DEG):
            status, reason = "stopped", "no_progress"
            msg = f"the base stands {err * 1000:.0f} mm / {yerr:.2f} deg from the goal (tolerance {S.BASE_POS_TOL_M * 1000:.0f} mm / {S.BASE_YAW_TOL_DEG:g} deg)"
        if status == "reached":
            msg = (f"the base stands {err * 1000:.1f} mm / {yerr:.2f} deg from the goal" +
                   ("; carried (it hovers, the wheels do not touch the floor)" if carried else "; brake on"))
        return self._outcome("base", status, steps, reason=reason, message=msg, base_err_mm=round(err * 1000, 2), base_yaw_err_deg=round(yerr, 3),
                             tilt_max_deg=round(st["tilt"], 3), phases=log, contact_peak_body_n=round(c0["peak"], 2), **cinfo)

    def _glide(self, legs):
        """The chassis is pushed, not driven: a horizontal force and a torque about the vertical act on the chassis link and make
        the robot's centre of mass follow a ramped velocity profile (x, y, yaw rate) that is closed on the chassis' true pose.  While
        it moves, the wheels' and casters' friction on the floor is off and the caster joints are held at their angles, so the robot
        slides on its six wheels; it stands on them in physics the whole time (it can tip), and everything on it feels the motion.
        Measured on the way here: with the chassis' velocity written every step and the friction on, it tips (13 deg in 0.3 s); with
        its height and attitude written too, a caster that swivels under it kicks it up (9 mm, 1.2 deg).
        legs: [(xy, yaw)], one after the other; then force off, friction back, casters free, brake on."""
        t, r = self._torch, self.robot
        vmax, wmax = S.GLIDE_V_MS, math.radians(S.GLIDE_W_DEGS)
        acc, wacc = S.GLIDE_ACC_MS2, math.radians(S.GLIDE_WACC_DEGS2)
        caster_ids = [i for i, n in enumerate(r.joint_names) if "Caster" in n]
        q_now = _np(r.data.joint_pos)[0]
        for i in caster_ids:
            self.tgt[i] = float(q_now[i])
        r.write_joint_stiffness_to_sim_index(stiffness=S.WHEEL_BRAKE_STIFFNESS, joint_ids=caster_ids)
        root_b, M = self.B["AGV_link"], float(self.mass.sum())
        wrench = r.permanent_wrench_composer
        inert = _np(r.data.body_inertia)[0].reshape(-1, 3, 3).astype(float)
        i_own = float(sum(np.trace(m) for m in inert)) / 2                    # the links' own inertia: at most half the trace about any axis
        gap = {"v": np.zeros(2), "w": 0.0}                                    # the summed speed gaps (what a steady resistance leaves)

        def push(v_des, w_des, a_ff, al_ff):
            d = r.data
            pc, vc = _np(d.body_com_pos_w)[0].astype(float), _np(d.body_com_vel_w)[0].astype(float)
            com = (pc * self.mass[:, None]).sum(0) / M
            v_com = (vc[:, :2] * self.mass[:, None]).sum(0) / M
            rel = pc[:, :2] - com[:2]
            izz = float((self.mass * (rel ** 2).sum(1)).sum()) + i_own
            w_now = float(vc[root_b, 5])
            arm = com[:2] - self.root_p[:2]                                   # the profile is that of the chassis origin
            v_des_com = v_des + w_des * np.array([-arm[1], arm[0]])
            gap["v"] = gap["v"] + (v_des_com - v_com) * self.dt
            gap["w"] += (w_des - w_now) * self.dt
            ki = S.GLIDE_KV ** 2 / 4
            f = M * (a_ff + S.GLIDE_KV * (v_des_com - v_com) + ki * gap["v"])
            tz = izz * (al_ff + S.GLIDE_KV * (w_des - w_now) + ki * gap["w"])
            at = [float(com[0]), float(com[1]), float(pc[root_b, 2])]         # on the chassis link, under the robot's centre of mass
            wrench.set_forces_and_torques_index(forces=t.tensor([[[float(f[0]), float(f[1]), 0.0]]], dtype=t.float32),
                                                torques=t.tensor([[[0.0, 0.0, tz]]], dtype=t.float32),
                                                positions=t.tensor([[at]], dtype=t.float32), body_ids=[root_b], is_global=True)

        cap = int(S.BASE_TIMEOUT_S / self.dt)
        st = {"v": np.zeros(2), "w": 0.0, "steps": 0, "tilt": 0.0, "margin": 1e9}
        status, reason, msg, log = "reached", None, "", []
        self.floor_grip(False)
        held = {s: self.gripped(s) for s in SIDES}
        f0 = {s: self.ext_force(s, held[s]) for s in SIDES}
        c0 = self._contact_start(held)
        cinfo = {}
        for target, yaw_t in legs:
            target = np.asarray(target, float)
            if float(np.linalg.norm(target - self.root_p[:2])) < S.GLIDE_DONE_M and abs(self._wrap(yaw_t - self.yaw)) < math.radians(S.GLIDE_DONE_DEG):
                continue
            quiet, k0, best, best_k = 0, st["steps"], 1e9, st["steps"]
            while st["steps"] < cap:
                e = target - self.root_p[:2]
                dist, ye = float(np.linalg.norm(e)), self._wrap(yaw_t - self.yaw)
                v_cap = min(vmax, math.sqrt(2 * acc * dist) * 0.8 + 0.002, S.GLIDE_KP * dist)
                v_want = e / dist * v_cap if dist > 1e-6 else np.zeros(2)
                w_cap = min(wmax, math.sqrt(2 * wacc * abs(ye)) * 0.8 + 0.002, S.GLIDE_KP * abs(ye))
                w_want = math.copysign(w_cap, ye)
                dv = v_want - st["v"]
                n = float(np.linalg.norm(dv))
                v_old, w_old = st["v"].copy(), st["w"]
                st["v"] = st["v"] + (dv if n <= acc * self.dt else dv * (acc * self.dt / n))
                st["w"] += max(-wacc * self.dt, min(wacc * self.dt, w_want - st["w"]))
                push(st["v"], st["w"], (st["v"] - v_old) / self.dt, (st["w"] - w_old) / self.dt)
                self._step()
                st["steps"] += 1
                st["tilt"] = max(st["tilt"], math.degrees(math.acos(max(-1.0, min(1.0, self.root_R[2, 2])))))
                hit = self._contact_check(c0, f0, held)                  # the contact rule: any link of the robot
                if hit is not None:
                    status, reason, msg = "stopped", "contact", "while the base moved: " + hit[0]
                    cinfo.update(hit[1])
                    break
                if st["steps"] % S.BALANCE_EVERY_STEPS == 0:
                    margin, tilt = self.balance()
                    st["margin"] = min(st["margin"], margin)
                    if margin < S.BALANCE_MARGIN_M or tilt > S.BALANCE_TILT_DEG:
                        status, reason, msg = "stopped", "balance", f"balance while the base moved: margin {margin * 1000:.0f} mm, tilt {tilt:.2f} deg"
                        break
                score = dist + abs(ye) * 0.3
                if score < best - 1e-3:
                    best, best_k = score, st["steps"]
                elif st["steps"] - best_k >= S.GLIDE_STALL_STEPS and (dist > S.BASE_POS_TOL_M or abs(ye) > math.radians(S.BASE_YAW_TOL_DEG)):
                    status, reason, msg = "stopped", "no_progress", (f"the base made no progress for {S.GLIDE_STALL_STEPS * self.dt:.1f} s, {dist * 1000:.0f} mm / "
                                                                     f"{math.degrees(abs(ye)):.1f} deg from its way-point (something is in the way)")
                    break
                quiet = quiet + 1 if (dist < S.GLIDE_DONE_M and abs(ye) < math.radians(S.GLIDE_DONE_DEG)) else 0
                if quiet >= 6:
                    break
            log.append((round(float(np.linalg.norm(target - self.root_p[:2])) * 1000, 2), round((st["steps"] - k0) * self.dt, 2)))
            if reason is not None:
                break
        wrench.set_forces_and_torques_index(forces=t.zeros(1, 1, 3), torques=t.zeros(1, 1, 3), body_ids=[root_b])
        self.floor_grip(True)
        r.write_joint_stiffness_to_sim_index(stiffness=0.0, joint_ids=caster_ids)
        self.brake(True)
        self._step(S.RELOCATE_SETTLE_STEPS)
        steps = st["steps"] + S.RELOCATE_SETTLE_STEPS
        goal_xy, goal_yaw = np.asarray(legs[-1][0], float), legs[-1][1]
        err = float(np.linalg.norm(self.root_p[:2] - goal_xy))
        yerr = math.degrees(abs(self._wrap(goal_yaw - self.yaw)))
        if st["steps"] >= cap and reason is None:
            status, reason, msg = "stopped", "step_cap", f"the base did not arrive in {S.BASE_TIMEOUT_S:g} s"
        if status == "reached" and (err > S.BASE_POS_TOL_M or yerr > S.BASE_YAW_TOL_DEG):
            status, reason = "stopped", "no_progress"
            msg = f"the base stands {err * 1000:.0f} mm / {yerr:.2f} deg from the goal (tolerance {S.BASE_POS_TOL_M * 1000:.0f} mm / {S.BASE_YAW_TOL_DEG:g} deg)"
        if status == "reached":
            msg = f"the base stands {err * 1000:.1f} mm / {yerr:.2f} deg from the goal (pushed along a velocity profile, not driven by its wheels); brake on"
        return self._outcome("base", status, steps, reason=reason, message=msg, base_err_mm=round(err * 1000, 2), base_yaw_err_deg=round(yerr, 3),
                             tilt_max_deg=round(st["tilt"], 3), balance_margin_min_m=round(st["margin"], 4) if st["margin"] < 1e8 else None, legs=log,
                             **cinfo)

    def _relocate(self, goal_xy, goal_yaw):
        """Kinematic relocation: the root pose is written, joints keep their angles.  Not driving; no collision check on the way."""
        t = self._torch
        root = _np(self.robot.data.root_link_pose_w)[0].astype(np.float64).copy()
        root[0], root[1] = goal_xy
        root[3:7] = [0.0, 0.0, math.sin(goal_yaw / 2), math.cos(goal_yaw / 2)]
        self.robot.write_root_pose_to_sim_index(root_pose=t.tensor(root, dtype=t.float32).unsqueeze(0))
        self.robot.write_root_velocity_to_sim_index(root_velocity=t.zeros(1, 6))
        self.brake(True)
        self._step(S.RELOCATE_SETTLE_STEPS)
        err = float(np.linalg.norm(self.root_p[:2] - goal_xy))
        return self._outcome("base", "reached", S.RELOCATE_SETTLE_STEPS, message=f"relocated (not driven); the base stands {err * 1000:.1f} mm from the goal",
                             base_err_mm=round(err * 1000, 2), base_yaw_err_deg=round(math.degrees(abs(self._wrap(goal_yaw - self.yaw))), 3))

    def _settle_and_look(self, held):
        """HOST2_SET_INTO=1: the settling steps after a set-down, and what presses on the robot then: {link, with, force_n, steps}, or None.  The level is
        the one that stops a driven motion (CONTACT_STOP_N), on the mean of the last PRESSED_MEAN_STEPS steps; what the hands hold is left out.  The carried
        base hovers, so a wheel on the floor counts like any other link.  Over what a real base can push at all (BASE_PUSH push_n) it ends at once."""
        grip, last, k = [h for h in held.values() if h], [], 0
        while k < S.RELOCATE_SETTLE_STEPS:
            self._step(1)
            k += 1
            hard = len(self.f_body) and float(np.linalg.norm(self.f_body, axis=1).max()) > S.BASE_PUSH["push_n"]
            if hard or k > S.RELOCATE_SETTLE_STEPS - S.PRESSED_MEAN_STEPS:
                last.append(self._world_pairs(grip))
            if hard and WorldContact.by_link(last[-1]):
                last = last[-1:]
                break
        by = {}
        for pairs in last:
            for link, f in WorldContact.by_link(pairs).items():
                by[link] = by.get(link, 0.0) + np.asarray(f, float) / len(last)
        link = max(by, key=lambda x: float(np.linalg.norm(by[x])), default=None)
        if link is None or float(np.linalg.norm(by[link])) <= S.CONTACT_STOP_N:
            return None
        e = max((e for pairs in last for e in pairs if e["link"] == link), key=lambda e: e["force_n"])
        return {"link": link.replace("_link", "").replace("_Link", ""), "with": self._name(e["other"]), "force_n": round(float(np.linalg.norm(by[link])), 1), "steps": k}

    def _place(self, goal_xy, goal_yaw):
        """The carried base placed at the goal (in training a walk is not driven; rua/host2/room/route.py, setting
        HOST2_WALK_PLACE).  The root pose and the carried base's held pose are set to the goal in one step; what the hands hold is
        moved by the same rigid motion by the scene (self.on_place(root_before, root_after, held) -> what it moved); joints keep
        their angles and targets; then RELOCATE_SETTLE_STEPS physics steps with the base carried as always.  Not driving: no path,
        no contact rule on the way."""
        t = self._torch
        root0 = _np(self.robot.data.root_link_pose_w)[0].astype(np.float64).copy()
        root = root0.copy()
        root[0], root[1] = float(goal_xy[0]), float(goal_xy[1])
        root[3:7] = [0.0, 0.0, math.sin(goal_yaw / 2), math.cos(goal_yaw / 2)]
        held = {s_: self.gripped(s_) for s_ in SIDES}
        self.robot.write_root_pose_to_sim_index(root_pose=t.tensor(root, dtype=t.float32).unsqueeze(0))
        self.robot.write_root_velocity_to_sim_index(root_velocity=t.zeros(1, 6))
        fn = getattr(self, "on_place", None)
        moved = fn(root0, root, held) if fn is not None else None
        stood = list(self._hold) if getattr(self, "_hold", None) else None
        self._hold, self._cmd = [float(root[0]), float(root[1]), float(goal_yaw)], [0.0, 0.0]
        if os.environ.get("HOST2_SET_INTO", "0") == "1":      # 12-23 carry_pose
            hit = self._settle_and_look(held)
            if hit is not None:
                n = hit.pop("steps")
                self.robot.write_root_pose_to_sim_index(root_pose=t.tensor(root0, dtype=t.float32).unsqueeze(0))
                self.robot.write_root_velocity_to_sim_index(root_velocity=t.zeros(1, 6))
                if fn is not None:
                    fn(root, root0, held)
                self._hold, self._cmd = stood or [float(root0[0]), float(root0[1]), math.atan2(2 * (root0[6] * root0[5] + root0[3] * root0[4]), 1 - 2 * (root0[4] ** 2 + root0[5] ** 2))], [0.0, 0.0]
                self._step(S.RELOCATE_SETTLE_STEPS)
                return self._outcome("base", "refused", n + S.RELOCATE_SETTLE_STEPS, reason="SET_INTO", set_into=hit,
                                     message=f"refused, set into {hit['with']}: there the {hit['link']} presses on it with {hit['force_n']:.0f} N (level {S.CONTACT_STOP_N:g} N); the robot stands where it stood")
        else:
            self._step(S.RELOCATE_SETTLE_STEPS)
        err = float(np.linalg.norm(self.root_p[:2] - np.asarray(goal_xy, float)))
        return self._outcome("base", "reached", S.RELOCATE_SETTLE_STEPS, message=f"placed (not driven); the base stands {err * 1000:.1f} mm from the goal",
                             base_err_mm=round(err * 1000, 2), base_yaw_err_deg=round(math.degrees(abs(self._wrap(goal_yaw - self.yaw))), 3),
                             placed=True, moved_with=moved, held_before=held)

    # ---- the rest
    def thumb_stroke(self, side, n):
        """The hand's thumb pushes on what it touches and comes back (12-21 body2, what actuate does with this hand): over n physics
        steps the targets of thumb_1 and thumb_2 go spec.thumb_press_rad() further towards closed and back (half a sine), the index and
        middle fingers keep their targets.  -> {thumb_peak_n, gripped_before, gripped_after, steps}."""
        J = [self.J[f"{side}_hand_thumb_{k}_joint"] for k in (1, 2)]
        sg = np.array([S.CURL_SIGN[side][1], S.CURL_SIGN[side][2]])
        t0 = self.tgt[J].copy()
        g0, peak = self.gripped(side), 0.0
        n, far = max(2, int(n)), S.thumb_press_rad()
        for k in range(n):
            x = math.sin(math.pi * (k + 1) / n)
            self.tgt[J] = np.clip(t0 + x * far * sg, self.lo[J], self.hi[J])
            self._step()
            peak = max(peak, self.finger_force(side)["thumb"])
        self.tgt[J] = t0
        return {"thumb_peak_n": round(peak, 2), "gripped_before": g0, "gripped_after": self.gripped(side), "steps": n}

    def _do_actuate(self, a):
        """The held tool's mechanism: the thumb stroke of thumb_stroke for ACTUATE_STEPS.  This session alone has no tool rule: what
        the stroke did to the tool is the scene's to say (the host's tool rule); here actuated is false."""
        r = self.thumb_stroke(a["hand"], S.ACTUATE_STEPS)
        return self._outcome("actuate", "reached", r["steps"], message=f"thumb stroke made (peak {r['thumb_peak_n']:.1f} N on the thumb); "
                             "no tool rule in this scene: nothing was actuated", actuated=False, thumb_stroke=r)

    def _do_hold(self, a):
        self._step(a["steps"])
        return self._outcome("hold", "reached", a["steps"], message=f"held {a['steps']} steps")

    def _do_done(self, a):
        n = int(round(S.DONE_HOLD_S / self.dt))
        self._step(n)
        self.finished = True
        return self._outcome("done", "done", n, message="done: held still, the episode is over")


from . import armfast as _AF  # noqa: E402 - 12-23: HOST2_ARM_FAST

_AF.install(Session, KM)
