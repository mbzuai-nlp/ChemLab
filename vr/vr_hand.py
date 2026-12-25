"""Physics hands for virtual reality (Isaac Sim 6.0.1, Quest 3 Touch controllers over OpenXR), used by start_vr.py.

Everything goes through PhysX; nothing is moved or attached by rule:
  * per controller: a KINEMATIC anchor (/World/VRHand/<hand>_anchor, no collider) is the controller's grip pose; a
    free D6 joint with a force-limited spring/damper on all six axes (a human arm: max 200 N, wrist max 8 N m) pulls the
    DYNAMIC hand body (/World/VRHand/<hand>: a 2.5 cm palm sphere with a collider, 0.45 kg, its weight carried by the
    arm) towards it. So the hand cannot pass through doors/walls and can push things, with a human force limit;
  * squeeze > 0.7: PhysX overlap query (3.5..6.5 cm from the palm centre) -> nearest dynamic rigid body or articulation
    link (static and kinematic bodies are skipped); a fixed joint (session layer) ties palm and body where they are.
    Heavy things sag or cannot be lifted, doors and drawers move only along their own joints and stop at their limits;
  * squeeze < 0.3: the fixed joint is deleted, the body keeps its PhysX velocity (it can fall, roll, be thrown);
  * if the hand is pulled more than 0.35 m away from the controller while holding (spring at its force limit, e.g. a
    door at its stop, or something too heavy) the hand lets go ("slipped") - the joint is removed, nothing is teleported;
  * when the hand is more than 0.6 m from the controller (start, teleport, palm stuck behind a table) its collider goes
    off and the spring pulls it back through everything; the collider comes back once the palm is at the controller
    and the spot is free (nothing else is ever moved or switched off);
  * a screw cap comes off by turning it counter-clockwise by 450 degrees, in as many grips as you like (class CapThreads);
  * Isaac's own XR "grab"/"move" tools (edit tools that move the hit prim's transform, ignoring physics) are switched
    off for /World with their documented per-prim switch xr:disable_grab = true (session layer); teleport, navigation,
    turning, the menu and the selection beam stay as they are.
Numbers (approximate, for an adult): one-hand pull/hold force about 200 N (~20 kgf; hand-grip dynamometer values are
300-500 N, a sustained one-hand pull is lower), wrist torque about 8 N m. The spring (1500 N/m, 15 N m/rad) is a
controller-hand impedance, critically damped for the grabbed body's mass.
"""
import json
import math
import time

import carb
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HAND_ROOT = "/World/VRHand"
HANDS = ("left", "right")
SQUEEZE_ON, SQUEEZE_OFF = 0.7, 0.3
GRAB_RADII = (0.035, 0.05, 0.065)          # m from the palm centre (palm radius 2.5 cm), smallest first -> nearest wins
HAND_RADIUS, HAND_MASS = 0.025, 0.45        # m, kg (palm sphere; an adult hand is ~0.4-0.5 kg)
GHOST_DIST = 0.6                            # m: hand this far from the controller (teleport) -> collider off, put back
LIN_K, LIN_FMAX = 1500.0, 200.0             # N/m, N
ANG_K, ANG_TMAX = 15.0, 8.0                 # N m/rad, N m
SLIP_DIST = 0.35                            # m between hand and grip point -> the hand lets go
DEG = math.pi / 180.0


def _log_default(msg):
    print("[vr_hand] " + msg, flush=True)


def _physx():
    from omni.physx import get_physx_interface
    return get_physx_interface()


def _sq():
    from omni.physx import get_physx_scene_query_interface
    return get_physx_scene_query_interface()


def body_pose(stage, path):
    """world pose of a rigid body from PhysX (falls back to USD) -> (Gf.Vec3d, Gf.Quatd)"""
    try:
        r = _physx().get_rigidbody_transformation(str(path))
        if r and r.get("ret_val"):
            p, q = r["position"], r["rotation"]  # q = x, y, z, w
            return Gf.Vec3d(p[0], p[1], p[2]), Gf.Quatd(q[3], q[0], q[1], q[2])
    except Exception:  # noqa: BLE001
        pass
    m = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    return m.ExtractTranslation(), m.RemoveScaleShear().ExtractRotationQuat()


def _qd(q):
    return Gf.Quatd(float(q.GetReal()), Gf.Vec3d(q.GetImaginary()))


def _qf(q):
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(q.GetImaginary()))


def _rot_m(q):
    return Gf.Matrix4d().SetRotate(_qd(q))


def _frame(pos, q):
    m = _rot_m(q)
    m.SetTranslateOnly(Gf.Vec3d(pos))
    return m


def _art_root(stage, path):
    q = stage.GetPrimAtPath(path)
    while q and q.GetPath() != Sdf.Path.absoluteRootPath:
        if q.HasAPI(UsdPhysics.ArticulationRootAPI):
            return str(q.GetPath())
        q = q.GetParent()
    return None


def wake_bodies(stage, paths):
    """wake these rigid bodies (and the articulation a link belongs to) through PhysX; start_vr.py puts every body to
    sleep right after Play in the lab.  Neighbours touched afterwards are woken by PhysX's own contacts.
    Returns {path: was_asleep} (None = PhysX could not tell)."""
    out = {}
    try:
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, UsdUtils
        si = get_physx_simulation_interface()
        sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    except Exception:  # noqa: BLE001
        return out
    todo = list(paths)
    for p in list(paths):
        r = _art_root(stage, p)
        if r and r not in todo:
            todo.append(r)
    for p in todo:
        pid = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p))
        try:
            out[p] = bool(si.is_sleeping(sid, pid))
        except Exception:  # noqa: BLE001
            out[p] = None
        try:
            si.wake_up(sid, pid)
        except Exception:  # noqa: BLE001
            pass
    return out


def _mass(prim):
    a = prim.GetAttribute("physics:mass")
    v = a.Get() if a else None
    return float(v) if v else 0.0


class PhysicsHand:
    """anchor (kinematic, = controller pose) --D6 spring, human force limits--> hand (dynamic sphere with a collider)
    --fixed joint while grabbing--> the grabbed body."""

    def __init__(self, stage, name, log=_log_default):
        self.stage, self.name, self.log = stage, name, log
        self.path = f"{HAND_ROOT}/{name}"                 # the dynamic hand body
        self.anchor_path = f"{HAND_ROOT}/{name}_anchor"   # kinematic, follows the controller
        self.follow_path = f"{HAND_ROOT}/{name}_follow"   # anchor -> hand spring
        self.joint_path = f"{HAND_ROOT}/{name}_grip"      # hand -> grabbed body
        self.held = None
        self.squeeze = 0.0
        self.pos, self.rot = Gf.Vec3d(0, 0, -10), Gf.Quatd(1, 0, 0, 0)   # anchor (controller) pose
        self.events = []
        self.ghost = True        # collider off while the hand is far from the controller (start, teleport)
        self._t_grab = 0.0
        self._tried = False
        self._build()

    # --- prims (session layer only) ---------------------------------------------------------------------------
    def _build(self):
        st = self.stage
        with Usd.EditContext(st, st.GetSessionLayer()):
            UsdGeom.Xform.Define(st, HAND_ROOT)
            # anchor
            a = UsdGeom.Xform.Define(st, self.anchor_path)
            a.ClearXformOpOrder()
            self.op_t = a.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            self.op_r = a.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            self.op_t.Set(self.pos)
            self.op_r.Set(self.rot)
            rb = UsdPhysics.RigidBodyAPI.Apply(a.GetPrim())
            rb.CreateKinematicEnabledAttr(True)
            ma = UsdPhysics.MassAPI.Apply(a.GetPrim())
            ma.CreateMassAttr(1.0)
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
            # hand body: a 2.5 cm sphere (palm), 0.45 kg (an adult hand), its weight carried by the arm (no gravity)
            h = UsdGeom.Xform.Define(st, self.path)
            h.ClearXformOpOrder()
            self.hop_t = h.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            self.hop_r = h.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            self.hop_t.Set(self.pos)
            self.hop_r.Set(self.rot)
            hp = h.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(hp)
            mh = UsdPhysics.MassAPI.Apply(hp)
            mh.CreateMassAttr(HAND_MASS)
            hp.AddAppliedSchema("PhysxRigidBodyAPI")
            hp.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
            hp.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(1.0)
            # never falls asleep (the lab's bodies are put to sleep after Play; the hand must always follow the controller)
            hp.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
            self.vel_attr = hp.CreateAttribute("physics:velocity", Sdf.ValueTypeNames.Vector3f)
            self.avel_attr = hp.CreateAttribute("physics:angularVelocity", Sdf.ValueTypeNames.Vector3f)
            s = UsdGeom.Sphere.Define(st, self.path + "/palm")
            s.CreateRadiusAttr(HAND_RADIUS)
            s.CreateExtentAttr([Gf.Vec3f(-HAND_RADIUS), Gf.Vec3f(HAND_RADIUS)])
            s.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.9, 0.9)])
            UsdPhysics.CollisionAPI.Apply(s.GetPrim())
            self.col_attr = s.GetPrim().CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool)
            self.col_attr.Set(False)
            self.marker_color = s.GetDisplayColorAttr()
            # follow spring
            j = UsdPhysics.Joint.Define(st, self.follow_path)
            j.CreateBody0Rel().SetTargets([Sdf.Path(self.anchor_path)])
            j.CreateBody1Rel().SetTargets([Sdf.Path(self.path)])
            j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateCollisionEnabledAttr(False)
            self.drives = {}
            for ax in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
                dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), ax)
                dr.CreateTypeAttr("force")
                lin = ax.startswith("trans")
                dr.CreateStiffnessAttr(LIN_K if lin else ANG_K * DEG)     # USD angular drive units are per degree
                dr.CreateMaxForceAttr(LIN_FMAX if lin else ANG_TMAX)
                dr.CreateTargetPositionAttr(0.0)
                dr.CreateDampingAttr(0.0)
                self.drives[ax] = dr
        self._set_damping(0.0)

    def _set_damping(self, m_obj):
        m_eff = HAND_MASS + min(max(m_obj, 0.0), 15.0)
        c_lin = 2.0 * math.sqrt(LIN_K * m_eff)
        c_ang = 2.0 * math.sqrt(ANG_K * max(m_eff * 0.05 ** 2, 2e-4))
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for ax, dr in self.drives.items():
                dr.GetDampingAttr().Set(c_lin if ax.startswith("trans") else c_ang * DEG)

    def set_pose(self, pos, rot):
        """controller pose -> anchor's kinematic target (session-layer USD edit; omni.physx moves the kinematic body)"""
        self.pos, self.rot = Gf.Vec3d(pos), Gf.Quatd(rot)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):   # every runtime write: session layer only
            self.op_t.Set(self.pos)
            self.op_r.Set(self.rot)

    def hand_pose(self):
        return body_pose(self.stage, self.path)

    # --- ghost mode: the hand is our own body; while it is far from the controller it has no collider and is put
    # --- back on the controller (other objects are never moved by this) ---------------------------------------------
    def _ghost_update(self):
        hp, _ = self.hand_pose()
        far = (hp - self.pos).GetLength()
        if not self.ghost and self.held is None and far > GHOST_DIST:
            self.ghost = True
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.col_attr.Set(False)
            self._event("hand_ghost", reason=f"hand {far:.2f} m from the controller (start / teleport / stuck)")
        if self.ghost:   # collider off: the spring alone brings the palm back to the controller (through anything)
            self._gn = getattr(self, "_gn", 0) + 1
            busy = self._overlaps_anything(self.pos, HAND_RADIUS * 1.05) if far < 0.03 else None
            if self._gn % 120 == 1:
                self.log(f"hand {self.name}: ghost, palm at ({hp[0]:.3f}, {hp[1]:.3f}, {hp[2]:.3f}), controller "
                         f"({self.pos[0]:.3f}, {self.pos[1]:.3f}, {self.pos[2]:.3f}), {far:.3f} m apart, "
                         f"palm spot occupied: {busy}")
            if far < 0.03 and busy is False and self.pos[2] > -5:
                self.ghost = False
                with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                    self.col_attr.Set(True)
                self._event("hand_solid", pos=[round(v, 3) for v in self.pos])

    def _overlaps_anything(self, pos, r):
        hits = []

        def rep(h):
            if not str(h.rigid_body).startswith(HAND_ROOT) and not str(h.collision).startswith(HAND_ROOT):
                hits.append(str(h.collision))
                return False
            return True
        _sq().overlap_sphere(r, carb.Float3(pos[0], pos[1], pos[2]), rep, False)
        if hits and getattr(self, "_gn", 0) % 120 == 1:
            self.log(f"hand {self.name}: palm spot occupied by {hits[0]}")
        return bool(hits)

    # --- grab / release -------------------------------------------------------------------------------------
    def _candidate(self, body_path):
        if not body_path or body_path.startswith(HAND_ROOT):
            return None
        p = self.stage.GetPrimAtPath(body_path)
        if not p or not p.HasAPI(UsdPhysics.RigidBodyAPI):
            return None
        k = p.GetAttribute("physics:kinematicEnabled")
        e = p.GetAttribute("physics:rigidBodyEnabled")
        if (k and k.Get()) or (e and e.Get() is False):
            return None
        return p

    def find_target(self, pos):
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                        UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        for r in GRAB_RADII:
            hits = []

            def rep(h):
                hits.append((str(h.rigid_body), str(h.collision)))
                return True
            _sq().overlap_sphere(r, carb.Float3(pos[0], pos[1], pos[2]), rep, False)
            best, bd = None, 1e9
            for rb, col in hits:
                if self._candidate(rb) is None:
                    continue
                bx = bbc.ComputeWorldBound(self.stage.GetPrimAtPath(col)).ComputeAlignedRange()
                if bx.IsEmpty():
                    d = 0.0
                else:
                    a, b = bx.GetMin(), bx.GetMax()
                    d = math.sqrt(sum(max(a[i] - pos[i], 0.0, pos[i] - b[i]) ** 2 for i in range(3)))
                if d < bd:
                    best, bd = rb, d
            if best is not None:
                return best, r, bd
        return None, None, None

    def grab(self):
        if self.ghost:
            self._event("grab_refused", reason="hand not solid yet (far from the controller)")
            return False
        hpos, hq = self.hand_pose()
        tgt, r, d = self.find_target(hpos)
        if tgt is None:
            self._event("grab_miss", pos=[round(v, 4) for v in hpos])
            return False
        st = self.stage
        prim = st.GetPrimAtPath(tgt)
        bpos, bq = body_pose(st, tgt)
        sc = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        scale = Gf.Vec3d(*(Gf.Vec3d(sc.GetRow3(i)).GetLength() for i in range(3)))
        B = Gf.Matrix4d().SetScale(scale) * _frame(bpos, bq)
        local1 = B.GetInverse().Transform(hpos)                          # hand centre in the body's frame
        q1 = (_rot_m(hq) * _rot_m(bq).GetInverse()).ExtractRotationQuat()  # hand rotation seen from the body
        m = _mass(prim)
        tied = self._tied_bodies(tgt)
        asleep = wake_bodies(st, [tgt] + tied + [self.path])   # sleeping bodies / articulations 
        m_tot = m + sum(_mass(st.GetPrimAtPath(t)) for t in tied)
        with Usd.EditContext(st, st.GetSessionLayer()):
            j = UsdPhysics.FixedJoint.Define(st, self.joint_path)
            j.CreateBody0Rel().SetTargets([Sdf.Path(self.path)])
            j.CreateBody1Rel().SetTargets([Sdf.Path(tgt)])
            j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateLocalPos1Attr(Gf.Vec3f(local1))
            j.CreateLocalRot1Attr(_qf(q1))
            j.CreateExcludeFromArticulationAttr(True)
            j.CreateCollisionEnabledAttr(False)   # no contact between the palm and what it holds
            self.marker_color.Set([Gf.Vec3f(0.1, 0.85, 0.2)])
        self._set_damping(m_tot)
        self.held, self._t_grab = tgt, time.time()
        self._event("grab", body=tgt, mass_kg=round(m, 4), tied=tied, tied_mass_kg=round(m_tot - m, 4),
                    found_within_m=r, dist_m=round(d, 4), was_asleep=asleep, hand=[round(v, 4) for v in hpos],
                    body_pos=[round(v, 4) for v in bpos])
        self._haptic(0.5, 0.08)
        return True

    def _tied_bodies(self, body):
        """bodies joined to `body` by joints authored in the asset (e.g. bottle <-> cap), one level"""
        out = []
        try:
            par = self.stage.GetPrimAtPath(Sdf.Path(body).GetParentPath())
            name = Sdf.Path(body).name
            kids = par.GetChildren()
            roots = [c for c in kids if len(kids) < 200 or c.GetName().startswith(name)]
            for p in (q for r in roots for q in Usd.PrimRange(r)):
                if p.IsA(UsdPhysics.Joint) and not str(p.GetPath()).startswith(HAND_ROOT):
                    j = UsdPhysics.Joint(p)
                    t = [str(x) for x in j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets()]
                    if body in t:
                        out += [x for x in t if x != body and not x.endswith("/base_link")]
        except Exception:  # noqa: BLE001
            pass
        return sorted(set(out))[:6]

    def stretch(self):
        hp, _ = self.hand_pose()
        return (hp - self.pos).GetLength()

    def release(self, reason="squeeze released"):
        if self.held is None:
            return
        st = self.stage
        with Usd.EditContext(st, st.GetSessionLayer()):
            st.RemovePrim(self.joint_path)
            self.marker_color.Set([Gf.Vec3f(0.9, 0.9, 0.9)])
        self._set_damping(0.0)
        bpos, _ = body_pose(st, self.held)
        self._event("release", body=self.held, reason=reason, held_s=round(time.time() - self._t_grab, 2),
                    body_pos=[round(v, 4) for v in bpos])
        self.held = None

    # --- per frame -------------------------------------------------------------------------------------------
    def update(self, squeeze, pos=None, rot=None):
        if pos is not None:
            self.set_pose(pos, rot if rot is not None else self.rot)
        self._ghost_update()
        self.squeeze = squeeze
        if self.held is None and squeeze > SQUEEZE_ON:
            if not self._tried:   # one attempt per squeeze
                self._tried = True
                self.grab()
        elif squeeze < SQUEEZE_OFF:
            self._tried = False
            if self.held is not None:
                self.release()
        if self.held is not None:
            s = self.stretch()
            if s > SLIP_DIST:
                self.release(f"slipped: hand pulled {s:.2f} m away from the controller (force limit)")

    def _event(self, kind, **kw):
        e = {"t": round(time.time(), 3), "hand": self.name, "event": kind, **kw}
        self.events.append(e)
        self.log(f"hand {self.name}: {kind} " + json.dumps(kw))

    def _haptic(self, intensity, duration):
        try:
            from omni.kit.xr.core import XRCore
            d = XRCore.get_singleton().get_input_device(f"/user/hand/{self.name}")
            if d is not None:
                d.trigger_haptic_pulse(intensity=intensity, duration=duration)
        except Exception:  # noqa: BLE001
            pass


def disable_xr_edit_grab(stage, log=_log_default):
    """Isaac's XR grab and beam-move tools move a prim's transform (edit tools, no physics). Their documented switch is
    the attribute xr:disable_grab on the prim or an ancestor (omni.kit.xr.core XRUsdLayer.is_grabbable). Session layer."""
    layer = stage.GetSessionLayer()
    ps = Sdf.CreatePrimInLayer(layer, "/World")
    at = ps.attributes.get("xr:disable_grab") or Sdf.AttributeSpec(ps, "xr:disable_grab", Sdf.ValueTypeNames.Bool)
    at.default = True
    log("Isaac XR edit-grab/move tools off for /World (xr:disable_grab = true on the session layer); "
        "teleport, navigation, menu and select beam unchanged")


CAP_JOINT = "eb_cap_joint"
CAP_HOLD_ATTR = "eb:capHoldDamping"
CAP_DETACH_DEG = 450.0      # a GL 45 cap: 1.25 turns
CAP_TURN_RAD_S = 2.5        # hand turning speed at which the thread friction equals the cap's thread torque
CAP_FREE_FILTER_M = 0.04    # cap this far from its seat after coming off -> cap/bottle contact filter removed


class CapThreads:
    """Screw caps, opened with the VR hands.

    The seated cap's authored joint ('eb_cap_joint' in the labs: revolute container -> cap, axis Z, limits locked) is
    deactivated on the session layer when the scene starts and replaced by session-layer joints that are only ever created or
    removed (changing a joint's limits while the simulation runs did not reach PhysX):
      * at rest: '<cap>_lock' = fixed joint at the cap's present angle on its seat (the cap cannot turn by itself);
      * while a hand grips the CAP: '<cap>_thread' = revolute joint about the container axis, no limits, angular drive with the
        thread friction (damping eb:capHoldDamping, maxForce = the cap's thread torque, 2.9 N m for GL 45): the hand turns it
        against that torque and the reaction turns the bottle unless the other hand (or something) holds the bottle;
      * the turn is counted from the real relative rotation cap vs container (all grips added: grip, turn, let go, turn back,
        grip again); after CAP_DETACH_DEG counter-clockwise seen from above (opening direction) the thread joint is removed:
        the cap is a free body in the hand.
    Screwing a cap back on is not done here (the cap stays off).  All edits on the session layer."""

    ROOT = HAND_ROOT + "/caps"

    def __init__(self, stage, log=_log_default, root="/World/L6/Labware", only=None):
        self.stage, self.log = stage, log
        self.caps = {}
        self.events = []
        self.only = only
        rp = stage.GetPrimAtPath(root)
        for p in (Usd.PrimRange(rp) if rp else []):
            if p.GetName() != CAP_JOINT or not p.IsA(UsdPhysics.RevoluteJoint):
                continue
            j = UsdPhysics.RevoluteJoint(p)
            b0 = [str(x) for x in j.GetBody0Rel().GetTargets()]
            b1 = [str(x) for x in j.GetBody1Rel().GetTargets()]
            if not b0 or not b1 or not j.GetJointEnabledAttr().Get():
                continue
            hold = p.GetAttribute(CAP_HOLD_ATTR)
            dr = UsdPhysics.DriveAPI(p, "angular")
            tq = dr.GetMaxForceAttr().Get() if dr else None
            self.caps[b1[0]] = {"joint": str(p.GetPath()), "container": b0[0], "seat": Gf.Vec3f(j.GetLocalPos0Attr().Get()),
                                "hold": float(hold.Get()) if hold and hold.Get() else 0.0, "torque": float(tq or 2.9),
                                "turned_deg": 0.0, "last": None, "mode": "authored", "on": True, "free_filter": False,
                                "name": Sdf.Path(b1[0]).name}
        log(f"screw caps: {len(self.caps)} seated caps under {root}; grip the cap and turn counter-clockwise "
            f"{CAP_DETACH_DEG:.0f} deg (several grips) to take it off")

    def _angle(self, c, cap):
        _, qc = body_pose(self.stage, c["container"])
        _, qk = body_pose(self.stage, cap)
        rel = _rot_m(qk) * _rot_m(qc).GetInverse()   # Gf row vectors: cap rotation in the container frame (as joint_value)
        return _twist_angle(rel.ExtractRotationQuat(), Gf.Vec3d(0, 0, 1))   # joint axis Z, localRot0/1 identity

    def _event(self, kind, **kw):
        e = {"t": round(time.time(), 3), "event": kind, **kw}
        self.events.append(e)
        self.log(f"cap: {kind} " + json.dumps(kw))

    def _common(self, j, c, cap):
        j.CreateBody0Rel().SetTargets([Sdf.Path(c["container"])])
        j.CreateBody1Rel().SetTargets([Sdf.Path(cap)])
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        j.CreateExcludeFromArticulationAttr(True)
        j.CreateCollisionEnabledAttr(False)

    def _set_mode(self, cap, c, mode):
        """mode: 'lock' (fixed at the present angle) | 'thread' (free turn with thread friction) | 'free' (cap off)"""
        st = self.stage
        a = self._angle(c, cap)
        lock, thr = f"{self.ROOT}/{c['name']}_lock", f"{self.ROOT}/{c['name']}_thread"
        with Usd.EditContext(st, st.GetSessionLayer()):
            UsdGeom.Scope.Define(st, self.ROOT)
            if c["mode"] == "authored":
                st.GetPrimAtPath(c["joint"]).SetActive(False)
            for p in (lock, thr):
                if st.GetPrimAtPath(p):
                    st.RemovePrim(p)
            if mode == "lock":
                j = UsdPhysics.FixedJoint.Define(st, lock)
                self._common(j, c, cap)
                h = math.radians(a) / 2.0
                j.CreateLocalPos0Attr(c["seat"])
                j.CreateLocalRot0Attr(Gf.Quatf(math.cos(h), 0, 0, math.sin(h)))
            elif mode == "thread":
                j = UsdPhysics.RevoluteJoint.Define(st, thr)
                self._common(j, c, cap)
                j.CreateAxisAttr("Z")
                j.CreateLocalPos0Attr(c["seat"])
                j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
                dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
                dr.CreateTypeAttr("force")
                dr.CreateStiffnessAttr(0.0)
                # the drive's maxForce does not cap the damping torque (with eb:capHoldDamping = 58 N m s/rad the 8 N m wrist
                # turned the cap at ~10 deg/s): damping = thread torque at a brisk hand turn (2.5 rad/s), USD per degree
                dr.CreateDampingAttr(c["torque"] / CAP_TURN_RAD_S * DEG)
                dr.CreateMaxForceAttr(c["torque"])
                dr.CreateTargetVelocityAttr(0.0)
        c["mode"], c["last"] = mode, a
        return a

    def setup(self):
        """replace every authored cap joint by a session lock joint (once, before or right after Play)"""
        n = 0
        for cap, c in self.caps.items():
            if c["mode"] == "authored" and (self.only is None or cap in self.only):
                self._set_mode(cap, c, "lock")
                n += 1
        self.log(f"screw caps: {n} caps now held by session lock joints ({self.ROOT})")

    def update(self, hands):
        held = {h.held: h for h in hands if h.held is not None}
        st = self.stage
        for cap in list(held):
            c = self.caps.get(cap)
            if c is None or not c["on"]:
                continue
            if c["mode"] != "thread":
                a = self._set_mode(cap, c, "thread")
                wake_bodies(st, [cap, c["container"]])
                self._event("cap gripped: thread free to turn", cap=cap, hand=held[cap].name, angle_deg=round(a, 2),
                            turned_deg=round(c["turned_deg"], 1))
                continue
            a = self._angle(c, cap)
            d = a - c["last"]
            d = d - 360.0 if d > 180.0 else (d + 360.0 if d < -180.0 else d)
            c["turned_deg"] += d
            c["last"] = a
            if c["turned_deg"] >= CAP_DETACH_DEG:
                self._set_mode(cap, c, "free")
                c["on"] = False
                self._event("cap OFF (unscrewed)", cap=cap, hand=held[cap].name, turned_deg=round(c["turned_deg"], 1))
                held[cap]._haptic(0.9, 0.25)
        for cap, c in self.caps.items():
            if c["on"] and c["mode"] == "thread" and cap not in held:
                a = self._set_mode(cap, c, "lock")
                self._event("cap let go: locked again", cap=cap, angle_deg=round(a, 2), turned_deg=round(c["turned_deg"], 1),
                            left_deg=round(CAP_DETACH_DEG - c["turned_deg"], 1))
            elif not c["on"] and not c["free_filter"]:
                pk, _ = body_pose(st, cap)
                pc, _ = body_pose(st, c["container"])
                if (pk - pc).GetLength() > CAP_FREE_FILTER_M + 0.12:
                    with Usd.EditContext(st, st.GetSessionLayer()):
                        UsdPhysics.FilteredPairsAPI(st.GetPrimAtPath(cap)).GetFilteredPairsRel().RemoveTarget(Sdf.Path(c["container"]))
                    c["free_filter"] = True
                    self._event("cap clear of the bottle: contact on", cap=cap)

    def state(self, cap):
        c = self.caps.get(cap)
        return None if c is None else {"on": c["on"], "turned_deg": round(c["turned_deg"], 1), "mode": c["mode"]}


class XRHands:
    """Reads the Quest controllers (grip pose + squeeze) and drives one PhysicsHand per controller."""

    def __init__(self, stage, log=_log_default, offset=0.0):
        self.log = log
        self.hands = {h: PhysicsHand(stage, h, log) for h in HANDS}
        self.offset = offset   # m along the controller's -Z (pointing direction) from the grip pose origin
        self.pose_name = {}
        self.first = set()
        self.err = set()
        disable_xr_edit_grab(stage, log)
        try:
            self.caps = CapThreads(stage, log)
        except Exception as e:  # noqa: BLE001
            self.caps = None
            log(f"screw caps NOT set up ({type(e).__name__}: {e})")
        log(f"physics hands ready: {', '.join(self.hands)} at {HAND_ROOT} (dynamic palm sphere on a force-limited spring to the controller); squeeze > {SQUEEZE_ON} "
            f"grabs within {GRAB_RADII[-1] * 100:.0f} cm, < {SQUEEZE_OFF} releases; hand force <= {LIN_FMAX:.0f} N, "
            f"torque <= {ANG_TMAX:.0f} N m, lets go beyond {SLIP_DIST} m stretch")

    def update(self):
        try:
            from omni.kit.xr.core import XRCore
            core = XRCore.get_singleton()
        except Exception:  # noqa: BLE001
            return
        for h, hand in self.hands.items():
            try:
                dev = core.get_input_device(f"/user/hand/{h}")
                if dev is None:
                    continue
                if h not in self.pose_name:
                    names = [str(n) for n in dev.get_pose_names()]
                    self.pose_name[h] = "grip" if "grip" in names else ""
                    self.log(f"hand {h}: controller poses {names}; using '{self.pose_name[h] or 'default'}'")
                m = dev.get_virtual_world_pose(self.pose_name[h])
                pos = m.ExtractTranslation()
                rot = m.RemoveScaleShear().ExtractRotationQuat()
                if self.offset:
                    pos = pos + _rot_m(rot).TransformDir(Gf.Vec3d(0, 0, -self.offset))
                sq = float(dev.get_input_gesture_value("squeeze", "value"))
                if h not in self.first:
                    self.first.add(h)
                    self.log(f"hand {h}: first pose ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) squeeze {sq:.2f}")
                hand.update(sq, pos, rot)
            except Exception as e:  # noqa: BLE001
                if h not in self.err:
                    self.err.add(h)
                    self.log(f"hand {h}: update failed ({type(e).__name__}: {e})")
        if self.caps is not None:
            try:
                self.caps.update(self.hands.values())
            except Exception as e:  # noqa: BLE001
                if "caps" not in self.err:
                    self.err.add("caps")
                    self.log(f"screw caps: update failed ({type(e).__name__}: {e})")


# ================================ headless test (no headset): a scripted controller ===============================
def _ms_stats(ms):
    if not ms:
        return {}
    a = sorted(ms)
    q = lambda f: round(a[min(len(a) - 1, int(f * len(a)))], 2)  # noqa: E731
    return {"n": len(ms), "mean": round(sum(ms) / len(ms), 2), "p50": q(0.5), "p95": q(0.95), "p99": q(0.99),
            "max": round(a[-1], 2), "over_16_7ms": sum(1 for v in ms if v > 16.7), "over_50ms": sum(1 for v in ms if v > 50.0),
            "worst5_at": sorted(range(len(ms)), key=lambda i: -ms[i])[:5]}


def _lerp(a, b, s):
    return Gf.Vec3d(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s)


class HandTest:
    """Moves a virtual right controller along scripted paths (only the kinematic hand target moves; the objects move only
    through the D6 spring and their own joints/contacts) and records before/after numbers."""

    def __init__(self, simapp, stage, log, report_path):
        self.app, self.stage, self.log, self.report_path = simapp, stage, log, report_path
        self.hand = PhysicsHand(stage, "right", log)
        self.left, self.squeeze_l = None, 0.0     # second scripted hand (cap test only)
        self.caps = CapThreads(stage, log)
        disable_xr_edit_grab(stage, log)
        self.res = {"tests": []}
        self.squeeze = 0.0
        # fixed 1/60 s per app update; the default timeline end time would stop the sim clock at once
        import omni.timeline
        tl = omni.timeline.get_timeline_interface()
        st = carb.settings.get_settings()
        st.set("/app/player/useFixedTimeStepping", True)
        tl.set_play_every_frame(True)
        tl.set_looping(False)
        tl.set_end_time(1.0e9)
        tl.set_time_codes_per_second(60.0)   # one update = one 1/60 s frame = one physics step
        self.tl = tl
        # timing: physics ms per step (pre -> post step callbacks) and app-update ms; phases = named windows
        self.phys_ms, self.upd_ms, self.phases, self._phase = [], [], {}, None
        self._t_pre = None
        try:
            px = _physx()
            self._sub_pre = px.subscribe_physics_on_step_events(self._on_pre, True, 0)
            self._sub_post = px.subscribe_physics_on_step_events(self._on_post, False, 1000)
        except Exception as e:  # noqa: BLE001
            self.log(f"hand test: physics step timing not available ({type(e).__name__}: {e})")

    def _on_pre(self, _dt):
        self._t_pre = time.perf_counter()

    def _on_post(self, _dt):
        if self._t_pre is not None:
            ms = (time.perf_counter() - self._t_pre) * 1000.0
            self.phys_ms.append(ms)
            if self._phase is not None:
                self.phases[self._phase]["phys"].append(ms)
            self._t_pre = None

    def phase(self, name):
        """start a named timing window (None = stop); windows are summarised in the report"""
        self._phase = name
        if name is not None and name not in self.phases:
            self.phases[name] = {"phys": [], "upd": []}

    def step(self, n=1):
        for _ in range(n):
            ts = time.perf_counter()
            self.hand.update(self.squeeze)
            if self.left is not None:
                self.left.update(self.squeeze_l)
            self.caps.update([h for h in (self.hand, self.left) if h is not None])
            self.app.update()
            ms = (time.perf_counter() - ts) * 1000.0
            self.upd_ms.append(ms)
            if self._phase is not None:
                self.phases[self._phase]["upd"].append(ms)
            self.nstep = getattr(self, "nstep", 0) + 1

    def move(self, target, seconds, rot=None):
        a = Gf.Vec3d(self.hand.pos)
        n = max(1, int(seconds * 60))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.hand.set_pose(_lerp(a, target, s), rot if rot is not None else self.hand.rot)
            self.step()

    def approach(self, grip, out=None):
        """like a person: step out into the room (clear of open doors), across, then straight in to the grip point"""
        out = out if out is not None else self.out_dir(grip)
        cur = Gf.Vec3d(self.hand.pos)
        far_cur = Gf.Vec3d(cur[0], cur[1], max(cur[2], grip[2])) + out * 0.7
        far_grip = grip + out * 0.7
        self.move(far_cur, 0.6)
        self.move(far_grip, max(0.4, (far_grip - far_cur).GetLength() / 0.8))
        self.move(grip + out * 0.15, 0.6)
        self.move(grip, 0.5)
        self.step(10)

    def sleep_now(self, paths):
        """worst case: the thing is asleep (with its articulation) at the moment of the squeeze;
        the grab itself must wake it.  Returns {path: is_sleeping} right after put_to_sleep."""
        out = {}
        try:
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools, UsdUtils
            si = get_physx_simulation_interface()
            sid = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
            todo = list(paths)
            for p in list(paths):
                r = _art_root(self.stage, p)
                if r and r not in todo:
                    todo.append(r)
            for p in todo:
                pid = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p))
                try:
                    si.put_to_sleep(sid, pid)
                    out[p] = bool(si.is_sleeping(sid, pid))
                except Exception as e:  # noqa: BLE001
                    out[p] = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            out["error"] = str(e)
        return out

    def press(self, sleep_first=None):
        if sleep_first:
            self.last_slept = self.sleep_now(sleep_first)
        self.squeeze = 1.0
        self.step(2)
        return self.hand.held

    def letgo(self):
        self.squeeze = 0.0
        self.step(2)

    # --- helpers on the scene -------------------------------------------------------------------------------
    def wpos(self, path):
        return body_pose(self.stage, path)[0]

    def bbox(self, path):
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(
            self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return r.GetMin(), r.GetMax()

    def joint_info(self, jpath):
        """hinge/slide axis and pivot in world space from the joint's body0 frame (the fixed base), via PhysX poses"""
        j = UsdPhysics.Joint(self.stage.GetPrimAtPath(jpath))
        b0 = str(j.GetBody0Rel().GetTargets()[0])
        b1 = str(j.GetBody1Rel().GetTargets()[0])
        axis = self.stage.GetPrimAtPath(jpath).GetAttribute("physics:axis").Get()
        av = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[str(axis)]
        p0, q0 = body_pose(self.stage, b0)
        F0 = Gf.Matrix4d().SetRotate(_qd(j.GetLocalRot0Attr().Get())) * Gf.Matrix4d().SetTranslate(
            Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        W0 = F0 * _frame(p0, q0)
        pivot = W0.Transform(Gf.Vec3d(0, 0, 0))
        waxis = W0.TransformDir(av).GetNormalized()
        lo = self.stage.GetPrimAtPath(jpath).GetAttribute("physics:lowerLimit").Get()
        hi = self.stage.GetPrimAtPath(jpath).GetAttribute("physics:upperLimit").Get()
        return {"body0": b0, "body1": b1, "pivot": pivot, "axis": waxis, "lower": lo, "upper": hi, "W0": W0, "j": j}

    def joint_value(self, ji):
        """current joint position: revolute angle (deg) / prismatic offset (m) of body1's joint frame vs body0's"""
        j = ji["j"]
        p1, q1 = body_pose(self.stage, ji["body1"])
        F1 = Gf.Matrix4d().SetRotate(_qd(j.GetLocalRot1Attr().Get())) * Gf.Matrix4d().SetTranslate(
            Gf.Vec3d(j.GetLocalPos1Attr().Get()))
        W1 = F1 * _frame(p1, q1)
        p0, q0 = body_pose(self.stage, ji["body0"])
        F0 = Gf.Matrix4d().SetRotate(_qd(j.GetLocalRot0Attr().Get())) * Gf.Matrix4d().SetTranslate(
            Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        W0 = F0 * _frame(p0, q0)
        rel = W1 * W0.GetInverse()
        jp = self.stage.GetPrimAtPath(str(j.GetPath()))
        ax = {"X": 0, "Y": 1, "Z": 2}[str(jp.GetAttribute("physics:axis").Get())]
        if jp.IsA(UsdPhysics.RevoluteJoint):
            v = Gf.Vec3d(0, 0, 0)
            v[ax] = 1.0
            return _twist_angle(rel.ExtractRotation().GetQuat(), v)
        return rel.ExtractTranslation()[ax]

    # --- the tests ----------------------------------------------------------------------------------------------
    def arc(self, ji, start, deg, seconds):
        """move the hand on a circle around the hinge axis through `start`, by `deg` degrees"""
        piv, ax = ji["pivot"], ji["axis"]
        r0 = start - piv
        n = max(1, int(seconds * 60))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            R = Gf.Matrix4d().SetRotate(Gf.Rotation(ax, deg * s))
            self.hand.set_pose(piv + R.TransformDir(r0), self.hand.rot)
            self.step()

    def door_test(self, name, jpath, handle_hint, target_deg=90.0, close=True, overpull=0.0):
        ji = self.joint_info(jpath)
        t = {"test": name, "joint": jpath, "limits_deg": [ji["lower"], ji["upper"]]}
        a0 = self.joint_value(ji)
        t["angle_start_deg"] = round(a0, 2)
        # the handle: the door body's cylinder collider (or the given hint point)
        hpos = handle_hint(ji)
        t["handle"] = [round(v, 3) for v in hpos]
        self.approach(hpos)
        self.phase("door pull: " + name)
        held = self.press(sleep_first=[ji["body1"]])
        t["asleep_at_squeeze"] = self.last_slept
        t["grabbed"] = held
        if held != ji["body1"]:
            self.phase(None)
            t["result"] = f"FAIL: grabbed {held}, expected {ji['body1']}"
            self.letgo()
            self.res["tests"].append(t)
            self.log("TEST " + json.dumps(t, default=str))
            return t
        # opening direction: the sign that moves the handle away from the cabinet (outwards)
        b0min, b0max = self.bbox(ji["body0"])
        cen = (b0min + b0max) * 0.5
        cen = cen + (Gf.Vec3d(12.0, 8.6, cen[2]) - cen).GetNormalized() * -0.5   # behind the front: "inside the cabinet"
        sgn = 1.0
        for s_ in (1.0, -1.0):
            R = Gf.Matrix4d().SetRotate(Gf.Rotation(ji["axis"], 10 * s_))
            p = ji["pivot"] + R.TransformDir(hpos - ji["pivot"])
            if (Gf.Vec3d(p[0] - cen[0], p[1] - cen[1], 0).GetLength() > Gf.Vec3d(hpos[0] - cen[0], hpos[1] - cen[1], 0).GetLength()):
                sgn = s_
                break
        self.arc(ji, hpos, sgn * target_deg, 3.0)
        self.step(30)
        self.phase(None)
        t["angle_open_held_deg"] = round(self.joint_value(ji), 2)
        if overpull:
            self.arc(ji, Gf.Vec3d(self.hand.pos), sgn * overpull, 1.5)
            self.step(30)
            t["overpull_deg"] = overpull
            t["angle_after_overpull_deg"] = round(self.joint_value(ji), 2)
            t["still_held_after_overpull"] = self.hand.held is not None
        self.letgo()
        self.step(60)
        t["angle_open_released_deg"] = round(self.joint_value(ji), 2)
        if close:
            # grab the handle where it is now and push it back
            g = self._handle_now(ji, hpos)
            self.move(g, 0.4)
            held = self.press()
            t["regrabbed"] = held
            cur = self.joint_value(ji)
            self.arc(ji, Gf.Vec3d(self.hand.pos), -sgn * abs(cur - a0), 3.0)
            self.step(30)
            self.letgo()
            self.step(60)
            t["angle_closed_deg"] = round(self.joint_value(ji), 2)
        # step back along the handle's outward normal as it is now (rotated with the door), not through the door
        cur = self.joint_value(ji)
        back = Gf.Matrix4d().SetRotate(Gf.Rotation(ji["axis"], sgn * abs(cur - a0))).TransformDir(self.out_dir(hpos))
        self.move(Gf.Vec3d(self.hand.pos) + back * 0.25, 0.5)
        t["angle_after_step_back_deg"] = round(self.joint_value(ji), 2)
        self.res["tests"].append(t)
        self.log("TEST " + json.dumps(t, default=str))
        return t

    def _handle_now(self, ji, h0):
        """where the original handle point is now (it moved with the door)"""
        return self._body_point_now(ji["body1"], self._h_local)

    def _body_point_now(self, body, local):
        bpos, bq = body_pose(self.stage, body)
        return _frame(bpos, bq).Transform(local)

    def run(self):
        out = self.res
        tl = None
        try:
            import omni.timeline
            tl = omni.timeline.get_timeline_interface()
        except Exception:  # noqa: BLE001
            pass
        self.step(30)
        self.hand.set_pose(Gf.Vec3d(12.5, 2.0, 1.2), Gf.Quatd(1, 0, 0, 0))   # in the room, in front of the south wall
        for _ in range(900):
            self.step()
            if not self.hand.ghost:
                break
        out["hand_solid_after_steps"] = self.nstep
        out["sim_time_start"] = tl.get_current_time() if tl else None
        out["steps_start"] = self.nstep
        tests = []
        for fn in self.select_tests((self.t_standards_door, self.t_bottle, self.t_cap, self.t_fridge_drawer, self.t_fridge_door, self.t_payload)):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                import traceback
                self.log(f"TEST {fn.__name__} crashed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                out["tests"].append({"test": fn.__name__, "result": f"CRASH {type(e).__name__}: {e}"})
        out["sim_time_end"] = tl.get_current_time() if tl else None
        out["steps_end"] = self.nstep
        out["hand_events"] = self.hand.events
        out["left_hand_events"] = self.left.events if self.left is not None else []
        out["cap_events"] = self.caps.events
        out["timing"] = {"all_physics_ms": _ms_stats(self.phys_ms), "all_update_ms": _ms_stats(self.upd_ms),
                         "phases": {k: {"physics_ms": _ms_stats(v["phys"]), "update_ms": _ms_stats(v["upd"]),
                                        "physics_first30": [round(x, 1) for x in v["phys"][:30]]}
                                    for k, v in self.phases.items()}}
        self.log("hand test timing: " + json.dumps(out["timing"]))
        with open(self.report_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
        self.log(f"hand test report: {self.report_path}")
        return out

    def _handle_of(self, body):
        """the handle point of a door/drawer body: centre of its Cylinder collider if any, else the box face centre"""
        st = self.stage
        bp = st.GetPrimAtPath(body)
        cyl = [p for p in Usd.PrimRange(bp) if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI)]
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                        UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        if cyl:
            r = bbc.ComputeWorldBound(cyl[0]).ComputeAlignedRange()
        else:
            r = bbc.ComputeWorldBound(bp).ComputeAlignedRange()
        c = (r.GetMin() + r.GetMax()) * 0.5
        c = c + self.out_dir(c) * (HAND_RADIUS + 0.008)   # palm centre just in front of the handle
        bpos, bq = body_pose(st, body)
        self._h_local = _frame(bpos, bq).GetInverse().Transform(c)
        return c

    @staticmethod
    def out_dir(p):
        """horizontal axis-aligned direction from p into the room (all test objects stand against a wall)"""
        d = Gf.Vec3d(12.0, 8.6, 0) - Gf.Vec3d(p[0], p[1], 0)
        return Gf.Vec3d(1 if d[0] > 0 else -1, 0, 0) if abs(d[0]) > abs(d[1]) else Gf.Vec3d(0, 1 if d[1] > 0 else -1, 0)

    def t_standards_door(self):
        base = "/World/L6/Storage/asecos_cs_195_105_standards_01"
        # the door in front of the 100 ml bottle used next (aspirin_reference, x 13.48)
        bot = self.wpos("/World/L6/Labware/aspirin_reference")
        door = None
        for d in ("door_left", "door_right"):
            mn, mx = self.bbox(f"{base}/{d}")
            if mn[0] - 0.01 <= bot[0] <= mx[0] + 0.01:
                door = d
        door = door or "door_right"
        self.std_door = door
        self.door_test("standards cabinet " + door, f"{base}/{door}/{door}_joint" if self.stage.GetPrimAtPath(
            f"{base}/{door}/{door}_joint") else self._find_joint(base, door),
            lambda ji: self._handle_of(ji["body1"]), target_deg=95.0, close=False, overpull=60.0)
        # close test on the OTHER door so the bottle's door stays open for the bottle test
        other = "door_left" if door == "door_right" else "door_right"
        self.door_test("standards cabinet " + other + " open+close", self._find_joint(base, other),
                       lambda ji: self._handle_of(ji["body1"]), target_deg=90.0, close=True)

    def _find_joint(self, base, body):
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(base)):
            if p.IsA(UsdPhysics.Joint):
                j = UsdPhysics.Joint(p)
                if any(str(x).endswith("/" + body) for x in j.GetBody1Rel().GetTargets()):
                    return str(p.GetPath())
        raise RuntimeError(f"no joint for {base}/{body}")

    def t_bottle(self):
        st = self.stage
        b = "/World/L6/Labware/aspirin_reference"
        cap = b + "_cap"
        t = {"test": "lift 100 ml bottle (duran_gl45_100ml_amber) out of the standards cabinet and put it on bench R1_1"}
        p0, c0 = self.wpos(b), self.wpos(cap)
        t["body_start"], t["cap_start"] = [round(v, 4) for v in p0], [round(v, 4) for v in c0]
        t["cap_offset_start_m"] = round((c0 - p0).GetLength(), 4)
        mn, mx = self.bbox(b)
        mid = Gf.Vec3d((mn[0] + mx[0]) / 2, mx[1] + HAND_RADIUS + 0.004, mn[2] + 0.45 * (mx[2] - mn[2]))  # palm in front
        t["bottle_height_m"] = round(mx[2] - mn[2], 4)
        self.approach(mid)
        self.phase("bottle carry")
        held = self.press(sleep_first=[b, cap])
        t["asleep_at_squeeze"] = self.last_slept
        t["grabbed"] = held
        if held != b:
            self.phase(None)
            t["result"] = f"FAIL: grabbed {held}"
            self.letgo()
            self.res["tests"].append(t)
            self.log("TEST " + json.dumps(t, default=str))
            return
        self.move(mid + Gf.Vec3d(0, 0, 0.04), 0.5)              # lift off the shelf
        self.move(mid + Gf.Vec3d(0, 0.55, 0.04), 1.2)           # out of the cabinet
        up = Gf.Vec3d(mid[0], mid[1] + 0.55, 1.35)
        self.move(up, 0.8)
        self.step(30)
        hp, bp, cp = Gf.Vec3d(self.hand.pos), self.wpos(b), self.wpos(cap)
        t["held_in_air"] = {"hand": [round(v, 4) for v in hp], "body": [round(v, 4) for v in bp],
                            "cap": [round(v, 4) for v in cp], "lift_dz_m": round(bp[2] - p0[2], 4),
                            "cap_offset_m": round((cp - bp).GetLength(), 4),
                            "hand_body_below_controller_m": round(hp[2] - self.hand.hand_pose()[0][2], 4)}
        bench = Gf.Vec3d(10.50, 0.25, 0.90)   # bench R1_1 top (x 4.12-10.66, y 0.02-0.80, z 0.90), clear of monitor/notebook
        grip_above_base = mid[2] - mn[2]
        self.move(Gf.Vec3d(bench[0] + 0.6, 1.0, 1.35), 2.0)
        self.move(Gf.Vec3d(bench[0], bench[1], 1.10), 1.2)
        self.move(Gf.Vec3d(bench[0], bench[1], bench[2] + grip_above_base + 0.004), 1.2)
        self.step(30)
        self.letgo()
        self.move(Gf.Vec3d(self.hand.pos) + Gf.Vec3d(0, 0.3, 0.2), 0.6)
        self.step(90)
        self.phase(None)
        q1 = self.wpos(b)
        self.step(60)
        q2, c2 = self.wpos(b), self.wpos(cap)
        _, rq = body_pose(st, b)
        up_axis = _rot_m(rq).TransformDir(Gf.Vec3d(0, 0, 1))
        t["after_release"] = {"body": [round(v, 4) for v in q2], "cap": [round(v, 4) for v in c2],
                              "drift_last_1s_m": round((q2 - q1).GetLength(), 5),
                              "tilt_deg": round(math.degrees(math.acos(max(-1, min(1, up_axis[2])))), 2),
                              "base_z_m": round(self.bbox(b)[0][2], 4), "cap_offset_m": round((c2 - q2).GetLength(), 4)}
        self.res["tests"].append(t)
        self.log("TEST " + json.dumps(t, default=str))

    def select_tests(self, fns):
        """VR_HAND_TESTS=t_standards_door,t_bottle,t_cap (env) runs only those, in the default order"""
        import os
        want = [x.strip() for x in os.environ.get("VR_HAND_TESTS", "").split(",") if x.strip()]
        return [f for f in fns if not want or f.__name__ in want]

    def t_cap(self):
        """two hands: the left holds the 100 ml bottle (on bench R1_1 after t_bottle), the right grips the cap from above and
        turns it counter-clockwise ~100 deg per grip (let go, turn the open hand back, grip again) until it comes off, then
        lifts it away"""
        st = self.stage
        b = "/World/L6/Labware/aspirin_reference"
        cap = b + "_cap"
        t = {"test": "unscrew the GL 45 cap of the 100 ml bottle with two hands (left holds the bottle, right turns the cap)"}
        t["cap_state_start"] = self.caps.state(cap)
        if t["cap_state_start"] is None:
            t["result"] = "FAIL: cap joint not found"
            self.res["tests"].append(t)
            self.log("TEST " + json.dumps(t, default=str))
            return
        if self.left is None:
            self.left = PhysicsHand(st, "left", self.log)
        mn, mx = self.bbox(b)
        side = Gf.Vec3d((mn[0] + mx[0]) / 2, mx[1] + HAND_RADIUS + 0.004, mn[2] + 0.40 * (mx[2] - mn[2]))
        self.left.set_pose(side + Gf.Vec3d(0, 0.25, 0.1), Gf.Quatd(1, 0, 0, 0))
        for _ in range(600):
            self.step()
            if not self.left.ghost:
                break
        a = Gf.Vec3d(self.left.pos)
        for k in range(1, 41):
            s_ = k / 40.0
            self.left.set_pose(_lerp(a, side, s_ * s_ * (3 - 2 * s_)), Gf.Quatd(1, 0, 0, 0))
            self.step()
        self.step(10)
        self.squeeze_l = 1.0
        self.step(3)
        t["left_grabbed"] = self.left.held
        if self.left.held != b:
            t["result"] = f"FAIL: left hand grabbed {self.left.held}"
            self.squeeze_l = 0.0
            self.step(3)
            self.res["tests"].append(t)
            self.log("TEST " + json.dumps(t, default=str))
            return
        cmn, cmx = self.bbox(cap)
        top = Gf.Vec3d((cmn[0] + cmx[0]) / 2, (cmn[1] + cmx[1]) / 2, cmx[2] + HAND_RADIUS + 0.003)
        t["cap_top"] = [round(v, 4) for v in top]
        self.approach(top, out=Gf.Vec3d(0, 0, 1))
        self.phase("cap twist")
        rounds = []
        for r in range(8):
            got = self.press()
            if got != cap:
                rounds.append({"round": r, "grabbed": got})
                self.letgo()
                break
            base = Gf.Vec3d(self.hand.pos)
            for k in range(1, 61):                       # turn the wrist +100 deg about the vertical in 1 s
                self.hand.set_pose(base, Gf.Rotation(Gf.Vec3d(0, 0, 1), 100.0 * k / 60.0).GetQuat())
                self.step()
            self.step(10)
            stt = self.caps.state(cap)
            rounds.append({"round": r, "state": stt, "stretch_m": round(self.hand.stretch(), 4)})
            if not stt["on"]:
                break
            self.letgo()
            for k in range(1, 31):                       # open hand turns back
                self.hand.set_pose(base, Gf.Rotation(Gf.Vec3d(0, 0, 1), 100.0 * (1 - k / 30.0)).GetQuat())
                self.step()
            self.step(5)
        t["rounds"] = rounds
        off = not self.caps.state(cap)["on"]
        t["cap_off"] = off
        if off and self.hand.held == cap:
            self.move(Gf.Vec3d(self.hand.pos) + Gf.Vec3d(0, 0.10, 0.15), 1.0)
            self.step(30)
            pk, pb = self.wpos(cap), self.wpos(b)
            t["after_lift"] = {"cap_bottle_dist_m": round((pk - pb).GetLength(), 4), "right_holds": self.hand.held,
                               "left_holds": self.left.held}
        self.phase(None)
        self.letgo()
        self.squeeze_l = 0.0
        self.step(3)
        self.left.set_pose(Gf.Vec3d(12.5, 2.0, 1.2), Gf.Quatd(1, 0, 0, 0))
        self.hand.set_pose(Gf.Vec3d(12.5, 2.0, 1.2), Gf.Quatd(1, 0, 0, 0))
        self.step(60)
        t["cap_state_end"] = self.caps.state(cap)
        t["result"] = "PASS" if off and t.get("after_lift", {}).get("cap_bottle_dist_m", 0) > 0.1 else "FAIL"
        self.res["tests"].append(t)
        self.log("TEST " + json.dumps(t, default=str))

    def t_fridge_drawer(self):
        base = "/World/L6/Storage/liebherr_lguex1500_01"
        dj = self._find_joint(base, "door")
        d = self.door_test("lguex1500 under-counter fridge door", dj, lambda ji: self._handle_of(ji["body1"]),
                           target_deg=95.0, close=False)
        dp = self.stage.GetPrimAtPath(dj)
        drv = {a.GetName(): a.Get() for a in dp.GetAttributes() if a.GetName().startswith("drive:")}
        d["door_drive_authored"] = drv
        if abs(d.get("angle_open_released_deg", 0.0)) < 45.0:
            # test only, session layer: this fridge door's closing drive is stronger than the hand (known limit, README);
            # switch it off here to check the drawers behind it
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                dp.GetAttribute("drive:angular:physics:maxForce").Set(0.0)
            self.step(5)
            d2 = self.door_test("lguex1500 door with its closing drive switched off (test only)", dj,
                                lambda ji: self._handle_of(ji["body1"]), target_deg=95.0, close=False)
            d2["diagnostic_override"] = "drive:angular:physics:maxForce = 0 on the session layer (test run only)"
        jp = self._find_joint(base, "drawer_1")
        ji = self.joint_info(jp)
        t = {"test": "lguex1500 drawer_1 pull out and push back", "joint": jp, "limits_m": [ji["lower"], ji["upper"]]}
        x0 = self.joint_value(ji)
        t["slide_start_m"] = round(x0, 4)
        mn, mx = self.bbox(ji["body1"])
        # pull direction: the slide axis pointing into the room (away from the wall the fridge stands on)
        bmn, bmx = self.bbox(ji["body0"])
        cen = (bmn + bmx) * 0.5
        room = Gf.Vec3d(12.0, 8.6, cen[2]) - cen
        out_dir = ji["axis"] if (ji["axis"] * room) >= 0 else -ji["axis"]
        out_dir = Gf.Vec3d(out_dir[0], out_dir[1], 0).GetNormalized()
        # grip point: 1 cm inside the drawer's front panel, half height
        c = (mn + mx) * 0.5
        half = abs(out_dir[0]) * (mx[0] - mn[0]) / 2 + abs(out_dir[1]) * (mx[1] - mn[1]) / 2
        h = c + out_dir * (half + HAND_RADIUS + 0.006)    # palm centre just in front of the front panel
        bpos, bq = body_pose(self.stage, ji["body1"])
        self._h_local = _frame(bpos, bq).GetInverse().Transform(h)
        t["handle"] = [round(v, 3) for v in h]
        self.approach(h, out_dir)
        held = self.press()
        t["grabbed"] = held
        if held != ji["body1"]:
            t["result"] = f"FAIL: grabbed {held}"
            self.letgo()
        else:
            self.move(h + out_dir * 0.26, 1.5)
            self.step(30)
            t["slide_out_held_m"] = round(self.joint_value(ji), 4)
            self.move(h + out_dir * 0.40, 1.0)                   # pull past the 0.30 m stop
            self.step(30)
            t["slide_after_overpull_m"] = round(self.joint_value(ji), 4)
            t["still_held_after_overpull"] = self.hand.held is not None
            if self.hand.held is None:
                g = self._body_point_now(ji["body1"], self._h_local)
                self.move(g, 0.4)
                self.press()
            self.move(self._body_point_now(ji["body1"], self._h_local) - out_dir * 0.0, 0.2)
            self.move(h - out_dir * 0.01, 1.5)
            self.step(30)
            self.letgo()
            self.step(60)
            t["slide_back_m"] = round(self.joint_value(ji), 4)
        self.move(Gf.Vec3d(self.hand.pos) + Gf.Vec3d(0, 0.3, 0.1), 0.4)
        self.res["tests"].append(t)
        self.log("TEST " + json.dumps(t, default=str))

    def t_fridge_door(self):
        base = "/World/L6/Storage/liebherr_lkv3910_01"
        self.door_test("lkv3910 fridge door", self._find_joint(base, "door"), lambda ji: self._handle_of(ji["body1"]),
                       target_deg=90.0, close=True)


def _payload_one(self, name, body, grip, lift, seconds):
    """grab `body` with the palm at `grip`, raise the controller by `lift` m, report how far the body really rose"""
    t = {"test": name, "body": body, "mass_kg": round(_mass(self.stage.GetPrimAtPath(body)), 3)}
    p0 = self.wpos(body)
    self.approach(grip)
    t["grabbed"] = self.press(sleep_first=[body])
    t["asleep_at_squeeze"] = self.last_slept
    if t["grabbed"] != body:
        t["result"] = f"FAIL: grabbed {t['grabbed']}"
        self.letgo()
        return t
    self.move(grip + Gf.Vec3d(0, 0, lift), seconds)
    self.step(45)
    p1 = self.wpos(body)
    t["controller_raised_m"] = lift
    t["body_raised_m"] = round(p1[2] - p0[2], 4)
    t["still_held"] = self.hand.held is not None
    t["palm_below_controller_m"] = round(self.hand.pos[2] - self.hand.hand_pose()[0][2], 4)
    if self.hand.held is not None:
        self.move(grip + Gf.Vec3d(0, 0, 0.01), seconds)
        self.step(20)
    self.letgo()
    self.step(60)
    t["body_final_dz_m"] = round(self.wpos(body)[2] - p0[2], 4)
    return t


def _teleport(self, target):
    """a VR teleport: the controller jumps; the palm (collider off) follows on its spring, nothing else is moved"""
    self.hand.set_pose(target, self.hand.rot)
    n0 = self.nstep
    for _ in range(900):
        self.step()
        if not self.hand.ghost and (self.hand.hand_pose()[0] - target).GetLength() < 0.03:
            break
    return self.nstep - n0


def _t_payload(self):
    t1 = _payload_one(self, "payload: lift a 4.5 kg monitor 15 cm", "/World/L6/Dressing/nvis_monitor_office_01",
                      Gf.Vec3d(10.05, 0.5 + HAND_RADIUS + 0.008, 1.12), 0.15, 1.2)
    self.res["tests"].append(t1)
    self.log("TEST " + json.dumps(t1, default=str))
    self.move(Gf.Vec3d(self.hand.pos) + Gf.Vec3d(0, 0.4, 0.1), 0.5)
    steps = _teleport(self, Gf.Vec3d(1.2, 11.75, 1.3))
    # the cylinders stand inside the asecos G90 gas cabinet: open its 57 kg door first (as a person would)
    base = "/World/L6/Storage/asecos_g90_205_140_01"
    self.door_test("gas cabinet asecos G90 door_left (57 kg)", self._find_joint(base, "door_left"),
                   lambda ji: self._handle_of(ji["body1"]), target_deg=90.0, close=False)
    t2 = _payload_one(self, "payload: try to lift a 58.7 kg H2 cylinder 30 cm", "/World/L6/Labware/cyl_h2_1",
                      Gf.Vec3d(0.49 + HAND_RADIUS + 0.008, 11.75, 1.2), 0.30, 1.5)
    t2["teleport_catch_up_steps"] = steps
    self.res["tests"].append(t2)
    self.log("TEST " + json.dumps(t2, default=str))


HandTest.t_payload = _t_payload


def _twist_angle(q, axis):
    """signed rotation angle (deg) of the unit quaternion q about the unit vector `axis` (swing-twist decomposition)"""
    ang = 2.0 * math.degrees(math.atan2(q.GetImaginary() * axis, q.GetReal()))
    return ang - 360.0 if ang > 180.0 else (ang + 360.0 if ang < -180.0 else ang)
