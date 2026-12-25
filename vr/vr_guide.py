"""Step-by-step guide in the room (start_vr.py --guide lab2_open_a_bottle).

What the user sees (all visual-only prims on the session layer, no colliders, no physics - the guide never moves or
changes anything in the lab):
  * a green light pillar on the current step's target (visible across the room);
  * a text panel (pre-rendered image guide/<id>_<k>.png) that floats 1.6 m in front of the user towards the target when
    the target is far, and above the target when the user is near; it turns to face the user;
  * when a step's check passes (read from the simulation: head position, joint positions, body positions, cap state) both
    controllers buzz, the panel shows the next step; every step is logged with its time (vr log, "guide:").

Steps are in guide/<id>.json (write your own, then make_panels.py draws the panels):
                                 {"lab": "lab2", "steps": [{"text": "...", "target": "/prim/path" | [x, y, z],
                                           "check": {"type": "near", "r": 1.3} | {"type": "joint_ge", "prim": "/instance",
                                           "joints": ["door_left_joint", ...], "value": 0.055} |
                                           {"type": "moved", "body": "/body", "d": 0.15} | {"type": "cap_off", "cap": "/cap"} |
                                           {"type": "none"}}]}
"""
import json
import math
import os
import time

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
except ImportError:              # start_vr.py --check in a python without OpenUSD still reads the guide file
    Gf = Sdf = Usd = UsdGeom = UsdPhysics = UsdShade = None

ROOT = "/World/VRGuide"
PANEL_W, PANEL_H = 1.2, 0.6          # m (image 1200 x 600 px)
NEAR_PANEL = 2.6                     # m: closer than this to the target -> panel above the target


def load(here, guide_id):
    path = os.path.join(here, "guide", guide_id + ".json")
    if not os.path.isfile(path):
        raise SystemExit(f"no guide {guide_id}: {path} does not exist")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def missing_panels(here, guide_id, cfg):
    files = [os.path.join(here, "guide", f"{guide_id}_{k}.png") for k in range(len(cfg["steps"]))]
    return [f"missing panel {f} (python make_panels.py {guide_id})" for f in files if not os.path.isfile(f)]


def missing_targets(stage, cfg):
    """what the steps point at but the stage does not hold"""
    out = []
    for k, s in enumerate(cfg["steps"], 1):
        c = s.get("check", {})
        for p in {x for x in (s.get("target"), c.get("prim"), c.get("body"), c.get("cap")) if isinstance(x, str)}:
            if not stage.GetPrimAtPath(p):
                out.append(f"guide step {k}: {p} is not in the stage")
        if c.get("type") == "joint_ge" and stage.GetPrimAtPath(c["prim"]):
            have = {q.GetName() for q in Usd.PrimRange(stage.GetPrimAtPath(c["prim"])) if q.IsA(UsdPhysics.Joint)}
            out += [f"guide step {k}: no joint {j} in {c['prim']}" for j in c["joints"] if j not in have]
    return out


def _body_pose(stage, path):
    try:
        from omni.physx import get_physx_interface
        r = get_physx_interface().get_rigidbody_transformation(str(path))
        if r and r.get("ret_val"):
            p, q = r["position"], r["rotation"]
            return Gf.Vec3d(p[0], p[1], p[2]), Gf.Quatd(q[3], q[0], q[1], q[2])
    except Exception:  # noqa: BLE001
        pass
    m = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    return m.ExtractTranslation(), m.RemoveScaleShear().ExtractRotationQuat()


def _frame(p, q):
    m = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q.GetReal()), Gf.Vec3d(q.GetImaginary())))
    m.SetTranslateOnly(Gf.Vec3d(p))
    return m


def _jframe(j, which):
    lp = (j.GetLocalPos0Attr() if which == 0 else j.GetLocalPos1Attr()).Get() or Gf.Vec3f(0)
    lr = (j.GetLocalRot0Attr() if which == 0 else j.GetLocalRot1Attr()).Get() or Gf.Quatf(1)
    return Gf.Matrix4d().SetRotate(Gf.Quatd(float(lr.GetReal()), Gf.Vec3d(lr.GetImaginary()))) * \
        Gf.Matrix4d().SetTranslate(Gf.Vec3d(lp))


def joint_value(stage, jpath):
    """revolute angle (deg) / prismatic offset (m) of body1's joint frame vs body0's (PhysX poses)"""
    jp = stage.GetPrimAtPath(jpath)
    j = UsdPhysics.Joint(jp)
    b0 = [str(x) for x in j.GetBody0Rel().GetTargets()]
    b1 = [str(x) for x in j.GetBody1Rel().GetTargets()]
    W1 = _jframe(j, 1) * _frame(*_body_pose(stage, b1[0]))
    W0 = _jframe(j, 0) * (_frame(*_body_pose(stage, b0[0])) if b0 else Gf.Matrix4d(1))
    rel = W1 * W0.GetInverse()
    ax = {"X": 0, "Y": 1, "Z": 2}[str(jp.GetAttribute("physics:axis").Get())]
    if jp.IsA(UsdPhysics.RevoluteJoint):
        v = Gf.Vec3d(0, 0, 0)
        v[ax] = 1.0
        q = rel.ExtractRotationQuat()
        a = 2.0 * math.degrees(math.atan2(q.GetImaginary() * v, q.GetReal()))
        return a - 360.0 if a > 180.0 else (a + 360.0 if a < -180.0 else a)
    return rel.ExtractTranslation()[ax]


class Guide:
    def __init__(self, stage, guide_id, here, log, hands=None):
        self.stage, self.log, self.hands = stage, log, hands
        self.dir = os.path.join(here, "guide")
        self.cfg = load(here, guide_id)
        self.id = guide_id
        self.steps = self.cfg["steps"]
        self.k = -1
        self.t0 = time.time()
        self.t_step = self.t0
        self.frame = 0
        self.joint_paths = {}
        self.start_pos = {}
        self.done = False
        self._build()
        self.goto(0)
        log(f"guide '{guide_id}': {len(self.steps)} steps (panel + green pillar; next step when the check passes)")

    # --- prims ----------------------------------------------------------------------------------------------------
    def _material(self, path, color, opacity, tex=None):
        st = self.stage
        mat = UsdShade.Material.Define(st, path)
        sh = UsdShade.Shader.Define(st, path + "/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        if tex is None:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        else:
            rd = UsdShade.Shader.Define(st, path + "/uv")
            rd.CreateIdAttr("UsdPrimvarReader_float2")
            rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(st, path + "/tex")
            tx.CreateIdAttr("UsdUVTexture")
            self.tex_attr = tx.CreateInput("file", Sdf.ValueTypeNames.Asset)
            self.tex_attr.Set(Sdf.AssetPath(tex))
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
            tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            rgb = tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def _build(self):
        st = self.stage
        with Usd.EditContext(st, st.GetSessionLayer()):
            UsdGeom.Xform.Define(st, ROOT)
            # pillar
            pil = UsdGeom.Xform.Define(st, ROOT + "/pillar")
            pil.ClearXformOpOrder()
            self.pil_t = pil.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            c = UsdGeom.Cylinder.Define(st, ROOT + "/pillar/beam")
            c.CreateRadiusAttr(0.05)
            c.CreateHeightAttr(2.6)
            c.CreateAxisAttr("Z")
            c.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.3))
            ring = UsdGeom.Cylinder.Define(st, ROOT + "/pillar/ring")
            ring.CreateRadiusAttr(0.35)
            ring.CreateHeightAttr(0.01)
            ring.CreateAxisAttr("Z")
            m = self._material(ROOT + "/Looks/green", (0.1, 1.0, 0.3), 0.45)
            for g in (c, ring):
                UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
                g.CreateDisplayColorAttr([Gf.Vec3f(0.1, 1.0, 0.3)])
                g.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
            # panel: a quad in its local XZ plane, facing -Y (turned to the user)
            pan = UsdGeom.Xform.Define(st, ROOT + "/panel")
            pan.ClearXformOpOrder()
            self.pan_t = pan.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            self.pan_r = pan.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
            q = UsdGeom.Mesh.Define(st, ROOT + "/panel/quad")
            w, h = PANEL_W / 2, PANEL_H / 2
            q.CreatePointsAttr([Gf.Vec3f(-w, 0, -h), Gf.Vec3f(w, 0, -h), Gf.Vec3f(w, 0, h), Gf.Vec3f(-w, 0, h)])
            q.CreateFaceVertexCountsAttr([4])
            q.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            q.CreateExtentAttr([Gf.Vec3f(-w, 0, -h), Gf.Vec3f(w, 0, h)])
            q.CreateDoubleSidedAttr(True)
            q.CreateSubdivisionSchemeAttr("none")
            pv = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
            q.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
            pm = self._material(ROOT + "/Looks/panel", (1, 1, 1), 1.0, tex=self._png(0))
            UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(pm)

    def _png(self, k):
        return os.path.join(self.dir, f"{self.id}_{k}.png").replace("\\", "/")

    # --- steps ------------------------------------------------------------------------------------------------------
    def _target(self, step):
        t = step.get("target")
        if isinstance(t, list):
            return Gf.Vec3d(*t)
        if isinstance(t, str):
            p = self.stage.GetPrimAtPath(t)
            if p:
                r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
                    .ComputeWorldBound(p).ComputeAlignedRange()
                if not r.IsEmpty():
                    c = (r.GetMin() + r.GetMax()) * 0.5
                    return Gf.Vec3d(c[0], c[1], r.GetMax()[2])
                return _body_pose(self.stage, t)[0]
        return None

    def goto(self, k):
        now = time.time()
        if self.k >= 0:
            self.log(f"guide: step {self.k + 1}/{len(self.steps)} DONE after {now - self.t_step:.1f} s "
                     f"(total {now - self.t0:.1f} s)")
        self.k, self.t_step = k, now
        step = self.steps[k]
        self.tgt = self._target(step)
        chk = step.get("check", {"type": "none"})
        if chk.get("type") == "moved":
            self.start_pos[k] = _body_pose(self.stage, chk["body"])[0]
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.tex_attr.Set(Sdf.AssetPath(self._png(k)))
            vis = UsdGeom.Imageable(self.stage.GetPrimAtPath(ROOT + "/pillar"))
            if self.tgt is None:
                vis.MakeInvisible()
            else:
                vis.MakeVisible()
                self.pil_t.Set(Gf.Vec3d(self.tgt[0], self.tgt[1], 0.0))
        self.log(f"guide: step {k + 1}/{len(self.steps)}: {step.get('log', step.get('text', ''))!s}")
        if chk.get("type") == "none":
            self.done = True
            self.log(f"guide '{self.id}': finished in {now - self.t0:.1f} s")

    def _joints(self, prim, names):
        key = (prim, tuple(names))
        if key not in self.joint_paths:
            p = self.stage.GetPrimAtPath(prim)
            self.joint_paths[key] = [str(q.GetPath()) for q in Usd.PrimRange(p) if q.GetName() in names
                                     and q.IsA(UsdPhysics.Joint)] if p else []
            self.log(f"guide: joints for {prim} {names}: {self.joint_paths[key]}")
        return self.joint_paths[key]

    def check(self, head):
        chk = self.steps[self.k].get("check", {"type": "none"})
        ty = chk.get("type")
        if ty == "near":
            if head is None or self.tgt is None:
                return False
            return math.hypot(head[0] - self.tgt[0], head[1] - self.tgt[1]) < float(chk.get("r", 1.3))
        if ty == "joint_ge":
            for jp in self._joints(chk["prim"], chk["joints"]):
                try:
                    if joint_value(self.stage, jp) >= float(chk["value"]):
                        return True
                except Exception:  # noqa: BLE001
                    pass
            return False
        if ty == "moved":
            p = _body_pose(self.stage, chk["body"])[0]
            return (p - self.start_pos[self.k]).GetLength() > float(chk.get("d", 0.15))
        if ty == "cap_off":
            caps = getattr(self.hands, "caps", None) if self.hands is not None else None
            s = caps.state(chk["cap"]) if caps is not None else None
            return bool(s) and not s["on"]
        return False

    def _head(self):
        try:
            from omni.kit.xr.core import XRCore
            d = XRCore.get_singleton().get_input_device("/user/head")
            if d is not None:
                return d.get_virtual_world_pose("").ExtractTranslation()
        except Exception:  # noqa: BLE001
            pass
        return None

    def update(self):
        self.frame += 1
        if self.frame % 6:
            return
        head = self._head()
        if not self.done:
            try:
                ok = self.check(head)
            except Exception as e:  # noqa: BLE001
                ok = False
                if self.frame % 600 == 0:
                    self.log(f"guide: check failed ({type(e).__name__}: {e})")
            if ok and self.k + 1 < len(self.steps):
                self._buzz()
                self.goto(self.k + 1)
        self._place(head)

    def _place(self, head):
        if head is None:
            return
        tgt = self.tgt
        if tgt is None:   # no target: keep the panel where it is, only turn it to the user
            pos = Gf.Vec3d(self.pan_t.Get() or Gf.Vec3d(head[0] + 1.6, head[1], head[2]))
        else:
            d = Gf.Vec3d(tgt[0] - head[0], tgt[1] - head[1], 0)
            d = d.GetNormalized() if d.GetLength() > 1e-6 else Gf.Vec3d(1, 0, 0)
            side = Gf.Vec3d(d[1], -d[0], 0)   # to the user's right of the line to the target: the pillar never crosses the panel
            if math.hypot(head[0] - tgt[0], head[1] - tgt[1]) < NEAR_PANEL:
                pos = Gf.Vec3d(tgt[0], tgt[1], max(tgt[2] + 0.75, head[2] + 0.25)) + side * (PANEL_W / 2 + 0.25)
            else:
                pos = Gf.Vec3d(head[0], head[1], head[2] + 0.1) + d * 1.6 + side * 0.75
        look = Gf.Vec3d(head[0] - pos[0], head[1] - pos[1], 0)
        yaw = math.degrees(math.atan2(look[1], look[0])) + 90.0   # quad normal is -Y -> face the head
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.pan_t.Set(pos)
            self.pan_r.Set(yaw)

    def _buzz(self):
        try:
            from omni.kit.xr.core import XRCore
            for h in ("left", "right"):
                d = XRCore.get_singleton().get_input_device(f"/user/hand/{h}")
                if d is not None:
                    d.trigger_haptic_pulse(intensity=0.8, duration=0.2)
        except Exception:  # noqa: BLE001
            pass
