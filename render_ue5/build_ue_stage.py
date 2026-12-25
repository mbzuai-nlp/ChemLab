"""Turn an export (export_from_usd.py: export.json, which names the USD stage) into a USD stage that Unreal's importer takes well.
Any python with OpenUSD and numpy, no graphics card.

    python build_ue_stage.py <export_dir> <out_dir> [looks.json]

looks.json (optional): other looks for some things, appearance only: {"rules": [{"id", "path": regex on the gprim path of the source,
"set": {"srgb": [r, g, b] 0-255, "roughness", "metallic", "opacity"}}]}; the first rule that matches replaces the material.  The
source files are never changed.

Output (out_dir): scene.usda, textures/*, bodies.json.  The stage has
  /Root/Bodies/<prim>   one Xform per MOVING body of the pose packet (robot links, containers + caps, instrument root and links),
                        kind=component (UE collapses it into one static mesh + one actor whose label is <prim>), geometry in the
                        body frame (identity transform at rest; the render server sets its world pose per request)
  /Root/Static/<prim>   everything else that renders, world-baked, one component per top-level group (bench, pads, holders ...)
  /Root/Lights/*        the stage's lights
  /Root/Looks/M_<k>     one UsdPreviewSurface material per source material (UsdPreviewSurface copied with its texture inputs;
                        MDL OmniPBR / glass / V-Ray .mdl translated by usd_for_ue5.py)
Parts of a mesh with their own material (GeomSubsets) keep it.
What renders = Mesh / Cube / Cylinder / Sphere gprims with purpose default|render whose computed visibility is not invisible
(collision proxies are invisible or guide in these assets).  Cube / Cylinder / Sphere are tessellated to Mesh (UE's importer
gets plain meshes only).  bodies.json: {body name: {prim, usd_path, source_prim, n_meshes}} + missing bodies + rigid bodies
that are not in the packet (static in UE: their pose is the USD spawn pose).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

HERE = Path(__file__).resolve().parent


def _load_conv():
    """usd_for_ue5.py's MDL converters"""
    spec = importlib.util.spec_from_file_location("usd_for_ue5", str(HERE / "usd_for_ue5.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CONV = _load_conv()
_set0 = CONV.Builder.set


def _set(self, name, value=None, src=None):
    if GLASS == "opaque" and name in ("opacity", "ior"):
        return
    return _set0(self, name, value, src)


CONV.Builder.set = _set
GLASS = os.environ.get("CHEMLAB_UE5_GLASS", "opaque")   # default opaque: UE's SceneCapture does not draw translucent glass; "translucent" keeps opacity/ior
GPRIMS = ("Mesh", "Cube", "Cylinder", "Sphere", "Capsule", "Cone")


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return s if s and not s[0].isdigit() else "_" + s


def rigid(m: Gf.Matrix4d) -> Gf.Matrix4d:
    """The rotation + translation of a (row-vector) world matrix, scale/shear removed."""
    r = m.ExtractRotationMatrix()
    r = Gf.Matrix3d(r).GetOrthonormalized()
    out = Gf.Matrix4d(1.0)
    out.SetRotateOnly(r)
    out.SetTranslateOnly(m.ExtractTranslation())
    return out


def renders(p: Usd.Prim) -> bool:
    im = UsdGeom.Imageable(p)
    return im.ComputeVisibility() != UsdGeom.Tokens.invisible and im.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


# ------------------------------------------------------------------------------------------------ geometry
def tess_cube(size):
    h = size / 2.0
    faces = [((1, 0, 0), [(h, -h, -h), (h, h, -h), (h, h, h), (h, -h, h)]),
             ((-1, 0, 0), [(-h, h, -h), (-h, -h, -h), (-h, -h, h), (-h, h, h)]),
             ((0, 1, 0), [(h, h, -h), (-h, h, -h), (-h, h, h), (h, h, h)]),
             ((0, -1, 0), [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)]),
             ((0, 0, 1), [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]),
             ((0, 0, -1), [(-h, h, -h), (h, h, -h), (h, -h, -h), (-h, -h, -h)])]
    pts, idx, nrm, uv = [], [], [], []
    for n, quad in faces:
        b = len(pts)
        pts += quad
        idx += [b, b + 1, b + 2, b + 3]
        nrm += [n] * 4
        uv += [(0, 0), (1, 0), (1, 1), (0, 1)]
    return pts, [4] * 6, idx, nrm, uv


def _axis_map(axis):
    # maps local (a, b, c) with c along the axis to xyz
    return {"X": lambda a, b, c: (c, a, b), "Y": lambda a, b, c: (b, c, a)}.get(axis, lambda a, b, c: (a, b, c))


def tess_cylinder(radius, height, axis, seg=32, cone=False):
    f = _axis_map(axis)
    h = height / 2.0
    pts, cnt, idx, nrm, uv = [], [], [], [], []
    top_r = 0.0 if cone else radius
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        b = len(pts)
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        pts += [f(radius * c0, radius * s0, -h), f(radius * c1, radius * s1, -h), f(top_r * c1, top_r * s1, h), f(top_r * c0, top_r * s0, h)]
        cnt.append(4)
        idx += [b, b + 1, b + 2, b + 3]
        nrm += [f(c0, s0, 0), f(c1, s1, 0), f(c1, s1, 0), f(c0, s0, 0)]
        uv += [(i / seg, 0), ((i + 1) / seg, 0), ((i + 1) / seg, 1), (i / seg, 1)]
    for z, sgn, r in ((h, 1, top_r), (-h, -1, radius)):
        if r <= 0:
            continue
        b = len(pts)
        ring = [f(r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z) for i in range(seg)]
        pts += ring
        cnt.append(seg)
        idx += list(range(b, b + seg)) if sgn > 0 else list(range(b + seg - 1, b - 1, -1))
        nrm += [f(0, 0, sgn)] * seg
        uv += [(0.5 + 0.5 * math.cos(2 * math.pi * i / seg), 0.5 + 0.5 * math.sin(2 * math.pi * i / seg)) for i in range(seg)]
    return pts, cnt, idx, nrm, uv


def tess_sphere(radius, seg=24, rings=12):
    pts, cnt, idx, nrm, uv = [], [], [], [], []
    for j in range(rings):
        for i in range(seg):
            quad = []
            for (ii, jj) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                th, ph = math.pi * jj / rings, 2 * math.pi * ii / seg
                n = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th))
                quad.append(n)
            b = len(pts)
            pts += [tuple(radius * c for c in n) for n in quad]
            nrm += quad
            uv += [(0, 0)] * 4
            cnt.append(4)
            idx += [b, b + 1, b + 2, b + 3]
    return pts, cnt, idx, nrm, uv


def write_mesh(st, path, src: Usd.Prim, xf: Gf.Matrix4d, stats) -> UsdGeom.Mesh | None:
    t = src.GetTypeName()
    m = UsdGeom.Mesh.Define(st, path)
    if t == "Mesh":
        s = UsdGeom.Mesh(src)
        pts = s.GetPointsAttr().Get()
        if not pts:
            st.RemovePrim(path)
            return None
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr(s.GetFaceVertexCountsAttr().Get())
        m.CreateFaceVertexIndicesAttr(s.GetFaceVertexIndicesAttr().Get())
        n = s.GetNormalsAttr()
        if n and n.Get():
            m.CreateNormalsAttr(n.Get())
            m.SetNormalsInterpolation(s.GetNormalsInterpolation())
        o = s.GetOrientationAttr().Get()
        if o:
            m.CreateOrientationAttr(o)
        pv = UsdGeom.PrimvarsAPI(src)
        for name in ("st", "st0", "UVMap", "uv"):
            p = pv.GetPrimvar(name)
            if p and p.HasValue():
                v = p.ComputeFlattened()
                if v:
                    q = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, p.GetInterpolation())
                    q.Set(Vt.Vec2fArray([Gf.Vec2f(float(a[0]), float(a[1])) for a in v]))
                    break
        stats["mesh"] = stats.get("mesh", 0) + 1
    else:
        if t == "Cube":
            g = tess_cube(float(UsdGeom.Cube(src).GetSizeAttr().Get() or 2.0))
        elif t in ("Cylinder", "Cone"):
            c = UsdGeom.Cylinder(src) if t == "Cylinder" else UsdGeom.Cone(src)
            g = tess_cylinder(float(c.GetRadiusAttr().Get() or 1.0), float(c.GetHeightAttr().Get() or 2.0), str(c.GetAxisAttr().Get() or "Z"),
                              cone=(t == "Cone"))
        elif t == "Sphere":
            g = tess_sphere(float(UsdGeom.Sphere(src).GetRadiusAttr().Get() or 1.0))
        else:
            stats.setdefault("skipped_types", {})
            stats["skipped_types"][t] = stats["skipped_types"].get(t, 0) + 1
            st.RemovePrim(path)
            return None
        pts, cnt, idx, nrm, uv = g
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
        m.CreateFaceVertexCountsAttr(cnt)
        m.CreateFaceVertexIndicesAttr(idx)
        m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in nrm]))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray([Gf.Vec2f(*u) for u in uv]))
        stats[t.lower()] = stats.get(t.lower(), 0) + 1
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    ds = UsdGeom.Gprim(src).GetDoubleSidedAttr().Get()
    m.CreateDoubleSidedAttr(bool(ds))
    m.AddTransformOp().Set(xf)
    return m


# ------------------------------------------------------------------------------------------------ materials
class Mats:
    def __init__(self, st, tex_dir: Path, appearance=None):
        self.st, self.tex_dir, self.cache, self.n = st, tex_dir, {}, 0
        self.rules = [(r["id"], re.compile(r["path"]), r["set"]) for r in (appearance or {}).get("rules", [])]
        self.applied = {r[0]: 0 for r in self.rules}
        self.kinds = {}
        self.missing_tex = set()                       # texture paths the source names but that do not resolve to a file
        UsdGeom.Scope.Define(st, "/Root/Looks")

    def tex(self, path: str) -> str:
        if not path or not os.path.exists(path):
            if path:
                self.missing_tex.add(str(path))
            return ""
        h = hashlib.sha1(path.encode()).hexdigest()[:8]
        dst = self.tex_dir / f"{h}_{Path(path).name}"
        if not dst.exists():
            self.tex_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
        return f"./textures/{dst.name}"

    def _new(self, kind):
        self.n += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        return UsdShade.Material.Define(self.st, f"/Root/Looks/M_{self.n:04d}")

    def _value_of(self, inp):
        attrs = inp.GetValueProducingAttributes()
        if not attrs:
            return None, None
        a = attrs[0]
        if UsdShade.Output.IsOutput(a):
            sh = UsdShade.Shader(a.GetPrim())
            return None, (sh, UsdShade.Output(a).GetBaseName())
        return a.Get(), None

    def preview(self, src_sh: UsdShade.Shader):
        mat = self._new("UsdPreviewSurface")
        b = CONV.Builder(self.st, mat.GetPath())
        for inp in src_sh.GetInputs():
            name = inp.GetBaseName()
            v, conn = self._value_of(inp)
            if conn is not None:
                sh, out = conn
                if sh.GetIdAttr().Get() == "UsdUVTexture":
                    f = self._value_of(sh.GetInput("file"))[0] if sh.GetInput("file") else None
                    p = self.tex((f.resolvedPath or f.path) if f else "")
                    if f and not p and not f.resolvedPath:
                        self.missing_tex.add(str(f.path))
                    if p:
                        cs = self._value_of(sh.GetInput("sourceColorSpace"))[0] if sh.GetInput("sourceColorSpace") else None
                        srgb = (cs != "raw") if cs else name in ("diffuseColor", "emissiveColor")
                        b.set(name, src=b.tex(p, srgb, out=out if out in ("rgb", "r", "g", "b", "a") else "rgb"))
                continue
            if v is None:
                continue
            if name in ("diffuseColor", "emissiveColor"):
                b.set(name, [float(c) for c in v])
            elif name in ("roughness", "metallic", "opacity", "ior", "clearcoat", "clearcoatRoughness", "opacityThreshold", "occlusion"):
                if name in ("opacity", "ior", "opacityThreshold") and GLASS == "opaque" and name != "opacityThreshold":
                    self.kinds["glass_made_opaque"] = self.kinds.get("glass_made_opaque", 0) + (name == "opacity" and float(v) < 1)
                    continue
                b.set(name, float(v))
        b.bind(mat)
        return mat

    def mdl(self, sh: UsdShade.Shader):
        sa = sh.GetSourceAsset("mdl")
        name = Path(str(sa.path)).name if sa else ""
        sub = str(sh.GetSourceAssetSubIdentifier("mdl") or "")
        mat = self._new("mdl")
        b = CONV.Builder(self.st, mat.GetPath())
        if name == "OmniPBR.mdl":
            CONV.conv_omnipbr(b, _Rewire(sh, self), 0.05)
        elif name.startswith("OmniGlass") or "Glass" in sub:
            CONV.conv_glass(b, sh)
        elif sa and sa.resolvedPath and Path(sa.resolvedPath).exists():
            CONV.conv_vray(_TexBuilder(b, self), sa.resolvedPath, 0.05)
        else:
            b.set("diffuseColor", [0.6, 0.6, 0.6])
            b.set("roughness", 0.5)
        b.bind(mat)
        return mat

    def color(self, rgb, opacity=1.0):
        key = ("c", tuple(round(float(c), 3) for c in rgb), round(float(opacity), 3))
        if key not in self.cache:
            mat = self._new("displayColor")
            b = CONV.Builder(self.st, mat.GetPath())
            b.set("diffuseColor", [float(c) for c in rgb])
            b.set("roughness", 0.5)
            if opacity < 1.0:
                b.set("opacity", float(opacity))
            b.bind(mat)
            self.cache[key] = mat
        return self.cache[key]

    def override(self, p: Usd.Prim):
        """The appearance layer's material for a source gprim, or None."""
        path = str(p.GetPath())
        for rid, rx, st_ in self.rules:
            if not rx.search(path):
                continue
            self.applied[rid] += 1
            key = ("appearance", rid)
            if key not in self.cache:
                mat = self._new("appearance")
                b = CONV.Builder(self.st, mat.GetPath())
                b.set("diffuseColor", [srgb_to_linear(c / 255.0) for c in st_["srgb"]])
                b.set("roughness", float(st_.get("roughness", 0.5)))
                b.set("metallic", float(st_.get("metallic", 0.0)))
                if float(st_.get("opacity", 1.0)) < 1.0:
                    b.set("opacity", float(st_["opacity"]))          # dropped by _set when GLASS == "opaque"
                b.bind(mat)
                self.cache[key] = mat
            return self.cache[key]
        return None

    def for_material(self, m):
        """The translated material of a source UsdShade.Material, or None (no usable surface)."""
        if m:
            key = str(m.GetPath())
            if key in self.cache:
                return self.cache[key]
            o = m.GetSurfaceOutput()
            if o and o.HasConnectedSource():
                src = UsdShade.Shader(o.GetConnectedSources()[0][0].source.GetPrim())
                out = self.preview(src) if src.GetIdAttr().Get() == "UsdPreviewSurface" else None
            else:
                o2 = m.GetSurfaceOutput("mdl")
                out = self.mdl(UsdShade.Shader(o2.GetConnectedSources()[0][0].source.GetPrim())) if o2 and o2.HasConnectedSource() else None
            if out is not None:
                self.cache[key] = out
                return out
        return None

    def for_prim(self, p: Usd.Prim):
        o = self.override(p)
        if o is not None:
            return o
        m, _rel = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        out = self.for_material(m)
        if out is not None:
            return out
        dc = UsdGeom.Gprim(p).GetDisplayColorAttr().Get() if p.IsA(UsdGeom.Gprim) else None
        do = UsdGeom.Gprim(p).GetDisplayOpacityAttr().Get() if p.IsA(UsdGeom.Gprim) else None
        return self.color(dc[0] if dc else (0.5, 0.5, 0.5), do[0] if do else 1.0)


class _Rewire:
    """Shader proxy for usd_for_ue5's OmniPBR converter: texture inputs come back as local copies under ./textures."""

    def __init__(self, sh, mats):
        self.sh, self.mats = sh, mats

    def GetInput(self, name):
        i = self.sh.GetInput(name)
        if not i:
            return i
        attrs = i.GetValueProducingAttributes()          # values may sit on the Material's interface inputs
        v = attrs[0].Get() if attrs and not UsdShade.Output.IsOutput(attrs[0]) else i.Get()
        if isinstance(v, Sdf.AssetPath):
            p = self.mats.tex(v.resolvedPath or v.path)
            return _ConstInput(Sdf.AssetPath(p) if p else None)
        return _ConstInput(v)


class _ConstInput:
    def __init__(self, v):
        self.v = v

    def __bool__(self):
        return True

    def Get(self):
        return self.v


class _TexBuilder:
    """Builder proxy for the V-Ray converter: bitmap paths copied under ./textures."""

    def __init__(self, b, mats):
        self.b, self.mats = b, mats

    def tex(self, path, *a, **k):
        return self.b.tex(self.mats.tex(path) or path, *a, **k)

    def __getattr__(self, n):
        return getattr(self.b, n)


# ------------------------------------------------------------------------------------------------ main
def resolve_bodies(S, pk):
    """packet body -> source prim (the body frame).  Instrument roots: the first rigid body under the articulation prim (its
    root link: the packet gives root_link poses); instrument links: the rigid body of that name under it."""
    out, missing = {}, []
    for b in pk["bodies"]:
        path = (b.get("usd_path") or "").replace("env_.*", "env_0")
        p = S.GetPrimAtPath(path) if path else Usd.Prim()
        name = b["name"]
        if p and p.IsValid() and p.HasAPI(UsdPhysics.RigidBodyAPI):
            out[name] = p
            continue
        if "/" in name and not name.startswith("robot/"):
            art_path = path.rsplit("/", 1)[0]
            link = name.split("/", 1)[1]
            art = S.GetPrimAtPath(art_path)
            hit = [q for q in Usd.PrimRange(art) if q.GetName() == link and q.HasAPI(UsdPhysics.RigidBodyAPI)] if art else []
            if hit:
                out[name] = hit[0]
                continue
        elif p and p.IsValid():
            hit = [q for q in Usd.PrimRange(p) if q.HasAPI(UsdPhysics.RigidBodyAPI)]
            if hit:
                out[name] = hit[0]
                continue
        missing.append(name)
    return out, missing


def main():
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        raise SystemExit(__doc__)
    exp, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    E = json.loads((exp / "export.json").read_text())
    pk = E["pose_packet"]
    S = Usd.Stage.Open(str(E.get("stage") or exp / "stage_flat.usdc"))
    region = E.get("region")                    # only things near this point (whole labs): {"center": [x, y], "radius": m}
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

    def outside(p):
        b = bbc.ComputeWorldBound(p).ComputeAlignedRange()
        if b.IsEmpty():
            return True
        (x, y), r = region["center"], region["radius"]
        return math.hypot(max(b.GetMin()[0] - x, 0, x - b.GetMax()[0]), max(b.GetMin()[1] - y, 0, y - b.GetMax()[1])) > r

    xc = UsdGeom.XformCache()
    bodies, missing = resolve_bodies(S, pk)
    body_of = {str(p.GetPath()): n for n, p in bodies.items()}

    st = Usd.Stage.CreateNew(str(out / "scene.usda"))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(st, "/Root/Bodies")
    UsdGeom.Scope.Define(st, "/Root/Static")
    ap_path = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("CHEMLAB_UE5_LOOKS", "")
    appearance = json.loads(Path(ap_path).read_text()) if ap_path else None
    mats = Mats(st, out / "textures", appearance)
    n_subsets = 0
    stats, info = {}, {}
    prim_name = {}
    for n, p in bodies.items():
        pn = "rb_" + safe(n) + "_b"            # UE renumbers a trailing _<digits>: end every name with a letter
        prim_name[n] = pn
        x = UsdGeom.Xform.Define(st, f"/Root/Bodies/{pn}")
        Usd.ModelAPI(x.GetPrim()).SetKind("component")
        pose = next(b["pose"] for b in pk["bodies"] if b["name"] == n)     # rest = the packet pose at export (a body no request poses
        rest = Gf.Matrix4d(1.0)                                            # stays where it was then, not at the origin)
        rest.SetRotateOnly(Gf.Quatd(float(pose[6]), Gf.Vec3d(float(pose[3]), float(pose[4]), float(pose[5]))))
        rest.SetTranslateOnly(Gf.Vec3d(*[float(c) for c in pose[:3]]))
        x.AddTransformOp().Set(rest)
        info[n] = {"prim": pn, "source_prim": str(p.GetPath()), "n_meshes": 0,
                   "usd_rest_rigid_rowvec": [list(r) for r in rigid(xc.GetLocalToWorldTransform(p))]}
    statics = {}
    k = 0
    for g in S.Traverse(Usd.TraverseInstanceProxies()):
        if g.GetTypeName() not in GPRIMS or not renders(g):
            continue
        a = g
        owner = None
        while a and a.GetPath() != Sdf.Path.absoluteRootPath:
            if str(a.GetPath()) in body_of:
                owner = body_of[str(a.GetPath())]
                break
            a = a.GetParent()
        if region and owner is None and outside(g):
            continue
        Mw = xc.GetLocalToWorldTransform(g)
        k += 1
        if owner is not None:
            Mb = rigid(xc.GetLocalToWorldTransform(bodies[owner]))
            path = f"/Root/Bodies/{prim_name[owner]}/g{k:05d}"
            xf = Mw * Mb.GetInverse()
            info[owner]["n_meshes"] += 1
        else:
            parts = str(g.GetPath()).split("/")
            grp = parts[4] if len(parts) > 4 and parts[2] in ("envs", "L6") else parts[2]
            if grp not in statics:
                sp = f"/Root/Static/st_{safe(grp)}_g"
                x = UsdGeom.Xform.Define(st, sp)
                Usd.ModelAPI(x.GetPrim()).SetKind("component")
                statics[grp] = {"prim": sp.rsplit("/", 1)[1], "n_meshes": 0}
            statics[grp]["n_meshes"] += 1
            path = f"/Root/Static/{statics[grp]['prim']}/g{k:05d}"
            xf = Mw
        m = write_mesh(st, path, g, xf, stats)
        if m is not None:
            ov = mats.override(g)
            subs = [] if (ov is not None or g.GetTypeName() != "Mesh") else [
                c for c in g.GetChildren() if c.GetTypeName() == "GeomSubset" and UsdGeom.Subset(c).GetElementTypeAttr().Get() == "face"]
            done = None
            for c in subs:                                 # per-face materials 
                sm = mats.for_material(UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial()[0])
                idx = UsdGeom.Subset(c).GetIndicesAttr().Get()
                if sm is None or not idx:
                    continue
                d = UsdGeom.Subset.CreateGeomSubset(m, safe(c.GetName()), UsdGeom.Tokens.face, idx, UsdShade.Tokens.materialBind)
                UsdShade.MaterialBindingAPI.Apply(d.GetPrim()).Bind(sm)
                done = done or sm
                n_subsets += 1
            if ov is None:                                 # faces outside every subset: the mesh's own material, else the first subset's
                own = UsdShade.MaterialBindingAPI(g).ComputeBoundMaterial()[0]
                ov = done if (done is not None and not own) else mats.for_prim(g)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(ov)
    # lights
    UsdGeom.Scope.Define(st, "/Root/Lights")
    nl = 0
    for p in S.Traverse():
        if p.GetTypeName() not in ("SphereLight", "DomeLight", "DistantLight", "RectLight", "DiskLight"):
            continue
        if UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        nl += 1
        dst = f"/Root/Lights/{safe(p.GetName())}_{nl}"
        L = st.DefinePrim(dst, p.GetTypeName())
        for a in p.GetAttributes():
            if a.GetName().startswith("inputs:") and a.HasAuthoredValue():
                L.CreateAttribute(a.GetName(), a.GetTypeName()).Set(a.Get())
        UsdGeom.Xformable(L).AddTransformOp().Set(xc.GetLocalToWorldTransform(p))
    st.GetRootLayer().Save()
    rigid_static = []
    for p in S.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in body_of:
            rigid_static.append(str(p.GetPath()))
    res = {"bodies": info, "missing_bodies": missing,
           "static_groups": statics, "rigid_not_in_packet": rigid_static, "geometry": stats, "materials": mats.kinds,
           "missing_textures": sorted(mats.missing_tex), "lights": nl,
           "geom_subsets": n_subsets, "appearance": {"file": ap_path or None, "applied_gprims": mats.applied}}
    (out / "export.json").write_text(json.dumps(E))          # the render server checks its placement against these poses
    (out / "bodies.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"bodies": len(info), "missing": missing, "empty_bodies": [n for n, v in info.items() if v["n_meshes"] == 0],
                      "static_groups": len(statics), "rigid_not_in_packet": len(rigid_static), "geometry": stats,
                      "materials": mats.kinds, "lights": nl, "geom_subsets": n_subsets, "appearance": mats.applied}, indent=1))


if __name__ == "__main__":
    main()
