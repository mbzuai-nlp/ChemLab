"""Write a layer over a lab's USD stage that Unreal's importer reads with its materials (any python with OpenUSD, no graphics card).

UE5's USD importer reads UsdPreviewSurface.  Part of a lab's materials only have an MDL surface (Isaac's OmniPBR / OmniGlass, V-Ray
.mdl files) and would arrive grey.  This script writes a small layer that

  * sublayers the original stage (the lab's files are not modified),
  * de-instances instanceable prims (UE cannot see materials inside USD prototypes from
    an override; it still dedupes identical meshes on import),
  * adds a UsdPreviewSurface translated from the MDL parameters to every material that
    has no universal surface:
      OmniPBR   diffuse colour/texture (+ tint), roughness, metallic, ORM texture, normal map,
                emission (colour/texture x intensity), opacity, texture_scale
      OmniGlass / OmniSurface_Glass  glass colour, IOR, low opacity
      V-Ray .mdl  Diffuse colour or bitmap, 1 - reflection_glossiness, metalness,
                refraction -> translucent, self-illumination
  * copies stage metadata (Z up, metres).

    python usd_for_ue5.py <src.usda> <out.usda> [--emissive-scale 0.05]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def _get(sh: UsdShade.Shader, name, default=None):
    i = sh.GetInput(name)
    if i:
        v = i.Get()
        if v is not None:
            return v
    return default


def _asset(sh, name):
    v = _get(sh, name)
    if isinstance(v, Sdf.AssetPath):
        p = v.resolvedPath or v.path
        return p or None
    return None


class Builder:
    def __init__(self, stage, mat_path: Sdf.Path):
        self.stage = stage
        self.base = mat_path.AppendChild("UE5Preview")
        UsdGeom.Scope.Define(stage, self.base)
        self.ps = UsdShade.Shader.Define(stage, self.base.AppendChild("Surface"))
        self.ps.CreateIdAttr("UsdPreviewSurface")
        self._st = None
        self._n = 0

    def st(self, scale=None):
        if self._st is None:
            r = UsdShade.Shader.Define(self.stage, self.base.AppendChild("StReader"))
            r.CreateIdAttr("UsdPrimvarReader_float2")
            r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            out = r.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            if scale and tuple(scale) != (1.0, 1.0):
                t = UsdShade.Shader.Define(self.stage, self.base.AppendChild("StScale"))
                t.CreateIdAttr("UsdTransform2d")
                t.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(out)
                t.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale))
                out = t.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            self._st = out
        return self._st

    def tex(self, path, srgb=True, scale=None, out="rgb", tint=None, bias=None):
        self._n += 1
        t = UsdShade.Shader.Define(self.stage, self.base.AppendChild(f"Tex{self._n}"))
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(path))
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(self.st(scale))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if srgb else "raw")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if tint is not None:
            t.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(tint[0], tint[1], tint[2], 1.0))
        if bias is not None:
            t.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        typ = Sdf.ValueTypeNames.Float3 if out in ("rgb",) else Sdf.ValueTypeNames.Float
        return t.CreateOutput(out, typ)

    def set(self, name, value=None, src=None):
        typ = {"diffuseColor": Sdf.ValueTypeNames.Color3f, "emissiveColor": Sdf.ValueTypeNames.Color3f,
               "normal": Sdf.ValueTypeNames.Normal3f}.get(name, Sdf.ValueTypeNames.Float)
        i = self.ps.CreateInput(name, typ)
        if src is not None:
            i.ConnectToSource(src)
        elif value is not None:
            i.Set(Gf.Vec3f(*value) if typ != Sdf.ValueTypeNames.Float else float(value))

    def bind(self, mat: UsdShade.Material):
        mat.CreateSurfaceOutput().ConnectToSource(self.ps.ConnectableAPI(), "surface")


def conv_omnipbr(b: Builder, sh, emissive_scale):
    scale = _get(sh, "texture_scale")
    scale = (float(scale[0]), float(scale[1])) if scale is not None else None
    tint = _get(sh, "diffuse_tint", Gf.Vec3f(1, 1, 1))
    dt = _asset(sh, "diffuse_texture")
    if dt:
        b.set("diffuseColor", src=b.tex(dt, True, scale, tint=tint))
    else:
        c = _get(sh, "diffuse_color_constant", Gf.Vec3f(0.2, 0.2, 0.2))
        b.set("diffuseColor", [c[i] * tint[i] for i in range(3)])
    orm = _asset(sh, "ORM_texture") if _get(sh, "enable_ORM_texture", False) else None
    if orm:
        b.set("roughness", src=b.tex(orm, False, scale, out="g"))
        b.set("metallic", src=b.tex(orm, False, scale, out="b"))
    else:
        rt = _asset(sh, "reflectionroughness_texture")
        b.set("roughness", src=b.tex(rt, False, scale, out="r")) if rt else \
            b.set("roughness", _get(sh, "reflection_roughness_constant", 0.5))
        mt = _asset(sh, "metallic_texture")
        b.set("metallic", src=b.tex(mt, False, scale, out="r")) if mt else \
            b.set("metallic", _get(sh, "metallic_constant", 0.0))
    nt = _asset(sh, "normalmap_texture")
    if nt:
        b.set("normal", src=b.tex(nt, False, scale, tint=(2, 2, 2), bias=(-1, -1, -1, 0)))
    if _get(sh, "enable_emission", False):
        k = float(_get(sh, "emissive_intensity", 40.0)) * emissive_scale
        ec = _get(sh, "emissive_color", Gf.Vec3f(1, 0.1, 0.1))
        et = _asset(sh, "emissive_color_texture")
        if et:
            b.set("emissiveColor", src=b.tex(et, True, scale, tint=(k, k, k)))
        else:
            b.set("emissiveColor", [ec[i] * k for i in range(3)])
    if _get(sh, "enable_opacity", False):
        b.set("opacity", _get(sh, "opacity_constant", 1.0))
    return "OmniPBR"


def conv_glass(b: Builder, sh):
    c = _get(sh, "glass_color", Gf.Vec3f(1, 1, 1))
    b.set("diffuseColor", [0.8 * c[0], 0.8 * c[1], 0.8 * c[2]])
    b.set("roughness", _get(sh, "frosting_roughness", 0.0))
    b.set("opacity", 0.15)
    b.set("ior", _get(sh, "glass_ior", 1.5))
    return "OmniGlass"


_NUM = r"(-?[0-9.]+)f?"


def conv_vray(b: Builder, mdl_file: str, emissive_scale):
    txt = Path(mdl_file).read_text(encoding="utf-8", errors="ignore")

    def col(name):
        m = re.search(rf"\b{name}\s*:\s*color\(\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\)", txt)
        return [float(m.group(i)) for i in (1, 2, 3)] if m else None

    def num(name, d):
        m = re.search(rf"\b{name}\s*:\s*{_NUM}", txt)
        return float(m.group(1)) if m else d

    m = re.search(r"\bDiffuse\s*:[^;]*?texture_2d\(\s*\"([^\"]+)\"", txt, re.S)
    if m and not re.search(r"\bDiffuse\s*:\s*color\(", txt):
        p = (Path(mdl_file).parent / m.group(1)).resolve()
        b.set("diffuseColor", src=b.tex(str(p), True))
    else:
        b.set("diffuseColor", col("Diffuse") or [0.6, 0.6, 0.6])
    gl = num("reflection_glossiness", 0.6)
    refl = col("Reflection") or [0, 0, 0]
    b.set("roughness", max(0.05, 1.0 - gl) if max(refl) > 0.02 else 0.8)
    b.set("metallic", num("reflection_metalness", 0.0))
    refr = col("Refraction") or [0, 0, 0]
    if max(refr) > 0.3:
        b.set("opacity", 0.2)
        b.set("ior", num("refraction_ior", 1.5))
    si = col("self_illumination") or [0, 0, 0]
    if max(si) > 0:
        k = num("self_illumination_multiplier", 1.0) * 40.0 * emissive_scale
        b.set("emissiveColor", [v * k for v in si])
    return "VRay"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--emissive-scale", type=float, default=0.05)
    a = ap.parse_args()
    src = str(Path(a.src).resolve())
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    srcst = Usd.Stage.Open(src)
    ov = Sdf.Layer.CreateNew(str(out))
    ov.subLayerPaths.append(src)
    st = Usd.Stage.Open(ov)
    st.SetEditTarget(Usd.EditTarget(ov))
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(srcst))
    UsdGeom.SetStageMetersPerUnit(st, UsdGeom.GetStageMetersPerUnit(srcst))
    if srcst.GetDefaultPrim():
        st.SetDefaultPrim(st.GetPrimAtPath(srcst.GetDefaultPrim().GetPath()))
    deinst = 0
    for _ in range(6):  # nested instances become visible after each round
        found = [p for p in st.Traverse() if p.IsInstance()]
        if not found:
            break
        for p in found:
            p.SetInstanceable(False)
        deinst += len(found)
    stats = {"deinstanced": deinst, "converted": {}, "skipped_no_surface": 0, "failed": []}
    for p in st.Traverse():
        if p.GetTypeName() != "Material":
            continue
        m = UsdShade.Material(p)
        o1 = m.GetSurfaceOutput()
        if o1 and o1.HasConnectedSource():
            continue
        o2 = m.GetSurfaceOutput("mdl")
        if not (o2 and o2.HasConnectedSource()):
            stats["skipped_no_surface"] += 1
            continue
        sh = UsdShade.Shader(o2.GetConnectedSources()[0][0].source.GetPrim())
        sa = sh.GetSourceAsset("mdl")
        name = Path(str(sa.path)).name if sa else ""
        try:
            b = Builder(st, p.GetPath())
            if name == "OmniPBR.mdl":
                kind = conv_omnipbr(b, sh, a.emissive_scale)
            elif name.startswith("OmniGlass") or "Glass" in str(sh.GetSourceAssetSubIdentifier("mdl") or ""):
                kind = conv_glass(b, sh)
            elif sa and sa.resolvedPath and Path(sa.resolvedPath).exists():
                kind = conv_vray(b, sa.resolvedPath, a.emissive_scale)
            else:
                b.set("diffuseColor", [0.6, 0.6, 0.6])
                b.set("roughness", 0.5)
                kind = "fallback"
            b.bind(m)
            stats["converted"][kind] = stats["converted"].get(kind, 0) + 1
        except Exception as e:  # noqa: BLE001
            stats["failed"].append(f"{p.GetPath()}: {e}")
    ov.Save()
    print(json.dumps(stats, indent=1)[:4000])


if __name__ == "__main__":
    main()
