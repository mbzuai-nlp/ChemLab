"""Rests under flat and low things (12-22 fourth wave).  Setting HOST2_RESTS=1; absent or 0 = the lab as it was (host_up.sh: default 0 since 12-22 23:52, see the end of this text).

What was wrong: the MiniFlex glass sample plate (35 x 50 x 2 mm) and the combustion boat (87 x 17 x 9 mm) lay flat on a bare bench or pad.  A person's soft
fingertip gets at a 2 mm edge on a table; a rigid fingertip does not: the finger ends of this lab's hands met the table 7 to 23 mm above the plate's edge
(lab 3, verb 220 of the calcination, five tries, both hands), and the way finder rightly refuses a goal with a finger inside the bench.  Labs that work
with such plates and boats beside a furnace set them down on kiln furniture: small alumina columns, so that the edges stand free.

What is added, by the inventory field  rests {"place:position": {"item": <container>, "kind": <KINDS key>}}  (absent: nothing changes):
  column_20        one alumina column 20 x 20 x 20 mm under the middle of the item (the plate: 7.5 mm of each long side and 15 mm of each end stand free,
                   20 mm of air under them)
  column_15x10     one alumina column 15 x 10 x 10 mm under the middle of the item, its 15 mm along the item's long axis as the item lies at the start
                   (the boat, 17 mm wide: 3.5 mm of each side wall and 36 mm of each end stand free, 10 mm of air; turned by 90 deg it still has 1 mm a side)
One column under the middle, not a pair: the place has no yaw of its own for the judge, an item set down turned must still lie.
Product: ZYLAB high-purity alumina columns, square type, standard sizes 15x10x10 and 20x20x20 mm (> 99 % Al2O3, use up to 1600 C;
https://www.zylabsolution.com/?p=8154, read 2026-12-22; the page does not say which number is the height: taken as written above).  Engineering
estimates, marked: density 3.9 g/cm3 (31 g and 5.9 g a piece), friction 0.5 / 0.4 (ground alumina against glass or ceramic).  The columns are fixed on
the bench like the lab's own pads (static bodies): a 6 g piece that a finger sweeps away would leave the place's point of rest in the air.

The same change in all three:
  bodies   a static collision box per column, at the place's own point of rest (scene.target(...).rest_w);
  drawn    the same box, visible, alumina white;
  parsed   the place's point of rest is raised by the column's height in the build's own target objects (scene.target's cache and the start targets;
           once per object), so where(), the place judge, the helper's set-down, the step's facts and the reward all measure against the top of the
           rest; an item of the field that lies at its place at the open of the task is lifted onto the rest as it lies (the build's own pose writer).
No tolerance, amount or judge changes.  facts(place key) is one line about the rest (sizes and heights only) for the step's facts; it is not called
from rua/skills/_facts.py yet (the facts of a place name the raised point of rest already, the picture shows the column).
Shown by hand 12-22 21:19 (cuo reduction, verbs 2, 150, 96, 97, 99, 130: judge read-outs OK, not ended with verb/end).  12-22 23:24: with the furnace
hook's install behind this one the lifted items lay on the bench after the first 20 steps (three fresh hosts); since 12-23 the lifted items are
named to room/standing.py, which keeps them on the rest until the physics has the column and checks them 20 steps later.
"""
from __future__ import annotations

import math
import os

ENV = "HOST2_RESTS"
ROOT = "/World/rua_rests"
COLOUR = (0.93, 0.92, 0.88)
FRICTION = (0.5, 0.4)                # static, dynamic: an estimate (see the module text)
DENSITY = 3900.0                     # kg/m3, an estimate
SOURCE = "ZYLAB alumina column, square type (zylabsolution.com/?p=8154)"
KINDS = {
    # blocks: (along the item's long axis, across it, size along, size across, height), m
    "column_20": {"blocks": ((0.0, 0.0, 0.020, 0.020, 0.020),), "size_mm": "20 x 20 x 20"},
    "column_15x10": {"blocks": ((0.0, 0.0, 0.015, 0.010, 0.010),), "size_mm": "15 x 10 x 10"},
}
STATE = {"inner": None, "rests": {}}          # place key -> {"item", "kind", "base": (x, y, z), "yaw", "height_m", "boxes": [(name, centre, size, yaw)]}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def height(kind: str) -> float:
    return max(float(b[4]) for b in KINDS[kind]["blocks"])


def boxes(kind: str, base, yaw: float) -> list:
    """[(name, centre, size, yaw)] of a rest whose foot stands on `base` (the surface point under the item's middle), the item's long axis at `yaw`."""
    c, s, out = math.cos(float(yaw)), math.sin(float(yaw)), []
    for i, (a, b, la, lb, h) in enumerate(KINDS[kind]["blocks"]):
        out.append((f"column_{i}", (float(base[0]) + c * a - s * b, float(base[1]) + s * a + c * b, float(base[2]) + 0.5 * h), (float(la), float(lb), float(h)), float(yaw)))
    return out


def _yaw(q) -> float:
    x, y, z, w = (float(c) for c in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def author(stage, path: str, parts) -> int:
    """Static boxes, drawn and solid, with the columns' friction.  An earlier open on the same stage is replaced."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    for p in (ROOT, path):
        if not stage.GetPrimAtPath(p).IsValid():
            UsdGeom.Xform.Define(stage, Sdf.Path(p))
    mp = f"{ROOT}/alumina"
    if not stage.GetPrimAtPath(mp).IsValid():
        m = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(FRICTION[0])
        pm.CreateDynamicFrictionAttr(FRICTION[1])
        pm.CreateRestitutionAttr(0.0)
    mat = UsdShade.Material(stage.GetPrimAtPath(mp))
    for name, c, s, yaw in parts:
        q = f"{path}/{name}"
        if stage.GetPrimAtPath(q).IsValid():
            stage.RemovePrim(q)
        b = UsdGeom.Cube.Define(stage, q)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddRotateZOp().Set(math.degrees(yaw))
        b.AddScaleOp().Set(Gf.Vec3f(*s))
        b.CreateDisplayColorAttr([Gf.Vec3f(*COLOUR)])
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return len(parts)


def _raise(scene, t, cid, key, h) -> tuple:
    """The point of rest of place `key` on top of the rest, in every target object the build keeps for it.  -> the surface point under the rest."""
    objs = [t]
    st = (getattr(scene, "start_targets", None) or {}).get(cid)
    for c in [st] + list((getattr(scene, "_target_cache", None) or {}).values()):
        for x in c if isinstance(c, (list, tuple)) else (c,):
            if x is not None and getattr(x, "key", None) == key and getattr(x, "rest_w", None) is not None and not any(x is o for o in objs):
                objs.append(x)
    base = tuple(float(c) for c in t.rest_w)
    if getattr(t, "_rua_rest", False):
        base = (base[0], base[1], base[2] - h)
    for x in objs:
        if not getattr(x, "_rua_rest", False):
            x.rest_w = (float(x.rest_w[0]), float(x.rest_w[1]), float(x.rest_w[2]) + h)
            x._rua_rest = True
    return base


def _lift(inner, obj, z) -> dict:
    """The item as it lies, its base at height z (the build's own pose writer, god_assist._write_pose; its cap, if any, with it)."""
    from matterix_tasks.chemlab_embodied import god_assist as GA

    p, q = inner.pose(obj)
    dz = float(z) - float(p[2])
    GA._write_pose(inner, obj, (float(p[0]), float(p[1]), float(z)), tuple(float(c) for c in q))
    cap = f"{obj}_cap"
    if cap in inner.env.scene.keys():
        pc, qc = inner.pose(cap)
        if abs(float(pc[0]) - float(p[0])) < 0.05 and abs(float(pc[1]) - float(p[1])) < 0.05:
            GA._write_pose(inner, cap, (float(pc[0]), float(pc[1]), float(pc[2]) + dz), tuple(float(c) for c in qc))
    return {"lifted_mm": round(dz * 1e3, 1)}


def install(inner, inv, locate, stage=None) -> dict:
    """locate(inner, place key) -> world location (room/port.py).  -> {place key: what was made}; {} without the field or the setting."""
    want = (inv or {}).get("rests") or {}
    STATE["inner"], STATE["rests"] = inner, {}
    if not want or not on():
        return {}
    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    scene, out = inner.scene, {}
    for key, w in want.items():
        cid, kind = w["item"], w["kind"]
        t = scene.target(dict(locate(inner, key)), cid)
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "rest_w", None) is None:
            out[key] = "no point of rest there"
            continue
        h, obj = height(kind), scene.containers.get(cid, cid)
        base = _raise(scene, t, cid, key, h)
        p, q = inner.pose(obj)
        here = abs(float(p[0]) - base[0]) < 0.01 and abs(float(p[1]) - base[1]) < 0.01 and float(p[2]) < base[2] + h + 0.005
        try:
            yaw = _yaw(q) if here else float(scene.rest_yaw(cid, t))
        except Exception:  # noqa: BLE001 - a place without a yaw of its own: the place's
            yaw = float(getattr(t, "yaw_w", 0.0) or 0.0)
        bx = boxes(kind, base, yaw)
        author(stage, f"{ROOT}/{key.replace(':', '_')}", bx)
        STATE["rests"][key] = {"item": cid, "kind": kind, "base": base, "yaw": yaw, "height_m": h, "boxes": bx}
        out[key] = {"item": cid, "kind": kind, "base": [round(c, 4) for c in base], "yaw_deg": round(math.degrees(yaw), 1), "top_z": round(base[2] + h, 4)}
        if here and float(p[2]) < base[2] + h - 0.001:         # it lies at its place at the open: onto the rest, as it lies
            out[key]["start"] = _lift(inner, obj, base[2] + h + (float(p[2]) - base[2]))
            from . import standing as STD                      # 12-23: kept there until the physics has the column, then checked (room/standing.py)

            STD.expect(obj, f"rests {key}", [(f"{ROOT}/{key.replace(':', '_')}/{n}", c) for n, c, _s, _y in bx],
                       at=((float(p[0]), float(p[1]), float(p[2]) + h), tuple(float(c) for c in q)))
    (inner.__dict__.get("_where_places_cache") or {}).clear()     # where()'s list of places per container: made anew from the raised targets
    return out


def facts(key: str):
    """One line for the step's facts about the rest at a place (None: no rest there): what it is, its sizes, the heights."""
    r = STATE["rests"].get(key)
    if r is None:
        return None
    k = KINDS[r["kind"]]
    top, z0 = r["base"][2] + r["height_m"], r["base"][2]
    la, lb = (k["blocks"][0][2] * 1e3, k["blocks"][0][3] * 1e3)
    return (f"The place {key} is the top of a rest: an alumina column of {k['size_mm']} mm fixed on the surface, its middle at [{r['base'][0]:.3f}, {r['base'][1]:.3f}], "
            f"{la:.0f} mm along yaw {math.degrees(r['yaw']):.0f} deg and {lb:.0f} mm across; its top is at z {top:.3f}, the surface around it at z {z0:.3f}.")
