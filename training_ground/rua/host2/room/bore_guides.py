"""A bore the instrument's collision model lacks.  The Spinsolve's collision model has a 94 x 70 mm shaft through the magnet, 0.29 m deep under the seat,
where the real instrument has a narrow bore with a stop: the build holds a tube there by writing its pose once per env step (83 ms), between two writes it falls 34 mm,
and a tube let go by a hand is past the seat's 10 mm before the next look (measured: let go 3 mm above the seat, it ended on the bench under the magnet, 20 deg tilted).
Inventory field bore_guides {"unit:slot": {"half_width_m": ..., "height_m": ...}} (absent: nothing is changed): a floor at the seat and four walls around it, static,
not drawn.  The slot's own rule then finds the tube standing on its seat and keeps it as before.
12-23, HOST2_RACK_WELLS=1 (default 0): the NMR rack's wells.  The real rack (SP Bel-Art F18854-0005) has holes in its upper deck and hemispherical wells in its lower
deck that cradle the tubes' ends (Fisher Scientific 16800123, Sigma-Aldrich Z118257); the model's lower deck is a smooth plate: a tube that a wrist brushed slid on its foot until it
leaned 25 deg, 53 mm off its place, and the verb was judged KNOCKED (sensitiser k 142, the cap on and tight).  Four low walls round every used place of that rack, the
seat itself as it was; clear width and height are estimates (the wells' size is not published)."""
from __future__ import annotations

import os

ROOT = "/World/rua_bores"
WALL_M = 0.004
WELLS = {"nmr_tube_rack:": {"half_width_m": 0.004, "height_m": 0.006}}      # estimates: 8 mm clear for a 5 mm tube, 6 mm high


def boxes(seat, half_width_m: float, height_m: float, wall_m: float = WALL_M):
    """[(name, centre, size)] of the floor (its top at the seat) and the four walls standing on the seat's height."""
    x, y, z = (float(c) for c in seat)
    w, t, h, o = float(half_width_m), float(wall_m), float(height_m), 2 * (float(half_width_m) + float(wall_m))
    out = [("bore_floor", (x, y, z - 0.005), (o, o, 0.01))]
    for n, dx, dy in (("a", 1, 0), ("b", -1, 0), ("c", 0, 1), ("d", 0, -1)):
        out.append((f"bore_wall_{n}", (x + dx * (w + t / 2), y + dy * (w + t / 2), z + h / 2), (t if dx else o, t if dy else o, h)))
    return out


def author(stage, path, parts):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    for p in (ROOT, path):
        if not stage.GetPrimAtPath(p).IsValid():
            UsdGeom.Xform.Define(stage, Sdf.Path(p))
    for name, c, s in parts:
        q = f"{path}/{name}"
        if stage.GetPrimAtPath(q).IsValid():                           # an earlier open on the same stage
            stage.RemovePrim(q)
        b = UsdGeom.Cube.Define(stage, q)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddScaleOp().Set(Gf.Vec3f(*s))
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdGeom.Imageable(b.GetPrim()).MakeInvisible()


def install(inner, inv, locate, stage=None) -> dict:
    """locate(inner, place name) -> world location (port.py)."""
    want, out = dict((inv or {}).get("bore_guides") or {}), {}
    wells = {u[1]: g for u in (inv or {}).get("uses") or [] for unit, g in WELLS.items() if str(u[1]).startswith(unit)} if os.environ.get("HOST2_RACK_WELLS", "0") == "1" else {}
    for key, g in {**wells, **want}.items():
        cid = next((u[0] for u in inv.get("uses") or [] if u[1] == key), None)
        if cid is None:
            out[key] = "no item of the task goes there"
            continue
        t = inner.scene.target(dict(locate(inner, key)), cid)
        if stage is None:
            import isaaclab.sim as sim_utils

            stage = sim_utils.get_current_stage()
        well = key in wells and key not in want
        parts = boxes(t.rest_w, g["half_width_m"], g["height_m"])
        author(stage, f"{ROOT}/{key.replace(':', '_') if well else key.partition(':')[0]}", parts[1:] if well else parts)          # a well: the rack's own deck is its floor
        out[key] = {"seat": [round(float(c), 4) for c in t.rest_w], **{k: float(g[k]) for k in ("half_width_m", "height_m")}}
    return out
