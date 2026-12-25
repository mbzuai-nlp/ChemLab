"""A lab stool that stands where one stands to work, pushed aside.  Setting HOST2_STOOLS; default 0 = the rooms as shipped.

The rooms' dressing put one NVIS vinyl stool (6 kg, 0.52 x 0.54 m, 0.56 m high, a free body on the floor) straight in front of two work places:
  * lab 2, stool_05 at (22.88, 3.30): left of the balance; a body at the balance, at pads_bench or at the weighing desk could shift along the bench only to
    u -0.05 / 0.00 / 0.00 m on its left (the reach of a station is +- 0.8 m): met by a base drive at u -0.40 with 142 N;
  * lab 1, stool_01 at (1.108, 3.76): beside the GC 8890: only to u -0.25 there and 0.00 at ws_gc.
A person pushes a stool aside; these labs have no command for a stool.  Here each stands at the nearest free floor (searched on the room's own floor map in 0.1 m
steps, 40 mm off everything else) from which those five stations have their whole +- 0.8 m, no other station of the lab that a task uses loses anything, and every
walk from the bench to a used station stays open: 0.61 m away in lab 2, 0.63 m in lab 1.  Heading, body, mass and friction are as before; nothing else moves.
With it the stand at u 0 is free at ws_gc, pads_bench and ws_weigh (the room had to start a body 0.3 m to the side there).
Value: 0 / unset = none, 1 = both labs, else the labs named (lab1 or lab1,lab2).  Everything in the room's frame, m.  No robot is named."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_STOOLS"
# {lab: {layout item: (its prim under the room, new x, y of its origin)}}
MOVED = {
    "lab1": {"stool_01": ("/L6/Dressing/stool_01", (1.7076, 3.56))},
    "lab2": {"stool_05": ("/L6/Dressing/stool_05", (22.28, 3.40))},
}
STATE = {}


def of(lab) -> dict:
    """The stools of this lab that stand aside under the setting ({} = none)."""
    v = os.environ.get(ENV, "0").strip()
    name = str((lab or {}).get("lab"))
    if v in ("", "0") or (v != "1" and name not in [x.strip() for x in v.split(",")]):
        return {}
    return MOVED.get(name, {})


def _pose(M, xy) -> list:
    M = [[float(v) for v in r] for r in M]
    M[0][3], M[1][3] = float(xy[0]), float(xy[1])
    return M


def room_tables(room) -> dict | None:
    """Called at the end of tables.Room.__init__: the layout items (floor map, walks, the texts' "way is blocked by") with the stools where they stand now."""
    done = {}
    for n, (_prim, xy) in of(room.lab).items():
        it = room.items[n]
        it["M_table"], it["M"] = it["M"], _pose(it["M"], xy)
        done[n] = list(xy)
    return done or None


def build(stage, root: str, lab=None) -> dict | None:
    """The same on the live stage, before the physics starts.  root = the room's prim in the env."""
    from pxr import Gf, UsdGeom

    if lab is None:
        from rua.host2 import room as _ROOM

        lab = _ROOM.active()
    todo = of(lab) if root else {}
    done = {}
    for n, (prim, xy) in todo.items():
        p = stage.GetPrimAtPath(root + prim)
        ops = UsdGeom.Xformable(p).GetOrderedXformOps() if p and p.IsValid() else []
        if len(ops) != 1 or ops[0].GetOpName() != "xformOp:transform":
            raise RuntimeError(f"stools: {root + prim}: not one transform op ({[o.GetOpName() for o in ops]})")
        A = np.array(ops[0].Get(), float)                            # USD writes rows: the translation is the last one
        was = [round(float(v), 4) for v in A[3, :3]]
        A[3, 0], A[3, 1] = xy
        ops[0].Set(Gf.Matrix4d(*[float(v) for v in A.reshape(-1)]))
        done[n] = {"was": was, "now": [round(float(v), 4) for v in A[3, :3]]}
    if done:
        STATE[root] = done
        print(f"[host2] stools aside: {done}", flush=True)
    return done or None
