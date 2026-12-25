"""A loose thing of the room that is NOT an item of the task, standing elsewhere for that task.

The rooms' own bottles that a task does not use stay where the room's layout has them, as bodies.  One of them can stand in the way of an arm
that works at an instrument beside it (lab 2: the 1 L waste bottle waste_aq_weigh, 0.3 m left of the XPR balance and 0.16 m nearer the bench's
front: the left upper arm pressed its cap with 14 N in every placing of a 50 mL tube on the pan, an earlier check).  A person slides such a
bottle aside before weighing; the lab has no command for a thing that is no task item.  So the task's inventory may say where it stands:

    "room_shift": {"<layout item under Labware>": {"env": "HOST2_X", "by": [dx, dy]}}        (m, the room's axes; "env" may be left out)

and the thing (with its cap, "<name>_cap") is written that far from its place on the live stage before the physics starts, as rua/host2/stools.py
does it for a stool.  A thing of another folder of the room is named with it: "Dressing/<item>" (12-23: lab 3's tissue box, a hand's width to
the right of the balance, stood where the elbow goes when the 1 L waste jar is put on the pan).  With "env": only while that setting is on (unset or 0 = the room as shipped).  A name that is an item of the task is NOT
moved here (the room's copy is switched off then and the task's own body stands at its record: inventory field record_shift moves that one).
No chemistry, amount, verb or judge knows the thing; the room's tables (layout.json) are not changed: no walk, pad or text reads a loose bottle
from them (checked 12-23: place._blocking takes inst / sto / prop only, colliders.json has no labware).  No robot is named."""
from __future__ import annotations

import os

import numpy as np

FOLDER = "Labware"
STATE = {}


def asked(inv=None) -> dict:
    """{layout item: (dx, dy)} of the task's inventory that hold now ({} = none)."""
    if inv is None:
        from . import carrier as _Cr

        inv = _Cr.STATE.get("inv") or {}
    out = {}
    for name, d in ((inv or {}).get("room_shift") or {}).items():
        if isinstance(d, dict):
            if d.get("env") and os.environ.get(str(d["env"]), "0").strip() in ("", "0"):
                continue
            d = d.get("by") or (0.0, 0.0)
        dx, dy = float(d[0]), float(d[1])
        if dx or dy:
            out[str(name)] = (dx, dy)
    return out


def build(stage, root: str, inv=None) -> dict | None:
    """On the live stage, before the physics starts.  root = the room's prim in the env.  -> {prim name: {was, now}} or None."""
    from pxr import Gf, UsdGeom

    todo = asked(inv) if root else {}
    items = set(((inv if inv is not None else _inv()) or {}).get("items") or {})
    done, skipped = {}, {}
    for name, (dx, dy) in todo.items():
        folder, _s, n0 = name.rpartition("/")
        if n0 in items:
            skipped[name] = "an item of the task: record_shift moves it"
            continue
        for n in (n0, n0 + "_cap"):
            p = stage.GetPrimAtPath(f"{root}/L6/{folder or FOLDER}/{n}")
            if not p or not p.IsValid() or not p.IsActive():
                if n == n0:
                    skipped[name] = "not an active body of the room"
                    break
                continue
            ops = UsdGeom.Xformable(p).GetOrderedXformOps()
            if len(ops) != 1 or ops[0].GetOpName() != "xformOp:transform":
                raise RuntimeError(f"room_shift: {p.GetPath()}: not one transform op ({[o.GetOpName() for o in ops]})")
            A = np.array(ops[0].Get(), float)                        # USD writes rows: the translation is the last one
            was = [round(float(v), 4) for v in A[3, :3]]
            A[3, 0] += dx
            A[3, 1] += dy
            ops[0].Set(Gf.Matrix4d(*[float(v) for v in A.reshape(-1)]))
            done[n] = {"was": was, "now": [round(float(v), 4) for v in A[3, :3]]}
    if done or skipped:
        STATE[root] = {"moved": done, "skipped": skipped}
        print(f"[host2] room_shift: moved {done}" + (f"; left {skipped}" if skipped else ""), flush=True)
    return done or None


def _inv():
    from . import carrier as _Cr

    return _Cr.STATE.get("inv") or {}
