"""Nothing lies under the hood's sash.  Setting HOST2_SASH_LINE: a list of labs (lab4), 1 = every lab; default 0 = the labs as they were.

Lab 4's hood: the marking plates (150 x 150 x 5 mm) of two of its places, hood_pad:P1 and P4, reach 12 mm into the sash's plane.  The sash's bottom rail comes down on them and stays
6.4 mm above shut, whatever pushes it (132 N tried); the verb that shuts it asks for 6 mm.  With the two plates out of the way the same hand shut it to 0.0 mm.  In a real hood nothing lies
in the sash's line.  Here: what of a plate lies in that line is taken off the plate, collision and drawing alike; the places themselves, and all that stands on them, stay where they are.

Written as the lab is built, before the physics starts; no file of the build changes.  Lengths in m, in the hood's own frame (its front is -y)."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_SASH_LINE"
# hood -> lo, hi of the sash's bottom rail when it is shut, measured in the live lab on 12-22 (the rail's inner face at y -0.396), with 2 mm to spare on the inner side
RAILS = {"esco_efa5uduvw": ((-0.676, -0.466, 0.030), (0.676, -0.394, 0.092))}
PADS = "pad_hood_pad_"
PLATE = 0.075                        # half a plate's side
PLAN: dict = {}                      # name of the pad -> (lo, hi) in the pad's own frame
DONE: dict = {}                      # prim path -> drawn-and-collision boxes left


def on(lab=None) -> bool:
    """Asked for at all; with a lab: for that one."""
    v = os.environ.get(ENV, "0").strip()
    return v not in ("", "0") and (lab is None or v == "1" or lab in v.replace(";", ",").split(","))


def _pose(cfg):
    """(x, y, z), rotation about the vertical - None when it leans."""
    ini = getattr(cfg, "init_state", None)
    if ini is None or getattr(ini, "pos", None) is None:
        return None
    x, y, z, w = (float(c) for c in (getattr(ini, "rot", None) or (0.0, 0.0, 0.0, 1.0)))
    if abs(x) > 1e-3 or abs(y) > 1e-3:
        return None
    return np.array([float(c) for c in ini.pos]), 2.0 * math.atan2(z, w)


def in_pad(hood, pad, lo, hi):
    """The box lo..hi of the hood's frame in the pad's: (lo, hi); None when the pad stands askew to the hood (more than 1 deg from a quarter turn)."""
    (ph, ah), (pp, ap) = hood, pad
    d = (ah - ap) % (math.pi / 2)
    if min(d, math.pi / 2 - d) > math.radians(1.0):
        return None
    def rot(a):
        return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    P = np.array([rot(ap).T @ (rot(ah) @ np.array(c, float) + ph - pp) for c in (lo, hi)])
    return P.min(0), P.max(0)


def plan(built) -> dict:
    """Which plates reach into the sash's line of the hood they lie in, and with what of them: {pad: (lo, hi)}."""
    PLAN.clear()
    for iid, (lo, hi) in RAILS.items():
        hood = _pose((getattr(built, "articulated_assets", None) or {}).get(iid))
        if hood is None:
            continue
        for name, cfg in (getattr(built, "objects", None) or {}).items():
            pad = _pose(cfg) if str(name).startswith(PADS) else None
            box = in_pad(hood, pad, lo, hi) if pad is not None else None
            if box is None:
                continue
            a, b = box
            if all(min(b[i], PLATE) - max(a[i], -PLATE) > 5e-4 for i in (0, 1)) and a[2] < 0.005 and b[2] > 0.0:
                PLAN[str(name)] = (a, b)
    return dict(PLAN)


class RepairPart:
    """host2's entry in the build's part list (phys1214.enabled): the plates of PLAN, right after they are made on the stage."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        name = next((n for n in PLAN if str(prim_path).endswith(n)), None)
        if name is None:
            return
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

        from rua.host2.door_repairs import cut_mesh

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            frame = stage.GetPrimAtPath(root)
            n = sum(cut_mesh(p, frame, *PLAN[name]) for p in Usd.PrimRange(frame) if p.IsA(UsdGeom.Mesh) and p.GetName() == "plat")
            if not n:
                raise RuntimeError(f"sash line: the plate of {root} was not found, or is no box")
            DONE[str(root)] = n
            print(f"[host2] sash line: {name}: the plate ends at the sash", flush=True)
