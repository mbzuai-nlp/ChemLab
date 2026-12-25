"""HOST2_LAST_FILM; default 0 = as before.  the project has not said yes: prepared, not proposed for a run.

What was wrong.  Parr, "Pipette 0.7511 mL from the vessel" (the rest after 9 of 9.75 mL): it stands 1.482 mm deep in the vessel, and the lab's planner (tool_part._plan, tools.py alike) refuses every draw out of less than
1.5 mm: "the pipette tip cannot be immersed in it".  1.5 mm is this lab's own number, no maker's.  A person sets the tip on the bottom and draws the rest.
What is left as it is.  The lab's own check of a draw (skills_tools._work_check): the tip's end 1 to 6.5 mm under the surface, not lower than the floor, under 8 deg, inside the wall.  With the tip on the floor of
this vessel it stands 1.48 mm under the surface: the check says yes.  Only the planner's refusal goes: from LEAST_M on it plans the draw as out of 1.5 mm, then with the true surface and the tip OVER_M over the floor.
What stays behind.  The ledger moves the whole asked volume, as for every draw (HOST2_DRAW_LEVEL: within 1 mm of the floor the last film runs to the tip).  By the vessel's shape alone what stands under a tip's end h
over the floor stays: 0.51 mL a mm here (0.3 mm: 0.15 mL, 0.48 mm: 0.24 mL).  Said in the log, not counted."""
from __future__ import annotations

import os

ENV = "HOST2_LAST_FILM"
PLAN_M = 0.0015                       # tool_part._plan: refused under this depth
LEAST_M = 0.0013                      # the least dip the lab's check counts (1 mm) and the tip's end over the floor (OVER_M)
OVER_M = 0.0003


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def raised(inner, v0: float, depth_m: float) -> float:
    """The volume (m3) that stands depth_m deep, by the vessel's own level(); from v0 upwards."""
    lo, hi = v0, max(2.0 * v0, 1e-7)
    while inner.level(hi) - inner.floor < depth_m:
        hi *= 2.0
        if hi > 1.0:
            return v0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if inner.level(mid) - inner.floor < depth_m else (lo, mid)
    return hi


def install(log=lambda m: None) -> dict:
    """tool_part._plan with the draw out of 1.3 to 1.5 mm planned.  Once a process; {} where the switch is off."""
    if not on():
        return {}
    from matterix_tasks.chemlab_embodied import tool_part as TP
    from matterix_tasks.chemlab_embodied import tools as T

    if not getattr(TP._plan, "_last_film", False):
        TP._plan = wrap(TP._plan, T, log)
    return {"from_mm": 1e3 * LEAST_M}


def wrap(orig, T, log=lambda m: None):
    def _plan(scene, verb, plan, world, fills, need_ik, base_of, tool, ends):
        tp = orig(scene, verb, plan, world, fills, need_ik, base_of, tool, ends)
        det = getattr(tp, "details", None) or {}
        if not on() or tp.ok or verb != "pipette" or det.get("phase") != "aspirate" or det.get("level_mm") is None:
            return tp
        src = plan.get("source") or plan.get("container")
        holder = (ends.get(src) or T.holder_of(scene, src, plan.get("source_at") or {}))[0]
        inner, fl = T.interior(holder.type_id), dict((fills or {}).get(src) or (T.fill_of_world(world, src) if world is not None else {}) or {})
        v0 = float(fl.get("liquid_m3") or 0.0)
        depth = inner.level(v0) - inner.floor
        if not LEAST_M <= depth < PLAN_M or getattr(inner, "surface", False):
            return tp
        more = {**(fills or {}), src: {**fl, "liquid_m3": raised(inner, v0, PLAN_M + 1e-5)}}
        tp2 = orig(scene, verb, plan, world, more, need_ik, base_of, tool, ends)
        if not tp2.ok:
            return tp2
        ph = tp2.phases[0]
        dz = float(ph.W[2]) - (float(ph.holder.base_w[2]) + inner.floor + OVER_M)
        ph.W = (*ph.W[:2], float(ph.W[2]) - dz)
        if ph.path:
            ph.path = [((*p[:2], float(p[2]) - dz), *rest) if i == len(ph.path) - 1 else (p, *rest) for i, (p, *rest) in enumerate(ph.path)]
        ph.level_z = float(ph.holder.base_w[2]) + inner.floor + depth
        tp2.details["source_level_z_m"] = round(inner.floor + depth, 4)
        tp2.details["last_film"] = {"depth_mm": round(1e3 * depth, 3), "tip_over_floor_mm": 1e3 * OVER_M}
        log(f"last film: {src} holds {1e6 * v0:.2f} mL, {1e3 * depth:.2f} mm deep: planned with the tip's end {1e3 * OVER_M:.1f} mm over the floor (the lab's planner refuses under {1e3 * PLAN_M:.1f} mm)")
        return tp2
    _plan._last_film = True
    return _plan
