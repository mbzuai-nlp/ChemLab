"""What the start stands on a body it has made stays there.

Found 12-22 in lab 3: the rests (room/rests.py) draw a static column and write the item's pose on top of it into the physics.  A body drawn
at the start is a body of the physics only after a step; with the furnace hook's install behind the rests the plate and the boat were awake in
that first step and fell through their columns (three fresh hosts: hook on, they lie on the bench after 20 steps; hook off, they stay).  No
reference answer shows it: the helper sets the items.

    expect(item, by, on, at)   an install that stands `item` (scene name) on bodies it made says so; on = [(prim path of a collider, its
                           middle)], at = (p, q) where it stood it
    settle(inner, step)    room/port.py, after the LAST install of the open: the named items are kept where they were stood (pose written again
                           before every tick) until an overlap box at the middle of every named body finds that body, at least HOLD_MIN and at
                           most HOLD_MAX ticks; then they are let go, CHECK_TICKS ticks run, and each is measured against where it was stood.
                           With HOST2_START_CHECK=1 every other free body of the scene is measured over the same free ticks as well.
                           -> report; "fell" / "moved" list what is more than TOL_M or TOL_DEG away.  The caller prints it loud.

Nothing named and HOST2_START_CHECK off: no tick, {}.  This is the start's arrangement; no verb is open and nothing of a hand's work is touched.
"""
from __future__ import annotations

import math
import os

STATE = {"want": []}
TOL_M, TOL_DEG = 0.003, 3.0
HOLD_MIN, HOLD_MAX, CHECK_TICKS = 2, 60, 20


def every() -> bool:
    return str(os.environ.get("HOST2_START_CHECK", "0")).strip() == "1"


def expect(item, by, on=(), at=None) -> None:
    """at = (p, q) where the install stood it (said by the install: what the physics gives back before the next step may be old)."""
    STATE["want"].append({"item": str(item), "by": str(by), "on": [(str(p), tuple(float(v) for v in c)) for p, c in on],
                          "at": None if at is None else (_f(at[0]), _f(at[1]))})


def known(path, centre):
    """Does the physics have the collider `path`?  An overlap box of 0.4 mm at its middle.  None: could not ask."""
    try:
        import carb
        import omni.physx

        hit = []

        def rep(h):
            hit.append(str(h.collision))
            return True

        omni.physx.get_physx_scene_query_interface().overlap_box(carb.Float3(2e-4, 2e-4, 2e-4), carb.Float3(*[float(v) for v in centre]),
                                                                 carb.Float4(0.0, 0.0, 0.0, 1.0), rep, False)
        return str(path) in hit
    except Exception:  # noqa: BLE001 - no scene query here: the caller holds the full count
        return None


def _f(v) -> list:
    return [float(c) for c in (v.tolist() if hasattr(v, "tolist") else v)]


def _away(a, b) -> tuple:
    """(m, deg) between two poses (p, q)."""
    d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[0], b[0])))
    dot = min(1.0, abs(sum(x * y for x, y in zip(a[1], b[1]))))
    return d, math.degrees(2.0 * math.acos(dot))


def settle(inner, step, pose=None, write=None, known_fn=known, others=None) -> dict:
    """step(n): n ticks of the room's physics.  pose(name) -> (p, q); write(name, p, q): the build's kinematic write (tests give their own)."""
    import time

    want, STATE["want"] = STATE["want"], []
    if not want and not every():
        return {}
    t0 = time.time()
    if pose is None:
        def pose(n):
            p, q = inner.pose(n)
            return _f(p), _f(q)
    if write is None:
        from matterix_tasks.chemlab_embodied import god_assist as GA

        def write(n, p, q):
            GA._write_pose(inner, n, tuple(p), tuple(q))
    names = list(dict.fromkeys(w["item"] for w in want))
    stood = {w["item"]: w["at"] or pose(w["item"]) for w in want}
    bodies = list(dict.fromkeys(b for w in want for b in w["on"]))
    held, asked, missing = 0, True, []
    if names:
        while held < HOLD_MAX:
            for n in names:
                write(n, *stood[n])
            step(1)
            held += 1
            got = [known_fn(p, c) for p, c in bodies]
            asked = not any(g is None for g in got)
            if asked and held >= HOLD_MIN and all(got):
                break
        for n in names:
            write(n, *stood[n])
        missing = [p for p, c in bodies if known_fn(p, c) is False]
    rest = {}
    if every():
        if others is None:
            ro = getattr(getattr(getattr(inner, "env", None), "scene", None), "rigid_objects", None) or {}         # every free body the scene has spawned
            cs = getattr(getattr(inner, "scene", None), "containers", None) or {}
            others = [v for v in dict.fromkeys(list(ro.keys()) + list(cs.values())) if v not in names]
        for n in others:
            try:
                rest[n] = pose(n)
            except Exception:  # noqa: BLE001 - not a body of this scene
                pass
    step(CHECK_TICKS)
    out = {"stood": len(names), "held_ticks": held, "asked_the_physics": asked, "free_ticks": CHECK_TICKS, "fell": [], "moved": []}
    if missing:
        out["bodies_the_physics_does_not_have"] = missing
    by = {w["item"]: w["by"] for w in want}
    for n in names:
        d, a = _away(stood[n], pose(n))
        if d > TOL_M or a > TOL_DEG:
            out["fell"].append({"item": n, "by": by[n], "mm": round(1e3 * d, 1), "deg": round(a, 1)})
    for n, p0 in rest.items():
        d, a = _away(p0, pose(n))
        if d > TOL_M or a > TOL_DEG:
            out["moved"].append({"item": n, "mm": round(1e3 * d, 1), "deg": round(a, 1)})
    if every():
        out["others_looked_at"] = len(rest)
    out["ok"] = not out["fell"] and not out["moved"] and not missing
    out["wall_s"] = round(time.time() - t0, 2)
    return out
