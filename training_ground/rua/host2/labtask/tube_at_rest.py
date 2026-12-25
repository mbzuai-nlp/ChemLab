"""The gas tubes that a verb names come to rest BEFORE its facts are measured (setting HOST2_TUBE_AT_REST: 1 on, 0 off = as it was).

The room is put to sleep when it is built (rua/host2/room/place.py sleep_room), and PhysX leaves a body asleep until something wakes it.  A gas tube of the sorption analyser stands
on a round foot in a loose opening: asleep it stands at 0.15 deg, a pose that it cannot keep.  Seen 25 times a second (lab 3, calcination k 79): the held spoon passes 20 mm above its
mouth, touches nothing, the tube wakes and goes over by itself: 0.15, 0.4, 0.9 .. 3.7 deg in its holder (5 deg in the analyser's rack), its mouth 20 to 25 mm aside.  Whoever had
read its place before that let the load go beside it: the first load of k 79 was lost twice that way (25 mm beside), and one of k 263.

At the beginning of a verb such a tube is woken and waited for (at most WAIT_S of the lab's time, no hand moves); the text then names the place where it really stands.  Nothing is written:
no pose, no value of the lab.  A tube in a hand, on a port (held by a joint) or already awake is left alone; once per place.

before_verb(port, spec, seen) -> {name: [lean before, lean after, mm its mouth went]} of those that went anywhere ({} = none)."""
from __future__ import annotations

import math
import os

SETTING = "HOST2_TUBE_AT_REST"
NAMES = ("autosorb_tube",)          # the vessels with a round foot that stand loosely
FIRST_S, WAIT_S, LOOK_S = 1.5, 5.0, 0.25
STILL_DEG = 0.05                    # within LOOK_S: at rest
MOST_DEG = 60.0                     # one that lies is not stood up by waiting
SAME_M = 0.005


def on() -> bool:
    return os.environ.get(SETTING, "0") == "1"


def named(spec) -> list:
    """The gas tubes that the verb names anywhere, in the order in which it does."""
    out = []

    def walk(v):
        if isinstance(v, str):
            for w in v.replace(":", " ").replace(",", " ").split():
                if w.startswith(NAMES) and w not in out:
                    out.append(w)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
    walk({k: (spec or {}).get(k) for k in ("args", "item", "target", "source", "plan")})
    return out


def lean_deg(q) -> float:
    """Of the vessel's own axis (its z) from upright; q as the lab gives it (w last)."""
    x, y, _z, _w = (float(c) for c in q)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def _sim():
    import omni.physx
    from pxr import PhysicsSchemaTools, UsdUtils

    import isaaclab.sim as sim_utils

    stage = sim_utils.get_current_stage()
    sid, simi = UsdUtils.StageCache.Get().GetId(stage).ToLongInt(), omni.physx.get_physx_simulation_interface()

    def path(inner, name):
        return PhysicsSchemaTools.sdfPathToInt(inner.env.scene[name].root_physx_view.prim_paths[0])
    return (lambda inner, n: bool(simi.is_sleeping(sid, path(inner, n)))), (lambda inner, n: simi.wake_up(sid, path(inner, n)))


def _rest(port, spec, seen, sim=None) -> dict:
    inner = port._inner()
    con = getattr(inner.scene, "containers", None) or {}
    todo = {}
    for cid in named(spec):
        n = con.get(cid)
        if n is None:
            continue
        p, q = inner.pose(n)
        p = [float(c) for c in p]
        if (cid in seen and math.dist(seen[cid], p) < SAME_M) or lean_deg(q) > MOST_DEG or inner.held(n):
            continue
        todo[cid] = (n, p, lean_deg(q), q)
    if not todo:
        return {}
    asleep, wake = sim or _sim()
    todo = {c: v for c, v in todo.items() if asleep(inner, v[0])}
    for n, *_ in todo.values():
        wake(inner, n)
    t, was = 0.0, {c: v[2] for c, v in todo.items()}
    while todo and t < WAIT_S:
        inner.hold(LOOK_S)
        t += LOOK_S
        now = {c: lean_deg(inner.pose(v[0])[1]) for c, v in todo.items()}
        still, was = all(abs(now[c] - was[c]) < STILL_DEG for c in now), now
        if still and t >= FIRST_S:
            break
    out = {}
    for cid, (n, p0, a0, _q) in todo.items():
        p, q = inner.pose(n)
        seen[cid] = [float(c) for c in p]
        if abs(lean_deg(q) - a0) >= 0.5 or math.dist(p0, seen[cid]) >= 0.001:
            out[cid] = [round(a0, 1), round(lean_deg(q), 1), round(1e3 * math.dist(p0, seen[cid]), 1)]
    if out:
        out["waited_s"] = round(t, 2)
    return out


def before_verb(port, spec, seen) -> dict:
    if not on() or getattr(port, "Q", None) is None or not getattr(port, "body", None) or not named(spec):
        return {}

    def job():
        import torch

        with torch.inference_mode():
            return _rest(port, spec, seen)
    try:
        return port.Q.submit(job, timeout=120.0) or {}
    except Exception as exc:  # noqa: BLE001 - the verb begins with the tube as it is
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
