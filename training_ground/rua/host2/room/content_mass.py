"""What stands in a container weighs something.  HOST2_CONTENT_MASS=1; default 0 = nothing is read or changed.

The scene's container bodies weigh what the empty glass or plastic weighs: the 1 L jar with 1 kg of calcium carbonate 100-odd grams, the 250 mL standard bottle with 100 mL in it 33 g instead of 133 g.
A bottle that light turns along with its cap.  Measured in lab 2 (std_cu_1000, 46 mm cap, one and the same grip, one call of 300 deg, the thread at 0 before each): see
a record of the project.
With 1 a container's body weighs its empty mass (read once, before anything is changed) + what the lab's record says is in it: at the start of the task the scene's own chemlab world (room/port.py
_task_contents), then every pour, pipetting and scrape that is done moves its plan's `kg` from source to target; where a plan gives the record's own `fills` (what each vessel held before the verb) those
are taken first, so no error adds up.  The inertia grows with the mass; shape, friction, centre of mass, amounts, texts and judges stay as they are.  Everything here runs in the simulator's thread."""
from __future__ import annotations

import os

ENV = "HOST2_CONTENT_MASS"
MOVES = ("pour", "pipette", "scrape")
LEAST_KG = 1e-4          # a smaller change is not written


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _views(inner, cid):
    n = (getattr(inner.scene, "containers", None) or {}).get(cid, cid)
    try:
        a = inner.env.scene[n]
    except KeyError:
        return n, None
    return n, a.root_view if hasattr(a, "root_view") else getattr(a, "root_physx_view", None)


def clamped_on() -> bool:
    """HOST2_CONTENT_CLAMPED=1 (default 0; with HOST2_CONTENT_MASS=1): what is filled into a thing while a decapping clamp has it stays its weight when the clamp lets go."""
    return os.environ.get("HOST2_CONTENT_CLAMPED", "0") == "1"


def _pin(inner, n):
    """The hold of the clamp whose jaws are on body n now (the build's ClampHold: it makes what it holds 1000 times as heavy, its inertia 100000 times, and writes back what it read when its jaws
    came: _m0, _I0); None: no clamp has it."""
    h = None
    for c in (getattr(inner, "__dict__", {}).get("dclamps") or {}).values():
        q = c.get("hold")
        if c.get("obj") == n and q is not None and q.pinned and getattr(q, "_m0", None) is not None:
            h = q                                  # the newest one decides, as in the build's payload.py (row 541)
    return h


def _write_clamped(h, st, cid) -> float:
    """The same for a thing in a closed clamp, done as the build's payload.py does it: the weight the clamp will give back is changed, then the clamp's factor put on it again."""
    import torch

    i = h.env_i
    now = float(h._m0[i, 0])
    want = st["empty"].setdefault(cid, now) + max(float(st["kg"].get(cid) or 0.0), 0.0)
    if abs(want - now) < LEAST_KG:
        return now
    with torch.inference_mode():                   # (made inside the physics step: may only be written in this mode)
        h._m0[i, 0] = h._m0[i, 0] * (want / now)
        h._I0[i, 0] = h._I0[i, 0] * (want / now)
    if getattr(h, "_rs_on", False):                # its jaws are on their way out: it has its own weight already
        h._mass_scale(1.0)
    else:
        h._mass_scale(h.pin_mass_scale, h.pin_inertia_scale)
    return want


def _write(inner, cid, body=None):
    """The body's mass = empty + contents.  -> kg, None when there is no such body or nothing to write."""
    from .light_caps import _index, _torch

    st = inner._content_mass
    n, view = _views(inner, cid)
    if view is None:
        return None
    h = _pin(inner, n) if clamped_on() else None
    if h is not None:                              # an NMR tube filled in the hood's clamp weighed 2.31 g in the hand that took it out, not 2.55
        want = _write_clamped(h, st, cid)
        for name in ("obj_mass", "omass"):
            d = getattr(body, name, None)
            if isinstance(d, dict) and n in d:
                d[n] = want
        return want
    m0, i0 = view.get_masses(), view.get_inertias()
    (m, back_m), (i, back_i) = _torch(m0), _torch(i0)
    now = float(m.flatten()[0])
    if now <= 0.0:
        return None                                # a fixed body
    e = st["empty"].setdefault(cid, now)
    want = e + max(float(st["kg"].get(cid) or 0.0), 0.0)
    if abs(want - now) < LEAST_KG:
        return now
    ix = _index(m0, m.shape[0])
    view.set_masses(back_m(m * (want / now)), ix)
    view.set_inertias(back_i(i * (want / now)), ix)
    for name in ("obj_mass", "omass"):             # the robot session's own list (what a hand carries: balance, load)
        d = getattr(body, name, None)
        if isinstance(d, dict) and n in d:
            d[n] = want
    return want


def start(inner, inv, body=None) -> dict:
    """At the start of a task: every container of the inventory with what the scene's chemlab world has in it.  -> {cid: [empty g, with contents g]} of those that hold something"""
    if not on():
        return {}
    old = getattr(inner, "_content_mass", None) or {"empty": {}}
    inner._content_mass = {"empty": old["empty"], "kg": {}}
    out, world = {}, inner.world.containers
    for cid in (inv or {}).get("items") or {}:
        c = world.get(cid)
        kg = sum(float(v) for v in c.masses.values()) if c is not None else 0.0
        inner._content_mass["kg"][cid] = kg
        w = _write(inner, cid, body)
        if w is not None and kg >= LEAST_KG:
            out[cid] = [round(1e3 * inner._content_mass["empty"][cid], 1), round(1e3 * w, 1)]
    return out


def passed(inner, specs, body=None) -> dict:
    """Verbs that are done (judged OK, or carried out by the lab's helper), in order: what they moved.  -> {cid: g now} of the bodies written"""
    st = getattr(inner, "_content_mass", None)
    if not on() or st is None:
        return {}
    kg, seen = st["kg"], []
    for s in specs:
        p = s.get("plan") or {}
        if s.get("verb_class") not in MOVES or not p.get("source") or not p.get("target"):
            continue
        for cid, f in (p.get("fills") or {}).items():
            if f:
                kg[cid] = float(f.get("liquid_kg") or 0.0) + float(f.get("solid_kg") or 0.0)
                seen.append(cid)
        q, a, b = float(p.get("kg") or 0.0), p["source"], p["target"]
        kg[a], kg[b] = max(float(kg.get(a) or 0.0) - q, 0.0), float(kg.get(b) or 0.0) + q
        seen += [a, b]
    out = {c: _write(inner, c, body) for c in dict.fromkeys(seen)}
    return {c: round(1e3 * w, 1) for c, w in out.items() if w is not None}
