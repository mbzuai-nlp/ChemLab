"""HOST2_LAID_FIRST=1 (found by an earlier check; default 0 = as before): a thing laid in a turning part is laid while the part stands as it stood then, and goes along when the part turns.

The helper sets a stretch of verbs by its end state in one go: the parts first, then the things.  "Place the cartridge at the Ignite" (PLGA k 88, 196) and "turn the block up" (k 89, 197) in one stretch:
the block stood up at 1.35 rad first and the cartridge was written upright at its place on it: 71 to 82 mm too far back, it fell behind the block and lay on edge (both cartridges).
So did the syringes and tubes of the same block in the starts where it was turned after them: of PLGA's 414 starts 90 to 149 and 198 to 257.

With 1, before the parts of a stretch are set, in the order of the task: the part as it stood when the thing was laid, the thing (its cap as it was then), held still until the build's own joint has
it; what lies there already goes along (part_riders).  Then everything as before, without these things: the parts to their end state with all that sits on them.
Only for a part that TURNS and carries the thing's place (occupant_follow's links): a lid beside a pan, a cabinet's door, a lift that goes straight up change nothing for what is set down after them."""
from __future__ import annotations

import math
import os

ENV, WAIT_S = "HOST2_LAID_FIRST", 2.0


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _angle(spec):
    return None if spec is None else (spec.get("target"), (spec.get("gesture") or {}).get("target"))


def plan(specs, carries) -> list:
    """[(item, where, {(unit, joint): the verb that had set the part when the thing was laid}, its cap then)], in the order of the task: the things that lie on a part that was turned after one of them
    was laid, up to the last such one.  carries(where, unit, joint): this joint turns, and that place goes with it.  Pure."""
    from .assist import net

    end, last = net(specs), {}
    for i, s in enumerate(specs):
        if s.get("verb_class") == "place":
            last[s.get("item")] = i
    rows, until = [], {}
    for item, i in sorted(last.items(), key=lambda x: x[1]):
        to = end["items"].get(item)
        on_it = [k for k in end["doors"] if to is not None and carries(to, *k)]
        if not on_it:
            continue
        then = net(specs[:i])
        parts = {k: then["doors"][k] for k in on_it if k in then["doors"]}
        rows.append((i, item, to, parts, then["caps"].get(item)))
        until.update({k: i for k, s in parts.items() if _angle(s) != _angle(end["doors"][k])})
    return [(item, to, parts, cap) for i, item, to, parts, cap in rows if any(i <= until.get(k, -1) for k in parts)]


def _link_of(port, where):
    """(unit, link) the place is on, by the build's own list of places on moving parts; (None, None): on none."""
    from types import SimpleNamespace

    from . import assist as A

    occ, loc = getattr(port._inner(), "_occ", None), A._loc(port, where)
    return occ._target_link(SimpleNamespace(world_loc=loc)) if occ is not None and isinstance(loc, dict) and loc.get("instrument") else (None, None)


def in_part(port, item, where):
    """How the thing lies seen from the part it is on: ((x, y, z) m, the 3x3 turn), None: no such part or no body."""
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    inner = port._inner()
    n, (iid, link) = (getattr(inner.scene, "containers", None) or {}).get(item), _link_of(port, where)
    s = next((s for s in inner._occ.slots if s["iid"] == iid and s["link"] == link), None) if n is not None and link else None
    if s is None:
        return None
    (p, R), (q0, q1) = inner._occ._link(s), inner.pose(n)
    return OF._mv(OF._mt(R), OF._sub([float(c) for c in q0], p)), OF._mm(OF._mt(R), OF._qmat([float(c) for c in q1]))


def off_by(a, b) -> tuple:
    """(mm, deg) between two in_part()."""
    t = sum(a[1][i][j] * b[1][i][j] for i in range(3) for j in range(3))
    return round(1e3 * math.dist(a[0], b[0]), 1), round(math.degrees(math.acos(max(-1.0, min(1.0, (t - 1.0) / 2.0)))), 1)


def still_there(port, item, r):
    """assist.verify, for a thing laid first: it lies in its part as it was laid.  (The room's own question where a thing is knows the cartridge's place only while the block is level.)"""
    from .assist import POS_TOL_M, ROT_TOL_DEG

    was, now = r["laid_first"].pop("_in_part", None), in_part(port, item, r["laid_first"]["place"])
    mm, deg = off_by(was, now) if was and now else (None, None)
    r["laid_first"]["moved_in_part"] = [mm, deg]
    if mm is None or mm > max(5.0, POS_TOL_M * 1e3) or deg > max(5.0, ROT_TOL_DEG):
        r.update(ok=False, why_not=f"did not stay in the part it was laid in ({mm} mm, {deg} deg)")
    r["where"] = r.get("to")


def _carries(port):
    """carries() of the room that is open: the place is on a link that this revolute joint moves (occupant_follow: the build's own list of places on moving parts)."""
    from matterix_tasks.chemlab_embodied import gestures as GE

    def carries(where, unit, joint) -> bool:
        iid, link = _link_of(port, where)
        art = port._articulation(unit) if link and joint is not None else None
        ji = GE.joint_info(iid, joint) if iid is not None and art is not None and art[1] == iid else None
        return bool(ji) and ji.get("type") in ("revolute", "continuous") and link in (ji.get("subtree") or [])
    return carries


def lay(port, specs) -> dict:
    """Lays them; -> {item: set_items' answer + the part's values then}.  What is in it is not laid once more."""
    from . import assist as A
    from . import part_riders as PRI

    inner, out = port._inner(), {}
    for item, where, parts, cap in plan(specs, _carries(port)):
        was = PRI.joined(inner)
        doors = {k: A.set_door(port, s) for k, s in parts.items()}
        PRI.go_along(port, doors, was)
        caps = A.set_caps(port, {item: "on"}) if cap is not None else {}
        got = A.set_items(port, {item: where}, settle_s=0.1).get(item) or {}
        n, t = (getattr(inner.scene, "containers", None) or {}).get(item), 0.0
        while n is not None and n not in PRI._fixed(inner) and t < WAIT_S:
            inner.hold(0.1)
            t += 0.1
        if got.get("ok") and n is not None and n not in PRI._fixed(inner):      # turned loose with the part it would fall, and its place's name alone does not show it
            got.update(ok=False, why_not="nothing holds it in the part")
        if cap == "off":
            caps = A.set_caps(port, {item: "off"})
        out[item] = {**got, "laid_first": {"parts": {f"{u}:{j}": list((d.get("joints") or {}).values()) for (u, j), d in doors.items()}, "held_after_s": round(t, 1) if n in PRI._fixed(inner) else None, "place": where,
                                           "_in_part": in_part(port, item, where) if got.get("ok") and n is not None else None,
                                           **({"cap": caps.get(item)} if caps else {})}}
    return out
