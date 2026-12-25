"""A door or a valve that already stands where its step wants it: there is nothing to do, so the step is not asked of the model and counts for nobody, neither
OK nor failed, no reward.  HOST2_ALREADY_THERE=1; default 0 = asked like any other step.

Seen in the training: of 50 "open the ..." steps 4 began with the fridge standing at 93 to 100 deg.  The goal text asked for 90, the judge for a move toward open: none of the 4 could be won.
"Stands there" is the judges' own word (rua/skills/{door,valve}/judge.py stands_there), so what is left out is what the judge would call done, and a door short of that is asked."""
from __future__ import annotations

import os

WHY = "already there"


def on() -> bool:
    return os.environ.get("HOST2_ALREADY_THERE", "0") == "1"


def joint_of(port, row):
    """The joint the step's session will judge: the one the step names, else (a storage door names none) the first of that part, as room/port.py session picks it."""
    iid, g = row.get("instrument"), row.get("gesture") or {}
    if g.get("joint") or not iid:
        return g.get("joint")
    art = port._articulation(iid)
    return next((j for j in (art[0].joint_names if art is not None else ()) if str(g.get("part") or "door") in j), None)


def look(inner, row):
    """row = the step as the host opens it -> {value, goal, unit} when its door or valve stands there now, else None (asked)."""
    if row.get("verb_class") == "door":
        from rua.skills.door import judge as J

        g = row.get("gesture") or {}
        if not g.get("joint"):
            return None
        v = inner.attach_gestures().runner.joint_value(row.get("instrument"), g.get("joint"))
        if v is None or not J.stands_there(v, g):
            return None
        return {"part": f"{row.get('instrument')}:{g.get('joint')}", "value": round(float(v), 4), "goal": g.get("target"), "tol": J.tolerance(g)}
    if row.get("verb_class") == "valve" and row.get("args"):
        from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH
        from rua.skills.valve import judge as J
        from rua.skills.valve.scene import valve_sense

        s = valve_sense("valve", row["args"])
        v = CVH.joint_value(inner, row["args"][0], "handwheel")
        if v is None or not J.stands_there(v, s):
            return None
        return {"part": f"{row['args'][0]}:handwheel", "value": round(float(v), 4), "sense": s}
    return None


def ask(port, row):
    """look() on the simulator's main thread; a step that cannot be read is asked, and the host's log says so."""
    if not on() or row.get("verb_class") not in ("door", "valve") or getattr(port, "Q", None) is None:
        return None

    def job():
        r = dict(row)
        if r.get("verb_class") == "door":
            r["gesture"] = dict(row.get("gesture") or {}, joint=joint_of(port, row))
        return look(port._inner(), r)
    try:
        return port.Q.submit(job, timeout=60.0)
    except Exception as exc:  # noqa: BLE001
        print(f"[already] {row.get('instruction')}: not read, so it is asked: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return None
