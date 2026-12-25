"""So many mm of a spatula's rod are left over its held place, the point where a hand is planned to hold it.  Asked for by a task's room file (field "held_on_rod": {kind: mm}; lab 1's
acetanilide), or for every room by HOST2_HELD_ON_ROD=<kind:mm,..> (0 = only the rooms that ask).

What was wrong (lab 1, acetanilide k 195 and 291, the 150 mm spatula).  The build put that point 5 mm under the rod's end for the gripper of the arm that is parked now: its pads ran 51 mm ALONG the rod
and had 30 mm of it between them.  The hands of the bodies in use close a fingertip ACROSS the rod, 26 mm wide: there 8 mm of it stand over the end, where the rod goes over into a blade 0.8 mm thick.  The
rod is held by the lower edge of the pads only.  Read at every step of the physics: at 3 N and with fingers that do not move, the spatula starts to swing with its first load (6 deg off upright, then 4, 8,
2 the other way, 11), the force sinks from 3.2 to 1.1 N as the pads run on to the blade, and it is gone.  Out of a rack with wide holes, five tries with the grip at the held place: 1 kept to the end.  5 mm nearer to the
spoon, the same moves: 6.1 deg from the first load to the last, 0.1 mm of slip, 2 of 2 (and with 64 solver passes instead of 16 the old place still loses it, at the same move).
Nothing of the tool's shape, weight or friction changes and no rule: a hand may take it where it likes.  What names the held place (the texts, the places reckoned from it) names the new one; the stand still
takes a tool by where the tool is.

(Parr 32's text named the 200 mm spatula instead of the 3 mm one).  The build chooses a scrape's spatula by whether the hand has room (tools.spatula_reaches), and that hand is the
gripper that is parked now, put at the held place: 10 mm lower its two fingers touch the wall of the 20 mL vial (92 mm over the spoon instead of 102, the rim 24 mm under it).  So the choice and the plan
of a scrape are made with the build's own places, as without this setting; only what names the held place has the new one."""
from __future__ import annotations

import functools
import os

ENV = "HOST2_HELD_ON_ROD"
# kind -> its name in the build's tools.py
SPECS = {"spatula": "SPATULA", "microspatula": "MICROSPATULA", "longspatula": "LONGSPATULA"}
WAS: dict = {}                                            # kind -> the build's own held place (m along the tool)


def asked(value=None) -> dict:
    """{kind: m of rod over the held place}; what is not 'kind:mm' with a known kind and a number above 0 is left out"""
    out = {}
    for part in str(os.environ.get(ENV, "0") if value is None else value).split(","):
        k, _, mm = part.strip().partition(":")
        try:
            if k in SPECS and float(mm) > 0:
                out[k] = 1e-3 * float(mm)
        except ValueError:
            pass
    return out


def of_room() -> dict:
    """the same, by the room now being opened"""
    from .room import carrier as C

    return asked(",".join(f"{k}:{v}" for k, v in ((C.STATE.get("inv") or {}).get("held_on_rod") or {}).items()))


def on() -> bool:
    return bool(asked()) or _alone()


def _alone() -> bool:
    """does a room file that this process is told to use (HOST2_ROOM_INVENTORY) ask for it"""
    import json
    from pathlib import Path

    d = Path(__file__).parent / "room" / "inventories"
    for one in str(os.environ.get("HOST2_ROOM_INVENTORY") or "").split(","):
        task, _, name = one.partition("=")
        f = d / f"{task.strip()}.{name.strip()}.json"
        if name and f.is_file() and json.loads(f.read_text()).get("held_on_rod"):
            return True
    return False


def place(spec, over_m) -> float:
    """the held place along the tool (m, its own x), over_m of the rod beyond it; never nearer to the blade than the build has it.  Pure."""
    (x, _y, _z), (long, _w, _h) = spec["parts"]["rod"][1:3]
    return round(min(float(spec["grip_x_m"]), float(x) + 0.5 * float(long) - over_m), 6)


def index() -> dict:
    """once, before the scene is made.  The build asks tool_place() for every station of a room it opens: there the places of that room are written, so two rooms of one process may differ"""
    from matterix_tasks.chemlab_embodied import tools as T

    if WAS:
        return {"done": True}
    WAS.update({k: float(t.tcp_local[0]) for k, n in SPECS.items() if (t := getattr(T, n, None)) is not None})
    inner, plan = T.tool_place, getattr(T, "plan_tool", None)

    @functools.wraps(inner)
    def tool_place(*a, **k):
        write(T)
        return inner(*a, **k)

    T.tool_place = tool_place
    if plan is not None:
        @functools.wraps(plan)
        def plan_tool(scene, verb, *a, **k):
            if verb != "scrape":
                return plan(scene, verb, *a, **k)
            now = {n: float(getattr(T, SPECS[n]).tcp_local[0]) for n in WAS}
            _put(T, WAS)
            try:
                return plan(scene, verb, *a, **k)
            finally:
                _put(T, now)
        T.plan_tool = plan_tool
    return write(T)


def _put(T, places) -> None:
    for k, x in places.items():
        t = getattr(T, SPECS[k])
        t.spec["grip_x_m"] = x
        object.__setattr__(t, "tcp_local", (x, *t.tcp_local[1:]))            # the one tool object everything in the build and in rua asks


def write(T) -> dict:
    """the held places as asked now, the build's own where nothing is asked: {kind: (the build's, now), mm}"""
    want, out = {**asked(), **of_room()}, {}
    for k, was in WAS.items():
        t = getattr(T, SPECS[k])
        new = place({**t.spec, "grip_x_m": was}, want[k]) if k in want else was
        if float(t.tcp_local[0]) != new:
            _put(T, {k: new})
            print(f"[host2] held on the rod: {k}: {1e3 * was:.0f} -> {1e3 * new:.0f} mm", flush=True)
        out[k] = (round(1e3 * was, 1), round(1e3 * new, 1))
    return out
