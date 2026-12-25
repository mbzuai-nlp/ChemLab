"""HOST2_DOOR_WIDER=1, default 0: a door of a cupboard, a cabinet, a fridge or an oven that is to be opened and stands WIDER open than asked counts as done, once nothing touches its leaf.
(handed on by the project): "opened further than asked = done, if the leaf touches nothing and the hand is off it.  Not far enough stays a failure.  Shutting, gas valves,
lids, sashes, instrument doors with a set angle: unchanged."  In run2 and run3 15 openings ended DOOR_OVER, all of them cabinets and fridges, at 94 to 110 deg of asked 90.

One place for all who say it: the judge (judge.check_door), the reward (reward.phi), the rule at the start (rua/skills/_facts.door) and the [target] line (facts.now_of / now_text)."""
from __future__ import annotations

import os
import re

WIDER = "HOST2_DOOR_WIDER"
UNITS = re.compile(r"cabinet|cupboard|fridge|freezer")      # the lab's storage units, by their names
OVENS = ("binder_vd56",)                                    # its ovens to heat things in (a GC's oven door is an instrument's door with a set angle, a furnace is no oven)
ROBOT = re.compile(r"the (left|right) (hand|arm)\b|robot\b", re.I)          # as name() says the robot's parts
TOUCH_M = 0.002                                             # a thing this near to the leaf touches it
RULE = "Wider open than asked counts as done too, once nothing touches the leaf: no hand and nothing of the room. Short of the asked value by more than the tolerance does not count."


def counts(g, iid) -> bool:
    """Does the rule hold for this step: the switch, the kind of door, and it is to be opened."""
    from rua.skills.door import judge as J

    if os.environ.get(WIDER, "0") != "1" or not g or g.get("kind") == "slide" or g.get("target") is None or J.shuts(g):
        return False
    names = {str(iid or ""), str(g.get("unit") or "")}                             # (a storage unit's articulation has a name of its own beside the unit's)
    return "door" in str(g.get("part") or g.get("joint") or "door") and any(UNITS.search(n) or n in OVENS for n in names)


def past(v, g, iid) -> bool:
    """It stands further open than the asked value and its tolerance, and the rule holds for it."""
    from rua.skills.door import judge as J

    return v is not None and counts(g, iid) and J.stands_there(v, g) and abs(float(v) - float(g["target"])) > J.tolerance(g)


def touching(inner, iid, joint, v, lookups=None):
    """[names] of what touches the leaf or its grip now (the leaf's own boxes, TOUCH_M larger, against everything in the scene but the unit itself); [] = nothing; None = it cannot be read, and then it does not count."""
    import contextlib

    import numpy as np

    from rua.skills import _reward as RW
    from rua.skills.door import swing as SW

    try:
        import carb
        from omni.physx import get_physx_scene_query_interface

        q = get_physx_scene_query_interface()
        part = SW.load(inner, iid, joint, lookups or contextlib.nullcontext)
        root, _links = RW.part_links(inner, {"mem": {}, "lookups": lookups or contextlib.nullcontext}, iid, joint)
        o0 = inner.env.scene.env_origins[0]
        o0 = np.asarray([float(c) for c in o0], float)
        if part is None:
            return None
    except Exception:  # noqa: BLE001 - no simulator, or a part the asset does not describe
        return None
    found = []

    def rep(hit):
        p = str(hit.rigid_body)
        rest = p.split("/env_", 1)[-1].split("/", 1)[-1]                       # the path under the environment
        if not rest.split("/", 1)[0].endswith(root):                            # (a storage unit's fixed part is a prim of its own: StaticCarcass_<unit>)
            found.append(rest)
        return True
    for c, R, h in part.boxes(float(v)):
        x, y, z, w = SW.mat_quat(R)
        q.overlap_box(carb.Float3(*[float(a) + TOUCH_M for a in h]), carb.Float3(*[float(a) for a in np.asarray(c, float) + o0]), carb.Float4(x, y, z, w), rep, False)
    return sorted({name(p) for p in found})


def name(path) -> str:
    """'the right hand (index 1)' of a robot's link, 'the right arm (wrist pitch)', else the thing's own name in the scene."""
    last = str(path).rsplit("/", 1)[-1]
    m = re.match(r"(left|right)_(hand_)?(.*?)(_link)?$", last)
    if m:
        rest = (m.group(3) or "").replace("_", " ")
        return f"the {m.group(1)} {'hand' if m.group(2) else 'arm'}" + (f" ({rest})" if rest else "")
    return str(path).split("/", 1)[0] if "/" in str(path) else last


FAR_DEG = 40                                                # so far past the asked value it is looked at


def rests(sess, iid, joint, g):
    """HOST2_LEAF_RESTS=1: from how many degrees on the leaf stands against something of the room (touching() asked degree by degree, the robot left out); None: nothing within FAR_DEG.
    A leaf that is there does not count, and from the place it is opened from no hand gets round it to bring it back (lab 5's gas cabinet, right leaf: 102 deg; by hand 12-24, five poses of the right hand).  run5: 8 of 54 openings of it ended there, the hand off the leaf."""
    import math

    from rua.host2.step_session import thing

    if os.environ.get("HOST2_LEAF_RESTS", "0") != "1":
        return None
    goal, way = float(g["target"]), math.copysign(1.0, float(g["target"]))
    lk = lookups(iid, g)
    for k in range(FAR_DEG + 1):
        met = touching(sess.inner, iid, joint, goal + way * math.radians(k), lk)
        if met is None:
            return None
        room = list(dict.fromkeys(thing(n) for n in met if not ROBOT.match(str(n))))
        if room:
            return f"Turned on past the asked value, the leaf stands against {' and '.join(room[:2])} from {round(math.degrees(abs(goal))) + k} deg on; there it does not count."
    return None


def words(met) -> str:
    """For the [target] line and the judge's message; met = touching()."""
    if met == []:
        return "wider than asked, which counts as done: nothing touches the leaf"
    from rua.host2.step_session import thing                          # run4 slot51 k118: "L6Room_l6_room does now": the room's own shapes have no name

    met = list(dict.fromkeys(thing(n) for n in met or []))
    # (12-23: "..; L6Room_l6_room does now" was read as "nothing touches it now", and done() was said)
    return "wider than asked, which counts as done once nothing touches the leaf" + (f"; now {' and '.join(met[:3])} {'touches' if len(met) == 1 else 'touch'} it" if met else "")


def lookups(iid, g):
    """The context in which the asset's description is read for this step's unit (host2/labtask/scene_port.py)."""
    def f():
        from rua.host2.labtask import scene_port as SP

        return SP.facts_context(SP.PORT, {"verb_class": "door", "instrument": iid, "gesture": dict(g or {})}, None)
    return f
