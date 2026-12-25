"""What the links of a two-handed body touch, by name (round 4) - the whole-body contact stop of both body sessions reads it.

PhysX's contact report of the last physics step, pair by pair (a link of the body, the other actor): the force on the link
(impulse / dt, world axes), the contact point (world), the normal's vertical part and the deepest penetration.  Every link of the body
carries the contact report API with threshold 0 (the sessions' enable_contact_reports / spawn), so every contact of the body is in
the report.  Pairs between two links of the body are left out (self-contact is not a contact with the world), but for one arm on the
other or on the torso when HOST2_HANDS_COLLIDE is on: then each of the two links has its entry, the other link as `other`.

Ours: the reading loop is the one rua/host2/session.py _hits already used for its contact report (round 3), moved here so that the
body sessions themselves can name the link and the object in a contact stop.  Standard library + numpy; omni / pxr are imported when
the report is read (the simulator must be running)."""
from __future__ import annotations

import functools
import os

import re
import numpy as np


def hands_collide(default: bool = False) -> bool:
    """HOST2_HANDS_COLLIDE: the two hands and forearms of a body are solid for each other, the hands also for its torso and head
    (rua/host2/bodies.py: the pairs).  Off: they pass through each other.  Not set: the body's own default (spec.HANDS_COLLIDE; on for both bodies: the project)."""
    v = (os.environ.get("HOST2_HANDS_COLLIDE") or "").strip().lower()
    return bool(default) if v == "" else v not in ("0", "off", "false")


def _side(link: str) -> str:
    n = link.rsplit("/", 1)[-1]
    return next((s for s in ("left", "right") if n.startswith(s + "_")), "")


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _zone(link: str) -> str:
    """hand / forearm / upper arm / torso / head of a link of the body by its name ('' = none of these)."""
    n = link.rsplit("/", 1)[-1]
    if _side(n):
        return ("hand" if "_hand_" in n or any(f"_{f}_" in n for f in FINGERS) else "forearm" if any(f"_{w}_" in n for w in ("elbow", "wrist")) else
                "upper arm" if "_shoulder_" in n else "")
    return "torso" if n.startswith("torso") else "head" if n.startswith("head") else ""


@functools.lru_cache(maxsize=65536)                        # 12-23: the way finder asks this for every pair of links at every look; it depends on the two names alone
def solid_pair(a: str, b: str) -> bool:
    """Do these two links of one body meet when HOST2_HANDS_COLLIDE is on (either order)?  One arm from the elbow down against the other's; a hand against torso and head."""
    (sa, za), (sb, zb) = (_side(a), _zone(a)), (_side(b), _zone(b))
    low = ("hand", "forearm")
    return bool(sa and sb and sa != sb and za in low and zb in low) or (za == "hand" and zb in ("torso", "head")) or (zb == "hand" and za in ("torso", "head"))


def own_part(link: str) -> str:
    """A link of the body in the model's words: 'the right hand', 'the left forearm', "the robot's torso"; '' for any other name."""
    s, z = _side(link), _zone(link)
    return f"the {s} {z}" if s and z else f"the robot's {z}" if z else ""


def own_contacts(pairs) -> list:
    """Of WorldContact.pairs(): where the body presses on itself (HOST2_HANDS_COLLIDE), seen from each arm: [{"hand": left / right, "part": hand / forearm,
    "on": 'the right hand', "n": N, "links": {link: N}}], strongest first; links of one part against the same other part are summed (their forces, not their directions)."""
    out = {}
    for e in pairs:
        o = str(e["other"]).rsplit("/", 1)[-1]
        s, on = _side(e["link"]), own_part(o) if (o.endswith("_link") or _side(o)) and solid_pair(e["link"], o) else ""
        if s and on:
            r = out.setdefault((s, _zone(e["link"]), on), {"hand": s, "part": _zone(e["link"]), "on": on, "n": 0.0, "links": {}})
            r["n"] += float(e["force_n"])
            r["links"][e["link"]] = r["links"].get(e["link"], 0.0) + float(e["force_n"])
    return sorted(out.values(), key=lambda r: -r["n"])


class WorldContact:
    def __init__(self, root_path: str, dt: float, hands: bool = False):
        self.root = root_path.rstrip("/")
        self.dt = float(dt)
        self._paths = {}                                    # PhysX's integer handle -> prim path (the conversion is the slow part)
        self.error = None
        self.hands = hands_collide(hands)

    def _path(self, tools, h):
        p = self._paths.get(h)
        if p is None:
            p = self._paths[h] = str(tools.intToSdfPath(h))
        return p

    def _own(self, path):
        return path == self.root or path.startswith(self.root + "/")

    def pairs(self) -> list:
        """[{link, other, other_collider, force (3) N on the link, force_n, at (3) world, normal_z, depth_mm}] of the last physics
        step, one entry per (link, other actor), strongest first.  [] when nothing touches (or the report cannot be read: self.error)."""
        try:
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools as T

            heads, data = get_physx_simulation_interface().get_contact_report()
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)[:200]
            return []
        agg = {}
        for h in heads:
            a0, a1 = self._path(T, h.actor0), self._path(T, h.actor1)
            in0, in1 = self._own(a0), self._own(a1)
            if in0 == in1 and not (in0 and self.hands and _side(a0) != _side(a1)):
                continue
            for link, other, ocol, sign in [(a0, a1, h.collider1, 1.0)] * in0 + [(a1, a0, h.collider0, -1.0)] * in1:
                e = agg.get((link, other))
                if e is None:
                    e = agg[(link, other)] = {"link": link.rsplit("/", 1)[-1], "other": other, "other_collider": self._path(T, ocol),
                                              "imp": np.zeros(3), "at": None, "best": -1.0, "normal_z": 0.0, "depth_mm": 0.0}
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    d = data[j]
                    imp = np.array([d.impulse[0], d.impulse[1], d.impulse[2]], float)
                    n = float(np.linalg.norm(imp))
                    e["imp"] += sign * imp
                    e["depth_mm"] = max(e["depth_mm"], -float(d.separation) * 1000.0)
                    if n > e["best"]:
                        e["best"] = n
                        e["at"] = np.array([d.position[0], d.position[1], d.position[2]], float)
                        e["normal_z"] = float(d.normal[2])
        out = []
        for e in agg.values():
            f = e.pop("imp") / self.dt
            e.pop("best")
            e["force"], e["force_n"] = f, float(np.linalg.norm(f))
            out.append(e)
        out.sort(key=lambda e: -e["force_n"])
        return out

    @staticmethod
    def by_link(pairs, skip=None) -> dict:
        """{link: summed force vector} of pairs; skip(pair) -> True leaves a pair out."""
        out = {}
        for e in pairs:
            if skip is not None and skip(e):
                continue
            out[e["link"]] = out.get(e["link"], 0.0) + e["force"]
        return out


def short_name(path: str, names: dict = None) -> str:
    """A prim path as a stop message names it: the object's own name when the session knows it (names: {prim path: name}; the path or
    one of its parents), else the path's last two parts."""
    parts = [x for x in path.split("/") if x]
    if parts and parts[-1].endswith("_link") and own_part(parts[-1]):                # a link of the body itself (HOST2_HANDS_COLLIDE)
        return own_part(parts[-1])
    if names:
        p = path
        while p and p != "/":
            if p in names:
                return names[p]
            p = p.rsplit("/", 1)[0]
    while len(parts) > 1 and parts[-1].lower() in _GENERIC:      # a static collider is its own actor: name the thing it belongs to
        parts.pop()
    keep = [x for x in parts if x not in ("World", "envs") and not x.startswith("env_")]
    out = "/".join(keep[-2:]) if keep else path
    if len(keep) > 2 and _NAMELESS.match(out):                    # whose it is, for the text alone (rua/host2/manual.py); the name returned stays: things are compared by it (host2/bodies.py things_in)
        OWNER.setdefault(out, set()).add(next((x for x in reversed(keep[:-2]) if not _NAMELESS.match(x + "/")), keep[0]))
    own = whose(keep) if os.environ.get("HOST2_TRUE_WORDS", "0") == "1" else ""
    if own:
        out = Named(out)
        out.owner = own
    return out


class Named(str):
    """HOST2_TRUE_WORDS: a shape's short name ("collision_4/geo", "Geometry/base_link": what things are compared by) that knows whose it is, for the words alone.  run3 called the
    walls of a fridge or a cabinet "the bench or another fixed part of the room" 221 times, while the facts of the same step name the fridge."""
    owner = ""


def whose(parts) -> str:
    """The furniture or instrument a prim path (its parts) belongs to: StaticCarcass_Articulations_Storage_fridge_4c -> fridge_4c, .../Instruments/binder_kbf115_02/... -> binder_kbf115_02; ''
    for the room's own benches and walls."""
    for x, y in zip(parts, list(parts[1:]) + [""]):
        m = re.match(r"(?:StaticCarcass_)?Articulations_(?:Storage|Equipment)_(\w+)$", x)
        if m or (x == "Instruments" and y):
            return m.group(1) if m else y
    from rua.host2 import told_plain as TP                               # HOST2_TOLD_PLAIN: the glass desiccator, whose walls the rules above leave without a name
    return TP.furniture("/".join(parts))


def said(x):
    """An answer of the simulator with every such name said by its owner's."""
    if isinstance(x, Named):
        return x.owner
    if isinstance(x, dict):
        if isinstance(x.get("message"), str) and os.environ.get("HOST2_MESSAGE_NAMES", "0") == "1":
            x = dict(x, message=message(x))
        return {k: said(v) for k, v in x.items()}
    return [said(v) for v in x] if isinstance(x, (list, tuple)) else x


_RAW = re.compile(r"(?<![\w/])(?:L6Room_\w+/L6/)?(?:Colliders?/\w+|(?:[Gg]eometry|[Mm]esh|[Cc]ollisions?|[Vv]isuals)(?:_?\d+)*/\w+|base_link/\w+)")
ROOM = "the bench or another fixed part of the room"                # (as the call's own line says it: rua/host2/step_session.py thing)


def message(out) -> str:
    """HOST2_MESSAGE_NAMES=1 (0 = as before): an outcome's message, which the policy prints, with the names of the rest of the answer: "inside Colliders/cav_drawn_hoodstand_1"
    stood two lines above the call's own "inside the bench or another fixed part of the room" (run4: 464 of the feedbacks), and "the held hs vial 20ml 1" is a name that no call takes."""
    own, m = {}, str(out["message"])

    def look(v):
        if isinstance(v, Named):
            own.setdefault(str(v), []).append(v.owner)
        elif isinstance(v, (dict, list, tuple)):
            for w in v.values() if isinstance(v, dict) else v:
                look(w)
    look(out)

    def name(k):
        from rua.host2 import room_loose as _RL
        t = k[0]
        w = list(dict.fromkeys(own.get(t) or [])) or sorted(OWNER.get(t) or ())
        w = [x for x in w if x and not str(x).startswith(("L6", "Room"))]
        if w:
            return " or ".join(w[:2]) if len(w) < 3 else "a fixed part there"
        return _RL.said(t) or (ROOM if "Collider" in t else "a fixed part there")
    m = _RAW.sub(name, m)
    m = re.sub(r"(went around |in the way: )([^;(]+)", lambda k: k[1] + ", ".join(dict.fromkeys(k[2].rstrip().split(", "))) + k[2][len(k[2].rstrip()):], m)
    part = str((out.get("goal_inside") or {}).get("part") or "") if isinstance(out.get("goal_inside"), dict) else ""
    return m.replace(part.replace("_link", "").replace("_", " "), part) if part.startswith("held ") else m


OWNER = {}                                                        # {"collision_94/geo": {"desiccator_a2"}}
_NAMELESS = re.compile(r"(?i)(geometry|mesh|collisions?|visuals|colliders?|geom?)(_?\d+)*/")
_GENERIC = ("geometry", "mesh", "collisions", "collision", "visuals", "collider", "colliders")
