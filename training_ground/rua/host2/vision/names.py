"""names.py - runs INSIDE the simulator (main thread): what the names of the instruction and the facts stand for, for the picture program.

    marks(s)            -> [{"c", "u", "v", "n", "rgb"}]     the panel keys near the body, painted into the pictures as flat rectangles
    table(s, idx)       -> {body index: name}                 for seen()
    targets(s, idx, names) -> [{"name", "kind", "bodies" | "box" | "disc", ...} | {"name", "why"}]        for locate()

idx = Index(s, bodies) is built once per episode from the exported bodies' prim paths.  World frame, metres.  A target only says which
thing a name means and its shape at its present place; whether a camera sees it, and the measured position, come from the picture
program (locate.py): the host never hands a position to the model through here.  Nothing in the scene is written."""
from __future__ import annotations

import os
import re

import numpy as np

KEY_RGB, KEY_NAMED_RGB = (0.25, 0.62, 1.0), (1.0, 0.42, 0.0)       # light blue; orange = the key(s) the instruction names
KEYS_WITHIN_M = 3.0
KEY_HALF_THICK_M = 0.0015
SEEN_WITHIN_M = 3.0
HANDLE_WORDS = re.compile(r"(?i)\b(?:the|key|grip|grips|handle|pull|key of|screw)\b|'s\b")
MOVABLE = ("door", "lid", "sash", "cover", "hatch", "shield", "drawer", "flap", "window")
_KEYS = {}                                                          # instrument -> its panel's keys (asset frame, fixed)


def _G():
    from matterix_tasks.chemlab_embodied import gestures as G
    return G


def _o0(s):
    from rua.host2 import scene as SC
    return np.array(SC.env_origin(s.inner), float)


def frame(s, AD):
    """world -> action frame of the acting body now: {"R": rows, "t"}."""
    R = np.stack([np.asarray(AD.dir_to_action(s.bs, e), float) for e in np.eye(3)], 1)
    return {"R": R.tolist(), "t": [float(v) for v in AD.to_action(s.bs, np.zeros(3))]}


# ------------------------------------------------------------------------------------------------------------- which body is what
class Index:
    def __init__(self, s, bodies):
        self.bodies = list(bodies)
        groups = {}                                                 # first path part under the env -> indices
        for i, b in enumerate(self.bodies):
            m = re.search(r"/env_\d+/([^/]+)", b)
            if m:
                groups.setdefault(m.group(1), []).append(i)
        cont = dict(getattr(s.inner.scene, "containers", None) or {})
        cid_of = {n: c for c, n in cont.items()}
        self.items, self.caps, self.pads, self.big, self.valves, self.other = {}, {}, {}, {}, {}, {}
        for g, ids in groups.items():
            kind, _, rest = g.partition("_")
            grp, _, key = rest.partition("_")
            if grp == "robot" or g.startswith("L6Room"):
                continue
            if kind == "RigidObjects" and grp == "Labware":
                if key.endswith("_cap") and key[:-4] in cid_of:
                    self.caps[cid_of[key[:-4]]] = ids
                else:
                    self.items[cid_of.get(key, key)] = ids
            elif kind == "RigidObjects" and grp == "Prop" and key.startswith("pad_"):
                pl, _, pos = key[4:].rpartition("_")
                self.pads[f"{pl}:{pos}"] = ids
            elif kind == "Articulations" and grp == "ValveHead":
                self.valves[key.replace("valvehead_", "", 1)] = ids
            elif kind == "Articulations" and grp in ("Equipment", "Storage"):
                self.big[key] = ids
            else:
                self.other[key or g] = ids

    def names(self):
        out = {}
        for d, f in ((self.items, "{}"), (self.caps, "cap of {}"), (self.pads, "{}"), (self.big, "{}"), (self.valves, "valve of {}"), (self.other, "{}")):
            for k, ids in d.items():
                for i in ids:
                    out[i] = f.format(k)
        return out


def table(s, idx, poses, near_w):
    """{body index: name} of the named bodies whose origin is near the body."""
    p = np.asarray(near_w, float)
    names = idx.names()
    ids = np.array(sorted(names), int)
    d = np.linalg.norm(poses[ids, :2] - p[:2], axis=1)
    return {int(i): names[int(i)] for i, x in zip(ids, d) if x < SEEN_WITHIN_M}


# ------------------------------------------------------------------------------------------------------------------ panel keys
def panel_keys(iid):
    """{key: {"point", "axis" (into the key), "u", "v" (in-plane unit directions), "hu", "hv" (half sizes), "kind", "travel", "joint"}}
    of an instrument's panel in its own frame (the panel map the press rule reads: gestures._press_targets); {} without one."""
    if iid in _KEYS:
        return _KEYS[iid]
    out = {}
    try:
        G = _G()
        T = G._press_targets(iid)
        T = {} if not isinstance(T, dict) or T.get("_error") else T
        for k, t in T.items():
            if k.startswith("_") or not isinstance(t, dict) or t.get("point") is None:
                continue
            ax = np.asarray(t["axis"], float)
            ax /= max(1e-9, np.linalg.norm(ax))
            r = G._footprint_rect(t) if t.get("lo") is not None else None
            if r is not None:
                (iu, iv), ((u0, u1), (v0, v1)) = r
                hu, hv, eu = 0.5 * (u1 - u0), 0.5 * (v1 - v0), np.eye(3)[iu]
            else:
                hu = hv = 0.005
                eu = np.eye(3)[int(np.argmin(np.abs(ax)))]
            u = eu - ax * float(eu @ ax)
            u /= max(1e-9, np.linalg.norm(u))
            v = np.cross(ax, u)
            out[k] = {"point": np.asarray(t["point"], float), "axis": ax, "u": u, "v": v, "hu": float(hu), "hv": float(hv),
                      "kind": t.get("kind"), "travel": t.get("travel"), "joint": t.get("joint")}
    except Exception:  # noqa: BLE001 - an instrument without a panel map has no keys to show
        out = {}
    _KEYS[iid] = out
    return out


def key_faces(s, iid, only=None):
    """{key: {"c" (centre of the face), "n" (outward), "u", "v", "hu", "hv", ...}} at the instrument's present pose (env frame)."""
    ks = panel_keys(iid)
    if not ks:
        return {}
    G = _G()
    pl = s.inner.attach_gestures().runner.placement(iid)
    if pl is None:
        return {}
    R, o = np.asarray(G.yaw_R(pl.yaw_w), float), np.asarray(pl.origin_w, float)
    return {k: dict(r, c=o + R @ r["point"], n=-(R @ r["axis"]), u=R @ r["u"], v=R @ r["v"]) for k, r in ks.items() if only is None or k in only}


def _named_keys(s):
    g = (s.step or {}).get("gesture") or {}
    if (s.step or {}).get("verb_class") != "press":
        return None, []
    return s.step.get("instrument"), [k for k in (g.get("keys") or [g.get("key")]) if k]


def marks(s, idx, near_w):
    """The painted rectangles of the panel keys near the body: every key at its real place and size; the named key(s) orange."""
    o0, near, out = _o0(s), np.asarray(near_w, float), []
    iid0, named = _named_keys(s)
    for iid in idx.big:
        try:
            F = key_faces(s, iid)
        except Exception:  # noqa: BLE001
            continue
        for k, f in F.items():
            c = f["c"] + o0
            if np.linalg.norm(c - near) < KEYS_WITHIN_M:
                out.append({"c": c.tolist(), "u": (f["u"] * f["hu"]).tolist(), "v": (f["v"] * f["hv"]).tolist(), "n": f["n"].tolist(),
                            "rgb": list(KEY_NAMED_RGB if iid == iid0 and k in named else KEY_RGB)})
    return out


# ----------------------------------------------------------------------------------------------------------------- names -> things
def _key_target(s, iid, k):
    f = key_faces(s, iid, (k,)).get(k)
    if f is None:
        return None
    c = f["c"] + _o0(s)
    return {"name": f"{k} of {iid}", "kind": "panel key", "box": {"c": c.tolist(), "ax": [f["u"].tolist(), f["v"].tolist(), f["n"].tolist()],
            "h": [f["hu"], f["hv"], KEY_HALF_THICK_M]}, "out": f["n"].tolist()}


def _joints(s, key):
    try:
        return [str(n) for n in s.inner.env.scene[key].joint_names]
    except Exception:  # noqa: BLE001
        return []


def _handle_target(s, key, joint, label, unit=None):
    """The grip of a moving part at its present place (rua/skills/_facts.py part_geometry, as in the step's facts); a leaf without a handle: its
    edge away from the hinge."""
    from rua.skills import _facts as AF

    g = AF.part_geometry(s, key, joint, unit=unit or _unit(s, key))
    o = _o0(s)
    if g.get("grip"):
        b = g["grip"]
        r = {"name": label, "kind": "grip of a moving part", "box": {"c": (b["c"] + o).tolist(), "ax": [a.tolist() for a in b["ax"]], "h": list(b["h"])}}
        if g.get("out") is not None:
            r["out"] = np.asarray(g["out"], float).tolist()
        if os.environ.get("HOST2_DOOR_PLACES") == "1" and g.get("type") != "prismatic" and g.get("point") is not None and g.get("lo") is not None and g.get("hi") is not None:      # where the grip goes from shut (value 0) to wide open (zoom.py hangs the station's cameras by it)
            r["swing"] = {"point": (np.asarray(g["point"], float) + o).tolist(), "axis": np.asarray(g["axis"], float).tolist(), "by": [-float(g["v"] or 0.0), float(max((g["lo"], g["hi"]), key=lambda x: abs(float(x)))) - float(g["v"] or 0.0)]}
        return r
    if g.get("edge"):
        e = g["edge"]
        a, w = np.asarray(e["along"], float), np.asarray(e["to"], float)
        n = np.cross(a, w)                                  # "out" as for a grip: out of the leaf's outer side (the one that comes forward as it opens); it was the way from
        if g.get("point") is not None and g.get("axis") is not None:       # the hinge to the edge, and the 27B pushed the leaf along that ("the face normal")
            lo, hi = float(g.get("lo") or 0.0), float(g.get("hi") or 0.0)
            t = np.cross(np.asarray(g["axis"], float), np.asarray(e["c"], float) - np.asarray(g["point"], float)) * (1.0 if abs(hi) >= abs(lo) else -1.0)
            n = n if float(n @ t) >= 0.0 else -n
        return {"name": label, "kind": "free edge of a leaf without a handle", "out": n.tolist(),
                "box": {"c": (np.asarray(e["c"], float) - 0.005 * w + o).tolist(), "ax": [a.tolist(), w.tolist(), np.cross(a, w).tolist()], "h": [0.5 * e["len"], 0.005, 0.5 * e["thick"]]}}
    return None


def _slide_target(s, key, joint, label):
    """a sliding part without a handle has neither a grip nor an edge (_handle_target: None), and locate('lid of parr_4591') answered "has no part or key 'lid'; its moving
    parts: lid".  The part itself: the box the step's facts call its leaf."""
    from rua.skills import _facts as AF

    b = AF.part_geometry(s, key, joint, unit=_unit(s, key)).get("leaf")
    return b and {"name": label, "kind": "a sliding part without a handle",
                  "box": {"c": (np.asarray(b["c"], float) + _o0(s)).tolist(), "ax": [np.asarray(a, float).tolist() for a in b["ax"]], "h": [float(x) for x in b["h"]]}}


def _unit(s, key):
    """The lab's name of a storage unit from its scene name (acids_bases_cabinet -> acids_cabinet); the name itself for an instrument."""
    v = _verb(s)
    if key == v["iid"] and v["unit"]:
        return v["unit"]
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X
        for u in (getattr(X, "PLACE_FURNITURE", None) or {}):
            if X.furniture_id(u) == key:
                return u
    except Exception:  # noqa: BLE001
        pass
    return key


def _verb(s):
    st = s.step or {}
    g = st.get("gesture") or {}
    ctx = getattr(s, "ctx", None) or {}
    return {"cls": st.get("verb_class"), "iid": st.get("instrument"), "unit": st.get("unit") or g.get("unit"), "joint": g.get("joint"),
            "cid": ctx.get("container") or st.get("container"), "to": (ctx.get("plan") or {}).get("to")}


def _scene_key(s, idx, owner):
    """The scene's name of an instrument / a storage unit as the lab names it (acids_cabinet -> acids_bases_cabinet)."""
    if owner in idx.big:
        return owner
    v = _verb(s)
    if owner and owner == v["unit"] and v["iid"] in idx.big:
        return v["iid"]
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X
        if owner in (getattr(X, "PLACE_FURNITURE", None) or {}):
            k = X.furniture_id(owner)
            return k if k in idx.big else None
    except Exception:  # noqa: BLE001
        pass
    return None


def _part_joint(s, key, part, v):
    """The joint a part's name means: the verb's own joint when the part's word fits it, else the first joint whose name holds the word."""
    p = re.sub(r"_joint$", "", part)
    js = _joints(s, key)
    if key == v["iid"] and v["joint"] and (not p or p == re.sub(r"_joint$", "", v["joint"]) or p in v["joint"] or v["cls"] == "door" and p in MOVABLE):
        return v["joint"]
    ex = [j for j in js if j in (part, p, p + "_joint")]
    if ex:
        return ex[0]
    near = [j for j in js if p and p in j]
    return near[0] if near else None


def _place_target(s, idx, name, v):
    """A place name (hood_pad:P1, flammables_cabinet:S3-02, agilent_gc8890b:vial) -> the pad, else the point an item's base rests at."""
    if name in idx.pads:
        return {"name": name, "kind": "pad", "bodies": idx.pads[name]}
    head, _, rest = name.partition(":")
    if not rest:
        to = v["to"]
        if os.environ.get("HOST2_GOAL_SLOT") == "1" and isinstance(to, dict) and to.get("place") == name and to.get("position"):      # "Place vial_2ml_3 at analysis_pad": the slot the lab chose, as the facts name it
            return _place_target(s, idx, f"{name}:{to['position']}", v)
        return None
    sc = s.inner.scene
    cid = v["cid"]
    tries = []
    to = v["to"]
    if isinstance(to, dict):
        f = f"{to.get('instrument')}:{to.get('slot')}" if to.get("instrument") else f"{to.get('place')}:{to.get('position')}"
        if f == name:
            tries.append(dict(to))
    tries += [{"instrument": head, "slot": rest}, {"place": head, "position": rest}]
    for loc in tries:
        try:
            t = sc.target(dict(loc), cid)
        except Exception:  # noqa: BLE001
            t = None
        if t is not None and getattr(t, "rest_w", None) is not None:
            return {"name": name, "kind": "place (the point an item's base rests at)",
                    "disc": {"c": (np.asarray([float(c) for c in t.rest_w]) + _o0(s)).tolist(), "n": [0.0, 0.0, 1.0], "r": 0.015}, "out": [0.0, 0.0, 1.0]} | ({"slot": True} if os.environ.get("HOST2_GOAL_SLOT") == "1" else {})      # zoom.py shows it where the slot opens
    return None


def _split(name):
    """'cap of X' / 'X:cap' / 'X cap' -> (part); (None, name) without a part."""
    t = " ".join(str(name).strip().strip("'\"").split())
    t = re.sub(r"(?i)^(?:the|place:)\s*", "", t)
    m = re.match(r"(?i)^(.*?)\s+(?:of|on|at)\s+(?:the\s+)?(\S+)$", t)
    if m:
        w = re.sub(r"(?i)^(?:of|on)\s+", "", " ".join(HANDLE_WORDS.sub(" ", m.group(1)).split()))      # "grip of door_left of X"
        return w.replace(" ", "_").lower() or "handle", m.group(2)
    return None, t


def one(s, idx, name):
    """One name -> a target, or {"name", "why"} when nothing in this lab has that name."""
    v = _verb(s)
    part, owner = _split(name)
    low = {k.lower(): k for d in (idx.items, idx.pads, idx.big, idx.valves, idx.other) for k in d}
    owner = low.get(owner.lower(), owner)
    if part is None and " " in owner:                                 # "X cap", "X key_tare"
        a, _, b = owner.partition(" ")
        if low.get(a.lower()) or _scene_key(s, idx, a):
            owner, part = low.get(a.lower(), a), HANDLE_WORDS.sub(" ", b).strip().replace(" ", "_").lower() or "handle"
    if part is None and owner not in idx.pads:
        head, _, rest = owner.rpartition(":")
        if head and (rest == "cap" or _scene_key(s, idx, head) and (rest in panel_keys(_scene_key(s, idx, head)) or _part_joint(s, _scene_key(s, idx, head), rest, {**v, "iid": None}))):
            owner, part = head, rest
    if part is None:
        w = " ".join(HANDLE_WORDS.sub(" ", owner).split()).replace(" ", "_").lower()
        iid0, named = _named_keys(s)
        if owner.lower() == "cap" or owner.lower() == "the cap":
            part, owner = "cap", v["cid"] or ""
        elif iid0 and (owner in panel_keys(iid0) or (owner.lower() == "key" and named)):
            part, owner = (owner if owner in panel_keys(iid0) else named[0]), iid0
        elif v["joint"] and (w == "" or w in MOVABLE or w in (v["joint"], re.sub(r"_joint$", "", v["joint"]))):
            part, owner = w or "handle", v["unit"] or v["iid"]
        elif v["cls"] == "valve" and w in ("valve", "handwheel", "valve_handwheel", "wheel"):
            part, owner = "valve", next((c for c in idx.valves if c in str((s.step or {}).get("instruction") or "") or c in [str(a) for a in (s.step or {}).get("args") or []]), "")
    if part == "cap":
        if owner in idx.caps:
            return {"name": f"cap of {owner}", "kind": "cap", "bodies": idx.caps[owner]}
        return {"name": f"cap of {owner}", "why": f"{owner or 'that item'} has no separate cap in this lab"}
    if owner in idx.valves:
        wheel = [i for i in idx.valves[owner] if idx.bodies[i].endswith("/handwheel")]
        knob = [i for i in idx.valves[owner] if idx.bodies[i].endswith("/regulator_knob")]
        if part and ("knob" in part or "regulator" in part) and knob:
            return {"name": f"regulator knob of {owner}", "kind": "knob", "bodies": knob}
        return {"name": f"valve of {owner}", "kind": "valve handwheel", "bodies": wheel or idx.valves[owner], "axis": [0.0, 0.0, 1.0]}
    key = _scene_key(s, idx, owner)
    if key is not None:
        if not part:
            return {"name": owner, "kind": "instrument" if key not in ("",) else "", "bodies": idx.big[key]}
        ks = panel_keys(key)
        k = part if part in ks else ("key_" + part if "key_" + part in ks else None)
        if k and k != part and v["cls"] != "press" and any(re.sub(r"_joint$", "", x) == part for x in _joints(s, key)):
            k = None                                                   # a door and its key share the word: outside a press the door is meant
        if k:
            return _key_target(s, key, k) or {"name": name, "why": "its place is not known"}
        j = _part_joint(s, key, "" if part == "handle" else part, v)
        if j:
            label = f"{re.sub(r'_joint$', '', j)} of {owner}"
            t = _handle_target(s, key, j, label) or _slide_target(s, key, j, label)
            if t is not None:
                return t
        parts = [re.sub(r"_joint$", "", x) for x in _joints(s, key) if any(m in x.lower() for m in MOVABLE)]
        return {"name": name, "why": f"{owner} has no part or key {part!r}" + (f"; its moving parts: {', '.join(parts[:6])}" if parts else "")
                + (f"; its keys: {', '.join(list(ks)[:12])}" if ks else "")}
    if part is None and owner in idx.items:
        return {"name": owner, "kind": "item", "bodies": idx.items[owner]}
    t = _place_target(s, idx, owner, v)
    if t is not None:
        return t
    if owner in idx.other:
        return {"name": owner, "kind": "thing", "bodies": idx.other[owner]}
    if part and owner in idx.items:
        return {"name": owner, "kind": "item", "bodies": idx.items[owner]}
    from . import all_names as AN
    if AN.on():                                                         # a vessel that is a part of an instrument, a tube's port
        t = AN.target(s, idx, name, part, owner, lambda n: one(s, idx, n))
        if t is not None:
            return t
    return {"name": str(name)[:80], "why": "nothing in this lab has that name; use the names of the instruction and the facts, or seen()"}


def targets(s, idx, names):
    out = []
    for n in names:
        try:
            out.append(one(s, idx, str(n)[:120]))
        except Exception as exc:  # noqa: BLE001 - one odd name must not end the verb
            out.append({"name": str(n)[:80], "why": f"not readable ({type(exc).__name__}: {str(exc)[:80]})"})
    return out


def near_parts(s, idx, near_w, limit=12):
    """The grips of doors / lids / sashes and the named key near the body, as targets (seen() measures them too)."""
    o0, near, rows = _o0(s), np.asarray(near_w, float), []
    for key in idx.big:
        for j in _joints(s, key):
            if not any(m in j.lower() for m in MOVABLE):
                continue
            try:
                u = _unit(s, key)
                t = _handle_target(s, key, j, f"{re.sub(r'_joint$', '', j)} of {u}", u)
            except Exception:  # noqa: BLE001
                t = None
            if t is not None:
                d = float(np.linalg.norm(np.asarray(t["box"]["c"]) - near))
                if d < 1.6:
                    rows.append((d, t))
    rows.sort(key=lambda r: r[0])
    out = [t for _d, t in rows[:limit]]
    iid0, named = _named_keys(s)
    for k in named:
        t = _key_target(s, iid0, k)
        if t is not None:
            out.append(t)
    return out
