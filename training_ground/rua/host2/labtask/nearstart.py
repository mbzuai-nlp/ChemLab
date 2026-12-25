"""Near starts (12-22 "nearstart"; training only, off unless the driver asks): a verb of the running whole task may begin with the hand already where a
later stage of that verb begins, so that the late stages (item between the fingers, cap turned, door held) are tried at all: a reverse curriculum.
Only the start differs: nothing is shown or said to the model beyond the usual state lines, no motion is made for it, the judge and the reward are the same.

  near2  pick: the hand open around the item as it stands, not touching it; uncap / recap: open around the cap; door / valve: the fingers at the edge or
         behind the handle; press: a finger in front of the key; pipette: the hand open round the pipette in its stand; swirl: as a pick; connect, disconnect: the open
         fingertips on both sides of a tube end's free tube, on its pad or on its port.
  near1  the same hand 8 cm further back on a free straight way.
  held   the hard first grip already made, by the body's own controls (heldstart.py): the cap gripped, over its thread, the tool over the source, the bar between the fingers.
  ajar70, ajar45, ajar20   door: the leaf stands so many degrees open, the hands as before every verb (ajarstart.py).
  aside  place: the thing stands on a free spot, in no hand, where the grip it came in fits nowhere at its place (asidestart.py).
  mishap   a share of its own beside these: the thing lies on its side, stands off its place, the cap lies on its side, the tool lies about (mishapstart.py).
  far    as every verb begins (hands in front of the chest): always when no free posture is found - the record says why.

Which things and where they stand is read from the scene here; where a hand is relative to them is the body's (rua/bodies/<body>/nearstart.py, looked up
by the body's name like grips.json; a body without that file always starts far).  A posture is set in one step like a placed walk, then the simulator says
whether the robot touches anything and whether anything moved; if so everything goes back and the next posture is tried."""
from __future__ import annotations

import importlib
import math
import os
import re
import time

import numpy as np

from . import assist as A

LEVELS = ("near2", "near1")
STAGES = ("held",) + LEVELS     # closest to the goal first; held: heldstart.py
AJAR = ("ajar70", "ajar45", "ajar20")      # door only: ajarstart.py
CLASSES = ("pick", "uncap", "recap", "door", "valve", "press", "pipette", "swirl", "connect", "disconnect")     # place and pour begin with the item in the hand anyway (hand-over): see begin()
KIND = re.compile(r"(tool_[a-z]+[0-9]*)_")     # a tool's kind in its scene name (tool_pipette10_fume_hood)
TRIES = 6                       # postures tried in the simulator before the verb starts far
PART_GAP_M = 0.0015             # a hand at a handle or an edge is meant to be this near; the simulator says whether it touches
PAIR_GAP_M = 0.0012             # two hands at a small vial: the one at the glass passes this close over the tray, as by hand
LIMIT_S = 40.0                  # and this long (wall)
PLACES = ((0.0, 0.0), (0.0, 0.04), (0.15, 0.0), (-0.15, 0.0), (0.15, 0.04), (-0.15, 0.04), (0.30, 0.04), (-0.30, 0.04), (0.0, 0.14), (0.20, 0.14), (-0.20, 0.14), (0.0, -0.04), (0.30, 0.14), (-0.30, 0.14))
#                               # places of the wheels tried after the one they stand at: (along the station's line, further back than the body's own standoff), m


def body_side(name):
    """The body's nearstart module, or None."""
    try:
        return importlib.import_module(f"rua.bodies.{name}.nearstart")
    except ImportError:
        return None


def _pose(inner, n):
    v = A._t(inner.env.scene[n].data.root_link_pose_w)[int(getattr(inner, "env_index", 0))]
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v, float)


def _paths(inner, *names) -> list:
    e, out = int(getattr(inner, "env_index", 0)), []
    for n in names:
        if n in inner.env.scene.rigid_objects.keys():
            out.append(str(inner.env.scene[n].cfg.prim_path).replace("env_.*", f"env_{e}"))
    return out


def roots(port, station, places=PLACES) -> list:
    """[(label, R, p)] of the wheels in the world: where they stand now, then other places before the station (the body's own rule for them)."""
    bs, ad = port.body[0], port.SC.STATE["adapter"]
    out = [("here", bs.root_R.copy(), bs.root_p.copy())]
    st = port.SC.stations(port._inner()).get(station)
    if not st or getattr(ad, "v_default", None) is None:
        return out
    o = port.SC.env_origin(port._inner())
    for u, back in places:
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(u), ad.v_default + back, st["facing_yaw"], st["direction_xy"])
        d = np.array([x + float(o[0]) - bs.oA[0], y + float(o[1]) - bs.oA[1], 0.0])
        if np.linalg.norm(d) > 0.02:
            out.append((f"u {u:g} v {ad.v_default + back:.2f}", bs.root_R.copy(), bs.root_p + d))
    return out


def _grips(name, kind, cap_on, item, act=None) -> list:
    """The recorded grips of that kind (assist.grips_for), then those of the same glass in the other colour (amber / clear: one shape)."""
    out = A.grips_for(name, kind, cap_on, item, **({"act": act} if act else {}))
    if act and any(g.get("acts") for g in out):                        # what the thing is picked for asks for this hold (syringe_plunger.next_act)
        return [g for g in out if g.get("acts")]
    twin = str(kind).replace("_amber", "_CLEAR").replace("_clear", "_amber").replace("_CLEAR", "_clear")
    return out + ([g for g in A.grips_for(name, twin, cap_on, item) if g["id"] not in {x["id"] for x in out}] if twin != str(kind) else [])


def _part(port, row, body) -> dict:
    """A door, sash or valve: the body's own hands-on pose for that part (near.json), the wheels where they stood for it, then elsewhere."""
    vc, g = row.get("verb_class"), row.get("gesture") or {}
    unit = g.get("unit") or row.get("instrument") or row.get("item")         # (the row's instrument is the scene's name)
    to = row.get("target") if vc == "valve" else "open" if float(g.get("target") or 0.0) > 0.02 else "shut"
    e = next((e for e in body.table().get("parts") or [] if e["class"] == vc and e["unit"] == unit and e["to"] == to), None)
    if e is None:
        return {"why_not": f"no hand pose known for {unit} {to}"}
    ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()
    if any(ad.holding(bs, h) or ad.gripped(bs, h) for h in (e["hand"],)):
        return {"why_not": f"the {e['hand']} hand is not empty"}
    w = roots(port, port.body[2])
    st, o = port.SC.stations(inner)[port.body[2]], port.SC.env_origin(inner)
    x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], float(e["base"][0]), float(e["base"][1]), st["facing_yaw"], st["direction_xy"])
    o1 = np.array([x + float(o[0]), y + float(o[1]), float(bs.oA[2])])
    first = (f"u {e['base'][0]:g} v {e['base'][1]:.2f}", bs.root_R.copy(), bs.root_p + (o1 - bs.oA))
    return {"goals": body.at_part(bs, e, (bs.RA.copy(), o1)), "of": (), "roots": [first] + w[:4], "info": {"part": f"{unit} {to}"},
            "how": {"gap_m": PART_GAP_M}}


def _tool(port, row, body, sess) -> dict:
    """A pipetting: the hand open round the pipette in its stand."""
    name = getattr(getattr(sess, "tooluse", None), "name", None)
    if not name:
        return {"why_not": "the verb has no tool"}
    ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()
    grips = (body.table().get("tools") or {}).get(KIND.match(name).group(1) if KIND.match(name) else name) or []
    grips = [g for g in grips if not (ad.holding(bs, g["hand"]) or ad.gripped(bs, g["hand"]))]
    if not grips or not inner.docked.get(name, True):
        return {"why_not": f"no hand pose known for {name}" if not grips else f"{name} is not in its stand"}
    q = [float(c) for c in inner.env.scene[name].data.root_link_pose_w[int(getattr(inner, "env_index", 0))]]
    goals = on_the_handle(body.at_tool(bs, grips, body.KM.quat_to_mat(q[3:]), np.array(q[:3])), getattr(sess.tooluse, "tool", None), under_a_sash(inner, sess.tooluse))
    return {"goals": goals, "of": (), "roots": roots(port, port.body[2]), "info": {"tool": name}, "how": {"gap_m": PART_GAP_M}}


HOOD_IN_M = ((-0.70, -0.48), (0.70, 0.45))      # the work space of a hood with a sash, in the hood's own frame (its front is -y): the sash's rails as sash_line.RAILS has them, some 0.9 m deep


def under_a_sash(inner, tu) -> str | None:
    """The hood with a sash (sash_line.RAILS: the Esco of labs 1 and 4) in which the source or the target of a pipetting stands; None: neither does.  By where the vessels are, not by a station's name:
    lab 5's hood has no such sash.  Asked only with HOST2_GRIP_HANDLE=1."""
    if (os.environ.get("HOST2_GRIP_HANDLE") or "0").strip() != "1":
        return None
    from rua.host2.sash_line import RAILS

    try:
        for iid in RAILS:
            if iid not in (inner.env.scene.articulations or {}):
                continue
            h = _pose(inner, iid)
            yaw = 2.0 * math.atan2(h[5], h[6])
            for cid in (getattr(tu, "src", None), getattr(tu, "dst", None)):
                n = (getattr(inner.scene, "containers", None) or {}).get(cid)
                if n is None:
                    continue
                d = _pose(inner, n)[:2] - h[:2]
                x, y = math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]
                if HOOD_IN_M[0][0] <= x <= HOOD_IN_M[1][0] and HOOD_IN_M[0][1] <= y <= HOOD_IN_M[1][1]:
                    return iid
    except Exception as exc:  # noqa: BLE001 - said, and the grip then goes by the handle as on an open bench
        print(f"[grip_handle] whether a vessel stands under a sash is not known: {type(exc).__name__}: {exc}"[:200], flush=True)
    return None


def on_the_handle(goals, tool_, sash=None) -> list:
    """HOST2_GRIP_HANDLE (0 = as before): where on a pipette the helper's hand is.  1: round its handle, on the bare shaft below it only where no grip on the handle stands clear; 2: only on
    the handle.  A real thumb works the plunger from the handle; the table has the 10 mL pipette's grip on the shaft first (190 mm over the tip, the handle begins at 280), so 52 of the 78 held starts
    of 10 mL pipettings in run2 (round 28 on) and run3 held it there: 1 of 47 of those ended well, the tool was lost in 8, on the handle in 1 of 15."""
    say = (os.environ.get("HOST2_GRIP_HANDLE") or "0").strip()
    parts = (getattr(tool_, "spec", None) or {}).get("parts") or {}
    if say in ("0", "") or "handle" not in parts:
        return goals
    kind, c, s = parts["handle"]
    low = float(c[2]) - 0.5 * float(s[1] if kind == "cyl" else s[2])
    shaft = lambda g: float(((g.get("tool") or {}).get("xyz") or (0.0, 0.0, low))[2]) < low       # noqa: E731
    if sash and say == "1" and any(shaft(g) for g in goals):   # the handle's grip is 130 mm higher, at the sash's edge (10 of 10 sash ends with the 10 mL were handle grips, 0 of 11 shaft grips)
        return [g if shaft(g) else dict(g, turn_no=1) for g in goals]
    return [g for g in goals if not shaft(g)] if say == "2" else [dict(g, turn_no=1) if shaft(g) else g for g in goals]


def _fits_next(port, row, item, own, info) -> dict | None:
    """(HOST2_GRIP_FITS_NEXT=1, skills/_next_place.py): the first of these grips whose hand is clear at the thing's next place in the task; None: none is, or it is not asked."""
    from rua.skills import _next_place as NP

    nx = port.next_for(item) if NP.on(NP.GRIP) and getattr(port, "next_for", None) else None
    if not nx:
        return None
    asked = []
    g = next(iter(NP.in_order(port, item, nx, own, asked, getattr(port, "next_task", None))), None)
    info["next_place"] = {"place": nx["place"], "asked": asked}
    return g if g is not None and any(a and a.get("fits") == NP.FITS for _i, a in asked) else None


def wanted(port, row, body, sess=None, held=False) -> dict:
    """{goals, of, roots, own} for a verb, or {why_not}.  held: with the body's grips for a held start (heldstart.py)."""
    inner, ad, bs = port._inner(), port.SC.STATE["adapter"], port.body[0]
    vc, item = row.get("verb_class"), row.get("item")
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    if vc == "pick":
        kind = getattr(inner.world.containers.get(item), "type_id", None)
        if n is None:
            return {"why_not": f"no body of {item} in this scene"}
        from rua.host2 import syringe_plunger as SPL
        own = [g for g in _grips(ad.name, kind, inner.cap_on(n) is not False, item, SPL.next_act(port, item, n)) if not (ad.holding(bs, g["hand"]) or ad.gripped(bs, g["hand"]))]
        if not own:
            return {"why_not": f"no grip recorded for {kind}"}
        v = _pose(inner, n)
        if float(inner.tilt_deg(inner.pose(n)[1])) > 10.0:
            return {"why_not": "the item does not stand upright"}
        of, info = _paths(inner, n, f"{n}_cap"), {}
        goals = body.around_item(bs, body.KM.quat_to_mat(v[3:7]), v[:3], own, of, info=info)
        fit = _fits_next(port, row, item, own, info)
        for g in goals if fit else []:                 # a grip whose hand is clear where the task sets the thing down next is the first choice
            if g.get("id") != fit["id"] or fit["hand"] not in g["hands"]:
                g["turn_no"] = g.get("turn_no", 0) + 10
        return {"goals": goals, "of": of, "roots": roots(port, port.body[2]), "info": info}
    if vc in ("uncap", "recap"):
        cap = f"{n}_cap"
        if n is None or cap not in inner.env.scene.rigid_objects.keys():
            return {"why_not": f"no cap of {item} in this scene"}
        free = [h for h in ad.hands(bs) if not (ad.holding(bs, h) or ad.gripped(bs, h))]
        v, g = _pose(inner, cap), _pose(inner, n)
        on = inner.cap_on(n) is not False
        if body.KM.quat_to_mat(v[3:7])[2, 2] < 0.95:
            return {"why_not": "the cap does not lie the right way up"}
        of, info = _paths(inner, cap, n) if on else _paths(inner, cap), {"cap_on": on}
        goals = body.around_cap(bs, body.KM.quat_to_mat(v[3:7]), v[:3], of, free=free, glass=(body.KM.quat_to_mat(g[3:7]), g[:3]) if on else None, lies=not on, info=info, **({"known": body.CAP_HELD[vc]} if held else {}))
        if not goals:
            return {"why_not": f"no hand pose for a cap {info.get('cap_mm')} mm"}
        return {"goals": goals, "of": of, "roots": roots(port, port.body[2]), "info": info}
    if vc == "press":
        from rua.host2.vision import names as N

        key = (row.get("gesture") or {}).get("key")
        f = (N.key_faces(sess, row.get("instrument")) or {}).get(key) if sess is not None else None
        if f is None:
            return {"why_not": f"the place of {key} is not known"}
        o = np.array([float(c) for c in port.SC.env_origin(inner)])
        free = [h for h in ("right", "left") if not (ad.holding(bs, h) or ad.gripped(bs, h))]
        return {"goals": body.before_key(bs, np.asarray(f["c"], float) + o, np.asarray(f["n"], float), free=free), "of": (), "roots": roots(port, port.body[2]), "info": {"key": key}}
    if vc == "pipette" or vc == "scrape" and held:        # 12-23: a scrape has no near2 / near1
        return _tool(port, row, body, sess)
    if vc in ("door", "valve"):
        return _part(port, row, body)
    if vc in ("connect", "disconnect", "swirl") and sess is not None:        # the open hand round the tube end (the vessel), from where it can also go on
        from . import heldstart as HS

        w = HS._wanted(port, row, body, sess)
        if w.get("goes"):
            go, seen = HS.Go(port, sess, body), {}

            def leads(c):
                key = (c["goal"]["id"], c["root"][0])
                if key not in seen:
                    seen[key] = go.leads(c, c["goal"].get("goes") or w["goes"])
                return seen[key]
            w["leads"] = leads
        return w
    return {"why_not": f"no near start for {vc}"}


def begin(port, row, level, sess=None) -> dict:
    """Puts the body where the verb is to begin.  On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its
    facts and state are read.  -> {"start": level | "far", ...}"""
    if str(level).startswith("mishap"):                    # the word carries a seed and the stage to begin at when no such start can be made ("mishap:123+held")
        from . import mishapstart as MI

        r, then = MI.begin(port, row, level, sess), MI.parse(level)[2]
        return r if r["start"] != "far" or not then else dict(begin(port, row, then, sess), mishap={k: r[k] for k in ("kind", "why_not", "s") if k in r})
    if level == "held":
        from . import heldstart as HS

        return HS.begin(port, row, sess)
    if level in AJAR:
        from . import ajarstart as AJ

        return AJ.begin(port, row, level, sess)
    if level == "aside":
        from . import asidestart as AS

        return AS.begin(port, row, level, sess)
    if level not in LEVELS:
        return {"start": "far"}
    t0, rec = time.time(), {"start": "far", "asked": level}
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    body = body_side(getattr(ad, "name", None))
    if body is None or not hasattr(bs, "K"):
        return dict(rec, why_not="this body has no near starts")
    try:
        w = wanted(port, row, body, sess)
        if w.get("why_not"):
            return dict(rec, why_not=w["why_not"])
        info, tried, how = dict(w.get("info") or {}), [], dict(w.get("how") or {})
        if any(ad.holding(bs, s) or ad.gripped(bs, s) for s in ("left", "right")):
            how["other"] = ("as it is",)                   # an arm that carries something is not tucked
        for turn in sorted({g.get("turn_no", 0) for g in w["goals"]}):                 # the way it is done by hand first, then the second choice
            goals, places = [g for g in w["goals"] if g.get("turn_no", 0) == turn], list(w["roots"])
            kw = dict(how, gap_m=PAIR_GAP_M) if len(goals[0]["hands"]) > 1 else how
            while places and len(tried) < TRIES and time.time() - t0 < LIMIT_S:
                cands = body.postures(bs, goals, places, of=goals[0].get("of") or w["of"], info=info, **kw)
                been = {c["root"][0] for c in cands}
                if w.get("leads"):
                    cands = [c for c in cands if not w["leads"](c)]
                    if not cands and been:                 # these places' postures lead nowhere: the ones after them
                        tried.append(f"{sorted(been)[:3]}: it does not fit where it goes")
                        places = [p for p in places if p[0] not in been]
                        continue
                rec["look"] = {k: v for k, v in info.items() if k not in ("near", "clear") or not cands}
                if not cands:
                    if turn == 0:                          # what was in the way of the way it is done by hand
                        rec["first"] = {"ik": info.get("ik"), "body": info.get("body"), "body_mm": info.get("body_mm"), "near": dict(list((info.get("near") or {}).items())[:4])}
                    break
                r = _try(port, body, cands, level, tried)
                if r["start"] != "far":
                    return dict(rec, **r, **({"tried": tried} if tried else {}), s=round(time.time() - t0, 2))
                at = max(i for i, p in enumerate(places) if p[0] in {c["root"][0] for c in cands})
                places = places[at + 1:]                   # the places looked at so far had nothing: the ones after them
        return dict(rec, why_not="; ".join(tried)[:600] if tried else "no free posture", s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        import traceback

        return dict(rec, why_not=f"{type(exc).__name__}: {exc}"[:200], trace=traceback.format_exc()[-600:])


def _try(port, body, cands, level, tried) -> dict:
    """The postures set one after the other until one touches nothing and moves nothing; tried: what was wrong with the others."""
    inner, bs = port._inner(), port.body[0]
    q0, tgt0, sh0, root0 = bs.q.copy(), bs.tgt.copy(), dict(bs.shape), ("", bs.root_R.copy(), bs.root_p.copy())
    seen, out, mine = set(), set(), 0
    ad = port.SC.STATE["adapter"]
    held = {s: n for s in ("left", "right") if (n := ad.holding(bs, s) or ad.gripped(bs, s))}
    load = _load(port, body, held)
    names = sorted(set(held.values()))
    with A._Hold(port):
        snap = A.snapshot(port)
        for at, c in enumerate(cands):
            key = (c["goal"]["id"], c["goal"]["turn"] // 45, c["root"][0])
            if c["root"][0] in out or (key in seen and len(cands) > 2 * TRIES):            # wheels that touch something there; the next one from elsewhere
                continue
            seen.add(key)
            _wheels(port, c["root"])
            body.take_pose(bs, c, level, q0, tgt0, bring=load)
            hit = body.touched(bs, names)
            if not hit:
                inner.hold(6 * float(inner.dt))
                hit = body.touched(bs, names)
            gone = (A.disturbed(port, snap, names) or [f"{n} (out of the hand)" for s, n in held.items() if n not in (ad.holding(bs, s), ad.gripped(bs, s))]) if not hit else []
            if not hit and not gone:
                return {"start": level, "at": at, "grip": c["goal"]["id"], "hands": sorted(c["goal"]["hands"]), "turn_deg": c["goal"]["turn"], "open_mm": c["goal"].get("open_mm"), "lift_mm": c["goal"].get("lift_mm"),
                        "base": c["root"][0], "back": c["back"], "gap_mm": c["gap_mm"], **({"with": names} if names else {}),
                        **({"turn_room_deg": c["turn_room_deg"]} if "turn_room_deg" in c else {})}
            tried.append(f"{c['goal']['id']} {c['goal']['turn']} at {c['root'][0]}: " + (f"touches {hit[:2]}" if hit else f"moved {gone[:3]}"))
            mine += 1
            if any("AGV" in l or "Wheel" in l or "Caster" in l for l, _o in hit):
                out.add(c["root"][0])
            _back(port, bs, q0, tgt0, sh0, root0, snap)
            if mine >= TRIES - 1:
                break
    return {"start": "far"}


def _load(port, body, held):
    """What the hands hold ({side: name}) goes with them, with its cap: a function of the palms' new poses for take_pose; None when they are empty."""
    import torch as t

    from rua.host2.room import carry as CY

    if not held:
        return None
    inner, bs = port._inner(), port.body[0]
    e = int(getattr(inner, "env_index", 0))
    was = {s: (body.palm(bs, s), {n: (a, [float(c) for c in a.data.root_link_pose_w[e]]) for n, a in (CY.movers(inner.env, [n0], e) or {}).items()}) for s, n0 in held.items()}

    def bring(palms):
        for s, ((R0, p0), items) in was.items():
            D = palms[s][0] @ R0.T
            for a, v in items.values():
                p, q = D @ (np.array(v[:3]) - p0) + palms[s][1], CY.R2q(D @ CY.q2R(v[3:7]))
                ids = t.tensor([e], dtype=t.long)
                a.write_root_link_pose_to_sim_index(root_pose=t.tensor([[*p, *q]], dtype=t.float32), env_ids=ids)
                a.write_root_link_velocity_to_sim_index(root_velocity=t.zeros((1, 6), dtype=t.float32), env_ids=ids)
    return bring


def _wheels(port, root):
    """The wheels at a place (nothing is done when they stand there); the body's place() is given the action frame's origin."""
    bs, ad, inner = port.body[0], port.SC.STATE["adapter"], port._inner()
    d = root[2] - bs.root_p
    if np.linalg.norm(d[:2]) < 1e-3:
        return
    o, st = [float(c) for c in port.SC.env_origin(inner)], port.SC.stations(inner)[port.body[2]]
    ad.place(bs, float(bs.oA[0] + d[0]) - o[0], float(bs.oA[1] + d[1]) - o[1], o[2], st["facing_yaw"], port.body[2])


def _back(port, bs, q0, tgt0, sh0, root0, snap, first=()):
    """first: scene names of what was in the hands: put there before the fingers move at all (Before.back)."""
    import torch as t

    _wheels(port, root0)
    bs.robot.write_joint_state_to_sim_index(position=t.tensor(q0, dtype=t.float32).unsqueeze(0), velocity=t.zeros(1, len(bs.names)))
    bs.tgt = tgt0.copy()
    bs.shape.clear()
    bs.shape.update(sh0)
    for n in [m for f in first for m in (f, f"{f}_cap") if m in (snap.get("poses") or {})]:
        inner, p = port._inner(), snap["poses"][n]
        o = [float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]]
        A._god()[0]._write_pose(inner, n, tuple(p[i] - o[i] for i in range(3)), tuple(p[3:]))
    bs._step(1)
    A.put_back(port, snap)
