"""Where the robot stands when a verb on an item or at a place begins, for the few places a hand gets to only from elsewhere than the middle of the station's front line (12-22;
setting HOST2_STAND_CLEAR as in stand_clear.py, which asks here first).

The walk stops 6 cm from the middle of the station's front line, whatever comes next.  For most places that is good.  Not for some: a balance's pan behind its front glass is open to the sides
only (all 10 picks and places there in the exam of 12-22 failed, begun before the glass), a bottle's place right behind a rack, a waste bottle at the bench's end, a furnace whose open flap
reaches over the hands.  rua/bodies/<body>/stands.json names, for one body, such places and from where that body's hand did the verb there in the lab, judged OK (u: m along the line, v: m from it);
per hand, because the way in is on the hand's side.  Data of the body like its recorded grips: no rule of the lab, and nothing is said of how the thing is done - the robot may be driven in the
verb as before.  What a hand holds goes with the body as on every walk (route.walk, HOST2_WALK_PLACE).

find(body, cls, item, place, task) -> the entry | None;  walk(body, station, task) -> (u, v) | None for an automatic walk;  begin(port, row, station, st) -> what was done | None (no such place: stand_clear.py's own rules hold)."""
from __future__ import annotations

import functools
import json
from fnmatch import fnmatchcase
from pathlib import Path

NEAR_M = 0.03                    # the body stands there already


@functools.lru_cache(maxsize=None)
def table(body) -> tuple:
    p = Path(__file__).resolve().parents[2] / "bodies" / str(body) / "stands.json"
    return tuple(json.loads(p.read_text()).get("stands") or ()) if p.is_file() else ()


def key_of(where) -> str | None:
    """A place as the texts write it: {'instrument': i, 'slot': s} -> 'i:s', {'place': p, 'position': q} -> 'p:q'."""
    w = where if isinstance(where, dict) else {}
    unit = w.get("instrument") or w.get("place")
    at = w.get("slot") or w.get("position")
    return None if not unit else f"{unit}:{at}" if at else str(unit)


def _env_on(e) -> bool:
    """12-23: an entry that names a setting ("env": "HOST2_X") counts only while that setting is on, one that names "not_env" only while that one is off; unset or 0 = off."""
    import os

    on = lambda n: os.environ.get(str(n), "0").strip() not in ("", "0")  # noqa: E731
    return (not e.get("env") or on(e["env"])) and not (e.get("not_env") and on(e["not_env"]))


def valves_on() -> bool:
    """HOST2_VALVE_STAND=1 (default 0): a cylinder's valve named in stands.json begins at the place written there; else, and for every other valve, stand_clear._valve as before."""
    import os

    return os.environ.get("HOST2_VALVE_STAND", "0").strip() not in ("", "0")


def find(body, cls, item, place, task=None, station=None, into=None) -> dict | None:
    """The first entry whose verbs, items, place and task (shell patterns; not named = any) fit.  12-23: and "stations", where the caller says at which the verb is done: the same pad may stand
    at another station in a room variant (lab 5's hood_pad at the reactor), and u, v are measured from the station's line.
    12-24: and "into", the vessel a pipetting gives to, where the caller says it."""
    for e in table(body):
        if station and e.get("stations") and not any(fnmatchcase(str(station), p) for p in e["stations"]):
            continue
        if into and e.get("into") and not any(fnmatchcase(str(into), p) for p in e["into"]):
            continue
        if cls in e["verbs"] and _env_on(e) and place and any(fnmatchcase(str(place), p) for p in e["places"]) and any(fnmatchcase(str(item), p) for p in e.get("items") or ["*"]) \
                and (not e.get("tasks") or any(fnmatchcase(str(task), p) for p in e["tasks"])):
            return e
    return None


def walk(body, station, task=None) -> tuple | None:
    """12-23: where an automatic walk to a station ends when the middle of its line is no place to arrive at (an open door leaf stands there): the entry
    with the verb 'base' whose place is the station itself -> (u, v) in m, None: the middle of the line as always."""
    e = find(body, "base", None, station, task)
    if e is None or not (e.get("right") or e.get("left")):
        return None
    u, v = (float(c) for c in (e.get("right") or e.get("left")))
    return u, v


def _port_u(port, inner, name, st) -> float | None:
    """Where a tube port of the lab (its name as in the instruction) lies along the station's line (m); None: no such port in this room."""
    from ..room import plug2 as P2

    try:
        p, eo = P2._PAS().port_pose(inner, name)[0], port.SC.env_origin(inner)
    except (KeyError, IndexError, TypeError):
        return None
    o, d = st["origin_xy"], st["direction_xy"]
    return sum((float(p[i]) + float(eo[i]) - float(o[i])) * float(d[i]) for i in (0, 1))


def _target_here(port, inner, row, st, aside_m=1.0, deep_m=1.0) -> str | None:
    """The place of the step's target vessel, None when it does not stand on the bench before this station."""
    t = (getattr(inner.scene, "containers", None) or {}).get(row.get("target"))
    if t is None or not st.get("origin_xy") or not st.get("direction_xy"):
        return None
    p, eo, o, d = inner.pose(t)[0], port.SC.env_origin(inner), st["origin_xy"], st["direction_xy"]
    x, y = (float(p[i]) + float(eo[i]) - float(o[i]) for i in (0, 1))
    if abs(x * float(d[0]) + y * float(d[1])) > aside_m or abs(y * float(d[0]) - x * float(d[1])) > deep_m:
        return None
    return key_of(inner.where(t)[0])


def begin(port, row, station, st) -> dict | None:
    from . import assist as AS, stand_clear as SC_

    cls, inner = row.get("verb_class"), port._inner()
    ad, bs = port.SC.STATE["adapter"], port.body[0]
    item = row.get("item") or (row.get("args") or [None])[0]
    if cls in ("door", "regulator", "press", "base") or not item or (cls == "valve" and not valves_on()):
        return None
    n = (getattr(inner.scene, "containers", None) or {}).get(item)
    held = {h: ad.gripped(bs, h) or ad.holding(bs, h) for h in ad.HANDS}
    if cls == "place":
        place = row.get("target")
    elif cls == "pour":                                                      # the vessel it goes into; the one in the hand is the item
        place = key_of(inner.where((inner.scene.containers or {}).get(row.get("target"), row.get("target")))[0]) if row.get("target") else None
    elif cls in ("connect", "disconnect"):                                   # the port the tube end goes to or comes from
        place = str((row.get("args") or [item])[-1 if cls == "connect" else 0])
    elif cls == "valve":                                                     # a gas cylinder stands at its station and nowhere else
        place = str(station)
    elif cls == "scrape" and n is None:                                      # out of a vessel that is part of its instrument (lab 5's reactor): the place of the vessel it goes into,
        place = _target_here(port, inner, row, st)                           # where that one stands before this very station (the hood's pads: 16 m away in the room as it is, 0.5 m in the reactor room)
    else:
        place = key_of(inner.where(n)[0]) if n is not None else None
    e = find(getattr(ad, "name", None), cls, item, place, row.get("task"), station, row.get("target") if cls == "pipette" else None)
    if e is None:
        return None
    own = next((h for h, o in held.items() if o and o == n), None)
    hand = own or next((h for h in (e.get("first") or "right", "right", "left") if h in e and not held.get(h)), None)
    if hand is None or hand not in e:
        return None
    u, v = (float(c) for c in e[hand])
    if e.get("of_port"):                 # u counts from the port, not from the middle of the line: a room variant with the instrument elsewhere has the same place before it
        p = _port_u(port, inner, place, st)
        if p is None:
            return None
        u += p
    if cls == "valve" and any(held.values()):                                # with a thing in the hand the body goes there by its own base control, and that has a nearest distance
        v = max(v, float((getattr(ad.spec, "base_v_range_m", None) or (v,))[0]))
    if e.get("if_free"):                 # a place that is free only while a part of the station stands so (the MiniFlex's door leaf wide open): asked of the lab's
        f = float(st["facing_yaw"])      # real shapes; not free now -> nothing is done, the verb begins where the body stands
        x, y = ad.frame_from_front(st["origin_xy"][0], st["origin_xy"][1], u, v, f, st["direction_xy"])
        if not SC_._shapes_free(port, x, y, f):
            return {"for": f"{cls} at {place}", "hand": hand, "stays": "the proven standing place is not free now",
                    "met": [str(m)[-80:] for m in (getattr(SC_._shapes_free, "met", None) or [])[:3]]}
    return dict(SC_.stand_at(port, station, st, u, v, {"for": f"{cls} at {place}", "hand": hand}))
